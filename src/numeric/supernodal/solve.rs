//! Supernodal, tree-parallel triangular solves for the sparse LDL^T factor.
//!
//! A scalar CSC factor is the wrong layout for a solve: every entry costs a
//! value, a `usize` row index and a random access into the right-hand side,
//! on one core. The plan works on the factor in *supernodal panel form*
//! ([`PanelFactor`], laid out as [`Layout`]): per supernode its diagonal
//! part in column blocks and its off-block rows as one rectangle, with a
//! single shared list of `u32` row indices. The factorizations write that
//! layout, so the plan takes the panels as its storage as they are. A
//! forward or backward sweep then streams
//! contiguous panels, touches each row index once per panel instead of once
//! per entry, and runs the inner loops over contiguous memory. Every node
//! takes all right-hand sides at once, its dense parts as GEMMs: its
//! triangle in column blocks, the rows below it in one product. A column of
//! a block solve therefore agrees with the solve of that column alone to
//! rounding, the products summing in their own order (on a 95 k near-field
//! LU about 4e-10 relative), not to the bit.
//!
//! Parallelism comes from the supernodal elimination tree. The tree is cut
//! into a fixed number of independent leaf subtrees (`Sweeps::leaf_subtrees`, not a
//! function of the thread count) plus the ancestors above the cut. In the
//! forward sweep the subtrees run in parallel; updates that leave a subtree
//! (into ancestor rows) go to a per-subtree accumulator. The ancestors then
//! run as a task DAG over the 64-column tiles of their dense nodes: in the
//! forward sweep a tile of an ancestor starts once the row chunks of its
//! children that reach it are done, takes in the accumulations for its
//! columns in the order a level-by-level sweep reduces them, and the products
//! of a solved tile run while the next tile solves its triangle; in the
//! backward sweep an ancestor starts when its parent is done, and the
//! subtrees follow in parallel reading only final values. Every sum is formed
//! in the same order for every thread count, so the solution is
//! bit-identical from one thread to many.

#![allow(clippy::needless_range_loop)]

use crate::constants::{
    PANEL_BLOCK, SCAN_NS_PER_ENTRY, SOLVE_GEMV_ROWS, SOLVE_RHS_TILE, TILE_ROWS,
};
use crate::error::RslabError;
use crate::memory::grow;
use crate::numeric::ldlt::LdltPivots;
use crate::numeric::supernodal::panel::{Layout, PanelFactor, PanelStorage};
use crate::scalar::Scalar;

static DIAG_RATE: crate::parallel::ScalarRates =
    crate::parallel::ScalarRates::new(SCAN_NS_PER_ENTRY);

const NONE: u32 = u32::MAX;

const FIRST_WRITE: u32 = !(u32::MAX >> 1);

mod dag;
mod sparse;
pub use sparse::SparseReach;

#[derive(Clone, PartialEq)]
pub(crate) struct Subtree {
    nodes: Vec<u32>,
    // https://github.com/milanofthe/rslab/issues/289
    ext: Vec<u32>,
}

#[derive(Clone)]
pub(crate) struct SolvePlan<T> {
    n: usize,
    sn_col: Vec<u32>,
    row_ptr: Vec<usize>,
    rows: Vec<u32>,
    ext_slot: Vec<u32>,
    val_rng: Vec<(usize, usize)>,
    vals: Vec<T>,
    spare_rows: Vec<u32>,
    diag_inv: Vec<T>,
    parent: Vec<u32>,
    subtrees: Vec<Subtree>,
    top_index: Vec<u32>,
    top: Vec<u32>,
    top_roots: Vec<u32>,
    top_parent: Vec<u32>,
    top_kids_ptr: Vec<usize>,
    top_kids: Vec<u32>,
    top_acc_off: Vec<usize>,
    pull_ptr: Vec<usize>,
    pull: Vec<(u32, u32, u32)>,
    chain: bool,
    subtree_work: usize,
    cfg: crate::Sweeps,
    timed: SweepTimes,
}

#[derive(Debug, Default)]
struct SweepTimes(std::sync::Mutex<[crate::parallel::Fastest; SOLVE_RHS_TILE]>);

impl Clone for SweepTimes {
    fn clone(&self) -> Self {
        SweepTimes(std::sync::Mutex::new(self.lock().clone()))
    }
}

impl SweepTimes {
    fn lock(&self) -> std::sync::MutexGuard<'_, [crate::parallel::Fastest; SOLVE_RHS_TILE]> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn next(&self, tile: usize, threads: usize) -> usize {
        self.lock()[tile - 1].next(threads)
    }

    fn record(&self, tile: usize, at: usize, ns: u64, threads: usize) {
        let mut timed = self.lock();
        if let Some(serial) = timed[tile - 1].record(at, ns) {
            let serial = serial as f64;
            let pays =
                threads >= 2 && serial / threads as f64 + rspool::dispatch().cost(threads) < serial;
            timed[tile - 1].offer(usize::from(pays));
        }
    }
}

// https://github.com/milanofthe/rslab/issues/289
pub(crate) struct Scratch<T> {
    t: Vec<T>,
    g: Vec<T>,
    acc: Vec<T>,
}

impl<T> Default for Scratch<T> {
    fn default() -> Self {
        Self {
            t: Vec::new(),
            g: Vec::new(),
            acc: Vec::new(),
        }
    }
}

pub(crate) struct PlanWork<T> {
    subtrees: Vec<Scratch<T>>,
    top_acc: Vec<T>,
    dag: dag::DagWork,
    parallel: bool,
}

impl<T> Default for PlanWork<T> {
    fn default() -> Self {
        Self {
            subtrees: Vec::new(),
            top_acc: Vec::new(),
            dag: dag::DagWork::default(),
            parallel: false,
        }
    }
}

impl<T> PlanWork<T> {
    pub(crate) fn on_pool(&self) -> bool {
        self.parallel
    }

    fn fit(&mut self, subtrees: usize) {
        if self.subtrees.len() < subtrees {
            self.subtrees.resize_with(subtrees, Scratch::default);
        }
    }
}

#[derive(Clone, Copy)]
struct Shared<T>(*mut T, usize);
// SAFETY: concurrent users write disjoint index sets (a subtree writes only
// its own columns) and read only indices no other task writes during the
// phase (its own columns, or ancestor columns that are final).
unsafe impl<T: Send> Send for Shared<T> {}
unsafe impl<T: Sync> Sync for Shared<T> {}
impl<T> Shared<T> {
    #[inline]
    fn ptr(&self) -> *mut T {
        self.0
    }

    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice(&self) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0, self.1)
    }
}

fn cut(
    parent: &[u32],
    children: &[Vec<u32>],
    leaf_subtrees: usize,
    own: impl Fn(usize) -> u64,
) -> (Vec<bool>, Vec<u32>) {
    let ns = parent.len();
    let mut work = vec![0u64; ns];
    for s in 0..ns {
        work[s] += own(s);
        if parent[s] != NONE {
            let w = work[s];
            work[parent[s] as usize] += w;
        }
    }
    let roots = || (0..ns).filter(|&s| parent[s] == NONE);
    let leaf_cap = roots().map(|s| work[s]).sum::<u64>() / leaf_subtrees.max(1) as u64;
    let mut heap: std::collections::BinaryHeap<(u64, std::cmp::Reverse<u32>)> = roots()
        .map(|s| (work[s], std::cmp::Reverse(s as u32)))
        .collect();
    let mut is_top = vec![false; ns];
    let mut leaf_roots: Vec<u32> = Vec::new();
    while let Some((wk, std::cmp::Reverse(s))) = heap.pop() {
        if wk <= leaf_cap || children[s as usize].is_empty() {
            leaf_roots.push(s);
        } else {
            is_top[s as usize] = true;
            for &c in &children[s as usize] {
                heap.push((work[c as usize], std::cmp::Reverse(c)));
            }
        }
    }
    leaf_roots.sort_unstable();
    (is_top, leaf_roots)
}

fn children_of(parent: &[u32]) -> Vec<Vec<u32>> {
    let mut children = vec![Vec::new(); parent.len()];
    for (s, &p) in parent.iter().enumerate() {
        if p != NONE {
            children[p as usize].push(s as u32);
        }
    }
    children
}

fn subtree_nodes(root: u32, children: &[Vec<u32>]) -> Vec<u32> {
    let mut nodes = vec![root];
    let mut stack = vec![root];
    while let Some(s) = stack.pop() {
        for &c in &children[s as usize] {
            nodes.push(c);
            stack.push(c);
        }
    }
    nodes
}

pub(crate) struct LayoutSize {
    /// Bytes of the schedule (all but the values and the reciprocal diagonal).
    pub held: u64,
    /// Peak bytes of the build's temporaries.
    pub build: u64,
    /// Entries of `T` per right-hand side a solve allocates besides the
    /// right-hand side itself: the accumulators, the apex buffers and each
    /// thread's node scratch.
    pub solve_per_rhs: u64,
}

pub(crate) fn layout_size_for<'r>(
    sym: &crate::symbolic::SymbolicFactorization,
    off_rows: &dyn Fn(usize) -> &'r [u32],
    cfg: &crate::Sweeps,
    threads: usize,
) -> LayoutSize {
    let widths: Vec<usize> = sym.supernodes.iter().map(|sn| sn.ncol).collect();
    let kept: Vec<bool> = sym.supernodes.iter().map(|sn| sn.ncol > 0).collect();
    let parent = crate::symbolic::supernode_parents(&sym.supernodes, &kept);
    layout_size(&parent, &widths, off_rows, cfg, threads)
}

pub(crate) fn layout_size<'r>(
    parent: &[usize],
    w: &[usize],
    off_rows: &dyn Fn(usize) -> &'r [u32],
    cfg: &crate::Sweeps,
    threads: usize,
) -> LayoutSize {
    use crate::memory::pushed;
    let ns = parent.len();
    let n: usize = w.iter().sum();
    let m: Vec<usize> = (0..ns).map(|s| off_rows(s).len()).collect();
    let rows: usize = m.iter().sum();
    let parent = tree_parent(parent);
    let children = children_of(&parent);
    let (is_top, leaf_roots) = cut(&parent, &children, cfg.leaf_subtrees, |s| {
        (w[s] * (w[s] + m[s])) as u64
    });
    let mut sn_of = vec![0u32; n];
    let mut c = 0;
    for s in 0..ns {
        sn_of[c..c + w[s]].fill(s as u32);
        c += w[s];
    }
    let mut subtree_of = vec![NONE; ns];
    let (mut ext, mut ext_runs, mut sizes) = (Vec::new(), Vec::new(), Vec::new());
    let mut list: Vec<u32> = Vec::new();
    for (t, &r) in leaf_roots.iter().enumerate() {
        let nodes = subtree_nodes(r, &children);
        for &s in &nodes {
            subtree_of[s as usize] = t as u32;
        }
        list.clear();
        for &s in &nodes {
            list.extend(
                off_rows(s as usize)
                    .iter()
                    .filter(|&&r| subtree_of[sn_of[r as usize] as usize] != t as u32),
            );
        }
        list.sort_unstable();
        list.dedup();
        ext.push(list.len());
        ext_runs.push(runs(&list, &sn_of));
        sizes.push(nodes.len());
    }
    let top: Vec<usize> = (0..ns).filter(|&s| is_top[s]).collect();
    let (idx, word) = (std::mem::size_of::<u32>(), std::mem::size_of::<usize>());
    let sn_col_bytes = idx * (ns + 1);
    let row_ptr_bytes = word * (ns + 1);
    let val_rng_bytes = 2 * word * ns;
    let rows_and_ext_slot_bytes = word * rows;
    let top_index_and_parent_bytes = 2 * idx * ns;
    let fixed = sn_col_bytes
        + row_ptr_bytes
        + val_rng_bytes
        + rows_and_ext_slot_bytes
        + top_index_and_parent_bytes;
    let subtrees = leaf_roots.len() * std::mem::size_of::<Subtree>()
        + (0..leaf_roots.len())
            .map(|t| idx * pushed(sizes[t]) + idx * ext[t])
            .sum::<usize>();
    let roots = top.iter().filter(|&&t| parent[t] == NONE).count();
    let pulls = ext_runs.iter().sum::<usize>()
        + top
            .iter()
            .map(|&t| runs(off_rows(t), &sn_of))
            .sum::<usize>();
    let top_ptr_bytes = word * (top.len() + 1);
    let (top_kids_ptr, top_acc_off, pull_ptr) = (top_ptr_bytes, top_ptr_bytes, top_ptr_bytes);
    let schedule = idx * (top.len() + roots + top.len() + top.len() - roots)
        + top_kids_ptr
        + top_acc_off
        + pull_ptr
        + std::mem::size_of::<(u32, u32, u32)>() * pulls;
    let sn_of_and_slot_of_bytes = 2 * idx * n;
    let seen_bytes = std::mem::size_of::<u64>() * n.div_ceil(u64::BITS as usize);
    let build_per_node = std::mem::size_of::<[u32; 5]>()
        + std::mem::size_of::<Vec<u32>>()
        + std::mem::size_of::<u64>()
        + std::mem::size_of::<(u64, u32)>()
        + std::mem::size_of::<bool>();
    let build = sn_of_and_slot_of_bytes + seen_bytes + ns * build_per_node;
    let max_ld = (0..ns).map(|s| w[s] + m[s]).max().unwrap_or(0);
    let solve_per_rhs = ext.iter().sum::<usize>()
        + top.iter().map(|&t| m[t]).sum::<usize>()
        + threads.max(1) * 2 * max_ld;
    LayoutSize {
        held: (fixed + subtrees + schedule) as u64,
        build: build as u64,
        solve_per_rhs: solve_per_rhs as u64,
    }
}

fn supernode_of(sn_col: &[u32], n: usize) -> Vec<u32> {
    let mut sn_of = vec![0u32; n];
    for (s, c) in sn_col.windows(2).enumerate() {
        sn_of[c[0] as usize..c[1] as usize].fill(s as u32);
    }
    sn_of
}

fn tree_parent(supernode_parent: &[usize]) -> Vec<u32> {
    let ns = supernode_parent.len();
    (supernode_parent.iter().enumerate())
        .map(|(s, &p)| match p {
            p if p != usize::MAX && p < ns && p > s => p as u32,
            _ => NONE,
        })
        .collect()
}

fn take_values<T: Scalar>(
    factor: &PanelFactor<T>,
    unit: bool,
    diag_inv: &mut Vec<T>,
    val_rng: &mut Vec<(usize, usize)>,
) {
    let ns = factor.n_supernodes();
    diag_inv.clear();
    if !unit {
        diag_inv.reserve_exact(factor.n);
        for s in 0..ns {
            let (lay, panel) = (factor.layout(s), factor.panel(s));
            diag_inv.extend((0..lay.w).map(|k| panel[lay.at(k, k)].recip()));
        }
    }
    val_rng.clear();
    val_rng.reserve_exact(ns);
    val_rng.extend((0..ns).map(|s| {
        let v0 = factor.val_off[s];
        (v0, v0 + factor.layout(s).len())
    }));
}

fn runs(list: &[u32], sn_of: &[u32]) -> usize {
    let mut k = 0;
    let mut last = NONE;
    for &r in list {
        let a = sn_of[r as usize];
        if a != last {
            k += 1;
            last = a;
        }
    }
    k
}

impl<T: Scalar> SolvePlan<T> {
    pub(crate) fn diag_inv(&self) -> &[T] {
        &self.diag_inv
    }

    pub(crate) fn heap_bytes(&self) -> u64 {
        use crate::memory::vec_bytes;
        vec_bytes(&self.sn_col)
            + vec_bytes(&self.row_ptr)
            + vec_bytes(&self.rows)
            + vec_bytes(&self.ext_slot)
            + vec_bytes(&self.val_rng)
            + vec_bytes(&self.vals)
            + vec_bytes(&self.spare_rows)
            + vec_bytes(&self.diag_inv)
            + vec_bytes(&self.parent)
            + vec_bytes(&self.subtrees)
            + self
                .subtrees
                .iter()
                .map(|t| vec_bytes(&t.nodes) + vec_bytes(&t.ext))
                .sum::<u64>()
            + vec_bytes(&self.top_index)
            + vec_bytes(&self.top)
            + vec_bytes(&self.top_roots)
            + vec_bytes(&self.top_parent)
            + vec_bytes(&self.top_kids_ptr)
            + vec_bytes(&self.top_kids)
            + vec_bytes(&self.top_acc_off)
            + vec_bytes(&self.pull_ptr)
            + vec_bytes(&self.pull)
    }

    /// Build the schedule over a factor in panel form, taking the panels as
    /// the plan's storage (no copy). `supernode_parent` is the supernode
    /// tree of the analysis (`usize::MAX` for a root); an empty or
    /// mismatched one is replaced by the parent implied by the first
    /// off-block row of every supernode.
    ///
    /// The schedule has two parts. Its shape (the cut of the tree into leaf
    /// subtrees and ancestors, their levels and accumulators) follows from
    /// the tree, the widths and the row counts of the supernodes; the
    /// placement of the rows (the accumulator slot of every off-block row and
    /// the runs the ancestors pull) follows from the rows themselves, which
    /// row pivoting moves within their supernodes
    /// ([`refill`](Self::refill)).
    pub fn from_panels(
        factor: PanelFactor<T>,
        supernode_parent: &[usize],
        unit: bool,
        cfg: crate::Sweeps,
    ) -> Self {
        let n = factor.n;
        let ns = factor.n_supernodes();
        let sn_col: Vec<u32> = factor.sn_col.clone();
        let sn_of = supernode_of(&sn_col, n);
        let mut diag_inv = Vec::new();
        let mut val_rng = Vec::new();
        take_values(&factor, unit, &mut diag_inv, &mut val_rng);
        let PanelFactor {
            rows,
            row_ptr,
            mut vals,
            ..
        } = factor;
        debug_assert!(
            (0..ns).all(|s| rows[row_ptr[s]..row_ptr[s + 1]]
                .windows(2)
                .all(|p| p[0] < p[1])),
            "off-block rows ascending"
        );
        super::panel::release_room(&mut vals);
        let parent = if supernode_parent.len() == ns {
            tree_parent(supernode_parent)
        } else {
            (0..ns)
                .map(|s| match row_ptr[s + 1] > row_ptr[s] {
                    true => sn_of[rows[row_ptr[s]] as usize],
                    false => NONE,
                })
                .collect()
        };
        let children = children_of(&parent);
        let width = |s: usize| (sn_col[s + 1] - sn_col[s]) as usize;
        let (is_top, leaf_roots) = cut(&parent, &children, cfg.leaf_subtrees, |s| {
            let w = width(s) as u64;
            w * (w + (row_ptr[s + 1] - row_ptr[s]) as u64)
        });

        let mut subtrees: Vec<Subtree> = Vec::with_capacity(leaf_roots.len());
        for &r in &leaf_roots {
            let mut nodes = subtree_nodes(r, &children);
            nodes.sort_unstable();
            subtrees.push(Subtree {
                nodes,
                ext: Vec::new(),
            });
        }
        let top: Vec<u32> = (0..ns as u32).filter(|&s| is_top[s as usize]).collect();
        let mut plan = Self {
            n,
            sn_col,
            row_ptr,
            rows,
            ext_slot: Vec::new(),
            val_rng,
            vals,
            diag_inv,
            parent,
            subtrees,
            top_index: Vec::new(),
            top,
            top_roots: Vec::new(),
            top_parent: Vec::new(),
            top_kids_ptr: Vec::new(),
            top_kids: Vec::new(),
            top_acc_off: Vec::new(),
            pull_ptr: Vec::new(),
            pull: Vec::new(),
            chain: false,
            subtree_work: 0,
            spare_rows: Vec::new(),
            cfg,
            timed: SweepTimes::default(),
        };
        if plan.place_rows(&sn_of) {
            plan.index_top();
            plan.pull_runs(&sn_of);
        } else {
            plan.sweep_as_chain();
        }
        rsprobe::trace!("{}", plan.describe());
        plan
    }

    pub(crate) fn take_storage(&mut self) -> PanelStorage<T> {
        PanelStorage {
            vals: std::mem::take(&mut self.vals),
            rows: std::mem::take(&mut self.spare_rows),
        }
    }

    /// Take `factor`, the next factorization of this plan's analysis, as
    /// [`from_panels`](Self::from_panels) would, and keep the sweep times:
    /// the choice between the sweep on the calling thread and the one on the
    /// pool depends on the tree and the sizes of its nodes, which a
    /// refactorization of the analysis keeps or changes by a few rows, so a
    /// Newton step with one solve per refactorization reaches the pool. When
    /// the tree, the widths and the row counts are the plan's and `cfg` is
    /// unchanged, the shape of the schedule stays: rows that pivoting moved
    /// within their supernodes are placed anew, otherwise only the panels and
    /// the reciprocal diagonal change. Rows a factorization dropped as zero
    /// change the row counts and give a new shape.
    pub fn refill(
        &mut self,
        factor: PanelFactor<T>,
        supernode_parent: &[usize],
        unit: bool,
        cfg: crate::Sweeps,
    ) {
        let shape = cfg == self.cfg
            && factor.n == self.n
            && unit == self.diag_inv.is_empty()
            && !self.chain
            && factor.sn_col == self.sn_col
            && factor.row_ptr == self.row_ptr
            && tree_parent(supernode_parent) == self.parent;
        if !shape {
            rsprobe::add!("layouts rebuilt", 1);
            let timed = std::mem::take(&mut self.timed);
            let same_cfg = cfg == self.cfg;
            *self = Self::from_panels(factor, supernode_parent, unit, cfg);
            if same_cfg {
                self.timed = timed;
            }
            return;
        }
        take_values(&factor, unit, &mut self.diag_inv, &mut self.val_rng);
        let PanelFactor { vals, rows, .. } = factor;
        self.vals = vals;
        if rows == self.rows {
            rsprobe::add!("layouts kept", 1);
            self.spare_rows = rows;
            return;
        }
        rsprobe::add!("layouts moved", 1);
        self.spare_rows = std::mem::replace(&mut self.rows, rows);
        let sn_of = supernode_of(&self.sn_col, self.n);
        if self.place_rows(&sn_of) {
            self.pull_runs(&sn_of);
        } else {
            self.sweep_as_chain();
        }
    }

    fn place_rows(&mut self, sn_of: &[u32]) -> bool {
        let Self {
            n,
            rows,
            row_ptr,
            ext_slot,
            parent,
            subtrees,
            top,
            ..
        } = self;
        let ns = parent.len();
        let mut subtree_of = vec![NONE; ns];
        for (t, st) in subtrees.iter().enumerate() {
            for &s in &st.nodes {
                subtree_of[s as usize] = t as u32;
            }
        }
        ext_slot.clear();
        ext_slot.resize(rows.len(), NONE);
        let mut on_path = vec![false; ns];
        let mark = |from: u32, on: bool, on_path: &mut [bool]| {
            let mut a = from;
            while a != NONE {
                on_path[a as usize] = on;
                a = parent[a as usize];
            }
        };
        let mut seen = vec![0u64; n.div_ceil(u64::BITS as usize)];
        let mut slot_of = vec![0u32; *n];
        let bit = |r: u32| (r as usize / u64::BITS as usize, 1u64 << (r % u64::BITS));
        let mut degenerate = false;
        for (t, st) in subtrees.iter_mut().enumerate() {
            let outside = |r: u32| subtree_of[sn_of[r as usize] as usize] != t as u32;
            let entries =
                || (st.nodes.iter()).flat_map(|&s| row_ptr[s as usize]..row_ptr[s as usize + 1]);
            let (mut lo, mut hi) = (usize::MAX, 0);
            for e in entries() {
                if outside(rows[e]) {
                    let (w, b) = bit(rows[e]);
                    seen[w] |= b;
                    (lo, hi) = (lo.min(w), hi.max(w));
                }
            }
            let mut ext = std::mem::take(&mut st.ext);
            ext.clear();
            for w in lo..hi.saturating_add(1).min(seen.len()) {
                let mut word = std::mem::take(&mut seen[w]);
                while word != 0 {
                    let r = (w * u64::BITS as usize) as u32 + word.trailing_zeros();
                    slot_of[r as usize] = ext.len() as u32;
                    ext.push(r);
                    word &= word - 1;
                }
            }
            ext.shrink_to_fit();
            let Some(&root) = st.nodes.last() else {
                st.ext = ext;
                continue;
            };
            mark(parent[root as usize], true, &mut on_path);
            for e in entries() {
                let r = rows[e];
                if outside(r) {
                    if on_path[sn_of[r as usize] as usize] {
                        let (w, b) = bit(r);
                        let first = seen[w] & b == 0;
                        seen[w] |= b;
                        ext_slot[e] = slot_of[r as usize] | if first { FIRST_WRITE } else { 0 };
                    } else {
                        degenerate = true;
                    }
                }
            }
            for &r in &ext {
                seen[bit(r).0] = 0;
            }
            mark(parent[root as usize], false, &mut on_path);
            st.ext = ext;
        }
        for &t in top.iter() {
            mark(parent[t as usize], true, &mut on_path);
            let r0 = row_ptr[t as usize];
            for e in r0..row_ptr[t as usize + 1] {
                if !on_path[sn_of[rows[e] as usize] as usize] {
                    degenerate = true;
                }
            }
            mark(parent[t as usize], false, &mut on_path);
        }
        !degenerate
    }

    fn sweep_as_chain(&mut self) {
        rsprobe::trace!("solve layout: structure not tree-nested, sequential sweeps");
        let ns = self.parent.len() as u32;
        self.subtrees = Vec::new();
        self.top = (0..ns).collect();
        self.ext_slot.clear();
        self.ext_slot.resize(self.rows.len(), NONE);
        self.chain = true;
        self.index_top();
        self.pull_runs(&[]);
    }

    fn index_top(&mut self) {
        let ns = self.parent.len();
        let (top, row_ptr) = (&mut self.top, &self.row_ptr);
        let m = |s: u32| row_ptr[s as usize + 1] - row_ptr[s as usize];
        let mut top_index = vec![NONE; ns];
        for (i, &t) in top.iter().enumerate() {
            top_index[t as usize] = i as u32;
        }
        let mut top_parent: Vec<u32> = top
            .iter()
            .map(|&t| match self.parent[t as usize] {
                NONE => NONE,
                p => top_index[p as usize],
            })
            .collect();
        let mut top_kids_ptr = vec![0usize; top.len() + 1];
        for &p in &top_parent {
            if p != NONE {
                top_kids_ptr[p as usize + 1] += 1;
            }
        }
        for i in 0..top.len() {
            top_kids_ptr[i + 1] += top_kids_ptr[i];
        }
        let mut top_kids = vec![0u32; top_kids_ptr[top.len()]];
        let mut fill = top_kids_ptr.clone();
        for (i, &p) in top_parent.iter().enumerate() {
            if p != NONE {
                top_kids[fill[p as usize]] = i as u32;
                fill[p as usize] += 1;
            }
        }
        let mut top_roots: Vec<u32> = (0..top.len() as u32)
            .filter(|&i| top_parent[i as usize] == NONE)
            .collect();
        top_roots.shrink_to_fit();
        let mut top_acc_off = vec![0usize; top.len() + 1];
        for (i, &t) in top.iter().enumerate() {
            top_acc_off[i + 1] = top_acc_off[i] + m(t);
        }
        top.shrink_to_fit();
        top_parent.shrink_to_fit();
        let entries = |s: u32| self.val_rng[s as usize].1 - self.val_rng[s as usize].0;
        self.subtree_work = (self.subtrees.iter())
            .map(|st| st.nodes.iter().map(|&s| entries(s)).sum::<usize>())
            .sum();
        self.top_index = top_index;
        self.top_parent = top_parent;
        self.top_kids_ptr = top_kids_ptr;
        self.top_kids = top_kids;
        self.top_roots = top_roots;
        self.top_acc_off = top_acc_off;
    }

    fn pull_runs(&mut self, sn_of: &[u32]) {
        let top_len = self.top.len();
        let mut pulls: Vec<Vec<(u32, u32, u32)>> = vec![Vec::new(); top_len];
        if !self.chain {
            let top_index = &self.top_index;
            let runs = |src: u32, list: &[u32], pulls: &mut Vec<Vec<(u32, u32, u32)>>| {
                debug_assert!(list.windows(2).all(|r| r[0] < r[1]));
                let mut lo = 0;
                while lo < list.len() {
                    let a = sn_of[list[lo] as usize];
                    let hi = lo + list[lo..].partition_point(|&r| sn_of[r as usize] == a);
                    pulls[top_index[a as usize] as usize].push((src, lo as u32, hi as u32));
                    lo = hi;
                }
            };
            for (t, st) in self.subtrees.iter().enumerate() {
                runs(t as u32, &st.ext, &mut pulls);
            }
            for (i, &d) in self.top.iter().enumerate() {
                let src = (self.subtrees.len() + i) as u32;
                let (r0, r1) = (self.row_ptr[d as usize], self.row_ptr[d as usize + 1]);
                runs(src, &self.rows[r0..r1], &mut pulls);
            }
        }
        let mut pull_ptr = vec![0usize; top_len + 1];
        for i in 0..top_len {
            pull_ptr[i + 1] = pull_ptr[i] + pulls[i].len();
        }
        let mut pull: Vec<(u32, u32, u32)> = Vec::with_capacity(pull_ptr[top_len]);
        pull.extend(pulls.into_iter().flatten());
        self.pull_ptr = pull_ptr;
        self.pull = pull;
    }

    #[cfg(test)]
    fn same_schedule(&self, o: &Self) -> bool {
        (
            self.n,
            &self.sn_col,
            &self.row_ptr,
            &self.rows,
            &self.ext_slot,
        ) == (o.n, &o.sn_col, &o.row_ptr, &o.rows, &o.ext_slot)
            && (&self.val_rng, &self.parent, &self.subtrees) == (&o.val_rng, &o.parent, &o.subtrees)
            && (&self.top_index, &self.top, &self.top_roots) == (&o.top_index, &o.top, &o.top_roots)
            && (
                &self.top_parent,
                &self.top_kids_ptr,
                &self.top_kids,
                &self.top_acc_off,
            ) == (&o.top_parent, &o.top_kids_ptr, &o.top_kids, &o.top_acc_off)
            && (
                &self.pull_ptr,
                &self.pull,
                self.chain,
                self.subtree_work,
                self.cfg,
            ) == (&o.pull_ptr, &o.pull, o.chain, o.subtree_work, o.cfg)
    }

    fn describe(&self) -> String {
        let entries = |s: u32| self.val_rng[s as usize].1 - self.val_rng[s as usize].0;
        let sub: Vec<usize> = (self.subtrees.iter())
            .map(|st| st.nodes.iter().map(|&s| entries(s)).sum())
            .collect();
        let sub_max = sub.iter().copied().max().unwrap_or(0);
        let top_work = self.nodes_work(&self.top);
        let path = self.critical_path();
        let critical = self.nodes_work(&path.iter().map(|&t| self.top[t]).collect::<Vec<_>>());
        let (mut tri, mut off, mut wide) = (0usize, 0usize, Vec::new());
        for &t in &path {
            let nd = self.view(self.top[t]);
            tri += nd.w * (nd.w + 1) / 2;
            off += nd.w * nd.m;
            if nd.w >= PANEL_BLOCK {
                wide.push((nd.w, nd.m));
            }
        }
        let slots: usize = self.subtrees.iter().map(|st| st.ext.len()).sum();
        let big = self.top.iter().copied().max_by_key(|&s| entries(s));
        let big = big.map_or(String::new(), |s| {
            let nd = self.view(s);
            format!(
                " largest ancestor {} entries (w={} m={})",
                entries(s),
                nd.w,
                nd.m
            )
        });
        format!(
            "solve layout: n={} chain={} entries={} subtrees={} entries={} (max {} mean {:.0}) \
             ancestors={} entries={} critical path={} \
             (triangles {tri}, rows below {off}, wide nodes (w, m) {wide:?}) slots={slots}{big}",
            self.n,
            self.chain,
            self.subtree_work + top_work,
            self.subtrees.len(),
            self.subtree_work,
            sub_max,
            self.subtree_work as f64 / sub.len().max(1) as f64,
            self.top.len(),
            top_work,
            critical,
        )
    }

    fn critical_path(&self) -> Vec<usize> {
        let entries = |s: u32| self.val_rng[s as usize].1 - self.val_rng[s as usize].0;
        let mut path = vec![0usize; self.top.len()];
        let mut next = vec![NONE; self.top.len()];
        for ti in 0..self.top.len() {
            let kids = &self.top_kids[self.top_kids_ptr[ti]..self.top_kids_ptr[ti + 1]];
            debug_assert!(kids.iter().all(|&k| (k as usize) < ti));
            if let Some(&k) = kids.iter().max_by_key(|&&k| path[k as usize]) {
                next[ti] = k;
                path[ti] = path[k as usize];
            }
            path[ti] += entries(self.top[ti]);
        }
        let mut chain = Vec::new();
        let mut at = (0..self.top.len() as u32).max_by_key(|&t| path[t as usize]);
        while let Some(t) = at.filter(|&t| t != NONE) {
            chain.push(t as usize);
            at = Some(next[t as usize]);
        }
        chain
    }

    // https://github.com/milanofthe/rslab/issues/289
    fn node_chunks(&self, par: bool, rows: usize, depth: usize, nr: usize) -> usize {
        let whole = usize::from(rows > 0);
        if !par {
            return whole;
        }
        let by_work = (rows * depth * nr).div_ceil(self.cfg.gemm_task.max(1));
        by_work.min(rows / chunk_align(nr)).max(whole)
    }

    #[inline]
    pub(super) fn view(&self, s: u32) -> NodeView<'_, T> {
        let s = s as usize;
        let c0 = self.sn_col[s] as usize;
        let w = self.sn_col[s + 1] as usize - c0;
        let r0 = self.row_ptr[s];
        let m = self.row_ptr[s + 1] - r0;
        let (v0, v1) = self.val_rng[s];
        NodeView {
            c0,
            w,
            r0,
            m,
            lay: Layout::new(w, m),
            panel: &self.vals[v0..v1],
            diag_inv: self.diag_inv.get(c0..c0 + w).unwrap_or(&[]),
        }
    }

    #[cfg(test)]
    fn node(&self, s: u32) -> (usize, usize, usize, usize, usize, &[T]) {
        let v = self.view(s);
        (v.c0, v.w, v.r0, v.m, v.w + v.m, v.panel)
    }

    fn in_pool<R: Send>(par: bool, f: impl FnOnce() -> R + Send) -> R {
        match par {
            true => rspool::enter(rspool::Work::ns(f64::INFINITY), f),
            false => f(),
        }
    }

    fn each<A: Sync, S: Send>(
        par: bool,
        items: &[A],
        scratch: &mut [S],
        f: impl Fn(usize, &A, &mut S) + Sync + Send,
    ) {
        if par {
            crate::parallel::zip_mut(items, scratch, rspool::Work::ns(f64::INFINITY), f);
        } else {
            for (i, (a, s)) in items.iter().zip(scratch.iter_mut()).enumerate() {
                f(i, a, s);
            }
        }
    }

    fn nodes_work(&self, nodes: &[u32]) -> usize {
        (nodes.iter())
            .map(|&s| self.val_rng[s as usize].1 - self.val_rng[s as usize].0)
            .sum()
    }

    // https://github.com/milanofthe/rslab/issues/289
    pub(crate) fn sweep<R: Send>(
        &self,
        work: &mut PlanWork<T>,
        nr: usize,
        sweep: impl FnOnce(&mut PlanWork<T>) -> R + Send,
    ) -> R {
        work.fit(self.subtrees.len());
        let threads = rspool::threads();
        let tile = nr.clamp(1, SOLVE_RHS_TILE);
        let at = self.timed.next(tile, threads);
        work.parallel = at == 1;
        rsprobe::trace!(
            "sweep nr={nr} threads={threads} -> {}",
            if work.parallel { "pool" } else { "here" }
        );
        let started = rsprobe::Instant::now();
        let r = Self::in_pool(work.parallel, || sweep(work));
        let ns = started.elapsed().as_nanos() as u64 / nr.div_ceil(SOLVE_RHS_TILE).max(1) as u64;
        self.timed.record(tile, at, ns, threads);
        r
    }

    #[allow(clippy::too_many_arguments)]
    fn fwd_node_gemm(
        &self,
        s: u32,
        nr: usize,
        y: &mut [T],
        acc: &mut [T],
        par: bool,
        t: &mut Vec<T>,
    ) {
        let nd = self.view(s);
        self.fwd_node_view(&nd, nr, &mut y[nd.c0 * nr..(nd.c0 + nd.w) * nr], par, t);
        if nd.m == 0 {
            return;
        }
        let rows = &self.rows[nd.r0..nd.r0 + nd.m];
        let slots = &self.ext_slot[nd.r0..nd.r0 + nd.m];
        let _s = rsprobe::scope!(TRACE, "scatter");
        scatter_rows(y, acc, &t[..nd.m * nr], rows, slots, nr);
    }

    pub(super) fn fwd_node_core(&self, s: u32, nr: usize, yb: &mut [T], par: bool, t: &mut Vec<T>) {
        self.fwd_node_view(&self.view(s), nr, yb, par, t);
    }

    fn fwd_node_view(
        &self,
        nd: &NodeView<'_, T>,
        nr: usize,
        yb: &mut [T],
        par: bool,
        t: &mut Vec<T>,
    ) {
        for blk @ (jb, je, _, _) in nd.lay.blocks() {
            nd.tri_block::<false>(&mut yb[jb * nr..je * nr], blk, nr);
            if je < nd.w {
                if par {
                    let own = self.node_chunks(true, nd.w - je, je - jb, nr);
                    let yp = Shared(yb.as_mut_ptr(), yb.len());
                    run_chunks(own, |i| {
                        let r = chunk_rows(i, own, nd.w - je, nr);
                        // SAFETY: a chunk writes its own rows of `yb` (below `je`); the
                        // block's solved rows `jb..je` and the panel are only read.
                        unsafe { nd.fwd_own(yp.ptr(), blk, je + r.start..je + r.end, nr) }
                    });
                } else {
                    let _s = rsprobe::scope!(TRACE, "product");
                    // SAFETY: writes rows `je..nd.w`, reads `jb..je`.
                    unsafe { nd.fwd_own(yb.as_mut_ptr(), blk, je..nd.w, nr) };
                }
            }
        }
        if nd.m == 0 {
            return;
        }
        grow(t, nd.m * nr);
        if par {
            let below = self.node_chunks(true, nd.m, nd.w, nr);
            let (yp, tp) = (
                Shared(yb.as_mut_ptr(), yb.len()),
                Shared(t.as_mut_ptr(), t.len()),
            );
            run_chunks(below, |i| {
                let r = chunk_rows(i, below, nd.m, nr);
                for (b, (jb, je, _, _)) in nd.lay.blocks().enumerate() {
                    // SAFETY: a chunk writes its own rows of `t`; the solved rows of `yb`
                    // and the panel are only read.
                    unsafe { nd.fwd_below(tp.ptr(), yp.ptr(), jb, je, r.clone(), nr, b > 0) }
                }
            });
        } else {
            let _s = rsprobe::scope!(TRACE, "product");
            for (b, (jb, je, _, _)) in nd.lay.blocks().enumerate() {
                // SAFETY: writes `t[..nd.m * nr]`, reads `yb` and `panel`.
                unsafe { nd.fwd_below(t.as_mut_ptr(), yb.as_ptr(), jb, je, 0..nd.m, nr, b > 0) };
            }
        }
    }

    fn bwd_node_gemm(&self, s: u32, nr: usize, x: &mut [T], par: bool, g: &mut Vec<T>) {
        let nd = self.view(s);
        if nd.m > 0 {
            let _s = rsprobe::scope!(TRACE, "gather");
            grow(g, nd.m * nr);
            gather_rows(&mut g[..nd.m * nr], x, &self.rows[nd.r0..nd.r0 + nd.m], nr);
        }
        let xb = &mut x[nd.c0 * nr..(nd.c0 + nd.w) * nr];
        if nd.m > 0 {
            if par {
                let xp = Shared(xb.as_mut_ptr(), xb.len());
                let count = self.node_chunks(true, nd.w, nd.m, nr);
                run_chunks(count, |q| {
                    let r = chunk_rows(q, count, nd.w, nr);
                    // SAFETY: the chunk writes its own rows of the node; the panel and
                    // the gathered rows are only read.
                    unsafe { nd.bwd_off(xp.ptr(), g.as_ptr(), r, nr) }
                });
            } else {
                let _s = rsprobe::scope!(TRACE, "product");
                // SAFETY: writes `xb`, reads `g` and `panel`.
                unsafe { nd.bwd_off(xb.as_mut_ptr(), g.as_ptr(), 0..nd.w, nr) };
            }
        }
        for blk @ (jb, je, _, _) in nd.lay.blocks().rev() {
            if je < nd.w {
                if par {
                    let xp = Shared(xb.as_mut_ptr(), xb.len());
                    let count = self.node_chunks(true, je - jb, nd.w - je, nr);
                    run_chunks(count, |q| {
                        let rows = tile_chunk_rows(q, count, jb, je, nr);
                        // SAFETY: the chunk writes its own rows of `jb..je`, rows `je..w`
                        // are read: disjoint.
                        unsafe { nd.bwd_in(xp.ptr(), blk, rows, nr) }
                    });
                } else {
                    let _s = rsprobe::scope!(TRACE, "product");
                    // SAFETY: writes rows `jb..je`, reads `je..nd.w`.
                    unsafe { nd.bwd_in(xb.as_mut_ptr(), blk, jb..je, nr) };
                }
            }
            nd.tri_block::<true>(&mut xb[jb * nr..je * nr], blk, nr);
        }
    }

    pub(crate) fn solve_block_inner(
        &self,
        f: &LdltPivots<T>,
        y: &mut [T],
        nr: usize,
        work: &mut PlanWork<T>,
    ) -> Result<(), RslabError> {
        debug_assert_eq!(y.len(), self.n * nr);
        self.forward_block(nr, y, work);
        {
            let _s = rsprobe::scope!(DEBUG, "diagonal");
            solve_diagonal_par(f, y, nr, work.parallel)?;
        }
        self.backward_block(nr, y, work);
        Ok(())
    }

    pub(crate) fn forward_block(&self, nr: usize, y: &mut [T], work: &mut PlanWork<T>) {
        let _s = rsprobe::scope!(DEBUG, "forward");
        if self.chain {
            for &s in &self.top {
                self.fwd_node_gemm(s, nr, y, &mut [], work.parallel, &mut work.top_acc);
            }
            return;
        }
        let shared = Shared(y.as_mut_ptr(), y.len());
        let par = work.parallel;
        let scratch = &mut work.subtrees[..self.subtrees.len()];
        {
            let _s = rsprobe::scope!(DEBUG, "subtrees");
            Self::each(par, &self.subtrees, scratch, |_, st, sc| {
                grow(&mut sc.acc, st.ext.len() * nr);
                // SAFETY: see `Shared`.
                let yv = unsafe { shared.slice() };
                for &s in &st.nodes {
                    self.fwd_node_gemm(s, nr, yv, &mut sc.acc, false, &mut sc.t);
                }
            });
        }
        if !self.top.is_empty() {
            if work.parallel {
                let _s = rsprobe::scope!(DEBUG, "ancestors");
                self.forward_dag(nr, y, work);
            } else {
                {
                    let _s = rsprobe::scope!(DEBUG, "reduce");
                    for (st, sc) in self.subtrees.iter().zip(&work.subtrees) {
                        sub_indexed(y, &sc.acc[..st.ext.len() * nr], &st.ext, 0, nr);
                    }
                }
                let _s = rsprobe::scope!(DEBUG, "ancestors");
                for &s in &self.top {
                    self.fwd_node_gemm(s, nr, y, &mut [], false, &mut work.top_acc);
                }
            }
        }
    }

    pub(crate) fn backward_block(&self, nr: usize, y: &mut [T], work: &mut PlanWork<T>) {
        let _s = rsprobe::scope!(DEBUG, "backward");
        if self.chain {
            for &s in self.top.iter().rev() {
                self.bwd_node_gemm(s, nr, y, work.parallel, &mut work.top_acc);
            }
            return;
        }
        if !self.top.is_empty() {
            let _s = rsprobe::scope!(DEBUG, "ancestors");
            if work.parallel {
                self.backward_dag(nr, y, work);
            } else {
                for &s in self.top.iter().rev() {
                    self.bwd_node_gemm(s, nr, y, false, &mut work.top_acc);
                }
            }
        }
        let _s = rsprobe::scope!(DEBUG, "subtrees");
        let shared = Shared(y.as_mut_ptr(), y.len());
        let par = work.parallel;
        let scratch = &mut work.subtrees[..self.subtrees.len()];
        Self::each(par, &self.subtrees, scratch, |_, st, sc| {
            // SAFETY: see `Shared`.
            let xv = unsafe { shared.slice() };
            for &s in st.nodes.iter().rev() {
                self.bwd_node_gemm(s, nr, xv, false, &mut sc.g);
            }
        });
    }
}

#[derive(Clone, Copy)]
pub(super) struct NodeView<'a, T> {
    pub c0: usize,
    pub w: usize,
    pub r0: usize,
    pub m: usize,
    pub lay: Layout,
    pub panel: &'a [T],
    pub diag_inv: &'a [T],
}

impl<'a, T: Scalar> NodeView<'a, T> {
    #[inline]
    pub(super) fn block(&self, b: usize) -> (usize, usize, usize, usize) {
        self.lay.blocks().nth(b).unwrap_or((0, 0, 0, 0))
    }

    #[inline(always)]
    pub(super) fn tri_block<const UPPER: bool>(
        &self,
        v: &mut [T],
        (jb, je, off, ld): (usize, usize, usize, usize),
        nr: usize,
    ) {
        let diag = self.diag_inv.get(jb..je).unwrap_or(&[]);
        tri_block::<T, UPPER>(v, &self.panel[off..], diag, ld, nr, je - jb);
    }

    #[inline(always)]
    pub(super) unsafe fn fwd_own(
        &self,
        y: *mut T,
        (jb, je, off, ld): (usize, usize, usize, usize),
        rows: std::ops::Range<usize>,
        nr: usize,
    ) {
        debug_assert!(rows.start >= je);
        rhs_gemm::<T, false, true>(
            rows.len(),
            nr,
            je - jb,
            y.add(rows.start * nr),
            true,
            self.panel.as_ptr().add(off + rows.start - jb),
            ld,
            y.add(jb * nr),
        );
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(super) unsafe fn fwd_below(
        &self,
        t: *mut T,
        y: *const T,
        jb: usize,
        je: usize,
        rows: std::ops::Range<usize>,
        nr: usize,
        add: bool,
    ) {
        rhs_gemm::<T, false, false>(
            rows.len(),
            nr,
            je - jb,
            t.add(rows.start * nr),
            add,
            self.panel
                .as_ptr()
                .add(self.lay.rect() + jb * self.m + rows.start),
            self.m,
            y.add(jb * nr),
        );
    }

    #[inline(always)]
    pub(super) unsafe fn bwd_off(
        &self,
        x: *mut T,
        g: *const T,
        rows: std::ops::Range<usize>,
        nr: usize,
    ) {
        rhs_gemm::<T, true, true>(
            rows.len(),
            nr,
            self.m,
            x.add(rows.start * nr),
            true,
            self.panel
                .as_ptr()
                .add(self.lay.rect() + rows.start * self.m),
            self.m,
            g,
        );
    }

    #[inline(always)]
    pub(super) unsafe fn bwd_in(
        &self,
        x: *mut T,
        (jb, je, off, ld): (usize, usize, usize, usize),
        rows: std::ops::Range<usize>,
        nr: usize,
    ) {
        debug_assert!(jb <= rows.start && rows.end <= je);
        rhs_gemm::<T, true, true>(
            rows.len(),
            nr,
            self.w - je,
            x.add(rows.start * nr),
            true,
            self.panel
                .as_ptr()
                .add(off + je - jb + (rows.start - jb) * ld),
            ld,
            x.add(je * nr),
        );
    }
}

#[inline(always)]
fn sub_assign<T: Scalar>(y: &mut [T], x: &[T]) {
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi = *yi - xi;
    }
}

#[inline(always)]
fn add_assign<T: Scalar>(y: &mut [T], x: &[T]) {
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi = *yi + xi;
    }
}

#[inline(always)]
fn gather_fixed<T: Scalar, const W: usize>(dst: &mut [T], src: &[T], rows: &[u32]) {
    for (d, &r) in dst.as_chunks_mut::<W>().0.iter_mut().zip(rows) {
        let base = r as usize * W;
        d.copy_from_slice(&src[base..base + W]);
    }
}

#[inline(always)]
pub(super) fn gather_rows<T: Scalar>(dst: &mut [T], src: &[T], rows: &[u32], nr: usize) {
    match nr {
        1 => {
            for (d, &r) in dst.iter_mut().zip(rows) {
                *d = src[r as usize];
            }
        }
        2 => gather_fixed::<T, 2>(dst, src, rows),
        4 => gather_fixed::<T, 4>(dst, src, rows),
        8 => gather_fixed::<T, 8>(dst, src, rows),
        _ => {
            for (d, &r) in dst.chunks_exact_mut(nr).zip(rows) {
                let base = r as usize * nr;
                d.copy_from_slice(&src[base..base + nr]);
            }
        }
    }
}

#[inline(always)]
fn sub_indexed_fixed<T: Scalar, const W: usize>(y: &mut [T], src: &[T], rows: &[u32], base_r: u32) {
    for (s, &r) in src.as_chunks::<W>().0.iter().zip(rows) {
        let i = (r - base_r) as usize * W;
        let dst = &mut y[i..i + W];
        for c in 0..W {
            dst[c] = dst[c] - s[c];
        }
    }
}

#[inline(always)]
pub(super) fn sub_indexed<T: Scalar>(y: &mut [T], src: &[T], rows: &[u32], base_r: u32, nr: usize) {
    match nr {
        1 => {
            for (&s, &r) in src.iter().zip(rows) {
                let i = (r - base_r) as usize;
                y[i] = y[i] - s;
            }
        }
        2 => sub_indexed_fixed::<T, 2>(y, src, rows, base_r),
        4 => sub_indexed_fixed::<T, 4>(y, src, rows, base_r),
        8 => sub_indexed_fixed::<T, 8>(y, src, rows, base_r),
        _ => {
            for (s, &r) in src.chunks_exact(nr).zip(rows) {
                let i = (r - base_r) as usize * nr;
                sub_assign(&mut y[i..i + nr], s);
            }
        }
    }
}

#[inline(always)]
fn scatter_fixed<T: Scalar, const W: usize>(
    y: &mut [T],
    acc: &mut [T],
    t: &[T],
    rows: &[u32],
    slots: &[u32],
) {
    for ((ti, &row), &sl) in t.as_chunks::<W>().0.iter().zip(rows).zip(slots) {
        if sl == NONE {
            let r = row as usize * W;
            let dst = &mut y[r..r + W];
            for c in 0..W {
                dst[c] = dst[c] - ti[c];
            }
        } else {
            let a = (sl & !FIRST_WRITE) as usize * W;
            let to = &mut acc[a..a + W];
            if sl & FIRST_WRITE != 0 {
                to.copy_from_slice(ti);
            } else {
                for c in 0..W {
                    to[c] = to[c] + ti[c];
                }
            }
        }
    }
}

#[inline(always)]
fn scatter_rows<T: Scalar>(
    y: &mut [T],
    acc: &mut [T],
    t: &[T],
    rows: &[u32],
    slots: &[u32],
    nr: usize,
) {
    match nr {
        1 => scatter_fixed::<T, 1>(y, acc, t, rows, slots),
        2 => scatter_fixed::<T, 2>(y, acc, t, rows, slots),
        4 => scatter_fixed::<T, 4>(y, acc, t, rows, slots),
        8 => scatter_fixed::<T, 8>(y, acc, t, rows, slots),
        _ => {
            for ((ti, &row), &sl) in t.chunks_exact(nr).zip(rows).zip(slots) {
                if sl == NONE {
                    let r = row as usize * nr;
                    sub_assign(&mut y[r..r + nr], ti);
                } else {
                    let a = (sl & !FIRST_WRITE) as usize * nr;
                    let to = &mut acc[a..a + nr];
                    if sl & FIRST_WRITE != 0 {
                        to.copy_from_slice(ti);
                    } else {
                        add_assign(to, ti);
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn tri_step<T: Scalar, const UPPER: bool, const W: usize>(
    v: &mut [T],
    panel: &[T],
    diag_inv: &[T],
    ld: usize,
    nr: usize,
    c0: usize,
    k: usize,
) {
    if UPPER {
        tri_up_tile::<T, W>(v, panel, diag_inv, ld, nr, c0, k);
    } else {
        tri_tile::<T, W>(v, panel, diag_inv, ld, nr, c0, k);
    }
}

#[inline(always)]
fn tile_cols<T>(
    panel: &[T],
    ld: usize,
    k: usize,
    rows: std::ops::Range<usize>,
) -> [&[T]; TILE_ROWS] {
    std::array::from_fn(|r| &panel[(k + r) * ld + rows.start..(k + r) * ld + rows.end])
}

#[inline(always)]
fn load_tile<T: Scalar, const W: usize>(
    v: &[T],
    row: usize,
    nr: usize,
    c0: usize,
) -> [[T; W]; TILE_ROWS] {
    let mut x = [[T::zero(); W]; TILE_ROWS];
    for r in 0..TILE_ROWS {
        x[r].copy_from_slice(&v[(row + r) * nr + c0..(row + r) * nr + c0 + W]);
    }
    x
}

#[inline(always)]
fn store_tile<T: Scalar, const W: usize>(
    v: &mut [T],
    row: usize,
    nr: usize,
    c0: usize,
    x: &[[T; W]; TILE_ROWS],
) {
    for r in 0..TILE_ROWS {
        v[(row + r) * nr + c0..(row + r) * nr + c0 + W].copy_from_slice(&x[r]);
    }
}

// https://github.com/milanofthe/rslab/issues/289
#[inline(always)]
pub(super) fn tri_block<T: Scalar, const UPPER: bool>(
    v: &mut [T],
    panel: &[T],
    diag_inv: &[T],
    ld: usize,
    nr: usize,
    k: usize,
) {
    let _s = rsprobe::scope!(TRACE, "triangle");
    let wide = 2 * SOLVE_RHS_TILE;
    let mut c0 = 0;
    while c0 < nr {
        let rem = nr - c0;
        let w = if !T::COMPLEX && rem >= wide {
            wide
        } else {
            rem.min(SOLVE_RHS_TILE)
        };
        match w {
            8 => tri_step::<T, UPPER, 8>(v, panel, diag_inv, ld, nr, c0, k),
            4 => tri_step::<T, UPPER, 4>(v, panel, diag_inv, ld, nr, c0, k),
            3 => tri_step::<T, UPPER, 3>(v, panel, diag_inv, ld, nr, c0, k),
            2 => tri_step::<T, UPPER, 2>(v, panel, diag_inv, ld, nr, c0, k),
            _ => tri_step::<T, UPPER, 1>(v, panel, diag_inv, ld, nr, c0, k),
        }
        c0 += w;
    }
}

#[inline(always)]
fn tri_tile<T: Scalar, const W: usize>(
    v: &mut [T],
    panel: &[T],
    diag_inv: &[T],
    ld: usize,
    nr: usize,
    c0: usize,
    n: usize,
) {
    let has_diag = !diag_inv.is_empty();
    let mut k = 0;
    while k + TILE_ROWS <= n {
        let mut x = load_tile::<T, W>(v, k, nr, c0);
        for r in 0..TILE_ROWS {
            if has_diag {
                let d = diag_inv[k + r];
                x[r].iter_mut().for_each(|a| *a = *a * d);
            }
            let col = &panel[(k + r) * ld..];
            let xr = x[r];
            for j in r + 1..TILE_ROWS {
                let l = col[k + j];
                for (a, &b) in x[j].iter_mut().zip(&xr) {
                    *a = *a - l * b;
                }
            }
        }
        store_tile(v, k, nr, c0, &x);
        let start = k + TILE_ROWS;
        let [c0p, c1p, c2p, c3p] = tile_cols(panel, ld, k, start..n);
        let [x0, x1, x2, x3] = x;
        if W == 1 && nr == 1 {
            let (s0, s1, s2, s3) = (x0[0], x1[0], x2[0], x3[0]);
            for (q, dst) in v[start..n].iter_mut().enumerate() {
                *dst = *dst - c0p[q] * s0 - c1p[q] * s1 - c2p[q] * s2 - c3p[q] * s3;
            }
        } else {
            for (q, row) in v[start * nr..n * nr].chunks_exact_mut(nr).enumerate() {
                let (l0, l1, l2, l3) = (c0p[q], c1p[q], c2p[q], c3p[q]);
                let vi = &mut row[c0..c0 + W];
                for c in 0..W {
                    vi[c] = vi[c] - l0 * x0[c] - l1 * x1[c] - l2 * x2[c] - l3 * x3[c];
                }
            }
        }
        k = start;
    }
    while k < n {
        let mut xk = [T::zero(); W];
        xk.copy_from_slice(&v[k * nr + c0..k * nr + c0 + W]);
        if has_diag {
            let d = diag_inv[k];
            xk.iter_mut().for_each(|a| *a = *a * d);
        }
        v[k * nr + c0..k * nr + c0 + W].copy_from_slice(&xk);
        let col = &panel[k * ld..];
        for i in k + 1..n {
            let l = col[i];
            let vi = &mut v[i * nr + c0..i * nr + c0 + W];
            for (a, &b) in vi.iter_mut().zip(&xk) {
                *a = *a - l * b;
            }
        }
        k += 1;
    }
}

#[inline(always)]
fn tri_up_tile<T: Scalar, const W: usize>(
    v: &mut [T],
    block: &[T],
    diag_inv: &[T],
    ld: usize,
    nr: usize,
    c0: usize,
    n: usize,
) {
    let has_diag = !diag_inv.is_empty();
    let mut end = n;
    while end >= TILE_ROWS {
        let k0 = end - TILE_ROWS;
        let [mut a0, mut a1, mut a2, mut a3] = load_tile::<T, W>(v, k0, nr, c0);
        let [c0p, c1p, c2p, c3p] = tile_cols(block, ld, k0, end..n);
        for (q, row) in v[end * nr..n * nr].chunks_exact(nr).enumerate() {
            let vi = &row[c0..c0 + W];
            let (l0, l1, l2, l3) = (c0p[q], c1p[q], c2p[q], c3p[q]);
            for (c, &x) in vi.iter().enumerate() {
                a0[c] = a0[c] - l0 * x;
                a1[c] = a1[c] - l1 * x;
                a2[c] = a2[c] - l2 * x;
                a3[c] = a3[c] - l3 * x;
            }
        }
        let mut acc = [a0, a1, a2, a3];
        for r in (0..TILE_ROWS).rev() {
            let col = &block[(k0 + r) * ld..];
            for i in r + 1..TILE_ROWS {
                let l = col[k0 + i];
                let xi = acc[i];
                for (a, &b) in acc[r].iter_mut().zip(&xi) {
                    *a = *a - l * b;
                }
            }
            if has_diag {
                let d = diag_inv[k0 + r];
                acc[r].iter_mut().for_each(|a| *a = *a * d);
            }
        }
        store_tile(v, k0, nr, c0, &acc);
        end = k0;
    }
    for k in (0..end).rev() {
        let mut acc = [T::zero(); W];
        acc.copy_from_slice(&v[k * nr + c0..k * nr + c0 + W]);
        let col = &block[k * ld..];
        for i in k + 1..n {
            let l = col[i];
            let vi = &v[i * nr + c0..i * nr + c0 + W];
            for (a, &x) in acc.iter_mut().zip(vi) {
                *a = *a - l * x;
            }
        }
        if has_diag {
            let d = diag_inv[k];
            acc.iter_mut().for_each(|a| *a = *a * d);
        }
        v[k * nr + c0..k * nr + c0 + W].copy_from_slice(&acc);
    }
}

fn chunk_align(nr: usize) -> usize {
    if nr == 1 {
        SOLVE_GEMV_ROWS
    } else {
        2
    }
}

fn chunk_rows(i: usize, count: usize, rows: usize, nr: usize) -> std::ops::Range<usize> {
    let align = chunk_align(nr);
    let units = rows / align;
    let at = |c: usize| {
        if c >= count {
            rows
        } else {
            c * units / count * align
        }
    };
    at(i)..at(i + 1)
}

#[inline]
pub(super) fn tile_chunk_rows(
    q: usize,
    count: usize,
    jb: usize,
    je: usize,
    nr: usize,
) -> std::ops::Range<usize> {
    let r = chunk_rows(q, count, je - jb, nr);
    jb + r.start..jb + r.end
}

fn run_chunks(count: usize, f: impl Fn(usize) + Sync + Send) {
    let _s = rsprobe::scope!(TRACE, "product");
    rsprobe::add!(TRACE, "chunks", count);
    if count > 1 {
        rspool::Work::ns(f64::INFINITY).run(count, &f);
    } else {
        (0..count).for_each(f);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn rhs_gemm<T: Scalar, const TRANS_A: bool, const SUB: bool>(
    m: usize,
    nr: usize,
    k: usize,
    dst: *mut T,
    read_dst: bool,
    lhs: *const T,
    ld: usize,
    rhs: *const T,
) {
    let (lhs_cs, lhs_rs) = if TRANS_A {
        (1, ld as isize)
    } else {
        (ld as isize, 1)
    };
    let beta = if SUB { T::from_real(-1.0) } else { T::one() };
    crate::dense::gemm_backend::gemm(
        m,
        nr,
        k,
        dst,
        1,
        nr as isize,
        read_dst,
        lhs,
        lhs_cs,
        lhs_rs,
        rhs,
        1,
        nr as isize,
        T::one(),
        beta,
        false,
        false,
        false,
        gemm::Parallelism::None,
    );
}

fn solve_diagonal_par<T: Scalar>(
    f: &LdltPivots<T>,
    y: &mut [T],
    nr: usize,
    par: bool,
) -> Result<(), RslabError> {
    if f.singular {
        return Err(RslabError::NumericallyRankDeficient);
    }
    if !par || f.n == 0 {
        return solve_diagonal(f, y, nr, 0..f.n);
    }
    let pieces = rspool::threads().max(1);
    let step = f.n.div_ceil(pieces).max(1);
    let snap = |k: usize| {
        let k = k.min(f.n);
        if k > 0 && k < f.n && f.two_by_two[k - 1] {
            k + 1
        } else {
            k
        }
    };
    let work = rspool::Work::of((f.n * nr) as f64, DIAG_RATE.of::<T>());
    let shared = Shared(y.as_mut_ptr(), y.len());
    rspool::ranges(pieces, work, |r| {
        let lo = snap(r.start * step);
        let hi = snap(r.end * step);
        if lo < hi {
            // SAFETY: snapped ranges are disjoint and never split a 2x2 pivot.
            let slice = unsafe {
                std::slice::from_raw_parts_mut(shared.ptr().add(lo * nr), (hi - lo) * nr)
            };
            let _ = solve_diagonal(f, slice, nr, lo..hi);
        }
    });
    Ok(())
}

fn solve_diagonal<T: Scalar>(
    f: &LdltPivots<T>,
    y: &mut [T],
    nr: usize,
    cols: std::ops::Range<usize>,
) -> Result<(), RslabError> {
    if f.singular {
        return Err(RslabError::NumericallyRankDeficient);
    }
    if nr == 1 {
        let mut k = cols.start;
        while k < cols.end {
            let row = k - cols.start;
            if f.two_by_two[k] {
                debug_assert!(
                    k + 1 < cols.end,
                    "2x2 pivot at column {k} crosses the range end"
                );
                let (i11, i21, i22) = (f.d_inv_diag[k], f.d_inv_subdiag[k], f.d_inv_diag[k + 1]);
                let (z0, z1) = (y[row], y[row + 1]);
                y[row] = i11 * z0 + i21 * z1;
                y[row + 1] = i21 * z0 + i22 * z1;
                k += 2;
            } else {
                y[row] = y[row] * f.d_inv_diag[k];
                k += 1;
            }
        }
        return Ok(());
    }
    let mut k = cols.start;
    while k < cols.end {
        let row = (k - cols.start) * nr;
        if f.two_by_two[k] {
            debug_assert!(
                k + 1 < cols.end,
                "2x2 pivot at column {k} crosses the range end"
            );
            let (i11, i21, i22) = (f.d_inv_diag[k], f.d_inv_subdiag[k], f.d_inv_diag[k + 1]);
            let (r0, r1) = y[row..row + 2 * nr].split_at_mut(nr);
            for c in 0..nr {
                let (z0, z1) = (r0[c], r1[c]);
                r0[c] = i11 * z0 + i21 * z1;
                r1[c] = i21 * z0 + i22 * z1;
            }
            k += 2;
        } else {
            let dinv = f.d_inv_diag[k];
            for v in &mut y[row..row + nr] {
                *v = *v * dinv;
            }
            k += 1;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::test_constants::{solve_backward_error, U64};
    use crate::test_grid::{grid2d_general, grid2d_lower, grid3d_lower};
    use crate::test_residual::backward_error;
    use crate::{
        CscMatrix, GeneralCsc, LdltSolver, LuSolver, LuSymbolic, OrderingMethod, Settings,
    };

    fn jitter_diag(col_ptr: &[usize], row_idx: &[usize], values: &mut [f64], scale: f64) {
        for j in 0..col_ptr.len() - 1 {
            for e in col_ptr[j]..col_ptr[j + 1] {
                if row_idx[e] == j {
                    values[e] += scale * ((j * 7919) % 13) as f64;
                }
            }
        }
    }

    fn grid(m: usize, shift: f64) -> CscMatrix<f64> {
        let mut a = grid2d_lower(m, 4.0 - shift, -1.0);
        jitter_diag(&a.col_ptr, &a.row_idx, &mut a.values, 0.1);
        a
    }

    fn grid3d(m: usize) -> CscMatrix<f64> {
        let mut a = grid3d_lower(m, 6.0);
        jitter_diag(&a.col_ptr, &a.row_idx, &mut a.values, 0.01);
        a
    }

    fn convdiff(m: usize) -> GeneralCsc<f64> {
        let mut a = grid2d_general(m, 4.0, -1.4, -0.6, -1.0, -1.0);
        jitter_diag(&a.col_ptr, &a.row_idx, &mut a.values, 0.05);
        a
    }

    fn dominant_solve_bound(n: usize) -> f64 {
        let nu = n as f64 * f64::EPSILON / 2.0;
        2.0 * nu / (1.0 - nu)
    }

    #[test]
    fn plan_solve_matches_scalar_kernel_and_solves_alike_on_every_pool() {
        let cases = [
            ("grid 7", grid(7, 0.0), true),
            ("grid 40", grid(40, 0.0), true),
            ("grid 40 indefinite", grid(40, 3.7), false),
            ("grid3d 26", grid3d(26), true),
        ];
        for (name, a, dominant) in &cases {
            let n = a.n;
            let opts = Settings::default().with_ordering(OrderingMethod::MetisND);
            let s = LdltSolver::factor(a, &opts).unwrap();
            let b: Vec<f64> = (0..n).map(|i| ((i * 31) % 17) as f64 - 8.0).collect();
            let x1 = s.solve(&b).unwrap();
            assert!(
                !dominant || backward_error(a, &x1, &b) <= dominant_solve_bound(n),
                "{name}"
            );
            let nrhs = 3;
            let bb: Vec<f64> = (0..n * nrhs)
                .map(|k| ((k * 13) % 11) as f64 - 5.0)
                .collect();
            let xb = s.solve_many(&bb, nrhs).unwrap();
            for c in 0..nrhs {
                let bc = &bb[c * n..(c + 1) * n];
                let omega = backward_error(a, &xb[c * n..(c + 1) * n], bc).max(backward_error(
                    a,
                    &s.solve(bc).unwrap(),
                    bc,
                ));
                assert!(
                    omega <= solve_backward_error(n, U64),
                    "{name} col {c}: {omega:e}"
                );
            }
            for threads in [1usize, 2, 5] {
                let st = crate::test_pool::on(threads, || LdltSolver::factor(a, &opts).unwrap());
                assert!(
                    !dominant
                        || backward_error(a, &st.solve(&b).unwrap(), &b) <= dominant_solve_bound(n)
                );
                assert_eq!(crate::test_pool::on(threads, || s.solve(&b).unwrap()), x1);
                assert_eq!(
                    crate::test_pool::on(threads, || s.solve_many(&bb, nrhs).unwrap()),
                    xb
                );
            }
        }
    }

    #[test]
    fn plan_cuts_the_tree_and_falls_back_off_tree() {
        let s = LdltSolver::factor(&grid(60, 0.0), &Settings::default()).unwrap();
        assert!(s.plan.subtrees.len() > 1 && !s.plan.top.is_empty());

        use super::super::panel::PanelFactor;
        use super::{PlanWork, SolvePlan};
        let factor = PanelFactor {
            n: 3,
            sn_col: vec![0, 1, 2, 3],
            rows: vec![1, 2, 2],
            row_ptr: vec![0, 2, 3, 3],
            val_off: vec![0, 3, 5],
            vals: vec![1.0, 0.5, 0.25, 1.0, -2.0, 1.0],
        };
        let plan =
            SolvePlan::from_panels(factor, &[2, 2, usize::MAX], true, crate::Sweeps::default());
        assert!(plan.subtrees.is_empty());
        let mut work = PlanWork::default();
        let mut y = vec![1.0, 2.5, -0.75];
        plan.sweep(&mut work, 1, |w| plan.forward_block(1, &mut y, w));
        assert_eq!(y, [1.0, 2.0, 3.0]);
        let mut y = vec![2.75, -4.0, 3.0];
        plan.sweep(&mut work, 1, |w| plan.backward_block(1, &mut y, w));
        assert_eq!(y, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn ancestor_tasks_solve_as_the_levels_do() {
        use super::SolvePlan;
        let opts = Settings::default()
            .tuned(|t| {
                t.solve = crate::Sweeps {
                    leaf_subtrees: 4,
                    gemm_task: 1,
                }
            })
            .with_ordering(OrderingMethod::MetisND);
        let nrhs = 64;
        let a = convdiff(80);
        let b: Vec<f64> = (0..a.n).map(|i| ((i * 31) % 17) as f64 - 8.0).collect();
        let bb: Vec<f64> = (0..a.n * nrhs)
            .map(|k| ((k * 13) % 11) as f64 - 5.0)
            .collect();
        let chunked = |p: &SolvePlan<f64>| {
            p.top.iter().any(|&s| {
                let (_, w, _, m, _, _) = p.node(s);
                p.node_chunks(true, m, w, 1) > 1
            })
        };
        let lu = LuSolver::factor(&a, &opts).unwrap();
        assert!(!lu.plan_l.top.is_empty() && !lu.plan_l.chain && chunked(&lu.plan_l));
        let (x1, xb1) = (lu.solve(&b).unwrap(), lu.solve_many(&bb, nrhs).unwrap());

        let g = grid3d(14);
        let gb: Vec<f64> = (0..g.n).map(|i| ((i * 7) % 13) as f64 - 6.0).collect();
        let gbb: Vec<f64> = (0..g.n * nrhs)
            .map(|k| ((k * 5) % 9) as f64 - 4.0)
            .collect();
        let ld = LdltSolver::factor(&g, &opts).unwrap();
        assert!(!ld.plan.top.is_empty() && !ld.plan.chain && chunked(&ld.plan));
        assert!(ld
            .plan
            .top
            .iter()
            .any(|&s| ld.plan.node(s).1 > 2 * crate::constants::PANEL_BLOCK));
        let (g1, gb1) = (ld.solve(&gb).unwrap(), ld.solve_many(&gbb, nrhs).unwrap());

        for t in [2usize, 5, 8] {
            crate::test_pool::on(t, || {
                for _ in 0..3 {
                    assert_eq!(lu.solve(&b).unwrap(), x1);
                    assert_eq!(lu.solve_many(&bb, nrhs).unwrap(), xb1);
                    assert_eq!(ld.solve(&gb).unwrap(), g1);
                    assert_eq!(ld.solve_many(&gbb, nrhs).unwrap(), gb1);
                }
            });
            for plan in [&lu.plan_l, &ld.plan] {
                let ways: Vec<usize> = plan.timed.lock().iter().map(|f| f.ways()).collect();
                assert_eq!(ways, [2, 0, 0, 2]);
            }
        }
    }

    #[test]
    fn lu_plans_solve_thread_invariant_and_refactor_keeps_schedule() {
        let opts = Settings::default().with_ordering(OrderingMethod::MetisND);
        for m in [30usize, 60] {
            let a = convdiff(m);
            let n = a.n;
            let s = LuSolver::factor(&a, &opts).unwrap();
            let b: Vec<f64> = (0..n).map(|i| ((i * 31) % 17) as f64 - 8.0).collect();
            let x1 = s.solve(&b).unwrap();
            assert!(backward_error(&a, &x1, &b) <= solve_backward_error(n, U64));
            let nrhs = 3;
            let bb: Vec<f64> = (0..n * nrhs)
                .map(|k| ((k * 13) % 11) as f64 - 5.0)
                .collect();
            let xb = s.solve_many(&bb, nrhs).unwrap();
            for c in 0..nrhs {
                let bc = &bb[c * n..(c + 1) * n];
                let omega = backward_error(&a, &xb[c * n..(c + 1) * n], bc).max(backward_error(
                    &a,
                    &s.solve(bc).unwrap(),
                    bc,
                ));
                assert!(omega <= solve_backward_error(n, U64));
            }
            let (xr, out) = s
                .solve_refined(&a, &b, &crate::RefinePolicy::steps(2))
                .unwrap();
            assert!(out.steps <= 2 && backward_error(&a, &xr, &b) <= solve_backward_error(n, U64));
            for threads in [1usize, 2, 5] {
                assert_eq!(crate::test_pool::on(threads, || s.solve(&b).unwrap()), x1);
                assert_eq!(
                    crate::test_pool::on(threads, || s.solve_many(&bb, nrhs).unwrap()),
                    xb
                );
                let sa = crate::test_pool::on(threads, || LuSolver::factor(&a, &opts).unwrap());
                let xt = crate::test_pool::on(threads, || sa.solve(&b).unwrap());
                assert!(backward_error(&a, &xt, &b) <= solve_backward_error(n, U64));
            }
        }

        let a = convdiff(60);
        let mut moved = a.clone();
        for j in (0..a.n).step_by(3) {
            for e in a.col_ptr[j]..a.col_ptr[j + 1] {
                if a.row_idx[e] == j {
                    moved.values[e] *= 1e-3;
                }
            }
        }
        let b: Vec<f64> = (0..a.n).map(|i| ((i * 31) % 17) as f64 - 8.0).collect();
        let sym = LuSymbolic::analyze(&a, &opts).unwrap();
        let threads = 4;
        crate::test_pool::on(threads, || {
            let fresh = sym.factor(&moved, &opts).unwrap();
            let x = fresh.solve(&b).unwrap();
            let mut lu = sym.factor(&a, &opts).unwrap();
            lu.solve(&b).unwrap();
            let (rows, shape) = (lu.plan_l.rows.clone(), lu.plan_l.top_parent.as_ptr());
            sym.refactor(&moved, &opts, &mut lu).unwrap();
            assert_ne!(lu.plan_l.rows, rows);
            assert_eq!(lu.plan_l.top_parent.as_ptr(), shape);
            for (kept, new) in [(&lu.plan_l, &fresh.plan_l), (&lu.plan_u, &fresh.plan_u)] {
                assert!(kept.same_schedule(new));
                assert_eq!(kept.timed.next(1, threads), 1);
            }
            assert_eq!(lu.solve(&b).unwrap(), x);
            let ways: Vec<usize> = lu.plan_l.timed.lock().iter().map(|f| f.ways()).collect();
            assert_eq!(ways, [2, 0, 0, 0]);
        });
    }
}
