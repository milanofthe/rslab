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
    IDX32_BYTES, PANEL_BLOCK, SOLVE_BUILD_NODE_BYTES, SOLVE_GEMV_ROWS, SOLVE_RHS_TILE, TILE_ROWS,
    VEC_HEADER_BYTES, WORD_BYTES,
};
use crate::error::RslabError;
use crate::memory::grow;
use crate::numeric::ldlt::LdltPivots;
use crate::numeric::supernodal::panel::{Layout, PanelFactor, PanelStorage};
use crate::scalar::Scalar;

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
    pub(crate) top_levels: Vec<Vec<u32>>,
    top_index: Vec<u32>,
    top_acc_ptr: Vec<Vec<usize>>,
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
    level: Vec<Scratch<T>>,
    apex: Scratch<T>,
    top_acc: Vec<T>,
    dag: dag::DagWork,
    parallel: bool,
}

impl<T> Default for PlanWork<T> {
    fn default() -> Self {
        Self {
            subtrees: Vec::new(),
            level: Vec::new(),
            apex: Scratch::default(),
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

    fn fit(&mut self, subtrees: usize, widest: usize) {
        if self.subtrees.len() < subtrees {
            self.subtrees.resize_with(subtrees, Scratch::default);
        }
        if self.level.len() < widest {
            self.level.resize_with(widest, Scratch::default);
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
    let parent: Vec<u32> = (0..ns)
        .map(|s| match parent[s] {
            p if p != usize::MAX && p < ns && p > s => p as u32,
            _ => NONE,
        })
        .collect();
    let mut children: Vec<Vec<u32>> = vec![Vec::new(); ns];
    for s in 0..ns {
        if parent[s] != NONE {
            children[parent[s] as usize].push(s as u32);
        }
    }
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
        let mut nodes = vec![r];
        let mut stack = vec![r];
        while let Some(s) = stack.pop() {
            for &k in &children[s as usize] {
                nodes.push(k);
                stack.push(k);
            }
        }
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
    let mut depth = vec![0usize; ns];
    let mut level_len: Vec<usize> = Vec::new();
    for s in (0..ns).rev().filter(|&s| is_top[s]) {
        let p = parent[s];
        depth[s] = if p == NONE { 0 } else { depth[p as usize] + 1 };
        if level_len.len() <= depth[s] {
            level_len.resize(depth[s] + 1, 0);
        }
        level_len[depth[s]] += 1;
    }
    let top: Vec<usize> = (0..ns).filter(|&s| is_top[s]).collect();
    let (idx, word, vec) = (IDX32_BYTES, WORD_BYTES, VEC_HEADER_BYTES);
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
    let levels = 2 * level_len.len() * vec
        + (level_len.iter())
            .map(|&l| idx * pushed(l) + word * pushed(l + 1))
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
    let seen_bytes = word * n.div_ceil(u64::BITS as usize);
    let build = sn_of_and_slot_of_bytes + seen_bytes + ns * SOLVE_BUILD_NODE_BYTES;
    let max_ld = (0..ns).map(|s| w[s] + m[s]).max().unwrap_or(0);
    let solve_per_rhs = ext.iter().sum::<usize>()
        + top.iter().map(|&t| m[t]).sum::<usize>()
        + threads.max(1) * 2 * max_ld;
    LayoutSize {
        held: (fixed + subtrees + levels + schedule) as u64,
        build: build as u64,
        solve_per_rhs: solve_per_rhs as u64,
    }
}

/// The supernode of every column.
fn supernode_of(sn_col: &[u32], n: usize) -> Vec<u32> {
    let mut sn_of = vec![0u32; n];
    for (s, c) in sn_col.windows(2).enumerate() {
        sn_of[c[0] as usize..c[1] as usize].fill(s as u32);
    }
    sn_of
}

/// The parent of every supernode in the analysis's tree `supernode_parent`,
/// [`NONE`] for a root or an entry that does not name a later supernode.
fn tree_parent(supernode_parent: &[usize]) -> Vec<u32> {
    let ns = supernode_parent.len();
    (supernode_parent.iter().enumerate())
        .map(|(s, &p)| match p {
            p if p != usize::MAX && p < ns && p > s => p as u32,
            _ => NONE,
        })
        .collect()
}

/// The reciprocal diagonal (empty for a `unit` factor) and the value range
/// of every supernode's panel of `factor`, into the buffers given.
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
        use crate::memory::{nested_bytes, vec_bytes};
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
            + nested_bytes(&self.top_levels)
            + vec_bytes(&self.top_index)
            + nested_bytes(&self.top_acc_ptr)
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
        let mut children: Vec<Vec<u32>> = vec![Vec::new(); ns];
        for s in 0..ns {
            if parent[s] != NONE {
                children[parent[s] as usize].push(s as u32);
            }
        }
        let width = |s: usize| (sn_col[s + 1] - sn_col[s]) as usize;
        let (is_top, leaf_roots) = cut(&parent, &children, cfg.leaf_subtrees, |s| {
            let w = width(s) as u64;
            w * (w + (row_ptr[s + 1] - row_ptr[s]) as u64)
        });

        let mut subtrees: Vec<Subtree> = Vec::with_capacity(leaf_roots.len());
        for &r in &leaf_roots {
            let mut nodes = vec![r];
            let mut stack = vec![r];
            while let Some(s) = stack.pop() {
                for &c in &children[s as usize] {
                    nodes.push(c);
                    stack.push(c);
                }
            }
            nodes.sort_unstable();
            subtrees.push(Subtree {
                nodes,
                ext: Vec::new(),
            });
        }
        let top: Vec<u32> = (0..ns as u32).filter(|&s| is_top[s as usize]).collect();
        let mut depth = vec![0u32; ns];
        for &t in top.iter().rev() {
            let p = parent[t as usize];
            debug_assert!(p == NONE || p > t);
            depth[t as usize] = if p == NONE { 0 } else { depth[p as usize] + 1 };
        }
        let max_depth = top.iter().map(|&t| depth[t as usize]).max().unwrap_or(0) as usize;
        let mut top_levels: Vec<Vec<u32>> =
            vec![Vec::new(); if top.is_empty() { 0 } else { max_depth + 1 }];
        for &t in &top {
            top_levels[depth[t as usize] as usize].push(t);
        }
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
            top_levels,
            top_index: Vec::new(),
            top_acc_ptr: Vec::new(),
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

    /// Place the off-block rows on the shape: every leaf subtree's
    /// accumulator rows (`ext`, ascending), the slot of every off-block row
    /// in its subtree's accumulator or its ancestor's, the first write to a
    /// slot marked. False where a row lies off the path from its supernode to
    /// the root, which the sweeps cannot reduce (then [`sweep_as_chain`](Self::sweep_as_chain)).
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
                if on_path[sn_of[rows[e] as usize] as usize] {
                    ext_slot[e] = (e - r0) as u32 | FIRST_WRITE;
                } else {
                    degenerate = true;
                }
            }
            mark(parent[t as usize], false, &mut on_path);
        }
        !degenerate
    }

    /// The schedule of a structure that is not tree-nested: every supernode
    /// an ancestor of its own level, in one sequential chain.
    fn sweep_as_chain(&mut self) {
        rsprobe::trace!("solve layout: structure not tree-nested, sequential sweeps");
        let ns = self.parent.len() as u32;
        self.subtrees = Vec::new();
        self.top = (0..ns).collect();
        self.top_levels = (0..ns).rev().map(|s| vec![s]).collect();
        self.ext_slot.clear();
        self.ext_slot.resize(self.rows.len(), NONE);
        self.chain = true;
        self.index_top();
        self.pull_runs(&[]);
    }

    /// The ancestors' indices, tree and accumulators, from `top` and
    /// `top_levels`.
    fn index_top(&mut self) {
        let ns = self.parent.len();
        let (top, row_ptr) = (&mut self.top, &self.row_ptr);
        let m = |s: u32| row_ptr[s as usize + 1] - row_ptr[s as usize];
        let mut top_index = vec![NONE; ns];
        for (i, &t) in top.iter().enumerate() {
            top_index[t as usize] = i as u32;
        }
        self.top_acc_ptr = (self.top_levels.iter())
            .map(|level| {
                std::iter::once(0)
                    .chain(level.iter().scan(0usize, |o, &s| {
                        *o += m(s);
                        Some(*o)
                    }))
                    .collect()
            })
            .collect();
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

    /// The runs of accumulator rows every ancestor pulls: per ancestor, its
    /// rows in each leaf subtree's accumulator and in each lower ancestor's,
    /// in the order the level sweeps reduce them.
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
            for level in self.top_levels.iter().rev() {
                for &d in level {
                    let src = (self.subtrees.len() + top_index[d as usize] as usize) as u32;
                    let (r0, r1) = (self.row_ptr[d as usize], self.row_ptr[d as usize + 1]);
                    runs(src, &self.rows[r0..r1], &mut pulls);
                }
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

    /// The schedule without the values and the sweep times, for a test
    /// that compares two plans.
    #[cfg(test)]
    #[allow(clippy::type_complexity)]
    fn schedule(
        &self,
    ) -> (
        (&[u32], &[usize], &[u32], &[u32], &[(usize, usize)], &[u32]),
        (
            &[Subtree],
            &[Vec<u32>],
            &[u32],
            &[Vec<usize>],
            &[u32],
            &[u32],
        ),
        (
            &[u32],
            &[usize],
            &[u32],
            &[usize],
            &[usize],
            &[(u32, u32, u32)],
        ),
        (bool, usize, usize, crate::Sweeps),
    ) {
        (
            (
                &self.sn_col,
                &self.row_ptr,
                &self.rows,
                &self.ext_slot,
                &self.val_rng,
                &self.parent,
            ),
            (
                &self.subtrees,
                &self.top_levels,
                &self.top_index,
                &self.top_acc_ptr,
                &self.top,
                &self.top_roots,
            ),
            (
                &self.top_parent,
                &self.top_kids_ptr,
                &self.top_kids,
                &self.top_acc_off,
                &self.pull_ptr,
                &self.pull,
            ),
            (self.chain, self.subtree_work, self.n, self.cfg),
        )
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
            let (_, w, _, m, _, _) = self.node(self.top[t]);
            tri += w * (w + 1) / 2;
            off += w * m;
            if w >= PANEL_BLOCK {
                wide.push((w, m));
            }
        }
        let widths: Vec<usize> = self.top_levels.iter().map(Vec::len).collect();
        let slots: usize = self.subtrees.iter().map(|st| st.ext.len()).sum();
        let big = self.top.iter().copied().max_by_key(|&s| entries(s));
        let big = big.map_or(String::new(), |s| {
            let (_, w, _, m, _, _) = self.node(s);
            format!(" largest ancestor {} entries (w={w} m={m})", entries(s))
        });
        format!(
            "solve layout: n={} chain={} entries={} subtrees={} entries={} (max {} mean {:.0}) \
             ancestors={} entries={} levels={} widths={widths:?} critical path={} \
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
            self.top_levels.len(),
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
    fn node(&self, s: u32) -> (usize, usize, usize, usize, usize, &[T]) {
        let s = s as usize;
        let c0 = self.sn_col[s] as usize;
        let w = self.sn_col[s + 1] as usize - c0;
        let r0 = self.row_ptr[s];
        let m = self.row_ptr[s + 1] - r0;
        let (v0, v1) = self.val_rng[s];
        let panel = &self.vals[v0..v1];
        (c0, w, r0, m, w + m, panel)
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
        let widest = self.top_levels.iter().map(Vec::len).max().unwrap_or(0);
        work.fit(self.subtrees.len(), widest);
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

    fn flows(&self, work: &PlanWork<T>) -> bool {
        work.parallel && !self.chain && !self.top.is_empty()
    }

    fn top_forward(&self, nr: usize, y: &mut [T], work: &mut PlanWork<T>) {
        let par = work.parallel;
        let nt = rspool::threads();
        let shared = Shared(y.as_mut_ptr(), y.len());
        for (li, level) in self.top_levels.iter().enumerate().rev() {
            let node_par = !par || level.len() >= nt || nt == 1;
            let ptr = &self.top_acc_ptr[li];
            grow(&mut work.top_acc, ptr[level.len()] * nr);
            let accs = Shared(work.top_acc.as_mut_ptr(), work.top_acc.len());
            let sweep = |i: usize, s: u32, y: &mut [T], par: bool, sc: &mut Scratch<T>| {
                // SAFETY: node `i` owns its range of the level's block.
                let acc = unsafe { &mut accs.slice()[ptr[i] * nr..ptr[i + 1] * nr] };
                let _s = rsprobe::scope!(TRACE, "node");
                self.fwd_node_gemm(s, nr, y, acc, par, &mut sc.t);
            };
            if node_par {
                Self::each(par, level, &mut work.level[..level.len()], |i, &s, sc| {
                    // SAFETY: see `Shared`; the node writes only its own
                    // columns, its off-block rows go to its accumulator. A
                    // large node keeps its row tasks inside the level's
                    // (the same arithmetic either way): one large node per
                    // level otherwise ran on one thread while the others
                    // finished their small ones.
                    let yv = unsafe { shared.slice() };
                    sweep(i, s, yv, par, sc);
                });
            } else {
                for (i, &s) in level.iter().enumerate() {
                    sweep(i, s, y, true, &mut work.apex);
                }
            }
            for (i, &s) in level.iter().enumerate() {
                let own = &self.rows[self.row_ptr[s as usize]..self.row_ptr[s as usize + 1]];
                let acc = &work.top_acc[ptr[i] * nr..ptr[i + 1] * nr];
                for (k, &c) in own.iter().enumerate() {
                    sub_assign(
                        &mut y[c as usize * nr..(c as usize + 1) * nr],
                        &acc[k * nr..(k + 1) * nr],
                    );
                }
            }
        }
    }

    fn top_backward(&self, nr: usize, x: &mut [T], work: &mut PlanWork<T>) {
        let par = work.parallel;
        let nt = rspool::threads();
        let shared = Shared(x.as_mut_ptr(), x.len());
        for level in &self.top_levels {
            let node_par = !par || level.len() >= nt || nt == 1;
            let sweep = |s: u32, x: &mut [T], par: bool, sc: &mut Scratch<T>| {
                let _s = rsprobe::scope!(TRACE, "node");
                self.bwd_node_gemm(s, nr, x, par, &mut sc.g);
            };
            if node_par {
                Self::each(par, level, &mut work.level[..level.len()], |_, &s, sc| {
                    // SAFETY: see `Shared`; the node writes only its own
                    // columns and reads final ancestor columns. Its row
                    // tasks nest as in the forward sweep.
                    let xv = unsafe { shared.slice() };
                    sweep(s, xv, par, sc);
                });
            } else {
                for &s in level {
                    sweep(s, x, true, &mut work.apex);
                }
            }
        }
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
        let (c0, w, r0, m, _, _) = self.node(s);
        self.fwd_node_core(s, nr, &mut y[c0 * nr..(c0 + w) * nr], par, t);
        if m == 0 {
            return;
        }
        let rows = &self.rows[r0..r0 + m];
        let slots = &self.ext_slot[r0..r0 + m];
        let _s = rsprobe::scope!(TRACE, "scatter");
        for (i, ti) in t[..m * nr].chunks_exact(nr).enumerate() {
            let sl = slots[i];
            if sl == NONE {
                let r = rows[i] as usize;
                sub_assign(&mut y[r * nr..(r + 1) * nr], ti);
            } else {
                let a = (sl & !FIRST_WRITE) as usize;
                let to = &mut acc[a * nr..(a + 1) * nr];
                if sl & FIRST_WRITE != 0 {
                    to.copy_from_slice(ti);
                } else {
                    add_assign(to, ti);
                }
            }
        }
    }

    pub(super) fn fwd_node_core(&self, s: u32, nr: usize, yb: &mut [T], par: bool, t: &mut Vec<T>) {
        let (c0, w, _, m, _, panel) = self.node(s);
        let lay = Layout::new(w, m);
        let dinv = self.diag_inv.get(c0..c0 + w).unwrap_or(&[]);
        let pp = Shared(panel.as_ptr() as *mut T, panel.len());
        for (jb, je, off, ld) in lay.blocks() {
            let d = dinv.get(jb..je).unwrap_or(&[]);
            {
                let _s = rsprobe::scope!(TRACE, "triangle");
                tri_rows(
                    &mut yb[jb * nr..je * nr],
                    &panel[off..],
                    d,
                    ld,
                    nr,
                    0,
                    je - jb,
                );
            }
            let k = je - jb;
            let own = self.node_chunks(par, w - je, k, nr);
            let yp = Shared(yb.as_mut_ptr(), yb.len());
            run_chunks(own, |i| {
                let r = chunk_rows(i, own, w - je, nr);
                // SAFETY: a chunk writes its own rows of `yb` (below `je`); the
                // block's solved rows `jb..je` and the panel are only read.
                unsafe {
                    fwd_own(
                        yp.ptr(),
                        pp.ptr().add(off),
                        ld,
                        jb,
                        je,
                        je + r.start..je + r.end,
                        nr,
                    )
                }
            });
        }
        if m == 0 {
            return;
        }
        grow(t, m * nr);
        let below = self.node_chunks(par, m, w, nr);
        let (yp, tp) = (
            Shared(yb.as_mut_ptr(), yb.len()),
            Shared(t.as_mut_ptr(), t.len()),
        );
        run_chunks(below, |i| {
            let r = chunk_rows(i, below, m, nr);
            for (b, (jb, je, _, _)) in lay.blocks().enumerate() {
                // SAFETY: a chunk writes its own rows of `t`; the solved rows of `yb`
                // and the panel are only read.
                unsafe {
                    fwd_below(
                        tp.ptr(),
                        pp.ptr().add(lay.rect()),
                        m,
                        jb,
                        je,
                        yp.ptr(),
                        r.clone(),
                        nr,
                        b > 0,
                    )
                }
            }
        });
    }

    fn bwd_node_gemm(&self, s: u32, nr: usize, x: &mut [T], par: bool, g: &mut Vec<T>) {
        let (c0, w, r0, m, _, panel) = self.node(s);
        let lay = Layout::new(w, m);
        let dinv = self.diag_inv.get(c0..c0 + w).unwrap_or(&[]);
        if m > 0 {
            let _s = rsprobe::scope!(TRACE, "gather");
            g.clear();
            for &r in &self.rows[r0..r0 + m] {
                g.extend_from_slice(&x[r as usize * nr..(r as usize + 1) * nr]);
            }
        }
        let xb = &mut x[c0 * nr..(c0 + w) * nr];
        let (pp, gp, xp) = (
            Shared(panel.as_ptr() as *mut T, panel.len()),
            Shared(g.as_mut_ptr(), g.len()),
            Shared(xb.as_mut_ptr(), xb.len()),
        );
        if m > 0 {
            let nb = w.div_ceil(PANEL_BLOCK);
            let last_rows = w - (nb - 1) * PANEL_BLOCK;
            let (full, last) = (
                self.node_chunks(par, PANEL_BLOCK, m, nr),
                self.node_chunks(par, last_rows, m, nr),
            );
            run_chunks((nb - 1) * full + last, |i| {
                let (b, q, count) = match i.checked_sub((nb - 1) * full) {
                    None => (i / full, i % full, full),
                    Some(q) => (nb - 1, q, last),
                };
                let Some((jb, je, _, _)) = lay.blocks().nth(b) else {
                    return;
                };
                let r = chunk_rows(q, count, je - jb, nr);
                // SAFETY: the chunk writes its own rows of the node; the panel and
                // the gathered rows are only read.
                unsafe {
                    bwd_off(
                        xp.ptr(),
                        pp.ptr().add(lay.rect()),
                        m,
                        gp.ptr(),
                        jb + r.start..jb + r.end,
                        nr,
                    )
                }
            });
        }
        for (jb, je, off, ld) in lay.blocks().rev() {
            if je < w {
                let count = self.node_chunks(par, je - jb, w - je, nr);
                run_chunks(count, |q| {
                    let r = chunk_rows(q, count, je - jb, nr);
                    // SAFETY: the chunk writes its own rows of `jb..je`, rows `je..w`
                    // are read: disjoint.
                    unsafe {
                        bwd_in(
                            xp.ptr(),
                            pp.ptr().add(off),
                            ld,
                            w,
                            jb,
                            je,
                            jb + r.start..jb + r.end,
                            nr,
                        )
                    }
                });
            }
            let _s = rsprobe::scope!(TRACE, "triangle");
            tri_up(xb, &panel[off..], dinv, ld, nr, jb, je);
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
            solve_diagonal(f, y, nr, 0..f.n)?;
        }
        self.backward_block(nr, y, work);
        Ok(())
    }

    pub(crate) fn forward_block(&self, nr: usize, y: &mut [T], work: &mut PlanWork<T>) {
        let _s = rsprobe::scope!(DEBUG, "forward");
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
        if self.flows(work) {
            let _s = rsprobe::scope!(DEBUG, "ancestors");
            self.forward_dag(nr, y, work);
        } else {
            {
                let _s = rsprobe::scope!(DEBUG, "reduce");
                for (st, sc) in self.subtrees.iter().zip(&work.subtrees) {
                    for (i, &c) in st.ext.iter().enumerate() {
                        let yr = &mut y[c as usize * nr..(c as usize + 1) * nr];
                        sub_assign(yr, &sc.acc[i * nr..(i + 1) * nr]);
                    }
                }
            }
            let _s = rsprobe::scope!(DEBUG, "ancestors");
            self.top_forward(nr, y, work);
        }
    }

    pub(crate) fn backward_block(&self, nr: usize, y: &mut [T], work: &mut PlanWork<T>) {
        let _s = rsprobe::scope!(DEBUG, "backward");
        {
            let _s = rsprobe::scope!(DEBUG, "ancestors");
            if self.flows(work) {
                self.backward_dag(nr, y, work);
            } else {
                self.top_backward(nr, y, work);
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

#[inline(always)]
fn sub_assign<T: Scalar>(y: &mut [T], x: &[T]) {
    let n = y.len().min(x.len());
    for (yi, &xi) in y[..n].iter_mut().zip(&x[..n]) {
        *yi = *yi - xi;
    }
}

#[inline(always)]
fn add_assign<T: Scalar>(y: &mut [T], x: &[T]) {
    let n = y.len().min(x.len());
    for (yi, &xi) in y[..n].iter_mut().zip(&x[..n]) {
        *yi = *yi + xi;
    }
}

// https://github.com/milanofthe/rslab/issues/289
fn tri_rows<T: Scalar>(
    v: &mut [T],
    panel: &[T],
    diag_inv: &[T],
    ld: usize,
    nr: usize,
    jb: usize,
    je: usize,
) {
    let mut c0 = 0;
    while c0 < nr {
        let w = (nr - c0).min(SOLVE_RHS_TILE);
        match w {
            4 => tri_tile::<T, 4>(v, panel, diag_inv, ld, nr, c0, jb, je),
            3 => tri_tile::<T, 3>(v, panel, diag_inv, ld, nr, c0, jb, je),
            2 => tri_tile::<T, 2>(v, panel, diag_inv, ld, nr, c0, jb, je),
            _ => tri_tile::<T, 1>(v, panel, diag_inv, ld, nr, c0, jb, je),
        }
        c0 += w;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn tri_tile<T: Scalar, const W: usize>(
    v: &mut [T],
    panel: &[T],
    diag_inv: &[T],
    ld: usize,
    nr: usize,
    c0: usize,
    jb: usize,
    je: usize,
) {
    let mut i = jb;
    while i < je {
        let rn = TILE_ROWS.min(je - i);
        let mut acc = [[T::zero(); W]; TILE_ROWS];
        for r in 0..rn {
            acc[r].copy_from_slice(&v[(i + r) * nr + c0..(i + r) * nr + c0 + W]);
        }
        for k in jb..i {
            let vk = &v[k * nr + c0..k * nr + c0 + W];
            let col = &panel[k * ld + i..k * ld + i + rn];
            for (ar, &l) in acc.iter_mut().zip(col) {
                for (a, &x) in ar.iter_mut().zip(vk) {
                    *a = *a - l * x;
                }
            }
        }
        for r in 0..rn {
            for k in i..i + r {
                let l = panel[k * ld + i + r];
                let xk = acc[k - i];
                for (a, x) in acc[r].iter_mut().zip(xk) {
                    *a = *a - l * x;
                }
            }
            if let Some(&d) = diag_inv.get(i + r) {
                for a in acc[r].iter_mut() {
                    *a = *a * d;
                }
            }
        }
        for r in 0..rn {
            v[(i + r) * nr + c0..(i + r) * nr + c0 + W].copy_from_slice(&acc[r]);
        }
        i += rn;
    }
}

fn tri_up<T: Scalar>(
    v: &mut [T],
    block: &[T],
    diag_inv: &[T],
    ld: usize,
    nr: usize,
    jb: usize,
    je: usize,
) {
    let mut c0 = 0;
    while c0 < nr {
        let w = (nr - c0).min(SOLVE_RHS_TILE);
        match w {
            4 => tri_up_tile::<T, 4>(v, block, diag_inv, ld, nr, c0, jb, je),
            3 => tri_up_tile::<T, 3>(v, block, diag_inv, ld, nr, c0, jb, je),
            2 => tri_up_tile::<T, 2>(v, block, diag_inv, ld, nr, c0, jb, je),
            _ => tri_up_tile::<T, 1>(v, block, diag_inv, ld, nr, c0, jb, je),
        }
        c0 += w;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn tri_up_tile<T: Scalar, const W: usize>(
    v: &mut [T],
    block: &[T],
    diag_inv: &[T],
    ld: usize,
    nr: usize,
    c0: usize,
    jb: usize,
    je: usize,
) {
    for k in (jb..je).rev() {
        let col = &block[(k - jb) * ld..];
        let mut acc = [T::zero(); W];
        acc.copy_from_slice(&v[k * nr + c0..k * nr + c0 + W]);
        for i in k + 1..je {
            let l = col[i - jb];
            let vi = &v[i * nr + c0..i * nr + c0 + W];
            for (a, &x) in acc.iter_mut().zip(vi) {
                *a = *a - l * x;
            }
        }
        if let Some(&d) = diag_inv.get(k) {
            for a in acc.iter_mut() {
                *a = *a * d;
            }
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
unsafe fn fwd_own<T: Scalar>(
    y: *mut T,
    block: *const T,
    ld: usize,
    jb: usize,
    je: usize,
    rows: std::ops::Range<usize>,
    nr: usize,
) {
    debug_assert!(rows.start >= je);
    crate::dense::gemm_backend::gemm(
        rows.len(),
        nr,
        je - jb,
        y.add(rows.start * nr),
        1,
        nr as isize,
        true,
        block.add(rows.start - jb),
        ld as isize,
        1,
        y.add(jb * nr) as *const T,
        1,
        nr as isize,
        T::one(),
        T::from_real(-1.0),
        false,
        false,
        false,
        gemm::Parallelism::None,
    );
}

#[allow(clippy::too_many_arguments)]
unsafe fn fwd_below<T: Scalar>(
    t: *mut T,
    rect: *const T,
    m: usize,
    jb: usize,
    je: usize,
    y: *const T,
    rows: std::ops::Range<usize>,
    nr: usize,
    add: bool,
) {
    crate::dense::gemm_backend::gemm(
        rows.len(),
        nr,
        je - jb,
        t.add(rows.start * nr),
        1,
        nr as isize,
        add,
        rect.add(jb * m + rows.start),
        m as isize,
        1,
        y.add(jb * nr),
        1,
        nr as isize,
        T::one(),
        T::one(),
        false,
        false,
        false,
        gemm::Parallelism::None,
    );
}

unsafe fn bwd_off<T: Scalar>(
    x: *mut T,
    rect: *const T,
    m: usize,
    g: *const T,
    rows: std::ops::Range<usize>,
    nr: usize,
) {
    crate::dense::gemm_backend::gemm(
        rows.len(),
        nr,
        m,
        x.add(rows.start * nr),
        1,
        nr as isize,
        true,
        rect.add(rows.start * m),
        1,
        m as isize,
        g,
        1,
        nr as isize,
        T::one(),
        T::from_real(-1.0),
        false,
        false,
        false,
        gemm::Parallelism::None,
    );
}

#[allow(clippy::too_many_arguments)]
unsafe fn bwd_in<T: Scalar>(
    x: *mut T,
    block: *const T,
    ld: usize,
    w: usize,
    jb: usize,
    je: usize,
    rows: std::ops::Range<usize>,
    nr: usize,
) {
    debug_assert!(jb <= rows.start && rows.end <= je);
    crate::dense::gemm_backend::gemm(
        rows.len(),
        nr,
        w - je,
        x.add(rows.start * nr),
        1,
        nr as isize,
        true,
        block.add(je - jb + (rows.start - jb) * ld),
        1,
        ld as isize,
        x.add(je * nr) as *const T,
        1,
        nr as isize,
        T::one(),
        T::from_real(-1.0),
        false,
        false,
        false,
        gemm::Parallelism::None,
    );
}

fn solve_diagonal<T: Scalar>(
    f: &LdltPivots<T>,
    y: &mut [T],
    nr: usize,
    cols: std::ops::Range<usize>,
) -> Result<(), RslabError> {
    let mut k = cols.start;
    while k < cols.end {
        let row = (k - cols.start) * nr;
        if f.two_by_two[k] {
            debug_assert!(
                k + 1 < cols.end,
                "2x2 pivot at column {k} crosses the range end"
            );
            let d11 = f.d_diag[k];
            let d21 = f.d_subdiag[k];
            let d22 = f.d_diag[k + 1];
            let det = d11 * d22 - d21 * d21;
            if det == T::zero() {
                return Err(RslabError::NumericallyRankDeficient);
            }
            let detinv = det.recip();
            let (r0, r1) = y[row..row + 2 * nr].split_at_mut(nr);
            for c in 0..nr {
                let z0 = r0[c];
                let z1 = r1[c];
                r0[c] = (d22 * z0 - d21 * z1) * detinv;
                r1[c] = (d11 * z1 - d21 * z0) * detinv;
            }
            k += 2;
        } else {
            let d = f.d_diag[k];
            if d == T::zero() {
                return Err(RslabError::NumericallyRankDeficient);
            }
            let dinv = d.recip();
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
    use crate::test_residual::backward_error;
    use crate::{CscMatrix, LdltSolver, Settings};

    fn grid(m: usize, shift: f64) -> CscMatrix<f64> {
        let n = m * m;
        let (mut col_ptr, mut row_idx, mut values) = (vec![0usize], Vec::new(), Vec::new());
        for j in 0..n {
            let (x, y) = (j % m, j / m);
            row_idx.push(j);
            values.push(4.0 - shift + 0.1 * ((j * 7919) % 13) as f64);
            if x + 1 < m {
                row_idx.push(j + 1);
                values.push(-1.0);
            }
            if y + 1 < m {
                row_idx.push(j + m);
                values.push(-1.0);
            }
            col_ptr.push(row_idx.len());
        }
        CscMatrix {
            n,
            col_ptr,
            row_idx,
            values,
        }
    }

    fn grid3d(m: usize) -> CscMatrix<f64> {
        let n = m * m * m;
        let (mut col_ptr, mut row_idx, mut values) = (vec![0usize], Vec::new(), Vec::new());
        for j in 0..n {
            let (x, y, z) = (j % m, (j / m) % m, j / (m * m));
            row_idx.push(j);
            values.push(6.0 + 0.01 * ((j * 7919) % 13) as f64);
            for (cond, nb) in [
                (x + 1 < m, j + 1),
                (y + 1 < m, j + m),
                (z + 1 < m, j + m * m),
            ] {
                if cond {
                    row_idx.push(nb);
                    values.push(-1.0);
                }
            }
            col_ptr.push(row_idx.len());
        }
        CscMatrix {
            n,
            col_ptr,
            row_idx,
            values,
        }
    }

    fn dominant_solve_bound(n: usize) -> f64 {
        let nu = n as f64 * f64::EPSILON / 2.0;
        2.0 * nu / (1.0 - nu)
    }

    #[test]
    fn plan_solve_matches_scalar_kernel_and_solves_alike_on_every_pool() {
        let cases: Vec<(&str, CscMatrix<f64>, bool)> = vec![
            ("grid 7", grid(7, 0.0), true),
            ("grid 40", grid(40, 0.0), true),
            ("grid 40 indefinite", grid(40, 3.7), false),
            ("grid3d 26", grid3d(26), true),
        ];
        for (name, a, dominant) in &cases {
            let n = a.n;
            let within = |x: &[f64], b: &[f64], what: &str| {
                let eta = backward_error(a, x, b);
                assert!(
                    !dominant || eta <= dominant_solve_bound(n),
                    "{name} {what}: backward error {eta:e} over {:e}",
                    dominant_solve_bound(n)
                );
            };
            let opts = Settings::default().with_ordering(crate::OrderingMethod::MetisND);
            let s = LdltSolver::factor(a, &opts).unwrap();
            let b: Vec<f64> = (0..n).map(|i| ((i * 31) % 17) as f64 - 8.0).collect();
            let x1 = s.solve(&b).unwrap();
            within(&x1, &b, "one thread");
            let nrhs = 3;
            let bb: Vec<f64> = (0..n * nrhs)
                .map(|k| ((k * 13) % 11) as f64 - 5.0)
                .collect();
            let xb = s.solve_many(&bb, nrhs).unwrap();
            for c in 0..nrhs {
                let bc: Vec<f64> = (0..n).map(|i| bb[c * n + i]).collect();
                let xc = s.solve(&bc).unwrap();
                let omega = backward_error(a, &xb[c * n..(c + 1) * n], &bc)
                    .max(backward_error(a, &xc, &bc));
                assert!(
                    omega <= solve_backward_error(n, U64),
                    "{name} column {c}: backward error {omega:e}"
                );
            }
            for threads in [1usize, 2, 5] {
                let st = crate::test_pool::on(threads, || LdltSolver::factor(a, &opts).unwrap());
                let xs = st.solve(&b).unwrap();
                within(&xs, &b, &format!("{threads} threads"));
                let xt = crate::test_pool::on(threads, || s.solve(&b).unwrap());
                assert_eq!(xt, x1, "solve on {threads} threads");
                let xbt = crate::test_pool::on(threads, || s.solve_many(&bb, nrhs).unwrap());
                assert_eq!(xbt, xb, "block solve on {threads} threads");
            }
        }
    }

    #[test]
    fn plan_cuts_the_tree() {
        let a = grid(60, 0.0);
        let s = LdltSolver::factor(&a, &Settings::default()).unwrap();
        assert!(s.plan.subtrees.len() > 1);
        assert!(!s.plan.top_levels.is_empty());
    }

    #[test]
    fn plan_falls_back_on_a_structure_off_the_tree() {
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
        assert!(plan.subtrees.is_empty(), "solved as one sequential chain");
        let mut work = PlanWork::default();
        let mut y = vec![1.0, 2.5, -0.75];
        plan.sweep(&mut work, 1, |w| plan.forward_block(1, &mut y, w));
        assert_eq!(y, [1.0, 2.0, 3.0]);
        let mut y = vec![2.75, -4.0, 3.0];
        plan.sweep(&mut work, 1, |w| plan.backward_block(1, &mut y, w));
        assert_eq!(y, [1.0, 2.0, 3.0]);
    }

    fn convdiff(m: usize) -> crate::GeneralCsc<f64> {
        let n = m * m;
        let (mut col_ptr, mut row_idx, mut values) = (vec![0usize], Vec::new(), Vec::new());
        for j in 0..n {
            let (x, y) = (j % m, j / m);
            if y > 0 {
                row_idx.push(j - m);
                values.push(-1.0);
            }
            if x > 0 {
                row_idx.push(j - 1);
                values.push(-1.0 - 0.4);
            }
            row_idx.push(j);
            values.push(4.0 + 0.05 * ((j * 7919) % 13) as f64);
            if x + 1 < m {
                row_idx.push(j + 1);
                values.push(-1.0 + 0.4);
            }
            if y + 1 < m {
                row_idx.push(j + m);
                values.push(-1.0);
            }
            col_ptr.push(row_idx.len());
        }
        crate::GeneralCsc {
            n,
            col_ptr,
            row_idx,
            values,
        }
    }

    fn general_backward_error(a: &crate::GeneralCsc<f64>, x: &[f64], b: &[f64]) -> f64 {
        let n = a.n;
        let (mut r, mut rows) = (b.to_vec(), vec![0.0; n]);
        for j in 0..n {
            for e in a.col_ptr[j]..a.col_ptr[j + 1] {
                r[a.row_idx[e]] -= a.values[e] * x[j];
                rows[a.row_idx[e]] += a.values[e].abs();
            }
        }
        let inf = |v: &[f64]| v.iter().map(|z| z.abs()).fold(0.0, f64::max);
        inf(&r) / (inf(&rows) * inf(x) + inf(b))
    }

    #[test]
    fn ancestor_tasks_solve_as_the_levels_do() {
        use crate::{LuSolver, OrderingMethod};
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
        let n = a.n;
        let b: Vec<f64> = (0..n).map(|i| ((i * 31) % 17) as f64 - 8.0).collect();
        let bb: Vec<f64> = (0..n * nrhs)
            .map(|k| ((k * 13) % 11) as f64 - 5.0)
            .collect();
        use super::SolvePlan;
        let chunked = |p: &SolvePlan<f64>| {
            p.top.iter().any(|&s| {
                let (_, w, _, m, _, _) = p.node(s);
                p.node_chunks(true, m, w, 1) > 1
            })
        };
        let lu = LuSolver::factor(&a, &opts).unwrap();
        assert!(
            !lu.plan_l.top.is_empty() && !lu.plan_l.chain,
            "a tree above the cut"
        );
        assert!(chunked(&lu.plan_l), "LU products in chunks");
        let (x1, xb1) = (lu.solve(&b).unwrap(), lu.solve_many(&bb, nrhs).unwrap());
        let g = grid3d(14);
        let gb: Vec<f64> = (0..g.n).map(|i| ((i * 7) % 13) as f64 - 6.0).collect();
        let gbb: Vec<f64> = (0..g.n * nrhs)
            .map(|k| ((k * 5) % 9) as f64 - 4.0)
            .collect();
        let ld = LdltSolver::factor(&g, &opts).unwrap();
        assert!(
            !ld.plan.top.is_empty() && !ld.plan.chain,
            "a tree above the cut"
        );
        assert!(chunked(&ld.plan), "LDL^T products in chunks");
        let tiled =
            (ld.plan.top.iter()).any(|&s| ld.plan.node(s).1 > 2 * crate::constants::PANEL_BLOCK);
        assert!(tiled, "an ancestor of three tiles or more");
        let (g1, gb1) = (ld.solve(&gb).unwrap(), ld.solve_many(&gbb, nrhs).unwrap());
        for t in [2usize, 5, 8] {
            crate::test_pool::on(t, || {
                for _ in 0..3 {
                    assert_eq!(lu.solve(&b).unwrap(), x1, "LU threads={t}");
                    let xb = lu.solve_many(&bb, nrhs).unwrap();
                    assert_eq!(xb, xb1, "LU block threads={t}");
                    assert_eq!(ld.solve(&gb).unwrap(), g1, "LDLT threads={t}");
                    let gb = ld.solve_many(&gbb, nrhs).unwrap();
                    assert_eq!(gb, gb1, "LDLT block threads={t}");
                }
            });
            for plan in [&lu.plan_l, &ld.plan] {
                let ways: Vec<usize> = plan.timed.lock().iter().map(|f| f.ways()).collect();
                assert_eq!(ways, [2, 0, 0, 2], "the pool is tried at {t} threads");
            }
        }
    }

    #[test]
    fn lu_plans_solve_and_are_thread_invariant() {
        use crate::{LuSolver, OrderingMethod};
        for m in [30usize, 60] {
            let a = convdiff(m);
            let n = a.n;
            let opts = Settings::default().with_ordering(OrderingMethod::MetisND);
            let s = LuSolver::factor(&a, &opts).unwrap();
            let b: Vec<f64> = (0..n).map(|i| ((i * 31) % 17) as f64 - 8.0).collect();
            let x1 = s.solve(&b).unwrap();
            assert!(
                general_backward_error(&a, &x1, &b) <= solve_backward_error(n, U64),
                "backward error m={m}"
            );
            let nrhs = 3;
            let bb: Vec<f64> = (0..n * nrhs)
                .map(|k| ((k * 13) % 11) as f64 - 5.0)
                .collect();
            let xb = s.solve_many(&bb, nrhs).unwrap();
            for c in 0..nrhs {
                let bc: Vec<f64> = (0..n).map(|i| bb[c * n + i]).collect();
                let xc = s.solve(&bc).unwrap();
                let omega = general_backward_error(&a, &xb[c * n..(c + 1) * n], &bc)
                    .max(general_backward_error(&a, &xc, &bc));
                assert!(
                    omega <= solve_backward_error(n, U64),
                    "m={m} column {c}: backward error {omega:e}"
                );
            }
            let (xr, out) = s
                .solve_refined(&a, &b, &crate::RefinePolicy::steps(2))
                .unwrap();
            assert!(out.steps <= 2);
            assert!(general_backward_error(&a, &xr, &b) <= solve_backward_error(n, U64));
            for threads in [1usize, 2, 5] {
                let st = LuSolver::factor(&a, &opts.clone()).unwrap();
                assert_eq!(st.solve(&b).unwrap(), x1, "threads={threads}");
                assert_eq!(
                    st.solve_many(&bb, nrhs).unwrap(),
                    xb,
                    "block threads={threads}"
                );
                let sa = crate::test_pool::on(threads, || LuSolver::factor(&a, &opts).unwrap());
                let xt = crate::test_pool::on(threads, || sa.solve(&b).unwrap());
                assert_eq!(xt, x1, "solve on {threads} threads");
                let xbt = crate::test_pool::on(threads, || sa.solve_many(&bb, nrhs).unwrap());
                assert_eq!(xbt, xb, "block solve on {threads} threads");
            }
        }
    }

    #[test]
    fn a_refactorization_that_moves_pivots_keeps_the_schedule_and_the_sweep_times() {
        use crate::{LuSymbolic, OrderingMethod};
        let opts = Settings::default().with_ordering(OrderingMethod::MetisND);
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
        let fresh = sym.factor(&moved, &opts).unwrap();
        let x = fresh.solve(&b).unwrap();
        let threads = 4;
        crate::test_pool::on(threads, || {
            let mut lu = sym.factor(&a, &opts).unwrap();
            lu.solve(&b).unwrap();
            let (rows, shape) = (lu.plan_l.rows.clone(), lu.plan_l.top_parent.as_ptr());
            sym.refactor(&moved, &opts, &mut lu).unwrap();
            assert_ne!(lu.plan_l.rows, rows, "pivoting moved rows of L");
            assert_eq!(lu.plan_l.top_parent.as_ptr(), shape, "the shape stays");
            for (kept, new) in [(&lu.plan_l, &fresh.plan_l), (&lu.plan_u, &fresh.plan_u)] {
                assert!(
                    kept.schedule() == new.schedule(),
                    "the schedule of a new plan"
                );
                assert_eq!(kept.timed.next(1, threads), 1, "the next sweep on the pool");
            }
            assert_eq!(lu.solve(&b).unwrap(), x, "the bits of a new plan");
            let ways: Vec<usize> = lu.plan_l.timed.lock().iter().map(|f| f.ways()).collect();
            assert_eq!(ways, [2, 0, 0, 0], "both sweeps timed");
        });
    }
}
