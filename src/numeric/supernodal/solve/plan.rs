//! This module builds the tree-parallel schedule and estimates its memory
//! footprint.

use super::{SolvePlan, SweepTimes, FIRST_WRITE, NONE};
use crate::constants::PANEL_BLOCK;
use crate::numeric::supernodal::panel::{release_room, PanelFactor};
use crate::scalar::Scalar;

#[derive(Clone, PartialEq)]
pub(crate) struct Subtree {
    pub(super) nodes: Vec<u32>,
    // https://github.com/milanofthe/rslab/issues/289
    pub(super) ext: Vec<u32>,
}

fn cut(
    parent: &[u32],
    children: &[Vec<u32>],
    leaf_subtrees: usize,
    own: impl Fn(usize) -> u64,
) -> (Vec<bool>, Vec<u32>) {
    let ns = parent.len();
    let mut work = vec![0u64; ns];
    for (s, &p) in parent.iter().enumerate() {
        work[s] += own(s);
        if p != NONE {
            let w = work[s];
            work[p as usize] += w;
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

fn layout_size<'r>(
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
    for (s, &ws) in w.iter().enumerate() {
        sn_of[c..c + ws].fill(s as u32);
        c += ws;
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

pub(super) fn supernode_of(sn_col: &[u32], n: usize) -> Vec<u32> {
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
        serial: bool,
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
        release_room(&mut vals);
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
            serial,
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
        serial: bool,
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
            *self = Self::from_panels(factor, supernode_parent, unit, cfg, serial);
            if same_cfg {
                self.timed = timed;
            }
            return;
        }
        self.serial = serial;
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
            if lo <= hi {
                let end = hi.saturating_add(1).min(seen.len());
                for (off, slot) in seen[lo..end].iter_mut().enumerate() {
                    let w = lo + off;
                    let mut word = std::mem::take(slot);
                    while word != 0 {
                        let r = (w * u64::BITS as usize) as u32 + word.trailing_zeros();
                        slot_of[r as usize] = ext.len() as u32;
                        ext.push(r);
                        word &= word - 1;
                    }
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
            for &r in &rows[r0..row_ptr[t as usize + 1]] {
                if !on_path[sn_of[r as usize] as usize] {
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
        for (i, p) in pulls.iter().enumerate() {
            pull_ptr[i + 1] = pull_ptr[i] + p.len();
        }
        let mut pull: Vec<(u32, u32, u32)> = Vec::with_capacity(pull_ptr[top_len]);
        pull.extend(pulls.into_iter().flatten());
        self.pull_ptr = pull_ptr;
        self.pull = pull;
    }

    #[cfg(test)]
    pub(super) fn same_schedule(&self, o: &Self) -> bool {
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
        for (ti, &s) in self.top.iter().enumerate() {
            let kids = &self.top_kids[self.top_kids_ptr[ti]..self.top_kids_ptr[ti + 1]];
            debug_assert!(kids.iter().all(|&k| (k as usize) < ti));
            if let Some(&k) = kids.iter().max_by_key(|&&k| path[k as usize]) {
                next[ti] = k;
                path[ti] = path[k as usize];
            }
            path[ti] += entries(s);
        }
        let mut chain = Vec::new();
        let mut at = (0..self.top.len() as u32).max_by_key(|&t| path[t as usize]);
        while let Some(t) = at.filter(|&t| t != NONE) {
            chain.push(t as usize);
            at = Some(next[t as usize]);
        }
        chain
    }

    fn nodes_work(&self, nodes: &[u32]) -> usize {
        (nodes.iter())
            .map(|&s| self.val_rng[s as usize].1 - self.val_rng[s as usize].0)
            .sum()
    }
}
