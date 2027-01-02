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

use crate::constants::SOLVE_RHS_TILE;
use crate::error::RslabError;
use crate::memory::grow;
use crate::numeric::ldlt::LdltPivots;
use crate::numeric::supernodal::panel::{Layout, PanelStorage};
use crate::scalar::Scalar;

const NONE: u32 = u32::MAX;

const FIRST_WRITE: u32 = !(u32::MAX >> 1);

mod dag;
mod kernels;
mod plan;
mod sparse;

use kernels::{
    chunk_align, chunk_rows, gather_rows, run_chunks, scatter_rows, solve_diagonal_par,
    sub_indexed, tile_chunk_rows, NodeView,
};
use plan::Subtree;

pub(crate) use plan::layout_size_for;
pub use sparse::SparseReach;
pub(crate) use sparse::{symbolic_port_matrix_bytes, symbolic_sparse_reach};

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
    serial: bool,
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

    pub(crate) fn take_storage(&mut self) -> PanelStorage<T> {
        PanelStorage {
            vals: std::mem::take(&mut self.vals),
            rows: std::mem::take(&mut self.spare_rows),
        }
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
    fn view(&self, s: u32) -> NodeView<'_, T> {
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

    // https://github.com/milanofthe/rslab/issues/289
    pub(crate) fn sweep<R: Send>(
        &self,
        work: &mut PlanWork<T>,
        nr: usize,
        sweep: impl FnOnce(&mut PlanWork<T>) -> R + Send,
    ) -> R {
        work.fit(self.subtrees.len());
        if self.serial {
            work.parallel = false;
            return rspool::with_threads(1, || sweep(work));
        }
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

    fn fwd_node_core(&self, s: u32, nr: usize, yb: &mut [T], par: bool, t: &mut Vec<T>) {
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
                let (solved, rest) = yb.split_at_mut(je * nr);
                let src = &solved[jb * nr..je * nr];
                if par {
                    let own = self.node_chunks(true, nd.w - je, je - jb, nr);
                    let below = rspool::Disjoint::new(rest);
                    run_chunks(own, |i| {
                        let r = chunk_rows(i, own, nd.w - je, nr);
                        // SAFETY: a chunk writes its own rows of `yb` (below `je`); the
                        // block's solved rows `jb..je` and the panel are only read.
                        unsafe {
                            let dst = below.range(r.start * nr..r.end * nr);
                            nd.fwd_own(
                                dst.as_mut_ptr(),
                                src.as_ptr(),
                                blk,
                                je + r.start..je + r.end,
                                nr,
                            );
                        }
                    });
                } else {
                    let _s = rsprobe::scope!(TRACE, "product");
                    // SAFETY: writes rows `je..nd.w`, reads `jb..je`.
                    unsafe { nd.fwd_own(rest.as_mut_ptr(), src.as_ptr(), blk, je..nd.w, nr) };
                }
            }
        }
        if nd.m == 0 {
            return;
        }
        grow(t, nd.m * nr);
        if par {
            let below = self.node_chunks(true, nd.m, nd.w, nr);
            let tp = rspool::Disjoint::new(t);
            let yb: &[T] = yb;
            run_chunks(below, |i| {
                let r = chunk_rows(i, below, nd.m, nr);
                // SAFETY: a chunk writes its own rows of `t`; the solved rows of `yb`
                // and the panel are only read.
                let dst = unsafe { tp.range(r.start * nr..r.end * nr) };
                for (b, (jb, je, _, _)) in nd.lay.blocks().enumerate() {
                    // SAFETY: `dst` covers `r`, `yb[jb * nr..je * nr]` is read-only.
                    unsafe {
                        nd.fwd_below(
                            dst.as_mut_ptr(),
                            yb[jb * nr..].as_ptr(),
                            jb,
                            je,
                            r.clone(),
                            nr,
                            b > 0,
                        );
                    }
                }
            });
        } else {
            let _s = rsprobe::scope!(TRACE, "product");
            for (b, (jb, je, _, _)) in nd.lay.blocks().enumerate() {
                // SAFETY: writes `t[..nd.m * nr]`, reads `yb` and `panel`.
                unsafe {
                    nd.fwd_below(
                        t.as_mut_ptr(),
                        yb[jb * nr..].as_ptr(),
                        jb,
                        je,
                        0..nd.m,
                        nr,
                        b > 0,
                    );
                }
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
                let xp = rspool::Disjoint::new(xb);
                let count = self.node_chunks(true, nd.w, nd.m, nr);
                run_chunks(count, |q| {
                    let r = chunk_rows(q, count, nd.w, nr);
                    // SAFETY: the chunk writes its own rows of the node; the panel and
                    // the gathered rows are only read.
                    unsafe {
                        let dst = xp.range(r.start * nr..r.end * nr);
                        nd.bwd_off(dst.as_mut_ptr(), g.as_ptr(), r, nr);
                    }
                });
            } else {
                let _s = rsprobe::scope!(TRACE, "product");
                // SAFETY: writes `xb`, reads `g` and `panel`.
                unsafe { nd.bwd_off(xb.as_mut_ptr(), g.as_ptr(), 0..nd.w, nr) };
            }
        }
        for blk @ (jb, je, _, _) in nd.lay.blocks().rev() {
            if je < nd.w {
                let (above, solved) = xb.split_at_mut(je * nr);
                if par {
                    let xp = rspool::Disjoint::new(above);
                    let count = self.node_chunks(true, je - jb, nd.w - je, nr);
                    run_chunks(count, |q| {
                        let rows = tile_chunk_rows(q, count, jb, je, nr);
                        // SAFETY: the chunk writes its own rows of `jb..je`, rows `je..w`
                        // are read: disjoint.
                        unsafe {
                            let dst = xp.range(rows.start * nr..rows.end * nr);
                            nd.bwd_in(dst.as_mut_ptr(), solved.as_ptr(), blk, rows, nr);
                        }
                    });
                } else {
                    let _s = rsprobe::scope!(TRACE, "product");
                    // SAFETY: writes rows `jb..je`, reads `je..nd.w`.
                    unsafe {
                        nd.bwd_in(
                            above[jb * nr..].as_mut_ptr(),
                            solved.as_ptr(),
                            blk,
                            jb..je,
                            nr,
                        );
                    }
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

#[cfg(test)]
mod tests {
    use crate::test_constants::{solve_backward_error, U64};
    use crate::test_grid::{grid2d_general, grid2d_lower, grid3d_lower};
    use crate::test_residual::backward_error;
    use crate::{
        CscMatrix, GeneralCsc, LdltSolver, LuSolver, LuSymbolic, OrderingMethod, Settings,
    };

    fn jitter_diag(col_ptr: &[usize], row_idx: &[usize], values: &mut [f64], scale: f64) {
        for (j, cols) in col_ptr.windows(2).enumerate() {
            let (lo, hi) = (cols[0], cols[1]);
            for (&r, v) in row_idx[lo..hi].iter().zip(&mut values[lo..hi]) {
                if r == j {
                    *v += scale * ((j * 7919) % 13) as f64;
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
        let plan = SolvePlan::from_panels(
            factor,
            &[2, 2, usize::MAX],
            true,
            crate::Sweeps::default(),
            false,
        );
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
            let (lo, hi) = (a.col_ptr[j], a.col_ptr[j + 1]);
            for (&r, v) in a.row_idx[lo..hi].iter().zip(&mut moved.values[lo..hi]) {
                if r == j {
                    *v *= 1e-3;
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
