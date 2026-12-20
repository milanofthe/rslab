//! The factored solver: the block substitutions and the factor exports.

use super::*;
use crate::constants::{KLU_SN_PASS, KLU_SOLVE_NS_PER_ENTRY, SCAN_NS_PER_ENTRY, SOLVE_RHS_TILE};

static SOLVE_RATE: crate::parallel::ScalarRates =
    crate::parallel::ScalarRates::new(KLU_SOLVE_NS_PER_ENTRY);

static PERM_RATE: rspool::Rate = rspool::Rate::new(SCAN_NS_PER_ENTRY);

#[inline(always)]
fn sub_dot<T: Scalar>(mut acc: T, w: &[T], rows: &[Ki], vals: &[T]) -> T {
    for (&r, &v) in rows.iter().zip(vals) {
        acc = acc - v * w[r as usize];
    }
    acc
}

impl<T: Scalar> crate::numeric::direct::SolveCore<T> for KluSolver<T> {
    const NAME: &'static str = "klu";

    fn dim(&self) -> usize {
        self.factors.n
    }

    fn counter(&self) -> &crate::diagnostics::SolveCounter {
        &self.solves
    }
    fn works(&self) -> &crate::numeric::direct::WorkPool<T> {
        &self.works
    }

    fn perturbations(&self) -> &[crate::PivotFloor<T>] {
        &[]
    }

    fn log_det_raw(&self) -> Result<crate::numeric::direct::LogDet<T>, RslabError> {
        crate::numeric::supernodal::analysis::require_factored(self.factored)?;
        let f = &self.factors;
        let mut d = crate::numeric::direct::LogDet::one();
        for &u in &f.udiag {
            d.mul(u);
        }
        d.permutation(&f.row_perm);
        d.permutation(&f.col_perm);
        for &s in &f.rs_inv {
            d.div_scale(s);
        }
        Ok(d)
    }

    fn solve_raw_into(
        &self,
        b: &[T],
        nrhs: usize,
        transpose: bool,
        x: &mut [T],
        work: &mut crate::SolveWork<T>,
    ) -> Result<(), RslabError> {
        crate::numeric::supernodal::analysis::require_factored(self.factored)?;
        crate::numeric::supernodal::analysis::run_serial(self.factors.serial, || {
            if transpose {
                self.solve_transpose_block(b, nrhs, x, &mut work.y);
            } else if nrhs == 1 {
                self.solve_one(b, x, work);
            } else {
                self.solve_block(b, nrhs, x, work);
            }
        });
        Ok(())
    }
}

crate::numeric::direct::direct_solver!(KluSolver);

impl<T: Scalar> KluSolver<T> {
    /// Heap bytes this factor holds: `L`, `U` and the off-block entries of
    /// every block, the permutations and scalings, and the refactorization's
    /// scatter program.
    pub fn heap_bytes(&self) -> u64 {
        use crate::memory::vec_bytes;
        let f = &self.factors;
        vec_bytes(&f.block_ptr)
            + vec_bytes(&f.row_perm)
            + vec_bytes(&f.input_col_ptr)
            + vec_bytes(&f.col_perm)
            + vec_bytes(&f.rs_inv)
            + vec_bytes(&f.l_colptr)
            + vec_bytes(&f.l_rowidx)
            + vec_bytes(&f.l_val)
            + vec_bytes(&f.u_colptr)
            + vec_bytes(&f.u_rowidx)
            + vec_bytes(&f.u_val)
            + vec_bytes(&f.udiag)
            + vec_bytes(&f.sn_last)
            + vec_bytes(&f.u_sn_first)
            + vec_bytes(&f.u_dense)
            + vec_bytes(&f.f_colptr)
            + vec_bytes(&f.f_rowidx)
            + vec_bytes(&f.f_val)
            + vec_bytes(&f.input_rows)
            + vec_bytes(&f.scatter_target)
            + vec_bytes(&f.plan.blocks)
            + (f.plan.blocks.iter())
                .map(|p| {
                    vec_bytes(&p.level_ptr) + vec_bytes(&p.level_cols) + vec_bytes(&p.level_work)
                })
                .sum::<u64>()
            + vec_bytes(&f.rs_next)
            + vec_bytes(&f.scratch.serial)
            + vec_bytes(&f.scratch.serial_panel)
            + vec_bytes(&f.scratch.workers)
            + f.scratch
                .workers
                .iter()
                .map(|m| {
                    let w = m.lock().unwrap_or_else(|e| e.into_inner());
                    vec_bytes(&w.x) + vec_bytes(&w.panel)
                })
                .sum::<u64>()
            + vec_bytes(&f.scratch.done)
            + vec_bytes(&f.modes)
            + vec_bytes(&f.tuned.ways)
            + f.btf_solve.heap_bytes()
            + vec_bytes(&f.solve_trees)
            + f.solve_trees
                .iter()
                .map(solve_plan::SolveTree::heap_bytes)
                .sum::<u64>()
    }

    /// One-shot analyze + factor with the given settings. Skips the a-priori
    /// estimate and stage timing (empty [`diagnostics`](Self::diagnostics)),
    /// like [`LuSolver::factor`](crate::LuSolver::factor); use the phased
    /// [`KluSymbolic::factor`] for populated diagnostics.
    pub fn factor(a: &GeneralCsc<T>, settings: &Settings) -> Result<Self, RslabError> {
        KluSymbolic::analyze(a, settings)?.factor(a, settings)
    }

    /// Everything this factorization can tell about itself (see
    /// [`Diagnostics`](crate::Diagnostics)): the measured factor and refactor
    /// stages, the fill, the a-priori
    /// [`MemoryEstimate`](crate::diagnostics::MemoryEstimate) where
    /// [`KluSymbolic::estimate_memory`] computed it, and the solve-phase
    /// accumulators. A snapshot.
    pub fn diagnostics(&self) -> crate::diagnostics::Diagnostics {
        self.diagnostics.snapshot_with(
            &self.solves,
            (self.factored && !self.factors.udiag.is_empty()).then(|| {
                self.factors
                    .udiag
                    .iter()
                    .map(|v| v.magnitude())
                    .fold(f64::MAX, f64::min)
            }),
        )
    }

    /// Matrix dimension.
    pub fn n(&self) -> usize {
        self.factors.n
    }

    /// Number of BTF diagonal blocks.
    pub fn n_blocks(&self) -> usize {
        self.factors.block_ptr.len() - 1
    }

    /// Stored factor entries: L + U + diagonal + off-block.
    pub fn factor_nnz(&self) -> usize {
        self.factors.l_val.len()
            + self.factors.u_val.len()
            + self.factors.udiag.len()
            + self.factors.f_val.len()
    }

    /// The unit lower factor `L`, diagonal included. With the row scaling
    /// `R = diag(row_scale)` and the permutations `P_r` (row `k` is row
    /// `row_perm[k]`) and `P_c` (column `k` is column `col_perm[k]`), the
    /// factorization is
    ///
    /// ```text
    /// P_r R A P_c = L U + F
    /// ```
    ///
    /// with `L` and `U` block diagonal over the blocks
    /// [`block_ptr`](Self::block_ptr) of the block triangular form and `F`
    /// the entries above the diagonal blocks.
    pub fn l_matrix(&self) -> GeneralCsc<T> {
        let f = &self.factors;
        factor_csc(f.n, &f.l_colptr, &f.l_rowidx, &f.l_val, |_| Some(T::one()))
    }

    /// The upper factor `U`, pivots on the diagonal (see
    /// [`l_matrix`](Self::l_matrix)).
    pub fn u_matrix(&self) -> GeneralCsc<T> {
        let f = &self.factors;
        factor_csc(f.n, &f.u_colptr, &f.u_rowidx, &f.u_val, |j| {
            Some(f.udiag[j])
        })
    }

    /// The entries `F` above the diagonal blocks (see
    /// [`l_matrix`](Self::l_matrix)).
    pub fn f_matrix(&self) -> GeneralCsc<T> {
        let f = &self.factors;
        factor_csc(f.n, &f.f_colptr, &f.f_rowidx, &f.f_val, |_| None)
    }

    /// The row permutation: row `k` of the factored matrix is row
    /// `row_perm[k]` of `A` (see [`l_matrix`](Self::l_matrix)).
    pub fn row_perm(&self) -> &[usize] {
        &self.factors.row_perm
    }

    /// The column permutation: column `k` of the factored matrix is column
    /// `col_perm[k]` of `A` (see [`l_matrix`](Self::l_matrix)).
    pub fn col_perm(&self) -> &[usize] {
        &self.factors.col_perm
    }

    /// Boundaries of the diagonal blocks of the block triangular form: block
    /// `b` holds the rows and columns `block_ptr[b]..block_ptr[b + 1]` of
    /// the factored matrix.
    pub fn block_ptr(&self) -> &[usize] {
        &self.factors.block_ptr
    }

    /// The row scaling: row `i` of `A` is multiplied by `row_scale[i]`
    /// before the factorization (all ones without scaling, see
    /// [`l_matrix`](Self::l_matrix)).
    pub fn row_scale(&self) -> &[f64] {
        &self.factors.rs_inv
    }

    fn solve_work_entries(&self) -> usize {
        let f = &self.factors;
        f.l_val.len() + f.u_val.len() + f.f_val.len() + f.n
    }

    fn solve_one_buf(&self, b: &[T], x: &mut [T], w: &mut [T], gather: &mut [T], allow_par: bool) {
        let f = &self.factors;
        if f.scaled {
            for (dst, &orig) in w.iter_mut().zip(&f.row_perm) {
                *dst = b[orig] * T::from_real(f.rs_inv[orig]);
            }
        } else {
            for (dst, &orig) in w.iter_mut().zip(&f.row_perm) {
                *dst = b[orig];
            }
        }
        debug_assert!(gather.iter().all(|v| *v == T::zero()));
        if allow_par {
            solve_tile_par::<T, 1>(f, 1, 0, w, gather);
        } else {
            pulp::Arch::new().dispatch(SolveTileSerial::<T, 1> {
                f,
                nrhs: 1,
                c0: 0,
                w,
                gather,
            });
        }
        for (k, &c) in f.col_perm.iter().enumerate() {
            x[c] = w[k];
        }
    }

    fn solve_one(&self, b: &[T], x: &mut [T], work: &mut crate::SolveWork<T>) {
        let f = &self.factors;
        crate::memory::grow(&mut work.y, f.n);
        let allow_par = !f.serial
            && (f.btf_solve.is_active() || !f.solve_trees.is_empty())
            && rspool::threads() > 1;
        let widest = f.l_widest.max(f.u_widest);
        let (max_anc, max_ext) = f.max_tree_scratch();
        let workers = if allow_par { rspool::threads() } else { 1 };
        let need = max_ext + workers * (max_anc + widest);
        if work.gather.len() < need {
            work.gather.resize(need, T::zero());
        }
        self.solve_one_buf(
            b,
            x,
            &mut work.y[..f.n],
            &mut work.gather[..need],
            allow_par,
        );
    }

    fn solve_transpose_one(&self, b: &[T], x: &mut [T], w: &mut [T]) {
        let f = &self.factors;
        for (dst, &c) in w.iter_mut().zip(&f.col_perm) {
            *dst = b[c];
        }
        self.solve_permuted_transpose(w);
        if f.scaled {
            for (k, &orig) in f.row_perm.iter().enumerate() {
                x[orig] = w[k] * T::from_real(f.rs_inv[orig]);
            }
        } else {
            for (k, &orig) in f.row_perm.iter().enumerate() {
                x[orig] = w[k];
            }
        }
    }

    fn solve_transpose_block(&self, b: &[T], nrhs: usize, x: &mut [T], w_buf: &mut Vec<T>) {
        let n = self.factors.n;
        let width = if !self.factors.serial && nrhs > 1 && rspool::threads() > 1 {
            let ops = (nrhs * self.solve_work_entries()) as f64;
            rspool::Work::of(ops, SOLVE_RATE.of::<T>()).width(nrhs)
        } else {
            1
        };
        if width <= 1 {
            crate::memory::grow(w_buf, n);
            let w = &mut w_buf[..n];
            for c in 0..nrhs {
                let cols = c * n..(c + 1) * n;
                self.solve_transpose_one(&b[cols.clone()], &mut x[cols], w);
            }
            return;
        }
        crate::memory::grow(w_buf, n * width);
        let xp = PanelPtr(x.as_mut_ptr());
        let wp = PanelPtr(w_buf.as_mut_ptr());
        let base = nrhs / width;
        let extra = nrhs % width;
        rspool::run_width(width, width, &|q| {
            let c0 = q * base + q.min(extra);
            let c1 = c0 + base + usize::from(q < extra);
            // SAFETY: worker `q` owns `w_buf[q*n..(q+1)*n]` and columns `c0..c1` of `x`.
            let wq = unsafe { std::slice::from_raw_parts_mut(wp.get().add(q * n), n) };
            for c in c0..c1 {
                // SAFETY: column `c` lies inside worker `q`'s disjoint range `c0..c1`.
                let xc = unsafe { std::slice::from_raw_parts_mut(xp.get().add(c * n), n) };
                self.solve_transpose_one(&b[c * n..(c + 1) * n], xc, wq);
            }
        });
    }

    // https://github.com/milanofthe/rslab/issues/290
    fn solve_permuted_transpose(&self, w: &mut [T]) {
        let f = &self.factors;
        for b in 0..f.block_ptr.len() - 1 {
            let (bs, be) = (f.block_ptr[b], f.block_ptr[b + 1]);
            for j in bs..be {
                let (lo, hi) = (f.f_colptr[j], f.f_colptr[j + 1]);
                w[j] = sub_dot(w[j], w, &f.f_rowidx[lo..hi], &f.f_val[lo..hi]);
            }
            for j in bs..be {
                let (lo, hi) = (f.u_colptr[j], f.u_colptr[j + 1]);
                w[j] = sub_dot(w[j], w, &f.u_rowidx[lo..hi], &f.u_val[lo..hi]) / f.udiag[j];
            }
            for j in (bs..be).rev() {
                let (lo, hi) = (f.l_colptr[j], f.l_colptr[j + 1]);
                w[j] = sub_dot(w[j], w, &f.l_rowidx[lo..hi], &f.l_val[lo..hi]);
            }
        }
    }

    fn solve_block(&self, b: &[T], nrhs: usize, x: &mut [T], work: &mut crate::SolveWork<T>) {
        let f = &self.factors;
        let n = f.n;
        let threads = if f.serial { 1 } else { rspool::threads() };
        let widest = f.l_widest.max(f.u_widest);
        let (max_anc, max_ext) = f.max_tree_scratch();
        let per_lane = widest + max_anc;
        crate::memory::grow(&mut work.y, n * nrhs);

        if threads > 1 && !f.solve_trees.is_empty() && nrhs <= 2 * SOLVE_RHS_TILE {
            let max_tile = nrhs.min(2 * SOLVE_RHS_TILE);
            let need = (max_ext + threads * per_lane) * max_tile;
            if work.gather.len() < need {
                work.gather.resize(need, T::zero());
            }
            self.solve_block_buf(
                b,
                nrhs,
                x,
                &mut work.y[..n * nrhs],
                &mut work.gather[..need],
                true,
            );
            return;
        }

        let width = if threads > 1 {
            let ops = (nrhs * self.solve_work_entries()) as f64;
            rspool::Work::of(ops, SOLVE_RATE.of::<T>()).width(nrhs)
        } else {
            1
        };
        if width <= 1 {
            let need = per_lane * nrhs.min(2 * SOLVE_RHS_TILE);
            if work.gather.len() < need {
                work.gather.resize(need, T::zero());
            }
            self.solve_block_buf(
                b,
                nrhs,
                x,
                &mut work.y[..n * nrhs],
                &mut work.gather[..need],
                false,
            );
            return;
        }
        let base = nrhs / width;
        let extra = nrhs % width;
        let max_g = base + usize::from(extra > 0);
        let per_gather = per_lane * max_g.min(2 * SOLVE_RHS_TILE);
        let need_gather = per_gather * width;
        if work.gather.len() < need_gather {
            work.gather.resize(need_gather, T::zero());
        }
        let xp = PanelPtr(x.as_mut_ptr());
        let wp = PanelPtr(work.y.as_mut_ptr());
        let gp = PanelPtr(work.gather.as_mut_ptr());
        rspool::run_width(width, width, &|q| {
            let c0 = q * base + q.min(extra);
            let g = base + usize::from(q < extra);
            let bc = &b[c0 * n..(c0 + g) * n];
            // SAFETY: each worker `q` owns disjoint columns `c0..c0 + g` of
            // `x` and `work.y`, and its own `per_gather` slice of `work.gather`.
            let (xc, wc, gc) = unsafe {
                (
                    std::slice::from_raw_parts_mut(xp.get().add(c0 * n), g * n),
                    std::slice::from_raw_parts_mut(wp.get().add(c0 * n), g * n),
                    std::slice::from_raw_parts_mut(gp.get().add(q * per_gather), per_gather),
                )
            };
            if g == 1 {
                self.solve_one_buf(bc, xc, wc, gc, false);
            } else {
                self.solve_block_buf(bc, g, xc, wc, gc, false);
            }
        });
    }

    fn solve_block_buf(
        &self,
        b: &[T],
        nrhs: usize,
        x: &mut [T],
        w: &mut [T],
        gather: &mut [T],
        allow_par: bool,
    ) {
        let f = &self.factors;
        let n = f.n;
        let par_perm = allow_par && rspool::Work::of((n * nrhs) as f64, &PERM_RATE).width(n) > 1;
        if par_perm {
            let perm_work = rspool::Work::of((n * nrhs) as f64, &PERM_RATE);
            let wp = PanelPtr(w.as_mut_ptr());
            let scaled = f.scaled;
            rspool::ranges(n, perm_work, |r| {
                for k in r {
                    let orig = f.row_perm[k];
                    let sv = if scaled {
                        T::from_real(f.rs_inv[orig])
                    } else {
                        T::one()
                    };
                    // SAFETY: each index `k` writes disjoint row `k` of `w`.
                    unsafe {
                        let dst = wp.get().add(k * nrhs);
                        if scaled {
                            for c in 0..nrhs {
                                *dst.add(c) = b[c * n + orig] * sv;
                            }
                        } else {
                            for c in 0..nrhs {
                                *dst.add(c) = b[c * n + orig];
                            }
                        }
                    }
                }
            });
        } else if f.scaled {
            for (k, &orig) in f.row_perm.iter().enumerate() {
                let sv = T::from_real(f.rs_inv[orig]);
                for c in 0..nrhs {
                    w[k * nrhs + c] = b[c * n + orig] * sv;
                }
            }
        } else {
            for (k, &orig) in f.row_perm.iter().enumerate() {
                for c in 0..nrhs {
                    w[k * nrhs + c] = b[c * n + orig];
                }
            }
        }
        debug_assert!(gather.iter().all(|v| *v == T::zero()));
        dispatch_tiles(f, nrhs, w, gather, allow_par);
        if par_perm {
            let perm_work = rspool::Work::of((n * nrhs) as f64, &PERM_RATE);
            let xp = PanelPtr(x.as_mut_ptr());
            rspool::ranges(n, perm_work, |r| {
                for k in r {
                    let col = f.col_perm[k];
                    // SAFETY: `col_perm` is a permutation, so each `k` writes disjoint `col`.
                    unsafe {
                        for c in 0..nrhs {
                            *xp.get().add(c * n + col) = w[k * nrhs + c];
                        }
                    }
                }
            });
        } else {
            for (k, &col) in f.col_perm.iter().enumerate() {
                for c in 0..nrhs {
                    x[c * n + col] = w[k * nrhs + c];
                }
            }
        }
    }
}

impl<T> KluFactors<T> {
    fn solve_tree(&self, block: usize) -> Option<&solve_plan::SolveTree> {
        self.solve_trees
            .binary_search_by_key(&block, |t| t.block)
            .ok()
            .map(|i| &self.solve_trees[i])
    }

    fn max_tree_scratch(&self) -> (usize, usize) {
        self.solve_trees.iter().fold((0, 0), |(ma, me), t| {
            (ma.max(t.anc_len), me.max(t.ext_rows.len()))
        })
    }
}

#[inline(always)]
fn block_sn_min_width<const W: usize>() -> usize {
    if W >= SOLVE_RHS_TILE {
        2 * KLU_SN_PASS
    } else {
        2
    }
}

#[inline(always)]
unsafe fn scatter_block_ptr<T: Scalar, const W: usize>(
    wp: *mut T,
    nrhs: usize,
    c0: usize,
    xj: [T; W],
    rows: &[Ki],
    vals: &[T],
) {
    if W == 1 && xj[0] == T::zero() {
        return;
    }
    for (&r, &val) in rows.iter().zip(vals) {
        let nv = T::zero() - val;
        let row = wp.add(r as usize * nrhs + c0);
        for (u, &x) in xj.iter().enumerate() {
            let dst = &mut *row.add(u);
            *dst = fmadd(nv, x, *dst);
        }
    }
}

#[inline(always)]
unsafe fn solve_l_step<T: Scalar, const W: usize>(
    f: &KluFactors<T>,
    nrhs: usize,
    c0: usize,
    j: usize,
    wp: *mut T,
    split: Option<(usize, &[Ki], *mut T)>,
    tmp: &mut [T],
) -> usize {
    let q = f.sn_last[j] as usize;
    if q + 1 - j >= block_sn_min_width::<W>() {
        super::supernode::apply_l_block::<T, W>(
            (wp, nrhs, c0),
            split,
            tmp,
            (&f.l_colptr, &f.l_rowidx, f.l_val.as_ptr()),
            (j, q),
        );
        return q + 1 - j;
    }
    let mut xj = [T::zero(); W];
    std::ptr::copy_nonoverlapping(wp.add(j * nrhs + c0), xj.as_mut_ptr(), W);
    let (lo, hi) = (f.l_colptr[j], f.l_colptr[j + 1]);
    if let Some((bs, anc_slot, ap)) = split {
        if !(W == 1 && xj[0] == T::zero()) {
            for (&r, &val) in f.l_rowidx[lo..hi].iter().zip(&f.l_val[lo..hi]) {
                let nv = T::zero() - val;
                let slot = *anc_slot.get_unchecked(r as usize - bs);
                let dst = if slot == KI_UNSET {
                    wp.add(r as usize * nrhs + c0)
                } else {
                    ap.add(slot as usize * W)
                };
                for (u, &x) in xj.iter().enumerate() {
                    let d = &mut *dst.add(u);
                    *d = fmadd(nv, x, *d);
                }
            }
        }
    } else {
        scatter_block_ptr(wp, nrhs, c0, xj, &f.l_rowidx[lo..hi], &f.l_val[lo..hi]);
    }
    1
}

#[inline(always)]
unsafe fn solve_u_step<T: Scalar, const W: usize>(
    f: &KluFactors<T>,
    nrhs: usize,
    c0: usize,
    j: usize,
    wp: *mut T,
    tmp: &mut [T],
) -> usize {
    let p = f.u_sn_first[j] as usize;
    if j + 1 - p >= block_sn_min_width::<W>() {
        super::supernode::apply_u_block::<T, W>(
            (wp, nrhs, c0),
            tmp,
            &f.udiag,
            (&f.u_colptr, &f.u_rowidx, f.u_val.as_ptr()),
            (p, j),
        );
        return j + 1 - p;
    }
    let d = *f.udiag.get_unchecked(j);
    let row = wp.add(j * nrhs + c0);
    let mut xj = [T::zero(); W];
    for (u, dst) in xj.iter_mut().enumerate() {
        let v = *row.add(u) / d;
        *row.add(u) = v;
        *dst = v;
    }
    let (lo, hi) = (f.u_colptr[j], f.u_colptr[j + 1]);
    scatter_block_ptr(wp, nrhs, c0, xj, &f.u_rowidx[lo..hi], &f.u_val[lo..hi]);
    1
}

#[inline(always)]
unsafe fn solve_l_cols<T: Scalar, const W: usize>(
    f: &KluFactors<T>,
    nrhs: usize,
    c0: usize,
    cols: &[Ki],
    wp: *mut T,
    split: Option<(usize, &[Ki], *mut T)>,
    tmp: &mut [T],
) {
    let mut i = 0;
    while i < cols.len() {
        i += solve_l_step::<T, W>(f, nrhs, c0, cols[i] as usize, wp, split, tmp);
    }
}

#[inline(always)]
unsafe fn solve_u_cols<T: Scalar, const W: usize>(
    f: &KluFactors<T>,
    nrhs: usize,
    c0: usize,
    cols: &[Ki],
    wp: *mut T,
    tmp: &mut [T],
) {
    let mut i = cols.len();
    while i > 0 {
        let step = solve_u_step::<T, W>(f, nrhs, c0, cols[i - 1] as usize, wp, tmp);
        i -= step;
    }
}

#[inline(always)]
unsafe fn solve_u_range<T: Scalar, const W: usize>(
    f: &KluFactors<T>,
    nrhs: usize,
    c0: usize,
    (bs, be): (usize, usize),
    wp: *mut T,
    tmp: &mut [T],
) {
    let mut j = be;
    while j > bs {
        j -= solve_u_step::<T, W>(f, nrhs, c0, j - 1, wp, tmp);
    }
}

#[inline(always)]
unsafe fn solve_lu_plain<T: Scalar, const W: usize>(
    f: &KluFactors<T>,
    nrhs: usize,
    c0: usize,
    (bs, be): (usize, usize),
    wp: *mut T,
    tmp: &mut [T],
) {
    let mut j = bs;
    while j < be {
        j += solve_l_step::<T, W>(f, nrhs, c0, j, wp, None, tmp);
    }
    solve_u_range::<T, W>(f, nrhs, c0, (bs, be), wp, tmp);
}

#[inline(always)]
unsafe fn solve_tree_serial<T: Scalar, const W: usize>(
    f: &KluFactors<T>,
    tree: &solve_plan::SolveTree,
    nrhs: usize,
    c0: usize,
    wp: *mut T,
    tmp: &mut [T],
    acc_all: &mut [T],
) {
    let (bs, be) = (f.block_ptr[tree.block], f.block_ptr[tree.block + 1]);
    let nsub = tree.sub_ptr.len() - 1;
    let acc = &mut acc_all[..tree.anc_len * W];
    for p in 0..nsub {
        let scols = &tree.cols[tree.sub_ptr[p]..tree.sub_ptr[p + 1]];
        solve_l_cols::<T, W>(
            f,
            nrhs,
            c0,
            scols,
            wp,
            Some((bs, &tree.anc_slot, acc.as_mut_ptr())),
            tmp,
        );
        for &r in &tree.ext_rows[tree.ext_ptr[p]..tree.ext_ptr[p + 1]] {
            let s = tree.anc_slot[r as usize - bs] as usize * W;
            let row = wp.add(r as usize * nrhs + c0);
            for u in 0..W {
                let dst = &mut *row.add(u);
                *dst = *dst + acc[s + u];
                acc[s + u] = T::zero();
            }
        }
    }
    let anc = &tree.cols[tree.sub_ptr[nsub]..];
    solve_l_cols::<T, W>(f, nrhs, c0, anc, wp, None, tmp);
    solve_u_range::<T, W>(f, nrhs, c0, (bs, be), wp, tmp);
}

#[inline(always)]
unsafe fn apply_f_tile<T: Scalar, const W: usize>(
    f: &KluFactors<T>,
    nrhs: usize,
    c0: usize,
    (bs, be): (usize, usize),
    wp: *mut T,
) {
    for j in bs..be {
        let mut xj = [T::zero(); W];
        std::ptr::copy_nonoverlapping(wp.add(j * nrhs + c0), xj.as_mut_ptr(), W);
        let (lo, hi) = (f.f_colptr[j], f.f_colptr[j + 1]);
        scatter_block_ptr(wp, nrhs, c0, xj, &f.f_rowidx[lo..hi], &f.f_val[lo..hi]);
    }
}

struct SolveSubtreeWorker<'a, T, const W: usize> {
    f: &'a KluFactors<T>,
    tree: &'a solve_plan::SolveTree,
    bs: usize,
    nrhs: usize,
    c0: usize,
    next: &'a std::sync::atomic::AtomicUsize,
    wp: PanelPtr<T>,
    ext_vals: Option<(PanelPtr<T>, &'a mut [T])>,
    tmp: &'a mut [T],
}

impl<T: Scalar, const W: usize> pulp::WithSimd for SolveSubtreeWorker<'_, T, W> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _: S) {
        let Self {
            f,
            tree,
            bs,
            nrhs,
            c0,
            next,
            wp,
            mut ext_vals,
            tmp,
        } = self;
        let nsub = tree.sub_ptr.len() - 1;
        loop {
            let p = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if p >= nsub {
                break;
            }
            let scols = &tree.cols[tree.sub_ptr[p]..tree.sub_ptr[p + 1]];
            if let Some((ep, acc)) = ext_vals.as_mut() {
                // SAFETY: disjoint subtrees write disjoint `w` slots and `ext_vals`.
                unsafe {
                    solve_l_cols::<T, W>(
                        f,
                        nrhs,
                        c0,
                        scols,
                        wp.get(),
                        Some((bs, &tree.anc_slot, acc.as_mut_ptr())),
                        tmp,
                    );
                    let (e0, e1) = (tree.ext_ptr[p], tree.ext_ptr[p + 1]);
                    for (off, &r) in tree.ext_rows[e0..e1].iter().enumerate() {
                        let s = *tree.anc_slot.get_unchecked(r as usize - bs) as usize * W;
                        let dst = ep.get().add((e0 + off) * W);
                        for u in 0..W {
                            *dst.add(u) = *acc.get_unchecked(s + u);
                            *acc.get_unchecked_mut(s + u) = T::zero();
                        }
                    }
                }
            } else {
                // SAFETY: every U entry in subtree `p` stays strictly inside `p`.
                unsafe { solve_u_cols::<T, W>(f, nrhs, c0, scols, wp.get(), tmp) };
            }
        }
    }
}

struct SolveAncCols<'a, T, const W: usize> {
    f: &'a KluFactors<T>,
    nrhs: usize,
    c0: usize,
    cols: &'a [Ki],
    wp: PanelPtr<T>,
    tmp: &'a mut [T],
}

impl<T: Scalar, const W: usize> pulp::WithSimd for SolveAncCols<'_, T, W> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _: S) {
        // SAFETY: caller grants exclusive access to indices touched by `cols`.
        unsafe {
            solve_l_cols::<T, W>(
                self.f,
                self.nrhs,
                self.c0,
                self.cols,
                self.wp.get(),
                None,
                self.tmp,
            );
            solve_u_cols::<T, W>(
                self.f,
                self.nrhs,
                self.c0,
                self.cols,
                self.wp.get(),
                self.tmp,
            );
        }
    }
}

struct SolveBlockOne<'a, T, const W: usize> {
    f: &'a KluFactors<T>,
    block: usize,
    nrhs: usize,
    c0: usize,
    wp: PanelPtr<T>,
    gather: &'a mut [T],
}

impl<T: Scalar, const W: usize> pulp::WithSimd for SolveBlockOne<'_, T, W> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _: S) {
        let Self {
            f,
            block,
            nrhs,
            c0,
            wp,
            gather,
        } = self;
        let widest = f.l_widest.max(f.u_widest);
        let (tmp, acc_all) = gather.split_at_mut(widest * W);
        // SAFETY: caller grants exclusive access to block `block`.
        unsafe {
            if let Some(tree) = f.solve_tree(block) {
                solve_tree_serial::<T, W>(f, tree, nrhs, c0, wp.get(), tmp, acc_all);
            } else {
                let range = (f.block_ptr[block], f.block_ptr[block + 1]);
                solve_lu_plain::<T, W>(f, nrhs, c0, range, wp.get(), tmp);
            }
        }
    }
}

fn solve_block_par<T: Scalar, const W: usize>(
    f: &KluFactors<T>,
    blk: usize,
    nrhs: usize,
    c0: usize,
    w: &mut [T],
    gather: &mut [T],
) {
    let arch = pulp::Arch::new();
    let widest = f.l_widest.max(f.u_widest);
    let wp = PanelPtr(w.as_mut_ptr());
    let range = (f.block_ptr[blk], f.block_ptr[blk + 1]);
    let Some(tree) = f.solve_tree(blk) else {
        arch.dispatch(SolveBlockOne::<T, W> {
            f,
            block: blk,
            nrhs,
            c0,
            wp,
            gather,
        });
        return;
    };
    let nsub = tree.sub_ptr.len() - 1;
    let half = ((tree.par_work / 2) * W as u64) as f64;
    let par_width = rspool::Work::of(half, SOLVE_RATE.of::<T>()).width(nsub);
    if par_width < 2 {
        arch.dispatch(SolveBlockOne::<T, W> {
            f,
            block: blk,
            nrhs,
            c0,
            wp,
            gather,
        });
        return;
    }
    let bs = range.0;
    let ext_len = tree.ext_rows.len() * W;
    let stride = (tree.anc_len + widest) * W;
    let (ext_vals, rest) = gather.split_at_mut(ext_len);
    let ep = PanelPtr(ext_vals.as_mut_ptr());
    let rp = PanelPtr(rest.as_mut_ptr());
    let next = std::sync::atomic::AtomicUsize::new(0);
    rspool::run_width(par_width, par_width, &|q| {
        // SAFETY: worker `q` owns `rest[q * stride..(q + 1) * stride]`.
        let (acc_q, tmp_q) = unsafe {
            let base = rp.get().add(q * stride);
            (
                std::slice::from_raw_parts_mut(base, tree.anc_len * W),
                std::slice::from_raw_parts_mut(base.add(tree.anc_len * W), widest * W),
            )
        };
        arch.dispatch(SolveSubtreeWorker::<T, W> {
            f,
            tree,
            bs,
            nrhs,
            c0,
            next: &next,
            wp,
            ext_vals: Some((ep, acc_q)),
            tmp: tmp_q,
        });
    });
    for (idx, &r) in tree.ext_rows.iter().enumerate() {
        let base = r as usize * nrhs + c0;
        let ebase = idx * W;
        for u in 0..W {
            w[base + u] = w[base + u] + ext_vals[ebase + u];
            ext_vals[ebase + u] = T::zero();
        }
    }
    let anc_cols = &tree.cols[tree.sub_ptr[nsub]..];
    arch.dispatch(SolveAncCols::<T, W> {
        f,
        nrhs,
        c0,
        cols: anc_cols,
        wp,
        tmp: &mut rest[..widest * W],
    });
    let next_u = std::sync::atomic::AtomicUsize::new(0);
    rspool::run_width(par_width, par_width, &|q| {
        // SAFETY: worker `q` owns `rest[q * stride..q * stride + widest * W]`.
        let tmp_q = unsafe { std::slice::from_raw_parts_mut(rp.get().add(q * stride), widest * W) };
        arch.dispatch(SolveSubtreeWorker::<T, W> {
            f,
            tree,
            bs,
            nrhs,
            c0,
            next: &next_u,
            wp,
            ext_vals: None,
            tmp: tmp_q,
        });
    });
}

fn solve_tile_par<T: Scalar, const W: usize>(
    f: &KluFactors<T>,
    nrhs: usize,
    c0: usize,
    w: &mut [T],
    gather: &mut [T],
) {
    let arch = pulp::Arch::new();
    let wp = PanelPtr(w.as_mut_ptr());
    if f.btf_solve.is_active() {
        let btf = &f.btf_solve;
        let widest = f.l_widest.max(f.u_widest);
        let (max_anc, _) = f.max_tree_scratch();
        let stride = (max_anc + widest) * W;
        for l in 0..btf.level_work.len() {
            let blocks = &btf.level_blocks[btf.level_ptr[l]..btf.level_ptr[l + 1]];
            let k = if blocks.len() >= 2 {
                let ops = (btf.level_work[l] * W as u64) as f64;
                rspool::Work::of(ops, SOLVE_RATE.of::<T>()).width(blocks.len())
            } else {
                1
            };
            if k >= 2 {
                let gp = PanelPtr(gather.as_mut_ptr());
                let next = std::sync::atomic::AtomicUsize::new(0);
                rspool::run_width(k, k, &|q| {
                    // SAFETY: worker `q` owns `gather[q * stride..(q + 1) * stride]`.
                    let gq =
                        unsafe { std::slice::from_raw_parts_mut(gp.get().add(q * stride), stride) };
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= blocks.len() {
                            break;
                        }
                        arch.dispatch(SolveBlockOne::<T, W> {
                            f,
                            block: blocks[i],
                            nrhs,
                            c0,
                            wp,
                            gather: gq,
                        });
                    }
                });
                for &b in blocks {
                    let range = (f.block_ptr[b], f.block_ptr[b + 1]);
                    // SAFETY: `F` scatter stays in bounds of `w`.
                    unsafe { apply_f_tile::<T, W>(f, nrhs, c0, range, wp.get()) };
                }
            } else {
                for &b in blocks {
                    solve_block_par::<T, W>(f, b, nrhs, c0, w, gather);
                    let range = (f.block_ptr[b], f.block_ptr[b + 1]);
                    // SAFETY: `F` scatter stays in bounds of `w`.
                    unsafe { apply_f_tile::<T, W>(f, nrhs, c0, range, wp.get()) };
                }
            }
        }
        return;
    }
    for blk in (0..f.block_ptr.len() - 1).rev() {
        solve_block_par::<T, W>(f, blk, nrhs, c0, w, gather);
        let range = (f.block_ptr[blk], f.block_ptr[blk + 1]);
        // SAFETY: `F` scatter stays in bounds of `w`.
        unsafe { apply_f_tile::<T, W>(f, nrhs, c0, range, wp.get()) };
    }
}

struct SolveTileSerial<'a, T, const W: usize> {
    f: &'a KluFactors<T>,
    nrhs: usize,
    c0: usize,
    w: &'a mut [T],
    gather: &'a mut [T],
}

impl<T: Scalar, const W: usize> pulp::WithSimd for SolveTileSerial<'_, T, W> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _: S) {
        let Self {
            f,
            nrhs,
            c0,
            w,
            gather,
        } = self;
        let widest = f.l_widest.max(f.u_widest);
        let (tmp, acc_all) = gather.split_at_mut(widest * W);
        let wp = w.as_mut_ptr();
        let mut run_blk = |blk: usize| {
            let range = (f.block_ptr[blk], f.block_ptr[blk + 1]);
            // SAFETY: `wp` covers `n * nrhs`; `tmp`/`acc_all` are sized for `W`.
            unsafe {
                if let Some(tree) = f.solve_tree(blk) {
                    solve_tree_serial::<T, W>(f, tree, nrhs, c0, wp, tmp, acc_all);
                } else {
                    solve_lu_plain::<T, W>(f, nrhs, c0, range, wp, tmp);
                }
                apply_f_tile::<T, W>(f, nrhs, c0, range, wp);
            }
        };
        if f.btf_solve.is_active() {
            for &blk in &f.btf_solve.level_blocks {
                run_blk(blk);
            }
        } else {
            for blk in (0..f.block_ptr.len() - 1).rev() {
                run_blk(blk);
            }
        }
    }
}

fn dispatch_tiles<T: Scalar>(
    f: &KluFactors<T>,
    nrhs: usize,
    w: &mut [T],
    gather: &mut [T],
    allow_par: bool,
) {
    let arch = pulp::Arch::new();
    let mut c0 = 0;
    while c0 < nrhs {
        let rem = nrhs - c0;
        macro_rules! run {
            ($W:expr) => {{
                if allow_par {
                    solve_tile_par::<T, { $W }>(f, nrhs, c0, w, gather);
                } else {
                    arch.dispatch(SolveTileSerial::<T, { $W }> {
                        f,
                        nrhs,
                        c0,
                        w,
                        gather,
                    });
                }
                c0 += $W;
            }};
        }
        if rem >= 2 * SOLVE_RHS_TILE {
            run!(2 * SOLVE_RHS_TILE);
        } else if rem >= SOLVE_RHS_TILE {
            run!(SOLVE_RHS_TILE);
        } else if rem >= 2 {
            run!(2);
        } else {
            run!(1);
        }
    }
}
