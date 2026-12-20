//! The numeric-only refactorization on a frozen pattern and pivot order.

use super::*;
use crate::constants::{
    COMPLEX_OPS, DENSE_LU_BLOCK, KLU_REPLAY_NS_PER_WORK, LU_PANEL_NB, PIPE_RUN,
};
use crate::dense::gemm_backend::{gemm, gemm_work};
use pulp::{Simd, WithSimd};
use rspool::{Dispatch, Work};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

static REPLAY_RATE: crate::parallel::ScalarRates =
    crate::parallel::ScalarRates::new(KLU_REPLAY_NS_PER_WORK);

pub(super) struct Decide {
    dispatch: Dispatch,
    threads: usize,
    ns_per_work: f64,
}

impl Decide {
    pub(super) fn new(threads: usize, ns_per_work: f64) -> Self {
        Decide {
            dispatch: if threads < 2 {
                Dispatch::never()
            } else {
                rspool::dispatch()
            },
            threads,
            ns_per_work,
        }
    }

    fn width(&self, work: f64, pieces: usize) -> usize {
        self.dispatch.width(work, pieces).min(self.threads).max(1)
    }

    fn level(&self, bp: &BlockPlan, l: usize) -> (usize, f64) {
        let work = bp.level_work[l] as f64 * self.ns_per_work;
        let p = (bp.level_ptr[l + 1] - bp.level_ptr[l]) as usize;
        let pieces = if p == 1 && bp.has_wide {
            self.threads
        } else {
            p
        };
        match self.width(work, pieces) {
            k if k >= 2 => (
                k,
                work * pieces.div_ceil(k) as f64 / pieces as f64 + self.dispatch.cost(k),
            ),
            _ => (1, work),
        }
    }

    fn level_per(&self, bp: &BlockPlan, l: usize, k: usize) -> usize {
        let p = (bp.level_ptr[l + 1] - bp.level_ptr[l]) as usize;
        let work = bp.level_work[l] as f64 * self.ns_per_work;
        p.div_ceil(self.dispatch.ranges(work, p, k).max(1))
    }

    // https://github.com/milanofthe/rslab/issues/290
    pub(super) fn mode(&self, bp: &BlockPlan, bn: usize, way: Way) -> Mode {
        let serial = bp.work as f64 * self.ns_per_work;
        let saves = |m: Mode| match m {
            Mode::Levels => (0..bp.level_work.len())
                .map(|l| match self.level(bp, l) {
                    (k, t) if k >= 2 => bp.level_work[l] as f64 * self.ns_per_work - t,
                    _ => 0.0,
                })
                .sum(),
            Mode::Pipelined(k) => match k.min(bn.div_ceil(PIPE_RUN)) {
                k if k >= 2 => serial - serial / k as f64 - self.dispatch.cost(k),
                _ => 0.0,
            },
            Mode::Serial => 0.0,
        };
        match way {
            Way::Each(m) if saves(m) > 0.0 => m,
            _ => Mode::Serial,
        }
    }

    fn ways(&self, plan: &ReplayPlan, block_ptr: &[usize]) -> Vec<Way> {
        let mut ways = Vec::new();
        if self.threads < 2 {
            return ways;
        }
        let nblocks = block_ptr.len() - 1;
        let pieces = ((plan.total / plan.largest.max(1)) as usize).min(nblocks);
        let side = self.width(plan.total as f64 * self.ns_per_work, pieces);
        if side >= 2 {
            ways.push(Way::Blocks(side));
            if side >= self.threads {
                return ways;
            }
        }
        let mut each = |m: Mode| {
            let pays = (plan.blocks.iter()).any(|bp| {
                let bn = block_ptr[bp.block + 1] - block_ptr[bp.block];
                self.mode(bp, bn, Way::Each(m)) != Mode::Serial
            });
            if pays {
                ways.push(Way::Each(m));
            }
        };
        each(Mode::Levels);
        each(Mode::Pipelined(self.threads));
        if self.threads > 2 {
            let half = self.threads / 2;
            if half >= 2 && half < self.threads {
                each(Mode::Pipelined(half));
            }
        }
        ways
    }
}

struct BlockPtrs<T> {
    l_v: PanelPtr<T>,
    u_v: PanelPtr<T>,
    ud: PanelPtr<T>,
    f_v: PanelPtr<T>,
}

impl<T> Clone for BlockPtrs<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for BlockPtrs<T> {}

type Wait<'w> = (&'w [AtomicU32], u32);
type WithWork<'a, T> = &'a (dyn Fn(usize, &mut dyn FnMut(&mut WorkerBuf<T>)) + Sync);

fn await_cols((done, epoch): Wait<'_>, lo: usize, hi: usize) {
    let wait_one = |d: &AtomicU32| {
        let mut spins = 0u32;
        while d.load(Ordering::Acquire) != epoch {
            spins += 1;
            if spins & crate::constants::SPIN_YIELD_MASK == 0 {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    };
    wait_one(&done[hi]);
    for d in &done[lo..hi] {
        wait_one(d);
    }
}

struct Replay<'a, T> {
    arch: pulp::Arch,
    col_ptr: &'a [usize],
    row_idx: &'a [Ki],
    values: &'a [T],
    rs_inv: &'a [f64],
    scaled: bool,
    col_perm: &'a [usize],
    scatter_target: &'a [Ki],
    l_colptr: &'a [usize],
    l_rowidx: &'a [Ki],
    u_colptr: &'a [usize],
    u_rowidx: &'a [Ki],
    sn_last: &'a [Ki],
    u_dense: &'a [bool],
    l_widest: usize,
}

#[inline(always)]
unsafe fn scatter_col<T: Scalar>(
    range: std::ops::Range<usize>,
    scatter_target: &[Ki],
    bs: usize,
    f_base: usize,
    f_v: *mut T,
    x: &mut [T],
    val: impl Fn(usize) -> T,
) {
    for k in range {
        let sv = val(k);
        let tv = scatter_target[k];
        if tv & KI_FBIT != 0 {
            *f_v.add((tv & !KI_FBIT) as usize - f_base) = sv;
        } else {
            x[tv as usize - bs] = sv;
        }
    }
}

struct ThinPanelLu<'a, T> {
    panel: &'a mut [T],
    m: usize,
    k0: usize,
    kb: usize,
    col_perm: &'a [usize],
    p: usize,
}

impl<T: Scalar> WithSimd for ThinPanelLu<'_, T> {
    type Output = Result<(), RslabError>;
    #[inline(always)]
    fn with_simd<S: Simd>(self, _: S) -> Self::Output {
        let Self {
            panel,
            m,
            k0,
            kb,
            col_perm,
            p,
        } = self;
        let kend = k0 + kb;
        let ptr = panel.as_mut_ptr();
        for k in k0..kend {
            // SAFETY: `k < kend <= w` and `k < m`, all column slices stay in `panel[..m * w]`.
            unsafe {
                let col_k = ptr.add(k * m);
                let d = *col_k.add(k);
                if d.magnitude() == 0.0 || !d.is_finite() {
                    return Err(RslabError::SingularBasis {
                        column: col_perm[p + k],
                    });
                }
                let inv = d.recip();
                let use_inv = inv.is_finite() && inv.magnitude() > 0.0;
                let rows = m - (k + 1);
                let lk = std::slice::from_raw_parts_mut(col_k.add(k + 1), rows);
                if use_inv {
                    for v in lk.iter_mut() {
                        *v = *v * inv;
                    }
                } else {
                    for v in lk.iter_mut() {
                        *v = *v / d;
                    }
                }
                for j in k + 1..kend {
                    let col_j = ptr.add(j * m);
                    let ukj = *col_j.add(k);
                    if ukj != T::zero() {
                        let nukj = T::zero() - ukj;
                        let dst = std::slice::from_raw_parts_mut(col_j.add(k + 1), rows);
                        for (t, &l) in dst.iter_mut().zip(lk.iter()) {
                            *t = fmadd(nukj, l, *t);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

struct TrsmU12<T> {
    panel: PanelPtr<T>,
    m: usize,
    k0: usize,
    kb: usize,
    j0: usize,
    j1: usize,
}

impl<T: Scalar> WithSimd for TrsmU12<T> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: Simd>(self, _: S) {
        let Self {
            panel,
            m,
            k0,
            kb,
            j0,
            j1,
        } = self;
        let ptr = panel.get();
        for j in j0..j1 {
            // SAFETY: each column `j` in `j0..j1` is owned exclusively by this task,
            // and `k0..k0 + kb` are read-only completed `L` columns.
            unsafe {
                let col_j = ptr.add(j * m + k0);
                for k in 0..kb {
                    let ukj = *col_j.add(k);
                    if ukj != T::zero() {
                        let nukj = T::zero() - ukj;
                        let col_k = ptr.add((k0 + k) * m + k0);
                        for i in k + 1..kb {
                            let t = &mut *col_j.add(i);
                            *t = fmadd(nukj, *col_k.add(i), *t);
                        }
                    }
                }
            }
        }
    }
}

struct PanelExt<'r, 'a, T> {
    replay: &'r Replay<'a, T>,
    pq: (usize, usize),
    cols: std::ops::Range<usize>,
    bs: usize,
    bases: (usize, usize, usize),
    ptrs: BlockPtrs<T>,
    x: &'r mut [T],
    panel: PanelPtr<T>,
    m: usize,
    wait: Option<Wait<'r>>,
}

impl<T: Scalar> WithSimd for PanelExt<'_, '_, T> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: Simd>(self, _: S) {
        let Self {
            replay,
            pq: (p, q),
            cols,
            bs,
            bases: (l_base, u_base, f_base),
            ptrs,
            x,
            panel,
            m,
            wait,
        } = self;
        let w = q + 1 - p;
        let (x, tmp) = x.split_at_mut(x.len() - replay.l_widest);
        let shared = &replay.l_rowidx[replay.l_colptr[q]..replay.l_colptr[q + 1]];
        for c in cols {
            let j = p + c;
            let orig = replay.col_perm[j];
            // SAFETY: caller grants exclusive access to column `j`'s slots in
            // `u_v`, `f_v` and column `c` of `panel`; `x`/`tmp` are private scratch.
            unsafe {
                replay.scatter_orig_col(orig, bs, f_base, ptrs.f_v.get(), x);
                let ks = replay.u_colptr[j]..replay.u_colptr[j + 1];
                let split =
                    ks.start + replay.u_rowidx[ks.clone()].partition_point(|&r| (r as usize) < p);
                super::supernode::eliminate(
                    (&mut *x, &mut *tmp),
                    (j, bs, replay.u_dense[j]),
                    (replay.u_rowidx, ks.start..split, replay.sn_last),
                    (replay.l_colptr, replay.l_rowidx),
                    (ptrs.l_v.get(), l_base),
                    (ptrs.u_v.get(), u_base),
                    |lo: usize, hi: usize| {
                        if let Some(wait) = wait {
                            await_cols(wait, lo, hi);
                        }
                    },
                );
                let dst = std::slice::from_raw_parts_mut(panel.get().add(c * m), m);
                dst[..w].copy_from_slice(&x[p - bs..=q - bs]);
                x[p - bs..=q - bs].fill(T::zero());
                for (i, &r) in shared.iter().enumerate() {
                    let lr = r as usize - bs;
                    dst[w + i] = x[lr];
                    x[lr] = T::zero();
                }
            }
        }
    }
}

impl<T: Scalar> Replay<'_, T> {
    #[inline]
    fn wide_end(&self, j: usize, bs: usize) -> Option<usize> {
        let q = self.sn_last[j] as usize;
        if q + 1 - j >= DENSE_LU_BLOCK && (j == bs || self.sn_last[j - 1] != self.sn_last[j]) {
            Some(q)
        } else {
            None
        }
    }

    #[inline]
    fn is_wide_interior(&self, j: usize, bs: usize) -> bool {
        if j == bs || self.sn_last[j - 1] != self.sn_last[j] {
            return false;
        }
        let q = self.sn_last[j] as usize;
        let mut p = j;
        while p > bs && self.sn_last[p - 1] == self.sn_last[j] {
            p -= 1;
            if q + 1 - p >= DENSE_LU_BLOCK {
                return true;
            }
        }
        false
    }

    // https://github.com/milanofthe/rslab/issues/372
    unsafe fn columns(
        &self,
        cols: impl Iterator<Item = usize>,
        bs: usize,
        bases: (usize, usize, usize),
        p: BlockPtrs<T>,
        (x, panel): (&mut [T], &mut Vec<T>),
        wait: Option<Wait<'_>>,
    ) -> Result<(), RslabError> {
        self.arch.dispatch(Columns {
            replay: self,
            cols,
            bs,
            bases,
            p,
            x,
            panel,
            wait,
        })
    }

    unsafe fn panel(
        &self,
        (p, q): (usize, usize),
        (bs, bases, ptrs): (usize, (usize, usize, usize), BlockPtrs<T>),
        (x, panel): (&mut [T], &mut Vec<T>),
        threads: usize,
        wait: Option<Wait<'_>>,
        with_work: Option<WithWork<'_, T>>,
    ) -> Result<(), RslabError> {
        let (l_base, u_base, _) = bases;
        let w = q + 1 - p;
        let s = self.l_colptr[q + 1] - self.l_colptr[q];
        let m = w + s;
        crate::memory::grow(panel, m * w);
        let panel_slice = &mut panel[..m * w];
        let pp = PanelPtr(panel_slice.as_mut_ptr());
        let x_len = x.len();

        let ext_k = if threads >= 2 && wait.is_none() && with_work.is_some() {
            let u_entries = self.u_colptr[q + 1] - self.u_colptr[p];
            let ext_est = (u_entries as f64) * (m.max(1) as f64);
            Work::of(ext_est, REPLAY_RATE.of::<T>())
                .width(w)
                .min(threads)
        } else {
            1
        };
        if let (true, Some(ww)) = (ext_k >= 2, with_work) {
            let base = w / ext_k;
            let extra = w % ext_k;
            rspool::run_width(ext_k, ext_k, &|t| {
                let c0 = t * base + t.min(extra);
                let c1 = c0 + base + usize::from(t < extra);
                ww(t, &mut |buf: &mut WorkerBuf<T>| {
                    if buf.x.len() < x_len {
                        buf.x.resize(x_len, T::zero());
                    }
                    self.arch.dispatch(PanelExt {
                        replay: self,
                        pq: (p, q),
                        cols: c0..c1,
                        bs,
                        bases,
                        ptrs,
                        x: &mut buf.x[..x_len],
                        panel: pp,
                        m,
                        wait: None,
                    });
                });
            });
        } else {
            self.arch.dispatch(PanelExt {
                replay: self,
                pq: (p, q),
                cols: 0..w,
                bs,
                bases,
                ptrs,
                x,
                panel: pp,
                m,
                wait,
            });
        }

        let nb = if w <= 2 * LU_PANEL_NB {
            DENSE_LU_BLOCK
        } else {
            LU_PANEL_NB
        };
        let gemm_mode = if threads >= 2 {
            gemm::Parallelism::Rayon(threads)
        } else {
            gemm::Parallelism::None
        };
        let mut k0 = 0;
        while k0 < w {
            let kb = nb.min(w - k0);
            self.arch.dispatch(ThinPanelLu {
                panel: panel_slice,
                m,
                k0,
                kb,
                col_perm: self.col_perm,
                p,
            })?;
            let k1 = k0 + kb;
            if k1 < w {
                let rem = w - k1;
                let trsm_work = gemm_work::<T>((rem * kb * kb / 2) as f64);
                let trsm_k = if threads >= 2 {
                    trsm_work.width(rem).min(threads)
                } else {
                    1
                };
                if trsm_k >= 2 {
                    rspool::ranges(rem, trsm_work, |r| {
                        self.arch.dispatch(TrsmU12 {
                            panel: pp,
                            m,
                            k0,
                            kb,
                            j0: k1 + r.start,
                            j1: k1 + r.end,
                        });
                    });
                } else {
                    self.arch.dispatch(TrsmU12 {
                        panel: pp,
                        m,
                        k0,
                        kb,
                        j0: k1,
                        j1: w,
                    });
                }
                let rows = m - k1;
                if rows > 0 {
                    gemm(
                        rows,
                        rem,
                        kb,
                        pp.get().add(k1 * m + k1),
                        m as isize,
                        1,
                        true,
                        pp.get().add(k0 * m + k1),
                        m as isize,
                        1,
                        pp.get().add(k1 * m + k0),
                        m as isize,
                        1,
                        T::one(),
                        T::zero() - T::one(),
                        false,
                        false,
                        false,
                        gemm_mode,
                    );
                }
            }
            k0 = k1;
        }

        for c in 0..w {
            let j = p + c;
            let col_ptr = panel_slice.as_ptr().add(c * m);
            *ptrs.ud.get().add(j - bs) = *col_ptr.add(c);
            let lo = self.l_colptr[j] - l_base;
            let len = self.l_colptr[j + 1] - self.l_colptr[j];
            std::ptr::copy_nonoverlapping(col_ptr.add(c + 1), ptrs.l_v.get().add(lo), len);
            let ks = self.u_colptr[j]..self.u_colptr[j + 1];
            let split = ks.start + self.u_rowidx[ks.clone()].partition_point(|&r| (r as usize) < p);
            for (off, &r) in self.u_rowidx[split..ks.end].iter().enumerate() {
                let k = split + off;
                *ptrs.u_v.get().add(k - u_base) = *col_ptr.add(r as usize - p);
            }
        }
        Ok(())
    }

    // https://github.com/milanofthe/rslab/issues/372
    unsafe fn block(
        &self,
        (bs, be): (usize, usize),
        bases: (usize, usize, usize),
        p: BlockPtrs<T>,
        x: &mut [T],
        panel: &mut Vec<T>,
    ) -> Result<(), RslabError> {
        if be - bs == 1 {
            self.column(bs, bs, bases, p, x, None)
        } else {
            self.columns(bs..be, bs, bases, p, (x, panel), None)
        }
    }

    #[inline(always)]
    unsafe fn scatter_orig_col(
        &self,
        orig: usize,
        bs: usize,
        f_base: usize,
        f_v: *mut T,
        x: &mut [T],
    ) {
        let range = self.col_ptr[orig]..self.col_ptr[orig + 1];
        if self.scaled {
            scatter_col(range, self.scatter_target, bs, f_base, f_v, x, |k| {
                self.values[k] * T::from_real(self.rs_inv[self.row_idx[k] as usize])
            });
        } else {
            scatter_col(range, self.scatter_target, bs, f_base, f_v, x, |k| {
                self.values[k]
            });
        }
    }

    #[inline(always)]
    unsafe fn column(
        &self,
        j: usize,
        bs: usize,
        (l_base, u_base, f_base): (usize, usize, usize),
        p: BlockPtrs<T>,
        x: &mut [T],
        wait: Option<Wait<'_>>,
    ) -> Result<(), RslabError> {
        let (l_colptr, l_rowidx) = (self.l_colptr, self.l_rowidx);
        let (x, tmp) = x.split_at_mut(x.len() - self.l_widest);
        let c = self.col_perm[j];
        self.scatter_orig_col(c, bs, f_base, p.f_v.get(), x);
        super::supernode::eliminate(
            (&mut *x, &mut *tmp),
            (j, bs, self.u_dense[j]),
            (
                self.u_rowidx,
                self.u_colptr[j]..self.u_colptr[j + 1],
                self.sn_last,
            ),
            (l_colptr, l_rowidx),
            (p.l_v.get(), l_base),
            (p.u_v.get(), u_base),
            |lo: usize, hi: usize| {
                if let Some(wait) = wait {
                    await_cols(wait, lo, hi);
                }
            },
        );
        let d = x[j - bs];
        x[j - bs] = T::zero();
        if d.magnitude() == 0.0 || !d.is_finite() {
            return Err(RslabError::SingularBasis { column: c });
        }
        *p.ud.get().add(j - bs) = d;
        let (lo, hi) = (l_colptr[j], l_colptr[j + 1]);
        for (k, &r) in (lo..hi).zip(&l_rowidx[lo..hi]) {
            let lr = r as usize - bs;
            *p.l_v.get().add(k - l_base) = x[lr] / d;
            x[lr] = T::zero();
        }
        Ok(())
    }
}

struct Columns<'r, 'a, T, I> {
    replay: &'r Replay<'a, T>,
    cols: I,
    bs: usize,
    bases: (usize, usize, usize),
    p: BlockPtrs<T>,
    x: &'r mut [T],
    panel: &'r mut Vec<T>,
    wait: Option<Wait<'r>>,
}

impl<T: Scalar, I: Iterator<Item = usize>> WithSimd for Columns<'_, '_, T, I> {
    type Output = Result<(), RslabError>;
    #[inline(always)]
    fn with_simd<S: Simd>(self, _: S) -> Self::Output {
        let Columns {
            replay,
            cols,
            bs,
            bases,
            p,
            x,
            panel,
            wait,
        } = self;
        let mut first = None;
        for j in cols {
            if replay.is_wide_interior(j, bs) {
                continue;
            }
            if let Some(q) = replay.wide_end(j, bs) {
                // SAFETY: `[j, q]` is owned exclusively; external columns `< j` are complete
                // or awaited via `wait`.
                if let Err(e) =
                    unsafe { replay.panel((j, q), (bs, bases, p), (x, panel), 1, wait, None) }
                {
                    x.fill(T::zero());
                    first.get_or_insert(e);
                    if wait.is_none() {
                        break;
                    }
                }
                if let Some((done, epoch)) = wait {
                    for d in &done[j..=q] {
                        d.store(epoch, Ordering::Release);
                    }
                }
                continue;
            }
            // SAFETY: the caller of `columns` owns the output slots of the
            // columns exclusively, and every `L` column that a column reads
            // is complete or, with `wait`, read only once `wait.0` carries
            // the refactor's number `wait.1` for it. `x` is the caller's
            // scratch, the block's work vector and the supernode kernel's
            // gather (`l_widest` behind it), all-zero on entry and left
            // all-zero.
            if let Err(e) = unsafe { replay.column(j, bs, bases, p, x, wait) } {
                x.fill(T::zero());
                first.get_or_insert(e);
                if wait.is_none() {
                    break;
                }
            }
            if let Some((done, epoch)) = wait {
                done[j].store(epoch, Ordering::Release);
            }
        }
        first.map_or(Ok(()), Err)
    }
}

impl<T: Scalar> KluSolver<T> {
    /// Numeric-only refactorization: replay the stored pattern and pivot
    /// sequence on new values with the **same** sparsity pattern. No symbolic
    /// work, no pivot search, the fast path for frequency sweeps and Newton
    /// steps. Fails with a pattern-mismatch error if `a`'s pattern deviates
    /// from the factored one, and with [`RslabError::SingularBasis`] if a
    /// frozen pivot becomes zero (re-`factor` with pivoting in that case).
    /// After an error the factorization is invalid; a subsequent successful
    /// `refactor` or a fresh `factor` makes it valid again.
    ///
    /// The blocks replay on the workers the caller lends ([`rspool`]) in one
    /// of several ways: sequentially, level by level, pipelined, or blocks
    /// side by side. Each viable way is timed on the lent worker count, and
    /// from then on the fastest runs. A way is left out where its time at the
    /// work rate and the pool's measured section cost is not below the
    /// sequential time. A refactor on one worker enters no pool.
    pub fn refactor(&mut self, a: &GeneralCsc<T>) -> Result<(), RslabError> {
        let _s = rsprobe::scope!("refactor");
        self.factored = false;
        let f = &self.factors;
        {
            let _s = rsprobe::scope!(DEBUG, "pattern check");
            let same_pattern = a.n == f.n
                && a.values.len() == a.row_idx.len()
                && a.col_ptr == f.input_col_ptr
                && a.row_idx.len() == f.input_rows.len()
                && a.row_idx
                    .iter()
                    .zip(&f.input_rows)
                    .all(|(&r, &expected)| r == expected as usize);
            if !same_pattern {
                a.validate()?;
                if a.n != f.n {
                    return Err(RslabError::DimensionMismatch {
                        expected: f.n,
                        got: a.n,
                    });
                }
                return Err(pattern_mismatch());
            }
        }
        self.replay_values(&a.values)
    }

    /// Numeric-only refactorization reading `values` directly in the CSC
    /// pattern order of the original factorization, without constructing a
    /// [`GeneralCsc`] and without copying `values`.
    ///
    /// Allocates zero bytes once warm, including when a frozen pivot is zero
    /// or not finite and [`RslabError::SingularBasis`] is returned.
    pub fn refactor_values(&mut self, values: &[T]) -> Result<(), RslabError> {
        let _s = rsprobe::scope!("refactor");
        self.factored = false;
        let expected = self.factors.input_rows.len();
        if values.len() != expected {
            return Err(RslabError::DimensionMismatch {
                expected,
                got: values.len(),
            });
        }
        self.replay_values(values)
    }

    fn replay_values(&mut self, values: &[T]) -> Result<(), RslabError> {
        self.factored = false;
        crate::numeric::supernodal::analysis::run_serial(self.factors.serial, || {
            self.replay_values_inner(values)
        })
    }

    #[allow(clippy::needless_range_loop)]
    fn replay_values_inner(&mut self, values: &[T]) -> Result<(), RslabError> {
        let int_flag = self.factors.interrupt.clone();
        let int_flag = int_flag.as_deref();
        let f = &mut self.factors;
        let mut rs_inv = std::mem::take(&mut f.rs_next);
        if f.scaled {
            let _s = rsprobe::scope!(DEBUG, "row scaling");
            row_scale_inv_raw(f.n, &f.input_rows, values, true, &mut rs_inv);
        }

        struct RJob<'s, T> {
            b: usize,
            l_v: &'s mut [T],
            u_v: &'s mut [T],
            ud: &'s mut [T],
            f_v: &'s mut [T],
        }
        let nblocks = f.block_ptr.len() - 1;
        let threads = if f.serial { 1 } else { rspool::threads() };
        let plan = &f.plan;
        let forced_mode = {
            #[cfg(test)]
            {
                plan.forced
            }
            #[cfg(not(test))]
            {
                None::<Mode>
            }
        };
        let fast_serial = (threads <= 1 || (f.tuned.threads == threads && f.tuned.ways.is_empty()))
            && forced_mode.is_none();
        if fast_serial {
            let mut scratch = std::mem::take(&mut f.scratch);
            let replay = Replay {
                arch: pulp::Arch::new(),
                col_ptr: &f.input_col_ptr,
                row_idx: &f.input_rows,
                values,
                rs_inv: if f.scaled { &rs_inv } else { &f.rs_inv },
                scaled: f.scaled,
                col_perm: &f.col_perm,
                scatter_target: &f.scatter_target,
                l_colptr: &f.l_colptr,
                l_rowidx: &f.l_rowidx,
                u_colptr: &f.u_colptr,
                u_rowidx: &f.u_rowidx,
                sn_last: &f.sn_last,
                u_dense: &f.u_dense,
                l_widest: f.l_widest,
            };
            let (mut lv, mut uv) = (f.l_val.as_mut_slice(), f.u_val.as_mut_slice());
            let (mut ud, mut fv) = (f.udiag.as_mut_slice(), f.f_val.as_mut_slice());
            let mut res = Ok(());
            for b in 0..nblocks {
                if let Err(e) = interrupt_check(int_flag) {
                    res = Err(e);
                    break;
                }
                let (bs, be) = (f.block_ptr[b], f.block_ptr[b + 1]);
                let bases = (f.l_colptr[bs], f.u_colptr[bs], f.f_colptr[bs]);
                let ptrs = BlockPtrs {
                    l_v: PanelPtr(
                        take_prefix(&mut lv, f.l_colptr[be] - f.l_colptr[bs]).as_mut_ptr(),
                    ),
                    u_v: PanelPtr(
                        take_prefix(&mut uv, f.u_colptr[be] - f.u_colptr[bs]).as_mut_ptr(),
                    ),
                    ud: PanelPtr(take_prefix(&mut ud, be - bs).as_mut_ptr()),
                    f_v: PanelPtr(
                        take_prefix(&mut fv, f.f_colptr[be] - f.f_colptr[bs]).as_mut_ptr(),
                    ),
                };
                let need = be - bs + f.l_widest;
                if scratch.serial.len() < need {
                    scratch.serial.resize(need, T::zero());
                }
                // SAFETY: each block owns its slice prefixes exclusively.
                if let Err(e) = unsafe {
                    replay.block(
                        (bs, be),
                        bases,
                        ptrs,
                        &mut scratch.serial[..need],
                        &mut scratch.serial_panel,
                    )
                } {
                    res = Err(e);
                    break;
                }
            }
            f.scratch = scratch;
            if res.is_ok() && f.scaled {
                f.rs_next = std::mem::replace(&mut f.rs_inv, rs_inv);
            } else {
                f.rs_next = rs_inv;
            }
            if res.is_ok() {
                self.factored = true;
            }
            return res;
        }
        let started = rsprobe::Instant::now();
        if f.tuned.threads != threads {
            f.tuned.threads = threads;
            let scale = if T::COMPLEX { COMPLEX_OPS as f64 } else { 1.0 };
            f.tuned.ns_per_work = KLU_REPLAY_NS_PER_WORK as f64 * scale;
            f.tuned.ways = Decide::new(threads, f.tuned.ns_per_work).ways(plan, &f.block_ptr);
            f.tuned.current = None;
        }
        let at = f.tuned.fastest.next(threads);
        if at == 0 && !f.tuned.ways.is_empty() {
            f.tuned.fastest.offer(f.tuned.ways.len());
        }
        let way = if f.tuned.ways.is_empty() {
            Way::Serial
        } else if at < f.tuned.ways.len() {
            f.tuned.ways[at]
        } else {
            Way::Serial
        };
        let decide = Decide::new(threads, f.tuned.ns_per_work);
        let mut modes = std::mem::take(&mut f.modes);
        if f.tuned.current != Some(way) || modes.len() != plan.blocks.len() {
            modes.clear();
            for bp in &plan.blocks {
                let bn = f.block_ptr[bp.block + 1] - f.block_ptr[bp.block];
                modes.push(decide.mode(bp, bn, way));
            }
            f.tuned.current = Some(way);
        }
        if let Some(m) = forced_mode {
            modes.iter_mut().for_each(|x| *x = m);
            f.tuned.current = None;
        }
        let width_blocks = match way {
            Way::Blocks(w) => w,
            _ => 1,
        };
        let serial = plan.total as f64 * decide.ns_per_work;
        let wide = width_blocks > 1 || modes.iter().any(|m| *m != Mode::Serial);
        let _replay = rsprobe::scope!(DEBUG, "replay");
        rsprobe::add!(DEBUG, "work", plan.total);
        rsprobe::add!(
            DEBUG,
            "factor_nnz",
            f.l_val.len() + f.u_val.len() + f.udiag.len()
        );
        let mut scratch = std::mem::take(&mut f.scratch);
        if modes.iter().any(|m| matches!(m, Mode::Pipelined(_))) {
            scratch.next(f.n);
        }
        if wide && scratch.workers.len() < decide.threads {
            scratch
                .workers
                .resize_with(decide.threads, Default::default);
        }
        let mut next_job = {
            let (mut lv, mut uv) = (f.l_val.as_mut_slice(), f.u_val.as_mut_slice());
            let (mut ud, mut fv) = (f.udiag.as_mut_slice(), f.f_val.as_mut_slice());
            let (block_ptr, l_colptr) = (&f.block_ptr, &f.l_colptr);
            let (u_colptr, f_colptr) = (&f.u_colptr, &f.f_colptr);
            move |b: usize| {
                let (bs, be) = (block_ptr[b], block_ptr[b + 1]);
                RJob {
                    b,
                    l_v: take_prefix(&mut lv, l_colptr[be] - l_colptr[bs]),
                    u_v: take_prefix(&mut uv, u_colptr[be] - u_colptr[bs]),
                    ud: take_prefix(&mut ud, be - bs),
                    f_v: take_prefix(&mut fv, f_colptr[be] - f_colptr[bs]),
                }
            }
        };
        let (block_ptr, l_colptr) = (&f.block_ptr, &f.l_colptr);
        let (u_colptr, f_colptr, l_widest) = (&f.u_colptr, &f.f_colptr, f.l_widest);
        let replay = Replay {
            arch: pulp::Arch::new(),
            col_ptr: &f.input_col_ptr,
            row_idx: &f.input_rows,
            values,
            rs_inv: if f.scaled { &rs_inv } else { &f.rs_inv },
            scaled: f.scaled,
            col_perm: &f.col_perm,
            scatter_target: &f.scatter_target,
            l_colptr,
            l_rowidx: &f.l_rowidx,
            u_colptr,
            u_rowidx: &f.u_rowidx,
            sn_last: &f.sn_last,
            u_dense: &f.u_dense,
            l_widest,
        };
        let replay = &replay;
        let keep_lowest = |slot: &std::sync::Mutex<Option<RslabError>>, e: RslabError| {
            let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
            let lower = match (&e, &*slot) {
                (_, None) => true,
                (RslabError::Interrupted, _) => true,
                (
                    RslabError::SingularBasis { column: c1 },
                    Some(RslabError::SingularBasis { column: c0 }),
                ) => c1 < c0,
                _ => false,
            };
            if lower {
                *slot = Some(e);
            }
        };
        let xs_ref = &scratch.workers;
        let with_work = |k: usize, run: &mut dyn FnMut(&mut WorkerBuf<T>)| {
            let free =
                (xs_ref.iter().cycle().skip(k).take(xs_ref.len())).find_map(|m| m.try_lock().ok());
            match free {
                Some(mut w) => run(&mut w),
                None => run(&mut WorkerBuf::default()),
            }
        };
        let decide_ref = &decide;
        let replay_levels = |bp: &BlockPlan,
                             bs: usize,
                             bases: (usize, usize, usize),
                             p: BlockPtrs<T>,
                             x: &mut [T],
                             panel: &mut Vec<T>|
         -> Result<(), RslabError> {
            let bn = x.len();
            for l in 0..bp.level_work.len() {
                interrupt_check(int_flag)?;
                let cols = &bp.level_cols[bp.level_ptr[l] as usize..bp.level_ptr[l + 1] as usize];
                if cols.len() == 1 {
                    let j = cols[0] as usize;
                    if let Some(q) = replay.wide_end(j, bs) {
                        // SAFETY: single wide supernode owns its output slots; all
                        // external columns `< j` completed in earlier levels.
                        unsafe {
                            replay.panel(
                                (j, q),
                                (bs, bases, p),
                                (x, panel),
                                decide_ref.threads,
                                None,
                                Some(&with_work),
                            )?;
                        }
                        continue;
                    }
                }
                if cols.len() < decide_ref.threads && bp.has_wide {
                    let has_any_wide = cols
                        .iter()
                        .any(|&j| replay.wide_end(j as usize, bs).is_some());
                    if has_any_wide {
                        for &jc in cols {
                            let j = jc as usize;
                            if let Some(q) = replay.wide_end(j, bs) {
                                // SAFETY: wide supernode owns its output slots.
                                unsafe {
                                    replay.panel(
                                        (j, q),
                                        (bs, bases, p),
                                        (x, panel),
                                        decide_ref.threads,
                                        None,
                                        Some(&with_work),
                                    )?;
                                }
                            } else {
                                // SAFETY: column owns its output slots.
                                unsafe {
                                    replay.columns(
                                        std::iter::once(j),
                                        bs,
                                        bases,
                                        p,
                                        (x, panel),
                                        None,
                                    )?;
                                }
                            }
                        }
                        continue;
                    }
                }
                let (k, _) = decide_ref.level(bp, l);
                let cols_of = move |q: std::ops::Range<usize>| cols[q].iter().map(|&j| j as usize);
                if k < 2 {
                    // SAFETY: the level's columns, one after the other.
                    unsafe {
                        replay.columns(cols_of(0..cols.len()), bs, bases, p, (x, panel), None)?
                    };
                    continue;
                }
                let per = decide_ref.level_per(bp, l, k);
                let failed: std::sync::Mutex<Option<RslabError>> = std::sync::Mutex::new(None);
                rspool::run_width(cols.len().div_ceil(per), k, &|q| {
                    with_work(q, &mut |buf: &mut WorkerBuf<T>| {
                        if buf.x.len() < bn {
                            buf.x.resize(bn, T::zero());
                        }
                        let n = cols.len();
                        let mine = cols_of((q * per).min(n)..((q + 1) * per).min(n));
                        // SAFETY: the columns of one level write disjoint
                        // slots and read `L` columns of earlier levels.
                        if let Err(e) = unsafe {
                            replay.columns(
                                mine,
                                bs,
                                bases,
                                p,
                                (&mut buf.x[..bn], &mut buf.panel),
                                None,
                            )
                        } {
                            keep_lowest(&failed, e);
                        }
                    });
                });
                if let Some(e) = failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    return Err(e);
                }
            }
            Ok(())
        };
        // https://doi.org/10.1109/TCAD.2012.2217964
        let replay_pipelined = |(bs, be): (usize, usize),
                                bases: (usize, usize, usize),
                                p: BlockPtrs<T>,
                                k: usize|
         -> Result<(), RslabError> {
            use std::sync::atomic::{AtomicBool, Ordering as AOrd};
            let (bn, epoch, done) = (be - bs + l_widest, scratch.epoch, &scratch.done);
            let next = AtomicUsize::new(bs & !(PIPE_RUN - 1));
            let stop = AtomicBool::new(false);
            let failed: std::sync::Mutex<Option<RslabError>> = std::sync::Mutex::new(None);
            let pieces = k.min((be - bs).div_ceil(PIPE_RUN)).max(1);
            rspool::run_width(pieces, pieces, &|q| {
                with_work(q, &mut |buf: &mut WorkerBuf<T>| {
                    if buf.x.len() < bn {
                        buf.x.resize(bn, T::zero());
                    }
                    let w = &mut buf.x[..bn];
                    while !stop.load(AOrd::Relaxed) {
                        if let Err(e) = interrupt_check(int_flag) {
                            stop.store(true, AOrd::Relaxed);
                            keep_lowest(&failed, e);
                            return;
                        }
                        let j0 = next.fetch_add(PIPE_RUN, AOrd::Relaxed);
                        if j0 >= be {
                            return;
                        }
                        let run = j0.max(bs)..(j0 + PIPE_RUN).min(be);
                        // SAFETY: a pipelined column writes only its own
                        // slots and reads the `L` columns that `done` marks.
                        if let Err(e) = unsafe {
                            replay.columns(
                                run,
                                bs,
                                bases,
                                p,
                                (w, &mut buf.panel),
                                Some((done, epoch)),
                            )
                        } {
                            keep_lowest(&failed, e);
                        }
                    }
                });
            });
            match failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
                Some(e) => Err(e),
                None => Ok(()),
            }
        };
        let plan_at = |cursor: &mut usize, b: usize| -> Option<usize> {
            while plan.blocks.get(*cursor).is_some_and(|p| p.block < b) {
                *cursor += 1;
            }
            plan.blocks
                .get(*cursor)
                .is_some_and(|p| p.block == b)
                .then_some(*cursor)
        };
        let modes_ref = &modes;
        let replay_block = |job: RJob<'_, T>,
                            x: &mut Vec<T>,
                            panel: &mut Vec<T>,
                            at: Option<usize>|
         -> Result<(), RslabError> {
            let b = job.b;
            let (bs, be) = (block_ptr[b], block_ptr[b + 1]);
            let bases = (l_colptr[bs], u_colptr[bs], f_colptr[bs]);
            let ptrs = BlockPtrs {
                l_v: PanelPtr(job.l_v.as_mut_ptr()),
                u_v: PanelPtr(job.u_v.as_mut_ptr()),
                ud: PanelPtr(job.ud.as_mut_ptr()),
                f_v: PanelPtr(job.f_v.as_mut_ptr()),
            };
            let mode = at.map(|i| (&plan.blocks[i], modes_ref[i]));
            // https://github.com/milanofthe/rslab/issues/290
            if let Some((bp, Mode::Pipelined(k))) = mode {
                let _s = rsprobe::scope!(DEBUG, "pipelined");
                rsprobe::add!(DEBUG, "work", bp.work);
                return replay_pipelined((bs, be), bases, ptrs, k);
            }
            let need = be - bs + l_widest;
            if x.len() < need {
                x.resize(need, T::zero());
            }
            let x = &mut x[..need];
            if let Some((bp, Mode::Levels)) = mode {
                let _s = rsprobe::scope!(DEBUG, "levels");
                rsprobe::add!(DEBUG, "work", bp.work);
                return replay_levels(bp, bs, bases, ptrs, x, panel);
            }
            let _s = at.map(|_| rsprobe::scope!(DEBUG, "serial block"));
            if let Some(i) = at {
                rsprobe::add!(DEBUG, "work", plan.blocks[i].work);
            }
            // SAFETY: the block is owned whole by this closure.
            unsafe { replay.block((bs, be), bases, ptrs, x, panel) }
        };
        let res = if width_blocks > 1 {
            let runs = decide.dispatch.ranges(serial, f.n, width_blocks).max(1);
            let target = f.n.div_ceil(runs).max(1);
            let mut pieces: Vec<std::sync::Mutex<Vec<RJob<'_, T>>>> = Vec::new();
            let mut run: Vec<RJob<'_, T>> = Vec::new();
            let mut run_start = 0;
            let mut prep_err = None;
            for b in 0..nblocks {
                if let Err(e) = interrupt_check(int_flag) {
                    prep_err = Some(e);
                    break;
                }
                if !run.is_empty() && block_ptr[b + 1] - run_start > target {
                    pieces.push(std::sync::Mutex::new(std::mem::take(&mut run)));
                }
                if run.is_empty() {
                    run_start = block_ptr[b];
                }
                run.push(next_job(b));
            }
            if let Some(e) = prep_err {
                Err(e)
            } else {
                pieces.push(std::sync::Mutex::new(run));
                let failed: std::sync::Mutex<Option<(usize, RslabError)>> =
                    std::sync::Mutex::new(None);
                rspool::run_width(pieces.len(), width_blocks, &|q| {
                    let mut jobs = Some(std::mem::take(
                        &mut *pieces[q].lock().unwrap_or_else(|e| e.into_inner()),
                    ));
                    with_work(q, &mut |buf: &mut WorkerBuf<T>| {
                        let mut cursor = 0;
                        for job in jobs.take().into_iter().flatten() {
                            let b = job.b;
                            let at = plan_at(&mut cursor, b);
                            let r = interrupt_check(int_flag)
                                .and_then(|()| replay_block(job, &mut buf.x, &mut buf.panel, at));
                            if let Err(e) = r {
                                let mut slot = failed.lock().unwrap_or_else(|e| e.into_inner());
                                if slot.as_ref().is_none_or(|(b0, _)| b < *b0) {
                                    *slot = Some((b, e));
                                }
                                return;
                            }
                        }
                    });
                });
                match failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    Some((_, e)) => Err(e),
                    None => Ok(()),
                }
            }
        } else {
            let mut cursor = 0;
            let mut err = Ok(());
            for b in 0..nblocks {
                if let Err(e) = interrupt_check(int_flag) {
                    err = Err(e);
                    break;
                }
                let at = plan_at(&mut cursor, b);
                if let Err(e) = replay_block(
                    next_job(b),
                    &mut scratch.serial,
                    &mut scratch.serial_panel,
                    at,
                ) {
                    err = Err(e);
                    break;
                }
            }
            err
        };
        if res.is_ok() {
            let ns = started.elapsed().as_nanos() as u64;
            f.tuned.fastest.record(at, ns);
            if matches!(way, Way::Serial) && plan.total > 0 {
                f.tuned.ns_per_work = ns as f64 / plan.total as f64;
            }
            if f.scaled {
                f.rs_next = std::mem::replace(&mut f.rs_inv, rs_inv);
            } else {
                f.rs_next = rs_inv;
            }
        } else {
            f.rs_next = rs_inv;
        }
        f.scratch = scratch;
        f.modes = modes;
        if res.is_ok() {
            self.factored = true;
        }
        res
    }
}
