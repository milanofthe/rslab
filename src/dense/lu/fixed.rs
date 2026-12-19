//! This module contains the fixed-size (`3..=16`) SIMD `f64` dense LU
//! factorization, triangular solve, and one-shot solve kernels, together with
//! the const-generic dispatcher [`dispatch_fixed_n`].

use pulp::{Arch, Simd, WithSimd};

use super::{simd_axpy_f64, simd_dot_f64, simd_scale_f64, valid_pivot_f64, SolveArgs};
use crate::error::RslabError;

#[inline(always)]
fn factor_fixed_simd<S: Simd, const N: usize>(
    simd: S,
    col: &mut [[f64; N]; N],
    mut pivots: Option<&mut [usize; N]>,
    mut rhs: Option<&mut [[f64; N]]>,
) -> Result<(), RslabError> {
    let keep_lower = pivots.is_some();
    for k in 0..N {
        let mut p = k;
        let mut best = col[k][k].abs();
        for (i, &entry) in col[k].iter().enumerate().skip(k + 1) {
            let v = entry.abs();
            if v > best {
                best = v;
                p = i;
            }
        }
        if let Some(pivs) = pivots.as_deref_mut() {
            pivs[k] = p;
        }
        if p != k {
            let start = if keep_lower { 0 } else { k };
            for c in col.iter_mut().skip(start) {
                c.swap(k, p);
            }
            if let Some(x_cols) = rhs.as_deref_mut() {
                for xc in x_cols.iter_mut() {
                    xc.swap(k, p);
                }
            }
        }
        let piv = col[k][k];
        if !valid_pivot_f64(piv) {
            return Err(RslabError::NumericallyRankDeficient);
        }
        let inv = 1.0 / piv;
        if N > S::F64_LANES && inv.is_finite() {
            simd_scale_f64(simd, &mut col[k][k + 1..N], inv);
        } else if inv.is_finite() {
            for v in &mut col[k][k + 1..N] {
                *v *= inv;
            }
        } else {
            for v in &mut col[k][k + 1..N] {
                *v /= piv;
            }
        }
        let (left, right) = col.split_at_mut(k + 1);
        let lk = &left[k][k + 1..N];
        if N > S::F64_LANES {
            for cj in right.iter_mut() {
                let u = cj[k];
                simd_axpy_f64(simd, &mut cj[k + 1..N], lk, -u);
            }
            if let Some(x_cols) = rhs.as_deref_mut() {
                for xc in x_cols.iter_mut() {
                    let u = xc[k];
                    simd_axpy_f64(simd, &mut xc[k + 1..N], lk, -u);
                }
            }
        } else {
            for cj in right.iter_mut() {
                let u = -cj[k];
                for (dst, &l) in cj[k + 1..N].iter_mut().zip(lk.iter()) {
                    *dst = l.mul_add(u, *dst);
                }
            }
            if let Some(x_cols) = rhs.as_deref_mut() {
                for xc in x_cols.iter_mut() {
                    let u = -xc[k];
                    for (dst, &l) in xc[k + 1..N].iter_mut().zip(lk.iter()) {
                        *dst = l.mul_add(u, *dst);
                    }
                }
            }
        }
    }
    Ok(())
}

#[inline(always)]
fn back_sub_fixed_simd<S: Simd, const N: usize>(simd: S, col: &[[f64; N]; N], xc: &mut [f64; N]) {
    if N > S::F64_LANES {
        for k in (0..N).rev() {
            let xk = xc[k] / col[k][k];
            xc[k] = xk;
            simd_axpy_f64(simd, &mut xc[..k], &col[k][..k], -xk);
        }
    } else {
        for k in (0..N).rev() {
            let xk = xc[k] / col[k][k];
            xc[k] = xk;
            let neg = -xk;
            for i in 0..k {
                xc[i] = col[k][i].mul_add(neg, xc[i]);
            }
        }
    }
}

#[inline(always)]
fn solve_fixed_simd<S: Simd, const N: usize>(
    simd: S,
    col: &[[f64; N]; N],
    pivots: &[usize; N],
    x: &mut [f64],
    nrhs: usize,
    transpose: bool,
) {
    for xc in x.as_chunks_mut::<N>().0.iter_mut().take(nrhs) {
        if !transpose {
            for (k, &p) in pivots.iter().enumerate() {
                if p != k {
                    xc.swap(k, p);
                }
            }
            if N > S::F64_LANES {
                for k in 0..N {
                    let xk = xc[k];
                    simd_axpy_f64(simd, &mut xc[k + 1..N], &col[k][k + 1..N], -xk);
                }
            } else {
                for k in 0..N {
                    let xk = -xc[k];
                    for i in k + 1..N {
                        xc[i] = col[k][i].mul_add(xk, xc[i]);
                    }
                }
            }
            back_sub_fixed_simd::<S, N>(simd, col, xc);
        } else {
            for k in 0..N {
                let s = xc[k] - simd_dot_f64(simd, &col[k][..k], &xc[..k]);
                xc[k] = s / col[k][k];
            }
            for k in (0..N).rev() {
                xc[k] -= simd_dot_f64(simd, &col[k][k + 1..N], &xc[k + 1..N]);
            }
            for (k, &p) in pivots.iter().enumerate().rev() {
                if p != k {
                    xc.swap(k, p);
                }
            }
        }
    }
}

struct FactorFixed<'a, 'b, const N: usize> {
    packed: &'a mut [f64],
    pivots: &'b mut [usize],
}

impl<const N: usize> WithSimd for FactorFixed<'_, '_, N> {
    type Output = Result<(), RslabError>;
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        debug_assert!(self.packed.len() >= N * N && self.pivots.len() >= N);
        // SAFETY: `packed` has at least `N * N` elements and `pivots` at least `N`.
        let (col, piv) = unsafe {
            (
                &mut *(self.packed.as_mut_ptr().cast::<[[f64; N]; N]>()),
                &mut *(self.pivots.as_mut_ptr().cast::<[usize; N]>()),
            )
        };
        factor_fixed_simd::<S, N>(simd, col, Some(piv), None)
    }
}

struct SolveFixed<'a, 'b, 'c, const N: usize>(SolveArgs<'a, 'b, 'c>);

impl<const N: usize> WithSimd for SolveFixed<'_, '_, '_, N> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let a = self.0;
        debug_assert!(a.packed.len() >= N * N && a.pivots.len() >= N);
        // SAFETY: `packed` has at least `N * N` elements and `pivots` at least `N`.
        let (col, piv) = unsafe {
            (
                &*(a.packed.as_ptr().cast::<[[f64; N]; N]>()),
                &*(a.pivots.as_ptr().cast::<[usize; N]>()),
            )
        };
        solve_fixed_simd::<S, N>(simd, col, piv, a.x, a.nrhs, a.transpose);
    }
}

struct OneShotFixed<'a, const N: usize> {
    a: &'a [f64],
    b: &'a [f64],
    nrhs: usize,
    out: &'a mut [f64],
}

impl<const N: usize> WithSimd for OneShotFixed<'_, N> {
    type Output = Result<(), RslabError>;
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let mut col = std::mem::MaybeUninit::<[[f64; N]; N]>::uninit();
        let ptr = col.as_mut_ptr().cast::<f64>();
        for i in 0..N {
            let row = &self.a[i * N..(i + 1) * N];
            for (j, &v) in row.iter().enumerate() {
                // SAFETY: every `(i, j)` in `0..N x 0..N` is written once.
                unsafe { *ptr.add(j * N + i) = v };
            }
        }
        // SAFETY: all `N * N` entries were initialized above.
        let mut col = unsafe { col.assume_init() };
        self.out.copy_from_slice(self.b);
        let x_cols = &mut self.out.as_chunks_mut::<N>().0[..self.nrhs];
        factor_fixed_simd::<S, N>(simd, &mut col, None, Some(x_cols))?;
        for xc in x_cols.iter_mut() {
            back_sub_fixed_simd::<S, N>(simd, &col, xc);
        }
        Ok(())
    }
}

pub(super) trait FixedDispatch<R> {
    fn run<const N: usize>(self, use_simd: bool) -> R;
}

#[inline]
pub(super) fn dispatch_fixed_n<R>(n: usize, op: impl FixedDispatch<R>) -> Option<R> {
    match n {
        3 => Some(op.run::<3>(false)),
        4 => Some(op.run::<4>(true)),
        5 => Some(op.run::<5>(true)),
        6 => Some(op.run::<6>(true)),
        7 => Some(op.run::<7>(true)),
        8 => Some(op.run::<8>(true)),
        9 => Some(op.run::<9>(true)),
        10 => Some(op.run::<10>(true)),
        11 => Some(op.run::<11>(true)),
        12 => Some(op.run::<12>(true)),
        13 => Some(op.run::<13>(true)),
        14 => Some(op.run::<14>(true)),
        15 => Some(op.run::<15>(true)),
        16 => Some(op.run::<16>(true)),
        _ => None,
    }
}

#[inline(always)]
fn run_with_simd<J: WithSimd>(use_simd: bool, job: J) -> J::Output {
    if use_simd {
        Arch::new().dispatch(job)
    } else {
        job.with_simd(pulp::Scalar::new())
    }
}

pub(super) struct FactorFixedOp<'a, 'b>(pub(super) &'a mut [f64], pub(super) &'b mut [usize]);

impl FixedDispatch<Result<(), RslabError>> for FactorFixedOp<'_, '_> {
    #[inline(always)]
    fn run<const N: usize>(self, use_simd: bool) -> Result<(), RslabError> {
        run_with_simd(
            use_simd,
            FactorFixed::<N> {
                packed: self.0,
                pivots: self.1,
            },
        )
    }
}

pub(super) struct SolveFixedOp<'a, 'b, 'c>(pub(super) SolveArgs<'a, 'b, 'c>);

impl FixedDispatch<()> for SolveFixedOp<'_, '_, '_> {
    #[inline(always)]
    fn run<const N: usize>(self, use_simd: bool) {
        run_with_simd(use_simd, SolveFixed::<N>(self.0));
    }
}

pub(super) struct OneShotFixedOp<'a>(
    pub(super) &'a [f64],
    pub(super) &'a [f64],
    pub(super) usize,
    pub(super) &'a mut [f64],
);

impl FixedDispatch<Result<(), RslabError>> for OneShotFixedOp<'_> {
    #[inline(always)]
    fn run<const N: usize>(self, use_simd: bool) -> Result<(), RslabError> {
        run_with_simd(
            use_simd,
            OneShotFixed::<N> {
                a: self.0,
                b: self.1,
                nrhs: self.2,
                out: self.3,
            },
        )
    }
}
