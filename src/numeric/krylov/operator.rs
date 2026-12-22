//! The operator and preconditioner interfaces of the Krylov solvers, with
//! their implementations for the sparse matrices and every factor type.

use crate::constants::{SCAN_NS_PER_ENTRY, SOLVE_RHS_TILE};
use crate::error::RslabError;
use crate::numeric::ldlt::LdltSolver;
use crate::numeric::settings::Settings;
use crate::parallel::ScalarRates;
use crate::scalar::Scalar;
use crate::sparse::csc::CscMatrix;
use crate::sparse::general::GeneralCsc;
use num_complex::Complex;
use std::any::Any;
use std::sync::Mutex;

/// A linear operator `A`: applies `y = A x`. The Krylov solvers depend only on
/// this trait, so the operator may be an explicit sparse matrix
/// ([`CscMatrix`] symmetric / [`GeneralCsc`] general) **or matrix-free** - e.g.
/// a fast multipole (FMM/MLFMA) MoM operator the caller implements. RSLAB then
/// only factors the sparse near-field as the [`Preconditioner`].
pub trait LinearOperator<T: Scalar> {
    /// The system dimension.
    fn n(&self) -> usize;
    /// Write `y <- A x`. `x` and `y` have length `n`.
    fn apply(&self, x: &[T], y: &mut [T]);
    /// Block apply: `Y[:,c] <- A X[:,c]` for `c in 0..s`, with `X`,`Y` **column-
    /// major** `nxs` (RHS `c` is the contiguous slice `[c*n, (c+1)*n)`). The
    /// default loops the single-vector [`apply`](Self::apply); explicit-matrix
    /// operators override it with an amortized block matvec (each matrix entry
    /// loaded once for all `s` columns - the BLAS-3 arithmetic intensity that
    /// makes a multi-RHS solve pay over `s` separate ones).
    fn apply_block(&self, x: &[T], y: &mut [T], s: usize) {
        let n = self.n();
        for c in 0..s {
            self.apply(&x[c * n..c * n + n], &mut y[c * n..c * n + n]);
        }
    }
}

static SPMV_RATE: ScalarRates = ScalarRates::new(SCAN_NS_PER_ENTRY);

#[inline]
fn csc_apply_tile<T: Scalar, const SYM: bool, const W: usize>(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[T],
    x: &[T],
    y: &mut [T],
) {
    y.fill(T::zero());
    let mut y_rest = y;
    let mut y_cols: [&mut [T]; W] = std::array::from_fn(|_| {
        let (col, tail) = std::mem::take(&mut y_rest).split_at_mut(n);
        y_rest = tail;
        col
    });
    let x_cols: [&[T]; W] = std::array::from_fn(|c| &x[c * n..(c + 1) * n]);
    for j in 0..n {
        let xj: [T; W] = std::array::from_fn(|c| x_cols[c][j]);
        let mut acc = [T::zero(); W];
        let range = col_ptr[j]..col_ptr[j + 1];
        for (&i, &v) in row_idx[range.clone()].iter().zip(&values[range]) {
            for (yc, &xjc) in y_cols.iter_mut().zip(&xj) {
                yc[i] = yc[i] + v * xjc;
            }
            if SYM && i != j {
                for (ac, xc) in acc.iter_mut().zip(&x_cols) {
                    *ac = *ac + v * xc[i];
                }
            }
        }
        if SYM {
            for (yc, &ac) in y_cols.iter_mut().zip(&acc) {
                yc[j] = yc[j] + ac;
            }
        }
    }
}

fn csc_apply_slice<T: Scalar, const SYM: bool>(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[T],
    x: &[T],
    y: &mut [T],
) {
    let cols = y.len() / n;
    let mut c = 0;
    while c + SOLVE_RHS_TILE <= cols {
        let span = c * n..(c + SOLVE_RHS_TILE) * n;
        csc_apply_tile::<T, SYM, SOLVE_RHS_TILE>(
            n,
            col_ptr,
            row_idx,
            values,
            &x[span.clone()],
            &mut y[span],
        );
        c += SOLVE_RHS_TILE;
    }
    let rest_x = &x[c * n..cols * n];
    let rest_y = &mut y[c * n..cols * n];
    match cols - c {
        0 => {}
        1 => csc_apply_tile::<T, SYM, 1>(n, col_ptr, row_idx, values, rest_x, rest_y),
        2 => csc_apply_tile::<T, SYM, 2>(n, col_ptr, row_idx, values, rest_x, rest_y),
        3 => csc_apply_tile::<T, SYM, 3>(n, col_ptr, row_idx, values, rest_x, rest_y),
        _ => {
            for col in c..cols {
                let span = col * n..(col + 1) * n;
                csc_apply_tile::<T, SYM, 1>(
                    n,
                    col_ptr,
                    row_idx,
                    values,
                    &x[span.clone()],
                    &mut y[span],
                );
            }
        }
    }
}

#[inline]
fn csc_apply_block<T: Scalar, const SYM: bool>(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[T],
    x: &[T],
    y: &mut [T],
    s: usize,
) {
    if n == 0 || s == 0 {
        return;
    }
    let x = &x[..n * s];
    let y = &mut y[..n * s];
    if s == 1 {
        csc_apply_tile::<T, SYM, 1>(n, col_ptr, row_idx, values, x, y);
        return;
    }
    let ops_per_col = if SYM { 2 * values.len() } else { values.len() };
    let work = rspool::Work::of(
        ops_per_col.max(n).saturating_mul(s) as f64,
        SPMV_RATE.of::<T>(),
    );
    rspool::chunks_mut(y, n, work, |c0, y_part| {
        let cols = y_part.len() / n;
        let x_part = &x[c0 * n..(c0 + cols) * n];
        csc_apply_slice::<T, SYM>(n, col_ptr, row_idx, values, x_part, y_part);
    });
}

impl<T: Scalar> LinearOperator<T> for CscMatrix<T> {
    fn n(&self) -> usize {
        self.n
    }
    fn apply(&self, x: &[T], y: &mut [T]) {
        self.symv(x, y);
    }
    fn apply_block(&self, x: &[T], y: &mut [T], s: usize) {
        csc_apply_block::<T, true>(self.n, &self.col_ptr, &self.row_idx, &self.values, x, y, s);
    }
}

impl<T: Scalar> LinearOperator<T> for GeneralCsc<T> {
    fn n(&self) -> usize {
        self.n
    }
    fn apply(&self, x: &[T], y: &mut [T]) {
        self.matvec(x, y);
    }
    fn apply_block(&self, x: &[T], y: &mut [T], s: usize) {
        csc_apply_block::<T, false>(self.n, &self.col_ptr, &self.row_idx, &self.values, x, y, s);
    }
}

/// Scaling and accumulation mode for fused preconditioner block applies.
#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct ApplyMode<'a> {
    pub scale: Option<&'a [f64]>,
    pub add: bool,
}

impl ApplyMode<'_> {
    pub const PLAIN: Self = Self {
        scale: None,
        add: false,
    };
}

/// A preconditioner `M ~ A`: applies `z = M^-1 r`. Implemented by the direct
/// solvers (see [`Factorization`]), the low-precision factors and
/// [`NoPreconditioner`] (the unpreconditioned baseline).
pub trait Preconditioner<T: Scalar> {
    /// Write `z <- M^-1 r`. `r` and `z` have length `n`.
    fn apply(&self, r: &[T], z: &mut [T]) -> Result<(), RslabError>;
    /// Block apply: `Z[:,c] <- M^-1 R[:,c]` for `c in 0..s`, with `R`,`Z` **column-
    /// major** `nxs`. The default loops [`apply`](Self::apply); a factored solver
    /// overrides it with a block triangular solve (`solve_many`) that loads each
    /// `L`/`D`/`U` value once for all `s` columns.
    fn apply_block(&self, r: &[T], z: &mut [T], s: usize, n: usize) -> Result<(), RslabError> {
        for c in 0..s {
            self.apply(&r[c * n..c * n + n], &mut z[c * n..c * n + n])?;
        }
        Ok(())
    }
    /// Apply the preconditioner with optional symmetric diagonal scaling
    /// (`D M^-1 D`) and optional accumulation into `z`, fusing both with any
    /// internal permutation when supported.
    #[doc(hidden)]
    fn apply_block_scaled(
        &self,
        _vecs: (&[T], &mut [T]),
        _dims: (usize, usize),
        _mode: ApplyMode<'_>,
    ) -> Option<Result<(), RslabError>> {
        None
    }

    /// Apply the preconditioner directly from and to a wider scalar slice,
    /// fusing precision conversion, optional symmetric diagonal scaling in the
    /// wider precision, and optional accumulation with any internal permutation
    /// when the preconditioner supports it.
    #[doc(hidden)]
    fn apply_block_converted<H: Scalar<Low = T>>(
        &self,
        _vecs: (&[H], &mut [H]),
        _dims: (usize, usize),
        _mode: ApplyMode<'_>,
    ) -> Option<Result<(), RslabError>>
    where
        Self: Sized,
    {
        None
    }
}

/// The identity preconditioner `M = I` (`z = r`): unpreconditioned iteration,
/// the baseline against which a real preconditioner's iteration count is read.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoPreconditioner;

impl<T: Scalar> Preconditioner<T> for NoPreconditioner {
    fn apply(&self, r: &[T], z: &mut [T]) -> Result<(), RslabError> {
        z.copy_from_slice(r);
        Ok(())
    }
}

struct MixedScratch<L> {
    r: Vec<L>,
    z: Vec<L>,
}

/// A factor computed in a lower-precision field, applied inside an iteration
/// in the higher one: `F` factors `A` demoted to its twin [`H::Low`](Scalar::Low)
/// and every solve demotes its right-hand side, solves and promotes the
/// result. As a [`Preconditioner`] it wraps any preconditioner of the lower
/// field, such as the LU of a demoted hierarchical matrix
/// ([`HMatrix::demoted`](crate::hmatrix::HMatrix::demoted)). The factor takes half the memory and its kernels run in single
/// precision; the Krylov method (or [`solve_refined`](Factorization::solve_refined)
/// against the full-precision matrix) recovers the accuracy of `H`, the
/// standard mixed-precision preconditioner for large MoM and FEM systems.
///
/// Build it from any factor of the demoted matrix, the analysis reused:
///
/// ```
/// # fn main() -> Result<(), rslab::RslabError> {
/// use rslab::prelude::*;
/// use num_complex::Complex64;
/// let a = GeneralCsc::<Complex64>::from_triplets(
///     2, &[0, 1, 0], &[0, 1, 1],
///     &[Complex64::new(4.0, 1.0), Complex64::new(3.0, 0.0), Complex64::new(1.0, 0.0)],
/// )?;
/// let sym = LuSymbolic::analyze(&a, &Settings::default())?;
/// let m = MixedPrecision::new(sym.factor(&a.demoted(), &Settings::default())?);
/// let z = Factorization::<Complex64>::solve(&m, &[Complex64::new(1.0, 0.0); 2])?;
/// # let _ = z; Ok(()) }
/// ```
pub struct MixedPrecision<F> {
    factor: F,
    scratch: Mutex<Option<Box<dyn Any + Send>>>,
}

impl<F> MixedPrecision<F> {
    /// Wrap a factor of the demoted matrix.
    pub fn new(factor: F) -> Self {
        Self {
            factor,
            scratch: Mutex::new(None),
        }
    }

    /// The low-precision factor.
    pub fn inner(&self) -> &F {
        &self.factor
    }

    /// Unwrap the low-precision factor.
    pub fn into_inner(self) -> F {
        self.factor
    }

    fn take_scratch<L: Scalar>(&self) -> Box<MixedScratch<L>> {
        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(boxed) = guard.take() {
            match boxed.downcast::<MixedScratch<L>>() {
                Ok(s) => return s,
                Err(other) => {
                    *guard = Some(other);
                }
            }
        }
        Box::new(MixedScratch {
            r: Vec::new(),
            z: Vec::new(),
        })
    }

    fn put_scratch<L: Scalar>(&self, scratch: Box<MixedScratch<L>>) {
        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let keep_existing = guard
            .as_ref()
            .and_then(|b| b.as_ref().downcast_ref::<MixedScratch<L>>())
            .is_some_and(|existing| {
                existing.r.capacity() + existing.z.capacity()
                    >= scratch.r.capacity() + scratch.z.capacity()
            });
        if !keep_existing {
            *guard = Some(scratch as Box<dyn Any + Send>);
        }
    }

    fn solve_through_low<H: Scalar>(
        &self,
        b: &[H],
        solve: impl FnOnce(&[H::Low]) -> Result<Vec<H::Low>, RslabError>,
    ) -> Result<Vec<H>, RslabError> {
        let mut scratch = self.take_scratch::<H::Low>();
        scratch.r.clear();
        scratch.r.extend(b.iter().map(|&v| v.demote()));
        let res = solve(&scratch.r);
        self.put_scratch(scratch);
        Ok(res?.into_iter().map(H::promote).collect())
    }

    #[cfg(test)]
    pub(super) fn scratch_ptrs<L: Scalar>(&self) -> Option<(usize, usize)> {
        let guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .and_then(|b| b.as_ref().downcast_ref::<MixedScratch<L>>())
            .map(|s| (s.r.as_ptr() as usize, s.z.as_ptr() as usize))
    }
}

impl<H: Scalar, F: Preconditioner<H::Low>> Preconditioner<H> for MixedPrecision<F> {
    fn apply(&self, r: &[H], z: &mut [H]) -> Result<(), RslabError> {
        self.apply_block(r, z, 1, r.len())
    }
    fn apply_block_scaled(
        &self,
        vecs: (&[H], &mut [H]),
        dims: (usize, usize),
        mode: ApplyMode<'_>,
    ) -> Option<Result<(), RslabError>> {
        self.factor.apply_block_converted(vecs, dims, mode)
    }

    fn apply_block(&self, r: &[H], z: &mut [H], s: usize, n: usize) -> Result<(), RslabError> {
        if let Some(res) = self.apply_block_scaled((r, z), (s, n), ApplyMode::PLAIN) {
            return res;
        }
        static COPY_RATE: crate::parallel::ScalarRates =
            crate::parallel::ScalarRates::new(crate::constants::SCAN_NS_PER_ENTRY);
        let len = n * s;
        let mut scratch = self.take_scratch::<H::Low>();
        let MixedScratch { r: r_buf, z: z_buf } = &mut *scratch;
        if r_buf.len() < len {
            r_buf.resize(len, H::Low::zero());
        }
        if z_buf.len() < len {
            z_buf.resize(len, H::Low::zero());
        }
        let r_low = &mut r_buf[..len];
        let z_low = &mut z_buf[..len];
        let work = rspool::Work::of(len as f64, COPY_RATE.of::<H>());
        rspool::chunks_mut(r_low, 1, work, |first, dst| {
            for (d, &src) in dst.iter_mut().zip(&r[first..]) {
                *d = src.demote();
            }
        });
        let res = self.factor.apply_block(r_low, z_low, s, n);
        if res.is_ok() {
            rspool::chunks_mut(&mut z[..len], 1, work, |first, dst| {
                for (d, &src) in dst.iter_mut().zip(&z_low[first..]) {
                    *d = H::promote(src);
                }
            });
        }
        self.put_scratch(scratch);
        res
    }
}

impl<H: Scalar, F: Factorization<H::Low>> Factorization<H> for MixedPrecision<F> {
    fn n(&self) -> usize {
        self.factor.n()
    }
    fn solve(&self, b: &[H]) -> Result<Vec<H>, RslabError> {
        self.solve_through_low(b, |b| self.factor.solve(b))
    }
    fn solve_many(&self, b: &[H], nrhs: usize) -> Result<Vec<H>, RslabError> {
        self.solve_through_low(b, |b| self.factor.solve_many(b, nrhs))
    }
    fn solve_transpose(&self, b: &[H]) -> Result<Vec<H>, RslabError> {
        self.solve_through_low(b, |b| self.factor.solve_transpose(b))
    }
    fn solve_refined(
        &self,
        a: &dyn crate::refine::RefineOperator<H>,
        b: &[H],
        policy: &crate::refine::RefinePolicy,
    ) -> Result<(Vec<H>, crate::refine::RefineOutcome), RslabError> {
        let mut x = Factorization::solve(self, b)?;
        let floors = Factorization::<H>::perturbations(self);
        let outcome = crate::refine::refine_in_place(a, &floors, b, &mut x, policy, |r| {
            Factorization::solve(self, r)
        })?;
        Ok((x, outcome))
    }
    fn factor_nnz(&self) -> usize {
        self.factor.factor_nnz()
    }
    fn n_perturbed(&self) -> usize {
        self.factor.n_perturbed()
    }
    fn perturbations(&self) -> std::borrow::Cow<'_, [crate::refine::PivotFloor<H>]> {
        let floors = self.factor.perturbations();
        floors.iter().map(|&f| f.promote()).collect()
    }
    fn log_det(&self) -> Result<(H, f64), RslabError> {
        let (phase, log_abs) = self.factor.log_det()?;
        Ok((H::promote(phase), log_abs))
    }
    fn det(&self) -> Result<H, RslabError> {
        let (phase, log_abs) = Factorization::<H>::log_det(self)?;
        Ok(phase * H::from_real(log_abs.exp()))
    }
    fn inverse(&self) -> Result<Vec<H>, RslabError> {
        Ok(self.factor.inverse()?.into_iter().map(H::promote).collect())
    }
    fn diagnostics(&self) -> crate::diagnostics::Diagnostics {
        self.factor.diagnostics()
    }
}

/// A `Complex<f32>` LDL^T factor preconditioning a `Complex<f64>` iteration.
pub type LowPrecisionPreconditioner = MixedPrecision<LdltSolver<Complex<f32>>>;

/// A `Complex<f32>` LU factor preconditioning a `Complex<f64>` iteration.
pub type LowPrecisionLu = MixedPrecision<crate::numeric::lu::LuSolver<Complex<f32>>>;

impl LowPrecisionPreconditioner {
    /// Demote `A` to `Complex<f32>` and factor it (static pivoting honoured
    /// via `opts`, e.g. `ZeroPivotAction::PerturbToEps`).
    pub fn factor(a: &CscMatrix<Complex<f64>>, opts: &Settings) -> Result<Self, RslabError> {
        Ok(Self::new(LdltSolver::factor(&a.demoted(), opts)?))
    }

    /// Stored factor fill (nnz of `L`), in single-precision entries.
    pub fn factor_nnz(&self) -> usize {
        self.factor.factor_nnz()
    }

    /// Number of statically perturbed pivots (see [`LdltSolver::n_perturbed`]).
    pub fn n_perturbed(&self) -> usize {
        self.factor.n_perturbed()
    }
}

impl LowPrecisionLu {
    /// Demote `A` to `Complex<f32>` and LU-factor it (options honoured:
    /// static pivoting for a preconditioner).
    pub fn factor(a: &GeneralCsc<Complex<f64>>, opts: &Settings) -> Result<Self, RslabError> {
        Ok(Self::new(crate::numeric::lu::LuSolver::factor(
            &a.demoted(),
            opts,
        )?))
    }

    /// Stored fill `nnz(L)+nnz(U)`, in single-precision entries.
    pub fn factor_nnz(&self) -> usize {
        self.factor.factor_nnz()
    }

    /// Number of statically perturbed pivots.
    pub fn n_perturbed(&self) -> usize {
        self.factor.n_perturbed()
    }
}

/// A direct solver: [`LdltSolver`], [`LuSolver`](crate::LuSolver) and
/// [`KluSolver`](crate::KluSolver). Each is also a [`Preconditioner`], so a
/// solver loop can hold `&dyn Factorization` and swap the symmetric, general
/// and circuit paths freely.
pub trait Factorization<T: Scalar>: Preconditioner<T> {
    /// The matrix dimension.
    fn n(&self) -> usize;
    /// Solve `A x = b`.
    fn solve(&self, b: &[T]) -> Result<Vec<T>, RslabError>;
    /// Solve `A X = B` for a column-major `n x nrhs` block.
    fn solve_many(&self, b: &[T], nrhs: usize) -> Result<Vec<T>, RslabError>;
    /// Solve `A^T x = b` (the plain transpose).
    fn solve_transpose(&self, b: &[T]) -> Result<Vec<T>, RslabError>;
    /// Solve `A x = b` with iterative refinement against `a`.
    fn solve_refined(
        &self,
        a: &dyn crate::refine::RefineOperator<T>,
        b: &[T],
        policy: &crate::refine::RefinePolicy,
    ) -> Result<(Vec<T>, crate::refine::RefineOutcome), RslabError>;
    /// Solve `A X = B` for a column-major `n x nrhs` block with iterative
    /// refinement against `a`.
    fn solve_refined_many(
        &self,
        a: &dyn crate::refine::RefineOperator<T>,
        b: &[T],
        nrhs: usize,
        policy: &crate::refine::RefinePolicy,
    ) -> Result<(Vec<T>, Vec<crate::refine::RefineOutcome>), RslabError> {
        let n = self.n();
        let mut x = self.solve_many(b, nrhs)?;
        let floors = self.perturbations();
        let mut outcomes = Vec::with_capacity(nrhs);
        for c in 0..nrhs {
            let range = c * n..(c + 1) * n;
            let outcome = crate::refine::refine_in_place(
                a,
                &floors,
                &b[range.clone()],
                &mut x[range],
                policy,
                |r| self.solve(r),
            )?;
            outcomes.push(outcome);
        }
        Ok((x, outcomes))
    }
    /// Stored factor entries, the memory metric.
    fn factor_nnz(&self) -> usize;
    /// Pivots lifted by the static regularization (0 for an exact factor).
    fn n_perturbed(&self) -> usize;
    /// The pivot floors `E`: the factor is of `A + E` (see
    /// [`LuSolver::perturbations`](crate::LuSolver::perturbations)).
    fn perturbations(&self) -> std::borrow::Cow<'_, [crate::refine::PivotFloor<T>]>;
    /// The determinant of `A` as `(phase, log|det A|)`; refused for a
    /// statically perturbed factor.
    fn log_det(&self) -> Result<(T, f64), RslabError>;
    /// The determinant of `A`.
    fn det(&self) -> Result<T, RslabError>;
    /// The dense inverse `A^-1`, column-major `n x n`.
    fn inverse(&self) -> Result<Vec<T>, RslabError>;
    /// Everything the factorization reports about itself.
    fn diagnostics(&self) -> crate::diagnostics::Diagnostics;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FusedScale(f32);

    impl Preconditioner<f32> for FusedScale {
        fn apply(&self, r: &[f32], z: &mut [f32]) -> Result<(), RslabError> {
            for (dst, &src) in z.iter_mut().zip(r) {
                *dst = src * self.0;
            }
            Ok(())
        }

        fn apply_block_converted<H: Scalar<Low = f32>>(
            &self,
            (r, z): (&[H], &mut [H]),
            (s, n): (usize, usize),
            mode: ApplyMode<'_>,
        ) -> Option<Result<(), RslabError>> {
            let (scale, add) = (mode.scale, mode.add);
            for c in 0..s {
                for row in 0..n {
                    let idx = c * n + row;
                    let src = match scale {
                        Some(d) => r[idx] * H::from_real(d[row]),
                        None => r[idx],
                    };
                    let val = H::promote(src.demote() * self.0);
                    let scaled = match scale {
                        Some(d) => val * H::from_real(d[row]),
                        None => val,
                    };
                    z[idx] = if add { z[idx] + scaled } else { scaled };
                }
            }
            Some(Ok(()))
        }
    }

    #[test]
    fn preconditioner_remains_dyn_compatible_and_mixed_precision_uses_fused_hook() {
        let dyn_pc: &dyn Preconditioner<f64> = &NoPreconditioner;
        let mut out = [0.0f64; 2];
        dyn_pc.apply(&[1.0, 2.0], &mut out).unwrap();
        assert_eq!(out, [1.0, 2.0]);

        let fused = MixedPrecision::new(FusedScale(2.5));
        let input = [1.0f64, -3.0, 4.0, 0.5];
        let mut z = [0.0f64; 4];
        fused.apply_block(&input, &mut z, 2, 2).unwrap();
        assert_eq!(z, [2.5, -7.5, 10.0, 1.25]);
        assert_eq!(fused.scratch_ptrs::<f32>(), None);

        let fallback = MixedPrecision::new(NoPreconditioner);
        fallback.apply_block(&input, &mut z, 2, 2).unwrap();
        assert_eq!(z, input);
        assert!(fallback.scratch_ptrs::<f32>().is_some());
    }
}
