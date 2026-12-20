//! What the three direct solvers share: the solve entry points with their
//! accounting and iterative refinement, and the [`Preconditioner`] and
//! [`Factorization`] impls. A solver provides [`SolveCore`], the raw
//! triangular solves; [`direct_solver!`] builds the rest from it.
//!
//! Right-hand-side blocks are column-major `n x nrhs` (`b[c * n + i]` is
//! row `i` of column `c`), like the Krylov panels.

use crate::diagnostics::SolveCounter;
use crate::error::RslabError;
use crate::refine::{refine_in_place, PivotFloor, RefineOperator, RefineOutcome, RefinePolicy};
use crate::scalar::Scalar;

/// The scratch of a solve, lent by the caller: sized by the first solve and
/// reused by every later one, so `solve_into` and its siblings on
/// [`KluSolver`](crate::KluSolver), [`LuSolver`](crate::LuSolver) and
/// [`LdltSolver`](crate::LdltSolver) allocate nothing once warm. One work
/// serves any direct solver and any number of right-hand sides; a thread
/// that solves concurrently keeps its own.
pub struct SolveWork<T> {
    pub(crate) y: Vec<T>,
    pub(crate) plan: crate::numeric::supernodal::solve::PlanWork<T>,
    pub(crate) gather: Vec<T>,
}

impl<T> Default for SolveWork<T> {
    fn default() -> Self {
        Self {
            y: Vec::new(),
            plan: Default::default(),
            gather: Vec::new(),
        }
    }
}

impl<T> SolveWork<T> {
    pub fn new() -> Self {
        Self::default()
    }
}

// https://github.com/milanofthe/rslab/issues/290
pub(crate) struct WorkPool<T>(std::sync::Mutex<Option<Box<SolveWork<T>>>>);

impl<T> Default for WorkPool<T> {
    fn default() -> Self {
        Self(std::sync::Mutex::new(None))
    }
}

impl<T> Clone for WorkPool<T> {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl<T> std::fmt::Debug for WorkPool<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WorkPool")
    }
}

impl<T> WorkPool<T> {
    pub(crate) fn with<R>(&self, f: impl FnOnce(&mut SolveWork<T>) -> R) -> R {
        let mut w = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        let r = f(&mut w);
        let _previous = self.0.lock().unwrap_or_else(|e| e.into_inner()).replace(w);
        r
    }
}

#[test]
fn overlapping_solves_leave_one_warm_workspace() {
    let pool = WorkPool::<f64>::default();
    pool.with(|first| {
        first.y.push(1.0);
        pool.with(|second| second.y.push(2.0));
    });
    pool.with(|warm| {
        assert!(warm.y.capacity() > 0);
        pool.with(|fresh| assert_eq!(fresh.y.capacity(), 0));
    });
}

#[test]
fn log_det_div_avoids_overflow_and_underflow() {
    use crate::test_constants::{gamma, LIBM_ULP, U32, U64, UC32, UC64};
    use num_complex::Complex;

    for scale in [1e200_f64, 1e-200_f64] {
        let mut d = LogDet::<f64>::one();
        d.div(-5.0 * scale);
        let (phase, log_abs) = d.parts();
        let want_log = -(5.0_f64.ln() + scale.ln());
        assert!((phase - (-1.0)).abs() <= gamma(4, U64));
        assert!(
            (log_abs - want_log).abs() <= 4.0 * LIBM_ULP * (want_log.abs() + 1.0),
            "f64 scale {scale:e}: got {log_abs}, want {want_log}"
        );

        let mut dc = LogDet::<Complex<f64>>::one();
        dc.div(Complex::new(3.0 * scale, 4.0 * scale));
        let (pc, lc) = dc.parts();
        assert!((pc - Complex::new(0.6, -0.8)).norm() <= gamma(8, UC64));
        assert!((lc - want_log).abs() <= 4.0 * LIBM_ULP * (want_log.abs() + 1.0));
    }

    for scale in [1e30_f32, 1e-30_f32] {
        let want_log = -(5.0_f64.ln() + (scale as f64).ln());
        let log_bound_32 = U32 + 4.0 * LIBM_ULP * (want_log.abs() + 1.0);
        let mut d32 = LogDet::<f32>::one();
        d32.div(-5.0 * scale);
        let (p32, l32) = d32.parts();
        assert!(((p32 as f64) - (-1.0)).abs() <= gamma(4, U32));
        assert!((l32 - want_log).abs() <= log_bound_32);

        let mut dc32 = LogDet::<Complex<f32>>::one();
        dc32.div(Complex::new(3.0 * scale, 4.0 * scale));
        let (pc32, lc32) = dc32.parts();
        let err = (Complex::new(pc32.re as f64, pc32.im as f64) - Complex::new(0.6, -0.8)).norm();
        assert!(err <= gamma(8, UC32));
        assert!((lc32 - want_log).abs() <= log_bound_32);
    }
}

pub(crate) trait SolveCore<T: Scalar> {
    /// The path's name in log records.
    const NAME: &'static str;
    fn dim(&self) -> usize;
    /// `A X = B` (or `A^T X = B`) for a column-major block `b` whose shape
    /// the caller has checked, into `x` of the same shape, without
    /// accounting.
    fn solve_raw_into(
        &self,
        b: &[T],
        nrhs: usize,
        transpose: bool,
        x: &mut [T],
        work: &mut SolveWork<T>,
    ) -> Result<(), RslabError>;
    /// [`solve_raw_into`](Self::solve_raw_into) into a fresh vector.
    fn solve_raw(&self, b: &[T], nrhs: usize, transpose: bool) -> Result<Vec<T>, RslabError> {
        let mut x = vec![T::zero(); b.len()];
        self.works()
            .with(|w| self.solve_raw_into(b, nrhs, transpose, &mut x, w))?;
        Ok(x)
    }
    fn counter(&self) -> &SolveCounter;
    /// The works of its own `solve*` calls ([`WorkPool`]).
    fn works(&self) -> &WorkPool<T>;
    /// The determinant of the matrix that was factored, from the pivots,
    /// the permutations and the scalings.
    fn log_det_raw(&self) -> Result<LogDet<T>, RslabError>;
    /// The pivot floors `E` of the factor, which is of `A + E`.
    fn perturbations(&self) -> &[PivotFloor<T>];
}

// https://github.com/milanofthe/rslab/issues/290
#[derive(Clone, Copy, Debug)]
pub(crate) struct LogDet<T> {
    phase: T,
    log_abs: f64,
}

fn unit_and_log<T: Scalar>(v: T) -> Option<(T, f64)> {
    let (re, im) = (v.real(), v.imag());
    let s = re.abs().max(im.abs());
    if s == 0.0 {
        return None;
    }
    let (rr, ri) = (re / s, im / s);
    let h = (rr * rr + ri * ri).sqrt();
    Some((T::from_parts(rr / h, ri / h), s.ln() + h.ln()))
}

impl<T: Scalar> LogDet<T> {
    pub(crate) fn one() -> Self {
        Self {
            phase: T::one(),
            log_abs: 0.0,
        }
    }

    fn apply_unit(&mut self, unit: T, log_m: f64) {
        let p = self.phase * unit;
        self.phase = p * T::from_real(1.0 / p.magnitude().max(f64::MIN_POSITIVE));
        self.log_abs += log_m;
    }

    pub(crate) fn mul(&mut self, v: T) {
        match unit_and_log(v) {
            None => {
                self.phase = T::zero();
                self.log_abs = f64::NEG_INFINITY;
            }
            Some((u, log_m)) => self.apply_unit(u, log_m),
        }
    }

    pub(crate) fn div(&mut self, v: T) {
        match unit_and_log(v) {
            None => {
                self.phase = T::from_real(f64::NAN);
                self.log_abs = f64::INFINITY;
            }
            Some((u, log_m)) => self.apply_unit(u.conj(), -log_m),
        }
    }

    pub(crate) fn div_scale(&mut self, s: f64) {
        self.log_abs -= s.ln();
    }

    pub(crate) fn permutation(&mut self, p: &[usize]) {
        let mut seen = vec![false; p.len()];
        let mut odd = false;
        for start in 0..p.len() {
            let mut i = start;
            let mut len = 0usize;
            while !seen[i] {
                seen[i] = true;
                i = p[i];
                len += 1;
            }
            if len > 0 && len.is_multiple_of(2) {
                odd = !odd;
            }
        }
        if odd {
            self.phase = T::zero() - self.phase;
        }
    }

    pub(crate) fn parts(self) -> (T, f64) {
        (self.phase, self.log_abs)
    }
}

pub(crate) fn log_det<T: Scalar, S: SolveCore<T>>(
    s: &S,
    n_perturbed: usize,
) -> Result<(T, f64), RslabError> {
    if n_perturbed > 0 {
        return Err(RslabError::InvalidInput(format!(
            "{}: {n_perturbed} pivots were lifted by the static floor, the factor's              determinant is not that of the matrix",
            S::NAME
        )));
    }
    Ok(s.log_det_raw()?.parts())
}

pub(crate) fn inverse<T: Scalar, S: SolveCore<T>>(s: &S) -> Result<Vec<T>, RslabError> {
    let n = s.dim();
    let mut e = vec![T::zero(); n * n];
    for i in 0..n {
        e[i * n + i] = T::one();
    }
    solve(s, &e, n, false)
}

pub(crate) fn record<T: Scalar, S: SolveCore<T>>(s: &S, rhs: usize, steps: usize) {
    s.counter().record(rhs, steps);
    rsprobe::add!("rhs", rhs);
    rsprobe::trace!(
        "{} solve: n={} rhs={rhs} refine_steps={steps}",
        S::NAME,
        s.dim()
    );
}

fn check(n: usize, len: usize, nrhs: usize) -> Result<(), RslabError> {
    if nrhs == 0 || len != n * nrhs {
        return Err(RslabError::DimensionMismatch {
            expected: n * nrhs.max(1),
            got: len,
        });
    }
    Ok(())
}

static PERMUTE_RATE: rspool::Rate = rspool::Rate::new(crate::constants::SCAN_NS_PER_ENTRY);

pub(crate) fn gather_scaled<T: Scalar>(
    b: &[T],
    nrhs: usize,
    rows: &[usize],
    scale: &[f64],
    y: &mut Vec<T>,
    pool: bool,
) {
    let n = rows.len();
    y.clear();
    if nrhs == 0 {
        return;
    }
    y.reserve(n * nrhs);
    let fill = |e: usize, row: &mut [std::mem::MaybeUninit<T>]| {
        let p = rows[e];
        let s = T::from_real(scale[p]);
        for (c, v) in row.iter_mut().enumerate() {
            v.write(b[c * n + p] * s);
        }
    };
    let out = &mut y.spare_capacity_mut()[..n * nrhs];
    if pool {
        let work = rspool::Work::of((n * nrhs) as f64, &PERMUTE_RATE);
        rspool::chunks_mut(out, nrhs, work, |e0, rows| {
            for (e, row) in (e0..).zip(rows.chunks_mut(nrhs)) {
                fill(e, row);
            }
        });
    } else {
        out.chunks_mut(nrhs)
            .enumerate()
            .for_each(|(e, row)| fill(e, row));
    }
    // SAFETY: every one of the first `n * nrhs` entries was written above.
    unsafe { y.set_len(n * nrhs) };
}

pub(crate) fn scatter_scaled<T: Scalar>(
    y: &[T],
    nrhs: usize,
    rows: &[usize],
    scale: &[f64],
    x: &mut [T],
    pool: bool,
) {
    let n = rows.len();
    if nrhs == 0 {
        return;
    }
    assert!(x.len() >= n * nrhs && y.len() >= n * nrhs);
    let base = crate::numeric::supernodal::PanelPtr(x.as_mut_ptr());
    let put = move |e: usize| {
        let (x, p) = (base.get(), rows[e]);
        let s = T::from_real(scale[p]);
        for c in 0..nrhs {
            // SAFETY: `rows` is a permutation, so row `p` of every column is
            // written by row `e` alone; in bounds by the check above.
            unsafe { *x.add(c * n + p) = y[e * nrhs + c] * s };
        }
    };
    if pool {
        let work = rspool::Work::of((n * nrhs) as f64, &PERMUTE_RATE);
        rspool::ranges(n, work, |r| r.for_each(&put));
    } else {
        (0..n).for_each(put);
    }
}

pub(crate) fn solve_into<T: Scalar, S: SolveCore<T>>(
    s: &S,
    b: &[T],
    nrhs: usize,
    transpose: bool,
    x: &mut [T],
    work: &mut SolveWork<T>,
) -> Result<(), RslabError> {
    check(s.dim(), b.len(), nrhs)?;
    check(s.dim(), x.len(), nrhs)?;
    let _s = rsprobe::scope!("solve");
    s.solve_raw_into(b, nrhs, transpose, x, work)?;
    record(s, nrhs, 0);
    Ok(())
}

pub(crate) fn solve<T: Scalar, S: SolveCore<T>>(
    s: &S,
    b: &[T],
    nrhs: usize,
    transpose: bool,
) -> Result<Vec<T>, RslabError> {
    check(s.dim(), b.len(), nrhs)?;
    let mut x = vec![T::zero(); b.len()];
    solve_pooled_into(s, b, nrhs, transpose, &mut x)?;
    Ok(x)
}

pub(crate) fn solve_pooled_into<T: Scalar, S: SolveCore<T>>(
    s: &S,
    b: &[T],
    nrhs: usize,
    transpose: bool,
    x: &mut [T],
) -> Result<(), RslabError> {
    s.works().with(|w| solve_into(s, b, nrhs, transpose, x, w))
}

pub(crate) fn refine_into<T, S, A>(
    s: &S,
    a: &A,
    b: &[T],
    x: &mut [T],
    policy: &RefinePolicy,
) -> Result<RefineOutcome, RslabError>
where
    T: Scalar,
    S: SolveCore<T>,
    A: RefineOperator<T> + ?Sized,
{
    let n = s.dim();
    if a.n() != n {
        return Err(RslabError::DimensionMismatch {
            expected: n,
            got: a.n(),
        });
    }
    check(n, b.len(), 1)?;
    check(n, x.len(), 1)?;
    let _s = rsprobe::scope!("refine");
    let outcome = refine_in_place(a, s.perturbations(), b, x, policy, |r| {
        let _s = rsprobe::scope!(DEBUG, "solve");
        s.solve_raw(r, 1, false)
    })?;
    rsprobe::add!("steps", outcome.steps);
    Ok(outcome)
}

pub(crate) fn solve_refined<T, S, A>(
    s: &S,
    a: &A,
    b: &[T],
    policy: &RefinePolicy,
) -> Result<(Vec<T>, RefineOutcome), RslabError>
where
    T: Scalar,
    S: SolveCore<T>,
    A: RefineOperator<T> + ?Sized,
{
    check(s.dim(), b.len(), 1)?;
    let _s = rsprobe::scope!("solve");
    let mut x = s.solve_raw(b, 1, false)?;
    let outcome = refine_into(s, a, b, &mut x, policy)?;
    record(s, 1, outcome.steps);
    Ok((x, outcome))
}

pub(crate) fn solve_refined_many<T, S, A>(
    s: &S,
    a: &A,
    b: &[T],
    nrhs: usize,
    policy: &RefinePolicy,
) -> Result<(Vec<T>, Vec<RefineOutcome>), RslabError>
where
    T: Scalar,
    S: SolveCore<T>,
    A: RefineOperator<T> + ?Sized,
{
    let n = s.dim();
    check(n, b.len(), nrhs)?;
    let _s = rsprobe::scope!("solve");
    let mut x = s.solve_raw(b, nrhs, false)?;
    let mut outcomes = Vec::with_capacity(nrhs);
    let mut total_steps = 0usize;
    for c in 0..nrhs {
        let range = c * n..(c + 1) * n;
        let outcome = refine_into(s, a, &b[range.clone()], &mut x[range], policy)?;
        total_steps += outcome.steps;
        outcomes.push(outcome);
    }
    record(s, nrhs, total_steps);
    Ok((x, outcomes))
}

pub(crate) fn refine_into_recorded<T, S, A>(
    s: &S,
    a: &A,
    b: &[T],
    x: &mut [T],
    policy: &RefinePolicy,
) -> Result<RefineOutcome, RslabError>
where
    T: Scalar,
    S: SolveCore<T>,
    A: RefineOperator<T> + ?Sized,
{
    let outcome = refine_into(s, a, b, x, policy)?;
    record(s, 0, outcome.steps);
    Ok(outcome)
}

/// The shared entry points of a direct solver `$solver<T>` (or
/// `$solver<'a, T>` for one that borrows its analysis): the solves, the
/// refinement, and the `Preconditioner` / `Factorization` impls.
macro_rules! direct_solver {
    ($solver:ident $(<$lt:lifetime>)?) => {
        impl<$($lt,)? T: $crate::scalar::Scalar> $solver<$($lt,)? T> {
            /// Solve `A x = b`.
            pub fn solve(&self, b: &[T]) -> Result<Vec<T>, $crate::RslabError> {
                self.solve_many(b, 1)
            }

            /// Solve `A X = B` for a column-major `n x nrhs` block (`b[c * n + i]`
            /// is row `i` of column `c`) in one pass over the factor, which
            /// applies each stored value to every column.
            pub fn solve_many(&self, b: &[T], nrhs: usize) -> Result<Vec<T>, $crate::RslabError> {
                $crate::numeric::direct::solve(self, b, nrhs, false)
            }

            /// Solve `A^T x = b` on the same factors (the plain transpose; for
            /// the adjoint `A^H x = b` conjugate `b` before and `x` after).
            pub fn solve_transpose(&self, b: &[T]) -> Result<Vec<T>, $crate::RslabError> {
                self.solve_many_transpose(b, 1)
            }

            /// Solve `A^T X = B` for a column-major `n x nrhs` block on the
            /// same factors (the plain transpose).
            pub fn solve_many_transpose(
                &self,
                b: &[T],
                nrhs: usize,
            ) -> Result<Vec<T>, $crate::RslabError> {
                $crate::numeric::direct::solve(self, b, nrhs, true)
            }

            /// [`solve`](Self::solve) into `x`, working in `work`: no
            /// allocation once `work` has served a solve of this size. The
            /// same bits as [`solve`](Self::solve).
            pub fn solve_into(
                &self,
                b: &[T],
                x: &mut [T],
                work: &mut $crate::SolveWork<T>,
            ) -> Result<(), $crate::RslabError> {
                self.solve_many_into(b, 1, x, work)
            }

            /// [`solve_many`](Self::solve_many) into the column-major `x`,
            /// working in `work`.
            pub fn solve_many_into(
                &self,
                b: &[T],
                nrhs: usize,
                x: &mut [T],
                work: &mut $crate::SolveWork<T>,
            ) -> Result<(), $crate::RslabError> {
                $crate::numeric::direct::solve_into(self, b, nrhs, false, x, work)
            }

            /// [`solve_transpose`](Self::solve_transpose) into `x`, working in
            /// `work`.
            pub fn solve_transpose_into(
                &self,
                b: &[T],
                x: &mut [T],
                work: &mut $crate::SolveWork<T>,
            ) -> Result<(), $crate::RslabError> {
                self.solve_many_transpose_into(b, 1, x, work)
            }

            /// [`solve_many_transpose`](Self::solve_many_transpose) into the
            /// column-major `x`, working in `work`.
            pub fn solve_many_transpose_into(
                &self,
                b: &[T],
                nrhs: usize,
                x: &mut [T],
                work: &mut $crate::SolveWork<T>,
            ) -> Result<(), $crate::RslabError> {
                $crate::numeric::direct::solve_into(self, b, nrhs, true, x, work)
            }

            /// Solve `A x = b` with iterative refinement against `a`, the matrix
            /// this factor was computed from (or the exact one it
            /// approximates), under `policy`, reporting the backward error
            /// reached. With [`RefineSystem::Factored`] the system is `a`
            /// plus the factor's [`perturbations`](Self::perturbations).
            ///
            /// [`RefineSystem::Factored`]: $crate::RefineSystem::Factored
            pub fn solve_refined<A: $crate::refine::RefineOperator<T> + ?Sized>(
                &self,
                a: &A,
                b: &[T],
                policy: &$crate::RefinePolicy,
            ) -> Result<(Vec<T>, $crate::RefineOutcome), $crate::RslabError> {
                $crate::numeric::direct::solve_refined(self, a, b, policy)
            }

            /// Solve `A X = B` for a column-major `n x nrhs` block in one
            /// batched initial pass, then refine each column against `a`
            /// under `policy`.
            pub fn solve_refined_many<A: $crate::refine::RefineOperator<T> + ?Sized>(
                &self,
                a: &A,
                b: &[T],
                nrhs: usize,
                policy: &$crate::RefinePolicy,
            ) -> Result<(Vec<T>, Vec<$crate::RefineOutcome>), $crate::RslabError> {
                $crate::numeric::direct::solve_refined_many(self, a, b, nrhs, policy)
            }

            /// The determinant of `A` as `(phase, log|det A|)`: `phase` has unit
            /// modulus (`+-1` for a real field) and the log form neither under-
            /// nor overflows. The pivots, the permutations and the scalings are
            /// all accounted for. A factor whose pivots the static floor lifted
            /// ([`n_perturbed`](Self::n_perturbed) `> 0`) belongs to a perturbed
            /// matrix and is refused with [`RslabError::InvalidInput`].
            ///
            /// [`RslabError::InvalidInput`]: $crate::RslabError::InvalidInput
            pub fn log_det(&self) -> Result<(T, f64), $crate::RslabError> {
                $crate::numeric::direct::log_det(self, $solver::n_perturbed(self))
            }

            /// The determinant of `A`, `phase * exp(log|det A|)` of
            /// [`log_det`](Self::log_det): zero or infinite where it under- or
            /// overflows.
            pub fn det(&self) -> Result<T, $crate::RslabError> {
                let (phase, log_abs) = $solver::log_det(self)?;
                Ok(phase * T::from_real(log_abs.exp()))
            }

            /// The dense inverse `A^-1`, column-major `n x n` as
            /// [`solve_many`](Self::solve_many) returns it, from one block solve
            /// against the identity.
            pub fn inverse(&self) -> Result<Vec<T>, $crate::RslabError> {
                $crate::numeric::direct::inverse(self)
            }

            /// The pivot floors static pivoting added: the factor is the
            /// exact factor of `A + E`, these the entries of `E` in `A`'s
            /// indices, ordered by elimination. Empty for an exact factor
            /// (and always on the KLU path, which reports a vanishing pivot
            /// as [`RslabError::SingularBasis`] instead).
            ///
            /// [`RslabError::SingularBasis`]: $crate::RslabError::SingularBasis
            pub fn perturbations(&self) -> &[$crate::PivotFloor<T>] {
                $crate::numeric::direct::SolveCore::perturbations(self)
            }

            /// Pivots the static floor lifted, the entries of
            /// [`perturbations`](Self::perturbations).
            pub fn n_perturbed(&self) -> usize {
                $solver::perturbations(self).len()
            }

            /// Refine an existing iterate `x` of `A x = b` in place.
            pub fn refine_into<A: $crate::refine::RefineOperator<T> + ?Sized>(
                &self,
                a: &A,
                b: &[T],
                x: &mut [T],
                policy: &$crate::RefinePolicy,
            ) -> Result<$crate::RefineOutcome, $crate::RslabError> {
                $crate::numeric::direct::refine_into_recorded(self, a, b, x, policy)
            }
        }

        impl<$($lt,)? T: $crate::scalar::Scalar> $crate::Preconditioner<T>
            for $solver<$($lt,)? T>
        {
            fn apply(&self, r: &[T], z: &mut [T]) -> Result<(), $crate::RslabError> {
                $crate::numeric::direct::solve_pooled_into(self, r, 1, false, z)
            }
            fn apply_block(
                &self,
                r: &[T],
                z: &mut [T],
                s: usize,
                n: usize,
            ) -> Result<(), $crate::RslabError> {
                $crate::numeric::direct::solve_pooled_into(
                    self,
                    &r[..n * s],
                    s,
                    false,
                    &mut z[..n * s],
                )
            }
        }

        impl<$($lt,)? T: $crate::scalar::Scalar> $crate::Factorization<T>
            for $solver<$($lt,)? T>
        {
            fn n(&self) -> usize {
                $solver::n(self)
            }
            fn solve(&self, b: &[T]) -> Result<Vec<T>, $crate::RslabError> {
                $solver::solve(self, b)
            }
            fn solve_many(&self, b: &[T], nrhs: usize) -> Result<Vec<T>, $crate::RslabError> {
                $solver::solve_many(self, b, nrhs)
            }
            fn solve_transpose(&self, b: &[T]) -> Result<Vec<T>, $crate::RslabError> {
                $solver::solve_transpose(self, b)
            }
            fn solve_refined(
                &self,
                a: &dyn $crate::refine::RefineOperator<T>,
                b: &[T],
                policy: &$crate::RefinePolicy,
            ) -> Result<(Vec<T>, $crate::RefineOutcome), $crate::RslabError> {
                $solver::solve_refined(self, a, b, policy)
            }
            fn solve_refined_many(
                &self,
                a: &dyn $crate::refine::RefineOperator<T>,
                b: &[T],
                nrhs: usize,
                policy: &$crate::RefinePolicy,
            ) -> Result<(Vec<T>, Vec<$crate::RefineOutcome>), $crate::RslabError> {
                $solver::solve_refined_many(self, a, b, nrhs, policy)
            }
            fn factor_nnz(&self) -> usize {
                $solver::factor_nnz(self)
            }
            fn n_perturbed(&self) -> usize {
                $solver::n_perturbed(self)
            }
            fn perturbations(&self) -> std::borrow::Cow<'_, [$crate::PivotFloor<T>]> {
                std::borrow::Cow::Borrowed($solver::perturbations(self))
            }
            fn log_det(&self) -> Result<(T, f64), $crate::RslabError> {
                $solver::log_det(self)
            }
            fn det(&self) -> Result<T, $crate::RslabError> {
                $solver::det(self)
            }
            fn inverse(&self) -> Result<Vec<T>, $crate::RslabError> {
                $solver::inverse(self)
            }
            fn diagnostics(&self) -> $crate::Diagnostics {
                $solver::diagnostics(self)
            }
        }
    };
}
pub(crate) use direct_solver;
