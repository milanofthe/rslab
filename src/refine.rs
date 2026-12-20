//! One iterative-refinement contract for every direct path.
//!
//! Refinement exists on all three paths, and what "converged" means is a
//! property of the caller's problem, not of the factorization: a normwise
//! criterion accepts a solution whose small components carry large relative
//! error, which is exactly what a badly scaled row produces. The policy below
//! therefore names the measure, the target and the step budget in one place,
//! and every entry point reports what it achieved instead of only how many
//! steps it took.
//!
//! The two measures, with `r = b - Ax`:
//!
//! * normwise, `omega = ||r||_inf / (||A||_inf ||x||_inf + ||b||_inf)`, the
//!   backward error of the perturbed system `(A + dA) x = b + db` with
//!   `||dA|| <= omega ||A||`;
//! * componentwise, `omega = max_i |r_i| / (|A| |x| + |b|)_i`, the same with
//!   `|dA| <= omega |A|` entrywise. This is the MA57/MUMPS default and the
//!   stricter of the two: it cannot be satisfied by scaling a row away.
//!
//! Rows whose denominator underflows are skipped rather than reported as
//! infinite: a structurally empty row carries no information about the solve.
//!
//! A factor whose pivots static pivoting lifted is the exact factor of
//! `A + E`, not of `A`, so refinement has two systems it can solve; see
//! [`RefineSystem`].

use crate::error::RslabError;
use crate::numeric::krylov::LinearOperator;
use crate::scalar::Scalar;
use crate::sparse::csc::CscMatrix;
use crate::sparse::general::GeneralCsc;

/// Which backward error a refinement measures and stops on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackwardError {
    /// `||r||_inf / (||A||_inf ||x||_inf + ||b||_inf)`.
    Normwise,
    /// `max_i |r_i| / (|A| |x| + |b|)_i`. The default: it is the criterion the
    /// established sparse solvers certify against, and the weaker normwise one
    /// can certify a componentwise-bad answer.
    #[default]
    Componentwise,
}

/// One entry of the perturbation `E` static pivoting adds to the matrix:
/// the factor is the exact factor of `A + E`, `E[row, col] = delta`, in the
/// indices of the caller's `A` (the row matching, the permutations and the
/// equilibration undone). Each lifted pivot is one entry; no two entries
/// share a row or a column.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PivotFloor<T> {
    /// Row of `A`.
    pub row: usize,
    /// Column of `A`.
    pub col: usize,
    /// What the floor added to the entry.
    pub delta: T,
}

impl<T: Scalar> PivotFloor<T> {
    pub(crate) fn promote<H: Scalar<Low = T>>(self) -> PivotFloor<H> {
        PivotFloor {
            row: self.row,
            col: self.col,
            delta: H::promote(self.delta),
        }
    }
}

/// Which system refinement solves. A factor whose pivots static pivoting
/// lifted is the exact factor of `A + E`, not of `A`: `E` holds one entry per
/// lifted pivot, the [`PivotFloor`]s the factorization reports. Against the
/// caller's `A` refinement is the classic static pivoting plus refinement of
/// MA57 and MUMPS, which converges while `E` is small against `A` (the
/// correction contracts by `(A + E)^-1 E`); against the factor's own `A + E`
/// it converges at the factor's accuracy whatever the size of `E`, the
/// accurate apply of the factor as an operator, such as a low-precision
/// factor refined to the accuracy of the high-precision field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RefineSystem {
    /// The operator the caller passes, `A`: the residuals undo the pivot
    /// floors, which pays while they are small against `A` and stagnates
    /// otherwise. The default, the system the caller asked to solve.
    #[default]
    Matrix,
    /// The matrix the factor is of, `A + E`, `E` its [`PivotFloor`]s: the
    /// accurate solve of the perturbed system, for a factor used as an
    /// operator or preconditioner. The same as [`Matrix`](Self::Matrix) for a
    /// factor without floors. The measured backward error is then that of
    /// `A + E`, its componentwise denominator `(|A| + |E|) |x| + |b|`.
    Factored,
}

/// What the caller asks refinement to achieve.
#[derive(Debug, Clone, Copy)]
pub struct RefinePolicy {
    /// Correction steps at most. Each step is one triangular solve against the
    /// stored factor plus one residual evaluation.
    pub max_steps: usize,
    /// Stop as soon as the measured backward error is at or below this.
    pub target: f64,
    /// Which backward error to measure.
    pub measure: BackwardError,
    /// Which system to refine: the caller's matrix or the factor's own.
    pub system: RefineSystem,
}

impl Default for RefinePolicy {
    fn default() -> Self {
        Self {
            max_steps: crate::constants::REFINE_MAX_STEPS,
            target: crate::constants::REFINE_TARGET,
            measure: BackwardError::default(),
            system: RefineSystem::default(),
        }
    }
}

impl RefinePolicy {
    /// A fixed budget of `max_steps` steps, no early stop.
    pub fn steps(max_steps: usize) -> Self {
        Self {
            max_steps,
            target: 0.0,
            measure: BackwardError::default(),
            system: RefineSystem::default(),
        }
    }

    /// Builder: refine this system.
    pub fn with_system(mut self, system: RefineSystem) -> Self {
        self.system = system;
        self
    }

    /// Builder: stop once the backward error reaches `target`.
    pub fn with_target(mut self, target: f64) -> Self {
        self.target = target;
        self
    }

    /// Builder: measure this backward error.
    pub fn with_measure(mut self, measure: BackwardError) -> Self {
        self.measure = measure;
        self
    }
}

/// What refinement achieved.
#[derive(Debug, Clone, Copy)]
pub struct RefineOutcome {
    /// Correction steps actually taken (never more than the budget).
    pub steps: usize,
    /// The measured backward error of the returned iterate.
    pub omega: f64,
    /// Whether `omega <= policy.target`. A policy with target `0.0` never
    /// certifies, which is the honest report for a fixed-step budget.
    pub certified: bool,
}

/// The two matrix products refinement needs: the residual through
/// [`LinearOperator::apply`], and the componentwise denominator `|A| |x|`.
/// Implemented for both storage forms so the refinement core is written once.
pub trait RefineOperator<T: Scalar>: LinearOperator<T> {
    /// `y <- |A| |x|`, in magnitudes.
    fn apply_abs(&self, x: &[T], y: &mut [f64]);
}

impl<T: Scalar> RefineOperator<T> for CscMatrix<T> {
    fn apply_abs(&self, x: &[T], y: &mut [f64]) {
        for v in y.iter_mut().take(self.n) {
            *v = 0.0;
        }
        for j in 0..self.n {
            for k in self.col_ptr[j]..self.col_ptr[j + 1] {
                let i = self.row_idx[k];
                let a = self.values[k].magnitude();
                y[i] += a * x[j].magnitude();
                if i != j {
                    y[j] += a * x[i].magnitude();
                }
            }
        }
    }
}

impl<T: Scalar> RefineOperator<T> for GeneralCsc<T> {
    fn apply_abs(&self, x: &[T], y: &mut [f64]) {
        for v in y.iter_mut().take(self.n) {
            *v = 0.0;
        }
        for (j, w) in self.col_ptr.windows(2).enumerate() {
            let xj = x[j].magnitude();
            for k in w[0]..w[1] {
                y[self.row_idx[k]] += self.values[k].magnitude() * xj;
            }
        }
    }
}

struct Floored<'a, T, A: ?Sized> {
    a: &'a A,
    floors: &'a [PivotFloor<T>],
}

impl<T: Scalar, A: RefineOperator<T> + ?Sized> LinearOperator<T> for Floored<'_, T, A> {
    fn n(&self) -> usize {
        self.a.n()
    }
    fn apply(&self, x: &[T], y: &mut [T]) {
        self.a.apply(x, y);
        for f in self.floors {
            y[f.row] = y[f.row] + f.delta * x[f.col];
        }
    }
}

impl<T: Scalar, A: RefineOperator<T> + ?Sized> RefineOperator<T> for Floored<'_, T, A> {
    fn apply_abs(&self, x: &[T], y: &mut [f64]) {
        self.a.apply_abs(x, y);
        for f in self.floors {
            y[f.row] += f.delta.magnitude() * x[f.col].magnitude();
        }
    }
}

fn inf_norm<T: Scalar>(v: &[T]) -> f64 {
    let mut worst = 0.0f64;
    for z in v {
        if !z.is_finite() {
            return f64::INFINITY;
        }
        let m = z.magnitude();
        if !m.is_finite() {
            return f64::INFINITY;
        }
        if m > worst {
            worst = m;
        }
    }
    worst
}

fn normwise<T: Scalar>(r: &[T], x: &[T], b: &[T], a_inf: f64) -> f64 {
    let r_inf = inf_norm(r);
    let x_inf = inf_norm(x);
    let b_inf = inf_norm(b);
    if !r_inf.is_finite() || !x_inf.is_finite() || !b_inf.is_finite() || !a_inf.is_finite() {
        return f64::INFINITY;
    }
    let den = a_inf * x_inf + b_inf;
    if den > 0.0 {
        r_inf / den
    } else {
        0.0
    }
}

fn componentwise<T: Scalar>(r: &[T], b: &[T], abs_ax: &[f64]) -> f64 {
    let mut worst = 0.0f64;
    for i in 0..r.len() {
        if !r[i].is_finite() || !b[i].is_finite() || !abs_ax[i].is_finite() {
            return f64::INFINITY;
        }
        let ri = r[i].magnitude();
        let bi = b[i].magnitude();
        if !ri.is_finite() || !bi.is_finite() {
            return f64::INFINITY;
        }
        let den = abs_ax[i] + bi;
        if den > 0.0 {
            let ratio = ri / den;
            if !ratio.is_finite() {
                return f64::INFINITY;
            }
            if ratio > worst {
                worst = ratio;
            }
        }
    }
    worst
}

pub(crate) fn refine_in_place<T, A, S>(
    a: &A,
    floors: &[PivotFloor<T>],
    b: &[T],
    x: &mut [T],
    policy: &RefinePolicy,
    solve: S,
) -> Result<RefineOutcome, RslabError>
where
    T: Scalar,
    A: RefineOperator<T> + ?Sized,
    S: FnMut(&[T]) -> Result<Vec<T>, RslabError>,
{
    match policy.system {
        RefineSystem::Factored if !floors.is_empty() => {
            refine_against(&Floored { a, floors }, b, x, policy, solve)
        }
        _ => refine_against(a, b, x, policy, solve),
    }
}

fn refine_against<T, A, S>(
    a: &A,
    b: &[T],
    x: &mut [T],
    policy: &RefinePolicy,
    mut solve: S,
) -> Result<RefineOutcome, RslabError>
where
    T: Scalar,
    A: RefineOperator<T> + ?Sized,
    S: FnMut(&[T]) -> Result<Vec<T>, RslabError>,
{
    let n = a.n();
    debug_assert_eq!(b.len(), n);
    let a_inf = match policy.measure {
        BackwardError::Normwise => {
            let ones = vec![T::one(); n];
            let mut rows = vec![0.0f64; n];
            a.apply_abs(&ones, &mut rows);
            rows.iter().fold(0.0f64, |m, &v| {
                if !m.is_finite() || !v.is_finite() {
                    f64::INFINITY
                } else {
                    m.max(v)
                }
            })
        }
        BackwardError::Componentwise => 0.0,
    };

    let mut ax = vec![T::zero(); n];
    let mut abs_ax = vec![0.0f64; n];
    let mut best = x.to_vec();
    let mut best_omega = f64::INFINITY;
    let mut steps = 0usize;

    for it in 0..=policy.max_steps {
        let finite_x = x.iter().all(|v| v.is_finite());
        if !finite_x {
            break;
        }
        a.apply(x, &mut ax);
        let r: Vec<T> = b.iter().zip(&ax).map(|(&bi, &axi)| bi - axi).collect();
        let finite_r = r.iter().all(|v| v.is_finite());
        let omega = if finite_r {
            match policy.measure {
                BackwardError::Normwise => normwise(&r, x, b, a_inf),
                BackwardError::Componentwise => {
                    a.apply_abs(x, &mut abs_ax);
                    componentwise(&r, b, &abs_ax)
                }
            }
        } else {
            f64::INFINITY
        };
        if omega.is_finite() && omega < best_omega {
            best_omega = omega;
            best.copy_from_slice(x);
        }
        // https://github.com/milanofthe/rslab/issues/292
        if !omega.is_finite() || omega <= policy.target || it == policy.max_steps {
            break;
        }
        let dx = solve(&r)?;
        for (xi, &d) in x.iter_mut().zip(&dx) {
            *xi = *xi + d;
        }
        steps += 1;
    }

    x.copy_from_slice(&best);
    let certified =
        best_omega.is_finite() && best_omega <= policy.target && best.iter().all(|v| v.is_finite());
    Ok(RefineOutcome {
        steps,
        omega: best_omega,
        certified,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refinement_returns_the_best_iterate_not_the_last() {
        let a = GeneralCsc::<f64>::from_triplets(2, &[0, 1], &[0, 1], &[1.0, 1.0]).unwrap();
        let b = [1.0, 1.0];
        let start = [0.9, 0.9];
        let mut x = start;
        let diverging = |r: &[f64]| Ok(r.iter().map(|v| 10.0 * v).collect());
        let out = refine_in_place(&a, &[], &b, &mut x, &RefinePolicy::steps(3), diverging).unwrap();
        assert_eq!(out.steps, 3);
        assert_eq!(x, start);
        assert!(!out.certified);
    }

    #[test]
    fn refinement_rejects_non_finite_updates_and_initial_iterates() {
        let a = GeneralCsc::<f64>::from_triplets(2, &[0, 1], &[0, 1], &[2.0, 2.0]).unwrap();
        let b = [2.0, 2.0];
        let start = [0.5, 0.5];
        for measure in [BackwardError::Componentwise, BackwardError::Normwise] {
            let policy = RefinePolicy::steps(3).with_measure(measure);
            let mut x0 = start;
            let base = refine_in_place(
                &a,
                &[],
                &b,
                &mut x0,
                &RefinePolicy::steps(0).with_measure(measure),
                |_| Ok(vec![0.0, 0.0]),
            )
            .unwrap();
            assert!(base.omega > 0.0 && base.omega.is_finite());

            for bad in [f64::NAN, f64::INFINITY, f64::MAX] {
                let mut x = start;
                let out =
                    refine_in_place(&a, &[], &b, &mut x, &policy, |_| Ok(vec![bad, 0.0])).unwrap();
                assert_eq!(x, start);
                assert_eq!(out.omega, base.omega);
                assert!(!out.certified);
            }

            let mut x_nan = [f64::NAN, 1.0];
            let out =
                refine_in_place(&a, &[], &b, &mut x_nan, &policy, |_| Ok(vec![0.0, 0.0])).unwrap();
            assert!(!out.omega.is_finite());
            assert!(!out.certified);
        }
    }
}
