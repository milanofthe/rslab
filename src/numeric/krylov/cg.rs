//! COCG and COCR for complex-symmetric systems (CG and CR for real ones).

use super::util::*;
use super::*;

use crate::error::RslabError;
use crate::scalar::Scalar;

/// Preconditioned COCG for a complex-symmetric `A = A^T` stored as a lower-
/// triangle [`CscMatrix`](crate::CscMatrix) (multiplied via [`CscMatrix::symv`](crate::CscMatrix::symv)).
///
/// Solves `A x = b` to relative residual `tol` (or `max_iter` iterations) from
/// the optional initial guess `x0` (default `x_0 = 0`). `precond` supplies
/// `M^-1`; pass [`NoPreconditioner`] for the unpreconditioned baseline.
///
/// **Warm start:** as in [`gmres`], `x0 = Some(prev)` seeds the iteration from
/// a previous, related solution, such as the neighbouring point of a frequency
/// sweep. Convergence is still measured relative to `||b||`.
///
/// **Residual:** the recurrence updates its residual instead of forming
/// `b - A x`, and in floating point the two drift apart. As in [`gmres`], the
/// true residual `||b - A x|| / ||b||` alone decides convergence and is the
/// reported `final_res`: once the updated residual reaches `tol`, the true one
/// is formed, and where it is above `tol` the recurrence restarts from it
/// within the iteration budget.
///
/// Breakdown (a zero bilinear denominator `p^TAp` or `r^Tz`, possible for an
/// indefinite complex-symmetric operator) stops the iteration and returns the
/// current iterate with its true residual, with `stop = Breakdown` unless that
/// residual meets `tol`.
pub fn cocg<T, A, M>(
    op: &A,
    b: &[T],
    precond: &M,
    settings: &KrylovSettings,
    x0: Option<&[T]>,
) -> Result<KrylovResult<T>, RslabError>
where
    T: Scalar,
    A: LinearOperator<T> + ?Sized,
    M: Preconditioner<T> + ?Sized,
{
    let n = op.n();
    let tol = settings.tol;
    let mut z = vec![T::zero(); n];
    let mut p = vec![T::zero(); n];
    let mut q = vec![T::zero(); n];
    short_recurrence(op, b, settings, x0, |x, r, bnorm, budget| {
        precond.apply(r, &mut z)?;
        p.copy_from_slice(&z);
        let mut rho = dotu(r, &z);
        let mut steps = 0;
        while steps < budget {
            if rho == T::zero() {
                return Ok(Cycle::breakdown(steps));
            }
            op.apply(&p, &mut q);
            let pq = dotu(&p, &q);
            if pq == T::zero() {
                return Ok(Cycle::breakdown(steps));
            }
            let alpha = rho * pq.recip();
            for i in 0..n {
                x[i] = x[i] + alpha * p[i];
                r[i] = r[i] - alpha * q[i];
            }
            steps += 1;
            if norm2(r) / bnorm <= tol {
                break;
            }
            precond.apply(r, &mut z)?;
            let rho_new = dotu(r, &z);
            let beta = rho_new * rho.recip();
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rho = rho_new;
        }
        Ok(Cycle {
            steps,
            breakdown: false,
        })
    })
}

/// Preconditioned COCR (Conjugate Orthogonal Conjugate Residual, Sogabe &
/// Zhang 2007) for complex-symmetric `A = A^T`. The CR-family analogue of
/// [`cocg`]: it minimises a residual-like quantity and is typically **smoother
/// and more robust on strongly indefinite** operators (high-frequency 3D
/// Helmholtz) where COCG's residual can oscillate or break down.
///
/// Same interface and conventions as [`cocg`], including the start vector `x0`
/// and the true residual as the stop test. Costs one matrix-vector product and
/// one preconditioner apply per iteration. Reduces to preconditioned CR for
/// `T = f64`.
pub fn cocr<T, A, M>(
    op: &A,
    b: &[T],
    precond: &M,
    settings: &KrylovSettings,
    x0: Option<&[T]>,
) -> Result<KrylovResult<T>, RslabError>
where
    T: Scalar,
    A: LinearOperator<T> + ?Sized,
    M: Preconditioner<T> + ?Sized,
{
    let n = op.n();
    let tol = settings.tol;
    let mut z = vec![T::zero(); n];
    let mut p = vec![T::zero(); n];
    let mut ap = vec![T::zero(); n];
    let mut az = vec![T::zero(); n];
    let mut w = vec![T::zero(); n];
    let mut aw = vec![T::zero(); n];
    short_recurrence(op, b, settings, x0, |x, r, bnorm, budget| {
        precond.apply(r, &mut z)?;
        p.copy_from_slice(&z);
        op.apply(&p, &mut ap);
        az.copy_from_slice(&ap);
        let mut gamma = dotu(&z, &az);
        let mut steps = 0;
        while steps < budget {
            if gamma == T::zero() {
                return Ok(Cycle::breakdown(steps));
            }
            precond.apply(&ap, &mut w)?;
            op.apply(&w, &mut aw);
            let denom = dotu(&ap, &w);
            if denom == T::zero() {
                return Ok(Cycle::breakdown(steps));
            }
            let alpha = gamma * denom.recip();
            for i in 0..n {
                x[i] = x[i] + alpha * p[i];
                r[i] = r[i] - alpha * ap[i];
                z[i] = z[i] - alpha * w[i];
                az[i] = az[i] - alpha * aw[i];
            }
            steps += 1;
            if norm2(r) / bnorm <= tol {
                break;
            }
            let gamma_new = dotu(&z, &az);
            let beta = gamma_new * gamma.recip();
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
                ap[i] = az[i] + beta * ap[i];
            }
            gamma = gamma_new;
        }
        Ok(Cycle {
            steps,
            breakdown: false,
        })
    })
}

struct Cycle {
    steps: usize,
    breakdown: bool,
}

impl Cycle {
    fn breakdown(steps: usize) -> Self {
        Cycle {
            steps,
            breakdown: true,
        }
    }
}

// https://github.com/milanofthe/rslab/issues/287
fn short_recurrence<T, A>(
    op: &A,
    b: &[T],
    settings: &KrylovSettings,
    x0: Option<&[T]>,
    mut cycle: impl FnMut(&mut [T], &mut [T], f64, usize) -> Result<Cycle, RslabError>,
) -> Result<KrylovResult<T>, RslabError>
where
    T: Scalar,
    A: LinearOperator<T> + ?Sized,
{
    let n = op.n();
    let mut x = start(n, b, x0)?;
    let bnorm = norm2(b);
    if bnorm == 0.0 {
        return Ok(KrylovResult::zero_rhs(n));
    }
    let (tol, max_iter) = (settings.tol, settings.max_iter);
    let mut r = vec![T::zero(); n];
    let (mut iters, mut breakdown) = (0, false);
    let final_res = loop {
        op.apply(&x, &mut r);
        for i in 0..n {
            r[i] = b[i] - r[i];
        }
        let res = norm2(&r) / bnorm;
        if res <= tol || iters >= max_iter || breakdown {
            break res;
        }
        let done = cycle(&mut x, &mut r, bnorm, max_iter - iters)?;
        iters += done.steps;
        breakdown = done.breakdown;
    };
    let converged = final_res <= tol;
    Ok(KrylovResult {
        x,
        iters,
        converged,
        final_res,
        stop: if converged {
            StopReason::Converged
        } else if breakdown {
            StopReason::Breakdown
        } else {
            StopReason::MaxIter
        },
    })
}
