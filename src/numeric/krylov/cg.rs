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
    short_recurrence(Minimised::Error, op, b, precond, settings, x0)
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
    short_recurrence(Minimised::Residual, op, b, precond, settings, x0)
}

#[derive(Clone, Copy, PartialEq)]
enum Minimised {
    Error,
    Residual,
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
fn short_recurrence<T, A, M>(
    minimised: Minimised,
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
    let mut x = start(n, b, x0)?;
    let bnorm = norm2(b);
    if bnorm == 0.0 {
        return Ok(KrylovResult::zero_rhs(n));
    }
    let (tol, max_iter) = (settings.tol, settings.max_iter);
    let mut work = Work::new(minimised, n, tol);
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
        let done = work.cycle(op, precond, &mut x, &mut r, bnorm, max_iter - iters)?;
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

struct Work<T> {
    minimised: Minimised,
    tol: f64,
    z: Vec<T>,
    p: Vec<T>,
    ap: Vec<T>,
    az: Vec<T>,
    w: Vec<T>,
    aw: Vec<T>,
}

impl<T: Scalar> Work<T> {
    fn new(minimised: Minimised, n: usize, tol: f64) -> Self {
        let residual = if minimised == Minimised::Residual {
            n
        } else {
            0
        };
        Work {
            minimised,
            tol,
            z: vec![T::zero(); n],
            p: vec![T::zero(); n],
            ap: vec![T::zero(); n],
            az: vec![T::zero(); residual],
            w: vec![T::zero(); residual],
            aw: vec![T::zero(); residual],
        }
    }

    fn cycle<A, M>(
        &mut self,
        op: &A,
        precond: &M,
        x: &mut [T],
        r: &mut [T],
        bnorm: f64,
        budget: usize,
    ) -> Result<Cycle, RslabError>
    where
        A: LinearOperator<T> + ?Sized,
        M: Preconditioner<T> + ?Sized,
    {
        let residual = self.minimised == Minimised::Residual;
        let tol = self.tol;
        let Work {
            z,
            p,
            ap,
            az,
            w,
            aw,
            ..
        } = self;
        precond.apply(r, z)?;
        p.copy_from_slice(z);
        let mut rho = if residual {
            op.apply(p, ap);
            az.copy_from_slice(ap);
            dotu(z, az)
        } else {
            dotu(r, z)
        };
        let mut steps = 0;
        while steps < budget {
            if rho == T::zero() {
                return Ok(Cycle::breakdown(steps));
            }
            let denom = if residual {
                precond.apply(ap, w)?;
                op.apply(w, aw);
                dotu(ap, w)
            } else {
                op.apply(p, ap);
                dotu(p, ap)
            };
            if denom == T::zero() {
                return Ok(Cycle::breakdown(steps));
            }
            let alpha = rho * denom.recip();
            for i in 0..x.len() {
                x[i] = x[i] + alpha * p[i];
                r[i] = r[i] - alpha * ap[i];
            }
            for i in 0..az.len() {
                z[i] = z[i] - alpha * w[i];
                az[i] = az[i] - alpha * aw[i];
            }
            steps += 1;
            if norm2(r) / bnorm <= tol {
                break;
            }
            let rho_new = if residual {
                dotu(z, az)
            } else {
                precond.apply(r, z)?;
                dotu(r, z)
            };
            let beta = rho_new * rho.recip();
            for i in 0..p.len() {
                p[i] = z[i] + beta * p[i];
            }
            for i in 0..az.len() {
                ap[i] = az[i] + beta * ap[i];
            }
            rho = rho_new;
        }
        Ok(Cycle {
            steps,
            breakdown: false,
        })
    }
}
