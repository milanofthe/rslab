//! The singular value decomposition of a small dense matrix by one-sided
//! Jacobi rotations.

use crate::constants::JACOBI_SWEEPS;
use crate::dense::mat::{Mat, MatRef};
use crate::error::RslabError;
use crate::scalar::Scalar;

/// `A = U diag(s) V^H` with the singular values `s` descending: `U` is `m x
/// r` and `V` is `n x r`, `r = min(m, n)`. The columns of `V` are
/// orthonormal, and so are the columns of `U` to nonzero singular values; a
/// column of `U` to a zero singular value is zero.
pub(crate) struct Svd<T> {
    pub(crate) u: Mat<T>,
    pub(crate) s: Vec<f64>,
    pub(crate) v: Mat<T>,
}

/// `(x, y) <- (c x - s y', s x + c y')` with `y' = turn y`: the rotation of
/// two columns whose product `x^H y` has the phase `conj(turn)`.
fn rotate<T: Scalar>(x: &mut [T], y: &mut [T], c: f64, s: f64, turn: T) {
    let (c, s) = (T::from_real(c), T::from_real(s));
    for (x, y) in x.iter_mut().zip(y.iter_mut()) {
        let (a, b) = (*x, *y * turn);
        *x = c * a - s * b;
        *y = s * a + c * b;
    }
}

/// The SVD of `a` by the one-sided Jacobi method of Hestenes: the columns of
/// a copy of `a` are rotated in pairs until all are orthogonal, which leaves
/// `U diag(s)`, and `V` is the product of the rotations. Two columns count
/// as orthogonal once their product is within the rounding of an inner
/// product of `m` terms, `m eps |x| |y|` (Higham 2002, Eq. 3.5): a sharper
/// bound is below what the product can be computed to. A matrix with fewer
/// rows than columns is decomposed through its conjugate transpose.
///
/// A column whose norm falls to `eps |A|_F` is set to zero. A singular
/// value of that size is zero within the backward error of the
/// decomposition, and in a rank-deficient matrix such a column holds only
/// rounding: every rotation against a column it depends on leaves the
/// rounding of the last one, smaller by `eps` each time, down to the
/// subnormal numbers, where the columns no longer become orthogonal.
///
/// Fails with [`RslabError::NotConverged`] after
/// [`JACOBI_SWEEPS`](crate::constants::JACOBI_SWEEPS) sweeps.
pub(crate) fn jacobi_svd<T: Scalar>(a: MatRef<'_, T>) -> Result<Svd<T>, RslabError> {
    let (m, n) = (a.rows(), a.cols());
    if m < n {
        let adjoint = Mat::from_fn(n, m, |i, j| a.get(j, i).conj());
        let Svd { u, s, v } = jacobi_svd(adjoint.as_ref())?;
        return Ok(Svd { u: v, s, v: u });
    }
    let mut g = a.to_mat();
    let mut v = Mat::<T>::identity(n);
    let norm = |x: &[T]| x.iter().map(|x| x.magnitude_sq()).sum::<f64>().sqrt();
    let floor = T::EPSILON * norm(g.col_major());
    let mut sweeps = 0;
    loop {
        for j in 0..n {
            if norm(g.col(j)) <= floor {
                g.col_mut(j).fill(T::zero());
            }
        }
        let mut rotated = false;
        for i in 0..n {
            for j in i + 1..n {
                let (x, y) = g.two_cols_mut(i, j);
                let (mut xx, mut yy, mut xy) = (0.0f64, 0.0f64, T::zero());
                for (&x, &y) in x.iter().zip(y.iter()) {
                    xx += x.magnitude_sq();
                    yy += y.magnitude_sq();
                    xy = xy + x.conj() * y;
                }
                let off = xy.magnitude();
                if off <= m as f64 * T::EPSILON * (xx * yy).sqrt() {
                    continue;
                }
                rotated = true;
                let turn = xy.conj() * T::from_real(1.0 / off);
                let zeta = (yy - xx) / (2.0 * off);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                rotate(x, y, c, c * t, turn);
                let (vi, vj) = v.two_cols_mut(i, j);
                rotate(vi, vj, c, c * t, turn);
            }
        }
        if !rotated {
            break;
        }
        sweeps += 1;
        if sweeps == JACOBI_SWEEPS {
            return Err(RslabError::NotConverged {
                iterations: JACOBI_SWEEPS,
            });
        }
    }
    let norms: Vec<f64> = (0..n)
        .map(|j| {
            g.col(j)
                .iter()
                .map(|x| x.magnitude_sq())
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&p, &q| norms[q].total_cmp(&norms[p]));
    let s: Vec<f64> = order.iter().map(|&j| norms[j]).collect();
    let u = Mat::from_fn(m, n, |i, c| {
        if s[c] > 0.0 {
            g[(i, order[c])] * T::from_real(1.0 / s[c])
        } else {
            T::zero()
        }
    });
    let v = Mat::from_fn(n, n, |i, c| v[(i, order[c])]);
    Ok(Svd { u, s, v })
}
