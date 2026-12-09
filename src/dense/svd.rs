//! The singular value decomposition of a small dense matrix by one-sided
//! Jacobi rotations: [`jacobi_svd`] gives `A = U diag(s) V^H` ([`Svd`]) with
//! the singular values `s` descending, `U` of `m x r` and `V` of `n x r`,
//! `r = min(m, n)`. The columns of `V` are orthonormal, and so are the
//! columns of `U` to nonzero singular values. A singular value at the
//! rounding of the matrix is zero, with a zero column in `U`. The rotations
//! run on the matrix times the power of two that brings its Frobenius norm
//! to one, so the product of two of its entries neither underflows nor
//! overflows in the scalar. A matrix with entries that are not finite ends
//! in [`RslabError::NotConverged`].
//! <https://github.com/milanofthe/rslab/issues/311>

use crate::constants::JACOBI_SWEEPS;
use crate::dense::mat::{norm, Mat, MatRef};
use crate::error::RslabError;
use crate::scalar::Scalar;

pub(crate) struct Svd<T> {
    pub(crate) u: Mat<T>,
    pub(crate) s: Vec<f64>,
    pub(crate) v: Mat<T>,
}

fn rotate<T: Scalar>(x: &mut [T], y: &mut [T], cos: f64, sin: f64, turn: T) {
    let (cos, sin) = (T::from_real(cos), T::from_real(sin));
    for (x, y) in x.iter_mut().zip(y.iter_mut()) {
        let (a, b) = (*x, *y * turn);
        *x = cos * a - sin * b;
        *y = sin * a + cos * b;
    }
}

pub(crate) fn jacobi_svd<T: Scalar>(a: MatRef<'_, T>) -> Result<Svd<T>, RslabError> {
    let (m, n) = (a.rows(), a.cols());
    if m < n {
        let adjoint = Mat::from_fn(n, m, |i, j| a.get(j, i).conj());
        let Svd { u, s, v } = jacobi_svd(adjoint.as_ref())?;
        return Ok(Svd { u: v, s, v: u });
    }
    let mut g = a.to_mat();
    let size = norm(g.col_major());
    let exponent = if size > 0.0 && size.is_finite() {
        -(size.log2().round() as i32)
    } else {
        0
    };
    let halves = [exponent / 2, exponent - exponent / 2].map(|half| T::from_real(2f64.powi(half)));
    g.col_major_mut()
        .iter_mut()
        .for_each(|entry| *entry = *entry * halves[0] * halves[1]);
    let mut v = Mat::<T>::identity(n);
    let rounding_of_the_matrix = T::EPSILON * norm(g.col_major());
    let rounding_of_a_product = m as f64 * T::EPSILON;
    let mut sweeps = 0;
    loop {
        for j in 0..n {
            if norm(g.col(j)) <= rounding_of_the_matrix {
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
                if off <= rounding_of_a_product * (xx * yy).sqrt() {
                    continue;
                }
                rotated = true;
                let turn = xy.conj() * T::from_real(1.0 / off);
                let zeta = (yy - xx) / (2.0 * off);
                let tan = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let cos = 1.0 / (1.0 + tan * tan).sqrt();
                rotate(x, y, cos, cos * tan, turn);
                let (vi, vj) = v.two_cols_mut(i, j);
                rotate(vi, vj, cos, cos * tan, turn);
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
    let norms: Vec<f64> = (0..n).map(|j| norm(g.col(j))).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&p, &q| norms[q].total_cmp(&norms[p]));
    let s: Vec<f64> = order
        .iter()
        .map(|&j| norms[j] * 2f64.powi(-exponent))
        .collect();
    let u = Mat::from_fn(m, n, |i, c| {
        if s[c] > 0.0 {
            g[(i, order[c])] * T::from_real(1.0 / norms[order[c]])
        } else {
            T::zero()
        }
    });
    let v = Mat::from_fn(n, n, |i, c| v[(i, order[c])]);
    Ok(Svd { u, s, v })
}
