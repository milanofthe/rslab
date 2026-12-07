//! The thin QR factorization of a dense matrix by Householder reflections.

use std::cmp::Ordering;

use crate::dense::mat::{Mat, MatRef};
use crate::scalar::Scalar;

/// `x <- (I - gamma w w^H) x`.
fn reflect<T: Scalar>(w: &[T], gamma: f64, x: &mut [T]) {
    let dot = w
        .iter()
        .zip(x.iter())
        .fold(T::zero(), |s, (&w, &x)| s + w.conj() * x);
    let s = dot * T::from_real(gamma);
    for (x, &w) in x.iter_mut().zip(w) {
        *x = *x - s * w;
    }
}

/// `A = Q R` of an `m x k` matrix: `Q` is `m x r` with orthonormal columns
/// and `R` is `r x k` upper triangular, `r = min(m, k)`.
///
/// Column `j` is reduced by the reflector `I - gamma w w^H` of `w = x - beta
/// e_1`, `x` the column from its diagonal entry down and `beta = -(x_1 /
/// |x_1|) |x|`, which maps `x` to `beta e_1` without cancellation in `w`.
/// The diagonal of `R` is therefore complex for a complex matrix. A column
/// that is zero from its diagonal entry down keeps the identity.
pub(crate) fn thin_qr<T: Scalar>(a: MatRef<'_, T>) -> (Mat<T>, Mat<T>) {
    let (m, k) = (a.rows(), a.cols());
    let r = m.min(k);
    // the reflector of column j in its rows from j, R above the diagonal
    let mut w = a.to_mat();
    let mut gammas = vec![0.0f64; r];
    let mut diag = vec![T::zero(); r];
    for j in 0..r {
        let x = &mut w.col_mut(j)[j..];
        let norm = x.iter().map(|v| v.magnitude_sq()).sum::<f64>().sqrt();
        if norm > 0.0 {
            let head = x[0].magnitude();
            let phase = if head > 0.0 {
                x[0] * T::from_real(1.0 / head)
            } else {
                T::one()
            };
            diag[j] = -(phase * T::from_real(norm));
            x[0] = x[0] - diag[j];
            // 2 / (w^H w), with w^H w = 2 |x| (|x| + |x_1|)
            gammas[j] = 1.0 / (norm * (norm + head));
        }
        for c in j + 1..k {
            let (wj, xc) = w.two_cols_mut(j, c);
            reflect(&wj[j..], gammas[j], &mut xc[j..]);
        }
    }
    let upper = Mat::from_fn(r, k, |i, c| match i.cmp(&c) {
        Ordering::Less => w[(i, c)],
        Ordering::Equal => diag[i],
        Ordering::Greater => T::zero(),
    });
    let mut q = Mat::from_fn(m, r, |i, c| if i == c { T::one() } else { T::zero() });
    for j in (0..r).rev() {
        for c in j..r {
            reflect(&w.col(j)[j..], gammas[j], &mut q.col_mut(c)[j..]);
        }
    }
    (q, upper)
}
