//! The thin QR factorization of a dense matrix by Householder reflections:
//! [`thin_qr`] gives `A = Q R` of an `m x k` matrix, `Q` of `r` orthonormal
//! columns and `R` an `r x k` upper triangle, `r = min(m, k)`. The diagonal
//! of `R` is complex for a complex matrix.
//! <https://github.com/milanofthe/rslab/issues/311>

use std::cmp::Ordering;

use crate::dense::mat::{Mat, MatRef};
use crate::scalar::Scalar;

fn reflect<T: Scalar>(w: &[T], gamma: f64, x: &mut [T]) {
    let w_h_x = w
        .iter()
        .zip(x.iter())
        .fold(T::zero(), |s, (&w, &x)| s + w.conj() * x);
    let step = w_h_x * T::from_real(gamma);
    for (x, &w) in x.iter_mut().zip(w) {
        *x = *x - step * w;
    }
}

pub(crate) fn thin_qr<T: Scalar>(a: MatRef<'_, T>) -> (Mat<T>, Mat<T>) {
    let (m, k) = (a.rows(), a.cols());
    let r = m.min(k);
    let mut reduced = a.to_mat();
    let mut gammas = vec![0.0f64; r];
    let mut diagonal = vec![T::zero(); r];
    for j in 0..r {
        let x = &mut reduced.col_mut(j)[j..];
        let norm = x.iter().map(|v| v.magnitude_sq()).sum::<f64>().sqrt();
        if norm > 0.0 {
            let head = x[0].magnitude();
            let phase = if head > 0.0 {
                x[0] * T::from_real(1.0 / head)
            } else {
                T::one()
            };
            diagonal[j] = -(phase * T::from_real(norm));
            x[0] = x[0] - diagonal[j];
            gammas[j] = 1.0 / (norm * (norm + head));
        }
        for c in j + 1..k {
            let (reflector, column) = reduced.two_cols_mut(j, c);
            reflect(&reflector[j..], gammas[j], &mut column[j..]);
        }
    }
    let upper = Mat::from_fn(r, k, |i, c| match i.cmp(&c) {
        Ordering::Less => reduced[(i, c)],
        Ordering::Equal => diagonal[i],
        Ordering::Greater => T::zero(),
    });
    let mut q = Mat::from_fn(m, r, |i, c| if i == c { T::one() } else { T::zero() });
    for j in (0..r).rev() {
        for c in j..r {
            reflect(&reduced.col(j)[j..], gammas[j], &mut q.col_mut(c)[j..]);
        }
    }
    (q, upper)
}
