//! Dense real or complex matrices of any shape with checked inputs, row-major
//! like [`lu_solve`](super::lu_solve): the triangle of the QR factorization
//! ([`qr_triangle`]), the least-squares solution of least norm
//! ([`least_squares`]) and the singular value decomposition ([`svd`]).

use crate::dense::mat::{from_row_major, gemm, gemm_conj, to_row_major, Mat};
use crate::dense::qr::{Bound, Qr};
use crate::dense::small::check;
use crate::dense::svd::dense_svd;
use crate::error::RslabError;
use crate::scalar::Scalar;

/// The upper triangle `R` of the QR factorization `A = Q R` of `a`
/// (`rows x cols`, row-major) by Householder reflections in the order of the
/// columns: `min(rows, cols) x cols`, row-major. `DimensionMismatch` where `a`
/// has another size.
///
/// ```
/// let r: Vec<f64> = rslab::dense::qr_triangle(&[3.0, 0.0, 4.0, 5.0], 2, 2).unwrap();
/// assert_eq!(r[2], 0.0);
/// assert!((r[0].abs() - 5.0).abs() < 1e-15);
/// ```
pub fn qr_triangle<T: Scalar>(a: &[T], rows: usize, cols: usize) -> Result<Vec<T>, RslabError> {
    check(a.len(), rows * cols)?;
    Ok(to_row_major(&Qr::of(from_row_major(a, rows, cols)).r()))
}

/// The solution `X` of least norm among those that minimize the Frobenius
/// norm of `A X - B` (`a` `rows x cols`, `b` `rows x nrhs`, `X` `cols x nrhs`,
/// all row-major). The QR factorization of `[A B]` in the order of the columns
/// turns the problem into that of the triangle `R` of `A` and the rows of
/// `Q^H B` next to it, which has the same solutions. The QR factorization of
/// `R` with column pivoting decides the rank: it ends where the Frobenius norm
/// of the columns left is at the rounding of `R`, its unit roundoff times its
/// Frobenius norm, which is that of `A`. Where it keeps every column, `X` is
/// its solution, and otherwise `V S^+ U^H (Q^H B)` of the [`svd`] of `R` over
/// the singular values within that rank. `DimensionMismatch` where `a` or `b`
/// has another size, `NotConverged` as [`svd`].
///
/// ```
/// let x: Vec<f64> = rslab::dense::least_squares(&[1.0, 1.0, 1.0], 3, 1, &[1.0, 2.0, 6.0], 1).unwrap();
/// assert!((x[0] - 3.0).abs() < 1e-14);
/// let x: Vec<f64> = rslab::dense::least_squares(&[1.0, 1.0], 1, 2, &[2.0], 1).unwrap();
/// assert!((x[0] - 1.0).abs() < 1e-14 && (x[1] - 1.0).abs() < 1e-14);
/// ```
pub fn least_squares<T: Scalar>(
    a: &[T],
    rows: usize,
    cols: usize,
    b: &[T],
    nrhs: usize,
) -> Result<Vec<T>, RslabError> {
    check(a.len(), rows * cols)?;
    check(b.len(), rows * nrhs)?;
    let joined = Mat::from_fn(rows, cols + nrhs, |i, j| {
        if j < cols {
            a[i * cols + j]
        } else {
            b[i * nrhs + j - cols]
        }
    });
    let reduced = Qr::of(joined).r();
    let top = rows.min(cols);
    let triangle = Mat::from_fn(top, cols, |i, j| reduced[(i, j)]);
    let b = Mat::from_fn(top, nrhs, |i, j| reduced[(i, cols + j)]);
    let qr = Qr::pivoted(triangle.clone(), Bound::Relative(0.0));
    if qr.rank() == cols {
        return Ok(to_row_major(&qr.least_squares(b.as_ref())));
    }
    let svd = dense_svd(triangle.as_ref())?;
    let rank = match svd.s.first().copied() {
        Some(s0) if s0 > 0.0 => {
            let tol = T::EPSILON * s0 * (rows.max(cols) as f64);
            svd.s[..qr.rank()].iter().filter(|&&s| s > tol).count()
        }
        _ => 0,
    };
    let mut w = Mat::zeros(rank, nrhs);
    gemm_conj(
        w.as_mut(),
        false,
        svd.u.as_ref().sub(0, top, 0, rank).t(),
        b.as_ref(),
        T::one(),
    );
    for c in 0..nrhs {
        for (entry, &s) in w.col_mut(c).iter_mut().zip(&svd.s) {
            *entry = *entry * T::from_real(1.0 / s);
        }
    }
    let mut x = Mat::zeros(cols, nrhs);
    gemm(
        x.as_mut(),
        false,
        svd.v.as_ref().sub(0, cols, 0, rank),
        w.as_ref(),
        T::one(),
    );
    Ok(to_row_major(&x))
}

/// The thin singular value decomposition `A = U diag(s) V^H` of [`svd`],
/// `r = min(rows, cols)`.
#[derive(Debug, Clone)]
pub struct Svd<T> {
    /// `U`, `rows x r` row-major: orthonormal columns.
    pub u: Vec<T>,
    /// The singular values, descending.
    pub s: Vec<f64>,
    /// `V`, `cols x r` row-major: orthonormal columns.
    pub v: Vec<T>,
}

/// Computes the thin singular value decomposition of `a` (`rows x cols`,
/// row-major) using blocked Householder bidiagonalization and Golub-Kahan
/// implicit QR iteration, with one-sided Jacobi rotations for small orders.
/// It returns [`RslabError::DimensionMismatch`] when `a` has another length,
/// and it returns [`RslabError::NotConverged`] when `a` holds non-finite
/// entries or when the iteration does not converge.
pub fn svd<T: Scalar>(a: &[T], rows: usize, cols: usize) -> Result<Svd<T>, RslabError> {
    check(a.len(), rows * cols)?;
    let svd = dense_svd(from_row_major(a, rows, cols).as_ref())?;
    Ok(Svd {
        u: to_row_major(&svd.u),
        s: svd.s,
        v: to_row_major(&svd.v),
    })
}
