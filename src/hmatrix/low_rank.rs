//! A block of low rank in factored form, with its truncation.
//! <https://github.com/milanofthe/rslab/issues/311>

use crate::dense::mat::{gemm, Mat, MatMut, MatRef};
use crate::dense::qr::thin_qr;
use crate::dense::svd::jacobi_svd;
use crate::error::RslabError;
use crate::scalar::Scalar;

/// An `m x n` block of rank `k` at most as the product `U V^T` of an `m x k`
/// and an `n x k` factor. The transpose is plain, without conjugation, as
/// in the complex symmetric factorizations of this crate.
///
/// ```
/// # fn main() -> Result<(), rslab::RslabError> {
/// use rslab::hmatrix::LowRank;
/// let mut block = LowRank::new(2, 3, 1, vec![1.0, 2.0], vec![1.0, 1.0, 1.0])?;
/// let same = block.clone();
/// block.add(1.0, &same)?;
/// assert_eq!(block.rank(), 2);
/// block.truncate(f64::EPSILON)?;
/// assert_eq!(block.rank(), 1);
/// # Ok(()) }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct LowRank<T> {
    u: Mat<T>,
    v: Mat<T>,
}

impl<T: Scalar> LowRank<T> {
    /// The block `U V^T` of the column-major factors `u` (`m x k`) and `v`
    /// (`n x k`).
    pub fn new(m: usize, n: usize, k: usize, u: Vec<T>, v: Vec<T>) -> Result<Self, RslabError> {
        for (len, rows) in [(u.len(), m), (v.len(), n)] {
            if len != rows * k {
                return Err(RslabError::DimensionMismatch {
                    expected: rows * k,
                    got: len,
                });
            }
        }
        Ok(LowRank {
            u: Mat::from_col_major(m, k, u),
            v: Mat::from_col_major(n, k, v),
        })
    }

    /// The `m x n` block of rank 0.
    pub fn zero(m: usize, n: usize) -> Self {
        LowRank {
            u: Mat::zeros(m, 0),
            v: Mat::zeros(n, 0),
        }
    }

    /// The rows `m`.
    pub fn rows(&self) -> usize {
        self.u.rows()
    }

    /// The columns `n`.
    pub fn cols(&self) -> usize {
        self.v.rows()
    }

    /// The columns `k` of each factor.
    pub fn rank(&self) -> usize {
        self.u.cols()
    }

    /// The factor `U`, `m x k` column-major.
    pub fn u(&self) -> &[T] {
        self.u.col_major()
    }

    /// The factor `V`, `n x k` column-major.
    pub fn v(&self) -> &[T] {
        self.v.col_major()
    }

    /// `Y <- Y + alpha U V^T X` for the `s` columns of `x` (`n x s`) and `y`
    /// (`m x s`), both column-major.
    pub fn apply_add(&self, alpha: T, x: &[T], y: &mut [T], s: usize) -> Result<(), RslabError> {
        for (len, rows) in [(x.len(), self.cols()), (y.len(), self.rows())] {
            if len != rows * s {
                return Err(RslabError::DimensionMismatch {
                    expected: rows * s,
                    got: len,
                });
            }
        }
        let x = MatRef::from_col_major(x, self.cols(), s);
        self.apply_add_to(false, alpha, x, MatMut::from_col_major(y, self.rows(), s));
        Ok(())
    }

    pub(crate) fn apply_add_to(
        &self,
        transposed: bool,
        alpha: T,
        x: MatRef<'_, T>,
        y: MatMut<'_, T>,
    ) {
        let (onto, from) = if transposed {
            (&self.v, &self.u)
        } else {
            (&self.u, &self.v)
        };
        let mut inner = Mat::zeros(self.rank(), x.cols());
        gemm(inner.as_mut(), false, from.as_ref().t(), x, T::one());
        gemm(y, true, onto.as_ref(), inner.as_ref(), alpha);
    }

    /// `self <- self + alpha other`, as the factors of both side by side:
    /// exact, of the sum of the ranks. [`truncate`](Self::truncate) reduces
    /// it.
    pub fn add(&mut self, alpha: T, other: &LowRank<T>) -> Result<(), RslabError> {
        for (got, expected) in [(other.rows(), self.rows()), (other.cols(), self.cols())] {
            if got != expected {
                return Err(RslabError::DimensionMismatch { expected, got });
            }
        }
        self.append(alpha, other.u.as_ref(), other.v.as_ref());
        Ok(())
    }

    pub(crate) fn of_factors(u: Mat<T>, v: Mat<T>) -> Self {
        assert_eq!(u.cols(), v.cols(), "factors of one rank");
        LowRank { u, v }
    }

    pub(crate) fn factors(&self) -> (MatRef<'_, T>, MatRef<'_, T>) {
        (self.u.as_ref(), self.v.as_ref())
    }

    pub(crate) fn factors_mut(&mut self) -> (MatMut<'_, T>, MatMut<'_, T>) {
        (self.u.as_mut(), self.v.as_mut())
    }

    pub(crate) fn append(&mut self, sign: T, u: MatRef<'_, T>, v: MatRef<'_, T>) {
        self.u.push_cols(sign, u);
        self.v.push_cols(T::one(), v);
    }

    /// Drops the part of the block below `tol` times its largest singular
    /// value: the factors are reduced to triangles by a QR each, the SVD of
    /// the product of the triangles orders the block by its singular values,
    /// and the factors keep the columns to the values above the bound. The
    /// error in the spectral norm is at most that bound. A block that keeps
    /// every column is left as it is.
    ///
    /// Fails with [`RslabError::NotConverged`] where the SVD does not
    /// converge, which entries that are not finite cause; the block is then
    /// unchanged.
    pub fn truncate(&mut self, tol: f64) -> Result<(), RslabError> {
        if self.rank() == 0 {
            return Ok(());
        }
        let ((qu, ru), (qv, rv)) = (thin_qr(self.u.as_ref()), thin_qr(self.v.as_ref()));
        let mut core = Mat::zeros(ru.rows(), rv.rows());
        gemm(core.as_mut(), false, ru.as_ref(), rv.as_ref().t(), T::one());
        let svd = jacobi_svd(core.as_ref())?;
        let bound = tol * svd.s.first().copied().unwrap_or(0.0);
        let keep = svd.s.iter().take_while(|&&s| s > bound).count();
        if keep >= self.rank() {
            return Ok(());
        }
        let left = Mat::from_fn(ru.rows(), keep, |i, c| {
            svd.u[(i, c)] * T::from_real(svd.s[c])
        });
        let right = Mat::from_fn(rv.rows(), keep, |i, c| svd.v[(i, c)].conj());
        let (mut u, mut v) = (Mat::zeros(self.rows(), keep), Mat::zeros(self.cols(), keep));
        gemm(u.as_mut(), false, qu.as_ref(), left.as_ref(), T::one());
        gemm(v.as_mut(), false, qv.as_ref(), right.as_ref(), T::one());
        (self.u, self.v) = (u, v);
        Ok(())
    }
}
