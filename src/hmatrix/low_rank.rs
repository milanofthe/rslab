//! A block of low rank in factored form, with its truncation.

use crate::dense::gemm_backend::GemmMode;
use crate::dense::mat::{gemm, Mat, MatMut, MatRef};
use crate::dense::qr::thin_qr;
use crate::dense::svd::jacobi_svd;
use crate::error::RslabError;
use crate::numeric::settings::KernelSettings;
use crate::scalar::Scalar;

/// The products of the factors run on the calling thread.
fn sequential() -> GemmMode {
    GemmMode::new(gemm::Parallelism::None, &KernelSettings::default())
}

/// An `m x n` block of rank `k` at most as the product `U V^T` of an `m x k`
/// and an `n x k` factor. The transpose is plain, without conjugation, so
/// a complex symmetric block has `U = V` up to a diagonal.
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
    pub fn apply(&self, alpha: T, x: &[T], y: &mut [T], s: usize) -> Result<(), RslabError> {
        for (len, rows) in [(x.len(), self.cols()), (y.len(), self.rows())] {
            if len != rows * s {
                return Err(RslabError::DimensionMismatch {
                    expected: rows * s,
                    got: len,
                });
            }
        }
        let mut inner = Mat::zeros(self.rank(), s);
        let x = MatRef::from_col_major(x, self.cols(), s);
        gemm(
            inner.as_mut(),
            false,
            self.v.as_ref().t(),
            x,
            T::one(),
            sequential(),
        );
        let y = MatMut::from_col_major(y, self.rows(), s);
        gemm(
            y,
            true,
            self.u.as_ref(),
            inner.as_ref(),
            alpha,
            sequential(),
        );
        Ok(())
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
        let (m, n, k) = (self.rows(), self.cols(), self.rank() + other.rank());
        let side_by_side = |a: &Mat<T>, b: &Mat<T>, scale: T| {
            let mut all = a.col_major().to_vec();
            all.extend(b.col_major().iter().map(|&x| scale * x));
            all
        };
        self.u = Mat::from_col_major(m, k, side_by_side(&self.u, &other.u, alpha));
        self.v = Mat::from_col_major(n, k, side_by_side(&self.v, &other.v, T::one()));
        Ok(())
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
        gemm(
            core.as_mut(),
            false,
            ru.as_ref(),
            rv.as_ref().t(),
            T::one(),
            sequential(),
        );
        let svd = jacobi_svd(core.as_ref())?;
        let bound = tol * svd.s.first().copied().unwrap_or(0.0);
        let keep = svd.s.iter().take_while(|&&s| s > bound).count();
        if keep >= self.rank() {
            return Ok(());
        }
        // U V^T = Qu (X S Y^H) Qv^T = (Qu X S) (Qv conj(Y))^T
        let left = Mat::from_fn(ru.rows(), keep, |i, c| {
            svd.u[(i, c)] * T::from_real(svd.s[c])
        });
        let right = Mat::from_fn(rv.rows(), keep, |i, c| svd.v[(i, c)].conj());
        let (mut u, mut v) = (Mat::zeros(self.rows(), keep), Mat::zeros(self.cols(), keep));
        gemm(
            u.as_mut(),
            false,
            qu.as_ref(),
            left.as_ref(),
            T::one(),
            sequential(),
        );
        gemm(
            v.as_mut(),
            false,
            qv.as_ref(),
            right.as_ref(),
            T::one(),
            sequential(),
        );
        (self.u, self.v) = (u, v);
        Ok(())
    }
}
