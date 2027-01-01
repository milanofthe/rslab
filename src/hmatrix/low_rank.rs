//! A block of low rank in factored form, with its truncation.
//! <https://github.com/milanofthe/rslab/issues/311>

use crate::constants::JACOBI_SWEEPS;
use crate::dense::mat::{gemm, gemm_conj, product_tiled_rows, Mat, MatMut, MatRef};
use crate::dense::qr::{Bound, Qr};
use crate::dense::svd::dense_svd;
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

#[derive(Clone, Copy)]
enum Norm {
    Spectral,
    Frobenius,
}

type FactorPair<T> = (Mat<T>, Mat<T>);

fn reduce_from_v<T: Scalar>(
    u: MatRef<'_, T>,
    v: Mat<T>,
    bound: Bound,
    norm: Norm,
) -> (Qr<T>, Mat<T>, Result<FactorPair<T>, RslabError>) {
    let _s = rsprobe::scope!(TRACE, "truncate");
    rsprobe::add!(DEBUG, "columns", u.cols());
    let right = Qr::of(v);
    let triangle = right.r();
    let mut scaled = Mat::zeros(u.rows(), triangle.rows());
    product_tiled_rows(
        scaled.as_mut(),
        false,
        (u, false),
        (triangle.as_ref().t(), false),
        T::one(),
    );
    let reduced = cut(&Qr::pivoted(scaled, bound.halved()), bound, norm);
    (right, triangle, reduced)
}

fn cut<T: Scalar>(left: &Qr<T>, bound: Bound, norm: Norm) -> Result<(Mat<T>, Mat<T>), RslabError> {
    let right = Qr::of(left.r().as_ref().t().to_mat());
    let svd = {
        let _s = rsprobe::scope!(TRACE, "svd");
        dense_svd(right.r().as_ref().t())?
    };
    let keep = match norm {
        Norm::Spectral => {
            let largest = svd.s.first().copied().unwrap_or(0.0);
            let limit = (bound.at(largest) - left.remainder()).max(0.0);
            svd.s.iter().take_while(|&&s| s > limit).count()
        }
        Norm::Frobenius => {
            let total = svd.s.iter().fold(0.0_f64, |acc, &s| acc.hypot(s));
            let limit = bound.at(total.hypot(left.remainder()));
            let mut keep = svd.s.len();
            let mut tail = left.remainder();
            while keep > 0 {
                let next = tail.hypot(svd.s[keep - 1]);
                if next > limit {
                    break;
                }
                tail = next;
                keep -= 1;
            }
            keep
        }
    };
    let scaled = Mat::from_fn(left.rank(), keep, |i, c| {
        svd.u[(i, c)] * T::from_real(svd.s[c])
    });
    let turned = Mat::from_fn(left.rank(), keep, |i, c| svd.v[(i, c)].conj());
    Ok((
        left.q_times(scaled.as_ref()),
        right.q_times(turned.as_ref()),
    ))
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

    pub(super) fn from_mats(u: Mat<T>, v: Mat<T>) -> Self {
        debug_assert_eq!(u.cols(), v.cols());
        LowRank { u, v }
    }

    pub(super) fn into_factors(self) -> (Mat<T>, Mat<T>) {
        (self.u, self.v)
    }

    pub(super) fn from_dense_truncated(entries: Mat<T>, bound: Bound) -> Result<Self, RslabError> {
        if entries.rows() == 0 || entries.cols() == 0 {
            return Ok(LowRank::zero(entries.rows(), entries.cols()));
        }
        let (u, v) = cut(&Qr::pivoted(entries, bound.halved()), bound, Norm::Spectral)?;
        Ok(LowRank { u, v })
    }

    pub(crate) fn promoted(low: &LowRank<T::Low>) -> Self {
        LowRank {
            u: Mat::promoted(&low.u),
            v: Mat::promoted(&low.v),
        }
    }

    /// This block in the lower-precision field.
    pub fn demoted(&self) -> LowRank<T::Low> {
        LowRank {
            u: self.u.demoted(),
            v: self.v.demoted(),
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

    /// Returns the entries of the `m x k` factor `U` in column-major order for in-place updates.
    pub fn u_mut(&mut self) -> &mut [T] {
        self.u.col_major_mut()
    }

    /// The factor `V`, `n x k` column-major.
    pub fn v(&self) -> &[T] {
        self.v.col_major()
    }

    /// Returns the entries of the `n x k` factor `V` in column-major order for in-place updates.
    pub fn v_mut(&mut self) -> &mut [T] {
        self.v.col_major_mut()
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
        let rank = self.rank();
        let cols = x.cols();
        if rank == 0 || cols == 0 {
            return;
        }
        let (onto, from) = if transposed {
            (&self.v, &self.u)
        } else {
            (&self.u, &self.v)
        };
        with_scalar_scratch(rank * cols, |buf: &mut [T]| {
            let mut inner = MatMut::from_col_major(buf, rank, cols);
            gemm(inner.rb_mut(), false, from.as_ref().t(), x, T::one());
            gemm(y, true, onto.as_ref(), inner.rb(), alpha);
        });
    }

    /// Compresses two disjoint diagonal blocks in arbitrary row and column
    /// order. The absolute Frobenius budget is shared in quadrature. Returns
    /// None if a part cannot be compressed or the factors would be as large
    /// as the dense block. The callback receives the original unknowns.
    pub fn direct_sum(
        rows: &[usize],
        cols: &[usize],
        first: impl Fn(usize) -> bool,
        compress: impl Fn(bool, &[usize], &[usize], Bound) -> Option<Self>,
        tol: f64,
    ) -> Option<Self> {
        let (m, n) = (rows.len(), cols.len());
        let bound = Bound::Absolute(tol * std::f64::consts::FRAC_1_SQRT_2);
        let mut result = Self::zero(m, n);
        for id in [true, false] {
            let group = |ids: &[usize]| -> (Vec<usize>, Vec<usize>) {
                ids.iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, i)| first(i) == id)
                    .unzip()
            };
            let (ir, rs) = group(rows);
            let (ic, cs) = group(cols);
            if ir.is_empty() || ic.is_empty() {
                continue;
            }
            let block = compress(id, &rs, &cs, bound)?;
            if block.rows() != rs.len()
                || block.cols() != cs.len()
                || (result.rank() + block.rank()) * (m + n) >= m * n
            {
                return None;
            }
            result.scatter(&block, ir.into_iter(), ic.into_iter());
        }
        Some(result)
    }

    pub(super) fn scatter(
        &mut self,
        block: &Self,
        rows: impl Iterator<Item = usize>,
        cols: impl Iterator<Item = usize>,
    ) {
        self.u.push_scattered(block.u.as_ref(), rows);
        self.v.push_scattered(block.v.as_ref(), cols);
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
        self.append(alpha, (0, 0), other.u.as_ref(), other.v.as_ref());
        Ok(())
    }

    pub(crate) fn factors(&self) -> (MatRef<'_, T>, MatRef<'_, T>) {
        (self.u.as_ref(), self.v.as_ref())
    }

    pub(crate) fn factors_mut(&mut self) -> (MatMut<'_, T>, MatMut<'_, T>) {
        (self.u.as_mut(), self.v.as_mut())
    }

    pub(crate) fn append(
        &mut self,
        sign: T,
        (above, left): (usize, usize),
        u: MatRef<'_, T>,
        v: MatRef<'_, T>,
    ) {
        self.u.push_cols(sign, above, u);
        self.v.push_cols(T::one(), left, v);
    }

    pub(crate) fn append_exact(
        &mut self,
        sign: T,
        (above, left): (usize, usize),
        u: MatRef<'_, T>,
        v: MatRef<'_, T>,
    ) {
        self.u.push_cols_exact(sign, above, u);
        self.v.push_cols_exact(T::one(), left, v);
    }

    pub(crate) fn compressed(entries: Mat<T>, bound: Bound) -> Result<Self, RslabError> {
        let _s = rsprobe::scope!(TRACE, "compress");
        let (u, v) = cut(&Qr::pivoted(entries, bound.halved()), bound, Norm::Spectral)?;
        Ok(LowRank { u, v })
    }

    pub(crate) fn frobenius(&self) -> f64 {
        let k = self.rank();
        let (mut of_u, mut of_v) = (Mat::zeros(k, k), Mat::zeros(k, k));
        let (u, v) = self.factors();
        gemm_conj(of_u.as_mut(), false, u.t(), u, T::one());
        gemm_conj(of_v.as_mut(), false, v.t(), v, T::one());
        let squared = of_u
            .col_major()
            .iter()
            .zip(of_v.col_major())
            .fold(0.0, |sum, (&a, &b)| sum + (a * b).real());
        squared.max(0.0).sqrt()
    }

    /// Drops a part of the block that is at most `tol` times its largest
    /// singular value in the spectral norm. One factor is reduced to a
    /// triangle by a QR, a QR with column pivoting of the other factor
    /// times that triangle ends once half of the bound is met, and the SVD
    /// of its triangle orders what is left by its singular values, of which
    /// the block keeps those the rest of the bound calls for.
    ///
    /// Fails with [`RslabError::NotConverged`] where the SVD does not
    /// converge, which entries that are not finite cause; the block is then
    /// unchanged.
    pub fn truncate(&mut self, tol: f64) -> Result<(), RslabError> {
        self.truncate_to(Bound::Relative(tol))
    }

    pub(crate) fn truncate_to(&mut self, bound: Bound) -> Result<(), RslabError> {
        self.truncate_in(bound, Norm::Spectral)
    }

    pub(crate) fn truncated_copy(&self, bound: Bound) -> Result<Self, RslabError> {
        if self.rank() == 0 {
            return Ok(self.clone());
        }
        if !self.is_finite() {
            return Err(RslabError::NotConverged {
                iterations: JACOBI_SWEEPS,
            });
        }
        let (right, _, reduced) =
            reduce_from_v(self.u.as_ref(), self.v.clone(), bound, Norm::Spectral);
        let (u, v) = reduced?;
        Ok(LowRank {
            u,
            v: right.q_times(v.as_ref()),
        })
    }

    pub(crate) fn truncate_frobenius(&mut self, bound: Bound) -> Result<(), RslabError> {
        self.truncate_in(bound, Norm::Frobenius)
    }

    fn is_finite(&self) -> bool {
        self.u.col_major().iter().all(|x| x.is_finite())
            && self.v.col_major().iter().all(|x| x.is_finite())
    }

    fn truncate_in(&mut self, bound: Bound, norm: Norm) -> Result<(), RslabError> {
        if self.rank() == 0 {
            return Ok(());
        }
        if !self.is_finite() {
            return Err(RslabError::NotConverged {
                iterations: JACOBI_SWEEPS,
            });
        }
        let v_owned = std::mem::replace(&mut self.v, Mat::zeros(0, 0));
        let (right, triangle, reduced) = reduce_from_v(self.u.as_ref(), v_owned, bound, norm);
        match reduced {
            Ok((u, v)) => {
                drop(triangle);
                self.u = u;
                self.v = right.q_times(v.as_ref());
                Ok(())
            }
            Err(err) => {
                self.v = right.q_times(triangle.as_ref());
                Err(err)
            }
        }
    }
}

std::thread_local! {
    static INNER_SCRATCH: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(super) fn with_scalar_scratch<T: Scalar, R>(len: usize, f: impl FnOnce(&mut [T]) -> R) -> R {
    debug_assert!(std::mem::align_of::<T>() <= std::mem::align_of::<u64>());
    let words = (len * std::mem::size_of::<T>()).div_ceil(std::mem::size_of::<u64>());
    let mut buf = INNER_SCRATCH.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
    if buf.len() < words {
        buf.resize(words, 0);
    }
    // SAFETY: `T` is a plain numeric `Scalar` (`Copy`, valid for all bit
    // patterns, alignment <= 8) and `buf` holds at least `len * size_of::<T>()`
    // initialized bytes exclusively owned by this call.
    let slice = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<T>(), len) };
    let out = f(slice);
    INNER_SCRATCH.with(|cell| {
        let mut held = cell.borrow_mut();
        let bytes = (buf.capacity() * std::mem::size_of::<u64>()) as u64;
        if held.capacity() < buf.capacity() && bytes <= crate::constants::SCRATCH_KEEP {
            *held = buf;
        }
    });
    out
}
