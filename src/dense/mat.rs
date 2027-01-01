//! Dense matrices for the kernels that work on general blocks: an owned
//! column-major matrix ([`Mat`]) and strided views of one ([`MatRef`],
//! [`MatMut`]), with the product of views through the one GEMM entry:
//! [`gemm`] is `dst <- dst + beta a b`, or `dst <- beta a b` unless `keep`,
//! on the calling thread, [`gemm_conj`] the same with the conjugate of `a`,
//! [`add`] is `dst <- dst + scale src`, and [`norm`] the Euclidean norm of
//! a column.
//!
//! A view addresses entry `(i, j)` at `i * rs + j * cs` from its first
//! entry, so its transpose [`MatRef::t`] swaps the strides without a copy
//! (and without conjugation), and the rows before and from a row are two
//! views again ([`MatRef::split_rows`]). The two halves of a
//! [`MatMut::split_rows`] or [`MatMut::split_cols`] hold disjoint entries,
//! so both may be written. A row-major matrix is the transpose of the
//! column-major view of its data.
//! A view with its rows, or its rows and columns, in reverse has negative
//! strides ([`MatRef::reversed`]).
//! <https://github.com/milanofthe/rslab/issues/311>

use std::marker::PhantomData;
use std::ops::{Index, IndexMut};

use crate::constants::{FORK_MIN_FLOPS, TRSM_ROWS};
use crate::dense::gemm_backend::{gemm as gemm_raw, gemm_work};
use crate::scalar::Scalar;

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Mat<T> {
    rows: usize,
    cols: usize,
    data: Vec<T>,
}

impl<T: Scalar> Mat<T> {
    pub(crate) fn zeros(rows: usize, cols: usize) -> Self {
        Mat {
            rows,
            cols,
            data: vec![T::zero(); rows * cols],
        }
    }

    pub(crate) fn identity(n: usize) -> Self {
        Self::from_fn(n, n, |i, j| if i == j { T::one() } else { T::zero() })
    }

    pub(crate) fn from_fn(rows: usize, cols: usize, mut f: impl FnMut(usize, usize) -> T) -> Self {
        let mut data = Vec::with_capacity(rows * cols);
        for j in 0..cols {
            data.extend((0..rows).map(|i| f(i, j)));
        }
        Mat { rows, cols, data }
    }

    pub(crate) fn from_col_major(rows: usize, cols: usize, data: Vec<T>) -> Self {
        assert_eq!(
            data.len(),
            rows * cols,
            "a column-major matrix of rows * cols entries"
        );
        Mat { rows, cols, data }
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    pub(crate) fn cols(&self) -> usize {
        self.cols
    }

    pub(crate) fn col(&self, j: usize) -> &[T] {
        &self.data[j * self.rows..(j + 1) * self.rows]
    }

    pub(crate) fn col_mut(&mut self, j: usize) -> &mut [T] {
        &mut self.data[j * self.rows..(j + 1) * self.rows]
    }

    pub(crate) fn two_cols_mut(&mut self, i: usize, j: usize) -> (&mut [T], &mut [T]) {
        assert!(i < j && j < self.cols, "columns {i} < {j} of {}", self.cols);
        let (head, tail) = self.data.split_at_mut(j * self.rows);
        (
            &mut head[i * self.rows..(i + 1) * self.rows],
            &mut tail[..self.rows],
        )
    }

    pub(crate) fn push_scattered(&mut self, more: MatRef<'_, T>, at: impl Iterator<Item = usize>) {
        let filled = self.data.len();
        self.data
            .resize(filled + self.rows * more.cols(), T::zero());
        for (i, row) in at.enumerate() {
            assert!(row < self.rows);
            for j in 0..more.cols() {
                self.data[filled + j * self.rows + row] = more.get(i, j);
            }
        }
        self.cols += more.cols();
    }

    pub(crate) fn push_cols(&mut self, scale: T, above: usize, more: MatRef<'_, T>) {
        self.push_cols_inner(scale, above, more, false);
    }

    pub(crate) fn push_cols_exact(&mut self, scale: T, above: usize, more: MatRef<'_, T>) {
        self.push_cols_inner(scale, above, more, true);
    }

    fn push_cols_inner(&mut self, scale: T, above: usize, more: MatRef<'_, T>, exact: bool) {
        assert!(
            above + more.rows() <= self.rows,
            "columns of {} rows from row {above} of {}",
            more.rows(),
            self.rows
        );
        let filled = self.data.len();
        let extra = self.rows * more.cols();
        if exact {
            self.data.reserve_exact(extra);
        }
        self.data.resize(filled + extra, T::zero());
        for j in 0..more.cols() {
            let at = filled + j * self.rows + above;
            let column = &mut self.data[at..at + more.rows()];
            match more.col(j) {
                Some(entries) => column.copy_from_slice(entries),
                None => (0..more.rows()).for_each(|i| column[i] = more.get(i, j)),
            }
            if scale != T::one() {
                column.iter_mut().for_each(|x| *x = scale * *x);
            }
        }
        self.cols += more.cols();
    }

    pub(crate) fn promoted(low: &Mat<T::Low>) -> Self {
        Mat {
            rows: low.rows,
            cols: low.cols,
            data: low.data.iter().map(|&v| T::promote(v)).collect(),
        }
    }

    pub(crate) fn demoted(&self) -> Mat<T::Low> {
        Mat {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|&v| v.demote()).collect(),
        }
    }

    pub(crate) fn col_major(&self) -> &[T] {
        &self.data
    }

    pub(crate) fn col_major_mut(&mut self) -> &mut [T] {
        &mut self.data
    }

    pub(crate) fn as_ref(&self) -> MatRef<'_, T> {
        MatRef::from_col_major(&self.data, self.rows, self.cols)
    }

    pub(crate) fn as_mut(&mut self) -> MatMut<'_, T> {
        MatMut::from_col_major(&mut self.data, self.rows, self.cols)
    }
}

impl<T> Index<(usize, usize)> for Mat<T> {
    type Output = T;
    #[inline]
    fn index(&self, (i, j): (usize, usize)) -> &T {
        assert!(i < self.rows, "row {i} of {}", self.rows);
        &self.data[j * self.rows + i]
    }
}

impl<T> IndexMut<(usize, usize)> for Mat<T> {
    #[inline]
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut T {
        assert!(i < self.rows, "row {i} of {}", self.rows);
        &mut self.data[j * self.rows + i]
    }
}

/// A borrowed strided view of a dense matrix of scalars.
///
/// The view stores row and column strides so transposes ([`Self::t`]) and
/// submatrices ([`Self::sub`]) require no copy.
pub struct MatRef<'a, T> {
    ptr: *const T,
    rows: usize,
    cols: usize,
    rs: isize,
    cs: isize,
    life: PhantomData<&'a [T]>,
}

impl<T> Clone for MatRef<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for MatRef<'_, T> {}

// SAFETY: a `MatRef` reads the entries of a shared borrow, as `&[T]` does.
unsafe impl<T: Sync> Send for MatRef<'_, T> {}
unsafe impl<T: Sync> Sync for MatRef<'_, T> {}

/// A mutably borrowed strided view of a dense matrix of scalars.
///
/// The view stores row and column strides so transposes ([`Self::t`]) and
/// submatrices ([`Self::sub`]) require no copy.
pub struct MatMut<'a, T> {
    ptr: *mut T,
    rows: usize,
    cols: usize,
    rs: isize,
    cs: isize,
    life: PhantomData<&'a mut [T]>,
}

// SAFETY: a `MatMut` owns the access to its entries, as `&mut [T]` does;
// the halves of a split share no entry.
unsafe impl<T: Send> Send for MatMut<'_, T> {}
unsafe impl<T: Sync> Sync for MatMut<'_, T> {}

#[inline]
fn offset(i: usize, j: usize, rs: isize, cs: isize) -> isize {
    i as isize * rs + j as isize * cs
}

impl<'a, T: Scalar> MatRef<'a, T> {
    /// Views `data` as a `rows x cols` column-major matrix.
    ///
    /// Panics if `data.len() != rows * cols`.
    pub fn from_col_major(data: &'a [T], rows: usize, cols: usize) -> Self {
        assert_eq!(
            data.len(),
            rows * cols,
            "a column-major matrix of rows * cols entries"
        );
        MatRef {
            ptr: data.as_ptr(),
            rows,
            cols,
            rs: 1,
            cs: rows as isize,
            life: PhantomData,
        }
    }

    /// Views `data` as a `rows x cols` row-major matrix.
    ///
    /// Panics if `data.len() != rows * cols`.
    pub fn from_row_major(data: &'a [T], rows: usize, cols: usize) -> Self {
        Self::from_col_major(data, cols, rows).t()
    }

    /// Returns the number of rows in the view.
    pub fn rows(self) -> usize {
        self.rows
    }

    /// Returns the number of columns in the view.
    pub fn cols(self) -> usize {
        self.cols
    }

    #[inline]
    pub(crate) fn get(self, i: usize, j: usize) -> T {
        assert!(
            i < self.rows && j < self.cols,
            "entry ({i}, {j}) of {} x {}",
            self.rows,
            self.cols
        );
        // SAFETY: the entry is inside the view, which its borrow keeps alive.
        unsafe { *self.ptr.offset(offset(i, j, self.rs, self.cs)) }
    }

    pub(crate) fn col(self, j: usize) -> Option<&'a [T]> {
        assert!(j < self.cols, "column {j} of {}", self.cols);
        // SAFETY: with a row stride of one the column is the `rows`
        // consecutive entries from its first, inside the borrow of the view.
        (self.rs == 1).then(|| unsafe {
            std::slice::from_raw_parts(self.ptr.offset(offset(0, j, self.rs, self.cs)), self.rows)
        })
    }

    /// Returns the unconjugated transpose of the view without copying.
    pub fn t(self) -> Self {
        MatRef {
            rows: self.cols,
            cols: self.rows,
            rs: self.cs,
            cs: self.rs,
            ..self
        }
    }

    /// Returns the `nr x nc` submatrix starting at row `r0` and column `c0`.
    ///
    /// Panics if `r0 + nr > self.rows()` or `c0 + nc > self.cols()`.
    pub fn sub(self, r0: usize, nr: usize, c0: usize, nc: usize) -> Self {
        assert!(
            r0 + nr <= self.rows && c0 + nc <= self.cols,
            "rows {r0}..{} and columns {c0}..{} of {} x {}",
            r0 + nr,
            c0 + nc,
            self.rows,
            self.cols
        );
        MatRef {
            ptr: self.ptr.wrapping_offset(offset(r0, c0, self.rs, self.cs)),
            rows: nr,
            cols: nc,
            ..self
        }
    }

    pub(crate) fn split_rows(self, at: usize) -> (Self, Self) {
        (
            self.sub(0, at, 0, self.cols),
            self.sub(at, self.rows - at, 0, self.cols),
        )
    }

    pub(crate) fn rows_reversed(self) -> Self {
        MatRef {
            ptr: self
                .ptr
                .wrapping_offset(offset(self.rows, 0, self.rs, self.cs) - self.rs),
            rs: -self.rs,
            ..self
        }
    }

    pub(crate) fn reversed(self) -> Self {
        self.rows_reversed().t().rows_reversed().t()
    }

    pub(crate) fn to_mat(self) -> Mat<T> {
        Mat::from_fn(self.rows, self.cols, |i, j| self.get(i, j))
    }

    #[inline]
    fn raw(self) -> (*const T, isize, isize) {
        (self.ptr, self.cs, self.rs)
    }
}

impl<'a, T: Scalar> MatMut<'a, T> {
    /// Views `data` as a mutable `rows x cols` column-major matrix.
    ///
    /// Panics if `data.len() != rows * cols`.
    pub fn from_col_major(data: &'a mut [T], rows: usize, cols: usize) -> Self {
        assert_eq!(
            data.len(),
            rows * cols,
            "a column-major matrix of rows * cols entries"
        );
        MatMut {
            ptr: data.as_mut_ptr(),
            rows,
            cols,
            rs: 1,
            cs: rows as isize,
            life: PhantomData,
        }
    }

    /// Views `data` as a mutable `rows x cols` row-major matrix.
    ///
    /// Panics if `data.len() != rows * cols`.
    pub fn from_row_major(data: &'a mut [T], rows: usize, cols: usize) -> Self {
        Self::from_col_major(data, cols, rows).t()
    }

    /// Returns the number of rows in the view.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns in the view.
    pub fn cols(&self) -> usize {
        self.cols
    }

    pub(crate) fn rb(&self) -> MatRef<'_, T> {
        MatRef {
            ptr: self.ptr.cast_const(),
            rows: self.rows,
            cols: self.cols,
            rs: self.rs,
            cs: self.cs,
            life: PhantomData,
        }
    }

    pub(crate) fn rb_mut(&mut self) -> MatMut<'_, T> {
        MatMut {
            ptr: self.ptr,
            rows: self.rows,
            cols: self.cols,
            rs: self.rs,
            cs: self.cs,
            life: PhantomData,
        }
    }

    fn shared(self) -> MatRef<'a, T> {
        MatRef {
            ptr: self.ptr.cast_const(),
            rows: self.rows,
            cols: self.cols,
            rs: self.rs,
            cs: self.cs,
            life: PhantomData,
        }
    }

    fn unique(view: MatRef<'a, T>) -> Self {
        MatMut {
            ptr: view.ptr.cast_mut(),
            rows: view.rows,
            cols: view.cols,
            rs: view.rs,
            cs: view.cs,
            life: PhantomData,
        }
    }

    /// Returns the unconjugated transpose of the mutable view without copying.
    pub fn t(self) -> Self {
        Self::unique(self.shared().t())
    }

    /// Returns the mutable `nr x nc` submatrix starting at row `r0` and column `c0`.
    ///
    /// Panics if `r0 + nr > self.rows()` or `c0 + nc > self.cols()`.
    pub fn sub(self, r0: usize, nr: usize, c0: usize, nc: usize) -> Self {
        Self::unique(self.shared().sub(r0, nr, c0, nc))
    }

    pub(crate) fn split_rows(self, at: usize) -> (Self, Self) {
        let (above, below) = self.shared().split_rows(at);
        (Self::unique(above), Self::unique(below))
    }

    pub(crate) fn split_cols(self, at: usize) -> (Self, Self) {
        let (left, right) = self.t().split_rows(at);
        (left.t(), right.t())
    }

    pub(crate) fn rows_reversed(self) -> Self {
        Self::unique(self.shared().rows_reversed())
    }

    pub(crate) fn col_mut(&mut self, j: usize) -> Option<&mut [T]> {
        let len = self.rb().col(j)?.len();
        // SAFETY: `self.rb().col(j)` verified `j < self.cols` and `self.rs == 1`,
        // and `self` holds unique access to the underlying buffer.
        Some(unsafe {
            std::slice::from_raw_parts_mut(self.ptr.offset(offset(0, j, self.rs, self.cs)), len)
        })
    }

    #[inline]
    pub(crate) fn get(&self, i: usize, j: usize) -> T {
        self.rb().get(i, j)
    }

    #[inline]
    pub(crate) fn set(&mut self, i: usize, j: usize, v: T) {
        assert!(
            i < self.rows && j < self.cols,
            "entry ({i}, {j}) of {} x {}",
            self.rows,
            self.cols
        );
        // SAFETY: the entry is inside the view, which holds it uniquely.
        unsafe { *self.ptr.offset(offset(i, j, self.rs, self.cs)) = v }
    }

    pub(crate) fn fill(&mut self, v: T) {
        for j in 0..self.cols {
            for i in 0..self.rows {
                self.set(i, j, v);
            }
        }
    }
}

pub(crate) struct DisjointMat<'a, T>(MatMut<'a, T>);

// SAFETY: Callers of `sub_mut` uphold disjoint `(row, col)` ranges across threads.
unsafe impl<T: Send> Sync for DisjointMat<'_, T> {}
unsafe impl<T: Send> Send for DisjointMat<'_, T> {}

impl<'a, T> DisjointMat<'a, T> {
    pub(crate) fn new(mat: MatMut<'a, T>) -> Self {
        DisjointMat(mat)
    }

    pub(crate) unsafe fn sub_mut(
        &self,
        r0: usize,
        nr: usize,
        c0: usize,
        nc: usize,
    ) -> MatMut<'_, T> {
        let m = &self.0;
        assert!(
            r0 + nr <= m.rows && c0 + nc <= m.cols,
            "rows {r0}..{} and columns {c0}..{} of {} x {}",
            r0 + nr,
            c0 + nc,
            m.rows,
            m.cols
        );
        MatMut {
            ptr: m.ptr.wrapping_offset(offset(r0, c0, m.rs, m.cs)),
            rows: nr,
            cols: nc,
            rs: m.rs,
            cs: m.cs,
            life: PhantomData,
        }
    }
}

pub(crate) fn from_row_major<T: Scalar>(a: &[T], rows: usize, cols: usize) -> Mat<T> {
    MatRef::from_col_major(a, cols, rows).t().to_mat()
}

pub(crate) fn to_row_major<T: Scalar>(a: &Mat<T>) -> Vec<T> {
    a.as_ref().t().to_mat().col_major().to_vec()
}

pub(crate) fn norm<T: Scalar>(x: &[T]) -> f64 {
    crate::numeric::simd::norm2(x)
}

pub(crate) fn add<T: Scalar>(mut dst: MatMut<'_, T>, scale: T, src: MatRef<'_, T>) {
    assert!(
        src.rows == dst.rows && src.cols == dst.cols,
        "a sum of {} x {} and {} x {}",
        dst.rows,
        dst.cols,
        src.rows,
        src.cols
    );
    for j in 0..src.cols {
        for i in 0..src.rows {
            dst.set(i, j, dst.get(i, j) + scale * src.get(i, j));
        }
    }
}

/// Computes `dst <- dst + beta * a * b` when `keep` is true, or `dst <- beta * a * b`
/// when `keep` is false, on the calling thread through the shared pure-Rust GEMM backend.
///
/// Panics if the matrix dimensions are incompatible.
///
/// ```
/// use rslab::dense::{gemm, MatMut, MatRef};
/// let a = [1.0, 2.0, 3.0, 4.0];
/// let b = [5.0, 6.0];
/// let mut c = [0.0; 2];
/// gemm(
///     MatMut::from_col_major(&mut c, 2, 1),
///     false,
///     MatRef::from_row_major(&a, 2, 2),
///     MatRef::from_col_major(&b, 2, 1),
///     1.0,
/// );
/// assert_eq!(c, [17.0, 39.0]);
/// ```
pub fn gemm<T: Scalar>(
    dst: MatMut<'_, T>,
    keep: bool,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    beta: T,
) {
    product(dst, keep, (a, false), (b, false), beta)
}

/// Computes `dst <- dst + beta * conj(a) * b` when `keep` is true, or
/// `dst <- beta * conj(a) * b` when `keep` is false, on the calling thread.
///
/// Panics if the matrix dimensions are incompatible.
pub fn gemm_conj<T: Scalar>(
    dst: MatMut<'_, T>,
    keep: bool,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    beta: T,
) {
    product(dst, keep, (a, true), (b, false), beta)
}

fn assert_product_dims<T>(a: MatRef<'_, T>, b: MatRef<'_, T>, dst: &MatMut<'_, T>) {
    assert!(
        a.rows == dst.rows && b.cols == dst.cols && a.cols == b.rows,
        "a product of {} x {} and {} x {} into {} x {}",
        a.rows,
        a.cols,
        b.rows,
        b.cols,
        dst.rows,
        dst.cols
    );
}

pub(crate) fn product<T: Scalar>(
    mut dst: MatMut<'_, T>,
    keep: bool,
    (a, conj_a): (MatRef<'_, T>, bool),
    (b, conj_b): (MatRef<'_, T>, bool),
    beta: T,
) {
    assert_product_dims(a, b, &dst);
    if dst.rows == 0 || dst.cols == 0 {
        return;
    }
    if a.cols == 0 {
        if !keep {
            dst.fill(T::zero());
        }
        return;
    }
    // SAFETY: the views describe valid matrices of these sizes and strides;
    // `dst` holds its entries uniquely, so neither factor overlaps it.
    unsafe {
        gemm_raw(
            dst.rows,
            dst.cols,
            a.cols,
            dst.ptr,
            dst.cs,
            dst.rs,
            keep,
            a.ptr,
            a.cs,
            a.rs,
            b.ptr,
            b.cs,
            b.rs,
            T::one(),
            beta,
            false,
            conj_a,
            conj_b,
            false,
        )
    }
}

#[derive(Clone, Copy)]
struct MutPtr<T>(*mut T);

// SAFETY: `product_tiled_rows` partitions `dst` into disjoint row tiles so no
// two workers access the same entry.
unsafe impl<T: Send> Send for MutPtr<T> {}
unsafe impl<T: Sync> Sync for MutPtr<T> {}

impl<T> MutPtr<T> {
    #[inline]
    fn get(self) -> *mut T {
        self.0
    }
}

pub(crate) fn product_tiled_rows<T: Scalar>(
    dst: MatMut<'_, T>,
    keep: bool,
    (a, conj_a): (MatRef<'_, T>, bool),
    (b, conj_b): (MatRef<'_, T>, bool),
    beta: T,
) {
    product_tiled_rows_gated(dst, keep, (a, conj_a), (b, conj_b), beta, FORK_MIN_FLOPS);
}

fn product_tiled_rows_gated<T: Scalar>(
    dst: MatMut<'_, T>,
    keep: bool,
    (a, conj_a): (MatRef<'_, T>, bool),
    (b, conj_b): (MatRef<'_, T>, bool),
    beta: T,
    min_flops: usize,
) {
    assert_product_dims(a, b, &dst);
    let (m, n, k) = (dst.rows, dst.cols, a.cols);
    if m < 2 * TRSM_ROWS || n == 0 || k == 0 || m.saturating_mul(n).saturating_mul(k) < min_flops {
        product(dst, keep, (a, conj_a), (b, conj_b), beta);
        return;
    }
    let n_tiles = m.div_ceil(TRSM_ROWS);
    let work = gemm_work::<T>((m as f64) * (n as f64) * (k as f64));
    let dst_ptr = MutPtr(dst.ptr);
    let (dst_rs, dst_cs) = (dst.rs, dst.cs);
    rspool::ranges(n_tiles, work, |r| {
        for tile in r {
            let r0 = tile * TRSM_ROWS;
            let rm = (m - r0).min(TRSM_ROWS);
            let (a_ptr, a_cs, a_rs) = a.sub(r0, rm, 0, k).raw();
            let (b_ptr, b_cs, b_rs) = b.raw();
            // SAFETY: each fixed tile owns rows `r0..r0 + rm` of `dst`, which
            // are disjoint across tiles; `a` and `b` are read-only and do not
            // overlap `dst`.
            unsafe {
                gemm_raw(
                    rm,
                    n,
                    k,
                    dst_ptr.get().wrapping_offset(r0 as isize * dst_rs),
                    dst_cs,
                    dst_rs,
                    keep,
                    a_ptr,
                    a_cs,
                    a_rs,
                    b_ptr,
                    b_cs,
                    b_rs,
                    T::one(),
                    beta,
                    false,
                    conj_a,
                    conj_b,
                    false,
                );
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::dense::tests::{distance, frobenius, random, Sample};
    use crate::parallel::FreeTestPool;
    use crate::rng::Rng;
    use crate::test_constants::LAPACK_THRESHOLD;
    use num_complex::Complex;

    fn check_product_tiled_rows<T: Sample>() {
        let mut rng = Rng::new(19);
        let (m, n, k) = (600, 48, 48);
        let a: Mat<T> = random(m, k, &mut rng);
        let bt: Mat<T> = random(n, k, &mut rng);
        let before: Mat<T> = random(m, n, &mut rng);
        let beta = T::sample(&mut rng);

        for &(keep, conj_b) in &[(false, false), (true, true)] {
            let mut reference = before.clone();
            product(
                reference.as_mut(),
                keep,
                (a.as_ref(), false),
                (bt.as_ref().t(), conj_b),
                beta,
            );

            let run = |threads: usize| -> (Mat<T>, usize) {
                let pool = Arc::new(FreeTestPool::new(threads));
                let mut out = before.clone();
                rspool::install(pool.clone(), || {
                    product_tiled_rows_gated(
                        out.as_mut(),
                        keep,
                        (a.as_ref(), false),
                        (bt.as_ref().t(), conj_b),
                        beta,
                        0,
                    );
                });
                (out, pool.widest())
            };

            let (one, _) = run(1);
            let bound = LAPACK_THRESHOLD
                * (k as f64)
                * T::UNIT_ROUNDOFF
                * (frobenius(&a) * frobenius(&bt) * beta.magnitude().max(1.0) + frobenius(&before));
            assert!(distance(&one, &reference) <= bound);

            for threads in [2, 4, 7] {
                let (got, widest) = run(threads);
                assert_eq!(got, one, "threads={threads}, keep={keep}, conj_b={conj_b}");
                if threads == 4 {
                    assert!(widest > 1, "expected parallel tile dispatch on 4 threads");
                }
            }

            let run_row_major = |threads: usize| -> Vec<T> {
                let pool = Arc::new(FreeTestPool::new(threads));
                let mut buf = to_row_major(&before);
                rspool::install(pool, || {
                    product_tiled_rows_gated(
                        MatMut::from_row_major(&mut buf, m, n),
                        keep,
                        (a.as_ref(), false),
                        (bt.as_ref().t(), conj_b),
                        beta,
                        0,
                    );
                });
                buf
            };
            let rm1 = run_row_major(1);
            assert_eq!(run_row_major(4), rm1);
            assert!(distance(&from_row_major(&rm1, m, n), &reference) <= bound);
        }
    }

    #[test]
    fn product_tiled_rows_is_bit_identical_across_threads() {
        check_product_tiled_rows::<f64>();
        check_product_tiled_rows::<Complex<f64>>();
    }
}
