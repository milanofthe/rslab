//! Dense matrices for the kernels that work on general blocks: an owned
//! column-major matrix ([`Mat`]) and strided views of one ([`MatRef`],
//! [`MatMut`]), with the product of views through the one GEMM entry:
//! [`gemm`] is `dst <- dst + beta a b`, or `dst <- beta a b` unless `keep`,
//! on the calling thread.
//!
//! A view addresses entry `(i, j)` at `i * rs + j * cs` from its first
//! entry, so its transpose [`MatRef::t`] swaps the strides without a copy
//! (and without conjugation), and the rows before and from a row are two
//! views again ([`MatRef::split_rows`]). The two halves of a
//! [`MatMut::split_rows`] hold disjoint entries, so both may be written.
//! <https://github.com/milanofthe/rslab/issues/311>

use std::marker::PhantomData;
use std::ops::{Index, IndexMut};

use crate::dense::gemm_backend::{gemm as gemm_raw, GemmMode};
use crate::numeric::settings::KernelSettings;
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

pub(crate) struct MatRef<'a, T> {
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

pub(crate) struct MatMut<'a, T> {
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
    pub(crate) fn from_col_major(data: &'a [T], rows: usize, cols: usize) -> Self {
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

    pub(crate) fn rows(self) -> usize {
        self.rows
    }

    pub(crate) fn cols(self) -> usize {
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

    pub(crate) fn t(self) -> Self {
        MatRef {
            rows: self.cols,
            cols: self.rows,
            rs: self.cs,
            cs: self.rs,
            ..self
        }
    }

    pub(crate) fn split_rows(self, at: usize) -> (Self, Self) {
        assert!(at <= self.rows, "a split at row {at} of {}", self.rows);
        let below = MatRef {
            ptr: self.ptr.wrapping_offset(offset(at, 0, self.rs, self.cs)),
            rows: self.rows - at,
            ..self
        };
        (MatRef { rows: at, ..self }, below)
    }

    pub(crate) fn to_mat(self) -> Mat<T> {
        Mat::from_fn(self.rows, self.cols, |i, j| self.get(i, j))
    }
}

impl<'a, T: Scalar> MatMut<'a, T> {
    pub(crate) fn from_col_major(data: &'a mut [T], rows: usize, cols: usize) -> Self {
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

    pub(crate) fn split_rows(self, at: usize) -> (Self, Self) {
        let shared = MatRef {
            ptr: self.ptr.cast_const(),
            rows: self.rows,
            cols: self.cols,
            rs: self.rs,
            cs: self.cs,
            life: PhantomData::<&'a [T]>,
        };
        let unique = |half: MatRef<'a, T>| MatMut {
            ptr: half.ptr.cast_mut(),
            rows: half.rows,
            cols: half.cols,
            rs: half.rs,
            cs: half.cs,
            life: PhantomData,
        };
        let (above, below) = shared.split_rows(at);
        (unique(above), unique(below))
    }

    pub(crate) fn fill(&mut self, v: T) {
        for j in 0..self.cols {
            for i in 0..self.rows {
                // SAFETY: the entry is inside the view, which holds it uniquely.
                unsafe { *self.ptr.offset(offset(i, j, self.rs, self.cs)) = v }
            }
        }
    }
}

pub(crate) fn gemm<T: Scalar>(
    mut dst: MatMut<'_, T>,
    keep: bool,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    beta: T,
) {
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
    if dst.rows == 0 || dst.cols == 0 {
        return;
    }
    if a.cols == 0 {
        if !keep {
            dst.fill(T::zero());
        }
        return;
    }
    let mode = GemmMode::new(gemm::Parallelism::None, &KernelSettings::default());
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
            false,
            false,
            mode,
        )
    }
}
