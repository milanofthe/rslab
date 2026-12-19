//! Dense LU factorization with partial pivoting, `P A = L U`, and triangular
//! solves for `A X = B` and `A^T X = B`.
//!
//! Two interfaces share the same column-major packed factorization core:
//!
//! - [`DenseLu`], [`solve_dense_into`], [`solve_dense_many_into`] and
//!   [`crate::dense::solve_batch_into`]: public, caller-owned storage with
//!   sizes known up front, zero heap allocations between calls, no parallel
//!   sections and no calls into `rspool`, returning [`RslabError`] on zero or
//!   non-finite pivots.
//! - Crate-private `Lu<T>`: owned storage supporting a pivot floor and
//!   raising (`factor_raising`) and individual factor sweeps for hierarchical
//!   matrices (`hmatrix`) and projected eigenproblems (`dense::eig`).
//!
//! `L` is unit lower triangular and shares the column-major `n x n` storage of
//! `U`. Row `k` was exchanged with row `pivots[k]` at step `k`. For `f64`,
//! orders up to [`DENSE_LU_BLOCK`] run fixed-size SIMD kernels, orders up to
//! [`DENSE_LU_UNBLOCKED_MAX`] run unblocked column-major SIMD FMA elimination,
//! and larger orders (as well as other scalar types) split recursively into
//! serial GEMM products.
//! <https://github.com/milanofthe/rslab/issues/311>
//! <https://github.com/milanofthe/rslab/issues/418>

use std::any::TypeId;
use std::marker::PhantomData;

use pulp::{Arch, Simd, WithSimd};

use crate::constants::{DENSE_LU_BLOCK, DENSE_LU_UNBLOCKED_MAX, DENSE_TRI_DIRECT_COLS};
use crate::dense::gemm_backend::gemm as gemm_raw;
use crate::dense::mat::{Mat, MatMut, MatRef};
use crate::error::RslabError;
use crate::scalar::Scalar;

pub(crate) fn check_len(got: usize, expected: usize) -> Result<(), RslabError> {
    if got == expected {
        Ok(())
    } else {
        Err(RslabError::DimensionMismatch { expected, got })
    }
}

pub(crate) fn check_min_len(got: usize, expected: usize) -> Result<(), RslabError> {
    if got >= expected {
        Ok(())
    } else {
        Err(RslabError::DimensionMismatch { expected, got })
    }
}

enum PivotSlots<'a> {
    Usize(&'a mut [usize]),
    F64(&'a mut [f64]),
}

impl PivotSlots<'_> {
    #[inline]
    fn view(&self) -> PivotView<'_> {
        match self {
            PivotSlots::Usize(s) => PivotView::Usize(s),
            PivotSlots::F64(s) => PivotView::F64(s),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.view().len()
    }

    #[inline]
    fn get(&self, k: usize) -> usize {
        self.view().get(k)
    }

    #[inline]
    fn set(&mut self, k: usize, v: usize) {
        match self {
            PivotSlots::Usize(s) => s[k] = v,
            PivotSlots::F64(s) => s[k] = v as f64,
        }
    }

    #[inline]
    fn split_at_mut(&mut self, mid: usize) -> (PivotSlots<'_>, PivotSlots<'_>) {
        match self {
            PivotSlots::Usize(s) => {
                let (a, b) = s.split_at_mut(mid);
                (PivotSlots::Usize(a), PivotSlots::Usize(b))
            }
            PivotSlots::F64(s) => {
                let (a, b) = s.split_at_mut(mid);
                (PivotSlots::F64(a), PivotSlots::F64(b))
            }
        }
    }

    #[inline]
    fn add_offset(&mut self, offset: usize) {
        for k in 0..self.len() {
            let v = self.get(k) + offset;
            self.set(k, v);
        }
    }
}

enum PivotView<'a> {
    Usize(&'a [usize]),
    F64(&'a [f64]),
}

impl PivotView<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            PivotView::Usize(s) => s.len(),
            PivotView::F64(s) => s.len(),
        }
    }

    #[inline]
    fn get(&self, k: usize) -> usize {
        match self {
            PivotView::Usize(s) => s[k],
            PivotView::F64(s) => s[k] as usize,
        }
    }
}

struct Small {
    floor: f64,
    raise: bool,
    raised: usize,
}

impl Small {
    fn exact() -> Self {
        Self {
            floor: 0.0,
            raise: false,
            raised: 0,
        }
    }

    #[inline]
    fn is_exact(&self) -> bool {
        self.floor == 0.0 && !self.raise
    }

    fn pivot<T: Scalar>(&mut self, diagonal: T) -> Option<T> {
        let magnitude = diagonal.magnitude();
        if !diagonal.is_finite() {
            return None;
        }
        if magnitude > self.floor {
            return Some(diagonal);
        }
        if !self.raise || self.floor == 0.0 {
            return None;
        }
        self.raised += 1;
        Some(if magnitude > 0.0 {
            diagonal * T::from_real(self.floor / magnitude)
        } else {
            T::from_real(self.floor)
        })
    }
}

struct Strided<P> {
    ptr: P,
    rows: usize,
    cols: usize,
    rs: isize,
    cs: isize,
}

impl<P: Copy> Clone for Strided<P> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<P: Copy> Copy for Strided<P> {}

impl<P> Strided<P> {
    #[inline]
    fn rebind<Q>(self, ptr: Q) -> Strided<Q> {
        Strided {
            ptr,
            rows: self.rows,
            cols: self.cols,
            rs: self.rs,
            cs: self.cs,
        }
    }
}

struct StridedRef<'a, T> {
    raw: Strided<*const T>,
    _life: PhantomData<&'a [T]>,
}

impl<T> Clone for StridedRef<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for StridedRef<'_, T> {}

impl<'a, T: Copy> StridedRef<'a, T> {
    fn from_col_major(data: &'a [T], rows: usize, cols: usize) -> Self {
        debug_assert!(data.len() >= rows * cols);
        Self {
            raw: Strided {
                ptr: data.as_ptr(),
                rows,
                cols,
                rs: 1,
                cs: rows as isize,
            },
            _life: PhantomData,
        }
    }

    #[inline]
    fn get(self, i: usize, j: usize) -> T {
        debug_assert!(i < self.raw.rows && j < self.raw.cols);
        // SAFETY: `(i, j)` lies inside the borrowed view.
        unsafe {
            *self
                .raw
                .ptr
                .offset(i as isize * self.raw.rs + j as isize * self.raw.cs)
        }
    }

    fn t(self) -> Self {
        Self {
            raw: Strided {
                rows: self.raw.cols,
                cols: self.raw.rows,
                rs: self.raw.cs,
                cs: self.raw.rs,
                ..self.raw
            },
            _life: PhantomData,
        }
    }

    fn sub(self, r0: usize, nr: usize, c0: usize, nc: usize) -> Self {
        debug_assert!(r0 + nr <= self.raw.rows && c0 + nc <= self.raw.cols);
        Self {
            raw: Strided {
                ptr: self
                    .raw
                    .ptr
                    .wrapping_offset(r0 as isize * self.raw.rs + c0 as isize * self.raw.cs),
                rows: nr,
                cols: nc,
                ..self.raw
            },
            _life: PhantomData,
        }
    }

    fn rows_reversed(self) -> Self {
        Self {
            raw: Strided {
                ptr: self
                    .raw
                    .ptr
                    .wrapping_offset(self.raw.rows as isize * self.raw.rs - self.raw.rs),
                rs: -self.raw.rs,
                ..self.raw
            },
            _life: PhantomData,
        }
    }

    fn reversed(self) -> Self {
        self.rows_reversed().t().rows_reversed().t()
    }
}

struct StridedMut<'a, T> {
    raw: Strided<*mut T>,
    _life: PhantomData<&'a mut [T]>,
}

impl<'a, T: Copy> StridedMut<'a, T> {
    fn from_col_major(data: &'a mut [T], rows: usize, cols: usize) -> Self {
        debug_assert!(data.len() >= rows * cols);
        Self {
            raw: Strided {
                ptr: data.as_mut_ptr(),
                rows,
                cols,
                rs: 1,
                cs: rows as isize,
            },
            _life: PhantomData,
        }
    }

    fn rb(&self) -> StridedRef<'_, T> {
        StridedRef {
            raw: self.raw.rebind(self.raw.ptr.cast_const()),
            _life: PhantomData,
        }
    }

    fn rb_mut(&mut self) -> StridedMut<'_, T> {
        StridedMut {
            raw: self.raw,
            _life: PhantomData,
        }
    }

    fn shared(self) -> StridedRef<'a, T> {
        StridedRef {
            raw: self.raw.rebind(self.raw.ptr.cast_const()),
            _life: PhantomData,
        }
    }

    fn unique(v: StridedRef<'a, T>) -> Self {
        Self {
            raw: v.raw.rebind(v.raw.ptr.cast_mut()),
            _life: PhantomData,
        }
    }

    #[inline]
    fn get(&self, i: usize, j: usize) -> T {
        self.rb().get(i, j)
    }

    #[inline]
    fn set(&mut self, i: usize, j: usize, v: T) {
        debug_assert!(i < self.raw.rows && j < self.raw.cols);
        // SAFETY: `(i, j)` lies inside the uniquely borrowed view.
        unsafe {
            *self
                .raw
                .ptr
                .offset(i as isize * self.raw.rs + j as isize * self.raw.cs) = v
        }
    }

    fn split_rows(self, at: usize) -> (Self, Self) {
        let s = self.shared();
        (
            Self::unique(s.sub(0, at, 0, s.raw.cols)),
            Self::unique(s.sub(at, s.raw.rows - at, 0, s.raw.cols)),
        )
    }

    fn split_cols(self, at: usize) -> (Self, Self) {
        let s = self.shared();
        (
            Self::unique(s.sub(0, s.raw.rows, 0, at)),
            Self::unique(s.sub(0, s.raw.rows, at, s.raw.cols - at)),
        )
    }

    fn rows_reversed(self) -> Self {
        Self::unique(self.shared().rows_reversed())
    }
}

fn gemm_serial<T: Scalar>(
    dst: StridedMut<'_, T>,
    a: StridedRef<'_, T>,
    b: StridedRef<'_, T>,
    beta: T,
) {
    if dst.raw.rows == 0 || dst.raw.cols == 0 || a.raw.cols == 0 {
        return;
    }
    // SAFETY: views describe valid disjoint matrices; `Parallelism::None`
    // runs strictly on the calling thread.
    unsafe {
        gemm_raw(
            dst.raw.rows,
            dst.raw.cols,
            a.raw.cols,
            dst.raw.ptr,
            dst.raw.cs,
            dst.raw.rs,
            true,
            a.raw.ptr,
            a.raw.cs,
            a.raw.rs,
            b.raw.ptr,
            b.raw.cs,
            b.raw.rs,
            T::one(),
            beta,
            false,
            false,
            false,
            gemm::Parallelism::None,
        );
    }
}

trait TriRef<T: Scalar>: Copy {
    fn tri_rows(self) -> usize;
    fn tri_get(self, i: usize, j: usize) -> T;
    fn tri_sub(self, r0: usize, nr: usize, c0: usize, nc: usize) -> Self;
    fn tri_reversed(self) -> Self;
}

trait TriMut<T: Scalar> {
    type Ref<'a>: TriRef<T>
    where
        Self: 'a;
    fn tri_cols(&self) -> usize;
    fn tri_get(&self, i: usize, j: usize) -> T;
    fn tri_set(&mut self, i: usize, j: usize, v: T);
    fn tri_rows_reversed(self) -> Self;
    fn tri_gemm_sub_rows(
        &mut self,
        dst_r0: usize,
        dst_nr: usize,
        a: Self::Ref<'_>,
        src_r0: usize,
        src_nr: usize,
    );
}

fn split_and_gemm<R, M>(
    view: M,
    dst_r0: usize,
    dst_nr: usize,
    a: R,
    split: impl Fn(M, usize) -> (M, M),
    gemm: impl FnOnce(M, R, &M),
) {
    let (top, bot) = split(view, dst_r0);
    let (dst, _) = split(bot, dst_nr);
    gemm(dst, a, &top);
}

impl<T: Scalar> TriRef<T> for StridedRef<'_, T> {
    fn tri_rows(self) -> usize {
        self.raw.rows
    }
    #[inline]
    fn tri_get(self, i: usize, j: usize) -> T {
        self.get(i, j)
    }
    fn tri_sub(self, r0: usize, nr: usize, c0: usize, nc: usize) -> Self {
        self.sub(r0, nr, c0, nc)
    }
    fn tri_reversed(self) -> Self {
        self.reversed()
    }
}

impl<'s, T: Scalar> TriMut<T> for StridedMut<'s, T> {
    type Ref<'a>
        = StridedRef<'a, T>
    where
        Self: 'a;
    fn tri_cols(&self) -> usize {
        self.raw.cols
    }
    #[inline]
    fn tri_get(&self, i: usize, j: usize) -> T {
        self.get(i, j)
    }
    #[inline]
    fn tri_set(&mut self, i: usize, j: usize, v: T) {
        self.set(i, j, v)
    }
    fn tri_rows_reversed(self) -> Self {
        self.rows_reversed()
    }
    fn tri_gemm_sub_rows(
        &mut self,
        dst_r0: usize,
        dst_nr: usize,
        a: StridedRef<'_, T>,
        src_r0: usize,
        src_nr: usize,
    ) {
        let cols = self.raw.cols;
        split_and_gemm(
            self.rb_mut(),
            dst_r0,
            dst_nr,
            a,
            StridedMut::split_rows,
            |dst, lhs, top| gemm_serial(dst, lhs, top.rb().sub(src_r0, src_nr, 0, cols), -T::one()),
        );
    }
}

impl<T: Scalar> TriRef<T> for MatRef<'_, T> {
    fn tri_rows(self) -> usize {
        self.rows()
    }
    #[inline]
    fn tri_get(self, i: usize, j: usize) -> T {
        self.get(i, j)
    }
    fn tri_sub(self, r0: usize, nr: usize, c0: usize, nc: usize) -> Self {
        self.sub(r0, nr, c0, nc)
    }
    fn tri_reversed(self) -> Self {
        self.reversed()
    }
}

impl<'s, T: Scalar> TriMut<T> for MatMut<'s, T> {
    type Ref<'a>
        = MatRef<'a, T>
    where
        Self: 'a;
    fn tri_cols(&self) -> usize {
        self.cols()
    }
    #[inline]
    fn tri_get(&self, i: usize, j: usize) -> T {
        self.get(i, j)
    }
    #[inline]
    fn tri_set(&mut self, i: usize, j: usize, v: T) {
        self.set(i, j, v)
    }
    fn tri_rows_reversed(self) -> Self {
        self.rows_reversed()
    }
    fn tri_gemm_sub_rows(
        &mut self,
        dst_r0: usize,
        dst_nr: usize,
        a: MatRef<'_, T>,
        src_r0: usize,
        src_nr: usize,
    ) {
        let cols = self.cols();
        split_and_gemm(
            self.rb_mut(),
            dst_r0,
            dst_nr,
            a,
            MatMut::split_rows,
            |dst, lhs, top| {
                crate::dense::mat::gemm(
                    dst,
                    true,
                    lhs,
                    top.rb().sub(src_r0, src_nr, 0, cols),
                    -T::one(),
                );
            },
        );
    }
}

fn lower_tri<T: Scalar, X: TriMut<T>>(l: X::Ref<'_>, unit: bool, mut x: X) {
    lower_tri_range(l, unit, &mut x, 0, l.tri_rows());
}

fn lower_tri_range<T: Scalar, X: TriMut<T>>(
    l: X::Ref<'_>,
    unit: bool,
    x: &mut X,
    r0: usize,
    nr: usize,
) {
    if nr <= DENSE_LU_BLOCK {
        let mut column = [T::zero(); DENSE_LU_BLOCK];
        let column = &mut column[..nr];
        for c in 0..x.tri_cols() {
            for (i, entry) in column.iter_mut().enumerate() {
                *entry = x.tri_get(r0 + i, c);
            }
            for k in 0..nr {
                let value = if unit {
                    column[k]
                } else {
                    column[k] / l.tri_get(r0 + k, r0 + k)
                };
                x.tri_set(r0 + k, c, value);
                for (i, entry) in column.iter_mut().enumerate().skip(k + 1) {
                    *entry = *entry - l.tri_get(r0 + i, r0 + k) * value;
                }
            }
        }
        return;
    }
    let first = nr / 2;
    lower_tri_range(l, unit, x, r0, first);
    x.tri_gemm_sub_rows(
        r0 + first,
        nr - first,
        l.tri_sub(r0 + first, nr - first, r0, first),
        r0,
        first,
    );
    lower_tri_range(l, unit, x, r0 + first, nr - first);
}

fn upper_tri<T: Scalar, X: TriMut<T>>(u: X::Ref<'_>, unit: bool, x: X) {
    lower_tri(u.tri_reversed(), unit, x.tri_rows_reversed());
}

fn exchange_tri<T: Scalar, X: TriMut<T>>(x: &mut X, i: usize, j: usize) {
    if i != j {
        for c in 0..x.tri_cols() {
            let (a, b) = (x.tri_get(i, c), x.tri_get(j, c));
            x.tri_set(i, c, b);
            x.tri_set(j, c, a);
        }
    }
}

fn swap_rows_tri<T: Scalar, X: TriMut<T>>(mut x: X, pivots: &PivotView<'_>, backwards: bool) {
    if backwards {
        for k in (0..pivots.len()).rev() {
            exchange_tri(&mut x, k, pivots.get(k));
        }
    } else {
        for k in 0..pivots.len() {
            exchange_tri(&mut x, k, pivots.get(k));
        }
    }
}

fn swap_rows_slots<T: Scalar>(mut x: StridedMut<'_, T>, pivots: &PivotSlots<'_>) {
    for k in 0..pivots.len() {
        exchange_tri(&mut x, k, pivots.get(k));
    }
}

#[inline(always)]
fn simd_axpy_f64<S: Simd>(simd: S, dst: &mut [f64], src: &[f64], alpha: f64) {
    let a = simd.splat_f64s(alpha);
    let (dst_v, dst_t) = S::as_mut_simd_f64s(dst);
    let (src_v, src_t) = S::as_simd_f64s(src);
    for (d, &s) in dst_v.iter_mut().zip(src_v.iter()) {
        *d = simd.mul_add_e_f64s(a, s, *d);
    }
    for (d, &s) in dst_t.iter_mut().zip(src_t.iter()) {
        *d = alpha.mul_add(s, *d);
    }
}

#[inline(always)]
fn simd_dot_f64<S: Simd>(simd: S, a: &[f64], b: &[f64]) -> f64 {
    let (av, at) = S::as_simd_f64s(a);
    let (bv, bt) = S::as_simd_f64s(b);
    let mut acc = simd.splat_f64s(0.0);
    for (&x, &y) in av.iter().zip(bv.iter()) {
        acc = simd.mul_add_e_f64s(x, y, acc);
    }
    let mut s = simd.reduce_sum_f64s(acc);
    for (&x, &y) in at.iter().zip(bt.iter()) {
        s = x.mul_add(y, s);
    }
    s
}

#[inline(always)]
fn simd_scale_f64<S: Simd>(simd: S, col: &mut [f64], factor: f64) {
    let f = simd.splat_f64s(factor);
    let (cv, ct) = S::as_mut_simd_f64s(col);
    for v in cv.iter_mut() {
        *v = simd.mul_f64s(*v, f);
    }
    for v in ct.iter_mut() {
        *v *= factor;
    }
}

#[inline(always)]
fn valid_pivot_f64(d: f64) -> bool {
    d != 0.0 && d.is_finite()
}

#[inline(always)]
fn factor_2x2_f64(packed: &mut [f64], pivots: &mut PivotSlots<'_>) -> Result<(), RslabError> {
    let (mut a00, mut a10, mut a01, mut a11) = (packed[0], packed[1], packed[2], packed[3]);
    let p0 = usize::from(a10.abs() > a00.abs());
    if p0 != 0 {
        std::mem::swap(&mut a00, &mut a10);
        std::mem::swap(&mut a01, &mut a11);
    }
    if !valid_pivot_f64(a00) {
        return Err(RslabError::NumericallyRankDeficient);
    }
    let l10 = a10 / a00;
    let u11 = a11 - l10 * a01;
    if !valid_pivot_f64(u11) {
        return Err(RslabError::NumericallyRankDeficient);
    }
    packed[0] = a00;
    packed[1] = l10;
    packed[2] = a01;
    packed[3] = u11;
    pivots.set(0, p0);
    pivots.set(1, 1);
    Ok(())
}

#[inline(always)]
fn solve_2x2_f64(
    packed: &[f64],
    pivots: &PivotView<'_>,
    x: &mut [f64],
    nrhs: usize,
    transpose: bool,
) {
    let (u00, l10, u01, u11) = (packed[0], packed[1], packed[2], packed[3]);
    let swap0 = pivots.get(0) != 0;
    for col in x.as_chunks_mut::<2>().0.iter_mut().take(nrhs) {
        if !transpose {
            if swap0 {
                col.swap(0, 1);
            }
            col[1] -= l10 * col[0];
            col[1] /= u11;
            col[0] = (col[0] - u01 * col[1]) / u00;
        } else {
            col[0] /= u00;
            col[1] = (col[1] - u01 * col[0]) / u11;
            col[0] -= l10 * col[1];
            if swap0 {
                col.swap(0, 1);
            }
        }
    }
}

#[inline(always)]
fn factor_fixed_simd<S: Simd, const N: usize>(
    simd: S,
    col: &mut [[f64; N]; N],
    mut pivots: Option<&mut [usize; N]>,
    mut rhs: Option<&mut [[f64; N]]>,
) -> Result<(), RslabError> {
    let keep_lower = pivots.is_some();
    for k in 0..N {
        let mut p = k;
        let mut best = col[k][k].abs();
        for (i, &entry) in col[k].iter().enumerate().skip(k + 1) {
            let v = entry.abs();
            if v > best {
                best = v;
                p = i;
            }
        }
        if let Some(pivs) = pivots.as_deref_mut() {
            pivs[k] = p;
        }
        if p != k {
            let start = if keep_lower { 0 } else { k };
            for c in col.iter_mut().skip(start) {
                c.swap(k, p);
            }
            if let Some(x_cols) = rhs.as_deref_mut() {
                for xc in x_cols.iter_mut() {
                    xc.swap(k, p);
                }
            }
        }
        let piv = col[k][k];
        if !valid_pivot_f64(piv) {
            return Err(RslabError::NumericallyRankDeficient);
        }
        let inv = 1.0 / piv;
        if N > S::F64_LANES && inv.is_finite() {
            simd_scale_f64(simd, &mut col[k][k + 1..N], inv);
        } else if inv.is_finite() {
            for v in &mut col[k][k + 1..N] {
                *v *= inv;
            }
        } else {
            for v in &mut col[k][k + 1..N] {
                *v /= piv;
            }
        }
        let (left, right) = col.split_at_mut(k + 1);
        let lk = &left[k][k + 1..N];
        if N > S::F64_LANES {
            for cj in right.iter_mut() {
                let u = cj[k];
                simd_axpy_f64(simd, &mut cj[k + 1..N], lk, -u);
            }
            if let Some(x_cols) = rhs.as_deref_mut() {
                for xc in x_cols.iter_mut() {
                    let u = xc[k];
                    simd_axpy_f64(simd, &mut xc[k + 1..N], lk, -u);
                }
            }
        } else {
            for cj in right.iter_mut() {
                let u = -cj[k];
                for (dst, &l) in cj[k + 1..N].iter_mut().zip(lk.iter()) {
                    *dst = l.mul_add(u, *dst);
                }
            }
            if let Some(x_cols) = rhs.as_deref_mut() {
                for xc in x_cols.iter_mut() {
                    let u = -xc[k];
                    for (dst, &l) in xc[k + 1..N].iter_mut().zip(lk.iter()) {
                        *dst = l.mul_add(u, *dst);
                    }
                }
            }
        }
    }
    Ok(())
}

#[inline(always)]
fn back_sub_fixed_simd<S: Simd, const N: usize>(simd: S, col: &[[f64; N]; N], xc: &mut [f64; N]) {
    if N > S::F64_LANES {
        for k in (0..N).rev() {
            let xk = xc[k] / col[k][k];
            xc[k] = xk;
            simd_axpy_f64(simd, &mut xc[..k], &col[k][..k], -xk);
        }
    } else {
        for k in (0..N).rev() {
            let xk = xc[k] / col[k][k];
            xc[k] = xk;
            let neg = -xk;
            for i in 0..k {
                xc[i] = col[k][i].mul_add(neg, xc[i]);
            }
        }
    }
}

#[inline(always)]
fn solve_fixed_simd<S: Simd, const N: usize>(
    simd: S,
    col: &[[f64; N]; N],
    pivots: &[usize; N],
    x: &mut [f64],
    nrhs: usize,
    transpose: bool,
) {
    for xc in x.as_chunks_mut::<N>().0.iter_mut().take(nrhs) {
        if !transpose {
            for (k, &p) in pivots.iter().enumerate() {
                if p != k {
                    xc.swap(k, p);
                }
            }
            if N > S::F64_LANES {
                for k in 0..N {
                    let xk = xc[k];
                    simd_axpy_f64(simd, &mut xc[k + 1..N], &col[k][k + 1..N], -xk);
                }
            } else {
                for k in 0..N {
                    let xk = -xc[k];
                    for i in k + 1..N {
                        xc[i] = col[k][i].mul_add(xk, xc[i]);
                    }
                }
            }
            back_sub_fixed_simd::<S, N>(simd, col, xc);
        } else {
            for k in 0..N {
                let s = xc[k] - simd_dot_f64(simd, &col[k][..k], &xc[..k]);
                xc[k] = s / col[k][k];
            }
            for k in (0..N).rev() {
                xc[k] -= simd_dot_f64(simd, &col[k][k + 1..N], &xc[k + 1..N]);
            }
            for (k, &p) in pivots.iter().enumerate().rev() {
                if p != k {
                    xc.swap(k, p);
                }
            }
        }
    }
}

struct FactorFixed<'a, 'b, const N: usize> {
    packed: &'a mut [f64],
    pivots: &'b mut [usize],
}

impl<const N: usize> WithSimd for FactorFixed<'_, '_, N> {
    type Output = Result<(), RslabError>;
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        debug_assert!(self.packed.len() >= N * N && self.pivots.len() >= N);
        // SAFETY: `packed` has at least `N * N` elements and `pivots` at least `N`.
        let (col, piv) = unsafe {
            (
                &mut *(self.packed.as_mut_ptr().cast::<[[f64; N]; N]>()),
                &mut *(self.pivots.as_mut_ptr().cast::<[usize; N]>()),
            )
        };
        factor_fixed_simd::<S, N>(simd, col, Some(piv), None)
    }
}

struct SolveArgs<'a, 'b, 'c> {
    packed: &'a [f64],
    pivots: &'b [usize],
    x: &'c mut [f64],
    nrhs: usize,
    transpose: bool,
}

struct SolveFixed<'a, 'b, 'c, const N: usize>(SolveArgs<'a, 'b, 'c>);

impl<const N: usize> WithSimd for SolveFixed<'_, '_, '_, N> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let a = self.0;
        debug_assert!(a.packed.len() >= N * N && a.pivots.len() >= N);
        // SAFETY: `packed` has at least `N * N` elements and `pivots` at least `N`.
        let (col, piv) = unsafe {
            (
                &*(a.packed.as_ptr().cast::<[[f64; N]; N]>()),
                &*(a.pivots.as_ptr().cast::<[usize; N]>()),
            )
        };
        solve_fixed_simd::<S, N>(simd, col, piv, a.x, a.nrhs, a.transpose);
    }
}

struct OneShotFixed<'a, const N: usize> {
    a: &'a [f64],
    b: &'a [f64],
    nrhs: usize,
    out: &'a mut [f64],
}

impl<const N: usize> WithSimd for OneShotFixed<'_, N> {
    type Output = Result<(), RslabError>;
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let mut col = std::mem::MaybeUninit::<[[f64; N]; N]>::uninit();
        let ptr = col.as_mut_ptr().cast::<f64>();
        for i in 0..N {
            let row = &self.a[i * N..(i + 1) * N];
            for (j, &v) in row.iter().enumerate() {
                // SAFETY: every `(i, j)` in `0..N x 0..N` is written once.
                unsafe { *ptr.add(j * N + i) = v };
            }
        }
        // SAFETY: all `N * N` entries were initialized above.
        let mut col = unsafe { col.assume_init() };
        self.out.copy_from_slice(self.b);
        let x_cols = &mut self.out.as_chunks_mut::<N>().0[..self.nrhs];
        factor_fixed_simd::<S, N>(simd, &mut col, None, Some(x_cols))?;
        for xc in x_cols.iter_mut() {
            back_sub_fixed_simd::<S, N>(simd, &col, xc);
        }
        Ok(())
    }
}

struct FactorUnblockedF64<'a, 'b> {
    n: usize,
    packed: &'a mut [f64],
    pivots: &'b mut [usize],
}

impl WithSimd for FactorUnblockedF64<'_, '_> {
    type Output = Result<(), RslabError>;
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let n = self.n;
        let packed = self.packed;
        for k in 0..n {
            let col_k = &packed[k * n..(k + 1) * n];
            let mut p = k;
            let mut best = col_k[k].abs();
            for (i, &val) in col_k.iter().enumerate().skip(k + 1) {
                let v = val.abs();
                if v > best {
                    best = v;
                    p = i;
                }
            }
            self.pivots[k] = p;
            if p != k {
                for j in 0..n {
                    packed.swap(j * n + k, j * n + p);
                }
            }
            let piv = packed[k * n + k];
            if !valid_pivot_f64(piv) {
                return Err(RslabError::NumericallyRankDeficient);
            }
            let (left, right) = packed.split_at_mut((k + 1) * n);
            let lk = &mut left[k * n + k + 1..(k + 1) * n];
            let inv = 1.0 / piv;
            if inv.is_finite() {
                simd_scale_f64(simd, lk, inv);
            } else {
                for v in lk.iter_mut() {
                    *v /= piv;
                }
            }
            for cj in right.chunks_exact_mut(n) {
                let u = cj[k];
                simd_axpy_f64(simd, &mut cj[k + 1..n], lk, -u);
            }
        }
        Ok(())
    }
}

struct SolveUnblockedF64<'a, 'b, 'c> {
    n: usize,
    args: SolveArgs<'a, 'b, 'c>,
}

impl WithSimd for SolveUnblockedF64<'_, '_, '_> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let n = self.n;
        let SolveArgs {
            packed,
            pivots,
            x,
            nrhs,
            transpose,
        } = self.args;
        for xc in x.chunks_exact_mut(n).take(nrhs) {
            if !transpose {
                for (k, &p) in pivots.iter().enumerate().take(n) {
                    if p != k {
                        xc.swap(k, p);
                    }
                }
                for k in 0..n {
                    let xk = xc[k];
                    simd_axpy_f64(
                        simd,
                        &mut xc[k + 1..n],
                        &packed[k * n + k + 1..(k + 1) * n],
                        -xk,
                    );
                }
                for k in (0..n).rev() {
                    let col_k = &packed[k * n..(k + 1) * n];
                    let xk = xc[k] / col_k[k];
                    xc[k] = xk;
                    simd_axpy_f64(simd, &mut xc[..k], &col_k[..k], -xk);
                }
            } else {
                for k in 0..n {
                    let col_k = &packed[k * n..(k + 1) * n];
                    let s = xc[k] - simd_dot_f64(simd, &col_k[..k], &xc[..k]);
                    xc[k] = s / col_k[k];
                }
                for k in (0..n).rev() {
                    let col_k = &packed[k * n..(k + 1) * n];
                    xc[k] -= simd_dot_f64(simd, &col_k[k + 1..n], &xc[k + 1..n]);
                }
                for (k, &p) in pivots.iter().enumerate().take(n).rev() {
                    if p != k {
                        xc.swap(k, p);
                    }
                }
            }
        }
    }
}

trait FixedDispatch<R> {
    fn run<const N: usize>(self, use_simd: bool) -> R;
}

#[inline]
fn dispatch_fixed_n<R>(n: usize, op: impl FixedDispatch<R>) -> Option<R> {
    match n {
        3 => Some(op.run::<3>(false)),
        4 => Some(op.run::<4>(true)),
        5 => Some(op.run::<5>(true)),
        6 => Some(op.run::<6>(true)),
        7 => Some(op.run::<7>(true)),
        8 => Some(op.run::<8>(true)),
        9 => Some(op.run::<9>(true)),
        10 => Some(op.run::<10>(true)),
        11 => Some(op.run::<11>(true)),
        12 => Some(op.run::<12>(true)),
        13 => Some(op.run::<13>(true)),
        14 => Some(op.run::<14>(true)),
        15 => Some(op.run::<15>(true)),
        16 => Some(op.run::<16>(true)),
        _ => None,
    }
}

#[inline(always)]
fn run_with_simd<J: WithSimd>(use_simd: bool, job: J) -> J::Output {
    if use_simd {
        Arch::new().dispatch(job)
    } else {
        job.with_simd(pulp::Scalar::new())
    }
}

struct FactorFixedOp<'a, 'b>(&'a mut [f64], &'b mut [usize]);

impl FixedDispatch<Result<(), RslabError>> for FactorFixedOp<'_, '_> {
    #[inline(always)]
    fn run<const N: usize>(self, use_simd: bool) -> Result<(), RslabError> {
        run_with_simd(
            use_simd,
            FactorFixed::<N> {
                packed: self.0,
                pivots: self.1,
            },
        )
    }
}

struct SolveFixedOp<'a, 'b, 'c>(SolveArgs<'a, 'b, 'c>);

impl FixedDispatch<()> for SolveFixedOp<'_, '_, '_> {
    #[inline(always)]
    fn run<const N: usize>(self, use_simd: bool) {
        run_with_simd(use_simd, SolveFixed::<N>(self.0));
    }
}

struct OneShotFixedOp<'a>(&'a [f64], &'a [f64], usize, &'a mut [f64]);

impl FixedDispatch<Result<(), RslabError>> for OneShotFixedOp<'_> {
    #[inline(always)]
    fn run<const N: usize>(self, use_simd: bool) -> Result<(), RslabError> {
        run_with_simd(
            use_simd,
            OneShotFixed::<N> {
                a: self.0,
                b: self.1,
                nrhs: self.2,
                out: self.3,
            },
        )
    }
}

fn factor_f64_dispatch(
    n: usize,
    packed: &mut [f64],
    pivots: &mut PivotSlots<'_>,
) -> Result<(), RslabError> {
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        if !valid_pivot_f64(packed[0]) {
            return Err(RslabError::NumericallyRankDeficient);
        }
        pivots.set(0, 0);
        return Ok(());
    }
    if n == 2 {
        return factor_2x2_f64(packed, pivots);
    }
    if let PivotSlots::Usize(piv) = pivots {
        if let Some(res) = dispatch_fixed_n(n, FactorFixedOp(packed, piv)) {
            return res;
        }
        if n <= DENSE_LU_UNBLOCKED_MAX {
            return Arch::new().dispatch(FactorUnblockedF64 {
                n,
                packed,
                pivots: piv,
            });
        }
    }
    let mut small = Small::exact();
    if reduce_cm(StridedMut::from_col_major(packed, n, n), pivots, &mut small) {
        Ok(())
    } else {
        Err(RslabError::NumericallyRankDeficient)
    }
}

fn solve_f64_dispatch(
    n: usize,
    packed: &[f64],
    pivots: &PivotView<'_>,
    x: &mut [f64],
    nrhs: usize,
    transpose: bool,
) {
    if nrhs == 0 || n == 0 {
        return;
    }
    if n == 1 {
        let d = packed[0];
        for v in x.iter_mut().take(nrhs) {
            *v /= d;
        }
        return;
    }
    if n == 2 {
        solve_2x2_f64(packed, pivots, x, nrhs, transpose);
        return;
    }
    if let PivotView::Usize(piv) = pivots {
        if n <= DENSE_LU_BLOCK {
            let args = SolveArgs {
                packed,
                pivots: piv,
                x,
                nrhs,
                transpose,
            };
            dispatch_fixed_n(n, SolveFixedOp(args));
            return;
        }
        if n <= DENSE_LU_UNBLOCKED_MAX {
            let args = SolveArgs {
                packed,
                pivots: piv,
                x,
                nrhs,
                transpose,
            };
            Arch::new().dispatch(SolveUnblockedF64 { n, args });
            return;
        }
    }
    solve_blocked_cm(
        StridedRef::from_col_major(packed, n, n),
        pivots,
        StridedMut::from_col_major(x, n, nrhs),
        transpose,
    );
}

fn reduce_columns_cm<T: Scalar>(
    mut a: StridedMut<'_, T>,
    pivots: &mut PivotSlots<'_>,
    small: &mut Small,
) -> bool {
    let (m, n) = (a.raw.rows, a.raw.cols);
    for k in 0..n {
        let mut pivot = k;
        for i in k + 1..m {
            if a.get(i, k).magnitude_sq() > a.get(pivot, k).magnitude_sq() {
                pivot = i;
            }
        }
        pivots.set(k, pivot);
        exchange_tri(&mut a, k, pivot);
        let Some(diagonal) = small.pivot(a.get(k, k)) else {
            return false;
        };
        a.set(k, k, diagonal);
        let inv = diagonal.recip();
        if inv.is_finite() {
            for i in k + 1..m {
                a.set(i, k, a.get(i, k) * inv);
            }
        } else {
            for i in k + 1..m {
                a.set(i, k, a.get(i, k) / diagonal);
            }
        }
        for j in k + 1..n {
            let above = a.get(k, j);
            for i in k + 1..m {
                a.set(i, j, a.get(i, j) - a.get(i, k) * above);
            }
        }
    }
    true
}

fn reduce_cm<T: Scalar>(
    a: StridedMut<'_, T>,
    pivots: &mut PivotSlots<'_>,
    small: &mut Small,
) -> bool {
    let n = a.raw.cols;
    if n <= DENSE_LU_BLOCK {
        return reduce_columns_cm(a, pivots, small);
    }
    let first = n / 2;
    let (mut left, mut right) = a.split_cols(first);
    let (mut piv_left, mut piv_right) = pivots.split_at_mut(first);
    if !reduce_cm(left.rb_mut(), &mut piv_left, small) {
        return false;
    }
    swap_rows_slots(right.rb_mut(), &piv_left);
    let l11 = left.rb().sub(0, first, 0, first);
    let l21 = left.rb().sub(first, left.raw.rows - first, 0, first);
    let (mut a12, mut a22) = right.split_rows(first);
    lower_tri(l11, true, a12.rb_mut());
    gemm_serial(a22.rb_mut(), l21, a12.rb(), -T::one());
    if !reduce_cm(a22, &mut piv_right, small) {
        return false;
    }
    let (_, l21_mut) = left.split_rows(first);
    swap_rows_slots(l21_mut, &piv_right);
    piv_right.add_offset(first);
    true
}

fn solve_blocked_cm<T: Scalar>(
    packed: StridedRef<'_, T>,
    pivots: &PivotView<'_>,
    mut x: StridedMut<'_, T>,
    transpose: bool,
) {
    if !transpose {
        swap_rows_tri(x.rb_mut(), pivots, false);
        lower_tri(packed, true, x.rb_mut());
        upper_tri(packed, false, x);
    } else {
        lower_tri(packed.t(), false, x.rb_mut());
        upper_tri(packed.t(), true, x.rb_mut());
        swap_rows_tri(x, pivots, true);
    }
}

pub(crate) fn factor_cm_raw<T: Scalar>(
    n: usize,
    packed: &mut [T],
    pivots: &mut [usize],
) -> Result<(), RslabError> {
    let mut slots = PivotSlots::Usize(pivots);
    factor_cm_slots(n, packed, &mut slots, &mut Small::exact())
}

fn factor_cm_slots<T: Scalar>(
    n: usize,
    packed: &mut [T],
    pivots: &mut PivotSlots<'_>,
    small: &mut Small,
) -> Result<(), RslabError> {
    if TypeId::of::<T>() == TypeId::of::<f64>() && small.is_exact() {
        // SAFETY: `T` is `f64`, so the slice has identical layout.
        let data =
            unsafe { std::slice::from_raw_parts_mut(packed.as_mut_ptr().cast::<f64>(), n * n) };
        return factor_f64_dispatch(n, data, pivots);
    }
    if reduce_cm(StridedMut::from_col_major(packed, n, n), pivots, small) {
        Ok(())
    } else {
        Err(RslabError::NumericallyRankDeficient)
    }
}

pub(crate) fn solve_cm_raw<T: Scalar>(
    n: usize,
    packed: &[T],
    pivots: &[usize],
    x: &mut [T],
    nrhs: usize,
    transpose: bool,
) {
    let view = PivotView::Usize(pivots);
    solve_cm_view(n, packed, &view, x, nrhs, transpose);
}

fn solve_cm_view<T: Scalar>(
    n: usize,
    packed: &[T],
    pivots: &PivotView<'_>,
    x: &mut [T],
    nrhs: usize,
    transpose: bool,
) {
    if n == 0 || nrhs == 0 {
        return;
    }
    if TypeId::of::<T>() == TypeId::of::<f64>() {
        // SAFETY: `T` is `f64`, so both slices have identical layout.
        let p = unsafe { std::slice::from_raw_parts(packed.as_ptr().cast::<f64>(), n * n) };
        let xv = unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast::<f64>(), n * nrhs) };
        solve_f64_dispatch(n, p, pivots, xv, nrhs, transpose);
        return;
    }
    solve_blocked_cm(
        StridedRef::from_col_major(packed, n, n),
        pivots,
        StridedMut::from_col_major(x, n, nrhs),
        transpose,
    );
}

pub(crate) fn log_det_cm<T: Scalar>(
    n: usize,
    packed: &[T],
    pivots: &[usize],
) -> crate::numeric::direct::LogDet<T> {
    let mut d = crate::numeric::direct::LogDet::one();
    let mut odd = false;
    for k in 0..n {
        d.mul(packed[k * n + k]);
        if pivots[k] != k {
            odd = !odd;
        }
    }
    if odd {
        d.mul(-T::one());
    }
    d
}

/// Dense LU factorization `P A = L U` stored in caller-owned buffers.
///
/// The caller provides `packed` (length [`storage_len(n)`](Self::storage_len))
/// and `pivots` (length [`pivots_len(n)`](Self::pivots_len)), so factoring and
/// solving allocate nothing on the heap and never enter `rspool`. Separate
/// buffers may be factored and solved concurrently from any number of threads.
///
/// Right-hand sides and solutions use column-major `n x nrhs` layout: column
/// `c` sits in `slice[c * n..(c + 1) * n]`. For `nrhs == 1` this is a plain
/// length-`n` vector.
pub struct DenseLu<'a, T = f64> {
    n: usize,
    packed: &'a mut [T],
    pivots: &'a mut [usize],
}

impl<'a, T: Scalar> DenseLu<'a, T> {
    /// Required length of `packed` for an `n x n` matrix (`n * n`).
    pub const fn storage_len(n: usize) -> usize {
        n * n
    }

    /// Required length of `pivots` for an `n x n` matrix (`n`).
    pub const fn pivots_len(n: usize) -> usize {
        n
    }

    /// Factor the column-major `n x n` matrix stored in `packed` in place.
    ///
    /// Returns [`RslabError::DimensionMismatch`] if `packed` has fewer than
    /// `n * n` elements or `pivots` has fewer than `n` elements, and
    /// [`RslabError::NumericallyRankDeficient`] if any pivot is zero or not
    /// finite.
    pub fn factor_in_place(
        n: usize,
        packed: &'a mut [T],
        pivots: &'a mut [usize],
    ) -> Result<Self, RslabError> {
        check_min_len(packed.len(), Self::storage_len(n))?;
        check_min_len(pivots.len(), Self::pivots_len(n))?;
        let packed = &mut packed[..n * n];
        let pivots = &mut pivots[..n];
        factor_cm_raw(n, packed, pivots)?;
        Ok(Self { n, packed, pivots })
    }

    /// Copy the column-major `n x n` matrix `a` into `packed` and factor it.
    pub fn factor_col_major(
        n: usize,
        a: &[T],
        packed: &'a mut [T],
        pivots: &'a mut [usize],
    ) -> Result<Self, RslabError> {
        check_len(a.len(), n * n)?;
        check_min_len(packed.len(), Self::storage_len(n))?;
        packed[..n * n].copy_from_slice(a);
        Self::factor_in_place(n, packed, pivots)
    }

    /// Load the row-major `n x n` matrix `a` into `packed` and factor it.
    pub fn factor_row_major(
        n: usize,
        a: &[T],
        packed: &'a mut [T],
        pivots: &'a mut [usize],
    ) -> Result<Self, RslabError> {
        check_len(a.len(), n * n)?;
        check_min_len(packed.len(), Self::storage_len(n))?;
        for i in 0..n {
            let row = &a[i * n..(i + 1) * n];
            for (j, &val) in row.iter().enumerate() {
                packed[j * n + i] = val;
            }
        }
        Self::factor_in_place(n, packed, pivots)
    }

    /// Matrix order `n`.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Solve `A X = B` in place for a column-major `n x nrhs` block `x`.
    pub fn solve_in_place(&self, x: &mut [T], nrhs: usize) -> Result<(), RslabError> {
        check_len(x.len(), self.n * nrhs)?;
        solve_cm_raw(self.n, self.packed, self.pivots, x, nrhs, false);
        Ok(())
    }

    /// Solve `A x = b` for one right-hand side `b`, writing the solution into `x`.
    pub fn solve_into(&self, b: &[T], x: &mut [T]) -> Result<(), RslabError> {
        self.solve_many_into(b, 1, x)
    }

    fn solve_block_into(
        &self,
        b: &[T],
        nrhs: usize,
        x: &mut [T],
        transpose: bool,
    ) -> Result<(), RslabError> {
        check_len(b.len(), self.n * nrhs)?;
        check_len(x.len(), self.n * nrhs)?;
        x.copy_from_slice(b);
        solve_cm_raw(self.n, self.packed, self.pivots, x, nrhs, transpose);
        Ok(())
    }

    /// Solve `A X = B` for a column-major `n x nrhs` block `b`, writing into `x`.
    pub fn solve_many_into(&self, b: &[T], nrhs: usize, x: &mut [T]) -> Result<(), RslabError> {
        self.solve_block_into(b, nrhs, x, false)
    }

    /// Solve `A^T X = B` in place for a column-major `n x nrhs` block `x`.
    pub fn solve_transpose_in_place(&self, x: &mut [T], nrhs: usize) -> Result<(), RslabError> {
        check_len(x.len(), self.n * nrhs)?;
        solve_cm_raw(self.n, self.packed, self.pivots, x, nrhs, true);
        Ok(())
    }

    /// Solve `A^T x = b` for one right-hand side `b`, writing the solution into `x`.
    pub fn solve_transpose_into(&self, b: &[T], x: &mut [T]) -> Result<(), RslabError> {
        self.solve_many_transpose_into(b, 1, x)
    }

    /// Solve `A^T X = B` for a column-major `n x nrhs` block `b`, writing into `x`.
    pub fn solve_many_transpose_into(
        &self,
        b: &[T],
        nrhs: usize,
        x: &mut [T],
    ) -> Result<(), RslabError> {
        self.solve_block_into(b, nrhs, x, true)
    }

    /// Determinant of the factored matrix as `(phase, log|det A|)`.
    pub fn log_det(&self) -> (T, f64) {
        log_det_cm(self.n, self.packed, self.pivots).parts()
    }
}

/// Required `f64` scratch length for [`solve_dense_into`],
/// [`solve_dense_many_into`], and [`crate::dense::solve_batch_into`].
///
/// Orders up to [`DENSE_LU_BLOCK`] solve entirely on the stack and need zero
/// scratch. Orders up to [`DENSE_LU_UNBLOCKED_MAX`] need `n * n` entries, and
/// larger orders need `n * n + n` entries.
pub const fn solve_dense_scratch_len(n: usize, _nrhs: usize) -> usize {
    if n <= DENSE_LU_BLOCK {
        0
    } else if n <= DENSE_LU_UNBLOCKED_MAX {
        n * n
    } else {
        n * n + n
    }
}

/// Solve `A x = b` for a row-major `n x n` `f64` matrix `a` and length-`n`
/// right-hand side `b`, writing into `out` using caller-owned `scratch` of
/// length at least [`solve_dense_scratch_len(n, 1)`](solve_dense_scratch_len).
pub fn solve_dense_into(
    a: &[f64],
    b: &[f64],
    n: usize,
    out: &mut [f64],
    scratch: &mut [f64],
) -> Result<(), RslabError> {
    solve_dense_many_into(a, b, n, 1, out, scratch)
}

/// Solve `A X = B` for a row-major `n x n` `f64` matrix `a` and column-major
/// `n x nrhs` right-hand side block `b` (`nrhs` vectors of length `n` laid
/// back to back), writing the column-major solution into `out`.
///
/// The caller lends `scratch` of length at least
/// [`solve_dense_scratch_len(n, nrhs)`](solve_dense_scratch_len), so this
/// function performs zero heap allocations and never enters `rspool`. Returns
/// [`RslabError::NumericallyRankDeficient`] if any pivot is zero or not finite.
pub fn solve_dense_many_into(
    a: &[f64],
    b: &[f64],
    n: usize,
    nrhs: usize,
    out: &mut [f64],
    scratch: &mut [f64],
) -> Result<(), RslabError> {
    check_len(a.len(), n * n)?;
    check_len(b.len(), n * nrhs)?;
    check_len(out.len(), n * nrhs)?;
    check_min_len(scratch.len(), solve_dense_scratch_len(n, nrhs))?;
    match n {
        0 => Ok(()),
        1 => {
            let d = a[0];
            if !valid_pivot_f64(d) {
                return Err(RslabError::NumericallyRankDeficient);
            }
            for (o, &v) in out.iter_mut().zip(b.iter()) {
                *o = v / d;
            }
            Ok(())
        }
        2 => {
            let mut packed = [a[0], a[2], a[1], a[3]];
            let mut piv = [0usize; 2];
            factor_2x2_f64(&mut packed, &mut PivotSlots::Usize(&mut piv))?;
            out.copy_from_slice(b);
            solve_2x2_f64(&packed, &PivotView::Usize(&piv), out, nrhs, false);
            Ok(())
        }
        _ if n <= DENSE_LU_BLOCK => {
            dispatch_fixed_n(n, OneShotFixedOp(a, b, nrhs, out)).unwrap_or(Ok(()))
        }
        _ if n <= DENSE_LU_UNBLOCKED_MAX => {
            let packed = &mut scratch[..n * n];
            for i in 0..n {
                let row = &a[i * n..(i + 1) * n];
                for (j, &v) in row.iter().enumerate() {
                    packed[j * n + i] = v;
                }
            }
            let mut piv = [0usize; DENSE_LU_UNBLOCKED_MAX];
            let piv = &mut piv[..n];
            factor_f64_dispatch(n, packed, &mut PivotSlots::Usize(piv))?;
            out.copy_from_slice(b);
            solve_f64_dispatch(n, packed, &PivotView::Usize(piv), out, nrhs, false);
            Ok(())
        }
        _ => {
            let (packed, rest) = scratch.split_at_mut(n * n);
            let piv_f64 = &mut rest[..n];
            for i in 0..n {
                let row = &a[i * n..(i + 1) * n];
                for (j, &v) in row.iter().enumerate() {
                    packed[j * n + i] = v;
                }
            }
            factor_f64_dispatch(n, packed, &mut PivotSlots::F64(piv_f64))?;
            out.copy_from_slice(b);
            solve_f64_dispatch(n, packed, &PivotView::F64(piv_f64), out, nrhs, false);
            Ok(())
        }
    }
}

pub(crate) struct Lu<T> {
    packed: Mat<T>,
    swaps: Vec<usize>,
}

impl<T: Scalar> Lu<T> {
    fn reduced(mut a: Mat<T>, mut small: Small) -> Option<(Self, usize)> {
        assert_eq!(a.rows(), a.cols(), "the LU of a square matrix");
        let n = a.rows();
        let mut swaps = vec![0; n];
        factor_cm_slots(
            n,
            a.col_major_mut(),
            &mut PivotSlots::Usize(&mut swaps),
            &mut small,
        )
        .ok()
        .map(|()| (Lu { packed: a, swaps }, small.raised))
    }

    pub(crate) fn factor(a: Mat<T>, floor: f64) -> Option<Self> {
        let ends = Small {
            floor,
            raise: false,
            raised: 0,
        };
        Self::reduced(a, ends).map(|(lu, _)| lu)
    }

    pub(crate) fn factor_raising(a: Mat<T>, floor: f64) -> Option<(Self, usize)> {
        let raises = Small {
            floor,
            raise: true,
            raised: 0,
        };
        Self::reduced(a, raises)
    }

    pub(crate) fn n(&self) -> usize {
        self.swaps.len()
    }

    pub(crate) fn demoted(&self) -> Lu<T::Low> {
        Lu {
            packed: self.packed.demoted(),
            swaps: self.swaps.clone(),
        }
    }

    fn can_direct_cols(&self, x: &mut MatMut<'_, T>) -> bool {
        self.swaps.len() <= DENSE_LU_UNBLOCKED_MAX
            && x.cols() > 0
            && x.cols() <= DENSE_TRI_DIRECT_COLS
            && x.col_mut(0).is_some()
    }

    pub(crate) fn forward(&self, mut x: MatMut<'_, T>) {
        if self.can_direct_cols(&mut x) {
            let n = self.swaps.len();
            for c in 0..x.cols() {
                if let Some(col) = x.col_mut(c) {
                    for (k, &p) in self.swaps.iter().enumerate() {
                        if p != k {
                            col.swap(k, p);
                        }
                    }
                    for k in 0..n {
                        let xk = col[k];
                        let l_col = &self.packed.col(k)[k + 1..];
                        for (dst, &lv) in col[k + 1..].iter_mut().zip(l_col) {
                            *dst = *dst - lv * xk;
                        }
                    }
                }
            }
            return;
        }
        swap_rows_tri(x.rb_mut(), &PivotView::Usize(&self.swaps), false);
        lower_tri(self.packed.as_ref(), true, x);
    }

    pub(crate) fn backward(&self, mut x: MatMut<'_, T>) {
        if self.can_direct_cols(&mut x) {
            let n = self.swaps.len();
            for c in 0..x.cols() {
                if let Some(col) = x.col_mut(c) {
                    for k in (0..n).rev() {
                        let u_col = self.packed.col(k);
                        let xk = col[k] / u_col[k];
                        col[k] = xk;
                        for (dst, &uv) in col[..k].iter_mut().zip(&u_col[..k]) {
                            *dst = *dst - uv * xk;
                        }
                    }
                }
            }
            return;
        }
        upper_tri(self.packed.as_ref(), false, x);
    }

    pub(crate) fn backward_transposed(&self, x: MatMut<'_, T>) {
        lower_tri(self.packed.as_ref().t(), false, x);
    }

    pub(crate) fn solve(&self, mut x: MatMut<'_, T>) {
        self.forward(x.rb_mut());
        self.backward(x);
    }

    pub(crate) fn solve_transposed(&self, mut x: MatMut<'_, T>) {
        self.backward_transposed(x.rb_mut());
        upper_tri(self.packed.as_ref().t(), true, x.rb_mut());
        swap_rows_tri(x, &PivotView::Usize(&self.swaps), true);
    }
}
