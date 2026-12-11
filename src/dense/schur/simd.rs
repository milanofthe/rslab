//! SIMD kernels for the complex columns of the QR iteration: a reflection
//! of three entries ([`Kernel`]) and a rotation ([`Rot`]) applied to whole
//! columns, on `pulp`'s complex vectors with runtime dispatch. Each kernel
//! is written once over [`Lane`], the complex scalar of a vector. Real
//! columns stay with the scalar loops, which the compiler vectorizes. The
//! same reflections and rotations applied to rows, whose entries lie one
//! column apart, run for every field as one loop over the columns with
//! fused multiply-adds under the same dispatch.

use std::any::TypeId;
use std::ops::Range;

use num_complex::Complex;
use pulp::{Arch, Simd, WithSimd};

use crate::constants::BULGE_ROWS;
use crate::dense::schur::lahqr::{Kernel, Rot};
use crate::scalar::Scalar;

trait Lane: Scalar {
    type V<S: Simd>: Copy;
    fn lanes<S: Simd>(x: &mut [Self]) -> (&mut [Self::V<S>], &mut [Self]);
    fn broadcast<S: Simd>(simd: S, x: Self) -> Self::V<S>;
    fn times<S: Simd>(simd: S, a: Self::V<S>, b: Self::V<S>) -> Self::V<S>;
    fn times_add<S: Simd>(simd: S, a: Self::V<S>, b: Self::V<S>, c: Self::V<S>) -> Self::V<S>;
}

impl Lane for Complex<f64> {
    type V<S: Simd> = S::c64s;
    #[inline(always)]
    fn lanes<S: Simd>(x: &mut [Self]) -> (&mut [S::c64s], &mut [Self]) {
        S::as_mut_simd_c64s(x)
    }
    #[inline(always)]
    fn broadcast<S: Simd>(simd: S, x: Self) -> S::c64s {
        simd.splat_c64s(x)
    }
    #[inline(always)]
    fn times<S: Simd>(simd: S, a: S::c64s, b: S::c64s) -> S::c64s {
        simd.mul_c64s(a, b)
    }
    #[inline(always)]
    fn times_add<S: Simd>(simd: S, a: S::c64s, b: S::c64s, c: S::c64s) -> S::c64s {
        simd.mul_add_c64s(a, b, c)
    }
}

impl Lane for Complex<f32> {
    type V<S: Simd> = S::c32s;
    #[inline(always)]
    fn lanes<S: Simd>(x: &mut [Self]) -> (&mut [S::c32s], &mut [Self]) {
        S::as_mut_simd_c32s(x)
    }
    #[inline(always)]
    fn broadcast<S: Simd>(simd: S, x: Self) -> S::c32s {
        simd.splat_c32s(x)
    }
    #[inline(always)]
    fn times<S: Simd>(simd: S, a: S::c32s, b: S::c32s) -> S::c32s {
        simd.mul_c32s(a, b)
    }
    #[inline(always)]
    fn times_add<S: Simd>(simd: S, a: S::c32s, b: S::c32s, c: S::c32s) -> S::c32s {
        simd.mul_add_c32s(a, b, c)
    }
}

struct Reflect3<'a, U> {
    x: [&'a mut [U]; 3],
    kernel: Kernel<U>,
}

impl<U: Lane> WithSimd for Reflect3<'_, U> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let Reflect3 {
            x: [x0, x1, x2],
            kernel,
        } = self;
        let splat = |x: U| U::broadcast(simd, x);
        let (scale, w0, w1) = (splat(kernel.scale), splat(kernel.w[0]), splat(kernel.w[1]));
        let (minus_u0, minus_u1) = (splat(-kernel.u[0]), splat(-kernel.u[1]));
        let minus_one = splat(-U::one());
        let (h0, t0) = U::lanes::<S>(x0);
        let (h1, t1) = U::lanes::<S>(x1);
        let (h2, t2) = U::lanes::<S>(x2);
        for ((a, b), c) in h0.iter_mut().zip(h1.iter_mut()).zip(h2.iter_mut()) {
            let sum = U::times_add(simd, w0, *b, *a);
            let sum = U::times(simd, scale, U::times_add(simd, w1, *c, sum));
            *a = U::times_add(simd, sum, minus_one, *a);
            *b = U::times_add(simd, sum, minus_u0, *b);
            *c = U::times_add(simd, sum, minus_u1, *c);
        }
        for ((a, b), c) in t0.iter_mut().zip(t1.iter_mut()).zip(t2.iter_mut()) {
            kernel.three(a, b, c);
        }
    }
}

struct ReflectRows<'a, T> {
    data: &'a mut [T],
    ld: usize,
    k: usize,
    cols: Range<usize>,
    kernel: Kernel<T>,
}

impl<T: Scalar> WithSimd for ReflectRows<'_, T> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: Simd>(self, _: S) {
        let ReflectRows {
            data,
            ld,
            k,
            cols,
            kernel,
        } = self;
        let Kernel { scale, w, u } = kernel;
        let (minus_u0, minus_u1) = (-u[0], -u[1]);
        for col in data[cols.start * ld..cols.end * ld].chunks_exact_mut(ld) {
            let x = &mut col[k..k + BULGE_ROWS];
            let sum = scale * w[1].mul_add(x[2], w[0].mul_add(x[1], x[0]));
            x[0] = x[0] - sum;
            x[1] = minus_u0.mul_add(sum, x[1]);
            x[2] = minus_u1.mul_add(sum, x[2]);
        }
    }
}

struct RotateRows<'a, T> {
    data: &'a mut [T],
    ld: usize,
    i: usize,
    cols: Range<usize>,
    rot: Rot<T>,
}

impl<T: Scalar> WithSimd for RotateRows<'_, T> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: Simd>(self, _: S) {
        let RotateRows {
            data,
            ld,
            i,
            cols,
            rot,
        } = self;
        let c = T::from_real(rot.c);
        let (s, minus_sc) = (rot.s.conj(), -rot.s);
        for col in data[cols.start * ld..cols.end * ld].chunks_exact_mut(ld) {
            let x = &mut col[i..i + 2];
            let (p, q) = (x[0], x[1]);
            x[0] = s.mul_add(q, c * p);
            x[1] = minus_sc.mul_add(p, c * q);
        }
    }
}

struct Rotate<'a, U> {
    x: [&'a mut [U]; 2],
    rot: Rot<U>,
}

impl<U: Lane> WithSimd for Rotate<'_, U> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let Rotate { x: [x, y], rot } = self;
        let splat = |x: U| U::broadcast(simd, x);
        let (c, s, minus_sc) = (
            splat(U::from_real(rot.c)),
            splat(rot.s),
            splat(-rot.s.conj()),
        );
        let (hx, tx) = U::lanes::<S>(x);
        let (hy, ty) = U::lanes::<S>(y);
        for (a, b) in hx.iter_mut().zip(hy.iter_mut()) {
            let (p, q) = (*a, *b);
            *a = U::times_add(simd, s, q, U::times(simd, c, p));
            *b = U::times_add(simd, minus_sc, p, U::times(simd, c, q));
        }
        for (a, b) in tx.iter_mut().zip(ty.iter_mut()) {
            rot.turn(a, b, rot.s);
        }
    }
}

fn cast<T: Scalar, U: 'static>(x: &mut [T]) -> Option<&mut [U]> {
    (TypeId::of::<T>() == TypeId::of::<U>()).then(|| {
        // SAFETY: `T` is `U`, so the slice is reinterpreted as itself.
        unsafe { &mut *(x as *mut [T] as *mut [U]) }
    })
}

fn same<T: Scalar, U: Lane, X: Copy, Y: Copy>(x: X) -> Y {
    assert_eq!(TypeId::of::<T>(), TypeId::of::<U>());
    // SAFETY: `X` and `Y` are the same generic over `T` and over `U`, which
    // the assertion holds to be the same type.
    unsafe { std::mem::transmute_copy(&x) }
}

fn reflect_as<T: Scalar, U: Lane>(x: [&mut [T]; 3], kernel: Kernel<T>) -> bool {
    let [x0, x1, x2] = x;
    let (Some(x0), Some(x1), Some(x2)) = (cast::<T, U>(x0), cast(x1), cast(x2)) else {
        return false;
    };
    let kernel = same::<T, U, Kernel<T>, Kernel<U>>(kernel);
    Arch::new().dispatch(Reflect3 {
        x: [x0, x1, x2],
        kernel,
    });
    true
}

fn rotate_as<T: Scalar, U: Lane>(x: [&mut [T]; 2], rot: Rot<T>) -> bool {
    let [x, y] = x;
    let (Some(x), Some(y)) = (cast::<T, U>(x), cast(y)) else {
        return false;
    };
    let rot = same::<T, U, Rot<T>, Rot<U>>(rot);
    Arch::new().dispatch(Rotate { x: [x, y], rot });
    true
}

pub(super) fn reflect3<T: Scalar>(
    x0: &mut [T],
    x1: &mut [T],
    x2: &mut [T],
    kernel: Kernel<T>,
) -> bool {
    reflect_as::<T, Complex<f64>>([x0, x1, x2], kernel)
        || reflect_as::<T, Complex<f32>>([x0, x1, x2], kernel)
}

pub(super) fn reflect3_rows<T: Scalar>(
    data: &mut [T],
    ld: usize,
    k: usize,
    cols: Range<usize>,
    kernel: Kernel<T>,
) {
    Arch::new().dispatch(ReflectRows {
        data,
        ld,
        k,
        cols,
        kernel,
    });
}

pub(super) fn rotate_rows<T: Scalar>(
    data: &mut [T],
    ld: usize,
    i: usize,
    cols: Range<usize>,
    rot: Rot<T>,
) {
    Arch::new().dispatch(RotateRows {
        data,
        ld,
        i,
        cols,
        rot,
    });
}

pub(super) fn rotate<T: Scalar>(x: &mut [T], y: &mut [T], rot: Rot<T>) -> bool {
    rotate_as::<T, Complex<f64>>([x, y], rot) || rotate_as::<T, Complex<f32>>([x, y], rot)
}
