//! The scalar field over which RLA factorizations operate.
//!
//! [`Scalar`] is implemented for [`f64`] (real symmetric LDL^T) and
//! [`num_complex::Complex<f64>`] (complex *symmetric* LDL^T, PARDISO `mtype 6`),
//! and for their single-precision twins `f32` and `Complex<f32>`.
//!
//! Design notes:
//!
//! * Magnitudes are always returned as `f64`. There is deliberately no
//!   associated `Real` type: every pivot threshold and scaling factor in the
//!   solver is an `f64`, so keeping magnitudes concrete keeps the pivot logic
//!   uniform across the real and complex paths, single precision included.
//! * The complex path is *symmetric* (A = A^T), **not** Hermitian. On that path
//!   no value is ever conjugated. [`Scalar::conj`] is provided as the identity
//!   for `f64` and as the genuine conjugate for `Complex<f64>` so a future
//!   Hermitian (LDL^H) path can reuse the same trait; the current
//!   complex-symmetric kernels simply never call it.

use num_complex::Complex;
use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// A scalar field element supporting the operations the numeric kernels
/// require, with its lower-precision twin [`Low`](Self::Low).
pub trait Scalar:
    'static
    + Copy
    + PartialEq
    + Debug
    + Send
    + Sync
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// Complex field marker.
    const COMPLEX: bool = false;
    /// The unit roundoff of the working precision (`f64::EPSILON` for the
    /// double types, `f32::EPSILON` for the single ones), as an `f64`.
    const EPSILON: f64 = f64::EPSILON;
    /// The smallest positive normal number of the working precision
    /// (`f64::MIN_POSITIVE` for the double types, `f32::MIN_POSITIVE` for the
    /// single ones), as an `f64`.
    const SAFE_MIN: f64 = f64::MIN_POSITIVE;

    /// The lower-precision twin: `f32` for `f64`, `Complex<f32>` for
    /// `Complex<f64>`; the single fields have nothing lower and are their own.
    /// A factor computed in the twin takes half the memory and preconditions an
    /// iteration in this field ([`MixedPrecision`](crate::MixedPrecision)); values
    /// accurate to a tolerance may be stored in it ([`Stored`](crate::Stored),
    /// [`single_for`](crate::single_for)).
    type Low: Scalar;

    /// Round to the twin.
    fn demote(self) -> Self::Low;

    /// Widen from the twin (exact).
    fn promote(low: Self::Low) -> Self;

    /// The additive identity `0`.
    fn zero() -> Self;

    /// The multiplicative identity `1`.
    fn one() -> Self;

    /// The dense product `dst := (read_dst ? alpha * dst : 0) + beta * lhs *
    /// rhs` of this scalar with the strides of `gemm::gemm` (the one GEMM
    /// entry of the numeric kernels, see `dense::gemm_backend`).
    ///
    /// # Safety
    /// The pointers and strides must describe valid, non-overlapping
    /// matrices of the given sizes.
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemm(
        m: usize,
        n: usize,
        k: usize,
        dst: *mut Self,
        dst_cs: isize,
        dst_rs: isize,
        read_dst: bool,
        lhs: *const Self,
        lhs_cs: isize,
        lhs_rs: isize,
        rhs: *const Self,
        rhs_cs: isize,
        rhs_rs: isize,
        alpha: Self,
        beta: Self,
        conj_dst: bool,
        conj_lhs: bool,
        conj_rhs: bool,
        mode: gemm::Parallelism,
    ) {
        gemm::gemm(
            m, n, k, dst, dst_cs, dst_rs, read_dst, lhs, lhs_cs, lhs_rs, rhs, rhs_cs, rhs_rs,
            alpha, beta, conj_dst, conj_lhs, conj_rhs, mode,
        )
    }

    /// Embed a real number into the field (e.g. an `f64` scaling factor).
    fn from_real(r: f64) -> Self;

    /// The element `re + i im` of a complex field. A real field takes `re`,
    /// so its callers pass the real part of a value that is real.
    fn from_parts(re: f64, im: f64) -> Self;

    /// Euclidean magnitude `|z|`. For `f64` this is the absolute value; for
    /// `Complex<f64>` the modulus `sqrt(re^2 + im^2)`.
    fn magnitude(self) -> f64;

    /// Squared magnitude `|z|^2`. Avoids the `sqrt` in [`magnitude`](Self::magnitude)
    /// when only comparisons are needed (the hot path in pivot selection).
    fn magnitude_sq(self) -> f64;

    /// The real part as an `f64`. For real fields this is the value itself; for
    /// complex fields it is `re`. Used for pivot-sign / inertia classification,
    /// which is exact for real symmetric matrices and advisory for complex.
    fn real(self) -> f64;

    /// The imaginary part as an `f64`: `0` for real fields, `im` for complex
    /// ones.
    fn imag(self) -> f64 {
        0.0
    }

    /// Complex conjugate. The identity for `f64` and for the
    /// complex-*symmetric* factorization path; meaningful only for a future
    /// Hermitian path.
    fn conj(self) -> Self;

    /// The reciprocal `1/z`. The caller must guarantee `self != 0`.
    fn recip(self) -> Self;

    /// `self * a + b`, using a fused multiply-add where the hardware offers
    /// one. Do **not** call this directly in hot loops: without the `fma`
    /// target feature it lowers to a slow libm software-fma call; go through
    /// `fmadd` instead, which guards on the build's target features.
    fn mul_add(self, a: Self, b: Self) -> Self;

    /// Whether every component is finite (no `NaN`/`inf`) - used by pivot
    /// health checks.
    fn is_finite(self) -> bool;

    /// Append the little-endian bytes of the components (real, then imaginary).
    fn le_bytes(self, out: &mut Vec<u8>);
}

#[inline(always)]
pub(crate) fn fmadd<T: Scalar>(a: T, b: T, c: T) -> T {
    if cfg!(any(target_feature = "fma", target_arch = "aarch64")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

impl Scalar for f64 {
    type Low = f32;

    #[inline]
    fn demote(self) -> f32 {
        self as f32
    }

    #[inline]
    fn promote(low: f32) -> Self {
        low as f64
    }
    #[inline]
    fn zero() -> Self {
        0.0
    }

    #[inline]
    fn one() -> Self {
        1.0
    }

    #[inline]
    fn from_real(r: f64) -> Self {
        r
    }

    #[inline]
    fn from_parts(re: f64, _im: f64) -> Self {
        re
    }

    #[inline]
    fn magnitude(self) -> f64 {
        self.abs()
    }

    #[inline]
    fn magnitude_sq(self) -> f64 {
        self * self
    }

    #[inline]
    fn real(self) -> f64 {
        self
    }

    #[inline]
    fn conj(self) -> Self {
        self
    }

    #[inline]
    fn recip(self) -> Self {
        1.0 / self
    }

    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        f64::mul_add(self, a, b)
    }

    #[inline]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }

    #[inline]
    fn le_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

macro_rules! complex_methods {
    ($real:ident) => {
        #[inline]
        fn recip(self) -> Self {
            if self.re.abs() >= self.im.abs() {
                let r = self.im / self.re;
                let d = self.re + self.im * r;
                Complex::new(1.0 / d, -r / d)
            } else {
                let r = self.re / self.im;
                let d = self.im + self.re * r;
                Complex::new(r / d, -1.0 / d)
            }
        }

        // https://github.com/milanofthe/rslab/issues/292
        #[inline(always)]
        fn mul_add(self, a: Self, b: Self) -> Self {
            let re = $real::mul_add(self.re, a.re, $real::mul_add(-self.im, a.im, b.re));
            let im = $real::mul_add(self.re, a.im, $real::mul_add(self.im, a.re, b.im));
            Complex::new(re, im)
        }

        unsafe fn gemm(
            m: usize,
            n: usize,
            k: usize,
            dst: *mut Self,
            dst_cs: isize,
            dst_rs: isize,
            read_dst: bool,
            lhs: *const Self,
            lhs_cs: isize,
            lhs_rs: isize,
            rhs: *const Self,
            rhs_cs: isize,
            rhs_rs: isize,
            alpha: Self,
            beta: Self,
            conj_dst: bool,
            conj_lhs: bool,
            conj_rhs: bool,
            mode: gemm::Parallelism,
        ) {
            gemm::gemm(
                m, n, k, dst, dst_cs, dst_rs, read_dst, lhs, lhs_cs, lhs_rs, rhs, rhs_cs, rhs_rs,
                alpha, beta, conj_dst, conj_lhs, conj_rhs, mode,
            )
        }

        #[inline]
        fn is_finite(self) -> bool {
            self.re.is_finite() && self.im.is_finite()
        }

        #[inline]
        fn le_bytes(self, out: &mut Vec<u8>) {
            out.extend_from_slice(&self.re.to_le_bytes());
            out.extend_from_slice(&self.im.to_le_bytes());
        }
    };
}

impl Scalar for Complex<f64> {
    const COMPLEX: bool = true;
    type Low = Complex<f32>;

    #[inline]
    fn demote(self) -> Complex<f32> {
        Complex::new(self.re as f32, self.im as f32)
    }

    #[inline]
    fn promote(low: Complex<f32>) -> Self {
        Complex::new(low.re as f64, low.im as f64)
    }

    #[inline]
    fn zero() -> Self {
        Complex::new(0.0, 0.0)
    }

    #[inline]
    fn one() -> Self {
        Complex::new(1.0, 0.0)
    }

    #[inline]
    fn from_real(r: f64) -> Self {
        Complex::new(r, 0.0)
    }

    #[inline]
    fn from_parts(re: f64, im: f64) -> Self {
        Complex::new(re, im)
    }

    #[inline]
    fn magnitude(self) -> f64 {
        self.norm()
    }

    #[inline]
    fn magnitude_sq(self) -> f64 {
        self.norm_sqr()
    }

    #[inline]
    fn real(self) -> f64 {
        self.re
    }

    #[inline]
    fn imag(self) -> f64 {
        self.im
    }

    #[inline]
    fn conj(self) -> Self {
        Complex::conj(&self)
    }

    complex_methods!(f64);
}

impl Scalar for f32 {
    const EPSILON: f64 = f32::EPSILON as f64;
    const SAFE_MIN: f64 = f32::MIN_POSITIVE as f64;
    type Low = f32;

    #[inline]
    fn demote(self) -> f32 {
        self
    }

    #[inline]
    fn promote(low: f32) -> Self {
        low
    }
    #[inline]
    fn zero() -> Self {
        0.0
    }

    #[inline]
    fn one() -> Self {
        1.0
    }

    #[inline]
    fn from_real(r: f64) -> Self {
        r as f32
    }

    #[inline]
    fn from_parts(re: f64, _im: f64) -> Self {
        re as f32
    }

    #[inline]
    fn magnitude(self) -> f64 {
        (self as f64).abs()
    }

    #[inline]
    fn magnitude_sq(self) -> f64 {
        let v = self as f64;
        v * v
    }

    #[inline]
    fn real(self) -> f64 {
        self as f64
    }

    #[inline]
    fn conj(self) -> Self {
        self
    }

    #[inline]
    fn recip(self) -> Self {
        1.0 / self
    }

    #[inline(always)]
    fn mul_add(self, a: Self, b: Self) -> Self {
        f32::mul_add(self, a, b)
    }

    #[inline]
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }

    #[inline]
    fn le_bytes(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

impl Scalar for Complex<f32> {
    const EPSILON: f64 = f32::EPSILON as f64;
    const SAFE_MIN: f64 = f32::MIN_POSITIVE as f64;
    const COMPLEX: bool = true;
    type Low = Complex<f32>;

    #[inline]
    fn demote(self) -> Complex<f32> {
        self
    }

    #[inline]
    fn promote(low: Complex<f32>) -> Self {
        low
    }

    #[inline]
    fn zero() -> Self {
        Complex::new(0.0, 0.0)
    }

    #[inline]
    fn one() -> Self {
        Complex::new(1.0, 0.0)
    }

    #[inline]
    fn from_real(r: f64) -> Self {
        Complex::new(r as f32, 0.0)
    }

    #[inline]
    fn from_parts(re: f64, im: f64) -> Self {
        Complex::new(re as f32, im as f32)
    }

    // https://github.com/milanofthe/rslab/issues/292
    #[inline]
    fn magnitude(self) -> f64 {
        (self.re as f64).hypot(self.im as f64)
    }

    #[inline]
    fn magnitude_sq(self) -> f64 {
        let re = self.re as f64;
        let im = self.im as f64;
        re * re + im * im
    }

    #[inline]
    fn real(self) -> f64 {
        self.re as f64
    }

    #[inline]
    fn imag(self) -> f64 {
        self.im as f64
    }

    #[inline]
    fn conj(self) -> Self {
        Complex::conj(&self)
    }

    complex_methods!(f32);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f64_magnitude_and_recip() {
        assert_eq!((-3.0_f64).magnitude(), 3.0);
        assert_eq!((-3.0_f64).magnitude_sq(), 9.0);
        assert_eq!(4.0_f64.recip(), 0.25);
        assert_eq!(<f64 as Scalar>::from_real(5.0), 5.0);
        assert_eq!(2.0_f64.conj(), 2.0);
        assert_eq!(2.0_f64.mul_add(3.0, 1.0), 7.0);
        assert!(<f64 as Scalar>::one().is_finite());
        assert!(!(1.0_f64 / 0.0).is_finite());
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn the_multiply_add_rounds_once_on_aarch64() {
        let e = 2.0_f64.powi(-30);
        assert_eq!(fmadd(1.0 + e, 1.0 - e, -1.0), -e * e);
    }

    #[test]
    fn complex_magnitude() {
        let z = Complex::new(3.0, 4.0);
        assert_eq!(z.magnitude(), 5.0);
        assert_eq!(z.magnitude_sq(), 25.0);
    }

    #[test]
    fn complex_recip_is_algebraic_inverse() {
        let z: Complex<f64> = Complex::new(1.0, 1.0);
        let r = z.recip();
        assert_eq!(r, Complex::new(0.5, -0.5));
        let prod = z * r;
        assert_eq!(prod, Complex::new(1.0, 0.0));
    }

    #[test]
    fn complex_conj_and_identities() {
        let z = Complex::new(3.0, 4.0);
        assert_eq!(z.conj(), Complex::new(3.0, -4.0));
        assert_eq!(<Complex<f64> as Scalar>::zero(), Complex::new(0.0, 0.0));
        assert_eq!(<Complex<f64> as Scalar>::one(), Complex::new(1.0, 0.0));
        assert_eq!(
            <Complex<f64> as Scalar>::from_real(7.0),
            Complex::new(7.0, 0.0)
        );
    }

    #[test]
    fn complex_mul_add() {
        let z: Complex<f64> = Complex::new(1.0, 1.0);
        let r = z.mul_add(Complex::new(1.0, 1.0), Complex::new(1.0, 0.0));
        assert_eq!(r, Complex::new(1.0, 2.0));
    }

    #[test]
    fn low_twin_rounds_and_widens() {
        let z = Complex::new(1.0 / 3.0, -0.1);
        let low: Complex<f32> = z.demote();
        assert_eq!(low, Complex::new(1.0f32 / 3.0, -0.1f32));
        assert_eq!(
            Complex::<f64>::promote(low),
            Complex::new(low.re as f64, low.im as f64)
        );
        assert_eq!(f64::promote(0.25f64.demote()), 0.25);
        assert_eq!(low.demote(), low);
        assert_eq!(f32::promote(0.1f32), 0.1f32);
    }

    #[test]
    fn complex_f32_magnitude_does_not_overflow() {
        let big = Complex::new(f32::MAX, f32::MAX);
        assert!(big.magnitude().is_finite());
        assert!(big.magnitude() > f32::MAX as f64);
    }

    #[test]
    fn complex_is_finite() {
        assert!(Complex::new(1.0, 2.0).is_finite());
        assert!(!Complex::new(f64::NAN, 0.0).is_finite());
        assert!(!Complex::new(0.0, f64::INFINITY).is_finite());
    }

    #[test]
    fn complex_recip_extreme_scales() {
        use crate::test_constants::{LAPACK_THRESHOLD, UC32, UC64};

        let c64_cases = [
            Complex::new(3e154_f64, 4e154),
            Complex::new(4e154_f64, -3e154),
            Complex::new(3e200_f64, 4e200),
            Complex::new(-4e200_f64, 3e200),
            Complex::new(3e-154_f64, 4e-154),
            Complex::new(4e-154_f64, -3e-154),
            Complex::new(3e-200_f64, 4e-200),
            Complex::new(-4e-200_f64, -3e-200),
            Complex::new(1.0_f64, 1e-200),
            Complex::new(1e-200_f64, 1.0),
        ];
        for z in c64_cases {
            let r = z.recip();
            assert!(r.is_finite(), "c64 recip of {z:?} must be finite");
            let err = (z * r - Complex::new(1.0, 0.0)).magnitude();
            assert!(
                err <= LAPACK_THRESHOLD * UC64,
                "c64 z * recip(z) error {err:e} for {z:?}"
            );
        }

        let c32_cases = [
            Complex::new(3e19_f32, 4e19),
            Complex::new(4e19_f32, -3e19),
            Complex::new(3e25_f32, 4e25),
            Complex::new(-4e25_f32, 3e25),
            Complex::new(3e-19_f32, 4e-19),
            Complex::new(4e-19_f32, -3e-19),
            Complex::new(3e-25_f32, 4e-25),
            Complex::new(-4e-25_f32, -3e-25),
            Complex::new(1.0_f32, 1e-25),
            Complex::new(1e-25_f32, 1.0),
        ];
        for z in c32_cases {
            let r = z.recip();
            assert!(r.is_finite(), "c32 recip of {z:?} must be finite");
            let err = (z * r - Complex::new(1.0_f32, 0.0_f32)).magnitude();
            assert!(
                err <= LAPACK_THRESHOLD * UC32,
                "c32 z * recip(z) error {err:e} for {z:?}"
            );
        }
    }
}
