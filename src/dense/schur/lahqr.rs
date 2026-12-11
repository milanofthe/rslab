//! The QR iteration on a small Hessenberg block, LAPACK's `xLAHQR`. A real
//! matrix takes two shifts per step, the eigenvalues of the trailing block
//! of two (with two real ones the one nearer to the corner twice), and
//! reflections of three entries. A complex matrix takes one shift per step,
//! the eigenvalue of that block nearer to the corner, and rotations of two
//! entries, which cost fewer operations per shift. A block of two that
//! deflates is split: a real one into a standard real Schur block
//! (`xLANV2`: equal diagonal entries and off-diagonal entries of opposite
//! signs where its eigenvalues are a complex pair, triangular otherwise), a
//! complex one into a triangle by the rotation onto an eigenvector. `lahqr`
//! updates the whole matrix with `want_t`, so it ends quasi-triangular, and
//! otherwise only the active block, gathers the transformations in `z`
//! where given, and fails with the rows `..i` that did not converge within
//! the budget. A deflation is Ahues and Tisseur's test of `xLAHQR`.
//!
//! A reflection `I - tau v v^H` with `v = (1, v1, v2)` acts on rows by its
//! conjugate transpose from the left ([`reflect_rows`]) and on columns from
//! the right ([`reflect_cols`]), and a rotation `G = [[c, -conj(s)], [s,
//! c]]` with `c` real likewise ([`Rot`]).

use num_complex::Complex;

use crate::constants::{
    BULGE_ROWS, LANV2_SPLIT_ULPS, QR_BUDGET_MIN_ROWS, QR_EXCEPTIONAL_PERIOD, QR_EXCEPTIONAL_SHIFT,
    QR_EXCEPTIONAL_SKEW,
};
use crate::dense::hessenberg::larfg;
use crate::dense::mat::Mat;
use crate::scalar::Scalar;

pub(super) type C = Complex<f64>;

#[inline(always)]
pub(super) fn wide<T: Scalar>(x: T) -> C {
    C::new(x.real(), x.imag())
}

#[inline(always)]
pub(super) fn abs1<T: Scalar>(x: T) -> f64 {
    x.real().abs() + x.imag().abs()
}

#[inline(always)]
pub(super) fn eig22(a: C, b: C, c: C, d: C) -> (C, C) {
    let scale = a.l1_norm() + b.l1_norm() + c.l1_norm() + d.l1_norm();
    if scale == 0.0 {
        return (C::new(0.0, 0.0), C::new(0.0, 0.0));
    }
    let (a, b, c, d) = (a / scale, b / scale, c / scale, d / scale);
    let half = (a + d) * 0.5;
    let root = ((a - half) * (d - half) - b * c).scale(-1.0).sqrt();
    ((half + root) * scale, (half - root) * scale)
}

#[derive(Clone, Copy)]
pub(super) struct Kernel<T> {
    pub(super) scale: T,
    pub(super) w: [T; 2],
    pub(super) u: [T; 2],
}

impl<T: Scalar> Kernel<T> {
    #[inline(always)]
    pub(super) fn left(tau: T, v: [T; 3]) -> Self {
        Kernel {
            scale: tau.conj(),
            w: [v[1].conj(), v[2].conj()],
            u: [v[1], v[2]],
        }
    }

    #[inline(always)]
    pub(super) fn right(tau: T, v: [T; 3]) -> Self {
        Kernel {
            scale: tau,
            w: [v[1], v[2]],
            u: [v[1].conj(), v[2].conj()],
        }
    }

    #[inline(always)]
    pub(super) fn three(&self, a: &mut T, b: &mut T, c: &mut T) {
        let sum = self.scale * (*a + self.w[0] * *b + self.w[1] * *c);
        *a = *a - sum;
        *b = *b - sum * self.u[0];
        *c = *c - sum * self.u[1];
    }

    #[inline(always)]
    pub(super) fn two(&self, a: &mut T, b: &mut T) {
        let sum = self.scale * (*a + self.w[0] * *b);
        *a = *a - sum;
        *b = *b - sum * self.u[0];
    }
}

#[inline(always)]
pub(super) fn columns<T: Scalar>(
    h: &mut Mat<T>,
    k: usize,
    count: usize,
    rows: std::ops::Range<usize>,
) -> (&mut [T], &mut [T], &mut [T]) {
    let ld = h.rows();
    let data = h.col_major_mut();
    let (head, rest) = data.split_at_mut((k + 1) * ld);
    let (x1, rest) = rest.split_at_mut(ld);
    let x2 = if count == BULGE_ROWS {
        &mut rest[..ld][rows.clone()]
    } else {
        &mut []
    };
    (&mut head[k * ld..][rows.clone()], &mut x1[rows], x2)
}

#[derive(Clone, Copy)]
pub(super) struct Rot<T> {
    pub(super) c: f64,
    pub(super) s: T,
}

impl<T: Scalar> Rot<T> {
    #[inline(always)]
    pub(super) fn turn(&self, x: &mut T, y: &mut T, s: T) {
        let c = T::from_real(self.c);
        let (p, q) = (*x, *y);
        *x = c * p + s * q;
        *y = c * q - s.conj() * p;
    }

    #[inline(always)]
    pub(super) fn rows(&self, h: &mut Mat<T>, i: usize, cols: std::ops::Range<usize>) {
        let ld = h.rows();
        super::simd::rotate_rows(h.col_major_mut(), ld, i, cols, *self);
    }

    #[inline(always)]
    pub(super) fn cols(&self, h: &mut Mat<T>, j: usize, rows: std::ops::Range<usize>) {
        let (x, y, _) = columns(h, j, 2, rows);
        if super::simd::rotate(x, y, *self) {
            return;
        }
        for (a, b) in x.iter_mut().zip(y.iter_mut()) {
            self.turn(a, b, self.s);
        }
    }
}

#[inline(always)]
pub(super) fn lartg<T: Scalar>(f: T, g: T) -> Rot<T> {
    let (f2, g2) = (f.magnitude_sq(), g.magnitude_sq());
    let h2 = f2 + g2;
    if g2 > 0.0 && f2 > f64::MIN_POSITIVE.sqrt() && h2 < f64::MAX.sqrt() {
        let d = (f2 * h2).sqrt();
        let s = (wide(f) / d).conj() * wide(g);
        return Rot {
            c: f2 / d,
            s: T::from_parts(s.re, s.im),
        };
    }
    let (fa, ga) = (f.magnitude(), g.magnitude());
    if ga == 0.0 {
        return Rot {
            c: 1.0,
            s: T::zero(),
        };
    }
    if fa == 0.0 {
        return Rot {
            c: 0.0,
            s: g * T::from_real(1.0 / ga),
        };
    }
    let d = fa.hypot(ga);
    let phase = f * T::from_real(1.0 / fa);
    Rot {
        c: fa / d,
        s: phase.conj() * g * T::from_real(1.0 / d),
    }
}

#[inline(always)]
pub(super) fn lanv2(a: f64, b: f64, c: f64, d: f64) -> ([f64; 4], f64, f64) {
    let (mut a, mut b, mut c, mut d) = (a, b, c, d);
    let sign = |x: f64, y: f64| if y >= 0.0 { x.abs() } else { -x.abs() };
    let eps = f64::EPSILON;
    let (cs, sn);
    if c == 0.0 {
        (cs, sn) = (1.0, 0.0);
    } else if b == 0.0 {
        (cs, sn) = (0.0, 1.0);
        std::mem::swap(&mut a, &mut d);
        b = -c;
        c = 0.0;
    } else if a - d == 0.0 && sign(1.0, b) != sign(1.0, c) {
        (cs, sn) = (1.0, 0.0);
    } else {
        let temp = a - d;
        let p = 0.5 * temp;
        let bcmax = b.abs().max(c.abs());
        let bcmis = b.abs().min(c.abs()) * sign(1.0, b) * sign(1.0, c);
        let scale = p.abs().max(bcmax);
        let z = (p / scale) * p + (bcmax / scale) * bcmis;
        if z >= LANV2_SPLIT_ULPS * eps {
            let z = p + sign(scale.sqrt() * z.sqrt(), p);
            a = d + z;
            d -= (bcmax / z) * bcmis;
            let tau = c.hypot(z);
            (cs, sn) = (z / tau, c / tau);
            b -= c;
            c = 0.0;
        } else {
            let sigma = b + c;
            let tau = sigma.hypot(temp);
            let mut cs0 = (0.5 * (1.0 + sigma.abs() / tau)).sqrt();
            let mut sn0 = -(p / (tau * cs0)) * sign(1.0, sigma);
            let aa = a * cs0 + b * sn0;
            let bb = -a * sn0 + b * cs0;
            let cc = c * cs0 + d * sn0;
            let dd = -c * sn0 + d * cs0;
            b = bb * cs0 + dd * sn0;
            c = -aa * sn0 + cc * cs0;
            let temp = 0.5 * ((aa * cs0 + cc * sn0) + (-bb * sn0 + dd * cs0));
            a = temp;
            d = temp;
            if c != 0.0 {
                if b != 0.0 {
                    if sign(1.0, b) == sign(1.0, c) {
                        let sab = b.abs().sqrt();
                        let sac = c.abs().sqrt();
                        let p = sign(sab * sac, c);
                        let tau = 1.0 / (b + c).abs().sqrt();
                        a = temp + p;
                        d = temp - p;
                        b -= c;
                        c = 0.0;
                        let (cs1, sn1) = (sab * tau, sac * tau);
                        let t = cs0 * cs1 - sn0 * sn1;
                        sn0 = cs0 * sn1 + sn0 * cs1;
                        cs0 = t;
                    }
                } else {
                    b = -c;
                    c = 0.0;
                    let t = cs0;
                    cs0 = -sn0;
                    sn0 = t;
                }
            }
            (cs, sn) = (cs0, sn0);
        }
    }
    ([a, b, c, d], cs, sn)
}

#[inline(always)]
pub(super) fn split_pair<T: Scalar>(
    h: &mut Mat<T>,
    z: Option<&mut Mat<T>>,
    i: usize,
    rows_start: usize,
    cols_end: usize,
) {
    let rot = if T::COMPLEX {
        let (a, b, c, d) = (h[(i, i)], h[(i, i + 1)], h[(i + 1, i)], h[(i + 1, i + 1)]);
        let (lambda, _) = eig22(wide(a), wide(b), wide(c), wide(d));
        let lambda = T::from_parts(lambda.re, lambda.im);
        let (x0, x1) = if b.magnitude() + (lambda - a).magnitude()
            >= (lambda - d).magnitude() + c.magnitude()
        {
            (b, lambda - a)
        } else {
            (lambda - d, c)
        };
        let length = x0.magnitude().hypot(x1.magnitude());
        if length == 0.0 {
            return;
        }
        if x0.magnitude() == 0.0 {
            Rot {
                c: 0.0,
                s: T::one(),
            }
        } else {
            let phase = x0.conj() * T::from_real(1.0 / x0.magnitude());
            Rot {
                c: x0.magnitude() / length,
                s: x1 * phase * T::from_real(1.0 / length),
            }
        }
    } else {
        let (block, cs, sn) = lanv2(
            h[(i, i)].real(),
            h[(i, i + 1)].real(),
            h[(i + 1, i)].real(),
            h[(i + 1, i + 1)].real(),
        );
        h[(i, i)] = T::from_real(block[0]);
        h[(i, i + 1)] = T::from_real(block[1]);
        h[(i + 1, i)] = T::from_real(block[2]);
        h[(i + 1, i + 1)] = T::from_real(block[3]);
        let rot = Rot {
            c: cs,
            s: T::from_real(sn),
        };
        rot.rows(h, i, i + 2..cols_end);
        rot.cols(h, i, rows_start..i);
        if let Some(z) = z {
            let rows = z.rows();
            rot.cols(z, i, 0..rows);
        }
        return;
    };
    rot.rows(h, i, i..cols_end);
    rot.cols(h, i, rows_start..i + 2);
    h[(i + 1, i)] = T::zero();
    if let Some(z) = z {
        let rows = z.rows();
        rot.cols(z, i, 0..rows);
    }
}

pub(super) fn block_eigenvalues<T: Scalar>(h: &Mat<T>, lo: usize, hi: usize, out: &mut [C]) {
    let mut i = lo;
    while i < hi {
        if i + 1 < hi && h[(i + 1, i)] != T::zero() {
            let (a, b) = eig22(
                wide(h[(i, i)]),
                wide(h[(i, i + 1)]),
                wide(h[(i + 1, i)]),
                wide(h[(i + 1, i + 1)]),
            );
            out[i - lo] = a;
            out[i + 1 - lo] = b;
            i += 2;
        } else {
            out[i - lo] = wide(h[(i, i)]);
            i += 1;
        }
    }
}

#[inline(always)]
pub(super) fn shift_column<T: Scalar>(h: &Mat<T>, i: usize, nr: usize, s1: C, s2: C) -> [T; 3] {
    let at = |r: usize, c: usize| wide(h[(i + r, i + c)]);
    let (h00, h10) = (at(0, 0), at(1, 0));
    let h20 = if nr == BULGE_ROWS {
        at(2, 0)
    } else {
        C::new(0.0, 0.0)
    };
    let s = (h00 - s2).l1_norm() + h10.l1_norm() + h20.l1_norm();
    if s == 0.0 {
        return [T::zero(); BULGE_ROWS];
    }
    let (h10s, h20s) = (h10 / s, h20 / s);
    let mut v0 = (h00 - s1) * ((h00 - s2) / s) + at(0, 1) * h10s;
    let mut v1 = h10s * (h00 + at(1, 1) - s1 - s2);
    let mut v2 = C::new(0.0, 0.0);
    if nr == BULGE_ROWS {
        v0 += at(0, 2) * h20s;
        v1 += at(1, 2) * h20s;
        v2 = h20s * (h00 + at(2, 2) - s1 - s2) + h10s * at(2, 1);
    }
    let to = |z: C| T::from_parts(z.re, z.im);
    [to(v0), to(v1), to(v2)]
}

#[inline(always)]
pub(super) fn wilkinson<T: Scalar>(h: &Mat<T>, i: usize) -> (C, C) {
    let (a, b, c, d) = (
        wide(h[(i - 2, i - 2)]),
        wide(h[(i - 2, i - 1)]),
        wide(h[(i - 1, i - 2)]),
        wide(h[(i - 1, i - 1)]),
    );
    pair::<T>(a, b, c, d, d)
}

#[inline(always)]
pub(super) fn pair<T: Scalar>(a: C, b: C, c: C, d: C, near: C) -> (C, C) {
    let (s1, s2) = eig22(a, b, c, d);
    if !T::COMPLEX && s1.im == 0.0 && s2.im == 0.0 {
        let best = if (s1 - near).norm() <= (s2 - near).norm() {
            s1
        } else {
            s2
        };
        return (best, best);
    }
    (s1, s2)
}

#[inline(always)]
pub(super) fn exceptional<T: Scalar>(diag: T, s: f64) -> (C, C) {
    let a = wide(diag) + C::new(QR_EXCEPTIONAL_SHIFT * s, 0.0);
    let (b, c) = (C::new(QR_EXCEPTIONAL_SKEW * s, 0.0), C::new(s, 0.0));
    pair::<T>(a, b, c, a, a)
}

#[inline(always)]
pub(super) fn negligible<T: Scalar>(
    h: &Mat<T>,
    k: usize,
    lo: usize,
    hi: usize,
    ulp: f64,
    small: f64,
) -> bool {
    let sub = abs1(h[(k, k - 1)]);
    if sub <= small {
        return true;
    }
    let mut tst = abs1(h[(k - 1, k - 1)]) + abs1(h[(k, k)]);
    if tst == 0.0 {
        if k >= lo + 2 {
            tst += abs1(h[(k - 1, k - 2)]);
        }
        if k + 1 < hi {
            tst += abs1(h[(k + 1, k)]);
        }
    }
    if sub > ulp * tst {
        return false;
    }
    let up = abs1(h[(k - 1, k)]);
    let ab = sub.max(up);
    let ba = sub.min(up);
    let diff = abs1(h[(k, k)] - h[(k - 1, k - 1)]);
    let aa = abs1(h[(k, k)]).max(diff);
    let bb = abs1(h[(k, k)]).min(diff);
    let s = aa + ab;
    ba * (ab / s) <= small.max(ulp * (bb * (aa / s)))
}

#[inline(always)]
pub(super) fn reflect_rows<T: Scalar>(
    h: &mut Mat<T>,
    k: usize,
    nr: usize,
    tau: T,
    v: [T; 3],
    cols: std::ops::Range<usize>,
) {
    let kernel = Kernel::left(tau, v);
    let ld = h.rows();
    let data = h.col_major_mut();
    if nr == BULGE_ROWS {
        super::simd::reflect3_rows(data, ld, k, cols, kernel);
        return;
    }
    for j in cols {
        match &mut data[j * ld + k..j * ld + k + nr] {
            [a, b, c] => kernel.three(a, b, c),
            [a, b] => kernel.two(a, b),
            _ => unreachable!("a reflection of two or three entries"),
        }
    }
}

#[inline(always)]
pub(super) fn reflect_cols<T: Scalar>(
    h: &mut Mat<T>,
    k: usize,
    nr: usize,
    tau: T,
    v: [T; 3],
    rows: std::ops::Range<usize>,
) {
    let kernel = Kernel::right(tau, v);
    let (x0, x1, x2) = columns(h, k, nr, rows);
    if nr == BULGE_ROWS {
        if super::simd::reflect3(x0, x1, x2, kernel) {
            return;
        }
        for ((a, b), c) in x0.iter_mut().zip(x1.iter_mut()).zip(x2.iter_mut()) {
            kernel.three(a, b, c);
        }
    } else {
        for (a, b) in x0.iter_mut().zip(x1.iter_mut()) {
            kernel.two(a, b);
        }
    }
}

pub(super) fn lahqr<T: Scalar>(
    h: &mut Mat<T>,
    z: Option<&mut Mat<T>>,
    lo: usize,
    hi: usize,
    want_t: bool,
) -> Result<(), usize> {
    struct Op<'a, T> {
        h: &'a mut Mat<T>,
        z: Option<&'a mut Mat<T>>,
        range: (usize, usize),
        want_t: bool,
    }
    impl<T: Scalar> pulp::WithSimd for Op<'_, T> {
        type Output = Result<(), usize>;
        #[inline(always)]
        fn with_simd<S: pulp::Simd>(self, _: S) -> Self::Output {
            lahqr_body(self.h, self.z, self.range.0, self.range.1, self.want_t)
        }
    }
    pulp::Arch::new().dispatch(Op {
        h,
        z,
        range: (lo, hi),
        want_t,
    })
}

#[inline(always)]
fn lahqr_body<T: Scalar>(
    h: &mut Mat<T>,
    mut z: Option<&mut Mat<T>>,
    lo: usize,
    hi: usize,
    want_t: bool,
) -> Result<(), usize> {
    let n = h.rows();
    if hi <= lo + 1 {
        return Ok(());
    }
    for j in lo..hi.saturating_sub(BULGE_ROWS) {
        h[(j + 2, j)] = T::zero();
        h[(j + BULGE_ROWS, j)] = T::zero();
    }
    if hi >= lo + BULGE_ROWS {
        h[(hi - 1, hi - BULGE_ROWS)] = T::zero();
    }
    let ulp = T::EPSILON;
    let small = T::SAFE_MIN * ((hi - lo) as f64 / ulp);
    let budget = crate::constants::QR_ITER_PER_DIM * (hi - lo).max(QR_BUDGET_MIN_ROWS);
    let (mut i1, mut i2) = (0, n);
    let mut defl = 0usize;
    let mut i = hi;
    while i > lo {
        let mut l = lo;
        let mut converged = false;
        for _ in 0..=budget {
            let mut k = i - 1;
            while k > l {
                if negligible(h, k, l, i, ulp, small) {
                    break;
                }
                k -= 1;
            }
            l = k;
            if l > lo {
                h[(l, l - 1)] = T::zero();
            }
            if l + 2 >= i {
                converged = true;
                break;
            }
            defl += 1;
            if !want_t {
                (i1, i2) = (l, i);
            }
            let (s1, s2) = if defl.is_multiple_of(2 * QR_EXCEPTIONAL_PERIOD) {
                let s = abs1(h[(l + 1, l)]) + abs1(h[(l + 2, l + 1)]);
                exceptional(h[(l, l)], s)
            } else if defl.is_multiple_of(QR_EXCEPTIONAL_PERIOD) {
                let s = abs1(h[(i - 1, i - 2)]) + abs1(h[(i - 2, i - BULGE_ROWS)]);
                exceptional(h[(i - 1, i - 1)], s)
            } else {
                wilkinson(h, i)
            };
            if T::COMPLEX {
                single_step(h, z.as_deref_mut(), (l, i), (i1, i2), (s1, s2), ulp);
            } else {
                double_step(h, z.as_deref_mut(), (l, i), (i1, i2), (s1, s2), ulp);
            }
        }
        if !converged {
            return Err(i);
        }
        if l + 2 == i {
            let (rows_start, cols_end) = if want_t { (0, n) } else { (l, i) };
            split_pair(h, z.as_deref_mut(), l, rows_start, cols_end);
        }
        defl = 0;
        i = l;
    }
    Ok(())
}

#[inline(always)]
fn double_step<T: Scalar>(
    h: &mut Mat<T>,
    mut z: Option<&mut Mat<T>>,
    (l, i): (usize, usize),
    (i1, i2): (usize, usize),
    (s1, s2): (C, C),
    ulp: f64,
) {
    rsprobe::add!("double steps", 1);
    let mut m = i - BULGE_ROWS;
    let mut v;
    loop {
        v = shift_column(h, m, BULGE_ROWS, s1, s2);
        let scale = abs1(v[0]) + abs1(v[1]) + abs1(v[2]);
        if scale > 0.0 {
            let inv = T::from_real(1.0 / scale);
            v = [v[0] * inv, v[1] * inv, v[2] * inv];
        }
        if m == l {
            break;
        }
        let h00 = abs1(h[(m, m - 1)]) * (abs1(v[1]) + abs1(v[2]));
        let h01 = ulp
            * abs1(v[0])
            * (abs1(h[(m - 1, m - 1)]) + abs1(h[(m, m)]) + abs1(h[(m + 1, m + 1)]));
        if h00 <= h01 {
            break;
        }
        m -= 1;
    }
    for k in m..i - 1 {
        let nr = BULGE_ROWS.min(i - k);
        if k > m {
            v = [
                h[(k, k - 1)],
                h[(k + 1, k - 1)],
                if nr == BULGE_ROWS {
                    h[(k + 2, k - 1)]
                } else {
                    T::zero()
                },
            ];
        }
        let (head, tail) = v.split_at_mut(1);
        let tau = larfg(&mut head[0], &mut tail[..nr - 1]);
        if k > m {
            h[(k, k - 1)] = v[0];
            h[(k + 1, k - 1)] = T::zero();
            if nr == BULGE_ROWS {
                h[(k + 2, k - 1)] = T::zero();
            }
        } else if m > l {
            h[(k, k - 1)] = h[(k, k - 1)] * (T::one() - tau.conj());
        }
        v[0] = T::one();
        reflect_rows(h, k, nr, tau, v, k..i2);
        reflect_cols(h, k, nr, tau, v, i1..(k + BULGE_ROWS + 1).min(i));
        if let Some(z) = z.as_deref_mut() {
            let rows = z.rows();
            reflect_cols(z, k, nr, tau, v, 0..rows);
        }
    }
}

#[inline(always)]
fn single_step<T: Scalar>(
    h: &mut Mat<T>,
    mut z: Option<&mut Mat<T>>,
    (l, i): (usize, usize),
    (i1, i2): (usize, usize),
    (s1, s2): (C, C),
    ulp: f64,
) {
    rsprobe::add!("single steps", 1);
    let corner = wide(h[(i - 1, i - 1)]);
    let near = if (s1 - corner).l1_norm() <= (s2 - corner).l1_norm() {
        s1
    } else {
        s2
    };
    let shift = T::from_parts(near.re, near.im);
    let mut m = i - 2;
    while m > l {
        let (h11, h22) = (h[(m, m)], h[(m + 1, m + 1)]);
        let (h11s, h21) = (h11 - shift, abs1(h[(m + 1, m)]));
        let scale = abs1(h11s) + h21;
        if abs1(h[(m, m - 1)]) * (h21 / scale)
            <= ulp * (abs1(h11s) / scale) * (abs1(h11) + abs1(h22))
        {
            break;
        }
        m -= 1;
    }
    for k in m..i - 1 {
        let (rot, from) = if k == m {
            let rot = lartg(h[(m, m)] - shift, h[(m + 1, m)]);
            if m > l {
                h[(m, m - 1)] = h[(m, m - 1)] * T::from_real(rot.c);
            }
            (rot, k)
        } else {
            (lartg(h[(k, k - 1)], h[(k + 1, k - 1)]), k - 1)
        };
        rot.rows(h, k, from..i2);
        if k > m {
            h[(k + 1, k - 1)] = T::zero();
        }
        rot.cols(h, k, i1..(k + BULGE_ROWS).min(i));
        if let Some(z) = z.as_deref_mut() {
            let rows = z.rows();
            rot.cols(z, k, 0..rows);
        }
    }
}
