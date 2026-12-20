//! Runtime-dispatched SIMD kernels (`pulp`) for vector arithmetic and
//! blocked multi-column orthogonalization passes.

use std::any::TypeId;

use num_complex::Complex;
use pulp::{Arch, Simd, WithSimd};

use crate::constants::{KRYLOV_PANEL_UNROLL, KRYLOV_SIMD_TILE};
use crate::scalar::Scalar;
use crate::stored::Rows;

pub(super) fn is_simd_scalar<T: Scalar>() -> bool {
    let id = TypeId::of::<T>();
    id == TypeId::of::<f64>()
        || id == TypeId::of::<Complex<f64>>()
        || id == TypeId::of::<f32>()
        || id == TypeId::of::<Complex<f32>>()
}

trait SimdField: Scalar {
    type Reg<S: Simd>: Copy;

    fn split_ref<S: Simd>(x: &[Self]) -> (&[Self::Reg<S>], &[Self]);
    fn split_mut<S: Simd>(x: &mut [Self]) -> (&mut [Self::Reg<S>], &mut [Self]);
    fn fill_reg<S: Simd>(s: S, x: Self) -> Self::Reg<S>;
    fn reg_add<S: Simd>(s: S, a: Self::Reg<S>, b: Self::Reg<S>) -> Self::Reg<S>;
    fn reg_mul<S: Simd>(s: S, a: Self::Reg<S>, b: Self::Reg<S>) -> Self::Reg<S>;
    fn reg_fma<S: Simd>(s: S, a: Self::Reg<S>, b: Self::Reg<S>, c: Self::Reg<S>) -> Self::Reg<S>;
    fn reg_cfma<S: Simd>(s: S, a: Self::Reg<S>, b: Self::Reg<S>, c: Self::Reg<S>) -> Self::Reg<S>;
    fn hsum<S: Simd>(s: S, a: Self::Reg<S>) -> Self;
    fn norm_sq_simd<S: Simd>(s: S, x: &[Self]) -> f64;
}

#[inline(always)]
fn norm_sq_f64<S: Simd>(s: S, x: &[f64]) -> f64 {
    let (h, t) = S::as_simd_f64s(x);
    let z = s.splat_f64s(0.0);
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    let (chunks, rem) = h.as_chunks::<KRYLOV_PANEL_UNROLL>();
    for c in chunks {
        a0 = s.mul_add_e_f64s(c[0], c[0], a0);
        a1 = s.mul_add_e_f64s(c[1], c[1], a1);
        a2 = s.mul_add_e_f64s(c[2], c[2], a2);
        a3 = s.mul_add_e_f64s(c[3], c[3], a3);
    }
    for &v in rem {
        a0 = s.mul_add_e_f64s(v, v, a0);
    }
    let sum = s.add_f64s(s.add_f64s(a0, a1), s.add_f64s(a2, a3));
    s.reduce_sum_f64s(sum) + t.iter().map(|&v| v * v).sum::<f64>()
}

#[inline(always)]
fn norm_sq_c64<S: Simd>(s: S, x: &[Complex<f64>]) -> f64 {
    // SAFETY: `Complex<f64>` is `#[repr(C)]` with two contiguous `f64` fields.
    let flat = unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<f64>(), 2 * x.len()) };
    norm_sq_f64(s, flat)
}

macro_rules! impl_simd_field {
    ($ty:ty, $vec:ident, $as:ident, $as_mut:ident, $splat:ident, $add:ident, $mul:ident, $madd:ident, $cmadd:ident, $red:ident, $nsq:expr) => {
        impl SimdField for $ty {
            type Reg<S: Simd> = S::$vec;
            #[inline(always)]
            fn split_ref<S: Simd>(x: &[Self]) -> (&[S::$vec], &[Self]) {
                S::$as(x)
            }
            #[inline(always)]
            fn split_mut<S: Simd>(x: &mut [Self]) -> (&mut [S::$vec], &mut [Self]) {
                S::$as_mut(x)
            }
            #[inline(always)]
            fn fill_reg<S: Simd>(s: S, x: Self) -> S::$vec {
                s.$splat(x)
            }
            #[inline(always)]
            fn reg_add<S: Simd>(s: S, a: S::$vec, b: S::$vec) -> S::$vec {
                s.$add(a, b)
            }
            #[inline(always)]
            fn reg_mul<S: Simd>(s: S, a: S::$vec, b: S::$vec) -> S::$vec {
                s.$mul(a, b)
            }
            #[inline(always)]
            fn reg_fma<S: Simd>(s: S, a: S::$vec, b: S::$vec, c: S::$vec) -> S::$vec {
                s.$madd(a, b, c)
            }
            #[inline(always)]
            fn reg_cfma<S: Simd>(s: S, a: S::$vec, b: S::$vec, c: S::$vec) -> S::$vec {
                s.$cmadd(a, b, c)
            }
            #[inline(always)]
            fn hsum<S: Simd>(s: S, a: S::$vec) -> Self {
                s.$red(a)
            }
            #[inline(always)]
            fn norm_sq_simd<S: Simd>(s: S, x: &[Self]) -> f64 {
                ($nsq)(s, x)
            }
        }
    };
}

impl_simd_field!(
    f64,
    f64s,
    as_simd_f64s,
    as_mut_simd_f64s,
    splat_f64s,
    add_f64s,
    mul_f64s,
    mul_add_e_f64s,
    mul_add_e_f64s,
    reduce_sum_f64s,
    norm_sq_f64
);
impl_simd_field!(
    f32,
    f32s,
    as_simd_f32s,
    as_mut_simd_f32s,
    splat_f32s,
    add_f32s,
    mul_f32s,
    mul_add_e_f32s,
    mul_add_e_f32s,
    reduce_sum_f32s,
    |_s, x: &[f32]| x.iter().map(|&v| (v as f64) * (v as f64)).sum()
);
impl_simd_field!(
    Complex<f64>,
    c64s,
    as_simd_c64s,
    as_mut_simd_c64s,
    splat_c64s,
    add_c64s,
    mul_c64s,
    mul_add_e_c64s,
    conj_mul_add_e_c64s,
    reduce_sum_c64s,
    norm_sq_c64
);
impl_simd_field!(
    Complex<f32>,
    c32s,
    as_simd_c32s,
    as_mut_simd_c32s,
    splat_c32s,
    add_c32s,
    mul_c32s,
    mul_add_e_c32s,
    conj_mul_add_e_c32s,
    reduce_sum_c32s,
    |_s, x: &[Complex<f32>]| x.iter().map(|v| v.magnitude_sq()).sum()
);

#[inline(always)]
fn dot_fma<U: SimdField, S: Simd, const CONJ: bool>(
    s: S,
    a: U::Reg<S>,
    b: U::Reg<S>,
    c: U::Reg<S>,
) -> U::Reg<S> {
    if CONJ {
        U::reg_cfma(s, a, b, c)
    } else {
        U::reg_fma(s, a, b, c)
    }
}

#[inline(always)]
fn dot_simd<U: SimdField, S: Simd, const CONJ: bool>(s: S, x: &[U], y: &[U]) -> U {
    let ((xh, xt), (yh, yt)) = (U::split_ref::<S>(x), U::split_ref::<S>(y));
    let z = U::fill_reg(s, U::zero());
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    let ((xc, xrem), (yc, yrem)) = (
        xh.as_chunks::<KRYLOV_PANEL_UNROLL>(),
        yh.as_chunks::<KRYLOV_PANEL_UNROLL>(),
    );
    for (xb, yb) in xc.iter().zip(yc) {
        a0 = dot_fma::<U, S, CONJ>(s, xb[0], yb[0], a0);
        a1 = dot_fma::<U, S, CONJ>(s, xb[1], yb[1], a1);
        a2 = dot_fma::<U, S, CONJ>(s, xb[2], yb[2], a2);
        a3 = dot_fma::<U, S, CONJ>(s, xb[3], yb[3], a3);
    }
    for (&xv, &yv) in xrem.iter().zip(yrem) {
        a0 = dot_fma::<U, S, CONJ>(s, xv, yv, a0);
    }
    let mut acc = U::hsum(
        s,
        U::reg_add(s, U::reg_add(s, a0, a1), U::reg_add(s, a2, a3)),
    );
    for (&xv, &yv) in xt.iter().zip(yt) {
        acc = acc + if CONJ { xv.conj() * yv } else { xv * yv };
    }
    acc
}

#[inline(always)]
fn dot2_simd<U: SimdField, S: Simd>(s: S, v: &[U], u: &[U], w: &[U]) -> (U, U) {
    let (vh, vt) = U::split_ref::<S>(v);
    let (uh, ut) = U::split_ref::<S>(u);
    let (wh, wt) = U::split_ref::<S>(w);
    let mut au = U::fill_reg(s, U::zero());
    let mut aw = au;
    for ((&vv, &uv), &wv) in vh.iter().zip(uh).zip(wh) {
        au = U::reg_cfma(s, vv, uv, au);
        aw = U::reg_cfma(s, vv, wv, aw);
    }
    let (mut su, mut sw) = (U::hsum(s, au), U::hsum(s, aw));
    for ((&vv, &uv), &wv) in vt.iter().zip(ut).zip(wt) {
        let vc = vv.conj();
        su = su + vc * uv;
        sw = sw + vc * wv;
    }
    (su, sw)
}

#[inline(always)]
fn dot2_4col_simd<U: SimdField, S: Simd>(s: S, v: [&[U]; 4], u: &[U], w: &[U]) -> ([U; 4], [U; 4]) {
    let ((uh, ut), (wh, wt)) = (U::split_ref::<S>(u), U::split_ref::<S>(w));
    let [(v0h, v0t), (v1h, v1t), (v2h, v2t), (v3h, v3t)] = v.map(U::split_ref::<S>);
    let z = U::fill_reg(s, U::zero());
    let (mut u0, mut u1, mut u2, mut u3) = (z, z, z, z);
    let (mut w0, mut w1, mut w2, mut w3) = (z, z, z, z);
    for j in 0..uh.len() {
        let (uj, wj) = (uh[j], wh[j]);
        let (x0, x1, x2, x3) = (v0h[j], v1h[j], v2h[j], v3h[j]);
        u0 = U::reg_cfma(s, x0, uj, u0);
        w0 = U::reg_cfma(s, x0, wj, w0);
        u1 = U::reg_cfma(s, x1, uj, u1);
        w1 = U::reg_cfma(s, x1, wj, w1);
        u2 = U::reg_cfma(s, x2, uj, u2);
        w2 = U::reg_cfma(s, x2, wj, w2);
        u3 = U::reg_cfma(s, x3, uj, u3);
        w3 = U::reg_cfma(s, x3, wj, w3);
    }
    let mut su = [u0, u1, u2, u3].map(|a| U::hsum(s, a));
    let mut sw = [w0, w1, w2, w3].map(|a| U::hsum(s, a));
    let tails = [v0t, v1t, v2t, v3t];
    for j in 0..ut.len() {
        let (uj, wj) = (ut[j], wt[j]);
        for c in 0..KRYLOV_PANEL_UNROLL {
            let vc = tails[c][j].conj();
            su[c] = su[c] + vc * uj;
            sw[c] = sw[c] + vc * wj;
        }
    }
    (su, sw)
}

#[inline(always)]
fn dot1_4col_simd<U: SimdField, S: Simd>(s: S, v: [&[U]; 4], w: &[U]) -> [U; 4] {
    let (wh, wt) = U::split_ref::<S>(w);
    let [(v0h, v0t), (v1h, v1t), (v2h, v2t), (v3h, v3t)] = v.map(U::split_ref::<S>);
    let z = U::fill_reg(s, U::zero());
    let (mut a0, mut a1, mut a2, mut a3) = (z, z, z, z);
    for j in 0..wh.len() {
        let wj = wh[j];
        a0 = U::reg_cfma(s, v0h[j], wj, a0);
        a1 = U::reg_cfma(s, v1h[j], wj, a1);
        a2 = U::reg_cfma(s, v2h[j], wj, a2);
        a3 = U::reg_cfma(s, v3h[j], wj, a3);
    }
    let mut out = [a0, a1, a2, a3].map(|a| U::hsum(s, a));
    let tails = [v0t, v1t, v2t, v3t];
    for j in 0..wt.len() {
        let wj = wt[j];
        for c in 0..KRYLOV_PANEL_UNROLL {
            out[c] = out[c] + tails[c][j].conj() * wj;
        }
    }
    out
}

#[inline(always)]
fn vec_update_simd<U: SimdField, S: Simd, const XPAY: bool>(s: S, x: &[U], a: U, out: &mut [U]) {
    let av = U::fill_reg(s, a);
    let ((xh, xt), (oh, ot)) = (U::split_ref::<S>(x), U::split_mut::<S>(out));
    for (o, &xv) in oh.iter_mut().zip(xh) {
        *o = if XPAY {
            U::reg_fma(s, av, *o, xv)
        } else {
            U::reg_fma(s, av, xv, *o)
        };
    }
    for (o, &xv) in ot.iter_mut().zip(xt) {
        *o = if XPAY { xv + a * *o } else { *o + a * xv };
    }
}

#[inline(always)]
fn axpy1_4col_simd<U: SimdField, S: Simd>(s: S, v: [&[U]; 4], a: [U; 4], out: &mut [U]) {
    let (oh, ot) = U::split_mut::<S>(out);
    let [(v0h, v0t), (v1h, v1t), (v2h, v2t), (v3h, v3t)] = v.map(U::split_ref::<S>);
    let [a0, a1, a2, a3] = a.map(|c| U::fill_reg(s, c));
    for j in 0..oh.len() {
        let d0 = U::reg_fma(s, a0, v0h[j], U::reg_mul(s, a1, v1h[j]));
        let d1 = U::reg_fma(s, a2, v2h[j], U::reg_mul(s, a3, v3h[j]));
        oh[j] = U::reg_add(s, oh[j], U::reg_add(s, d0, d1));
    }
    for j in 0..ot.len() {
        ot[j] = ot[j] + a[0] * v0t[j] + a[1] * v1t[j] + a[2] * v2t[j] + a[3] * v3t[j];
    }
}

#[inline(always)]
fn axpy2_1col_simd<U: SimdField, S: Simd>(s: S, v: &[U], a: U, u: &mut [U], b: U, w: &mut [U]) {
    let (av, bv) = (U::fill_reg(s, a), U::fill_reg(s, b));
    let ((vh, vt), (uh, ut), (wh, wt)) = (
        U::split_ref::<S>(v),
        U::split_mut::<S>(u),
        U::split_mut::<S>(w),
    );
    for ((uj, wj), &vj) in uh.iter_mut().zip(wh.iter_mut()).zip(vh) {
        *uj = U::reg_fma(s, av, vj, *uj);
        *wj = U::reg_fma(s, bv, vj, *wj);
    }
    for ((uj, wj), &vj) in ut.iter_mut().zip(wt.iter_mut()).zip(vt) {
        *uj = *uj + a * vj;
        *wj = *wj + b * vj;
    }
}

#[inline(always)]
fn axpy2_4col_simd<U: SimdField, S: Simd>(
    s: S,
    v: [&[U]; 4],
    a: [U; 4],
    u: &mut [U],
    b: [U; 4],
    w: &mut [U],
) {
    let ((uh, ut), (wh, wt)) = (U::split_mut::<S>(u), U::split_mut::<S>(w));
    let [(v0h, v0t), (v1h, v1t), (v2h, v2t), (v3h, v3t)] = v.map(U::split_ref::<S>);
    let [a0, a1, a2, a3] = a.map(|c| U::fill_reg(s, c));
    let [b0, b1, b2, b3] = b.map(|c| U::fill_reg(s, c));
    for j in 0..uh.len() {
        let (x0, x1, x2, x3) = (v0h[j], v1h[j], v2h[j], v3h[j]);
        let du = U::reg_add(
            s,
            U::reg_fma(s, a0, x0, U::reg_mul(s, a1, x1)),
            U::reg_fma(s, a2, x2, U::reg_mul(s, a3, x3)),
        );
        let dw = U::reg_add(
            s,
            U::reg_fma(s, b0, x0, U::reg_mul(s, b1, x1)),
            U::reg_fma(s, b2, x2, U::reg_mul(s, b3, x3)),
        );
        uh[j] = U::reg_add(s, uh[j], du);
        wh[j] = U::reg_add(s, wh[j], dw);
    }
    for j in 0..ut.len() {
        let (x0, x1, x2, x3) = (v0t[j], v1t[j], v2t[j], v3t[j]);
        ut[j] = ut[j] + a[0] * x0 + a[1] * x1 + a[2] * x2 + a[3] * x3;
        wt[j] = wt[j] + b[0] * x0 + b[1] * x1 + b[2] * x2 + b[3] * x3;
    }
}

#[inline(always)]
unsafe fn widen_col<U: SimdField>(
    p: *const U::Low,
    offset: usize,
    len: usize,
    buf: &mut [U; KRYLOV_SIMD_TILE],
) -> &[U] {
    // SAFETY: caller guarantees `[offset, offset + len)` is initialized and immutable.
    let src = unsafe { std::slice::from_raw_parts(p.add(offset), len) };
    for (d, &v) in buf[..len].iter_mut().zip(src) {
        *d = U::promote(v);
    }
    &buf[..len]
}

trait TileVisitor<U: SimdField> {
    type Output;
    fn on4<S: Simd>(&mut self, simd: S, t0: usize, tlen: usize, i: usize, vs: [&[U]; 4]);
    fn on1<S: Simd>(&mut self, simd: S, t0: usize, tlen: usize, i: usize, col: &[U]);
    #[inline(always)]
    fn end<S: Simd>(&mut self, _simd: S, _t0: usize, _tlen: usize) {}
    fn finish(self) -> Self::Output;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn visit_rows_tiled<U: SimdField, S: Simd, V: TileVisitor<U>>(
    simd: S,
    v: Rows<U>,
    cols: usize,
    n: usize,
    r0: usize,
    len: usize,
    full_tile: usize,
    vis: &mut V,
) {
    let mut t0 = 0;
    match v {
        Rows::Full(p) => {
            let stride = full_tile.max(1);
            while t0 < len {
                let tlen = (len - t0).min(stride);
                let base = r0 + t0;
                let mut i = 0;
                while i + KRYLOV_PANEL_UNROLL <= cols {
                    // SAFETY: columns `0..cols` on `[base, base + tlen)` are initialized and read-only.
                    let vs = unsafe {
                        [
                            std::slice::from_raw_parts(p.add(i * n + base), tlen),
                            std::slice::from_raw_parts(p.add((i + 1) * n + base), tlen),
                            std::slice::from_raw_parts(p.add((i + 2) * n + base), tlen),
                            std::slice::from_raw_parts(p.add((i + 2 + 1) * n + base), tlen),
                        ]
                    };
                    vis.on4(simd, t0, tlen, i, vs);
                    i += KRYLOV_PANEL_UNROLL;
                }
                while i < cols {
                    // SAFETY: column `i < cols` on `[base, base + tlen)` is initialized and read-only.
                    let col = unsafe { std::slice::from_raw_parts(p.add(i * n + base), tlen) };
                    vis.on1(simd, t0, tlen, i, col);
                    i += 1;
                }
                vis.end(simd, t0, tlen);
                t0 += tlen;
            }
        }
        Rows::Single(p) => {
            let mut b = [[U::zero(); KRYLOV_SIMD_TILE]; KRYLOV_PANEL_UNROLL];
            while t0 < len {
                let tlen = (len - t0).min(KRYLOV_SIMD_TILE);
                let base = r0 + t0;
                let mut i = 0;
                while i + KRYLOV_PANEL_UNROLL <= cols {
                    let [b0, b1, b2, b3] = &mut b;
                    // SAFETY: columns `0..cols` on `[base, base + tlen)` are initialized and read-only.
                    let vs = unsafe {
                        [
                            widen_col(p, i * n + base, tlen, b0),
                            widen_col(p, (i + 1) * n + base, tlen, b1),
                            widen_col(p, (i + 2) * n + base, tlen, b2),
                            widen_col(p, (i + 2 + 1) * n + base, tlen, b3),
                        ]
                    };
                    vis.on4(simd, t0, tlen, i, vs);
                    i += KRYLOV_PANEL_UNROLL;
                }
                while i < cols {
                    // SAFETY: column `i < cols` on `[base, base + tlen)` is initialized and read-only.
                    let col = unsafe { widen_col(p, i * n + base, tlen, &mut b[0]) };
                    vis.on1(simd, t0, tlen, i, col);
                    i += 1;
                }
                vis.end(simd, t0, tlen);
                t0 += tlen;
            }
        }
    }
}

struct DotOp<'a, U, const CONJ: bool>(&'a [U], &'a [U]);
impl<U: SimdField, const CONJ: bool> WithSimd for DotOp<'_, U, CONJ> {
    type Output = U;
    #[inline(always)]
    fn with_simd<S: Simd>(self, s: S) -> U {
        dot_simd::<U, S, CONJ>(s, self.0, self.1)
    }
}

struct NormSqOp<'a, U>(&'a [U]);
impl<U: SimdField> WithSimd for NormSqOp<'_, U> {
    type Output = f64;
    #[inline(always)]
    fn with_simd<S: Simd>(self, s: S) -> f64 {
        U::norm_sq_simd(s, self.0)
    }
}

struct VecOp<'a, U, const XPAY: bool>(&'a [U], U, &'a mut [U]);
impl<U: SimdField, const XPAY: bool> WithSimd for VecOp<'_, U, XPAY> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: Simd>(self, s: S) {
        vec_update_simd::<U, S, XPAY>(s, self.0, self.1, self.2);
    }
}

struct TiledOp<U: SimdField, V> {
    v: Rows<U>,
    cols: usize,
    n: usize,
    r0: usize,
    len: usize,
    tile: usize,
    vis: V,
}

impl<U: SimdField, V: TileVisitor<U>> WithSimd for TiledOp<U, V> {
    type Output = V::Output;
    #[inline(always)]
    fn with_simd<S: Simd>(mut self, simd: S) -> V::Output {
        // SAFETY: caller guarantees `v`'s columns `0..cols` on `[r0, r0 + len)` are initialized and read-only.
        unsafe {
            visit_rows_tiled(
                simd,
                self.v,
                self.cols,
                self.n,
                self.r0,
                self.len,
                self.tile,
                &mut self.vis,
            );
        }
        self.vis.finish()
    }
}

struct DelayedProjectVis<'a, U> {
    k: usize,
    u: &'a [U],
    w: &'a [U],
    out: &'a mut [U],
}

impl<U: SimdField> TileVisitor<U> for DelayedProjectVis<'_, U> {
    type Output = ();
    #[inline(always)]
    fn on4<S: Simd>(&mut self, simd: S, t0: usize, tlen: usize, i: usize, vs: [&[U]; 4]) {
        let (su, sw) = dot2_4col_simd(simd, vs, &self.u[t0..t0 + tlen], &self.w[t0..t0 + tlen]);
        for c in 0..KRYLOV_PANEL_UNROLL {
            self.out[i + c] = self.out[i + c] + su[c];
            self.out[self.k + i + c] = self.out[self.k + i + c] + sw[c];
        }
    }
    #[inline(always)]
    fn on1<S: Simd>(&mut self, simd: S, t0: usize, tlen: usize, i: usize, col: &[U]) {
        let (su, sw) = dot2_simd(simd, col, &self.u[t0..t0 + tlen], &self.w[t0..t0 + tlen]);
        self.out[i] = self.out[i] + su;
        self.out[self.k + i] = self.out[self.k + i] + sw;
    }
    #[inline(always)]
    fn end<S: Simd>(&mut self, simd: S, t0: usize, tlen: usize) {
        let (ut, wt) = (&self.u[t0..t0 + tlen], &self.w[t0..t0 + tlen]);
        let (uu, uw) = dot2_simd(simd, ut, ut, wt);
        self.out[2 * self.k] = self.out[2 * self.k] + uu;
        self.out[2 * self.k + 1] = self.out[2 * self.k + 1] + uw;
    }
    #[inline(always)]
    fn finish(self) {}
}

struct DelayedUpdateVis<'a, U: SimdField> {
    v: Rows<U>,
    z: Option<(Rows<U>, &'a mut [U])>,
    k: usize,
    n: usize,
    r0: usize,
    s_coef: &'a [U],
    q_coef: &'a [U],
    u: &'a mut [U],
    w: &'a mut [U],
    su: U,
    iu: U,
    h: U,
    nn: f64,
}

impl<U: SimdField> TileVisitor<U> for DelayedUpdateVis<'_, U> {
    type Output = f64;
    #[inline(always)]
    fn on4<S: Simd>(&mut self, simd: S, t0: usize, tlen: usize, i: usize, vs: [&[U]; 4]) {
        let (s, q) = (self.s_coef, self.q_coef);
        let ms = [-s[i], -s[i + 1], -s[i + 2], -s[i + 3]];
        let mq = [-q[i], -q[i + 1], -q[i + 2], -q[i + 3]];
        axpy2_4col_simd(
            simd,
            vs,
            ms,
            &mut self.u[t0..t0 + tlen],
            mq,
            &mut self.w[t0..t0 + tlen],
        );
    }
    #[inline(always)]
    fn on1<S: Simd>(&mut self, simd: S, t0: usize, tlen: usize, i: usize, col: &[U]) {
        axpy2_1col_simd(
            simd,
            col,
            -self.s_coef[i],
            &mut self.u[t0..t0 + tlen],
            -self.q_coef[i],
            &mut self.w[t0..t0 + tlen],
        );
    }
    #[inline(always)]
    fn end<S: Simd>(&mut self, simd: S, t0: usize, tlen: usize) {
        let (su_v, iu_v, mh_v) = (
            U::fill_reg(simd, self.su),
            U::fill_reg(simd, self.iu),
            U::fill_reg(simd, -self.h),
        );
        let (ut, wt, base) = (
            &mut self.u[t0..t0 + tlen],
            &mut self.w[t0..t0 + tlen],
            self.r0 + t0,
        );
        let ((uh, urem), (wh, wrem)) = (U::split_mut::<S>(ut), U::split_mut::<S>(wt));
        for (x, y) in uh.iter_mut().zip(wh.iter_mut()) {
            let xv = U::reg_mul(simd, *x, su_v);
            let yv = U::reg_fma(simd, mh_v, xv, U::reg_mul(simd, *y, iu_v));
            (*x, *y) = (xv, yv);
        }
        for (x, y) in urem.iter_mut().zip(wrem.iter_mut()) {
            *x = *x * self.su;
            *y = *y * self.iu - self.h * *x;
        }
        self.nn += U::norm_sq_simd(simd, wt);
        // SAFETY: caller grants exclusive write access to layers `k` and `k + 1` (and `k` of `z`).
        unsafe {
            self.v.write(self.k * self.n + base, ut);
            self.v.write((self.k + 1) * self.n + base, wt);
            if let Some((zr, za)) = self.z.as_mut() {
                let zt = &mut za[t0..t0 + tlen];
                let (zh, zrem) = U::split_mut::<S>(zt);
                for e in zh.iter_mut() {
                    *e = U::reg_mul(simd, *e, iu_v);
                }
                for e in zrem.iter_mut() {
                    *e = *e * self.iu;
                }
                zr.write(self.k * self.n + base, zt);
            }
        }
    }
    #[inline(always)]
    fn finish(self) -> f64 {
        self.nn
    }
}

struct PanelAxpyVis<'a, U> {
    coef: &'a [U],
    negate: bool,
    out: &'a mut [U],
}

impl<U: SimdField> TileVisitor<U> for PanelAxpyVis<'_, U> {
    type Output = ();
    #[inline(always)]
    fn on4<S: Simd>(&mut self, simd: S, t0: usize, tlen: usize, i: usize, vs: [&[U]; 4]) {
        let c = self.coef;
        let a = if self.negate {
            [-c[i], -c[i + 1], -c[i + 2], -c[i + 3]]
        } else {
            [c[i], c[i + 1], c[i + 2], c[i + 3]]
        };
        axpy1_4col_simd(simd, vs, a, &mut self.out[t0..t0 + tlen]);
    }
    #[inline(always)]
    fn on1<S: Simd>(&mut self, simd: S, t0: usize, tlen: usize, i: usize, col: &[U]) {
        let a = if self.negate {
            -self.coef[i]
        } else {
            self.coef[i]
        };
        if a != U::zero() {
            vec_update_simd::<U, S, false>(simd, col, a, &mut self.out[t0..t0 + tlen]);
        }
    }
    #[inline(always)]
    fn finish(self) {}
}

struct PanelDotcSmallVis<'a, U>(&'a [U], Option<&'a [U]>, &'a mut [U]);

impl<U: SimdField> TileVisitor<U> for PanelDotcSmallVis<'_, U> {
    type Output = ();
    #[inline(always)]
    fn on4<S: Simd>(&mut self, simd: S, _t0: usize, _tlen: usize, i: usize, vs: [&[U]; 4]) {
        match self.1 {
            None => {
                let d = dot1_4col_simd(simd, vs, self.0);
                self.2[i..i + KRYLOV_PANEL_UNROLL].copy_from_slice(&d);
            }
            Some(w1) => {
                let (s0, s1) = dot2_4col_simd(simd, vs, self.0, w1);
                for c in 0..KRYLOV_PANEL_UNROLL {
                    self.2[2 * (i + c)] = s0[c];
                    self.2[2 * (i + c) + 1] = s1[c];
                }
            }
        }
    }
    #[inline(always)]
    fn on1<S: Simd>(&mut self, simd: S, _t0: usize, _tlen: usize, i: usize, col: &[U]) {
        match self.1 {
            None => self.2[i] = dot_simd::<U, S, true>(simd, col, self.0),
            Some(w1) => (self.2[2 * i], self.2[2 * i + 1]) = dot2_simd(simd, col, self.0, w1),
        }
    }
    #[inline(always)]
    fn finish(self) {}
}

struct PanelSub2Vis<'a, U>(&'a [U], &'a mut [U], &'a mut [U]);

impl<U: SimdField> TileVisitor<U> for PanelSub2Vis<'_, U> {
    type Output = ();
    #[inline(always)]
    fn on4<S: Simd>(&mut self, simd: S, _t0: usize, _tlen: usize, i: usize, vs: [&[U]; 4]) {
        let k = 2 * i;
        let c = self.0;
        let a0 = [-c[k], -c[k + 2], -c[k + 4], -c[k + 6]];
        let a1 = [-c[k + 1], -c[k + 3], -c[k + 5], -c[k + 7]];
        axpy2_4col_simd(simd, vs, a0, self.1, a1, self.2);
    }
    #[inline(always)]
    fn on1<S: Simd>(&mut self, simd: S, _t0: usize, _tlen: usize, i: usize, col: &[U]) {
        axpy2_1col_simd(
            simd,
            col,
            -self.0[2 * i],
            self.1,
            -self.0[2 * i + 1],
            self.2,
        );
    }
    #[inline(always)]
    fn finish(self) {}
}

#[inline(always)]
fn cast_ref<T: Scalar, U: 'static>(x: &[T]) -> &[U] {
    // SAFETY: caller verified `TypeId::of::<T>() == TypeId::of::<U>()`.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<U>(), x.len()) }
}

#[inline(always)]
fn cast_mut<T: Scalar, U: 'static>(x: &mut [T]) -> &mut [U] {
    // SAFETY: caller verified `TypeId::of::<T>() == TypeId::of::<U>()`.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast::<U>(), x.len()) }
}

#[inline(always)]
fn cast_val<T: Scalar, U: Scalar>(x: T) -> U {
    // SAFETY: `T` and `U` are the same concrete type.
    unsafe { std::mem::transmute_copy(&x) }
}

#[inline(always)]
fn cast_rows<T: Scalar, U: Scalar>(rows: Rows<T>) -> Rows<U> {
    match rows {
        Rows::Full(p) => Rows::Full(p.cast::<U>()),
        Rows::Single(p) => Rows::Single(p.cast::<U::Low>()),
    }
}

macro_rules! on_field {
    ($T:ty, $U:ident => $body:expr) => {{
        let id = TypeId::of::<$T>();
        if id == TypeId::of::<f64>() {
            type $U = f64;
            $body
        } else if id == TypeId::of::<Complex<f64>>() {
            type $U = Complex<f64>;
            $body
        } else if id == TypeId::of::<f32>() {
            type $U = f32;
            $body
        } else if id == TypeId::of::<Complex<f32>>() {
            type $U = Complex<f32>;
            $body
        } else {
            unreachable!("unsupported Scalar implementation")
        }
    }};
}

#[inline]
pub(crate) fn dotc<T: Scalar>(x: &[T], y: &[T]) -> T {
    if !is_simd_scalar::<T>() {
        return crate::stored::dotc_as(x, y, |v| v);
    }
    on_field!(T, U => cast_val(Arch::new().dispatch(DotOp::<U, true>(cast_ref(x), cast_ref(y)))))
}

#[inline]
pub(super) fn dotu<T: Scalar>(x: &[T], y: &[T]) -> T {
    if !is_simd_scalar::<T>() {
        return x.iter().zip(y).fold(T::zero(), |s, (&a, &b)| s + a * b);
    }
    on_field!(T, U => cast_val(Arch::new().dispatch(DotOp::<U, false>(cast_ref(x), cast_ref(y)))))
}

#[cold]
#[inline(never)]
fn norm2_scaled<T: Scalar>(x: &[T]) -> f64 {
    let mut scale = 0.0_f64;
    for &v in x {
        let re = v.real().abs();
        let im = v.imag().abs();
        if re.is_nan() || im.is_nan() {
            return f64::NAN;
        }
        if re > scale {
            scale = re;
        }
        if im > scale {
            scale = im;
        }
    }
    if scale == 0.0 || !scale.is_finite() {
        return scale;
    }
    let mut sum = 0.0_f64;
    for &v in x {
        let re = v.real() / scale;
        sum += re * re;
        if T::COMPLEX {
            let im = v.imag() / scale;
            sum += im * im;
        }
    }
    scale * sum.sqrt()
}

#[inline]
pub(crate) fn norm2<T: Scalar>(x: &[T]) -> f64 {
    let sq = if !is_simd_scalar::<T>() {
        x.iter().map(|v| v.magnitude_sq()).sum::<f64>()
    } else {
        on_field!(T, U => Arch::new().dispatch(NormSqOp::<U>(cast_ref(x))))
    };
    if !sq.is_finite() || sq < f64::MIN_POSITIVE / f64::EPSILON {
        return norm2_scaled(x);
    }
    sq.sqrt()
}

#[inline]
pub(crate) fn axpy<T: Scalar>(x: &[T], a: T, out: &mut [T]) {
    if !is_simd_scalar::<T>() {
        return crate::stored::axpy_as(x, a, out, |v| v);
    }
    on_field!(T, U => Arch::new().dispatch(VecOp::<U, false>(cast_ref(x), cast_val(a), cast_mut(out))));
}

#[inline]
pub(super) fn xpay<T: Scalar>(x: &[T], a: T, out: &mut [T]) {
    if !is_simd_scalar::<T>() {
        for (o, &xi) in out.iter_mut().zip(x) {
            *o = xi + a * *o;
        }
        return;
    }
    on_field!(T, U => Arch::new().dispatch(VecOp::<U, true>(cast_ref(x), cast_val(a), cast_mut(out))));
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn delayed_project_chunk<T: Scalar>(
    v: Rows<T>,
    k: usize,
    n: usize,
    r0: usize,
    u: &[T],
    w: &[T],
    out: &mut [T],
) {
    out[..2 * k + 2].fill(T::zero());
    let len = u.len();
    on_field!(T, U => Arch::new().dispatch(TiledOp {
        v: cast_rows::<T, U>(v),
        cols: k,
        n,
        r0,
        len,
        tile: len,
        vis: DelayedProjectVis::<U> { k, u: cast_ref(u), w: cast_ref(w), out: cast_mut(out) },
    }));
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn delayed_update_chunk<T: Scalar>(
    v: Rows<T>,
    z: Option<(Rows<T>, &mut [T])>,
    k: usize,
    n: usize,
    r0: usize,
    s_coef: &[T],
    q_coef: &[T],
    u: &mut [T],
    w: &mut [T],
    su: T,
    iu: T,
    h: T,
) -> f64 {
    let len = u.len();
    on_field!(T, U => {
        let vr = cast_rows::<T, U>(v);
        Arch::new().dispatch(TiledOp {
            v: vr,
            cols: k,
            n,
            r0,
            len,
            tile: KRYLOV_SIMD_TILE,
            vis: DelayedUpdateVis::<U> {
                v: vr,
                z: z.map(|(zr, za)| (cast_rows(zr), cast_mut(za))),
                k,
                n,
                r0,
                s_coef: cast_ref(s_coef),
                q_coef: cast_ref(q_coef),
                u: cast_mut(u),
                w: cast_mut(w),
                su: cast_val(su),
                iu: cast_val(iu),
                h: cast_val(h),
                nn: 0.0,
            },
        })
    })
}

pub(super) unsafe fn panel_axpy_chunk<T: Scalar>(
    v: Rows<T>,
    (cols, n, r0): (usize, usize, usize),
    coef: &[T],
    negate: bool,
    out: &mut [T],
) {
    let len = out.len();
    on_field!(T, U => Arch::new().dispatch(TiledOp {
        v: cast_rows::<T, U>(v),
        cols,
        n,
        r0,
        len,
        tile: len,
        vis: PanelAxpyVis::<U> { coef: cast_ref(coef), negate, out: cast_mut(out) },
    }));
}

pub(super) fn panel_dotc_small<T: Scalar>(
    v: &[T],
    (cols, n, r0, rows): (usize, usize, usize, usize),
    w: &[T],
    q: usize,
    out: &mut [T],
) {
    let w0 = &w[r0..r0 + rows];
    let w1 = (q == 2).then(|| &w[n + r0..n + r0 + rows]);
    on_field!(T, U => Arch::new().dispatch(TiledOp {
        v: Rows::Full(cast_ref::<T, U>(v).as_ptr().cast_mut()),
        cols,
        n,
        r0,
        len: rows,
        tile: rows,
        vis: PanelDotcSmallVis::<U>(cast_ref(w0), w1.map(cast_ref), cast_mut(out)),
    }));
}

pub(super) fn panel_sub2_chunk<T: Scalar>(
    v: &[T],
    (cols, n, r0): (usize, usize, usize),
    coef: &[T],
    (w0, w1): (&mut [T], &mut [T]),
) {
    let len = w0.len();
    on_field!(T, U => Arch::new().dispatch(TiledOp {
        v: Rows::Full(cast_ref::<T, U>(v).as_ptr().cast_mut()),
        cols,
        n,
        r0,
        len,
        tile: len,
        vis: PanelSub2Vis::<U>(cast_ref(coef), cast_mut(w0), cast_mut(w1)),
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_constants::{LAPACK_THRESHOLD, U32, U64};

    #[test]
    fn norm2_handles_extreme_scales_without_overflow_or_underflow() {
        for scale in [1e200_f64, 1e-200_f64, f64::MIN_POSITIVE * f64::EPSILON] {
            let v: Vec<f64> = (0..9).flat_map(|_| [3.0 * scale, 4.0 * scale]).collect();
            let want = 15.0 * scale;
            let got = norm2(&v);
            assert!(
                got.is_finite(),
                "f64 norm2 must be finite at scale {scale:e}"
            );
            assert!(
                (got - want).abs() <= LAPACK_THRESHOLD * U64 * want,
                "f64 norm2 got {got:e} want {want:e} at scale {scale:e}"
            );

            let c: Vec<Complex<f64>> = (0..9)
                .map(|_| Complex::new(3.0 * scale, -4.0 * scale))
                .collect();
            let got_c = norm2(&c);
            assert!(
                got_c.is_finite(),
                "c64 norm2 must be finite at scale {scale:e}"
            );
            assert!(
                (got_c - want).abs() <= LAPACK_THRESHOLD * U64 * want,
                "c64 norm2 got {got_c:e} want {want:e} at scale {scale:e}"
            );
        }

        for scale in [1e25_f32, 1e-25_f32] {
            let v: Vec<f32> = (0..9).flat_map(|_| [3.0 * scale, 4.0 * scale]).collect();
            let want = 15.0 * (scale as f64);
            let got = norm2(&v);
            assert!(
                got.is_finite(),
                "f32 norm2 must be finite at scale {scale:e}"
            );
            assert!(
                (got - want).abs() <= LAPACK_THRESHOLD * U32 * want,
                "f32 norm2 got {got:e} want {want:e} at scale {scale:e}"
            );

            let c: Vec<Complex<f32>> = (0..9)
                .map(|_| Complex::new(3.0 * scale, -4.0 * scale))
                .collect();
            let got_c = norm2(&c);
            assert!(
                got_c.is_finite(),
                "c32 norm2 must be finite at scale {scale:e}"
            );
            assert!(
                (got_c - want).abs() <= LAPACK_THRESHOLD * U32 * want,
                "c32 norm2 got {got_c:e} want {want:e} at scale {scale:e}"
            );
        }

        assert_eq!(norm2::<f64>(&[]), 0.0);
        assert_eq!(norm2(&[0.0_f64; 16]), 0.0);
        assert_eq!(norm2(&[Complex::new(0.0_f64, 0.0); 8]), 0.0);
        assert_eq!(norm2(&[f64::INFINITY, 1.0]), f64::INFINITY);
        assert!(norm2(&[f64::INFINITY, f64::NAN]).is_nan());
    }
}
