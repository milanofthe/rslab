//! Arithmetic shared by the Krylov solvers: the start vector, the bilinear and
//! sesquilinear products, Givens rotations, the least-squares rank guard and the batched
//! Gram-Schmidt passes of the block solvers.

use super::simd;
pub(super) use super::simd::{axpy, dotc, dotu, norm2, xpay};
use crate::constants::DELAYED_UPDATE_PANEL_VECTORS;
use crate::dense::mat::{gemm as mat_gemm, MatMut, MatRef};
use crate::error::RslabError;
use crate::scalar::Scalar;
use crate::stored::{Rows, Stored};
use rspool::Disjoint;

pub(super) fn start<T: Scalar>(n: usize, b: &[T], x0: Option<&[T]>) -> Result<Vec<T>, RslabError> {
    check_start(n, b, x0)?;
    Ok(x0.map_or_else(|| vec![T::zero(); n], <[T]>::to_vec))
}

pub(super) fn check_start<T>(n: usize, b: &[T], x0: Option<&[T]>) -> Result<(), RslabError> {
    for got in std::iter::once(b.len()).chain(x0.map(<[T]>::len)) {
        if got != n {
            return Err(RslabError::DimensionMismatch { expected: n, got });
        }
    }
    Ok(())
}

pub(super) fn packed_offset(j: usize) -> usize {
    j * (j + 1) / 2
}

pub(super) fn scale_into<T: Scalar>(src: &[T], scale: f64, dst: &mut [T]) {
    if scale > 0.0 {
        let inv = T::from_real(1.0 / scale);
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s * inv;
        }
    } else {
        dst.fill(T::zero());
    }
}

pub(super) fn mgs_sweep<T: Scalar>(
    basis: &[T],
    cols: usize,
    n: usize,
    w: &mut [T],
    mut accum: impl FnMut(usize, T),
) {
    for i in 0..cols {
        let vi = &basis[i * n..(i + 1) * n];
        let s = dotc(vi, w);
        accum(i, s);
        axpy(vi, -s, w);
    }
}

pub(super) struct HessenbergQr<T: Scalar> {
    r: Vec<T>,
    cs: Vec<T>,
    sn: Vec<T>,
    g: Vec<T>,
}

impl<T: Scalar> HessenbergQr<T> {
    pub(super) fn new(m: usize) -> Self {
        Self {
            r: vec![T::zero(); packed_offset(m)],
            cs: vec![T::zero(); m],
            sn: vec![T::zero(); m],
            g: vec![T::zero(); m + 1],
        }
    }

    pub(super) fn restart(&self) -> usize {
        self.cs.len()
    }

    pub(super) fn reset(&mut self, beta: f64) {
        self.g.fill(T::zero());
        self.g[0] = T::from_real(beta);
    }

    pub(super) fn rhs(&self, j: usize) -> T {
        self.g[j]
    }

    pub(super) fn rotate(&mut self, j: usize, col: &[T], gp: T) {
        let h = &mut self.r[packed_offset(j)..packed_offset(j + 1)];
        h.copy_from_slice(&col[..=j]);
        for i in 0..j {
            let (hi, hi1) = (h[i], h[i + 1]);
            h[i] = self.cs[i].conj() * hi + self.sn[i].conj() * hi1;
            h[i + 1] = -self.sn[i] * hi + self.cs[i] * hi1;
        }
        let sub = col[j + 1];
        let (cj, sj) = givens(h[j], sub);
        self.cs[j] = cj;
        self.sn[j] = sj;
        h[j] = cj.conj() * h[j] + sj.conj() * sub;
        self.g[j + 1] = -sj * gp;
        self.g[j] = cj.conj() * gp;
    }

    pub(super) fn push(&mut self, j: usize, col: &[T]) {
        let gp = self.g[j];
        self.rotate(j, col, gp);
    }

    pub(super) fn solve(&self, steps: usize, y: &mut [T]) -> usize {
        let jd = well_conditioned_dim(steps, |i| self.r[packed_offset(i) + i]);
        for i in (0..jd).rev() {
            let mut acc = self.g[i];
            for (k, &yk) in y.iter().enumerate().take(jd).skip(i + 1) {
                acc = acc - self.r[packed_offset(k) + i] * yk;
            }
            y[i] = acc * self.r[packed_offset(i) + i].recip();
        }
        jd
    }

    pub(super) fn estimate(&self, steps: usize, bnorm: f64) -> f64 {
        self.g[steps].magnitude() / bnorm
    }

    pub(super) fn bytes(&self) -> u64 {
        [&self.r, &self.cs, &self.sn, &self.g]
            .into_iter()
            .map(crate::memory::vec_bytes)
            .sum()
    }
}

#[inline]
pub(super) fn givens<T: Scalar>(f: T, g: T) -> (T, T) {
    if g == T::zero() {
        return (T::one(), T::zero());
    }
    if f == T::zero() {
        return (T::zero(), T::one());
    }
    if !f.is_finite() || !g.is_finite() {
        return (T::from_real(f64::NAN), T::from_real(f64::NAN));
    }
    let scale = f
        .real()
        .abs()
        .max(f.imag().abs())
        .max(g.real().abs())
        .max(g.imag().abs());
    let (fr, fi) = (f.real() / scale, f.imag() / scale);
    let (gr, gi) = (g.real() / scale, g.imag() / scale);
    let r = (fr * fr + fi * fi + gr * gr + gi * gi).sqrt();
    (T::from_parts(fr / r, fi / r), T::from_parts(gr / r, gi / r))
}

// https://github.com/milanofthe/rslab/issues/287
#[inline]
pub(super) fn well_conditioned_dim<T: Scalar>(jdim: usize, diagonal: impl Fn(usize) -> T) -> usize {
    if jdim == 0 {
        return 0;
    }
    let mut hmax = 0.0f64;
    for i in 0..jdim {
        hmax = hmax.max(diagonal(i).magnitude());
    }
    let thresh = T::EPSILON * hmax;
    for i in 0..jdim {
        if diagonal(i).magnitude() <= thresh {
            return i;
        }
    }
    jdim
}

static ORTHO_RATE: crate::parallel::ScalarRates =
    crate::parallel::ScalarRates::new(crate::constants::SCAN_NS_PER_ENTRY);

pub(super) fn column_chunks<T: Scalar>(
    cols: usize,
    n: usize,
    chunk: usize,
    count: usize,
    f: impl Fn(usize, usize, usize) + Sync + Send,
) {
    let nchunks = n.div_ceil(chunk);
    let work = rspool::Work::of(count as f64, ORTHO_RATE.of::<T>());
    rspool::ranges(cols * nchunks, work, |r| {
        for p in r {
            let (a, ci) = (p / nchunks, p % nchunks);
            f(a, ci * chunk, ((ci + 1) * chunk).min(n));
        }
    });
}

static FOLD_RATE: crate::parallel::ScalarRates =
    crate::parallel::ScalarRates::new(crate::constants::GEMM_NS_PER_FLOP);

fn fold<T: Scalar>(part: &[T], width: usize, out: &mut [T]) {
    let nchunks = part.len() / width;
    let work = rspool::Work::of((nchunks * width) as f64, FOLD_RATE.of::<T>());
    rspool::chunks_mut(&mut out[..width], 1, work, |t0, o| {
        for (t, o) in (t0..).zip(o) {
            *o = (0..nchunks).fold(T::zero(), |e, ci| e + part[ci * width + t]);
        }
    });
}

// https://doi.org/10.1016/j.parco.2022.102940
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn delayed_project<'v, T: Scalar>(
    cols: &[Delayed<T>],
    layers: &(dyn Fn(usize) -> &'v Stored<T> + Sync),
    off: &[usize],
    u: &[T],
    w: &[T],
    n: usize,
    chunk: usize,
    proj: &mut [T],
    scratch: &mut [T],
) {
    let width = off[off.len() - 1];
    assert!(off
        .windows(2)
        .all(|span| span[1].saturating_sub(span[0]) >= 2 && (span[1] - span[0]) % 2 == 0));
    if width == 0 || n == 0 {
        proj[..width].iter_mut().for_each(|p| *p = T::zero());
        return;
    }
    let sa = cols.len();
    let nchunks = n.div_ceil(chunk);
    assert!(nchunks <= scratch.len() / width);
    let part = &mut scratch[..nchunks * width];
    let sums = Disjoint::new(part);
    column_chunks::<T>(sa, n, chunk, n * width, |a, r0, r1| {
        let d = &cols[a];
        let span = off[a + 1] - off[a];
        let ci = r0 / chunk;
        let base = off[a] * nchunks + ci * span;
        let (ua, wa) = (&u[a * n + r0..a * n + r1], &w[a * n + r0..a * n + r1]);
        // SAFETY: `(a, ci)` uniquely owns `[base, base + span)`, and layers `0..d.k`
        // of `d.v` are written and read-only during projection.
        unsafe {
            let o = sums.range(base..base + span);
            if simd::is_simd_scalar::<T>() {
                simd::delayed_project_chunk(d.v, d.k, n, r0, ua, wa, o);
            } else {
                let v = layers(a);
                for i in 0..d.k {
                    (o[i], o[d.k + i]) = v.dotc2(i * n + r0, ua, wa);
                }
                (o[2 * d.k], o[2 * d.k + 1]) = (dotc(ua, ua), dotc(ua, wa));
            }
        }
    });
    for a in 0..sa {
        let span = off[a + 1] - off[a];
        let src = &part[off[a] * nchunks..off[a + 1] * nchunks];
        let dst = &mut proj[off[a]..off[a + 1]];
        dst.copy_from_slice(&src[..span]);
        for ci in 1..nchunks {
            let row = &src[ci * span..(ci + 1) * span];
            for (d, &v) in dst.iter_mut().zip(row) {
                *d = *d + v;
            }
        }
    }
}

pub(super) struct Delayed<T: Scalar> {
    pub k: usize,
    pub inv_u: f64,
    pub inv_nrm: f64,
    pub h: T,
    pub v: Rows<T>,
    pub z: Option<Rows<T>>,
}

impl<T: Scalar> Delayed<T> {
    pub(super) fn new(k: usize, v: Rows<T>, z: Option<Rows<T>>) -> Self {
        Self {
            k,
            inv_u: 0.0,
            inv_nrm: 0.0,
            h: T::zero(),
            v,
            z,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn delayed_update<T: Scalar>(
    cols: &[Delayed<T>],
    off: &[usize],
    proj: &[T],
    (u, z, w): (&mut [T], &mut [T], &mut [T]),
    n: usize,
    chunk: usize,
    norms: &mut [f64],
    scratch: &mut [f64],
) {
    let sa = cols.len();
    let nchunks = n.div_ceil(chunk);
    let (up, zp, wp) = (Disjoint::new(u), Disjoint::new(z), Disjoint::new(w));
    let sp = Disjoint::new(&mut scratch[..sa * nchunks]);
    let count = cols
        .iter()
        .map(|c| c.k + DELAYED_UPDATE_PANEL_VECTORS)
        .sum::<usize>()
        * n;
    column_chunks::<T>(sa, n, chunk, count, |a, r0, r1| {
        let d = &cols[a];
        let k = d.k;
        let s = &proj[off[a]..off[a] + k];
        let q = &proj[off[a] + k..off[a] + 2 * k];
        let at = a * n + r0..a * n + r1;
        let (su, iu) = (T::from_real(d.inv_u * d.inv_nrm), T::from_real(d.inv_u));
        // SAFETY: piece `(a, chunk)` alone holds these rows of column `a` and of its
        // layers `k` and `k + 1` (and `k` of `z`); layers before `k` are only read.
        unsafe {
            let (ua, wa) = (up.range(at.clone()), wp.range(at.clone()));
            let nn = if simd::is_simd_scalar::<T>() {
                let zpair = d.z.map(|zr| (zr, zp.range(at)));
                simd::delayed_update_chunk(d.v, zpair, k, n, r0, s, q, ua, wa, su, iu, d.h)
            } else {
                for i in 0..k {
                    d.v.axpy2(i * n + r0, (-s[i], &mut *ua), (-q[i], &mut *wa));
                }
                let mut acc = 0.0;
                for (x, y) in ua.iter_mut().zip(wa.iter_mut()) {
                    *x = *x * su;
                    *y = *y * iu - d.h * *x;
                    acc += y.magnitude_sq();
                }
                d.v.write(k * n + r0, ua);
                d.v.write((k + 1) * n + r0, wa);
                if let Some(zr) = d.z {
                    let za = zp.range(at);
                    za.iter_mut().for_each(|e| *e = *e * iu);
                    zr.write(k * n + r0, za);
                }
                acc
            };
            let c = a * nchunks + r0 / chunk;
            sp.range(c..c + 1)[0] = nn;
        }
    });
    for a in 0..sa {
        norms[a] = scratch[a * nchunks..(a + 1) * nchunks]
            .iter()
            .sum::<f64>()
            .sqrt();
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn panel_project<T: Scalar>(
    v: &[T],
    cols: usize,
    w: &[T],
    q: usize,
    n: usize,
    chunk: usize,
    proj: &mut [T],
    scratch: &mut [T],
) {
    let width = cols * q;
    if width == 0 || n == 0 {
        proj[..width].iter_mut().for_each(|p| *p = T::zero());
        return;
    }
    let nchunks = n.div_ceil(chunk);
    let part = &mut scratch[..nchunks * width];
    let sums = |ci: usize, out: &mut [T]| {
        let r0 = ci * chunk;
        let rows = (r0 + chunk).min(n) - r0;
        if q <= 2 {
            simd::panel_dotc_small(v, (cols, n, r0, rows), w, q, out);
        } else {
            // SAFETY: `v[r0..]` (`cols x rows`, rs=n, cs=1) and `w[r0..]` (`rows x q`,
            // rs=1, cs=n) are valid non-overlapping submatrices; `out` is `cols x q`
            // row-major (`rs=q, cs=1`).
            unsafe {
                crate::dense::gemm_backend::gemm(
                    cols,
                    q,
                    rows,
                    out.as_mut_ptr(),
                    1,
                    q as isize,
                    false,
                    v.as_ptr().add(r0),
                    1,
                    n as isize,
                    w.as_ptr().add(r0),
                    n as isize,
                    1,
                    T::zero(),
                    T::one(),
                    false,
                    true,
                    false,
                    false,
                );
            }
        }
    };
    if nchunks == 1 {
        sums(0, part);
    } else {
        let work = rspool::Work::of((n * width) as f64, ORTHO_RATE.of::<T>());
        rspool::chunks_mut(part, width, work, |c0, outs| {
            for (ci, out) in (c0..).zip(outs.chunks_mut(width)) {
                sums(ci, out);
            }
        });
    }
    fold(part, width, proj);
}

#[inline]
pub(super) fn panel_subtract<T: Scalar>(
    v: &[T],
    cols: usize,
    w: &mut [T],
    q: usize,
    n: usize,
    chunk: usize,
    coef: &[T],
) {
    if cols == 0 || q == 0 || n == 0 {
        return;
    }
    let nchunks = n.div_ceil(chunk);
    let work = rspool::Work::of((n * cols * q) as f64, ORTHO_RATE.of::<T>());
    if q <= 2 {
        let wp = Disjoint::new(w);
        let update = |ci: usize| {
            let r0 = ci * chunk;
            let rows = (r0 + chunk).min(n) - r0;
            if q == 1 {
                // SAFETY: chunk `ci` uniquely owns `w[r0..r0 + rows]` and reads `v`.
                unsafe {
                    let dst = wp.range(r0..r0 + rows);
                    simd::panel_axpy_chunk(
                        Rows::Full(v.as_ptr().cast_mut()),
                        (cols, n, r0),
                        coef,
                        true,
                        dst,
                    );
                }
            } else {
                // SAFETY: chunk `ci` uniquely owns `w[r0..r0 + rows]` and `w[n + r0..n + r0 + rows]`.
                unsafe {
                    let u = wp.range(r0..r0 + rows);
                    let w1 = wp.range(n + r0..n + r0 + rows);
                    simd::panel_sub2_chunk(v, (cols, n, r0), coef, (u, w1));
                }
            }
        };
        if nchunks == 1 {
            update(0);
        } else {
            rspool::ranges(nchunks, work, |r| {
                for ci in r {
                    update(ci);
                }
            });
        }
        return;
    }
    let v_mat = MatRef::from_col_major(&v[..n * cols], n, cols);
    let coef_mat = MatRef::from_col_major(&coef[..cols * q], q, cols).t();
    let mut w_mat = MatMut::from_col_major(&mut w[..n * q], n, q);
    if nchunks == 1 {
        mat_gemm(w_mat, true, v_mat, coef_mat, -T::one());
        return;
    }
    let mut slabs = Vec::with_capacity(nchunks);
    for ci in 0..nchunks {
        let r0 = ci * chunk;
        let rows = (r0 + chunk).min(n) - r0;
        if ci + 1 < nchunks {
            let (top, rest) = w_mat.split_rows(rows);
            slabs.push((r0, top));
            w_mat = rest;
        } else {
            slabs.push((r0, w_mat));
            break;
        }
    }
    rspool::chunks_mut(&mut slabs, 1, work, |_, part| {
        for (r0, dst) in part {
            let rows = dst.rows();
            mat_gemm(
                dst.rb_mut(),
                true,
                v_mat.sub(*r0, rows, 0, cols),
                coef_mat,
                -T::one(),
            );
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_constants::{gamma, U32, U64, UC32, UC64};
    use num_complex::Complex;

    fn check_givens<T: Scalar>(f: T, g: T, scale: f64, u: f64) {
        let (c, s) = givens(f, g);
        assert!(c.is_finite() && s.is_finite());
        let unit_err = ((c.magnitude_sq() + s.magnitude_sq()) - 1.0).abs();
        assert!(unit_err <= gamma(8, u), "unit error {unit_err:e}");
        let inv = T::from_real(1.0 / scale);
        let (fs, gs) = (f * inv, g * inv);
        let elim = (-s * fs + c * gs).magnitude();
        assert!(elim <= gamma(8, u), "elimination error {elim:e}");
    }

    #[test]
    fn givens_avoids_overflow_and_underflow() {
        for scale in [1e200_f64, 1e-200_f64] {
            check_givens(3.0 * scale, 4.0 * scale, scale, U64);
            check_givens(
                Complex::new(3.0 * scale, -scale),
                Complex::new(-2.0 * scale, 4.0 * scale),
                scale,
                UC64,
            );
        }
        for scale in [1e30_f32, 1e-30_f32] {
            check_givens(3.0 * scale, 4.0 * scale, scale as f64, U32);
            check_givens(
                Complex::new(3.0 * scale, -scale),
                Complex::new(-2.0 * scale, 4.0 * scale),
                scale as f64,
                UC32,
            );
        }
    }

    #[test]
    fn well_conditioned_dim_uses_scalar_epsilon() {
        let d32 = [1.0_f32, 0.5 * f32::EPSILON];
        assert_eq!(well_conditioned_dim(d32.len(), |i| d32[i]), 1);
        let d32_ok = [1.0_f32, 4.0 * f32::EPSILON];
        assert_eq!(well_conditioned_dim(d32_ok.len(), |i| d32_ok[i]), 2);

        let c32 = [
            Complex::new(1.0_f32, 0.0),
            Complex::new(0.5 * f32::EPSILON, 0.0),
        ];
        assert_eq!(well_conditioned_dim(c32.len(), |i| c32[i]), 1);

        let d64 = [1.0_f64, 0.5 * f64::EPSILON];
        assert_eq!(well_conditioned_dim(d64.len(), |i| d64[i]), 1);
        let d64_ok = [1.0_f64, 4.0 * f64::EPSILON];
        assert_eq!(well_conditioned_dim(d64_ok.len(), |i| d64_ok[i]), 2);
    }
}
