//! The singular value decomposition of a dense matrix: [`dense_svd`] gives
//! `A = U diag(s) V^H` ([`Svd`]) with the singular values `s` descending, `U`
//! of `m x r` and `V` of `n x r`, `r = min(m, n)`, and [`svd_left`] computes
//! `U` and `s` alone when right singular vectors are not needed.
//!
//! Small matrices (`min(m, n) <= DENSE_LU_BLOCK`) use one-sided Jacobi
//! rotations. Larger matrices use Chan's QR reduction (when tall), blocked
//! Householder bidiagonalization (`xLABRD` panels via Level-3 GEMM), and
//! Golub-Kahan implicit QR iteration on the real bidiagonal form (`DBDSQR`),
//! followed by blocked WY Householder back-transformation. The matrix is scaled
//! by a power of two to unit Frobenius norm before reduction so intermediate
//! products neither underflow nor overflow. Non-finite entries end in
//! [`RslabError::NotConverged`].
//! <https://github.com/milanofthe/rslab/issues/311>

use crate::constants::{
    DENSE_LU_BLOCK, DENSE_TRI_DIRECT_COLS, JACOBI_SWEEPS, QR_ITER_PER_DIM, SCHUR_EXCEPTIONAL_PERIOD,
};
use crate::dense::hessenberg::larfg;
use crate::dense::mat::{norm, product, Mat, MatRef};
use crate::dense::qr::{apply_wy, build_wy_t, subtract_prev_projection, Qr};
use crate::error::RslabError;
use crate::numeric::simd::{axpy, dotc};
use crate::scalar::Scalar;

pub(crate) struct Svd<T> {
    pub(crate) u: Mat<T>,
    pub(crate) s: Vec<f64>,
    pub(crate) v: Mat<T>,
}

pub(crate) struct LeftSvd<T> {
    pub(crate) u: Mat<T>,
    pub(crate) s: Vec<f64>,
}

type SvdParts<T> = (Mat<T>, Vec<f64>, Option<Mat<T>>);

fn rotate<T: Scalar>(x: &mut [T], y: &mut [T], cos: f64, sin: f64, turn: T) {
    let (cos, sin) = (T::from_real(cos), T::from_real(sin));
    for (x, y) in x.iter_mut().zip(y.iter_mut()) {
        let (a, b) = (*x, *y * turn);
        *x = cos * a - sin * b;
        *y = sin * a + cos * b;
    }
}

fn rot_cols_real(mat: &mut Mat<f64>, i: usize, j: usize, c: f64, s: f64) {
    if i < j {
        let (ci, cj) = mat.two_cols_mut(i, j);
        for (a, b) in ci.iter_mut().zip(cj.iter_mut()) {
            let (x, y) = (*a, *b);
            *a = c * x + s * y;
            *b = -s * x + c * y;
        }
    } else {
        let (cj, ci) = mat.two_cols_mut(j, i);
        for (a, b) in ci.iter_mut().zip(cj.iter_mut()) {
            let (x, y) = (*a, *b);
            *a = c * x + s * y;
            *b = -s * x + c * y;
        }
    }
}

fn givens(a: f64, b: f64) -> (f64, f64, f64) {
    if b == 0.0 {
        (1.0, 0.0, a)
    } else if a == 0.0 {
        (0.0, b.signum(), b.abs())
    } else if a.abs() >= b.abs() {
        let t = b / a;
        let u = (1.0 + t * t).sqrt().copysign(a);
        let c = 1.0 / u;
        (c, c * t, a * u)
    } else {
        let t = a / b;
        let u = (1.0 + t * t).sqrt().copysign(b);
        let s = 1.0 / u;
        (s * t, s, b * u)
    }
}

fn complete_orthonormal<T: Scalar>(u: &mut Mat<T>, filled: usize) {
    let (m, n) = (u.rows(), u.cols());
    if filled >= n {
        return;
    }
    let mut proj_sq = vec![0.0_f64; m];
    for c in 0..filled {
        for (p, &entry) in proj_sq.iter_mut().zip(u.col(c)) {
            *p += entry.magnitude_sq();
        }
    }
    let mut w = vec![T::zero(); m];
    for c in filled..n {
        let pivot = (0..m)
            .min_by(|&a, &b| proj_sq[a].total_cmp(&proj_sq[b]))
            .unwrap_or(0);
        w.fill(T::zero());
        w[pivot] = T::one();
        for _ in 0..2 {
            for prev in 0..c {
                let col = u.col(prev);
                let h = dotc(col, &w);
                axpy(col, -h, &mut w);
            }
        }
        let wn = norm(&w);
        let inv = T::from_real(1.0 / wn);
        let dst = u.col_mut(c);
        for ((slot, &val), p) in dst.iter_mut().zip(&w).zip(&mut proj_sq) {
            let unit = val * inv;
            *slot = unit;
            *p += unit.magnitude_sq();
        }
    }
}

fn jacobi_core<T: Scalar>(
    mut g: Mat<T>,
    exponent: i32,
    need_v: bool,
) -> Result<SvdParts<T>, RslabError> {
    let (m, n) = (g.rows(), g.cols());
    let mut v = need_v.then(|| Mat::<T>::identity(n));
    let rounding_of_the_matrix = T::EPSILON * norm(g.col_major());
    let rounding_of_a_product = m as f64 * T::EPSILON;
    let mut sweeps = 0;
    loop {
        for j in 0..n {
            if norm(g.col(j)) <= rounding_of_the_matrix {
                g.col_mut(j).fill(T::zero());
            }
        }
        let mut rotated = false;
        for i in 0..n {
            for j in i + 1..n {
                let (x, y) = g.two_cols_mut(i, j);
                let nx = norm(x);
                let ny = norm(y);
                let xy = dotc(x, y);
                let off = xy.magnitude();
                if off <= rounding_of_a_product * (nx * ny) {
                    continue;
                }
                rotated = true;
                let (xx, yy) = (nx * nx, ny * ny);
                let turn = xy.conj() * T::from_real(1.0 / off);
                let zeta = (yy - xx) / (2.0 * off);
                let tan = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let cos = 1.0 / (1.0 + tan * tan).sqrt();
                rotate(x, y, cos, cos * tan, turn);
                if let Some(v) = v.as_mut() {
                    let (vi, vj) = v.two_cols_mut(i, j);
                    rotate(vi, vj, cos, cos * tan, turn);
                }
            }
        }
        if !rotated {
            break;
        }
        sweeps += 1;
        if sweeps == JACOBI_SWEEPS {
            return Err(RslabError::NotConverged {
                iterations: JACOBI_SWEEPS,
            });
        }
    }
    let norms: Vec<f64> = (0..n).map(|j| norm(g.col(j))).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&p, &q| norms[q].total_cmp(&norms[p]));
    let s: Vec<f64> = order
        .iter()
        .map(|&j| norms[j] * 2f64.powi(-exponent))
        .collect();
    let filled = order.iter().take_while(|&&j| norms[j] > 0.0).count();
    let mut u = Mat::from_fn(m, n, |i, c| {
        if c < filled {
            g[(i, order[c])] * T::from_real(1.0 / norms[order[c]])
        } else {
            T::zero()
        }
    });
    complete_orthonormal(&mut u, filled);
    let v = v.map(|v| Mat::from_fn(n, n, |i, c| v[(i, order[c])]));
    Ok((u, s, v))
}

fn bidiagonalize_unblocked<T: Scalar>(
    a: &mut Mat<T>,
    k0: usize,
    d: &mut [f64],
    e: &mut [f64],
    tau_l: &mut [T],
    tau_r: &mut [T],
) {
    let (m, n) = (a.rows(), a.cols());
    let mut row_buf = vec![T::zero(); n.saturating_sub(k0)];
    let mut work = vec![T::zero(); m.saturating_sub(k0)];
    for k in k0..n {
        let col_k = &mut a.col_mut(k)[k..];
        let (head, tail) = col_k.split_at_mut(1);
        let tl = larfg(&mut head[0], tail);
        d[k] = head[0].real();
        tau_l[k] = tl;
        if tl != T::zero() && k + 1 < n {
            let tl_conj = tl.conj();
            for c in k + 1..n {
                let (left, right) = a.two_cols_mut(k, c);
                let tail = &left[k + 1..];
                let col_c = &mut right[k..];
                let dot = col_c[0] + dotc(tail, &col_c[1..]);
                let factor = tl_conj * dot;
                col_c[0] = col_c[0] - factor;
                axpy(tail, -factor, &mut col_c[1..]);
            }
        }
        if k + 1 < n {
            let row_len = n - k - 1;
            for (r, slot) in row_buf[..row_len].iter_mut().enumerate() {
                *slot = a[(k, k + 1 + r)].conj();
            }
            let (rhead, rtail) = row_buf[..row_len].split_at_mut(1);
            let tr = larfg(&mut rhead[0], rtail);
            e[k] = rhead[0].real();
            tau_r[k] = tr;
            for (r, &entry) in rtail.iter().enumerate() {
                a[(k, k + 2 + r)] = entry;
            }
            if tr != T::zero() && k + 1 < m {
                let rows = m - k - 1;
                let w = &mut work[..rows];
                w.copy_from_slice(&a.col(k + 1)[k + 1..]);
                for (r, &vr) in rtail.iter().enumerate() {
                    if vr != T::zero() {
                        axpy(&a.col(k + 2 + r)[k + 1..], vr, w);
                    }
                }
                axpy(w, -tr, &mut a.col_mut(k + 1)[k + 1..]);
                for (r, &vr) in rtail.iter().enumerate() {
                    let factor = -(tr * vr.conj());
                    if factor != T::zero() {
                        axpy(w, factor, &mut a.col_mut(k + 2 + r)[k + 1..]);
                    }
                }
            }
        }
    }
}

struct BidiagPanel<T> {
    u: Mat<T>,
    v: Mat<T>,
    x: Mat<T>,
    y: Mat<T>,
}

impl<T: Scalar> BidiagPanel<T> {
    fn new(mr: usize, nc: usize, nb: usize) -> Self {
        BidiagPanel {
            u: Mat::zeros(mr, nb),
            v: Mat::zeros(nc, nb),
            x: Mat::zeros(mr, nb),
            y: Mat::zeros(nc, nb),
        }
    }
}

fn bidiagonalize_panel<T: Scalar>(
    a: &mut Mat<T>,
    k0: usize,
    nb: usize,
    d: &mut [f64],
    e: &mut [f64],
    tau_l: &mut [T],
    tau_r: &mut [T],
) {
    let (m, n) = (a.rows(), a.cols());
    let (mr, nc) = (m - k0, n - k0);
    let mut panel: BidiagPanel<T> = BidiagPanel::new(mr, nc, nb);
    let mut row_buf = vec![T::zero(); nc];
    let mut tmp = vec![T::zero(); mr.max(nc)];

    for p in 0..nb {
        let k = k0 + p;
        if p > 0 {
            let col_k = &mut a.col_mut(k)[k..];
            for q in 0..p {
                let yq = -panel.y[(p, q)].conj();
                if yq != T::zero() {
                    axpy(&panel.u.col(q)[p..], yq, col_k);
                }
                let vq = -panel.v[(p, q)].conj();
                if vq != T::zero() {
                    axpy(&panel.x.col(q)[p..], vq, col_k);
                }
            }
        }
        let col_k = &mut a.col_mut(k)[k..];
        let (head, tail) = col_k.split_at_mut(1);
        let tl = larfg(&mut head[0], tail);
        d[k] = head[0].real();
        tau_l[k] = tl;
        panel.u[(p, p)] = T::one();
        panel.u.col_mut(p)[p + 1..].copy_from_slice(tail);

        if p + 1 < nc {
            if tl != T::zero() {
                let up = &panel.u.col(p)[p..];
                for c in p + 1..nc {
                    panel.y[(c, p)] = dotc(&a.col(k0 + c)[k..], up);
                }
                subtract_prev_projection(&panel.u, &mut panel.y, p, p + 1);
                for q in 0..p {
                    let xq = dotc(&panel.x.col(q)[p..], up);
                    if xq != T::zero() {
                        axpy(
                            &panel.v.col(q)[p + 1..],
                            -xq,
                            &mut panel.y.col_mut(p)[p + 1..],
                        );
                    }
                }
                for entry in &mut panel.y.col_mut(p)[p + 1..] {
                    *entry = tl * *entry;
                }
            }

            let row_len = nc - p - 1;
            for (r, slot) in row_buf.iter_mut().take(row_len).enumerate() {
                let c = p + 1 + r;
                let mut val = a[(k, k0 + c)];
                for q in 0..=p {
                    val = val - panel.u[(p, q)] * panel.y[(c, q)].conj();
                }
                for q in 0..p {
                    val = val - panel.x[(p, q)] * panel.v[(c, q)].conj();
                }
                *slot = val.conj();
            }
            let (rhead, rtail) = row_buf[..row_len].split_at_mut(1);
            let tr = larfg(&mut rhead[0], rtail);
            e[k] = rhead[0].real();
            tau_r[k] = tr;
            panel.v[(p + 1, p)] = T::one();
            for (r, &entry) in rtail.iter().enumerate() {
                panel.v[(p + 2 + r, p)] = entry;
                a[(k, k + 2 + r)] = entry;
            }

            if tr != T::zero() && p + 1 < mr {
                let x_len = mr - p - 1;
                let vp = &panel.v.col(p)[p + 1..];
                let acc = &mut tmp[..x_len];
                acc.fill(T::zero());
                for (r, &vr) in vp.iter().enumerate() {
                    if vr != T::zero() {
                        axpy(&a.col(k + 1 + r)[k + 1..], vr, acc);
                    }
                }
                for q in 0..=p {
                    let yv = dotc(&panel.y.col(q)[p + 1..], vp);
                    if yv != T::zero() {
                        axpy(&panel.u.col(q)[p + 1..], -yv, acc);
                    }
                }
                for q in 0..p {
                    let vv = dotc(&panel.v.col(q)[p + 1..], vp);
                    if vv != T::zero() {
                        axpy(&panel.x.col(q)[p + 1..], -vv, acc);
                    }
                }
                let xp = &mut panel.x.col_mut(p)[p + 1..];
                for (dst, &src) in xp.iter_mut().zip(acc.iter()) {
                    *dst = tr * src;
                }
            }
        }
    }

    if k0 + nb < n {
        let tr_rows = mr - nb;
        let tr_cols = nc - nb;
        let mut trail = a.as_mut().sub(k0 + nb, tr_rows, k0 + nb, tr_cols);
        product(
            trail.rb_mut(),
            true,
            (panel.u.as_ref().sub(nb, tr_rows, 0, nb), false),
            (panel.y.as_ref().sub(nb, tr_cols, 0, nb).t(), true),
            -T::one(),
        );
        product(
            trail,
            true,
            (panel.x.as_ref().sub(nb, tr_rows, 0, nb), false),
            (panel.v.as_ref().sub(nb, tr_cols, 0, nb).t(), true),
            -T::one(),
        );
    }
}

fn apply_left_bidiag_q<T: Scalar>(a: &Mat<T>, tau_l: &[T], out: &mut Mat<T>) {
    let (m, n) = (a.rows(), a.cols());
    let nc = out.cols();
    let mut k1 = n;
    while k1 > 0 {
        let k0 = k1.saturating_sub(DENSE_LU_BLOCK);
        let nb = k1 - k0;
        if nc < DENSE_TRI_DIRECT_COLS || nb == 1 {
            for k in (k0..k1).rev() {
                let tau = tau_l[k];
                if tau == T::zero() {
                    continue;
                }
                let tail = &a.col(k)[k + 1..];
                for c in 0..nc {
                    let col = &mut out.col_mut(c)[k..];
                    let dot = col[0] + dotc(tail, &col[1..]);
                    let factor = tau * dot;
                    col[0] = col[0] - factor;
                    axpy(tail, -factor, &mut col[1..]);
                }
            }
        } else {
            let mr = m - k0;
            let mut v = Mat::<T>::zeros(mr, nb);
            for p in 0..nb {
                let k = k0 + p;
                if tau_l[k] != T::zero() {
                    v[(p, p)] = T::one();
                    v.col_mut(p)[p + 1..].copy_from_slice(&a.col(k)[k + 1..]);
                }
            }
            let t = build_wy_t(&v, &tau_l[k0..k1]);
            apply_wy(
                v.as_ref(),
                t.as_ref(),
                false,
                out.as_mut().sub(k0, mr, 0, nc),
            );
        }
        k1 = k0;
    }
}

fn apply_right_bidiag_q<T: Scalar>(a: &Mat<T>, tau_r: &[T], out: &mut Mat<T>) {
    let n = a.cols();
    if n <= 1 {
        return;
    }
    let steps = n - 1;
    let nc = out.cols();
    let mut k1 = steps;
    while k1 > 0 {
        let k0 = k1.saturating_sub(DENSE_LU_BLOCK);
        let nb = k1 - k0;
        let row_start = k0 + 1;
        let mr = n - row_start;
        let mut v = Mat::<T>::zeros(mr, nb);
        for p in 0..nb {
            let k = k0 + p;
            if tau_r[k] != T::zero() {
                v[(p, p)] = T::one();
                for r in 0..mr - p - 1 {
                    v[(p + 1 + r, p)] = a[(k, k + 2 + r)];
                }
            }
        }
        let t = build_wy_t(&v, &tau_r[k0..k1]);
        apply_wy(
            v.as_ref(),
            t.as_ref(),
            false,
            out.as_mut().sub(row_start, mr, 0, nc),
        );
        k1 = k0;
    }
}

fn bidiag_qr(
    d: &mut [f64],
    e: &mut [f64],
    eps: f64,
    need_v: bool,
) -> Result<(Mat<f64>, Option<Mat<f64>>), RslabError> {
    let n = d.len();
    let mut u = Mat::<f64>::identity(n);
    let mut v = need_v.then(|| Mat::<f64>::identity(n));
    let scale = d
        .iter()
        .chain(e.iter())
        .map(|x| x.abs())
        .fold(0.0_f64, f64::max);
    if scale == 0.0 {
        return Ok((u, v));
    }
    let zero_tol = eps * scale;
    let max_iter = QR_ITER_PER_DIM * n;
    let mut iter = 0;
    let mut q = n - 1;
    let mut stalled = 0;

    while q > 0 {
        for i in 0..q {
            if e[i].abs() <= eps * (d[i].abs() + d[i + 1].abs()) + zero_tol * eps {
                e[i] = 0.0;
            }
        }
        while q > 0 && e[q - 1] == 0.0 {
            q -= 1;
            stalled = 0;
        }
        if q == 0 {
            break;
        }
        let mut p = q - 1;
        while p > 0 && e[p - 1] != 0.0 {
            p -= 1;
        }

        let mut split_zero = false;
        for i in p..q {
            if d[i].abs() <= zero_tol {
                d[i] = 0.0;
                let mut bulge = e[i];
                e[i] = 0.0;
                for j in i + 1..=q {
                    let (c, s, r) = givens(d[j], bulge);
                    d[j] = r;
                    if j < q {
                        bulge = -s * e[j];
                        e[j] *= c;
                    }
                    rot_cols_real(&mut u, i, j, c, -s);
                }
                split_zero = true;
                break;
            }
        }
        if split_zero {
            continue;
        }

        if d[q].abs() <= zero_tol {
            d[q] = 0.0;
            let mut bulge = e[q - 1];
            e[q - 1] = 0.0;
            for j in (p..q).rev() {
                let (c, s, r) = givens(d[j], bulge);
                d[j] = r;
                if j > p {
                    bulge = -s * e[j - 1];
                    e[j - 1] *= c;
                }
                if let Some(v) = v.as_mut() {
                    rot_cols_real(v, j, q, c, s);
                }
            }
            continue;
        }

        if iter >= max_iter {
            return Err(RslabError::NotConverged {
                iterations: max_iter,
            });
        }
        iter += 1;
        stalled += 1;

        let (mut f, mut g) = if stalled % SCHUR_EXCEPTIONAL_PERIOD == 0 {
            (d[p], e[p])
        } else {
            let t11 = d[q - 1] * d[q - 1] + if q - 1 > p { e[q - 2] * e[q - 2] } else { 0.0 };
            let t22 = d[q] * d[q] + e[q - 1] * e[q - 1];
            let t12 = d[q - 1] * e[q - 1];
            let delta = 0.5 * (t11 - t22);
            let mu = if t12 == 0.0 {
                t22
            } else {
                t22 - (t12 * t12) / (delta + delta.hypot(t12).copysign(delta))
            };
            (d[p] * d[p] - mu, d[p] * e[p])
        };

        for k in p..q {
            let (c, s, r) = givens(f, g);
            if k > p {
                e[k - 1] = r;
            }
            let (dk, ek) = (d[k], e[k]);
            d[k] = c * dk + s * ek;
            e[k] = -s * dk + c * ek;
            let bulge = s * d[k + 1];
            d[k + 1] *= c;
            if let Some(v) = v.as_mut() {
                rot_cols_real(v, k, k + 1, c, s);
            }

            let (c, s, r) = givens(d[k], bulge);
            d[k] = r;
            let (ek, dk1) = (e[k], d[k + 1]);
            e[k] = c * ek + s * dk1;
            d[k + 1] = -s * ek + c * dk1;
            if k + 1 < q {
                f = e[k];
                g = s * e[k + 1];
                e[k + 1] *= c;
            }
            rot_cols_real(&mut u, k, k + 1, c, s);
        }
    }

    for (j, dj) in d.iter_mut().enumerate() {
        if *dj < 0.0 {
            *dj = -*dj;
            for entry in u.col_mut(j) {
                *entry = -*entry;
            }
        }
    }
    Ok((u, v))
}

fn bidiag_core<T: Scalar>(
    mut g: Mat<T>,
    exponent: i32,
    need_v: bool,
) -> Result<SvdParts<T>, RslabError> {
    let (m, n) = (g.rows(), g.cols());
    if m > 2 * n {
        let qr = Qr::of(g);
        let r = qr.r();
        let (u_r, s, v) = bidiag_core(r, exponent, need_v)?;
        let u = qr.q_times(u_r.as_ref());
        return Ok((u, s, v));
    }

    let mut d = vec![0.0_f64; n];
    let mut e = vec![0.0_f64; n.saturating_sub(1)];
    let mut tau_l = vec![T::zero(); n];
    let mut tau_r = vec![T::zero(); n.saturating_sub(1)];
    let mut k0 = 0;
    while n - k0 > 2 * DENSE_LU_BLOCK {
        let nb = DENSE_LU_BLOCK;
        bidiagonalize_panel(&mut g, k0, nb, &mut d, &mut e, &mut tau_l, &mut tau_r);
        k0 += nb;
    }
    if k0 < n {
        bidiagonalize_unblocked(&mut g, k0, &mut d, &mut e, &mut tau_l, &mut tau_r);
    }

    let (ub, vb) = bidiag_qr(&mut d, &mut e, T::EPSILON, need_v)?;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&p, &q| d[q].total_cmp(&d[p]));
    let s: Vec<f64> = order.iter().map(|&j| d[j] * 2f64.powi(-exponent)).collect();

    let mut u = Mat::from_fn(m, n, |i, c| {
        if i < n {
            T::from_real(ub[(i, order[c])])
        } else {
            T::zero()
        }
    });
    apply_left_bidiag_q(&g, &tau_l, &mut u);

    let v = vb.map(|vb| {
        let mut v_out = Mat::from_fn(n, n, |i, c| T::from_real(vb[(i, order[c])]));
        apply_right_bidiag_q(&g, &tau_r, &mut v_out);
        v_out
    });
    Ok((u, s, v))
}

fn svd_tall<T: Scalar>(a: MatRef<'_, T>, need_v: bool) -> Result<SvdParts<T>, RslabError> {
    let _s = rsprobe::scope!(DEBUG, "dense_svd");
    let mut g = a.to_mat();
    if g.col_major().iter().any(|x| !x.is_finite()) {
        return Err(RslabError::NotConverged {
            iterations: JACOBI_SWEEPS,
        });
    }
    let size = norm(g.col_major());
    if size == 0.0 {
        let (m, n) = (g.rows(), g.cols());
        let u = Mat::from_fn(m, n, |i, j| if i == j { T::one() } else { T::zero() });
        let s = vec![0.0; n];
        let v = need_v.then(|| Mat::identity(n));
        return Ok((u, s, v));
    }
    if !size.is_finite() {
        return Err(RslabError::NotConverged {
            iterations: JACOBI_SWEEPS,
        });
    }
    let exponent = -(size.log2().round() as i32);
    let halves = [exponent / 2, exponent - exponent / 2].map(|half| T::from_real(2f64.powi(half)));
    g.col_major_mut()
        .iter_mut()
        .for_each(|entry| *entry = *entry * halves[0] * halves[1]);

    if g.cols() <= DENSE_LU_BLOCK {
        jacobi_core(g, exponent, need_v)
    } else {
        bidiag_core(g, exponent, need_v)
    }
}

pub(crate) fn dense_svd<T: Scalar>(a: MatRef<'_, T>) -> Result<Svd<T>, RslabError> {
    let (m, n) = (a.rows(), a.cols());
    if m < n {
        let adjoint = Mat::from_fn(n, m, |i, j| a.get(j, i).conj());
        let Svd { u, s, v } = dense_svd(adjoint.as_ref())?;
        return Ok(Svd { u: v, s, v: u });
    }
    let (u, s, v) = svd_tall(a, true)?;
    let Some(v) = v else {
        unreachable!("right singular vectors requested");
    };
    Ok(Svd { u, s, v })
}

pub(crate) fn svd_left<T: Scalar>(a: MatRef<'_, T>) -> Result<LeftSvd<T>, RslabError> {
    let (m, n) = (a.rows(), a.cols());
    if m < n {
        let Svd { u, s, .. } = dense_svd(a)?;
        return Ok(LeftSvd { u, s });
    }
    let (u, s, _) = svd_tall(a, false)?;
    Ok(LeftSvd { u, s })
}
