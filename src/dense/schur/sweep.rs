//! One small-bulge multishift QR sweep (Braman, Byers and Mathias 2002,
//! LAPACK `xLAQR5`): a chain of bulges of two shifts each runs down the
//! active block together. From `SWEEP_ACCUMULATE_SHIFTS` shifts on, the
//! reflections of a stretch of the chain are gathered in a small unitary
//! `U`, and the rows and columns outside the stretch are updated by
//! products with it.

use std::ops::Range;

use crate::constants::{BULGE_ROWS, SWEEP_ACCUMULATE_SHIFTS};
use crate::dense::hessenberg::larfg;
use crate::dense::mat::Mat;
use crate::dense::schur::lahqr::{abs1, reflect_cols, reflect_rows, shift_column, C};
use crate::dense::schur::{transform, Side};
use crate::scalar::Scalar;

fn rows(from: isize, to_inclusive: isize) -> Range<usize> {
    from.max(0) as usize..(to_inclusive + 1).max(from.max(0)) as usize
}

fn deflate<T: Scalar>(h: &mut Mat<T>, k: usize, ktop: usize, kbot: usize, ulp: f64, small: f64) {
    if h[(k + 1, k)] == T::zero() {
        return;
    }
    let mut tst1 = abs1(h[(k, k)]) + abs1(h[(k + 1, k + 1)]);
    if tst1 == 0.0 {
        for d in 1..=BULGE_ROWS {
            if k >= ktop + d {
                tst1 += abs1(h[(k, k - d)]);
            }
        }
        for d in 2..=BULGE_ROWS + 1 {
            if k + d <= kbot {
                tst1 += abs1(h[(k + d, k + 1)]);
            }
        }
    }
    let sub = abs1(h[(k + 1, k)]);
    if sub > small.max(ulp * tst1) {
        return;
    }
    let up = abs1(h[(k, k + 1)]);
    let (h12, h21) = (sub.max(up), sub.min(up));
    let diff = abs1(h[(k, k)] - h[(k + 1, k + 1)]);
    let (h11, h22) = (
        abs1(h[(k + 1, k + 1)]).max(diff),
        abs1(h[(k + 1, k + 1)]).min(diff),
    );
    let scl = h11 + h12;
    let tst2 = h22 * (h11 / scl);
    if tst2 == 0.0 || h21 * (h12 / scl) <= small.max(ulp * tst2) {
        h[(k + 1, k)] = T::zero();
    }
}

pub(super) fn sweep<T: Scalar>(
    h: &mut Mat<T>,
    mut z: Option<&mut Mat<T>>,
    ktop: usize,
    kbot: usize,
    shifts: &mut [C],
    want_t: bool,
) {
    let _s = rsprobe::scope!("sweep");
    let n = h.rows();
    let ns = shifts.len() - shifts.len() % 2;
    if ns < 2 || ktop >= kbot {
        return;
    }
    if !T::COMPLEX {
        for i in (0..ns.saturating_sub(2)).step_by(2) {
            if shifts[i].im != -shifts[i + 1].im {
                shifts[i..i + 3].rotate_left(1);
            }
        }
    }
    let ulp = T::EPSILON;
    let small = T::SAFE_MIN * (n as f64 / ulp);
    let accum = ns >= SWEEP_ACCUMULATE_SHIFTS;
    if ktop + 2 <= kbot {
        h[(ktop + 2, ktop)] = T::zero();
    }
    let nbmps = ns / 2;
    let kdu = 2 * ns;
    let (ktop_i, kbot_i) = (ktop as isize, kbot as isize);
    let mut taus = vec![T::zero(); nbmps];
    let mut vs = vec![[T::zero(); BULGE_ROWS]; nbmps];
    let mut u = Mat::<T>::zeros(kdu, kdu);
    let mut incol = ktop_i - 2 * nbmps as isize + 1;
    while incol <= kbot_i - 2 {
        let jtop = if accum {
            ktop_i.max(incol)
        } else if want_t {
            0
        } else {
            ktop_i
        };
        let ndcol = incol + kdu as isize;
        let jbot = if accum {
            ndcol.min(kbot_i)
        } else if want_t {
            n as isize - 1
        } else {
            kbot_i
        };
        if accum {
            u.col_major_mut().fill(T::zero());
            for i in 0..kdu {
                u[(i, i)] = T::one();
            }
        }
        let last = (incol + 2 * nbmps as isize - 1).min(kbot_i - 2);
        for krcol in incol..=last {
            let mtop = 1.max((ktop_i - krcol) / 2 + 1) as usize;
            let mbot = (nbmps as isize).min((kbot_i - krcol - 1) / 2) as usize;
            let m22 = mbot + 1;
            let bmp22 = mbot < nbmps && krcol + 2 * (m22 as isize - 1) == kbot_i - 2;
            if bmp22 {
                let k = krcol + 2 * (m22 as isize - 1);
                let ku = (k + 1) as usize;
                let mut v = if k == ktop_i - 1 {
                    shift_column(h, ku, 2, shifts[2 * m22 - 2], shifts[2 * m22 - 1])
                } else {
                    [h[(ku, ku - 1)], h[(ku + 1, ku - 1)], T::zero()]
                };
                let (head, tail) = v.split_at_mut(1);
                let tau = larfg(&mut head[0], &mut tail[..1]);
                if k != ktop_i - 1 {
                    h[(ku, ku - 1)] = v[0];
                    h[(ku + 1, ku - 1)] = T::zero();
                }
                v[0] = T::one();
                reflect_cols(
                    h,
                    ku,
                    2,
                    tau,
                    v,
                    rows(jtop, kbot_i.min(k + BULGE_ROWS as isize)),
                );
                reflect_rows(h, ku, 2, tau, v, ku..(jbot + 1) as usize);
                if k >= ktop_i {
                    deflate(h, k as usize, ktop, kbot, ulp, small);
                }
                if accum {
                    let kms = (k - incol) as usize;
                    reflect_cols(
                        &mut u,
                        kms,
                        2,
                        tau,
                        v,
                        rows(1.max(ktop_i - incol) - 1, kdu as isize - 1),
                    );
                } else if let Some(z) = z.as_deref_mut() {
                    let zr = z.rows();
                    reflect_cols(z, ku, 2, tau, v, 0..zr);
                }
            }
            for m in (mtop..=mbot).rev() {
                let k = krcol + 2 * (m as isize - 1);
                let ku = (k + 1) as usize;
                let (s1, s2) = (shifts[2 * m - 2], shifts[2 * m - 1]);
                if k == ktop_i - 1 {
                    let mut v = shift_column(h, ktop, BULGE_ROWS, s1, s2);
                    let (head, tail) = v.split_at_mut(1);
                    taus[m - 1] = larfg(&mut head[0], &mut tail[..2]);
                    v[0] = T::one();
                    vs[m - 1] = v;
                } else {
                    let (tau, v) = (taus[m - 1], vs[m - 1]);
                    let refsum = tau * v[2] * h[(ku + 2, ku + 1)];
                    h[(ku + 2, ku - 1)] = -refsum;
                    h[(ku + 2, ku)] = -refsum * v[1].conj();
                    h[(ku + 2, ku + 1)] = h[(ku + 2, ku + 1)] - refsum * v[2].conj();
                    let mut v = [h[(ku, ku - 1)], h[(ku + 1, ku - 1)], h[(ku + 2, ku - 1)]];
                    let (head, tail) = v.split_at_mut(1);
                    let tau = larfg(&mut head[0], &mut tail[..2]);
                    let beta = v[0];
                    v[0] = T::one();
                    let typical = h[(ku + 2, ku - 1)] != T::zero()
                        || h[(ku + 2, ku)] != T::zero()
                        || h[(ku + 2, ku + 1)] == T::zero();
                    let mut chosen = (tau, v);
                    if typical {
                        h[(ku, ku - 1)] = beta;
                    } else {
                        let mut vt = shift_column(h, ku, BULGE_ROWS, s1, s2);
                        let (head, tail) = vt.split_at_mut(1);
                        let taut = larfg(&mut head[0], &mut tail[..2]);
                        vt[0] = T::one();
                        let refsum =
                            taut.conj() * (h[(ku, ku - 1)] + vt[1].conj() * h[(ku + 1, ku - 1)]);
                        let off = abs1(h[(ku + 1, ku - 1)] - refsum * vt[1]) + abs1(refsum * vt[2]);
                        let scale = abs1(h[(ku - 1, ku - 1)])
                            + abs1(h[(ku, ku)])
                            + abs1(h[(ku + 1, ku + 1)]);
                        if off > ulp * scale {
                            h[(ku, ku - 1)] = beta;
                        } else {
                            h[(ku, ku - 1)] = h[(ku, ku - 1)] - refsum;
                            chosen = (taut, vt);
                        }
                    }
                    h[(ku + 1, ku - 1)] = T::zero();
                    h[(ku + 2, ku - 1)] = T::zero();
                    taus[m - 1] = chosen.0;
                    vs[m - 1] = chosen.1;
                }
                let (tau, v) = (taus[m - 1], vs[m - 1]);
                reflect_cols(
                    h,
                    ku,
                    BULGE_ROWS,
                    tau,
                    v,
                    rows(jtop, kbot_i.min(k + BULGE_ROWS as isize)),
                );
                reflect_rows(h, ku, BULGE_ROWS, tau, v, ku..ku + 1);
                if k >= ktop_i {
                    deflate(h, k as usize, ktop, kbot, ulp, small);
                }
            }
            for m in (mtop..=mbot).rev() {
                let k = krcol + 2 * (m as isize - 1);
                let ku = (k + 1) as usize;
                let from = ktop_i.max(krcol + 2 * m as isize);
                reflect_rows(h, ku, BULGE_ROWS, taus[m - 1], vs[m - 1], rows(from, jbot));
            }
            if accum {
                for m in (mtop..=mbot).rev() {
                    let k = krcol + 2 * (m as isize - 1);
                    let kms = k - incol;
                    let i2 = 1.max(ktop_i - incol).max(kms - (krcol - incol) + 1);
                    let i4 = (kdu as isize)
                        .min(krcol + 2 * (mbot as isize - 1) - incol + BULGE_ROWS as isize + 2);
                    reflect_cols(
                        &mut u,
                        kms as usize,
                        BULGE_ROWS,
                        taus[m - 1],
                        vs[m - 1],
                        rows(i2 - 1, i4 - 1),
                    );
                }
            } else if let Some(z) = z.as_deref_mut() {
                let zr = z.rows();
                for m in (mtop..=mbot).rev() {
                    let ku = (krcol + 2 * (m as isize - 1) + 1) as usize;
                    reflect_cols(z, ku, BULGE_ROWS, taus[m - 1], vs[m - 1], 0..zr);
                }
            }
        }
        if accum {
            let _f = rsprobe::scope!("far");
            let (jtop, jbot) = if want_t { (0, n - 1) } else { (ktop, kbot) };
            let k1 = 1.max(ktop_i - incol) as usize;
            let nu = (kdu - 0.max(ndcol - kbot_i) as usize) - k1 + 1;
            let first = (incol + k1 as isize) as usize;
            let ub = u.as_ref().sub(k1 - 1, nu, k1 - 1, nu);
            let right_from = ndcol.min(kbot_i) as usize + 1;
            if right_from <= jbot {
                transform(
                    h,
                    [(first, nu), (right_from, jbot + 1 - right_from)],
                    ub,
                    Side::AdjointLeft,
                );
            }
            let above_end = ktop.max(incol.max(0) as usize);
            if jtop < above_end {
                transform(h, [(jtop, above_end - jtop), (first, nu)], ub, Side::Right);
            }
            if let Some(z) = z.as_deref_mut() {
                let zr = z.rows();
                transform(z, [(0, zr), (first, nu)], ub, Side::Right);
            }
        }
        incol += 2 * nbmps as isize;
    }
}
