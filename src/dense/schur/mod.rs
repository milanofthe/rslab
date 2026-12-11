//! The Schur form `A = Q T Q^H` of a real or complex square matrix and its
//! eigenvalues, one implementation for every [`Scalar`]: the Hessenberg
//! reduction of [`crate::dense::hessenberg`] and the small-bulge multishift
//! QR algorithm with aggressive early deflation (Braman, Byers and Mathias
//! 2002; LAPACK `xLAQR0`). Every step uses two shifts, so both fields share
//! the sweeps, the deflation window and the small QR iteration. A real
//! matrix keeps a complex pair of eigenvalues in a standard block of two
//! on the diagonal of `T` (quasi-triangular), a complex matrix has `T`
//! triangular.
//!
//! A sweep takes `SCHUR_SHIFTS_PER_ROOT` times the root of the rows of the
//! active block as shifts, even, and a deflation window as many rows.
//! `multishift` works on the rows and columns `lo..hi` of a Hessenberg
//! matrix with the `z` and `want_t` of `lahqr` and fails as it does, with
//! the rows that did not converge. `schur` returns `T` and `Q`, and
//! `eigenvalues` the eigenvalues of the diagonal blocks in their order,
//! without forming either.

mod aed;
mod lahqr;
mod reorder;
mod simd;
mod sweep;

use num_complex::Complex;

use crate::constants::{
    BULGE_ROWS, QR_BUDGET_MIN_ROWS, QR_EXCEPTIONAL_SHIFT, QR_EXCEPTIONAL_SKEW, QR_ITER_PER_DIM,
    SCHUR_BLOCKED_MIN, SCHUR_EXCEPTIONAL_PERIOD, SCHUR_GROWING_WINDOW, SCHUR_NIBBLE,
    SCHUR_SHIFTS_PER_ROOT, SCHUR_SHIFT_SHARE, SCHUR_WINDOW_SHARE,
};
use crate::dense::hessenberg::reduce;
use crate::dense::mat::{product, Mat, MatRef};
use crate::scalar::Scalar;

use lahqr::{abs1, block_eigenvalues, eig22, lahqr, wide, C};

fn shift_count(nh: usize) -> usize {
    let ns = (SCHUR_SHIFTS_PER_ROOT * (nh as f64).sqrt()) as usize;
    2.max(ns - ns % 2)
}

#[derive(Clone, Copy)]
enum Side {
    AdjointLeft,
    Right,
}

fn transform<T: Scalar>(h: &mut Mat<T>, at: [(usize, usize); 2], u: MatRef<'_, T>, side: Side) {
    let [(r0, nr), (c0, nc)] = at;
    let block = h.as_ref().sub(r0, nr, c0, nc).to_mat();
    let (a, b) = match side {
        Side::AdjointLeft => ((u.t(), true), (block.as_ref(), false)),
        Side::Right => ((block.as_ref(), false), (u, false)),
    };
    product(h.as_mut().sub(r0, nr, c0, nc), false, a, b, T::one());
}

pub(super) fn multishift<T: Scalar>(
    h: &mut Mat<T>,
    mut z: Option<&mut Mat<T>>,
    lo: usize,
    hi: usize,
    want_t: bool,
) -> Result<(), usize> {
    let n = h.rows();
    if n < SCHUR_BLOCKED_MIN {
        return lahqr(h, z, lo, hi, want_t);
    }
    if hi <= lo + 1 {
        return Ok(());
    }
    let nh = hi - lo;
    let nsmax = (n - BULGE_ROWS) / SCHUR_SHIFT_SHARE - (n - BULGE_ROWS) / SCHUR_SHIFT_SHARE % 2;
    let nwmax = (n - 1) / SCHUR_WINDOW_SHARE;
    let nsr = shift_count(nh)
        .min((n - BULGE_ROWS) / SCHUR_SHIFT_SHARE)
        .min(nh - 1);
    let nsr = 2.max(nsr - nsr % 2);
    let nwr = shift_count(nh);
    let nwr = 2.max(nwr).min(nh).min(nwmax);
    let mut nw = nwmax;
    let mut ndfl = 1usize;
    let mut ndec: isize = -1;
    let budget = QR_ITER_PER_DIM.max(2 * SCHUR_EXCEPTIONAL_PERIOD) * nh.max(QR_BUDGET_MIN_ROWS);
    let mut kbot = hi as isize - 1;
    for _ in 0..budget {
        if kbot < lo as isize {
            return Ok(());
        }
        let kb = kbot as usize;
        let mut ktop = lo;
        for k in (lo + 1..=kb).rev() {
            if h[(k, k - 1)] == T::zero() {
                ktop = k;
                break;
            }
        }
        let nh = kb - ktop + 1;
        let nwupbd = nh.min(nwmax);
        nw = if ndfl < SCHUR_GROWING_WINDOW {
            nwupbd.min(nwr)
        } else {
            nwupbd.min(2 * nw)
        };
        if nw < nwmax {
            if nw + 1 >= nh {
                nw = nh;
            } else {
                let kwtop = kb + 1 - nw;
                if abs1(h[(kwtop, kwtop - 1)]) > abs1(h[(kwtop - 1, kwtop - 2)]) {
                    nw += 1;
                }
            }
        }
        if ndfl < SCHUR_GROWING_WINDOW {
            ndec = -1;
        } else if ndec >= 0 || nw >= nwupbd {
            ndec += 1;
            if (nw as isize) - ndec < 2 {
                ndec = 0;
            }
            nw = (nw as isize - ndec) as usize;
        }
        let window = aed::deflate(h, z.as_deref_mut(), ktop, kb, nw, want_t);
        let ld = window.deflated;
        kbot -= ld as isize;
        if kbot < ktop as isize {
            ndfl = 1;
            continue;
        }
        let kb = kbot as usize;
        let active = kb + 1 - ktop;
        if ld == 0
            || (ld as f64 <= nw as f64 * SCHUR_NIBBLE && active > SCHUR_BLOCKED_MIN.min(nwmax))
        {
            let ns = nsmax.min(nsr).min(2.max(kb - ktop));
            let ns = ns - ns % 2;
            let mut shifts = if ndfl.is_multiple_of(SCHUR_EXCEPTIONAL_PERIOD) {
                exceptional_shifts(h, ktop, kb, ns)
            } else {
                chosen_shifts(h, kb, ns, window.shifts)
            };
            if shifts.len() == 2 && !T::COMPLEX && shifts[0].im == 0.0 && shifts[1].im == 0.0 {
                let d = wide(h[(kb, kb)]);
                let best = if (shifts[1] - d).norm() < (shifts[0] - d).norm() {
                    shifts[1]
                } else {
                    shifts[0]
                };
                shifts = vec![best, best];
            }
            let count = ns.min(shifts.len());
            let count = count - count % 2;
            let from = shifts.len() - count;
            sweep::sweep(h, z.as_deref_mut(), ktop, kb, &mut shifts[from..], want_t);
        }
        ndfl = if ld > 0 { 1 } else { ndfl + 1 };
    }
    Err((kbot + 1).max(0) as usize)
}

fn exceptional_shifts<T: Scalar>(h: &Mat<T>, ktop: usize, kbot: usize, ns: usize) -> Vec<C> {
    let ks = kbot + 1 - ns;
    let mut shifts = vec![C::new(0.0, 0.0); ns];
    let mut i = kbot;
    while i >= (ks + 1).max(ktop + 2) {
        let (s1, s2) = if T::COMPLEX {
            let s = wide(h[(i, i)]) + QR_EXCEPTIONAL_SHIFT * abs1(h[(i, i - 1)]);
            (s, s)
        } else {
            let ss = abs1(h[(i, i - 1)]) + abs1(h[(i - 1, i - 2)]);
            let aa = C::new(QR_EXCEPTIONAL_SHIFT * ss + h[(i, i)].real(), 0.0);
            eig22(
                aa,
                C::new(ss, 0.0),
                C::new(QR_EXCEPTIONAL_SKEW * ss, 0.0),
                aa,
            )
        };
        shifts[i - 1 - ks] = s1;
        shifts[i - ks] = s2;
        if i < 2 {
            break;
        }
        i -= 2;
    }
    if ks == ktop {
        let d = wide(h[(ks + 1, ks + 1)]);
        shifts[0] = d;
        shifts[1] = d;
    }
    shifts
}

fn chosen_shifts<T: Scalar>(h: &Mat<T>, kbot: usize, ns: usize, from_window: Vec<C>) -> Vec<C> {
    let mut shifts = from_window;
    if shifts.len() <= ns / 2 {
        let ks = kbot + 1 - ns;
        let mut block = Mat::from_fn(ns, ns, |i, j| h[(ks + i, ks + j)]);
        let failed = multishift(&mut block, None, 0, ns, false)
            .err()
            .unwrap_or(0);
        let mut values = vec![C::new(0.0, 0.0); ns];
        block_eigenvalues(&block, failed, ns, &mut values[failed..]);
        shifts = values[failed..].to_vec();
        if shifts.len() < 2 {
            let (a, b) = eig22(
                wide(h[(kbot - 1, kbot - 1)]),
                wide(h[(kbot - 1, kbot)]),
                wide(h[(kbot, kbot - 1)]),
                wide(h[(kbot, kbot)]),
            );
            shifts = vec![a, b];
        }
    }
    if shifts.len() > ns {
        shifts.sort_by(|a, b| b.l1_norm().total_cmp(&a.l1_norm()));
    }
    if !T::COMPLEX {
        let mut i = shifts.len();
        while i >= BULGE_ROWS {
            let k = i - 1;
            if shifts[k].im != -shifts[k - 1].im {
                shifts[k - 2..=k].rotate_right(1);
            }
            i -= 2;
        }
    }
    shifts
}

pub(crate) fn schur<T: Scalar>(mut a: Mat<T>) -> Result<(Mat<T>, Mat<T>), usize> {
    let _s = rsprobe::scope!("schur");
    let n = a.rows();
    let reflections = reduce(a.as_mut());
    let mut q = Mat::identity(n);
    reflections.apply_right(q.as_mut());
    multishift(&mut a, Some(&mut q), 0, n, true)?;
    Ok((a, q))
}

pub(crate) fn diagonal_eigenvalues<T: Scalar>(t: &Mat<T>) -> Vec<Complex<f64>> {
    let mut values = vec![C::new(0.0, 0.0); t.rows()];
    block_eigenvalues(t, 0, t.rows(), &mut values);
    values
}

pub(crate) fn eigenvalues<T: Scalar>(mut a: Mat<T>) -> Result<Vec<Complex<f64>>, usize> {
    let _s = rsprobe::scope!("eigenvalues");
    let n = a.rows();
    reduce(a.as_mut());
    let _q = rsprobe::scope!("qr");
    multishift(&mut a, None, 0, n, false)?;
    Ok(diagonal_eigenvalues(&a))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::mat::{gemm, gemm_conj};
    use crate::test_constants::{eig_backward_error, U32, U64};

    fn norm1<T: Scalar>(a: &Mat<T>) -> f64 {
        (0..a.cols())
            .map(|j| (0..a.rows()).map(|i| a[(i, j)].magnitude()).sum::<f64>())
            .fold(0.0, f64::max)
    }

    fn of<T: Scalar>(n: usize, f: impl Fn(usize, usize) -> (f64, f64)) -> Mat<T> {
        Mat::from_fn(n, n, |i, j| {
            let (re, im) = f(i, j);
            T::from_parts(re, im)
        })
    }

    fn random<T: Scalar>(n: usize, seed: u64) -> Mat<T> {
        let z = crate::test_lcg::complex(n * n, seed);
        of(n, |i, j| (z[i + j * n].re, z[i + j * n].im))
    }

    fn cases<T: Scalar>() -> Vec<(String, Mat<T>)> {
        let mut out = Vec::new();
        for n in [0, 1, 2, 3, 4, 7, 16, 40, 74, 75, 76, 101, 160, 230] {
            out.push((format!("random {n}"), random::<T>(n, 11 + n as u64)));
        }
        for n in [12, 90, 180] {
            let r = random::<T>(n, 5);
            let scale = |k: usize| 2f64.powi(-(k as i32) / 2);
            out.push((
                format!("graded {n}"),
                of(n, |i, j| {
                    let s = scale(i) * scale(j);
                    (r[(i, j)].real() * s, r[(i, j)].imag() * s)
                }),
            ));
        }
        for n in [10, 80, 120] {
            let roots: Vec<f64> = (1..=n).map(|k| k as f64 / n as f64).collect();
            let mut coeff = vec![1.0];
            for &r in &roots {
                let mut next = vec![0.0; coeff.len() + 1];
                for (k, &c) in coeff.iter().enumerate() {
                    next[k + 1] += c;
                    next[k] -= r * c;
                }
                coeff = next;
            }
            out.push((
                format!("companion {n}"),
                of(n, |i, j| {
                    if j == n - 1 {
                        (-coeff[i], 0.0)
                    } else if i == j + 1 {
                        (1.0, 0.0)
                    } else {
                        (0.0, 0.0)
                    }
                }),
            ));
        }
        for half in [5, 50, 100] {
            let n = 2 * half;
            let a = random::<T>(half, 21);
            let g = random::<T>(half, 22);
            let q = random::<T>(half, 23);
            let sym = |m: &Mat<T>, i: usize, j: usize| m[(i.min(j), i.max(j))].real();
            out.push((
                format!("hamiltonian {n}"),
                of(n, |i, j| match (i < half, j < half) {
                    (true, true) => (a[(i, j)].real(), 0.0),
                    (true, false) => (sym(&g, i, j - half), 0.0),
                    (false, true) => (sym(&q, i - half, j), 0.0),
                    (false, false) => (-a[(j - half, i - half)].real(), 0.0),
                }),
            ));
        }
        for n in [6, 90] {
            out.push((
                format!("jordan {n}"),
                of(n, |i, j| {
                    if j == i + 1 {
                        (1.0, 0.0)
                    } else if i == n - 1 && j == 0 {
                        (1e-12, 0.0)
                    } else {
                        (0.0, 0.0)
                    }
                }),
            ));
            out.push((
                format!("cyclic {n}"),
                of(n, |i, j| {
                    if i == (j + 1) % n {
                        (1.0, 0.0)
                    } else {
                        (0.0, 0.0)
                    }
                }),
            ));
            out.push((format!("zero {n}"), Mat::zeros(n, n)));
            out.push((format!("identity {n}"), Mat::identity(n)));
            let r = random::<T>(n, 3);
            out.push((
                format!("triangular {n}"),
                of(n, |i, j| {
                    if i <= j {
                        (r[(i, j)].real(), r[(i, j)].imag())
                    } else {
                        (0.0, 0.0)
                    }
                }),
            ));
        }
        out
    }

    fn check_structure<T: Scalar>(t: &Mat<T>, name: &str) {
        let n = t.rows();
        for j in 0..n {
            for i in j + 1..n {
                let entry = t[(i, j)];
                if entry == T::zero() {
                    continue;
                }
                assert!(!T::COMPLEX && i == j + 1, "{name}: T[{i}][{j}] = {entry:?}");
                assert!(
                    j == 0 || t[(j, j - 1)] == T::zero(),
                    "{name}: blocks of two at {j} overlap"
                );
                assert!(
                    j + 2 >= n || t[(j + 2, j + 1)] == T::zero(),
                    "{name}: blocks of two at {j} overlap"
                );
                assert!(
                    t[(j, j)] == t[(j + 1, j + 1)],
                    "{name}: block at {j} is not standard"
                );
                assert!(
                    t[(j, j + 1)].real() * entry.real() < 0.0,
                    "{name}: block at {j} has real eigenvalues"
                );
            }
        }
    }

    fn check<T: Scalar>(u: f64) {
        for (name, a) in cases::<T>() {
            let name = format!("{} {name}", std::any::type_name::<T>());
            let n = a.rows();
            let (t, q) =
                schur(a.clone()).unwrap_or_else(|i| panic!("{name}: rows ..{i} did not converge"));
            check_structure(&t, &name);
            let mut qt = Mat::zeros(n, n);
            gemm(qt.as_mut(), false, q.as_ref(), t.as_ref(), T::one());
            let mut residual = a.clone();
            let qt_ref = qt.as_ref();
            let _ = qt_ref;
            for j in 0..n {
                for i in 0..n {
                    let conj_back = {
                        let mut s = T::zero();
                        for k in 0..n {
                            s = s + qt[(i, k)] * q[(j, k)].conj();
                        }
                        s
                    };
                    residual[(i, j)] = residual[(i, j)] - conj_back;
                }
            }
            let bound = eig_backward_error(n.max(1), u);
            let scale = norm1(&a);
            assert!(
                norm1(&residual) <= bound * scale,
                "{name}: ||A - Q T Q^H||_1 = {:e} of {:e}",
                norm1(&residual),
                scale
            );
            let mut gram = Mat::<T>::identity(n);
            gemm_conj(gram.as_mut(), true, q.as_ref().t(), q.as_ref(), -T::one());
            assert!(
                norm1(&gram) <= bound,
                "{name}: ||I - Q^H Q||_1 = {:e}",
                norm1(&gram)
            );
            let fast = eigenvalues(a.clone())
                .unwrap_or_else(|i| panic!("{name}: rows ..{i} did not converge"));
            assert_eq!(fast.len(), n, "{name}");
            if n <= 40 {
                for &lambda in &fast {
                    let shifted: Vec<C> = (0..n * n)
                        .map(|k| {
                            let (i, j) = (k / n, k % n);
                            wide(a[(i, j)]) - if i == j { lambda } else { C::new(0.0, 0.0) }
                        })
                        .collect();
                    let sigma = crate::dense::svd(&shifted, n, n).unwrap().s[n - 1];
                    assert!(
                        sigma <= (n as f64).sqrt() * bound * scale.max(f64::MIN_POSITIVE),
                        "{name}: sigma_min(A - {lambda} I) = {sigma:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn schur_form_is_backward_stable_for_every_field() {
        check::<f64>(U64);
        check::<Complex<f64>>(U64);
        check::<f32>(U32);
        check::<Complex<f32>>(U32);
    }
}
