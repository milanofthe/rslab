//! Aggressive early deflation (Braman, Byers and Mathias 2002, LAPACK
//! `xLAQR3`): the trailing window of the active block is brought to Schur
//! form, and the eigenvalues whose entries of the spike, the column that
//! joins the window to the rest, are negligible deflate at once. The others
//! are moved to the top of the window, sorted by magnitude, and returned as
//! shifts, and the window is taken back to Hessenberg form.

use crate::constants::SCHUR_BLOCKED_MIN;
use crate::dense::hessenberg::{larfg, left_adjoint, reduce, right_product};
use crate::dense::mat::Mat;
use crate::dense::schur::lahqr::{abs1, block_eigenvalues, lahqr, C};
use crate::dense::schur::reorder::{block_size, move_up, swap};
use crate::dense::schur::{multishift, transform, Side};
use crate::scalar::Scalar;

fn magnitude<T: Scalar>(t: &Mat<T>, i: usize, size: usize) -> f64 {
    if size == 1 {
        abs1(t[(i, i)])
    } else {
        abs1(t[(i, i)]) + abs1(t[(i + 1, i)]).sqrt() * abs1(t[(i, i + 1)]).sqrt()
    }
}

pub(super) struct Window {
    pub(super) deflated: usize,
    pub(super) shifts: Vec<C>,
}

pub(super) fn deflate<T: Scalar>(
    h: &mut Mat<T>,
    z: Option<&mut Mat<T>>,
    ktop: usize,
    kbot: usize,
    nw: usize,
    want_t: bool,
) -> Window {
    let _s = rsprobe::scope!("deflation window");
    let n = h.rows();
    let ulp = T::EPSILON;
    let small = T::SAFE_MIN * (n as f64 / ulp);
    let jw = nw.min(kbot + 1 - ktop);
    let kwtop = kbot + 1 - jw;
    let mut spike = if kwtop == ktop {
        T::zero()
    } else {
        h[(kwtop, kwtop - 1)]
    };
    if jw == 1 {
        let d = h[(kwtop, kwtop)];
        if abs1(spike) <= small.max(ulp * abs1(d)) {
            if kwtop > ktop {
                h[(kwtop, kwtop - 1)] = T::zero();
            }
            return Window {
                deflated: 1,
                shifts: Vec::new(),
            };
        }
        return Window {
            deflated: 0,
            shifts: vec![C::new(d.real(), d.imag())],
        };
    }
    let mut t = Mat::from_fn(jw, jw, |i, j| {
        if i <= j + 1 {
            h[(kwtop + i, kwtop + j)]
        } else {
            T::zero()
        }
    });
    let mut v = Mat::<T>::identity(jw);
    let failed = {
        let _s = rsprobe::scope!("window qr");
        if jw > SCHUR_BLOCKED_MIN {
            multishift(&mut t, Some(&mut v), 0, jw, true)
        } else {
            lahqr(&mut t, Some(&mut v), 0, jw, true)
        }
    };
    let infqr = failed.err().unwrap_or(0);
    let ns = order(&mut t, &mut v, spike, infqr, ulp, small);
    if ns == 0 {
        spike = T::zero();
    }
    let mut eigenvalues = vec![C::new(0.0, 0.0); jw];
    block_eigenvalues(&t, infqr, jw, &mut eigenvalues[infqr..]);
    let _u = rsprobe::scope!("window update");
    if ns < jw || spike == T::zero() {
        if ns > 1 && spike != T::zero() {
            let mut w = Mat::from_fn(ns, 1, |c, _| v[(0, c)].conj());
            let (head, tail) = w.col_mut(0).split_at_mut(1);
            let tau = Mat::from_fn(1, 1, |_, _| larfg(&mut head[0], tail));
            w[(0, 0)] = T::one();
            for j in 0..jw {
                for i in j + 2..jw {
                    t[(i, j)] = T::zero();
                }
            }
            left_adjoint(w.as_ref(), tau.as_ref(), t.as_mut().sub(0, ns, 0, jw));
            right_product(w.as_ref(), tau.as_ref(), t.as_mut().sub(0, ns, 0, ns));
            right_product(w.as_ref(), tau.as_ref(), v.as_mut().sub(0, jw, 0, ns));
            let reflections = reduce(t.as_mut().sub(0, ns, 0, ns));
            reflections.apply_left_adjoint(t.as_mut().sub(0, ns, ns, jw - ns));
            reflections.apply_right(v.as_mut().sub(0, jw, 0, ns));
        }
        if kwtop > 0 {
            h[(kwtop, kwtop - 1)] = spike * v[(0, 0)].conj();
        }
        for j in 0..jw {
            for i in 0..(j + 2).min(jw) {
                h[(kwtop + i, kwtop + j)] = t[(i, j)];
            }
        }
        let ltop = if want_t { 0 } else { ktop };
        if ltop < kwtop {
            transform(
                h,
                [(ltop, kwtop - ltop), (kwtop, jw)],
                v.as_ref(),
                Side::Right,
            );
        }
        if want_t && kbot + 1 < n {
            transform(
                h,
                [(kwtop, jw), (kbot + 1, n - kbot - 1)],
                v.as_ref(),
                Side::AdjointLeft,
            );
        }
        if let Some(z) = z {
            let zr = z.rows();
            transform(z, [(0, zr), (kwtop, jw)], v.as_ref(), Side::Right);
        }
    }
    Window {
        deflated: jw - ns,
        shifts: eigenvalues[infqr..ns].to_vec(),
    }
}

fn order<T: Scalar>(
    t: &mut Mat<T>,
    v: &mut Mat<T>,
    spike: T,
    infqr: usize,
    ulp: f64,
    small: f64,
) -> usize {
    let _s = rsprobe::scope!("window order");
    let jw = t.rows();
    let mut ns = jw;
    let mut ilst = infqr;
    while ilst < ns {
        let size = if !T::COMPLEX && ns >= 2 && t[(ns - 1, ns - 2)] != T::zero() {
            2
        } else {
            1
        };
        let top = ns - size;
        let mut scale = if size == 2 {
            abs1(t[(ns - 1, ns - 1)])
                + abs1(t[(ns - 1, ns - 2)]).sqrt() * abs1(t[(ns - 2, ns - 1)]).sqrt()
        } else {
            abs1(t[(top, top)])
        };
        if scale == 0.0 {
            scale = abs1(spike);
        }
        let reach = (top..ns)
            .map(|c| abs1(spike) * abs1(v[(0, c)]))
            .fold(0.0, f64::max);
        if reach <= small.max(ulp * scale) {
            ns = top;
        } else {
            let at = move_up(t, v, top, ilst);
            ilst = at + size;
        }
    }
    if ns < jw {
        let mut end = ns;
        let mut sorted = false;
        while !sorted && end > infqr {
            sorted = true;
            let mut i = infqr;
            let mut last_swap = infqr;
            while i < end {
                let si = block_size(t, i, ns);
                let k = i + si;
                if k >= end {
                    break;
                }
                let sk = block_size(t, k, ns);
                if magnitude(t, i, si) >= magnitude(t, k, sk) {
                    i = k;
                } else if swap(t, v, i, si, sk) {
                    sorted = false;
                    i += sk;
                    last_swap = i;
                } else {
                    i = k;
                }
            }
            end = last_swap;
        }
    }
    ns
}
