//! The Hessenberg form `A = Q H Q^H` of a square real or complex matrix by
//! Householder reflections, `HESSENBERG_PANEL` columns at a time.
//!
//! A reflection is `I - tau v v^H` with the head of `v` one ([`larfg`]), as in
//! LAPACK, so the reflections of a panel act as `I - V T V^H` with `T` upper
//! triangular. A panel takes its columns one by one: the reflections before a
//! column are brought onto it through `Y = A V T`, which a panel builds with a
//! product of the trailing matrix by the new reflection per column, and the
//! rest of the matrix is updated once per panel by products of `Y`, `V` and
//! `T` (Quintana-Orti and van de Geijn 2006, LAPACK `xGEHRD` and `xLAHR2`).
//! [`Reflections`] keeps the panels to apply `Q` or `Q^H` to other matrices
//! (`apply_left_adjoint` to the rows of the reduced matrix, `apply_right`
//! to its columns), and [`reduce`] leaves zeros below the subdiagonal.
//!
//! [`larfg`] is LAPACK's `xLARFG`: the reflection whose conjugate transpose
//! takes `(alpha, x)` to `(beta, 0)` with `beta` real. A column whose length
//! falls below the safe minimum over the unit roundoff is rescaled first, as
//! there, and [`reciprocal`] divides without forming `|z|^2` (Smith 1962,
//! LAPACK's `xLADIV`), so neither under- nor overflows before `z` does.

use crate::constants::{
    HESSENBERG_PANEL, HESSENBERG_PRODUCT_ROWS, LARFG_RESCALES, SCAN_NS_PER_ENTRY,
};
use crate::dense::mat::{norm, product, Mat, MatMut, MatRef};
use crate::parallel::{chunks_mut, Here, ScalarRates, Work};
use crate::scalar::Scalar;

static PRODUCT_RATE: ScalarRates = ScalarRates::new(SCAN_NS_PER_ENTRY);

#[inline(always)]
pub(crate) fn larfg<T: Scalar>(alpha: &mut T, x: &mut [T]) -> T {
    let tail_sq: f64 = x.iter().map(|e| e.magnitude_sq()).sum();
    if tail_sq == 0.0 && alpha.imag() == 0.0 {
        return T::zero();
    }
    let floor = T::SAFE_MIN / T::EPSILON;
    let length = (alpha.magnitude_sq() + tail_sq).sqrt();
    let mut beta = -length.copysign(alpha.real());
    let mut rescaled = 0;
    if !(length.is_finite() && length >= floor) {
        let tail = norm(x);
        beta = -alpha.magnitude().hypot(tail).copysign(alpha.real());
        while beta.abs() < floor && rescaled < LARFG_RESCALES {
            let up = T::from_real(1.0 / floor);
            x.iter_mut().for_each(|e| *e = *e * up);
            *alpha = *alpha * up;
            beta /= floor;
            rescaled += 1;
        }
        if rescaled > 0 {
            beta = -alpha.magnitude().hypot(norm(x)).copysign(alpha.real());
        }
    }
    let tau = T::from_parts((beta - alpha.real()) / beta, -alpha.imag() / beta);
    let scale = reciprocal(*alpha - T::from_real(beta));
    x.iter_mut().for_each(|e| *e = *e * scale);
    (0..rescaled).for_each(|_| beta *= floor);
    *alpha = T::from_real(beta);
    tau
}

#[inline(always)]
pub(crate) fn reciprocal<T: Scalar>(z: T) -> T {
    let (re, im) = (z.real(), z.imag());
    if re.abs() >= im.abs() {
        let r = im / re;
        let d = re + im * r;
        T::from_parts(1.0 / d, -r / d)
    } else {
        let r = re / im;
        let d = re * r + im;
        T::from_parts(r / d, -1.0 / d)
    }
}

struct Panel<T> {
    first: usize,
    v: Mat<T>,
    t: Mat<T>,
}

pub(crate) struct Reflections<T> {
    panels: Vec<Panel<T>>,
}

impl<T: Scalar> Reflections<T> {
    pub(crate) fn apply_left_adjoint(&self, mut b: MatMut<'_, T>) {
        for p in &self.panels {
            let (rows, cols) = (b.rows() - p.first - 1, b.cols());
            let below = b.rb_mut().sub(p.first + 1, rows, 0, cols);
            left_adjoint(p.v.as_ref(), p.t.as_ref(), below);
        }
    }

    pub(crate) fn apply_right(&self, mut b: MatMut<'_, T>) {
        for p in &self.panels {
            let (rows, cols) = (b.rows(), b.cols() - p.first - 1);
            let right = b.rb_mut().sub(0, rows, p.first + 1, cols);
            right_product(p.v.as_ref(), p.t.as_ref(), right);
        }
    }
}

pub(crate) fn left_adjoint<T: Scalar>(v: MatRef<'_, T>, t: MatRef<'_, T>, mut b: MatMut<'_, T>) {
    let mut w = Mat::zeros(v.cols(), b.cols());
    product(w.as_mut(), false, (v.t(), true), (b.rb(), false), T::one());
    let mut tw = Mat::zeros(v.cols(), b.cols());
    product(
        tw.as_mut(),
        false,
        (t.t(), true),
        (w.as_ref(), false),
        T::one(),
    );
    product(
        b.rb_mut(),
        true,
        (v, false),
        (tw.as_ref(), false),
        -T::one(),
    );
}

pub(crate) fn right_product<T: Scalar>(v: MatRef<'_, T>, t: MatRef<'_, T>, mut b: MatMut<'_, T>) {
    let mut w = Mat::zeros(b.rows(), v.cols());
    product(w.as_mut(), false, (b.rb(), false), (v, false), T::one());
    let mut wt = Mat::zeros(b.rows(), v.cols());
    product(
        wt.as_mut(),
        false,
        (w.as_ref(), false),
        (t, false),
        T::one(),
    );
    product(
        b.rb_mut(),
        true,
        (wt.as_ref(), false),
        (v.t(), true),
        -T::one(),
    );
}

fn column<T: Scalar>(x: &mut [T]) -> MatMut<'_, T> {
    let n = x.len();
    MatMut::from_col_major(x, n, 1)
}

fn column_ref<T: Scalar>(x: &[T]) -> MatRef<'_, T> {
    MatRef::from_col_major(x, x.len(), 1)
}

fn times<T: Scalar>(y: &mut [T], keep: bool, a: (MatRef<'_, T>, bool), x: &[T], beta: T) {
    product(column(y), keep, a, (column_ref(x), false), beta)
}

pub(crate) fn reduce<T: Scalar>(mut a: MatMut<'_, T>) -> Reflections<T> {
    let _s = rsprobe::scope!("hessenberg");
    let n = a.rows();
    let mut panels = Vec::new();
    let mut first = 0;
    while first + 2 < n {
        let nb = HESSENBERG_PANEL.min(n - 2 - first);
        panels.push(reduce_panel(a.rb_mut(), first, nb));
        first += nb;
    }
    Reflections { panels }
}

fn reduce_panel<T: Scalar>(mut a: MatMut<'_, T>, k: usize, nb: usize) -> Panel<T> {
    let n = a.rows();
    let m = n - k - 1;
    let mut v = Mat::<T>::zeros(m, nb);
    let mut t = Mat::<T>::zeros(nb, nb);
    let mut y = Mat::<T>::zeros(n, nb);
    let mut b = vec![T::zero(); m];
    let mut u = vec![T::zero(); nb];
    let mut tu = vec![T::zero(); nb];
    for i in 0..nb {
        let c = k + i;
        (0..m).for_each(|r| b[r] = a.get(k + 1 + r, c));
        if i > 0 {
            let vrow: Vec<T> = (0..i).map(|j| v[(i - 1, j)].conj()).collect();
            let (y_below, vi) = (y.as_ref().sub(k + 1, m, 0, i), v.as_ref().sub(0, m, 0, i));
            times(&mut b, true, (y_below, false), &vrow, -T::one());
            times(&mut u[..i], false, (vi.t(), true), &b, T::one());
            times(
                &mut tu[..i],
                false,
                (t.as_ref().sub(0, i, 0, i).t(), true),
                &u[..i],
                T::one(),
            );
            times(&mut b, true, (vi, false), &tu[..i], -T::one());
        }
        let (head, tail) = b.split_at_mut(i + 1);
        let tau = larfg(&mut head[i], tail);
        for (r, &entry) in b[..=i].iter().enumerate() {
            a.set(k + 1 + r, c, entry);
        }
        for r in i + 1..m {
            a.set(k + 1 + r, c, T::zero());
        }
        v[(i, i)] = T::one();
        for r in i + 1..m {
            v[(r, i)] = b[r];
        }
        let vi_tail = v.as_ref().sub(i, m - i, i, 1);
        let mut yi = vec![T::zero(); m];
        let trailing = a.rb().sub(k + 1, m, c + 1, m - i);
        let work = Work::of((m * (m - i)) as f64, PRODUCT_RATE.of::<T>());
        chunks_mut::<Here, _>(&mut yi, HESSENBERG_PRODUCT_ROWS, work, |first, part| {
            let rows = part.len();
            let block = trailing.sub(first * HESSENBERG_PRODUCT_ROWS, rows, 0, m - i);
            product(
                column(part),
                false,
                (block, false),
                (vi_tail, false),
                T::one(),
            );
        });
        if i > 0 {
            let vi_tail_rows = v.as_ref().sub(i, m - i, 0, i);
            times(
                &mut u[..i],
                false,
                (vi_tail_rows.t(), true),
                &v.col(i)[i..],
                T::one(),
            );
            times(
                &mut yi,
                true,
                (y.as_ref().sub(k + 1, m, 0, i), false),
                &u[..i],
                -T::one(),
            );
            times(
                &mut tu[..i],
                false,
                (t.as_ref().sub(0, i, 0, i), false),
                &u[..i],
                T::one(),
            );
            for j in 0..i {
                t[(j, i)] = -tau * tu[j];
            }
        }
        t[(i, i)] = tau;
        for r in 0..m {
            y[(k + 1 + r, i)] = tau * yi[r];
        }
    }
    let mut vt = Mat::<T>::zeros(m, nb);
    product(
        vt.as_mut(),
        false,
        (v.as_ref(), false),
        (t.as_ref(), false),
        T::one(),
    );
    let top = a.rb().sub(0, k + 1, k + 1, m);
    product(
        y.as_mut().sub(0, k + 1, 0, nb),
        false,
        (top, false),
        (vt.as_ref(), false),
        T::one(),
    );
    let y_top = y.as_ref().sub(0, k + 1, 0, nb);
    product(
        a.rb_mut().sub(0, k + 1, k + 1, m),
        true,
        (y_top, false),
        (v.as_ref().t(), true),
        -T::one(),
    );
    let rest = n - k - nb;
    if rest > 0 {
        let y_below = y.as_ref().sub(k + 1, m, 0, nb);
        let v_rest = v.as_ref().sub(nb - 1, rest, 0, nb);
        let mut trailing = a.rb_mut().sub(k + 1, m, k + nb, rest);
        product(
            trailing.rb_mut(),
            true,
            (y_below, false),
            (v_rest.t(), true),
            -T::one(),
        );
    }
    if rest > 0 {
        left_adjoint(
            v.as_ref(),
            t.as_ref(),
            a.rb_mut().sub(k + 1, m, k + nb, rest),
        );
    }
    Panel { first: k, v, t }
}
