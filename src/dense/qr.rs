//! The QR factorization of a dense matrix by blocked Householder reflections,
//! held as its reflectors ([`Qr`]): `A = Q R` of an `m x k` matrix, `Q` of `r`
//! orthonormal columns ([`Qr::q_times`] is its product with a matrix) and `R` an `r x k` upper triangle
//! ([`Qr::r`]) whose diagonal is complex for a complex matrix. A reflector
//! `w` is held at the norm `sqrt(2)`, so that `I - w w^H` reflects, and a
//! factor that the scalar cannot hold is taken as two that it can, so no
//! step depends on the scale of the matrix.
//!
//! [`Qr::of`] takes all `r = min(m, k)` steps in the order of the columns,
//! applying panels of [`DENSE_LU_BLOCK`] reflectors via compact WY Level-3
//! GEMM updates. [`Qr::pivoted`] takes the column of the largest remaining norm
//! in each step (blocked `xLAQPS` panel updates) and ends once the Frobenius
//! norm of what remains is at most a [`Bound`], which is a tolerance times the
//! largest column norm of the matrix or a number of its own, or at the rounding
//! of the matrix. Its `R` is in the order of the columns of the matrix, so
//! `Q R` is the matrix up to that remainder ([`Qr::remainder`]).
//! [`Qr::least_squares`] minimizes `|A x - b|` with `Q^H b` and the triangle in
//! the order of the pivots, zero at the columns past the rank.
//!
//! The norms of the remaining columns are updated from step to step and
//! computed anew where the update has lost half of its digits (Drmac and
//! Bujanovic 2008, as in LAPACK `xGEQP3`).
//! <https://github.com/milanofthe/rslab/issues/311>

use crate::constants::{
    DENSE_LU_BLOCK, DENSE_LU_UNBLOCKED_MAX, DENSE_TRI_DIRECT_COLS, SWEEP_GROUP_SCALARS,
};
use crate::dense::mat::{norm, product, product_tiled_rows, Mat, MatMut, MatRef};
use crate::numeric::simd::{axpy, dotc};
use crate::parallel::SCAN_RATE;
use crate::scalar::Scalar;

/// The singular values that a truncation or a cross approximation drops: those at most `tol`
/// times the largest of the block (`Relative(tol)`), or at most a bound on the scale of the
/// entries (`Absolute(bound)`), the same for every block of a matrix.
#[derive(Clone, Copy, Debug)]
pub enum Bound {
    Relative(f64),
    Absolute(f64),
}

impl Bound {
    pub(crate) fn at(self, largest: f64) -> f64 {
        match self {
            Bound::Relative(tol) => tol * largest,
            Bound::Absolute(bound) => bound,
        }
    }

    pub(crate) fn halved(self) -> Self {
        match self {
            Bound::Relative(tol) => Bound::Relative(tol / 2.0),
            Bound::Absolute(bound) => Bound::Absolute(bound / 2.0),
        }
    }
}

pub(crate) struct Qr<T> {
    reduced: Mat<T>,
    reflects: Vec<bool>,
    diagonal: Vec<T>,
    order: Vec<usize>,
    remainder: f64,
    scale_exp: i32,
}

fn pow2_halves<T: Scalar>(exponent: i32) -> (T, T) {
    let half = exponent / 2;
    (
        T::from_real(2f64.powi(half)),
        T::from_real(2f64.powi(exponent - half)),
    )
}

fn rescale_exponent<T: Scalar>(size: f64) -> i32 {
    if !(size > 0.0 && size.is_finite()) {
        return 0;
    }
    let lo = T::SAFE_MIN.sqrt() / T::EPSILON;
    let hi = 1.0 / lo;
    if size < lo || size > hi {
        -(size.log2().round() as i32)
    } else {
        0
    }
}

fn scale_mat_pow2<T: Scalar>(mat: &mut Mat<T>, exponent: i32) {
    if exponent != 0 {
        let (s1, s2) = pow2_halves::<T>(exponent);
        mat.col_major_mut()
            .iter_mut()
            .for_each(|entry| *entry = *entry * s1 * s2);
    }
}

fn reflect<T: Scalar>(w: &[T], columns: &mut [T], rows: usize) {
    for column in columns.chunks_exact_mut(rows) {
        let x = &mut column[rows - w.len()..];
        axpy(w, -dotc(w, x), x);
    }
}

fn make_reflector<T: Scalar>(x: &mut [T]) -> (T, bool) {
    let length = norm(x);
    if length < T::SAFE_MIN {
        return (T::zero(), false);
    }
    let m = x[0].real().abs().max(x[0].imag().abs());
    let (phase, head_over_len) = if m > 0.0 {
        let (r, i) = (x[0].real() / m, x[0].imag() / m);
        let h = r.hypot(i);
        (T::from_parts(r / h, i / h), (m / length) * h)
    } else {
        (T::one(), 0.0)
    };
    let on_diagonal = -(phase * T::from_real(length));
    x[0] = x[0] - on_diagonal;
    let inv_sqrt_len = 1.0 / length.sqrt();
    let s1 = T::from_real(inv_sqrt_len);
    let s2 = T::from_real(inv_sqrt_len / (1.0 + head_over_len).sqrt());
    x.iter_mut().for_each(|entry| *entry = *entry * s1 * s2);
    (on_diagonal, true)
}

fn swap_cols<T: Scalar>(a: &mut Mat<T>, i: usize, j: usize) {
    if i != j {
        let (x, y) = a.two_cols_mut(i.min(j), i.max(j));
        x.swap_with_slice(y);
    }
}

pub(crate) fn build_wy_t<T: Scalar>(v: &Mat<T>, taus: &[T]) -> Mat<T> {
    let nb = taus.len();
    let mut t = Mat::<T>::zeros(nb, nb);
    let mut u = vec![T::zero(); nb];
    for p in 0..nb {
        let tau = taus[p];
        if tau == T::zero() {
            continue;
        }
        t[(p, p)] = tau;
        if p > 0 {
            for (q, uq) in u[..p].iter_mut().enumerate() {
                *uq = dotc(&v.col(q)[p..], &v.col(p)[p..]);
            }
            for i in 0..p {
                let mut sum = T::zero();
                for (q, &uq) in u[..p].iter().enumerate().skip(i) {
                    sum = sum + t[(i, q)] * uq;
                }
                t[(i, p)] = -(tau * sum);
            }
        }
    }
    t
}

fn build_wy_panel<T: Scalar>(
    reduced: &Mat<T>,
    reflects: &[bool],
    j0: usize,
    nb: usize,
) -> (Mat<T>, Mat<T>) {
    let mr = reduced.rows() - j0;
    let mut w = Mat::<T>::zeros(mr, nb);
    let mut taus = vec![T::zero(); nb];
    for p in 0..nb {
        if reflects[j0 + p] {
            w.col_mut(p)[p..].copy_from_slice(&reduced.col(j0 + p)[j0 + p..]);
            taus[p] = T::one();
        }
    }
    let t = build_wy_t(&w, &taus);
    (w, t)
}

pub(crate) fn apply_wy<T: Scalar>(
    w: MatRef<'_, T>,
    t: MatRef<'_, T>,
    conj_t: bool,
    mut b: MatMut<'_, T>,
) {
    let (nb, nc) = (w.cols(), b.cols());
    if nb == 0 || nc == 0 {
        return;
    }
    let mut z = Mat::<T>::zeros(nb, nc);
    product(z.as_mut(), false, (w.t(), true), (b.rb(), false), T::one());
    let mut y = Mat::<T>::zeros(nb, nc);
    let t_op = if conj_t { (t.t(), true) } else { (t, false) };
    product(y.as_mut(), false, t_op, (z.as_ref(), false), T::one());
    product_tiled_rows(b.rb_mut(), true, (w, false), (y.as_ref(), false), -T::one());
}

pub(crate) fn subtract_prev_projection<T: Scalar>(
    basis: &Mat<T>,
    target: &mut Mat<T>,
    p: usize,
    row_start: usize,
) {
    let bp = &basis.col(p)[p..];
    for q in 0..p {
        let uq = dotc(&basis.col(q)[p..], bp);
        if uq != T::zero() {
            let (tq, tp) = target.two_cols_mut(q, p);
            axpy(&tq[row_start..], -uq, &mut tp[row_start..]);
        }
    }
}

fn reflect_column<T: Scalar>(
    reduced: &mut Mat<T>,
    reflects: &mut Vec<bool>,
    diagonal: &mut Vec<T>,
    j: usize,
    trail_cols: usize,
) {
    let m = reduced.rows();
    let (on_diagonal, active) = make_reflector(&mut reduced.col_mut(j)[j..]);
    reflects.push(active);
    diagonal.push(on_diagonal);
    if active && trail_cols > 0 {
        let (left, right) = reduced.col_major_mut().split_at_mut((j + 1) * m);
        reflect(&left[j * m + j..], &mut right[..trail_cols * m], m);
    }
}

fn downdate_norm<T: Scalar>(pivot_val: T, partial: &mut f64, reference: f64) -> bool {
    if *partial == 0.0 {
        return false;
    }
    let share = (pivot_val.magnitude() / *partial).min(1.0);
    let remaining = (1.0 - share) * (1.0 + share);
    let kept = *partial / reference;
    if remaining * kept * kept <= T::EPSILON.sqrt() {
        true
    } else {
        *partial *= remaining.sqrt();
        false
    }
}

impl<T: Scalar> Qr<T> {
    pub(crate) fn of(a: Mat<T>) -> Self {
        let _s = rsprobe::scope!(DEBUG, "dense_qr");
        Self::reduce_unpivoted(a)
    }

    pub(crate) fn pivoted(a: Mat<T>, bound: Bound) -> Self {
        let _s = rsprobe::scope!(DEBUG, "dense_qr_pivoted");
        Self::reduce_pivoted(a, bound)
    }

    fn reduce_unpivoted(mut reduced: Mat<T>) -> Self {
        let (m, k) = (reduced.rows(), reduced.cols());
        let scale_exp = rescale_exponent::<T>(norm(reduced.col_major()));
        scale_mat_pow2(&mut reduced, scale_exp);
        let steps = m.min(k);
        let order: Vec<usize> = (0..k).collect();
        let mut reflects = Vec::with_capacity(steps);
        let mut diagonal = Vec::with_capacity(steps);
        if k <= DENSE_LU_UNBLOCKED_MAX || m <= DENSE_LU_BLOCK {
            for j in 0..steps {
                reflect_column(&mut reduced, &mut reflects, &mut diagonal, j, k - j - 1);
            }
            return Qr {
                reduced,
                reflects,
                diagonal,
                order,
                remainder: 0.0,
                scale_exp,
            };
        }
        let mut j0 = 0;
        while j0 < steps {
            let nb = DENSE_LU_BLOCK.min(steps - j0);
            for p in 0..nb {
                reflect_column(
                    &mut reduced,
                    &mut reflects,
                    &mut diagonal,
                    j0 + p,
                    nb - p - 1,
                );
            }
            let trail_start = j0 + nb;
            if trail_start < k {
                let trail_cols = k - trail_start;
                if nb == 1 || trail_cols < DENSE_TRI_DIRECT_COLS {
                    for j in j0..trail_start {
                        if reflects[j] {
                            let (left, right) =
                                reduced.col_major_mut().split_at_mut(trail_start * m);
                            reflect(&left[j * m + j..(j + 1) * m], right, m);
                        }
                    }
                } else {
                    let (w, t) = build_wy_panel(&reduced, &reflects, j0, nb);
                    apply_wy(
                        w.as_ref(),
                        t.as_ref(),
                        true,
                        reduced.as_mut().sub(j0, m - j0, trail_start, trail_cols),
                    );
                }
            }
            j0 += nb;
        }
        Qr {
            reduced,
            reflects,
            diagonal,
            order,
            remainder: 0.0,
            scale_exp,
        }
    }

    fn reduce_pivoted(mut reduced: Mat<T>, bound: Bound) -> Self {
        let (m, k) = (reduced.rows(), reduced.cols());
        let steps = m.min(k);
        let mut order: Vec<usize> = (0..k).collect();
        let mut partial: Vec<f64> = (0..k).map(|c| norm(reduced.col(c))).collect();
        let largest = partial.iter().copied().fold(0.0, f64::max);
        let scale_exp = rescale_exponent::<T>(largest);
        if scale_exp != 0 {
            scale_mat_pow2(&mut reduced, scale_exp);
            let factor = 2f64.powi(scale_exp);
            partial.iter_mut().for_each(|p| *p *= factor);
        }
        let scaled_largest = largest * 2f64.powi(scale_exp);
        let scaled_bound = match bound {
            Bound::Relative(tol) => Bound::Relative(tol),
            Bound::Absolute(limit) => Bound::Absolute(limit * 2f64.powi(scale_exp)),
        };
        let floor = scaled_bound
            .at(scaled_largest)
            .max(T::EPSILON * norm(&partial));
        let mut reference = partial.clone();
        let mut reflects = Vec::with_capacity(steps);
        let mut diagonal = Vec::with_capacity(steps);

        if k <= DENSE_LU_UNBLOCKED_MAX || m <= DENSE_LU_UNBLOCKED_MAX {
            for j in 0..steps {
                if norm(&partial[j..]) <= floor {
                    break;
                }
                let pivot = (j..k).fold(j, |p, c| if partial[c] > partial[p] { c } else { p });
                swap_cols(&mut reduced, j, pivot);
                order.swap(j, pivot);
                partial.swap(j, pivot);
                reference.swap(j, pivot);
                reflect_column(&mut reduced, &mut reflects, &mut diagonal, j, k - j - 1);
                for c in j + 1..k {
                    if downdate_norm(reduced[(j, c)], &mut partial[c], reference[c]) {
                        partial[c] = norm(&reduced.col(c)[j + 1..]);
                        reference[c] = partial[c];
                    }
                }
            }
        } else {
            let mut j0 = 0;
            let mut recompute = Vec::new();
            while j0 < steps {
                let mr = m - j0;
                let nc = k - j0;
                let nb = DENSE_LU_BLOCK.min(steps - j0);
                let mut w = Mat::<T>::zeros(mr, nb);
                let mut f = Mat::<T>::zeros(nc, nb);
                let mut actual = 0;
                let mut done = false;
                recompute.clear();

                for p in 0..nb {
                    let j = j0 + p;
                    if norm(&partial[j..]) <= floor {
                        done = true;
                        break;
                    }
                    let pivot = (j..k).fold(j, |b, c| if partial[c] > partial[b] { c } else { b });
                    swap_cols(&mut reduced, j, pivot);
                    order.swap(j, pivot);
                    partial.swap(j, pivot);
                    reference.swap(j, pivot);
                    if pivot != j && p > 0 {
                        let piv_row = pivot - j0;
                        for q in 0..p {
                            let a = f[(p, q)];
                            let b = f[(piv_row, q)];
                            f[(p, q)] = b;
                            f[(piv_row, q)] = a;
                        }
                    }
                    if p > 0 {
                        let col_j = &mut reduced.col_mut(j)[j..];
                        for q in 0..p {
                            let weight = -f[(p, q)].conj();
                            if weight != T::zero() {
                                axpy(&w.col(q)[p..], weight, col_j);
                            }
                        }
                    }
                    let (on_diagonal, active) = make_reflector(&mut reduced.col_mut(j)[j..]);
                    reflects.push(active);
                    diagonal.push(on_diagonal);
                    if active {
                        w.col_mut(p)[p..].copy_from_slice(&reduced.col(j)[j..]);
                        let wp = &w.col(p)[p..];
                        let f_col = &mut f.col_mut(p)[p + 1..];
                        let rem_cols = k - (j + 1);
                        if rem_cols > 1 && (m - j).saturating_mul(k - j) >= SWEEP_GROUP_SCALARS {
                            let work = rspool::Work::of(
                                ((m - j) as f64) * (rem_cols as f64),
                                SCAN_RATE.of::<T>(),
                            );
                            let reduced_ref = &reduced;
                            rspool::chunks_mut(f_col, 1, work, |first, part| {
                                for (offset, slot) in part.iter_mut().enumerate() {
                                    *slot = dotc(&reduced_ref.col(j + 1 + first + offset)[j..], wp);
                                }
                            });
                        } else {
                            for (offset, slot) in f_col.iter_mut().enumerate() {
                                *slot = dotc(&reduced.col(j + 1 + offset)[j..], wp);
                            }
                        }
                        if p > 0 {
                            subtract_prev_projection(&w, &mut f, p, p + 1);
                        }
                    }
                    for c in j + 1..k {
                        let row_c = c - j0;
                        let mut delta = T::zero();
                        for q in 0..=p {
                            delta = delta + w[(p, q)] * f[(row_c, q)].conj();
                        }
                        reduced[(j, c)] = reduced[(j, c)] - delta;
                        if downdate_norm(reduced[(j, c)], &mut partial[c], reference[c]) {
                            recompute.push(c);
                        }
                    }
                    actual = p + 1;
                    if !recompute.is_empty() {
                        break;
                    }
                }

                if actual > 0 && j0 + actual < m && j0 + actual < k {
                    let w_below = w.as_ref().sub(actual, mr - actual, 0, actual);
                    let f_trail = f.as_ref().sub(actual, nc - actual, 0, actual);
                    let trail =
                        reduced
                            .as_mut()
                            .sub(j0 + actual, mr - actual, j0 + actual, nc - actual);
                    product_tiled_rows(
                        trail,
                        true,
                        (w_below, false),
                        (f_trail.t(), true),
                        -T::one(),
                    );
                }
                for &c in &recompute {
                    partial[c] = norm(&reduced.col(c)[j0 + actual..]);
                    reference[c] = partial[c];
                }
                j0 += actual;
                if done || actual == 0 {
                    break;
                }
            }
        }

        let rank = reflects.len();
        let remainder = norm(
            &(rank..k)
                .map(|c| norm(&reduced.col(c)[rank..]))
                .collect::<Vec<f64>>(),
        ) * 2f64.powi(-scale_exp);
        Qr {
            reduced,
            reflects,
            diagonal,
            order,
            remainder,
            scale_exp,
        }
    }

    pub(crate) fn rank(&self) -> usize {
        self.reflects.len()
    }

    pub(crate) fn remainder(&self) -> f64 {
        self.remainder
    }

    pub(crate) fn r(&self) -> Mat<T> {
        let mut upper = Mat::zeros(self.rank(), self.reduced.cols());
        for (c, &column) in self.order.iter().enumerate() {
            for i in 0..self.rank().min(c + 1) {
                upper[(i, column)] = if i == c {
                    self.diagonal[i]
                } else {
                    self.reduced[(i, c)]
                };
            }
        }
        scale_mat_pow2(&mut upper, -self.scale_exp);
        upper
    }
}

fn apply_householder_reflectors<T: Scalar>(
    reduced: &Mat<T>,
    reflects: &[bool],
    x: &mut Mat<T>,
    forward: bool,
) {
    let (m, nc, rank) = (x.rows(), x.cols(), reflects.len());
    if rank == 0 || nc == 0 {
        return;
    }
    if nc < DENSE_TRI_DIRECT_COLS || rank <= DENSE_LU_BLOCK || m <= DENSE_LU_UNBLOCKED_MAX {
        if forward {
            for j in (0..rank).filter(|&j| reflects[j]) {
                reflect(&reduced.col(j)[j..], x.col_major_mut(), m);
            }
        } else {
            for j in (0..rank).rev().filter(|&j| reflects[j]) {
                reflect(&reduced.col(j)[j..], x.col_major_mut(), m);
            }
        }
        return;
    }
    if forward {
        let mut j0 = 0;
        while j0 < rank {
            let nb = DENSE_LU_BLOCK.min(rank - j0);
            let (w, t) = build_wy_panel(reduced, reflects, j0, nb);
            apply_wy(
                w.as_ref(),
                t.as_ref(),
                true,
                x.as_mut().sub(j0, m - j0, 0, nc),
            );
            j0 += nb;
        }
    } else {
        let mut j1 = rank;
        while j1 > 0 {
            let j0 = j1.saturating_sub(DENSE_LU_BLOCK);
            let nb = j1 - j0;
            let (w, t) = build_wy_panel(reduced, reflects, j0, nb);
            apply_wy(
                w.as_ref(),
                t.as_ref(),
                false,
                x.as_mut().sub(j0, m - j0, 0, nc),
            );
            j1 = j0;
        }
    }
}

impl<T: Scalar> Qr<T> {
    pub(crate) fn apply_reflectors(&self, x: &mut Mat<T>, forward: bool) {
        apply_householder_reflectors(&self.reduced, &self.reflects, x, forward);
    }

    pub(crate) fn least_squares(&self, b: MatRef<'_, T>) -> Mat<T> {
        let _s = rsprobe::scope!(DEBUG, "dense_qr_solve");
        let (m, k, rank) = (self.reduced.rows(), self.reduced.cols(), self.rank());
        assert_eq!(b.rows(), m, "a row for each row of the matrix");
        let mut z = b.to_mat();
        self.apply_reflectors(&mut z, true);
        let mut x = Mat::zeros(k, b.cols());
        for c in 0..b.cols() {
            for i in (0..rank).rev() {
                let rest =
                    (i + 1..rank).fold(z[(i, c)], |sum, l| sum - self.reduced[(i, l)] * z[(l, c)]);
                z[(i, c)] = rest / self.diagonal[i];
                x[(self.order[i], c)] = z[(i, c)];
            }
        }
        scale_mat_pow2(&mut x, self.scale_exp);
        x
    }

    pub(crate) fn q_times(&self, x: MatRef<'_, T>) -> Mat<T> {
        assert_eq!(x.rows(), self.rank(), "a row for each column of Q");
        let m = self.reduced.rows();
        let mut product_mat = Mat::from_fn(m, x.cols(), |i, c| {
            if i < x.rows() {
                x.get(i, c)
            } else {
                T::zero()
            }
        });
        self.apply_reflectors(&mut product_mat, false);
        product_mat
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::dense::tests::{random, Sample};
    use crate::parallel::FreeTestPool;
    use crate::rng::Rng;
    use num_complex::Complex;

    fn check_qr_thread_determinism<T: Sample>() {
        let mut rng = Rng::new(29);
        let (m, k) = (1600, 96);
        let a: Mat<T> = random(m, k, &mut rng);
        let rhs: Mat<T> = random(k, 8, &mut rng);

        let run_unpivoted = |threads: usize| -> (Mat<T>, Mat<T>, usize) {
            let pool = Arc::new(FreeTestPool::new(threads));
            let (r, qx) = rspool::install(pool.clone(), || {
                let qr = Qr::of(a.clone());
                let r = qr.r();
                let qx = qr.q_times(rhs.as_ref());
                (r, qx)
            });
            (r, qx, pool.widest())
        };

        let (r1, qx1, _) = run_unpivoted(1);
        for threads in [2, 4, 7] {
            let (r, qx, widest) = run_unpivoted(threads);
            assert_eq!(r, r1, "Qr::of R mismatch on {threads} threads");
            assert_eq!(qx, qx1, "Qr::of Q*X mismatch on {threads} threads");
            if threads == 4 {
                assert!(
                    widest > 1,
                    "expected parallel dispatch in Qr::of on 4 threads"
                );
            }
        }

        let bound = Bound::Relative(1e-6);
        let run_pivoted = |threads: usize| -> (usize, u64, Mat<T>, Mat<T>, usize) {
            let pool = Arc::new(FreeTestPool::new(threads));
            let (rank, rem, r, qx) = rspool::install(pool.clone(), || {
                let qr = Qr::pivoted(a.clone(), bound);
                let r = qr.r();
                let qx = qr.q_times(rhs.as_ref().sub(0, qr.rank(), 0, rhs.cols()));
                (qr.rank(), qr.remainder().to_bits(), r, qx)
            });
            (rank, rem, r, qx, pool.widest())
        };

        let (rank1, rem1, pr1, pqx1, _) = run_pivoted(1);
        assert!(rank1 > 0);
        for threads in [2, 4, 7] {
            let (rank, rem, pr, pqx, widest) = run_pivoted(threads);
            assert_eq!(
                rank, rank1,
                "Qr::pivoted rank mismatch on {threads} threads"
            );
            assert_eq!(
                rem, rem1,
                "Qr::pivoted remainder mismatch on {threads} threads"
            );
            assert_eq!(pr, pr1, "Qr::pivoted R mismatch on {threads} threads");
            assert_eq!(pqx, pqx1, "Qr::pivoted Q*X mismatch on {threads} threads");
            if threads == 4 {
                assert!(
                    widest > 1,
                    "expected parallel dispatch in Qr::pivoted on 4 threads"
                );
            }
        }
    }

    #[test]
    fn qr_of_and_pivoted_are_bit_identical_across_threads() {
        check_qr_thread_determinism::<f64>();
        check_qr_thread_determinism::<Complex<f64>>();
    }
}
