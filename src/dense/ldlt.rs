//! Dense complex-symmetric LDL^T factorization with Bunch-Kaufman 1x1 and 2x2
//! pivoting (`P^T A P = L D L^T`, without conjugation).
//!
//! Used by the symmetric hierarchical factorization ([`crate::hmatrix::HLdlt`])
//! for diagonal leaf blocks, including indefinite saddle-point leaves with zero
//! diagonals.
//! <https://github.com/milanofthe/rslab/issues/452>

use super::lu::{exchange_rows, lower_tri, upper_tri};
use crate::constants::{DENSE_LU_BLOCK, DENSE_LU_UNBLOCKED_MAX, DENSE_TRI_DIRECT_COLS};
use crate::dense::mat::{Mat, MatMut, MatRef};
use crate::numeric::ldlt::bk_alpha;
use crate::scalar::Scalar;

#[derive(Clone, Debug)]
pub(crate) struct Ldlt<T> {
    l: Mat<T>,
    d_diag: Vec<T>,
    d_sub: Vec<T>,
    two_by_two: Vec<bool>,
    swaps: Vec<(usize, usize)>,
}

fn swap_sym_lower<T: Scalar>(a: &mut Mat<T>, p: usize, q: usize) {
    debug_assert!(p < q && q < a.rows());
    let n = a.rows();
    for j in 0..p {
        let vp = a[(p, j)];
        let vq = a[(q, j)];
        a[(p, j)] = vq;
        a[(q, j)] = vp;
    }
    let dpp = a[(p, p)];
    let dqq = a[(q, q)];
    a[(p, p)] = dqq;
    a[(q, q)] = dpp;
    for i in (p + 1)..q {
        let v1 = a[(i, p)];
        let v2 = a[(q, i)];
        a[(i, p)] = v2;
        a[(q, i)] = v1;
    }
    for i in (q + 1)..n {
        let v1 = a[(i, p)];
        let v2 = a[(i, q)];
        a[(i, p)] = v2;
        a[(i, q)] = v1;
    }
}

fn eliminate_one_by_one<T: Scalar>(
    a: &mut Mat<T>,
    k: usize,
    d: T,
    col1: &mut [T],
    d_diag: &mut [T],
) {
    let n = a.rows();
    d_diag[k] = d;
    for i in (k + 1)..n {
        let aik = a[(i, k)];
        col1[i] = aik;
        a[(i, k)] = aik / d;
    }
    for j in (k + 1)..n {
        let ajk = col1[j];
        for i in j..n {
            let lik = a[(i, k)];
            a[(i, j)] = a[(i, j)] - lik * ajk;
        }
    }
}

fn apply_swaps<T: Scalar>(x: &mut MatMut<'_, T>, swaps: &[(usize, usize)], reverse: bool) {
    if swaps.is_empty() {
        return;
    }
    if x.col_mut(0).is_some() {
        for c in 0..x.cols() {
            if let Some(col) = x.col_mut(c) {
                if reverse {
                    for &(i, j) in swaps.iter().rev() {
                        col.swap(i, j);
                    }
                } else {
                    for &(i, j) in swaps {
                        col.swap(i, j);
                    }
                }
            }
        }
    } else if reverse {
        for &(i, j) in swaps.iter().rev() {
            exchange_rows(x, i, j);
        }
    } else {
        for &(i, j) in swaps {
            exchange_rows(x, i, j);
        }
    }
}

fn raise_scalar<T: Scalar>(v: T, floor: f64) -> T {
    let mag = v.magnitude();
    if mag > 0.0 {
        v * T::from_real(floor / mag)
    } else {
        T::from_real(floor)
    }
}

#[derive(Clone, Copy)]
enum DiagOp<T> {
    OneMul { k: usize, inv: T },
    OneDiv { k: usize },
    TwoMul { k: usize, i11: T, i21: T, i22: T },
    TwoDiv { k: usize },
}

fn fill_inv_diag<T: Scalar>(d_diag: &[T], out: &mut [T]) -> bool {
    for (dst, &d) in out.iter_mut().zip(d_diag) {
        let inv = d.recip();
        if !inv.is_finite() || inv.magnitude() < T::SAFE_MIN {
            return false;
        }
        *dst = inv;
    }
    true
}

fn invert_two_by_two<T: Scalar>(d11: T, d21: T, d22: T) -> Option<(T, T, T)> {
    let (i11, i21, i22) = if d21 != T::zero() {
        let inv_d21 = d21.recip();
        if !inv_d21.is_finite() {
            return None;
        }
        let a = d11 * inv_d21;
        let b = d22 * inv_d21;
        let t = a * b - T::one();
        let s = (d21 * t).recip();
        (b * s, -s, a * s)
    } else {
        (d11.recip(), T::zero(), d22.recip())
    };
    let ok =
        |src: T, inv: T| inv.is_finite() && (src == T::zero() || inv.magnitude() >= T::SAFE_MIN);
    if ok(d22, i11) && ok(d21, i21) && ok(d11, i22) {
        Some((i11, i21, i22))
    } else {
        None
    }
}

fn apply_inv_diag<T: Scalar>(inv: &[T], mut x: MatMut<'_, T>) {
    let cols = x.cols();
    for c in 0..cols {
        if let Some(col) = x.col_mut(c) {
            for (v, &d_inv) in col.iter_mut().zip(inv) {
                *v = *v * d_inv;
            }
        } else {
            for (k, &d_inv) in inv.iter().enumerate() {
                let v = x.get(k, c);
                x.set(k, c, v * d_inv);
            }
        }
    }
}

impl<T: Scalar> Ldlt<T> {
    fn reduced(mut a: Mat<T>, floor: f64, raise: bool) -> Option<(Self, usize)> {
        assert_eq!(a.rows(), a.cols(), "the LDL^T of a square matrix");
        let n = a.rows();
        let alpha = bk_alpha();
        let mut d_diag = vec![T::zero(); n];
        let mut d_sub = vec![T::zero(); n];
        let mut two_by_two = vec![false; n];
        let mut swaps = Vec::new();
        let mut raised = 0usize;
        let mut col1 = vec![T::zero(); n];
        let mut col2 = vec![T::zero(); n];

        let mut k = 0;
        while k < n {
            let akk = a[(k, k)];
            if !akk.is_finite() {
                return None;
            }
            let omega1 = akk.magnitude();

            let mut r = k;
            let mut lambda = 0.0_f64;
            for i in (k + 1)..n {
                let v = a[(i, k)];
                if !v.is_finite() {
                    return None;
                }
                let mag = v.magnitude();
                if mag > lambda {
                    lambda = mag;
                    r = i;
                }
            }

            if omega1.max(lambda) <= floor {
                if !raise || floor == 0.0 {
                    return None;
                }
                let d = raise_scalar(akk, floor);
                raised += 1;
                eliminate_one_by_one(&mut a, k, d, &mut col1, &mut d_diag);
                k += 1;
                continue;
            }

            let step = if k + 1 == n || omega1 >= alpha * lambda {
                1
            } else {
                let mut sigma = 0.0_f64;
                for j in k..r {
                    let v = a[(r, j)];
                    if !v.is_finite() {
                        return None;
                    }
                    let mag = v.magnitude();
                    if mag > sigma {
                        sigma = mag;
                    }
                }
                for i in (r + 1)..n {
                    let v = a[(i, r)];
                    if !v.is_finite() {
                        return None;
                    }
                    let mag = v.magnitude();
                    if mag > sigma {
                        sigma = mag;
                    }
                }

                let arr = a[(r, r)];
                if !arr.is_finite() {
                    return None;
                }
                if omega1 * sigma >= alpha * lambda * lambda {
                    1
                } else if arr.magnitude() >= alpha * sigma {
                    swap_sym_lower(&mut a, k, r);
                    swaps.push((k, r));
                    1
                } else {
                    if r != k + 1 {
                        swap_sym_lower(&mut a, k + 1, r);
                        swaps.push((k + 1, r));
                    }
                    2
                }
            };

            if step == 1 {
                let mut d = a[(k, k)];
                if !d.is_finite() {
                    return None;
                }
                if d.magnitude() <= floor {
                    if !raise || floor == 0.0 {
                        return None;
                    }
                    d = raise_scalar(d, floor);
                    raised += 1;
                }
                eliminate_one_by_one(&mut a, k, d, &mut col1, &mut d_diag);
                k += 1;
            } else {
                let mut d11 = a[(k, k)];
                let d21 = a[(k + 1, k)];
                let mut d22 = a[(k + 1, k + 1)];
                let mut det = d11 * d22 - d21 * d21;
                if !det.is_finite() {
                    return None;
                }
                let scale = d11.magnitude().max(d22.magnitude()).max(d21.magnitude());
                if det.magnitude() <= floor * scale {
                    if !raise || floor == 0.0 {
                        return None;
                    }
                    d11 = raise_scalar(d11, floor);
                    d22 = raise_scalar(d22, floor);
                    det = d11 * d22 - d21 * d21;
                    raised += 2;
                    if !det.is_finite() || det.magnitude() == 0.0 {
                        return None;
                    }
                }
                d_diag[k] = d11;
                d_sub[k] = d21;
                d_diag[k + 1] = d22;
                two_by_two[k] = true;
                a[(k + 1, k)] = T::zero();

                for i in (k + 2)..n {
                    let a1 = a[(i, k)];
                    let a2 = a[(i, k + 1)];
                    col1[i] = a1;
                    col2[i] = a2;
                    a[(i, k)] = (d22 * a1 - d21 * a2) / det;
                    a[(i, k + 1)] = (d11 * a2 - d21 * a1) / det;
                }
                for j in (k + 2)..n {
                    let a1j = col1[j];
                    let a2j = col2[j];
                    for i in j..n {
                        let l1i = a[(i, k)];
                        let l2i = a[(i, k + 1)];
                        a[(i, j)] = a[(i, j)] - (l1i * a1j + l2i * a2j);
                    }
                }
                k += 2;
            }
        }

        Some((
            Ldlt {
                l: a,
                d_diag,
                d_sub,
                two_by_two,
                swaps,
            },
            raised,
        ))
    }

    #[cfg(test)]
    pub(crate) fn factor(a: Mat<T>, floor: f64) -> Option<Self> {
        Self::reduced(a, floor, false).map(|(f, _)| f)
    }

    pub(crate) fn factor_raising(a: Mat<T>, floor: f64) -> Option<(Self, usize)> {
        Self::reduced(a, floor, true)
    }

    pub(crate) fn n(&self) -> usize {
        self.d_diag.len()
    }

    pub(crate) fn stored(&self) -> usize {
        let n = self.n();
        n * (n + 1) / 2
    }

    pub(crate) fn forward(&self, mut x: MatMut<'_, T>) {
        let n = self.n();
        let cols = x.cols();
        if n == 0 || cols == 0 {
            return;
        }
        apply_swaps(&mut x, &self.swaps, false);
        if n > DENSE_LU_BLOCK && cols > DENSE_TRI_DIRECT_COLS {
            lower_tri(self.l.as_ref(), true, x);
            return;
        }
        for c in 0..cols {
            if let Some(col) = x.col_mut(c) {
                for k in 0..n {
                    let xk = col[k];
                    let l_col = &self.l.col(k)[k + 1..];
                    for (dst, &lv) in col[k + 1..].iter_mut().zip(l_col) {
                        *dst = *dst - lv * xk;
                    }
                }
            } else {
                for k in 0..n {
                    let xk = x.get(k, c);
                    for i in (k + 1)..n {
                        let cur = x.get(i, c);
                        x.set(i, c, cur - self.l[(i, k)] * xk);
                    }
                }
            }
        }
    }

    fn visit_pivots(&self, mut step: impl FnMut(usize, T, Option<(T, T)>)) {
        let n = self.n();
        let mut k = 0;
        while k < n {
            if self.two_by_two[k] {
                step(k, self.d_diag[k], Some((self.d_sub[k], self.d_diag[k + 1])));
                k += 2;
            } else {
                step(k, self.d_diag[k], None);
                k += 1;
            }
        }
    }

    fn fill_diag_ops(&self, buf: &mut [DiagOp<T>]) -> usize {
        let mut len = 0;
        self.visit_pivots(|k, d11, pair| {
            buf[len] = match pair {
                Some((d21, d22)) => match invert_two_by_two(d11, d21, d22) {
                    Some((i11, i21, i22)) => DiagOp::TwoMul { k, i11, i21, i22 },
                    None => DiagOp::TwoDiv { k },
                },
                None => {
                    let inv = d11.recip();
                    if inv.is_finite() && inv.magnitude() >= T::SAFE_MIN {
                        DiagOp::OneMul { k, inv }
                    } else {
                        DiagOp::OneDiv { k }
                    }
                }
            };
            len += 1;
        });
        len
    }

    fn apply_diag_ops(&self, ops: &[DiagOp<T>], mut x: MatMut<'_, T>) {
        let cols = x.cols();
        for c in 0..cols {
            if let Some(col) = x.col_mut(c) {
                for &op in ops {
                    match op {
                        DiagOp::OneMul { k, inv } => col[k] = col[k] * inv,
                        DiagOp::OneDiv { k } => col[k] = col[k] / self.d_diag[k],
                        DiagOp::TwoMul { k, i11, i21, i22 } => {
                            let x1 = col[k];
                            let x2 = col[k + 1];
                            col[k] = i11 * x1 + i21 * x2;
                            col[k + 1] = i21 * x1 + i22 * x2;
                        }
                        DiagOp::TwoDiv { k } => {
                            let (d11, d21, d22) =
                                (self.d_diag[k], self.d_sub[k], self.d_diag[k + 1]);
                            let det = d11 * d22 - d21 * d21;
                            let x1 = col[k];
                            let x2 = col[k + 1];
                            col[k] = (d22 * x1 - d21 * x2) / det;
                            col[k + 1] = (d11 * x2 - d21 * x1) / det;
                        }
                    }
                }
            } else {
                for &op in ops {
                    match op {
                        DiagOp::OneMul { k, inv } => {
                            let v = x.get(k, c);
                            x.set(k, c, v * inv);
                        }
                        DiagOp::OneDiv { k } => {
                            let v = x.get(k, c);
                            x.set(k, c, v / self.d_diag[k]);
                        }
                        DiagOp::TwoMul { k, i11, i21, i22 } => {
                            let x1 = x.get(k, c);
                            let x2 = x.get(k + 1, c);
                            x.set(k, c, i11 * x1 + i21 * x2);
                            x.set(k + 1, c, i21 * x1 + i22 * x2);
                        }
                        DiagOp::TwoDiv { k } => {
                            let (d11, d21, d22) =
                                (self.d_diag[k], self.d_sub[k], self.d_diag[k + 1]);
                            let det = d11 * d22 - d21 * d21;
                            let x1 = x.get(k, c);
                            let x2 = x.get(k + 1, c);
                            x.set(k, c, (d22 * x1 - d21 * x2) / det);
                            x.set(k + 1, c, (d11 * x2 - d21 * x1) / det);
                        }
                    }
                }
            }
        }
    }

    pub(crate) fn diagonal(&self, mut x: MatMut<'_, T>) {
        let n = self.n();
        let cols = x.cols();
        if n == 0 || cols == 0 {
            return;
        }
        if cols == 1 {
            if let Some(col) = x.col_mut(0) {
                self.visit_pivots(|k, d11, pair| match pair {
                    Some((d21, d22)) => {
                        let det = d11 * d22 - d21 * d21;
                        let x1 = col[k];
                        let x2 = col[k + 1];
                        col[k] = (d22 * x1 - d21 * x2) / det;
                        col[k + 1] = (d11 * x2 - d21 * x1) / det;
                    }
                    None => {
                        col[k] = col[k] / d11;
                    }
                });
            } else {
                self.visit_pivots(|k, d11, pair| match pair {
                    Some((d21, d22)) => {
                        let det = d11 * d22 - d21 * d21;
                        let x1 = x.get(k, 0);
                        let x2 = x.get(k + 1, 0);
                        x.set(k, 0, (d22 * x1 - d21 * x2) / det);
                        x.set(k + 1, 0, (d11 * x2 - d21 * x1) / det);
                    }
                    None => {
                        let v = x.get(k, 0);
                        x.set(k, 0, v / d11);
                    }
                });
            }
            return;
        }
        if !self.two_by_two.iter().any(|&t| t) {
            if n <= DENSE_LU_UNBLOCKED_MAX {
                let mut inv = [T::zero(); DENSE_LU_UNBLOCKED_MAX];
                if fill_inv_diag(&self.d_diag, &mut inv[..n]) {
                    apply_inv_diag(&inv[..n], x);
                    return;
                }
            } else {
                let mut inv = vec![T::zero(); n];
                if fill_inv_diag(&self.d_diag, &mut inv) {
                    apply_inv_diag(&inv, x);
                    return;
                }
            }
        }
        if n <= DENSE_LU_UNBLOCKED_MAX {
            let mut ops = [DiagOp::OneDiv { k: 0 }; DENSE_LU_UNBLOCKED_MAX];
            let len = self.fill_diag_ops(&mut ops);
            self.apply_diag_ops(&ops[..len], x);
        } else {
            let mut ops = vec![DiagOp::OneDiv { k: 0 }; n];
            let len = self.fill_diag_ops(&mut ops);
            self.apply_diag_ops(&ops[..len], x);
        }
    }

    pub(crate) fn mul_diagonal(&self, x: MatRef<'_, T>, mut y: MatMut<'_, T>) {
        let n = self.n();
        let cols = x.cols();
        debug_assert_eq!(x.rows(), n);
        debug_assert_eq!(y.rows(), n);
        debug_assert_eq!(y.cols(), cols);
        if n == 0 || cols == 0 {
            return;
        }
        let contiguous = x.col(0).is_some() && y.col_mut(0).is_some();
        if !self.two_by_two.iter().any(|&t| t) {
            if contiguous {
                for c in 0..cols {
                    if let (Some(x_col), Some(y_col)) = (x.col(c), y.col_mut(c)) {
                        for ((dst, &src), &d11) in y_col.iter_mut().zip(x_col).zip(&self.d_diag) {
                            *dst = d11 * src;
                        }
                    }
                }
            } else {
                for c in 0..cols {
                    for (k, &d11) in self.d_diag.iter().enumerate() {
                        y.set(k, c, d11 * x.get(k, c));
                    }
                }
            }
            return;
        }
        if contiguous {
            for c in 0..cols {
                if let (Some(x_col), Some(y_col)) = (x.col(c), y.col_mut(c)) {
                    self.visit_pivots(|k, d11, pair| match pair {
                        Some((d21, d22)) => {
                            let x1 = x_col[k];
                            let x2 = x_col[k + 1];
                            y_col[k] = d11 * x1 + d21 * x2;
                            y_col[k + 1] = d21 * x1 + d22 * x2;
                        }
                        None => {
                            y_col[k] = d11 * x_col[k];
                        }
                    });
                }
            }
        } else {
            for c in 0..cols {
                self.visit_pivots(|k, d11, pair| match pair {
                    Some((d21, d22)) => {
                        let x1 = x.get(k, c);
                        let x2 = x.get(k + 1, c);
                        y.set(k, c, d11 * x1 + d21 * x2);
                        y.set(k + 1, c, d21 * x1 + d22 * x2);
                    }
                    None => {
                        y.set(k, c, d11 * x.get(k, c));
                    }
                });
            }
        }
    }

    pub(crate) fn backward(&self, mut x: MatMut<'_, T>) {
        let n = self.n();
        let cols = x.cols();
        if n == 0 || cols == 0 {
            return;
        }
        if n > DENSE_LU_BLOCK && cols > DENSE_TRI_DIRECT_COLS {
            upper_tri(self.l.as_ref().t(), true, x.rb_mut());
        } else {
            for c in 0..cols {
                if let Some(col) = x.col_mut(c) {
                    for k in (0..n).rev() {
                        let mut sum = col[k];
                        let l_col = &self.l.col(k)[k + 1..];
                        for (&lv, &xv) in l_col.iter().zip(&col[k + 1..]) {
                            sum = sum - lv * xv;
                        }
                        col[k] = sum;
                    }
                } else {
                    for k in (0..n).rev() {
                        let mut sum = x.get(k, c);
                        for i in (k + 1)..n {
                            sum = sum - self.l[(i, k)] * x.get(i, c);
                        }
                        x.set(k, c, sum);
                    }
                }
            }
        }
        apply_swaps(&mut x, &self.swaps, true);
    }

    pub(crate) fn solve(&self, mut x: MatMut<'_, T>) {
        self.forward(x.rb_mut());
        self.diagonal(x.rb_mut());
        self.backward(x);
    }

    pub(crate) fn invert(&self) -> Mat<T> {
        let mut inv = Mat::identity(self.n());
        self.solve(inv.as_mut());
        inv
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::mat::gemm;
    use crate::dense::tests::{distance, frobenius};
    use crate::test_constants::{solve_backward_error, U64, UC64};
    use num_complex::Complex;

    #[test]
    fn real_indefinite_and_saddle_2x2() {
        let n = 16;
        let mut a = Mat::<f64>::zeros(n, n);
        for i in 0..(n / 2) {
            let j = n / 2 + i;
            let v = 1.0 + 0.3 * (i as f64);
            a[(i, j)] = v;
            a[(j, i)] = v;
            if i + 1 < n / 2 {
                let w = -0.5;
                a[(i, j + 1)] = w;
                a[(j + 1, i)] = w;
            }
        }
        let fac = Ldlt::factor(a.clone(), 0.0).expect("saddle should factor with 2x2 pivots");
        assert!(fac.two_by_two.iter().any(|&t| t), "expected 2x2 pivots");

        let rhs = Mat::from_fn(n, 3, |i, c| ((i + 1) as f64) * 0.25 - (c as f64));
        let mut x = rhs.clone();
        fac.solve(x.as_mut());

        let mut ax = Mat::zeros(n, 3);
        gemm(ax.as_mut(), false, a.as_ref(), x.as_ref(), 1.0);
        let omega = solve_backward_error(n, U64);
        let residual_bound = omega * (frobenius(&a) * frobenius(&x) + frobenius(&rhs));
        let err = distance(&ax, &rhs);
        assert!(err <= residual_bound, "saddle residual {err:.2e}");

        let inv = fac.invert();
        let mut prod = Mat::zeros(n, n);
        gemm(prod.as_mut(), false, a.as_ref(), inv.as_ref(), 1.0);
        let eye = Mat::identity(n);
        let inv_bound = omega * (frobenius(&a) * frobenius(&inv) + frobenius(&eye));
        let inv_err = distance(&prod, &eye);
        assert!(inv_err <= inv_bound, "invert error {inv_err:.2e}");

        let mut dx = Mat::zeros(n, 3);
        fac.mul_diagonal(rhs.as_ref(), dx.as_mut());
        fac.diagonal(dx.as_mut());
        assert!(distance(&dx, &rhs) <= omega * frobenius(&rhs));
    }

    #[test]
    fn complex_symmetric_no_conjugation() {
        let n = 20;
        let mut a = Mat::<Complex<f64>>::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                let v = if i == j && i.is_multiple_of(3) {
                    Complex::new(0.0, 0.0)
                } else {
                    let d = (j - i) as f64;
                    Complex::new(1.0 / (1.0 + d), 0.7 / (1.0 + 0.5 * d))
                };
                a[(i, j)] = v;
                a[(j, i)] = v;
            }
        }
        let fac = Ldlt::factor(a.clone(), 0.0).expect("complex symmetric factor");
        let rhs = Mat::from_fn(n, 4, |i, c| {
            Complex::new(i as f64 * 0.1 + 1.0, -(c as f64) * 0.3)
        });
        let mut x = rhs.clone();
        fac.solve(x.as_mut());
        let mut ax = Mat::zeros(n, 4);
        gemm(
            ax.as_mut(),
            false,
            a.as_ref(),
            x.as_ref(),
            Complex::new(1.0, 0.0),
        );
        let omega = solve_backward_error(n, UC64);
        let residual_bound = omega * (frobenius(&a) * frobenius(&x) + frobenius(&rhs));
        let err = distance(&ax, &rhs);
        assert!(
            err <= residual_bound,
            "complex symmetric residual {err:.2e}"
        );

        let inv = fac.invert();
        let inv_t = inv.as_ref().t().to_mat();
        let sym_bound = omega * frobenius(&a) * frobenius(&inv) * frobenius(&inv);
        assert!(distance(&inv, &inv_t) <= sym_bound);
    }

    #[test]
    fn blocked_complex_symmetric_multi_rhs() {
        let n = 48;
        let cols = 12;
        let mut a = Mat::<Complex<f64>>::zeros(n, n);
        for i in 0..n {
            for j in (i + 1)..n {
                let d = (j - i) as f64;
                let v = Complex::new(1.0 / (1.0 + d), 0.7 / (1.0 + 0.5 * d));
                a[(i, j)] = v;
                a[(j, i)] = v;
            }
        }
        for i in 0..(n / 2) {
            let v = Complex::new(3.0, 2.0);
            a[(i, n / 2 + i)] = v;
            a[(n / 2 + i, i)] = v;
        }
        let fac = Ldlt::factor(a.clone(), 0.0).expect("complex symmetric blocked factor");
        assert!(fac.two_by_two.iter().any(|&t| t), "expected 2x2 pivots");
        assert!(!fac.swaps.is_empty(), "expected row swaps");

        let rhs = Mat::from_fn(n, cols, |i, c| {
            Complex::new((i as f64 * 0.13).sin() + 1.0, -((c + 1) as f64) * 0.25)
        });
        let mut x = rhs.clone();
        fac.solve(x.as_mut());

        let mut ax = Mat::zeros(n, cols);
        gemm(
            ax.as_mut(),
            false,
            a.as_ref(),
            x.as_ref(),
            Complex::new(1.0, 0.0),
        );
        let omega = solve_backward_error(n, UC64);
        let residual_bound = omega * (frobenius(&a) * frobenius(&x) + frobenius(&rhs));
        let err = distance(&ax, &rhs);
        assert!(
            err <= residual_bound,
            "blocked complex symmetric residual {err:.2e}"
        );

        let mut x_direct = rhs.clone();
        for c in 0..cols {
            fac.solve(x_direct.as_mut().sub(0, n, c, 1));
        }
        let inv = fac.invert();
        let diff = distance(&x, &x_direct);
        let diff_bound = 2.0 * omega * frobenius(&a) * frobenius(&inv) * frobenius(&x_direct);
        assert!(
            diff <= diff_bound,
            "blocked vs direct solve mismatch {diff:.2e}"
        );
    }

    #[test]
    fn raising_handles_singular_leaf() {
        let mut a = Mat::<f64>::zeros(4, 4);
        a[(0, 0)] = 2.0;
        a[(1, 1)] = 3.0;
        assert!(Ldlt::factor(a.clone(), 0.0).is_none());
        let (fac, raised) = Ldlt::factor_raising(a, 1e-6).expect("raising should succeed");
        assert_eq!(raised, 2);
        let mut x = Mat::from_fn(4, 1, |i, _| (i + 1) as f64);
        fac.solve(x.as_mut());
        assert!(x.col_major().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn diagonal_multi_rhs_handles_large_n_and_extreme_scales() {
        let n = DENSE_LU_UNBLOCKED_MAX + 16;
        let cols = 6;
        let mut a = Mat::<Complex<f64>>::zeros(n, n);
        for i in 0..n {
            for j in (i + 1)..n {
                let d = (j - i) as f64;
                let v = Complex::new(0.2 / (1.0 + d), 0.15 / (1.0 + 0.5 * d));
                a[(i, j)] = v;
                a[(j, i)] = v;
            }
            a[(i, i)] = if i.is_multiple_of(4) {
                Complex::new(0.0, 0.0)
            } else {
                Complex::new(4.0 + (i as f64) * 0.01, -1.5)
            };
        }
        let fac = Ldlt::factor(a, 0.0).expect("large mixed complex symmetric factor");
        assert!(fac.two_by_two.iter().any(|&t| t), "expected 2x2 pivots");
        let rhs = Mat::from_fn(n, cols, |i, c| {
            Complex::new((i as f64) * 0.1 + 1.0, -((c + 1) as f64) * 0.2)
        });
        let mut dx = Mat::zeros(n, cols);
        fac.mul_diagonal(rhs.as_ref(), dx.as_mut());
        fac.diagonal(dx.as_mut());
        let omega = solve_backward_error(n, UC64);
        assert!(distance(&dx, &rhs) <= omega * frobenius(&rhs));

        for &scale in &[1e150_f64, 1e-150_f64] {
            let mut s = Mat::<f64>::zeros(4, 4);
            s[(0, 1)] = scale;
            s[(1, 0)] = scale;
            s[(2, 2)] = 2.0 * scale;
            s[(3, 3)] = -3.0 * scale;
            let fac_s = Ldlt::factor(s, 0.0).expect("scaled factor");
            assert!(fac_s.two_by_two.iter().any(|&t| t));
            let b = Mat::from_fn(4, 4, |i, c| ((i + 1) as f64) - 0.5 * (c as f64));
            let mut y = Mat::zeros(4, 4);
            fac_s.mul_diagonal(b.as_ref(), y.as_mut());
            fac_s.diagonal(y.as_mut());
            assert!(
                distance(&y, &b) <= solve_backward_error(4, U64) * frobenius(&b),
                "scale={scale:.1e} mismatch"
            );
        }

        let mut extreme = Mat::<f64>::zeros(2, 2);
        extreme[(0, 0)] = 1e308;
        extreme[(1, 1)] = -1e308;
        let fac_e = Ldlt::factor(extreme, 0.0).expect("extreme 1x1 factor");
        let mut x_e = Mat::from_fn(2, 3, |i, c| ((i + c + 1) as f64) * 1e307);
        let expected_e = Mat::from_fn(2, 3, |i, c| {
            let sign = if i == 0 { 1.0 } else { -1.0 };
            sign * ((i + c + 1) as f64) * 0.1
        });
        fac_e.diagonal(x_e.as_mut());
        assert!(
            distance(&x_e, &expected_e) <= solve_backward_error(2, U64) * frobenius(&expected_e)
        );
    }

    #[test]
    fn mul_diagonal_matches_contiguous_and_strided_views() {
        fn check_case<T: Scalar>(fac: &Ldlt<T>, x_col: &Mat<T>) {
            let (n, cols) = (x_col.rows(), x_col.cols());
            let mut expected = Mat::<T>::zeros(n, cols);
            fac.visit_pivots(|k, d11, pair| match pair {
                Some((d21, d22)) => {
                    for c in 0..cols {
                        let x1 = x_col[(k, c)];
                        let x2 = x_col[(k + 1, c)];
                        expected[(k, c)] = d11 * x1 + d21 * x2;
                        expected[(k + 1, c)] = d21 * x1 + d22 * x2;
                    }
                }
                None => {
                    for c in 0..cols {
                        expected[(k, c)] = d11 * x_col[(k, c)];
                    }
                }
            });

            let mut y_cc = Mat::<T>::zeros(n, cols);
            fac.mul_diagonal(x_col.as_ref(), y_cc.as_mut());
            assert_eq!(y_cc, expected);

            let x_row_buf = crate::dense::mat::to_row_major(x_col);
            let x_row = MatRef::from_row_major(&x_row_buf, n, cols);
            assert!(x_row.col(0).is_none());
            let mut y_rc = Mat::<T>::zeros(n, cols);
            fac.mul_diagonal(x_row, y_rc.as_mut());
            assert_eq!(y_rc, expected);

            let mut y_cr_buf = vec![T::zero(); n * cols];
            let mut y_cr = MatMut::from_row_major(&mut y_cr_buf, n, cols);
            assert!(y_cr.col_mut(0).is_none());
            fac.mul_diagonal(x_col.as_ref(), y_cr);
            assert_eq!(
                crate::dense::mat::from_row_major(&y_cr_buf, n, cols),
                expected
            );

            let mut y_rr_buf = vec![T::zero(); n * cols];
            fac.mul_diagonal(x_row, MatMut::from_row_major(&mut y_rr_buf, n, cols));
            assert_eq!(
                crate::dense::mat::from_row_major(&y_rr_buf, n, cols),
                expected
            );

            let x_rev = x_col.as_ref().rows_reversed().to_mat();
            let mut y_rev = Mat::<T>::zeros(n, cols);
            fac.mul_diagonal(
                x_rev.as_ref().rows_reversed(),
                y_rev.as_mut().rows_reversed(),
            );
            assert_eq!(y_rev.as_ref().rows_reversed().to_mat(), expected);
        }

        let cols = 5;

        let n_1x1 = 12;
        let mut a_1x1 = Mat::<f64>::zeros(n_1x1, n_1x1);
        for i in 0..n_1x1 {
            a_1x1[(i, i)] = 10.0 + i as f64;
            if i + 1 < n_1x1 {
                a_1x1[(i, i + 1)] = 0.25;
                a_1x1[(i + 1, i)] = 0.25;
            }
        }
        let fac_1x1 = Ldlt::factor(a_1x1, 0.0).expect("1x1 real factor");
        assert!(!fac_1x1.two_by_two.iter().any(|&t| t));
        let x_real_1x1 = Mat::from_fn(n_1x1, cols, |i, c| {
            (i as f64) * 0.3 - (c as f64) * 0.7 + 1.0
        });
        check_case(&fac_1x1, &x_real_1x1);

        let n_2x2 = 16;
        let mut a_2x2 = Mat::<f64>::zeros(n_2x2, n_2x2);
        for i in 0..(n_2x2 / 2) {
            let j = n_2x2 / 2 + i;
            let v = 1.0 + 0.3 * (i as f64);
            a_2x2[(i, j)] = v;
            a_2x2[(j, i)] = v;
        }
        a_2x2[(0, 0)] = 4.0;
        let fac_2x2 = Ldlt::factor(a_2x2, 0.0).expect("2x2 real factor");
        assert!(fac_2x2.two_by_two.iter().any(|&t| t));
        let x_real_2x2 = Mat::from_fn(n_2x2, cols, |i, c| ((i + 1) as f64) * 0.5 - (c as f64));
        check_case(&fac_2x2, &x_real_2x2);

        let n_cplx = 16;
        let mut a_cplx = Mat::<Complex<f64>>::zeros(n_cplx, n_cplx);
        for i in 0..n_cplx {
            for j in (i + 1)..n_cplx {
                let d = (j - i) as f64;
                let v = Complex::new(0.4 / (1.0 + d), 0.3 / (1.0 + 0.5 * d));
                a_cplx[(i, j)] = v;
                a_cplx[(j, i)] = v;
            }
        }
        for i in 0..(n_cplx / 2) {
            let v = Complex::new(3.0, 2.0);
            a_cplx[(i, n_cplx / 2 + i)] = v;
            a_cplx[(n_cplx / 2 + i, i)] = v;
        }
        a_cplx[(0, 0)] = Complex::new(5.0, -1.0);
        let fac_cplx = Ldlt::factor(a_cplx, 0.0).expect("complex 2x2 factor");
        assert!(fac_cplx.two_by_two.iter().any(|&t| t));
        let x_cplx = Mat::from_fn(n_cplx, cols, |i, c| {
            Complex::new((i as f64) * 0.2 + 0.5, -((c + 1) as f64) * 0.35)
        });
        check_case(&fac_cplx, &x_cplx);
    }
}
