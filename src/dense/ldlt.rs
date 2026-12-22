//! Dense complex-symmetric LDL^T factorization with Bunch-Kaufman 1x1 and 2x2
//! pivoting (`P^T A P = L D L^T`, without conjugation).
//!
//! Used by the symmetric hierarchical factorization ([`crate::hmatrix::HLdlt`])
//! for diagonal leaf blocks, including indefinite saddle-point leaves with zero
//! diagonals.
//! <https://github.com/milanofthe/rslab/issues/452>

use super::lu::{exchange_rows, lower_tri, upper_tri};
use crate::constants::{DENSE_LU_BLOCK, DENSE_TRI_DIRECT_COLS};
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

    pub(crate) fn diagonal(&self, mut x: MatMut<'_, T>) {
        let cols = x.cols();
        if self.n() == 0 || cols == 0 {
            return;
        }
        for c in 0..cols {
            if let Some(col) = x.col_mut(c) {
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
                        let x1 = x.get(k, c);
                        let x2 = x.get(k + 1, c);
                        x.set(k, c, (d22 * x1 - d21 * x2) / det);
                        x.set(k + 1, c, (d11 * x2 - d21 * x1) / det);
                    }
                    None => {
                        let v = x.get(k, c);
                        x.set(k, c, v / d11);
                    }
                });
            }
        }
    }

    pub(crate) fn mul_diagonal(&self, x: MatRef<'_, T>, mut y: MatMut<'_, T>) {
        let cols = x.cols();
        debug_assert_eq!(x.rows(), self.n());
        debug_assert_eq!(y.rows(), self.n());
        debug_assert_eq!(y.cols(), cols);
        self.visit_pivots(|k, d11, pair| match pair {
            Some((d21, d22)) => {
                for c in 0..cols {
                    let x1 = x.get(k, c);
                    let x2 = x.get(k + 1, c);
                    y.set(k, c, d11 * x1 + d21 * x2);
                    y.set(k + 1, c, d21 * x1 + d22 * x2);
                }
            }
            None => {
                for c in 0..cols {
                    y.set(k, c, d11 * x.get(k, c));
                }
            }
        });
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
}
