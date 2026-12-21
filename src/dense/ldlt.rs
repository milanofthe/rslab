//! Dense complex-symmetric LDL^T factorization with Bunch-Kaufman 1x1 and 2x2
//! pivoting (`P^T A P = L D L^T`, without conjugation).
//!
//! Used by the symmetric hierarchical factorization ([`crate::hmatrix::HLdlt`])
//! for diagonal leaf blocks, including indefinite saddle-point leaves with zero
//! diagonals.
//! <https://github.com/milanofthe/rslab/issues/452>

use crate::dense::mat::{Mat, MatMut, MatRef};
use crate::numeric::ldlt::bk_alpha;
use crate::scalar::Scalar;

/// Symmetric Bunch-Kaufman factorization `P^T A P = L D L^T` of a dense square
/// matrix (`A = A^T`, without conjugation).
///
/// `l` holds the unit lower triangular factor `L` in its strictly lower
/// triangle (with `L[(k+1, k)] = 0` on 2x2 pivot blocks). `d_diag` and `d_sub`
/// hold the block-diagonal symmetric factor `D` (1x1 and 2x2 blocks), and
/// `swaps` lists the symmetric permutations applied during factorization in
/// forward order.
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
    // Columns 0..p (both already-computed L and column k when p = k + 1): swap rows p and q.
    for j in 0..p {
        let vp = a[(p, j)];
        let vq = a[(q, j)];
        a[(p, j)] = vq;
        a[(q, j)] = vp;
    }
    // Diagonal entries (p, p) <-> (q, q).
    let dpp = a[(p, p)];
    let dqq = a[(q, q)];
    a[(p, p)] = dqq;
    a[(q, q)] = dpp;
    // Strictly between p and q: (i, p) <-> (q, i).
    for i in (p + 1)..q {
        let v1 = a[(i, p)];
        let v2 = a[(q, i)];
        a[(i, p)] = v2;
        a[(q, i)] = v1;
    }
    // Strictly below q: (i, p) <-> (i, q).
    for i in (q + 1)..n {
        let v1 = a[(i, p)];
        let v2 = a[(i, q)];
        a[(i, p)] = v2;
        a[(i, q)] = v1;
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

fn exchange_rows<T: Scalar>(x: &mut MatMut<'_, T>, i: usize, j: usize) {
    if i != j {
        for c in 0..x.cols() {
            let a = x.get(i, c);
            let b = x.get(j, c);
            x.set(i, c, b);
            x.set(j, c, a);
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

            // Largest off-diagonal entry in column k below the diagonal.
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
                d_diag[k] = d;
                for i in (k + 1)..n {
                    let aik = a[(i, k)];
                    col1[i] = aik;
                    a[(i, k)] = aik / d;
                }
                for j in (k + 1)..n {
                    let ajk = col1[j];
                    for i in j..n {
                        let lij = a[(i, k)];
                        a[(i, j)] = a[(i, j)] - lij * ajk;
                    }
                }
                k += 1;
                continue;
            }

            let step = if k + 1 == n || omega1 >= alpha * lambda {
                1
            } else {
                // Largest off-diagonal entry in column/row r of the active submatrix k..n.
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

    /// Lower-triangle storage equivalent in scalars (diagonal + strictly lower).
    pub(crate) fn stored(&self) -> usize {
        let n = self.n();
        n * (n + 1) / 2
    }

    /// `X <- L^{-1} P^T X` in place.
    pub(crate) fn forward(&self, mut x: MatMut<'_, T>) {
        let n = self.n();
        let cols = x.cols();
        if n == 0 || cols == 0 {
            return;
        }
        for &(i, j) in &self.swaps {
            exchange_rows(&mut x, i, j);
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

    /// `X <- D^{-1} X` in place.
    pub(crate) fn diagonal(&self, mut x: MatMut<'_, T>) {
        let n = self.n();
        let cols = x.cols();
        if n == 0 || cols == 0 {
            return;
        }
        let mut k = 0;
        while k < n {
            if self.two_by_two[k] {
                let d11 = self.d_diag[k];
                let d21 = self.d_sub[k];
                let d22 = self.d_diag[k + 1];
                let det = d11 * d22 - d21 * d21;
                for c in 0..cols {
                    let x1 = x.get(k, c);
                    let x2 = x.get(k + 1, c);
                    x.set(k, c, (d22 * x1 - d21 * x2) / det);
                    x.set(k + 1, c, (d11 * x2 - d21 * x1) / det);
                }
                k += 2;
            } else {
                let d = self.d_diag[k];
                for c in 0..cols {
                    let v = x.get(k, c);
                    x.set(k, c, v / d);
                }
                k += 1;
            }
        }
    }

    /// `Y <- D X` (row-wise multiplication by the 1x1 / 2x2 block-diagonal `D`).
    pub(crate) fn mul_diagonal(&self, x: MatRef<'_, T>, mut y: MatMut<'_, T>) {
        let n = self.n();
        let cols = x.cols();
        debug_assert_eq!(x.rows(), n);
        debug_assert_eq!(y.rows(), n);
        debug_assert_eq!(y.cols(), cols);
        let mut k = 0;
        while k < n {
            if self.two_by_two[k] {
                let d11 = self.d_diag[k];
                let d21 = self.d_sub[k];
                let d22 = self.d_diag[k + 1];
                for c in 0..cols {
                    let x1 = x.get(k, c);
                    let x2 = x.get(k + 1, c);
                    y.set(k, c, d11 * x1 + d21 * x2);
                    y.set(k + 1, c, d21 * x1 + d22 * x2);
                }
                k += 2;
            } else {
                let d = self.d_diag[k];
                for c in 0..cols {
                    y.set(k, c, d * x.get(k, c));
                }
                k += 1;
            }
        }
    }

    /// `X <- P L^{-T} X` in place.
    pub(crate) fn backward(&self, mut x: MatMut<'_, T>) {
        let n = self.n();
        let cols = x.cols();
        if n == 0 || cols == 0 {
            return;
        }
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
        for &(i, j) in self.swaps.iter().rev() {
            exchange_rows(&mut x, i, j);
        }
    }

    /// `X <- A^{-1} X` in place.
    pub(crate) fn solve(&self, mut x: MatMut<'_, T>) {
        self.forward(x.rb_mut());
        self.diagonal(x.rb_mut());
        self.backward(x);
    }

    /// Dense inverse `A^{-1}` of the factored leaf.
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
    use num_complex::Complex;

    fn max_abs_diff<T: Scalar>(a: &Mat<T>, b: &Mat<T>) -> f64 {
        assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
        let mut worst = 0.0_f64;
        for j in 0..a.cols() {
            for i in 0..a.rows() {
                worst = worst.max((a[(i, j)] - b[(i, j)]).magnitude());
            }
        }
        worst
    }

    #[test]
    fn real_indefinite_and_saddle_2x2() {
        // Pure zero-diagonal saddle-point matrix [[0, D^T], [D, 0]] forcing 2x2 pivots.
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
        let err = max_abs_diff(&ax, &rhs);
        assert!(err < 1e-13, "saddle residual {err:.2e}");

        // Check invert and mul_diagonal * diagonal == I.
        let inv = fac.invert();
        let mut prod = Mat::zeros(n, n);
        gemm(prod.as_mut(), false, a.as_ref(), inv.as_ref(), 1.0);
        let inv_err = max_abs_diff(&prod, &Mat::identity(n));
        assert!(inv_err < 1e-13, "invert error {inv_err:.2e}");

        let mut dx = Mat::zeros(n, 3);
        fac.mul_diagonal(rhs.as_ref(), dx.as_mut());
        fac.diagonal(dx.as_mut());
        assert!(max_abs_diff(&dx, &rhs) < 1e-14);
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
        let err = max_abs_diff(&ax, &rhs);
        assert!(err < 1e-12, "complex symmetric residual {err:.2e}");

        // Check symmetry of inverse: inv == inv^T (no conjugation).
        let inv = fac.invert();
        let inv_t = inv.as_ref().t().to_mat();
        assert!(max_abs_diff(&inv, &inv_t) < 1e-12);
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
