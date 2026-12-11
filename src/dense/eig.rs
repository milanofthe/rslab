//! Small **dense** complex linear algebra: the projected matrices of Krylov
//! methods (GCRO-DR's harmonic-Ritz extraction, the Ritz values of a
//! [`BlockArnoldi`](crate::BlockArnoldi)). These routines operate on small
//! matrices (a restart length, a few hundred at most), never in the Krylov hot
//! loop, so they are written for clarity and robustness, not peak speed, and
//! everything runs in `Complex<f64>` regardless of the outer solve's scalar
//! field.
//!
//! * `DenseLu`: the LU of [`crate::dense::lu`] on the row-major matrices of this
//!   module and its solves with `A` and `A^T`; a pivot below
//!   [`DENSE_SINGULAR_TOL`] times the largest row sum (at least 1) is singular.
//! * the Schur form's eigenvectors: back and forward substitution on `T` with a
//!   per-eigenvalue floor and overflow rescaling.
//!
//! The eigenvalues are those of [`crate::dense::schur`]. The public, checked
//! entry points are [`crate::dense`]'s. `harmonic_ritz_smallest` serves GCRO-DR and are best effort: the
//! harmonic-Ritz vectors only seed the recycle subspace, which *accelerates*
//! convergence, and the outer GMRES true-residual test is authoritative, so a
//! defective or inaccurate subspace can only make the solve slower, never wrong.

use crate::constants::{DENSE_SINGULAR_TOL, INVERSE_ITERATION_SHIFT, TINY};
use crate::dense::lu::Lu;
use crate::dense::mat::{MatMut, MatRef};
use num_complex::Complex;

type C = Complex<f64>;

pub(crate) fn lu(a: &[C], d: usize, b: &[C], nrhs: usize) -> Option<Vec<C>> {
    DenseLu::factor(a, d).map(|f| f.solve(b, nrhs))
}

pub(crate) struct DenseLu {
    lu: Lu<C>,
}

impl DenseLu {
    pub(crate) fn factor(a: &[C], d: usize) -> Option<DenseLu> {
        let row_major = MatRef::from_col_major(a, d, d).t();
        let row_sum = |i: usize| (0..d).map(|j| row_major.get(i, j).norm()).sum::<f64>();
        let floor = DENSE_SINGULAR_TOL * (0..d).map(row_sum).fold(0.0, f64::max).max(1.0);
        Lu::factor(row_major.to_mat(), floor).map(|lu| DenseLu { lu })
    }

    pub(crate) fn solve(&self, b: &[C], nrhs: usize) -> Vec<C> {
        let mut x = b.to_vec();
        self.lu
            .solve(MatMut::from_col_major(&mut x, nrhs, self.lu.n()).t());
        x
    }

    pub(crate) fn solve_transpose(&self, b: &[C], nrhs: usize) -> Vec<C> {
        let mut x = b.to_vec();
        self.lu
            .solve_transposed(MatMut::from_col_major(&mut x, nrhs, self.lu.n()).t());
        x
    }
}

// https://github.com/milanofthe/rslab/issues/290
pub(crate) fn triangular_eigenvector(t: &[C], d: usize, k: usize, left: bool) -> Option<Vec<C>> {
    let zero = C::new(0.0, 0.0);
    let lam = t[k * d + k];
    let floor = (f64::EPSILON * lam.norm()).max(TINY);
    let big = f64::MAX.sqrt();
    let mut y = vec![zero; d];
    y[k] = C::new(1.0, 0.0);
    let order: Vec<usize> = if left {
        ((k + 1)..d).collect()
    } else {
        (0..k).rev().collect()
    };
    for i in order {
        let s: C = if left {
            (k..i).map(|l| y[l] * t[l * d + i]).sum()
        } else {
            ((i + 1)..=k).map(|j| t[i * d + j] * y[j]).sum()
        };
        let mut den = t[i * d + i] - lam;
        if den.norm() < floor {
            den = C::new(floor, 0.0);
        }
        y[i] = -s / den;
        if !(y[i].re.is_finite() && y[i].im.is_finite()) {
            return None;
        }
        if y[i].norm() > big {
            let inv = 1.0 / y[i].norm();
            y.iter_mut().for_each(|v| *v *= inv);
        }
    }
    Some(y)
}

fn inverse_iteration(a: &[C], d: usize, mu: C) -> Option<Vec<C>> {
    let scale = {
        let mut s = 0.0f64;
        for v in a.iter() {
            s = s.max(v.norm());
        }
        s.max(1.0)
    };
    let eps = C::new(
        INVERSE_ITERATION_SHIFT * scale,
        INVERSE_ITERATION_SHIFT * scale,
    );
    let mut shifted = a.to_vec();
    let shift = mu + eps;
    for i in 0..d {
        shifted[i * d + i] -= shift;
    }
    let mut w = vec![C::new(1.0, 0.0); d];
    normalize(&mut w);
    for _ in 0..2 {
        let sol = lu(&shifted, d, &w, 1)?;
        w = sol;
        normalize(&mut w);
    }
    Some(w)
}

pub(crate) fn normalize(w: &mut [C]) {
    let mut nrm = 0.0f64;
    for v in w.iter() {
        nrm += v.norm_sqr();
    }
    nrm = nrm.sqrt();
    if nrm > 0.0 {
        let inv = 1.0 / nrm;
        for v in w.iter_mut() {
            *v *= inv;
        }
    }
}

/// The `k` harmonic-Ritz pairs of **smallest magnitude** for the GCRO-DR
/// generalized eigenproblem `M_1 g = theta M_2 g` (both `dxd`, row-major). Returns
/// `(theta_i, g_i)` sorted by ascending `|theta|`, at most `k` of them. The standard-form
/// matrix `T = M_2^-1 M_1` is formed by an LU solve; its eigenvalues are the
/// harmonic-Ritz values and its eigenvectors (via inverse iteration) the
/// coefficient vectors `g_i`. On a singular `M_2` the empty list is returned (the
/// caller then keeps its previous recycle subspace).
pub fn harmonic_ritz_smallest(m1: &[C], m2: &[C], d: usize, k: usize) -> Vec<(C, Vec<C>)> {
    if d == 0 || k == 0 {
        return Vec::new();
    }
    let t = match lu(m2, d, m1, d) {
        Some(t) => t,
        None => return Vec::new(),
    };
    let Ok(eigs) = crate::dense::schur::eigenvalues(MatRef::from_col_major(&t, d, d).t().to_mat())
    else {
        return Vec::new();
    };
    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| {
        eigs[i]
            .norm()
            .partial_cmp(&eigs[j].norm())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let take = k.min(d);
    let mut out = Vec::with_capacity(take);
    for &idx in order.iter().take(take) {
        let theta = eigs[idx];
        if let Some(g) = inverse_iteration(&t, d, theta) {
            if g.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
                out.push((theta, g));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_constants::{solve_backward_error, UC64};

    fn eigenvalues(a: &[C], d: usize) -> Vec<C> {
        crate::dense::eigenvalues(a, d).unwrap()
    }

    fn approx_set(mut got: Vec<C>, mut want: Vec<C>, tol: f64) {
        assert_eq!(got.len(), want.len());
        want.sort_by(|a, b| a.re.partial_cmp(&b.re).unwrap());
        got.sort_by(|a, b| a.re.partial_cmp(&b.re).unwrap());
        for (g, w) in got.iter().zip(want.iter()) {
            assert!((g - w).norm() < tol, "eig {g} vs {w}");
        }
    }

    #[test]
    fn eig_diagonal() {
        let d = 4;
        let mut a = vec![C::new(0.0, 0.0); d * d];
        let vals = [
            C::new(1.0, 0.0),
            C::new(2.0, 1.0),
            C::new(-3.0, 0.5),
            C::new(0.2, -2.0),
        ];
        for i in 0..d {
            a[i * d + i] = vals[i];
        }
        let e = eigenvalues(&a, d);
        approx_set(e, vals.to_vec(), 1e-10);
    }

    #[test]
    fn eig_upper_triangular() {
        let d = 3;
        let a = vec![
            C::new(2.0, 0.0),
            C::new(1.0, 1.0),
            C::new(3.0, -1.0),
            C::new(0.0, 0.0),
            C::new(-1.0, 0.5),
            C::new(0.4, 0.0),
            C::new(0.0, 0.0),
            C::new(0.0, 0.0),
            C::new(5.0, 2.0),
        ];
        let e = eigenvalues(&a, d);
        approx_set(
            e,
            vec![C::new(2.0, 0.0), C::new(-1.0, 0.5), C::new(5.0, 2.0)],
            1e-9,
        );
    }

    #[test]
    fn eig_general_known() {
        let d = 2;
        let a = vec![
            C::new(0.0, 0.0),
            C::new(1.0, 0.0),
            C::new(-2.0, 0.0),
            C::new(-3.0, 0.0),
        ];
        let e = eigenvalues(&a, d);
        approx_set(e, vec![C::new(-1.0, 0.0), C::new(-2.0, 0.0)], 1e-10);
    }

    #[test]
    fn eig_companion_of_roots_one_to_five() {
        let d = 5;
        let mut a = vec![C::new(0.0, 0.0); d * d];
        for i in 1..d {
            a[i * d + (i - 1)] = C::new(1.0, 0.0);
        }
        let ascending_coeffs = [-120.0, 274.0, -225.0, 85.0, -15.0];
        for (i, &cf) in ascending_coeffs.iter().enumerate() {
            a[i * d + (d - 1)] = C::new(-cf, 0.0);
        }
        let e = eigenvalues(&a, d);
        approx_set(e, (1..=5).map(|v| C::new(v as f64, 0.0)).collect(), 1e-6);
    }

    #[test]
    fn lu_solve_identity_and_general() {
        let d = 3;
        let a = vec![
            C::new(2.0, 0.0),
            C::new(0.0, 1.0),
            C::new(1.0, 0.0),
            C::new(1.0, 0.0),
            C::new(3.0, 0.0),
            C::new(0.0, -1.0),
            C::new(0.0, 0.0),
            C::new(1.0, 0.0),
            C::new(4.0, 0.0),
        ];
        let x = [C::new(1.0, 1.0), C::new(-2.0, 0.5), C::new(0.3, -0.7)];
        let mut b = vec![C::new(0.0, 0.0); d];
        for i in 0..d {
            for j in 0..d {
                b[i] += a[i * d + j] * x[j];
            }
        }
        let sol = lu(&a, d, &b, 1).unwrap();
        let norm1 = |m: &[C], cols: usize| {
            (0..cols)
                .map(|j| {
                    (0..m.len() / cols)
                        .map(|i| m[i * cols + j].norm())
                        .sum::<f64>()
                })
                .fold(0.0, f64::max)
        };
        let r: Vec<C> = (0..d)
            .map(|i| b[i] - (0..d).map(|j| a[i * d + j] * sol[j]).sum::<C>())
            .collect();
        let omega = norm1(&r, 1) / (norm1(&a, d) * norm1(&sol, 1) + norm1(&b, 1));
        assert!(
            omega <= solve_backward_error(d, UC64),
            "{sol:?} vs {x:?}: backward error {omega:e}"
        );
    }

    #[test]
    fn harmonic_ritz_recovers_smallest() {
        let d = 4;
        let mut m1 = vec![C::new(0.0, 0.0); d * d];
        let mut m2 = vec![C::new(0.0, 0.0); d * d];
        for i in 0..d {
            m1[i * d + i] = C::new((i + 1) as f64, 0.0);
            m2[i * d + i] = C::new(1.0, 0.0);
        }
        let pairs = harmonic_ritz_smallest(&m1, &m2, d, 2);
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0].0, C::new(1.0, 0.0));
        assert_eq!(pairs[1].0, C::new(2.0, 0.0));
        let g = &pairs[0].1;
        let dom = g
            .iter()
            .map(|z| z.norm())
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap()
            .0;
        assert_eq!(dom, 0, "dominant component should be e_0");
    }
}
