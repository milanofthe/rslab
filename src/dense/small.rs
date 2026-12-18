//! Small dense complex linear algebra with checked inputs: the projected
//! matrices of Krylov methods (the Ritz values and vectors of a
//! [`BlockArnoldi`](crate::BlockArnoldi), a reduced model's resolvent). Dense
//! `O(d^3)` routines on row-major `Complex<f64>` matrices of up to a few hundred
//! rows, independent of the sparse solvers.

use crate::dense::eig::{cdiv, lu, normalize, triangular_eigenvector};
use crate::dense::mat::{Mat, MatRef};
use crate::error::RslabError;
use crate::scalar::Scalar;
use num_complex::Complex;

type C = Complex<f64>;

pub(super) fn check(len: usize, expected: usize) -> Result<(), RslabError> {
    if len == expected {
        Ok(())
    } else {
        Err(RslabError::DimensionMismatch { expected, got: len })
    }
}

/// `X = A^-1 B` by partial-pivot LU: `a` is `d x d` row-major, `b` is
/// `d x nrhs` row-major, so is the result. `NumericallyRankDeficient` where a
/// pivot falls below `DENSE_SINGULAR_TOL` times `||A||inf` (at least 1).
///
/// ```
/// use num_complex::Complex;
/// let a = [Complex::new(2.0, 0.0), Complex::new(0.0, 0.0),
///          Complex::new(0.0, 0.0), Complex::new(4.0, 0.0)];
/// let x = rslab::dense::lu_solve(&a, 2, &[Complex::new(2.0, 0.0), Complex::new(2.0, 0.0)], 1)
///     .unwrap();
/// assert_eq!(x, vec![Complex::new(1.0, 0.0), Complex::new(0.5, 0.0)]);
/// ```
pub fn lu_solve(a: &[C], d: usize, b: &[C], nrhs: usize) -> Result<Vec<C>, RslabError> {
    check(a.len(), d * d)?;
    check(b.len(), d * nrhs)?;
    lu(a, d, b, nrhs).ok_or(RslabError::NumericallyRankDeficient)
}

/// The Schur form `A = Q T Q^H` of a general dense real or complex matrix:
/// `Q` unitary, and `T` upper triangular with the eigenvalues on its
/// diagonal for a complex matrix, and quasi-triangular for a real one, whose
/// complex pairs of eigenvalues are standard blocks of two (equal diagonal
/// entries, off-diagonal entries of opposite signs). Householder Hessenberg
/// reduction and the small-bulge multishift QR algorithm with aggressive
/// early deflation.
#[derive(Debug, Clone)]
pub struct Schur<T = C> {
    d: usize,
    t: Vec<T>,
    q: Vec<T>,
}

fn of_row_major<T: Scalar>(a: &[T], d: usize) -> Mat<T> {
    MatRef::from_col_major(a, d, d).t().to_mat()
}

fn row_major<T: Scalar>(a: &Mat<T>) -> Vec<T> {
    a.as_ref().t().to_mat().col_major().to_vec()
}

fn not_converged(d: usize) -> RslabError {
    RslabError::NotConverged {
        iterations: crate::constants::QR_ITER_PER_DIM * d.max(crate::constants::QR_BUDGET_MIN_ROWS),
    }
}

/// The eigenvalues of a general dense real or complex matrix `a` (`d x d`
/// row-major), in the order of the diagonal of its Schur form, without
/// forming `T` or `Q`. `NotConverged` as [`Schur::new`].
///
/// ```
/// let e = rslab::dense::eigenvalues(&[0.0f64, 1.0, -1.0, 0.0], 2).unwrap();
/// assert!((e[0].im.abs() - 1.0).abs() < 1e-15 && e[0].re.abs() < 1e-15);
/// ```
pub fn eigenvalues<T: Scalar>(a: &[T], d: usize) -> Result<Vec<C>, RslabError> {
    check(a.len(), d * d)?;
    crate::dense::schur::eigenvalues(of_row_major(a, d)).map_err(|_| not_converged(d))
}

impl<T: Scalar> Schur<T> {
    /// The Schur form of `a` (`d x d` row-major). `NotConverged` where the QR
    /// iteration does not converge within `QR_ITER_PER_DIM` steps per dimension.
    pub fn new(a: &[T], d: usize) -> Result<Schur<T>, RslabError> {
        check(a.len(), d * d)?;
        let (t, q) =
            crate::dense::schur::schur(of_row_major(a, d)).map_err(|_| not_converged(d))?;
        Ok(Schur {
            d,
            t: row_major(&t),
            q: row_major(&q),
        })
    }

    /// The dimension.
    pub fn dim(&self) -> usize {
        self.d
    }

    /// `T`, `d x d` row-major: zero below the diagonal, but for the
    /// subdiagonal entries of the blocks of two of a real matrix.
    pub fn t(&self) -> &[T] {
        &self.t
    }

    /// `Q`, `d x d` row-major, unitary.
    pub fn q(&self) -> &[T] {
        &self.q
    }

    /// The eigenvalues, those of the diagonal blocks of `T` in their order.
    pub fn eigenvalues(&self) -> Vec<C> {
        let t = of_row_major(&self.t, self.d);
        crate::dense::schur::diagonal_eigenvalues(&t)
    }
}

impl Schur<C> {
    /// The eigenvalue `T_kk`'s right eigenvector `x` (`A x = lambda x`, unit
    /// norm) and left eigenvector `l` as a row (`l^T A = lambda l^T`), scaled to
    /// `l^T x = 1`: `x l^T` is the eigenvalue's spectral projector, `|x| |l|` its
    /// condition number. Back and forward substitution on `T` (no inverse of the
    /// eigenvector matrix, which is ill-conditioned where eigenvalues cluster);
    /// a repeated eigenvalue's denominators are floored at its own precision, so a
    /// defective one gives a large condition number, not a division by zero.
    /// `None` where the substitution overflows even with rescaling, where `l^T x`
    /// vanishes to the working precision (a defective eigenvalue: no projector),
    /// or where `k` is not below the dimension.
    pub fn eigenvectors(&self, k: usize) -> Option<(Vec<C>, Vec<C>)> {
        let d = self.d;
        let x = self.right_eigenvector(k)?;
        let u = triangular_eigenvector(&self.t, d, k, true)?;
        let mut l: Vec<C> = (0..d)
            .map(|i| (k..d).map(|j| u[j] * self.q[i * d + j].conj()).sum())
            .collect();
        let lx: C = l.iter().zip(&x).map(|(a, b)| a * b).sum();
        let lnorm = l.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
        if !(lx.re.is_finite() && lx.im.is_finite()) || lx.norm() <= f64::EPSILON * lnorm {
            return None;
        }
        l.iter_mut().for_each(|v| *v = cdiv(*v, lx));
        Some((x, l))
    }

    /// The eigenvalue `T_kk`'s right eigenvector `x` (`A x = lambda x`, unit
    /// norm), the back substitution of [`Schur::eigenvectors`] alone: defined for
    /// a defective eigenvalue too, whose left and right vectors are orthogonal.
    /// `None` where it overflows even with rescaling, or `k` is not below the
    /// dimension.
    pub fn right_eigenvector(&self, k: usize) -> Option<Vec<C>> {
        let d = self.d;
        if k >= d {
            return None;
        }
        let z = triangular_eigenvector(&self.t, d, k, false)?;
        let mut x: Vec<C> = (0..d)
            .map(|i| (0..=k).map(|j| self.q[i * d + j] * z[j]).sum())
            .collect();
        normalize(&mut x);
        Some(x)
    }

    /// `X = (alpha I + beta A)^-1 B` (`b` `d x nrhs` row-major, so is the
    /// result) through the Schur form: `Q (alpha I + beta T)^-1 Q^H B`, one
    /// triangular solve, `O(d^2)` per column. `NumericallyRankDeficient` where
    /// `alpha + beta lambda_k` falls below `DENSE_SINGULAR_TOL` times
    /// `|alpha| + |beta| max |T_ij|`.
    pub fn solve_shifted(
        &self,
        alpha: C,
        beta: C,
        b: &[C],
        nrhs: usize,
    ) -> Result<Vec<C>, RslabError> {
        let d = self.d;
        check(b.len(), d * nrhs)?;
        let zero = C::new(0.0, 0.0);
        let tmax = self.t.iter().map(|v| v.norm()).fold(0.0f64, f64::max);
        let thresh = crate::constants::DENSE_SINGULAR_TOL * (alpha.norm() + beta.norm() * tmax);
        let mut y = vec![zero; d * nrhs];
        for i in 0..d {
            for c in 0..nrhs {
                y[i * nrhs + c] = (0..d)
                    .map(|r| self.q[r * d + i].conj() * b[r * nrhs + c])
                    .sum();
            }
        }
        for c in 0..nrhs {
            for i in (0..d).rev() {
                let mut s = y[i * nrhs + c];
                for j in (i + 1)..d {
                    s -= beta * self.t[i * d + j] * y[j * nrhs + c];
                }
                let den = alpha + beta * self.t[i * d + i];
                if den.norm().is_nan() || den.norm() <= thresh {
                    return Err(RslabError::NumericallyRankDeficient);
                }
                y[i * nrhs + c] = cdiv(s, den);
            }
        }
        Ok((0..d * nrhs)
            .map(|q| {
                let (i, c) = (q / nrhs, q % nrhs);
                (0..d).map(|j| self.q[i * d + j] * y[j * nrhs + c]).sum()
            })
            .collect())
    }
}

/// The eigenvalues of a small dense matrix with their right eigenvectors
/// ([`eigen`]).
#[derive(Debug, Clone)]
pub struct Eigen {
    /// The eigenvalues, in the order of the Schur form's diagonal.
    pub values: Vec<C>,
    /// The right eigenvectors, `d x d` row-major: column `k` belongs to
    /// `values[k]`, unit Euclidean norm.
    pub vectors: Vec<C>,
}

/// The eigenvalues and right eigenvectors of a general dense complex matrix `a`
/// (`d x d` row-major), `A x_k = lambda_k x_k`, from its [`Schur`] form
/// ([`Schur::right_eigenvector`]: a defective eigenvalue has one too).
/// `NotConverged` as [`Schur::new`]; `NumericallyRankDeficient` where an
/// eigenvector overflows.
pub fn eigen(a: &[C], d: usize) -> Result<Eigen, RslabError> {
    let s = Schur::new(a, d)?;
    let mut vectors = vec![C::new(0.0, 0.0); d * d];
    for k in 0..d {
        let x = s
            .right_eigenvector(k)
            .ok_or(RslabError::NumericallyRankDeficient)?;
        for i in 0..d {
            vectors[i * d + k] = x[i];
        }
    }
    Ok(Eigen {
        values: s.eigenvalues(),
        vectors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eigenvalues(a: &[C], d: usize) -> Vec<C> {
        super::eigenvalues(a, d).unwrap()
    }
    use crate::test_constants::{
        eig_backward_error, eigenvalue_error, gamma, solve_backward_error, U64, UC64,
    };

    fn random(d: usize, seed: u64) -> Vec<C> {
        crate::rng::complex(d * d, seed)
    }

    fn matvec(a: &[C], d: usize, x: &[C]) -> Vec<C> {
        (0..d)
            .map(|i| (0..d).map(|j| a[i * d + j] * x[j]).sum())
            .collect()
    }

    fn mul(a: &[C], b: &[C], d: usize) -> Vec<C> {
        (0..d * d)
            .map(|q| (0..d).map(|k| a[q / d * d + k] * b[k * d + q % d]).sum())
            .collect()
    }

    fn identity(d: usize) -> Vec<C> {
        (0..d * d)
            .map(|q| C::new(if q / d == q % d { 1.0 } else { 0.0 }, 0.0))
            .collect()
    }

    fn mags(a: &[C]) -> Vec<C> {
        a.iter().map(|v| C::new(v.norm(), 0.0)).collect()
    }

    fn norm(v: &[C]) -> f64 {
        v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
    }

    fn norm1(v: &[C]) -> f64 {
        v.iter().map(|z| z.norm()).sum()
    }

    fn mat_norm1(a: &[C], d: usize) -> f64 {
        (0..d)
            .map(|j| (0..d).map(|i| a[i * d + j].norm()).sum::<f64>())
            .fold(0.0, f64::max)
    }

    fn mat_norm_inf(a: &[C], d: usize) -> f64 {
        (0..d)
            .map(|i| norm1(&a[i * d..(i + 1) * d]))
            .fold(0.0, f64::max)
    }

    fn nearest(g: C, w: &[C]) -> f64 {
        w.iter()
            .map(|v| (g - v).norm())
            .fold(f64::INFINITY, f64::min)
    }

    fn eigenvalue_cond(s: &Schur, k: usize) -> f64 {
        let (x, l) = s.eigenvectors(k).expect("a simple eigenvalue");
        let lx: C = l.iter().zip(&x).map(|(u, v)| u * v).sum();
        norm(&x) * norm(&l) / lx.norm()
    }

    fn similar(j: &[C], d: usize, seed: u64) -> Vec<C> {
        let u = Schur::new(&random(d, seed), d).unwrap().q().to_vec();
        (0..d * d)
            .map(|q| {
                let (r, c) = (q / d, q % d);
                (0..d)
                    .map(|k| {
                        (0..d)
                            .map(|l| u[r * d + k] * j[k * d + l] * u[c * d + l].conj())
                            .sum::<C>()
                    })
                    .sum()
            })
            .collect()
    }

    #[test]
    fn schur_reproduces_the_matrix() {
        for (d, seed) in [(1, 1), (2, 2), (7, 3), (40, 4), (120, 5)] {
            let a = random(d, seed);
            let s = Schur::new(&a, d).expect("converges");
            let (t, q) = (s.t(), s.q());
            let a1 = mat_norm1(&a, d);
            let omega = eig_backward_error(d, U64);
            for i in 0..d {
                for j in 0..i {
                    assert_eq!(t[i * d + j], C::new(0.0, 0.0), "T below the diagonal");
                }
            }
            let qh: Vec<C> = (0..d * d).map(|p| q[p % d * d + p / d].conj()).collect();
            let qtq = mul(&mul(q, t, d), &qh, d);
            let e: Vec<C> = qtq.iter().zip(&a).map(|(g, w)| g - w).collect();
            assert!(mat_norm1(&e, d) <= omega * a1, "d {d}: Q T Q^H - A");
            let f: Vec<C> = mul(&qh, q, d)
                .iter()
                .zip(identity(d))
                .map(|(g, w)| g - w)
                .collect();
            assert!(mat_norm1(&f, d) <= omega, "d {d}: Q^H Q - I");
            let best = eigenvalues(&a, d);
            for (k, g) in s.eigenvalues().into_iter().enumerate() {
                let bound = eigenvalue_error(d, eigenvalue_cond(&s, k), omega * a1 + omega * a1);
                assert!(nearest(g, &best) <= bound, "d {d}: eigenvalue {k}");
            }
        }
    }

    #[test]
    fn eigenvalues_sum_to_the_trace() {
        for (d, seed) in [(8, 6), (40, 7)] {
            let a = random(d, seed);
            let e = eigenvalues(&a, d);
            let sum: C = e.iter().sum();
            let trace: C = (0..d).map(|i| a[i * d + i]).sum();
            let magnitudes = norm1(&e) + (0..d).map(|i| a[i * d + i].norm()).sum::<f64>();
            let bound = d as f64 * eig_backward_error(d, U64) * mat_norm1(&a, d)
                + gamma(d, UC64) * magnitudes;
            assert!(
                (sum - trace).norm() <= bound,
                "d {d}: {sum} against {trace}"
            );
        }
    }

    #[test]
    fn eigenpairs_satisfy_the_eigenproblem() {
        for (d, seed) in [(3, 11), (30, 12), (90, 13)] {
            let a = random(d, seed);
            let s = Schur::new(&a, d).unwrap();
            let (a1, ainf) = (mat_norm1(&a, d), mat_norm_inf(&a, d));
            let omega = eig_backward_error(d, U64);
            for (k, lam) in s.eigenvalues().into_iter().enumerate() {
                let (x, l) = s.eigenvectors(k).expect("finite");
                assert!((norm(&x) - 1.0).abs() <= omega);
                let r: Vec<C> = matvec(&a, d, &x)
                    .iter()
                    .zip(&x)
                    .map(|(u, v)| u - lam * v)
                    .collect();
                assert!(
                    norm1(&r) <= omega * a1 * norm1(&x),
                    "right {k}: {:e}",
                    norm1(&r)
                );
                let la: Vec<C> = (0..d)
                    .map(|j| (0..d).map(|i| l[i] * a[i * d + j]).sum::<C>() - lam * l[j])
                    .collect();
                assert!(norm1(&la) <= omega * ainf * norm1(&l), "left {k}");
                let lx: C = l.iter().zip(&x).map(|(u, v)| u * v).sum();
                let lx_abs: f64 = l.iter().zip(&x).map(|(u, v)| u.norm() * v.norm()).sum();
                assert!((lx - 1.0).norm() <= gamma(2 * d + 1, UC64) * lx_abs);
            }
            let e = eigen(&a, d).unwrap();
            assert_eq!(e.values, s.eigenvalues());
        }
        let d = 12;
        let w = random(d, 21);
        let lam: Vec<C> = (0..d).map(|k| C::new(k as f64, -0.1 * k as f64)).collect();
        let winv = lu_solve(&w, d, &identity(d), d).unwrap();
        let a: Vec<C> = (0..d * d)
            .map(|q| {
                let (i, j) = (q / d, q % d);
                (0..d)
                    .map(|k| w[i * d + k] * lam[k] * winv[k * d + j])
                    .sum()
            })
            .collect();
        let inverse_gap: Vec<C> = mul(&w, &winv, d)
            .iter()
            .zip(identity(d))
            .map(|(g, v)| g - v)
            .collect();
        let gap = mat_norm1(&inverse_gap, d)
            + gamma(d, UC64) * mat_norm1(&mul(&mags(&w), &mags(&winv), d), d);
        let w_lam: Vec<C> = (0..d * d)
            .map(|q| C::new(w[q].norm() * lam[q % d].norm(), 0.0))
            .collect();
        let rounding = gamma(d + 2, UC64) * mat_norm1(&mul(&w_lam, &mags(&winv), d), d);
        let a1 = mat_norm1(&a, d);
        let s = Schur::new(&a, d).unwrap();
        let perturbation = (a1 + rounding) * gap + rounding + eig_backward_error(d, U64) * a1;
        for (k, g) in s.eigenvalues().into_iter().enumerate() {
            let bound = eigenvalue_error(d, eigenvalue_cond(&s, k), perturbation);
            assert!(nearest(g, &lam) <= bound, "{g}: bound {bound:e}");
        }
    }

    #[test]
    fn a_defective_matrix_gives_finite_vectors() {
        let lam = C::new(2.0, 1.0);
        for d in [5usize, 30] {
            let mut j = vec![C::new(0.0, 0.0); d * d];
            for i in 0..d {
                j[i * d + i] = lam;
                if i + 1 < d {
                    j[i * d + i + 1] = C::new(1.0, 0.0);
                }
            }
            let a = if d == 5 {
                similar(&j, d, 31)
            } else {
                j.clone()
            };
            let s = Schur::new(&a, d).unwrap();
            let e = eigen(&a, d).unwrap();
            let v0 = if d == 5 {
                Schur::new(&random(d, 31), d)
                    .unwrap()
                    .q()
                    .iter()
                    .step_by(d)
                    .copied()
                    .collect::<Vec<_>>()
            } else {
                (0..d)
                    .map(|i| C::new(if i == 0 { 1.0 } else { 0.0 }, 0.0))
                    .collect()
            };
            for k in 0..d {
                let mu = s.eigenvalues()[k];
                assert!((mu - lam).norm() < f64::EPSILON.powf(1.0 / d as f64) * 10.0);
                let x: Vec<C> = (0..d).map(|i| e.vectors[i * d + k]).collect();
                assert!(x.iter().all(|v| v.re.is_finite() && v.im.is_finite()));
                let r: Vec<C> = matvec(&a, d, &x)
                    .iter()
                    .zip(&x)
                    .map(|(u, v)| u - mu * v)
                    .collect();
                let r_abs: Vec<C> = matvec(&mags(&a), d, &mags(&x))
                    .iter()
                    .zip(&x)
                    .map(|(u, v)| u + mu.norm() * v.norm())
                    .collect();
                let rho = (mu - lam).norm() + norm(&r) + gamma(d + 1, UC64) * norm(&r_abs);
                let along: C = v0.iter().zip(&x).map(|(u, v)| u.conj() * v).sum();
                assert!(
                    along.norm() >= (1.0 - rho * rho).max(0.0).sqrt() - eig_backward_error(d, U64),
                    "d {d} vector {k}: {} at rho {rho:e}",
                    along.norm()
                );
            }
        }
    }

    #[test]
    fn clustered_eigenvalues_give_eigenpairs() {
        let d = 6;
        let vals = [1.0, 1.0 + 1e-10, 1.0 + 2e-10, 3.0, 4.0, -2.0];
        let mut j = vec![C::new(0.0, 0.0); d * d];
        for i in 0..d {
            j[i * d + i] = C::new(vals[i], 0.0);
        }
        let a = similar(&j, d, 41);
        let s = Schur::new(&a, d).unwrap();
        let bound = eig_backward_error(d, U64) * mat_norm1(&a, d);
        for (k, lam) in s.eigenvalues().into_iter().enumerate() {
            let (x, _) = s.eigenvectors(k).unwrap();
            let r: Vec<C> = matvec(&a, d, &x)
                .iter()
                .zip(&x)
                .map(|(u, v)| u - lam * v)
                .collect();
            assert!(norm1(&r) <= bound * norm1(&x), "{k}: {:e}", norm1(&r));
        }
    }

    #[test]
    fn exceptional_shifts_and_errors() {
        let d = 8;
        let mut a = vec![C::new(0.0, 0.0); d * d];
        for i in 0..d {
            a[((i + 1) % d) * d + i] = C::new(1.0, 0.0);
        }
        let s = Schur::new(&a, d).expect("the exceptional shifts converge");
        let bound = eigenvalue_error(d, 1.0, eig_backward_error(d, U64) * mat_norm1(&a, d));
        for lam in s.eigenvalues() {
            assert!((lam.norm() - 1.0).abs() <= bound, "{lam}");
        }
        assert!(matches!(
            Schur::new(&[C::new(1.0, 0.0); 3], 2),
            Err(RslabError::DimensionMismatch {
                expected: 4,
                got: 3
            })
        ));
        assert!(matches!(
            lu_solve(&[C::new(0.0, 0.0); 4], 2, &[C::new(1.0, 0.0); 2], 1),
            Err(RslabError::NumericallyRankDeficient)
        ));
    }

    #[test]
    fn the_shifted_solve_agrees_with_lu() {
        let d = 25;
        let a = random(d, 51);
        let b = random(d, 52)[..d * 3].to_vec();
        let (alpha, beta) = (C::new(1.0, 0.3), C::new(-0.4, 0.2));
        let s = Schur::new(&a, d).unwrap();
        let x = s.solve_shifted(alpha, beta, &b, 3).unwrap();
        let m: Vec<C> = (0..d * d)
            .map(|q| {
                let id = if q / d == q % d {
                    alpha
                } else {
                    C::new(0.0, 0.0)
                };
                id + beta * a[q]
            })
            .collect();
        let want = lu_solve(&m, d, &b, 3).unwrap();
        let m1 = mat_norm1(&m, d);
        let omega_lu = solve_backward_error(d, UC64);
        let omega_schur = eig_backward_error(d, U64) * (beta.norm() * mat_norm1(&a, d) + m1) / m1
            + omega_lu
            + gamma(2, UC64);
        for c in 0..3 {
            let column = |v: &[C]| (0..d).map(|i| v[i * 3 + c]).collect::<Vec<C>>();
            let bc = column(&b);
            let omega = |v: &[C]| {
                let r: Vec<C> = matvec(&m, d, v)
                    .iter()
                    .zip(&bc)
                    .map(|(p, q)| p - q)
                    .collect();
                norm1(&r) / (m1 * norm1(v) + norm1(&bc))
            };
            let (ws, wl) = (omega(&column(&x)), omega(&column(&want)));
            assert!(ws <= omega_schur, "column {c}: Schur backward error {ws:e}");
            assert!(wl <= omega_lu, "column {c}: LU backward error {wl:e}");
        }
    }

    #[test]
    fn zero_and_repeated_zero_triangular_matrices_give_finite_eigenvectors() {
        for d in 1..=5 {
            let zero = vec![C::new(0.0, 0.0); d * d];
            let eig = eigen(&zero, d).expect("zero matrix eigen");
            let ortho_tol = gamma(d, UC64);
            assert_eq!(eig.values.len(), d);
            for &lam in &eig.values {
                assert_eq!(lam, C::new(0.0, 0.0));
            }
            for c in 0..d {
                let col: Vec<C> = (0..d).map(|i| eig.vectors[i * d + c]).collect();
                assert!((norm(&col) - 1.0).abs() <= ortho_tol);
                for other in (c + 1)..d {
                    let dot: C = (0..d)
                        .map(|i| col[i].conj() * eig.vectors[i * d + other])
                        .sum();
                    assert!(dot.norm() <= ortho_tol, "d={d} cols {c},{other} dot={dot}");
                }
            }
        }

        for scale in [1.0, 1e-200, 1e200] {
            let d = 5;
            let mut a = vec![C::new(0.0, 0.0); d * d];
            let set = |m: &mut [C], r: usize, c: usize, v: C| m[r * d + c] = v;
            set(&mut a, 0, 1, C::new(scale, 0.0));
            set(&mut a, 1, 1, C::new(2.0 * scale, scale));
            set(&mut a, 1, 2, C::new(0.5 * scale, -0.25 * scale));
            set(&mut a, 2, 4, C::new(scale, 0.0));
            set(&mut a, 3, 3, C::new(-scale, 0.5 * scale));
            set(&mut a, 3, 4, C::new(0.3 * scale, 0.7 * scale));
            let eig = eigen(&a, d).expect("repeated-zero triangular eigen");
            let anorm = mat_norm1(&a, d);
            let res_tol = eig_backward_error(d, UC64) * anorm;
            let norm_tol = gamma(d, UC64);
            for k in 0..d {
                let col: Vec<C> = (0..d).map(|i| eig.vectors[i * d + k]).collect();
                assert!(col.iter().all(|v| v.re.is_finite() && v.im.is_finite()));
                assert!((norm(&col) - 1.0).abs() <= norm_tol);
                let ax = matvec(&a, d, &col);
                let res: Vec<C> = ax
                    .iter()
                    .zip(&col)
                    .map(|(&p, &v)| p - eig.values[k] * v)
                    .collect();
                assert!(
                    norm1(&res) <= res_tol,
                    "scale={scale:e} k={k} res={:e} tol={res_tol:e}",
                    norm1(&res)
                );
            }
        }
    }
}
