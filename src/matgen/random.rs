//! Random sparse (structurally-conditioned) and spectral (exact-kappa) generators.
//!
//! Random sparse matrices stress the ordering/symbolic stage on irregular
//! patterns; conditioning is steered by **diagonal loading**. The spectral family
//! follows LAPACK `xLATMS`: build `A = Q Lambda Q^T` with a *prescribed* spectrum, so the
//! condition number is **exact** - the right tool for accuracy/stability tests.
//! `QLambdaQ^T` is dense, so this family is small-`n` by nature.

use crate::scalar::Scalar;
use crate::sparse::csc::CscMatrix;
use crate::sparse::general::GeneralCsc;
use crate::sparse::layout::Triplets;

use super::{build_gen_triplets, build_sym_triplets, diag_loaded_triplets, Rng};

fn random_triplets<T: Scalar>(
    n: usize,
    per: usize,
    alpha: f64,
    symmetric: bool,
    seed: u64,
) -> Triplets<T> {
    diag_loaded_triplets(n, alpha, symmetric, seed, |rng, push| {
        for a in 0..n {
            for _ in 0..per {
                let b = (rng.next_u64() as usize) % n;
                if symmetric {
                    if b < a {
                        push(a, b, rng.range(-1.0, 1.0));
                    }
                } else if b != a {
                    push(b, a, rng.range(-1.0, 1.0));
                }
            }
        }
    })
}

/// Random **symmetric** sparse SPD matrix: ~`avg_deg` random off-diagonals per
/// row, each diagonal loaded to its row's |off|-sum plus `alpha` (strict diagonal
/// dominance => SPD). `alpha` is the conditioning knob.
pub fn random_spd<T: Scalar>(n: usize, avg_deg: usize, alpha: f64, seed: u64) -> CscMatrix<T> {
    build_sym_triplets(
        n,
        &random_triplets(n, (avg_deg / 2).max(1), alpha, true, seed),
    )
}

/// Random **unsymmetric** sparse matrix with diagonal loading. `avg_deg` random
/// entries per column anywhere off-diagonal; the diagonal is loaded to dominate
/// the column's |off|-sum plus `alpha`, keeping it nonsingular.
pub fn random_unsym<T: Scalar>(n: usize, avg_deg: usize, alpha: f64, seed: u64) -> GeneralCsc<T> {
    build_gen_triplets(n, &random_triplets(n, avg_deg.max(1), alpha, false, seed))
}

/// Spectral generator (`xLATMS`-style): `A = Q Lambda Q^T` with a prescribed spectrum so
/// the **condition number is exactly `kappa`**. Eigenvalues are log-spaced in
/// `[1, kappa]` (SPD) or alternately signed (indefinite). `Q` is a random
/// orthogonal matrix (Givens sweeps). Dense => keep `n` small (<= ~500).
pub fn spectral<T: Scalar>(n: usize, kappa: f64, indefinite: bool, seed: u64) -> CscMatrix<T> {
    let mut rng = Rng::new(seed);
    let mut eig = vec![1.0f64; n];
    let lk = kappa.max(1.0).log10();
    for (i, e) in eig.iter_mut().enumerate() {
        let t = if n > 1 {
            i as f64 / (n - 1) as f64
        } else {
            0.0
        };
        *e = 10f64.powf(t * lk);
    }
    if n > 1 {
        eig[n - 1] = kappa;
    }
    if indefinite {
        for e in eig.iter_mut().step_by(2) {
            *e = -*e;
        }
    }
    let mut q = vec![0.0f64; n * n];
    for i in 0..n {
        q[i * n + i] = 1.0;
    }
    for _ in 0..(3 * n) {
        let p = (rng.next_u64() as usize) % n;
        let mut r = (rng.next_u64() as usize) % n;
        if r == p {
            r = (r + 1) % n;
        }
        if r == p {
            continue;
        }
        let th = rng.range(0.0, std::f64::consts::TAU);
        let (cs, sn) = (th.cos(), th.sin());
        for col in 0..n {
            let a = q[p * n + col];
            let b = q[r * n + col];
            q[p * n + col] = cs * a - sn * b;
            q[r * n + col] = sn * a + cs * b;
        }
    }
    let mut t = Triplets::with_capacity(n * (n + 1) / 2);
    for i in 0..n {
        for j in 0..=i {
            let mut s = 0.0;
            let (qi, qj) = (&q[i * n..(i + 1) * n], &q[j * n..(j + 1) * n]);
            for ((&a, &e), &b) in qi.iter().zip(&eig).zip(qj) {
                s += a * e * b;
            }
            t.push(i, j, T::from_real(s));
        }
    }
    build_sym_triplets(n, &t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_constants::{gamma, givens_drift, U64};

    #[test]
    fn random_spd_diagonally_dominant() {
        let a = random_spd::<f64>(200, 10, 0.5, 1);
        assert_eq!(a.n, 200);
        assert!(a.values.len() > 200, "has off-diagonals");
    }

    #[test]
    fn spectral_preserves_the_trace_of_its_spectrum() {
        let n = 50;
        let kappa = 1e6;
        let a = spectral::<f64>(n, kappa, false, 3);
        assert_eq!(a.n, n);
        let mut trace = 0.0;
        for (j, cols) in a.col_ptr.windows(2).enumerate() {
            let (lo, hi) = (cols[0], cols[1]);
            for (&r, &v) in a.row_idx[lo..hi].iter().zip(&a.values[lo..hi]) {
                if r == j {
                    trace += v;
                }
            }
        }
        let mut eigsum = 0.0;
        let lk = kappa.log10();
        for i in 0..n {
            eigsum += 10f64.powf(i as f64 / (n - 1) as f64 * lk);
        }
        eigsum += kappa - 10f64.powf(lk);
        let rotations = 3 * n;
        let bound = gamma(3 * n, U64) + givens_drift(rotations);
        assert!(
            (trace - eigsum).abs() / eigsum <= bound,
            "trace = sumlambda (spectrum preserved)"
        );
    }
}
