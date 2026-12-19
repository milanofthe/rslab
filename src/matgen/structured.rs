//! Banded and arrow/KKT generators - direct control over fill (bandwidth) and the
//! symmetric-indefinite saddle-point structure that exercises Bunch-Kaufman 2x2
//! pivoting.

use crate::scalar::Scalar;
use crate::sparse::csc::CscMatrix;
use crate::sparse::layout::Triplets;

use super::{build_sym_triplets, diag_loaded_triplets, Rng};

/// Symmetric **banded** SPD matrix: random off-diagonals within `bandwidth`, with
/// each diagonal set to its row's absolute off-diagonal sum plus `alpha`. Strict
/// diagonal dominance => SPD; `alpha` is the conditioning knob (small => ill).
pub fn banded<T: Scalar>(n: usize, bandwidth: usize, alpha: f64, seed: u64) -> CscMatrix<T> {
    let bw = bandwidth.max(1);
    let t = diag_loaded_triplets(n, alpha, true, seed, |rng, push| {
        for j in 0..n {
            for i in (j + 1)..(j + 1 + bw).min(n) {
                push(i, j, rng.range(-1.0, 1.0));
            }
        }
    });
    build_sym_triplets(n, &t)
}

/// **Arrow / bordered KKT** saddle-point matrix (symmetric **indefinite**):
/// `[[A11, B^T], [B, -C]]` with a tridiagonal SPD interior `A11` of size
/// `n - border`, a dense coupling `B` (the `border` arrow rows), and a small
/// negative `(2,2)` block - so the system is genuinely indefinite and drives 2x2
/// pivots. `border` sets the (dense) border width; `gamma` the `(2,2)` regulariser.
pub fn arrow<T: Scalar>(n: usize, border: usize, gamma: f64, seed: u64) -> CscMatrix<T> {
    let mut rng = Rng::new(seed);
    let interior = n.saturating_sub(border).max(1);
    let mut t = Triplets::default();
    for j in 0..interior {
        t.push(j, j, T::from_real(2.0));
        if j + 1 < interior {
            t.push(j + 1, j, T::from_real(-1.0));
        }
    }
    for j in 0..interior {
        for r in interior..n {
            t.push(r, j, T::from_real(rng.range(-1.0, 1.0)));
        }
    }
    for r in interior..n {
        t.push(r, r, T::from_real(-gamma));
    }
    build_sym_triplets(n, &t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn banded_is_diagonally_dominant_spd() {
        let a = banded::<f64>(50, 3, 0.5, 1);
        assert_eq!(a.n, 50);
        for (j, cols) in a.col_ptr.windows(2).enumerate() {
            let (lo, hi) = (cols[0], cols[1]);
            let diag = a.values[lo..hi]
                .iter()
                .zip(&a.row_idx[lo..hi])
                .find(|(_, &r)| r == j)
                .map(|(&v, _)| v)
                .unwrap();
            assert!(diag > 0.0, "positive diagonal");
        }
    }

    #[test]
    fn arrow_has_negative_border_and_is_indefinite_shaped() {
        let a = arrow::<f64>(20, 4, 0.01, 1);
        assert_eq!(a.n, 20);
        for (r, cols) in a.col_ptr.windows(2).enumerate().skip(16) {
            let (lo, hi) = (cols[0], cols[1]);
            let diag = a.values[lo..hi]
                .iter()
                .zip(&a.row_idx[lo..hi])
                .find(|(_, &rr)| rr == r)
                .map(|(&v, _)| v)
                .unwrap();
            assert!(diag < 0.0, "border (2,2) block is negative => indefinite");
        }
    }
}
