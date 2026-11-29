//! The finite roots of dense pencils and the log-determinant against the
//! values their diagonal structure gives exactly.

pub mod common;

use common::constants::{eig_backward_error, eigenvalue_error, LIBM_ULP, U64};
use num_complex::Complex;
use rslab::dense::{log_abs_det, pencil_roots};

type C = Complex<f64>;

const ROOT_MAX: f64 = 1e15;

fn diagonal(d: &[f64]) -> Vec<C> {
    let n = d.len();
    let mut a = vec![C::new(0.0, 0.0); n * n];
    for (i, &v) in d.iter().enumerate() {
        a[i * n + i] = C::new(v, 0.0);
    }
    a
}

fn root_bound(s: f64, n: usize, a_norm: f64) -> f64 {
    let dmu = U64 / s.abs() + eigenvalue_error(n, 1.0, eig_backward_error(n, U64) * a_norm);
    s * s * dmu + U64 * s.abs()
}

#[test]
fn a_diagonal_pencil_has_its_quotients_as_roots() {
    let a = [1.0, 2.0, 4.0];
    let (m, n) = (diagonal(&a), diagonal(&[1.0; 3]));
    let mut roots: Vec<f64> = (pencil_roots(&m, &n, 3, ROOT_MAX, false).unwrap())
        .iter()
        .map(|r| {
            assert_eq!(r.sigma, 0.0, "the first band resolves all three");
            assert_eq!(r.s.im, 0.0, "a real diagonal pencil has real roots");
            r.s.re
        })
        .collect();
    roots.sort_by(f64::total_cmp);
    assert_eq!(roots.len(), 3);
    for (got, want) in roots.iter().zip([-4.0, -2.0, -1.0]) {
        let bound = root_bound(want, 3, 1.0);
        assert!(
            (got - want).abs() <= bound,
            "{got} against {want} within {bound:e}: the reduction M^-1 N is diagonal with each \
             entry within one rounding of 1 / a, its eigenvalues within the Schur form's \
             backward error (a normal matrix, Bauer-Fike), ds = s^2 dmu, one more rounding"
        );
    }
}

#[test]
fn a_singular_n_leaves_one_root_at_infinity() {
    let (m, n) = (diagonal(&[1.0; 3]), diagonal(&[1.0, 1.0, 0.0]));
    let roots = pencil_roots(&m, &n, 3, ROOT_MAX, true).unwrap();
    assert_eq!(
        roots.len(),
        2,
        "det(M + s N) = (1 + s)^2 has two finite roots"
    );
    for r in &roots {
        let bound = root_bound(-1.0, 3, 1.0);
        assert!(
            (r.s - C::new(-1.0, 0.0)).norm() <= bound,
            "{} within {bound:e}",
            r.s
        );
        assert!(
            r.vectors.is_some(),
            "asked for, each root has its eigenvectors"
        );
    }
}

#[test]
fn the_log_determinant_is_the_sum_of_the_pivot_logarithms() {
    let a = [2.0, 1.0, 1.0, 3.0].map(|v| C::new(v, 0.0));
    let got = log_abs_det(&a, 2);
    let want = 5f64.ln();
    let terms = 2f64.ln() + 2.5f64.ln();
    let bound = LIBM_ULP * (terms + want) + U64 * got.abs();
    assert!(
        (got - want).abs() <= bound,
        "the pivots 2 and 2.5 are exact, each logarithm within an ulp, the sum rounds once: \
         {got} against ln 5 = {want} within {bound:e}"
    );
    let singular = [1.0, 2.0, 2.0, 4.0].map(|v| C::new(v, 0.0));
    assert_eq!(log_abs_det(&singular, 2), f64::NEG_INFINITY);
}
