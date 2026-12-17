//! A factor of the demoted matrix preconditions a full-precision iteration:
//! the analysis is shared across precisions, the block apply solves all
//! columns at once, and refinement against the full-precision matrix
//! recovers its accuracy.

pub mod common;

use common::backward_error;
use common::constants::{recomputed_residual, solve_backward_error, U64};
use common::grid::{grid2d_general, grid2d_lower};
use num_complex::Complex64;
use rslab::{
    gmres_block, BackwardError, Factorization, KrylovSettings, LdltSymbolic, LuSymbolic,
    MixedPrecision, Preconditioner, RefineOperator, RefinePolicy, Scalar, Settings,
};

fn residual<T: Scalar>(a: &dyn RefineOperator<T>, x: &[T], b: &[T]) -> (f64, f64) {
    let mut ax = vec![T::zero(); b.len()];
    a.apply(x, &mut ax);
    let mut abs_ax = vec![0.0; b.len()];
    a.apply_abs(x, &mut abs_ax);
    let r: f64 = ax
        .iter()
        .zip(b)
        .map(|(&p, &q)| (p - q).magnitude_sq())
        .sum();
    let s: f64 = abs_ax
        .iter()
        .zip(b)
        .map(|(&p, &q)| (p + q.magnitude()).powi(2))
        .sum();
    (r.sqrt(), s.sqrt())
}

#[test]
fn block_gmres_with_a_single_precision_lu_reaches_double_accuracy() {
    let c = Complex64::new;
    let off = c(-1.0, 0.1);
    let a = grid2d_general(40, c(4.0, 0.5), off, off * 0.9, off, off * 0.9);
    let n = a.n;
    let opts = Settings::default();
    let sym = LuSymbolic::analyze(&a, &opts).unwrap();
    let m = MixedPrecision::new(sym.factor(&a.demoted(), &opts).unwrap());
    let nrhs = 3;
    let b: Vec<Complex64> = (0..n * nrhs)
        .map(|i| c((i % 7) as f64 - 3.0, 0.5))
        .collect();

    let mut z = vec![Complex64::default(); n * nrhs];
    m.apply_block(&b, &mut z, nrhs, n).unwrap();
    for col in 0..nrhs {
        let zc = Factorization::solve(&m, &b[col * n..(col + 1) * n]).unwrap();
        let scale = zc.iter().map(|v| v.norm()).fold(0.0, f64::max);
        for (a, b) in z[col * n..(col + 1) * n].iter().zip(&zc) {
            assert!((a - b).norm() <= 1e-5 * scale);
        }
    }

    let settings = KrylovSettings::default().with_tol(1e-10);
    let res = gmres_block(&a, &b, nrhs, &m, &settings, None, None).unwrap();
    assert!(res.converged);
    let row_len = 5;
    for col in 0..nrhs {
        let (x, bc) = (&res.x[col * n..(col + 1) * n], &b[col * n..(col + 1) * n]);
        let (rn, abs_norm) = residual(&a, x, bc);
        let bn = bc.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
        assert!(
            rn <= recomputed_residual(settings.tol, bn, abs_norm, n, row_len, U64),
            "column {col}: {}",
            rn / bn
        );
    }
}

#[test]
fn refinement_against_the_double_matrix_recovers_double_accuracy() {
    let policy = RefinePolicy {
        max_steps: 10,
        target: 1e-14,
        measure: BackwardError::Normwise,
        ..Default::default()
    };
    let a = grid2d_lower(40, 4.5f64, -1.0);
    let n = a.n;
    let sym = LdltSymbolic::analyze(&a, &Settings::default()).unwrap();
    let m = MixedPrecision::new(sym.factor(&a.demoted(), &Settings::default()).unwrap());
    let b: Vec<f64> = (0..n).map(|i| (i % 5) as f64 - 2.0).collect();
    let once = Factorization::solve(&m, &b).unwrap();
    let (x, outcome) = m.solve_refined(&a, &b, &policy).unwrap();
    let row_len = 5;
    assert!(
        backward_error(&a, &once, &b) > solve_backward_error(n, U64),
        "one single-precision solve"
    );
    assert!(outcome.certified, "refined: {outcome:?}");
    let omega = backward_error(&a, &x, &b);
    assert!(
        omega <= recomputed_residual(policy.target, 1.0, 1.0, n, row_len, U64),
        "refined: {omega:e}, {outcome:?}"
    );
    assert_eq!(f64::promote(1.5f64.demote()), 1.5);
}
