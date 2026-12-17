use super::tests::{residual_norms, RECURRENCES};
use super::*;
use crate::error::RslabError;
use crate::sparse::csc::CscMatrix;
use crate::test_constants::{recomputed_residual, U64};
use num_complex::Complex;
type C = Complex<f64>;

#[test]
fn cocg_cocr_warm_start_exact_and_nearby() {
    let (distinct, copies) = (4, 3);
    let n = distinct * copies;
    let idx: Vec<usize> = (0..n).collect();
    let values: Vec<C> = (0..n)
        .map(|i| C::new(1.0 + (i / copies) as f64, 0.5))
        .collect();
    let a = CscMatrix::from_triplets(n, &idx, &idx, &values).unwrap();
    let x: Vec<C> = (0..n)
        .map(|i| C::new(1.0 + (i as f64 * 0.37).sin(), (i as f64 * 0.11).cos()))
        .collect();
    let mut b = vec![C::default(); n];
    a.symv(&x, &mut b);
    let settings = KrylovSettings::default().with_tol(1e-10);
    let (_, abs_norm, b_norm) = residual_norms(&a, &x, &b);
    let rounding = recomputed_residual(0.0, b_norm, abs_norm, n, 1, U64) / b_norm;
    let near: Vec<C> = (0..n)
        .map(|i| if i < copies { x[i] * 1.01 } else { x[i] })
        .collect();

    for (method, solve) in RECURRENCES {
        let exact = solve(&a, &b, &NoPreconditioner, &settings, Some(&x)).unwrap();
        assert_eq!(exact.iters, 0, "{method}");
        assert!(
            exact.converged && exact.final_res <= rounding && exact.x == x,
            "{method}"
        );

        let cold = solve(&a, &b, &NoPreconditioner, &settings, None).unwrap();
        let warm = solve(&a, &b, &NoPreconditioner, &settings, Some(&near)).unwrap();
        assert!(
            cold.converged && warm.converged && warm.iters < cold.iters,
            "{method}"
        );
    }
}

#[test]
fn closure_warm_start_converges_immediately() {
    let (n, s) = (40, 2);
    let op = FnOperator::new(n, |x: &[C], y: &mut [C], cols: usize| {
        for c in 0..cols {
            for i in 0..n {
                let mut acc = C::new(0.0, 0.0);
                for j in 0..n {
                    let aij = if i == j {
                        C::new(4.0 + i as f64 * 0.01, 0.5)
                    } else {
                        C::new(0.3 / (1.0 + (i as f64 - j as f64).abs()), -0.1)
                    };
                    acc += aij * x[j + c * n];
                }
                y[i + c * n] = acc;
            }
        }
    });
    let ident = FnPreconditioner::new(
        |r: &[C], z: &mut [C], _s: usize| -> Result<(), RslabError> {
            z.copy_from_slice(r);
            Ok(())
        },
    );
    let xs: Vec<C> = (0..n * s)
        .map(|k| C::new((k as f64 * 0.37).sin(), (k as f64 * 0.11).cos()))
        .collect();
    let mut b = vec![C::new(0.0, 0.0); n * s];
    op.apply_block(&xs, &mut b, s);
    let settings = KrylovSettings::default()
        .with_tol(1e-10)
        .with_max_iter(500)
        .with_restart(30);

    let cold = gmres_block(&op, &b, s, &ident, &settings, None, None).unwrap();
    let warm = gmres_block(&op, &b, s, &ident, &settings, Some(&xs), None).unwrap();
    let near: Vec<C> = xs.iter().map(|v| v * C::new(1.001, 0.0)).collect();
    let warm2 = gmres_block(&op, &b, s, &ident, &settings, Some(&near), None).unwrap();
    assert!(cold.iters > 3 && warm.iters == 0 && warm.x == xs && warm2.iters < cold.iters);
}
