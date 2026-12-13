use super::tests::RECURRENCES;
use super::*;
use crate::error::RslabError;
use crate::sparse::csc::CscMatrix;
use crate::test_constants::{recomputed_residual, U64};
use num_complex::Complex;
type C = Complex<f64>;

fn clustered(distinct: usize, copies: usize) -> CscMatrix<C> {
    let n = distinct * copies;
    let idx: Vec<usize> = (0..n).collect();
    let values: Vec<C> = (0..n)
        .map(|i| C::new(1.0 + (i / copies) as f64, 0.5))
        .collect();
    CscMatrix::from_triplets(n, &idx, &idx, &values).unwrap()
}

fn system(a: &CscMatrix<C>) -> (Vec<C>, Vec<C>) {
    let x: Vec<C> = (0..a.n)
        .map(|i| C::new(1.0 + (i as f64 * 0.37).sin(), (i as f64 * 0.11).cos()))
        .collect();
    let mut b = vec![C::default(); a.n];
    a.symv(&x, &mut b);
    (x, b)
}

#[test]
fn cocg_cocr_from_the_solution_take_no_iteration() {
    let a = clustered(4, 3);
    let (x, b) = system(&a);
    let settings = crate::KrylovSettings::default().with_tol(1e-10);
    let mut abs_ax = vec![0.0; a.n];
    crate::refine::RefineOperator::apply_abs(&a, &x, &mut abs_ax);
    let two = |v: &mut dyn Iterator<Item = f64>| v.map(|t| t * t).sum::<f64>().sqrt();
    let b_norm = two(&mut b.iter().map(|v| v.norm()));
    let abs_norm = two(&mut (0..a.n).map(|i| b[i].norm() + abs_ax[i]));
    let rounding = recomputed_residual(0.0, b_norm, abs_norm, a.n, 1, U64) / b_norm;
    for (method, solve) in RECURRENCES {
        let res = solve(&a, &b, &NoPreconditioner, &settings, Some(&x)).unwrap();
        assert_eq!(res.iters, 0, "{method}");
        assert!(
            res.converged && res.final_res <= rounding,
            "{method}: {}",
            res.final_res
        );
        assert_eq!(res.x, x, "{method}");
    }
}

#[test]
fn cocg_cocr_from_a_nearby_solution_take_fewer_iterations() {
    let copies = 3;
    let a = clustered(4, copies);
    let (x, b) = system(&a);
    let settings = crate::KrylovSettings::default().with_tol(1e-10);
    let near: Vec<C> = (0..a.n)
        .map(|i| if i < copies { x[i] * 1.01 } else { x[i] })
        .collect();
    for (method, solve) in RECURRENCES {
        let cold = solve(&a, &b, &NoPreconditioner, &settings, None).unwrap();
        let warm = solve(&a, &b, &NoPreconditioner, &settings, Some(&near)).unwrap();
        assert!(cold.converged && warm.converged, "{method}");
        assert!(
            warm.iters < cold.iters,
            "{method}: {} from the nearby solution, {} from zero",
            warm.iters,
            cold.iters
        );
    }
}

#[test]
fn closure_warm_start_converges_immediately() {
    let n = 40;
    let s = 2;
    let a = |i: usize, j: usize| -> C {
        if i == j {
            C::new(4.0 + i as f64 * 0.01, 0.5)
        } else {
            C::new(0.3 / (1.0 + (i as f64 - j as f64).abs()), -0.1)
        }
    };
    let apply = |x: &[C], y: &mut [C], cols: usize| {
        for c in 0..cols {
            for i in 0..n {
                let mut acc = C::new(0.0, 0.0);
                for j in 0..n {
                    acc += a(i, j) * x[j + c * n];
                }
                y[i + c * n] = acc;
            }
        }
    };
    let op = FnOperator::new(n, apply);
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

    let cold = gmres_block(
        &op,
        &b,
        s,
        &ident,
        &crate::KrylovSettings::default()
            .with_tol(1e-10)
            .with_max_iter(500)
            .with_restart(30),
        None,
        None,
    )
    .expect("cold");
    assert!(cold.iters > 3, "cold solve trivial: {}", cold.iters);

    let warm = gmres_block(
        &op,
        &b,
        s,
        &ident,
        &crate::KrylovSettings::default()
            .with_tol(1e-10)
            .with_max_iter(500)
            .with_restart(30),
        Some(&xs),
        None,
    )
    .expect("warm");
    assert_eq!(warm.iters, 0, "exact seed must converge immediately");
    assert_eq!(warm.x, xs);

    let near: Vec<C> = xs.iter().map(|v| v * C::new(1.001, 0.0)).collect();
    let warm2 = gmres_block(
        &op,
        &b,
        s,
        &ident,
        &crate::KrylovSettings::default()
            .with_tol(1e-10)
            .with_max_iter(500)
            .with_restart(30),
        Some(&near),
        None,
    )
    .expect("warm2");
    assert!(
        warm2.iters < cold.iters,
        "near seed not faster: {} vs {}",
        warm2.iters,
        cold.iters
    );
}
