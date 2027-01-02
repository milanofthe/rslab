use super::*;
use crate::numeric::settings::Settings;
use crate::scalar::Scalar;
use crate::sparse::csc::CscMatrix;
use crate::symbolic::OrderingMethod;
use crate::test_constants::{solve_backward_error, U64, UC64};
use crate::test_grid::{grid2d_lower, tridiag_lower};
use crate::test_residual::backward_error;
use num_complex::Complex;

fn c64(re: f64, im: f64) -> Complex<f64> {
    Complex::new(re, im)
}

fn two_by_two<T: Scalar>(f: &LdltSolver<T>) -> usize {
    f.diagnostics().numeric.two_by_two.unwrap_or(0)
}

#[test]
fn deep_chain_tree_does_not_overflow_stack() {
    let a = tridiag_lower(20_000, 4.0f64, -1.0);
    for threads in [1, 4] {
        let s = Settings::default().tuned(|t| t.amalgamation.nemin = 1);
        let f = crate::test_pool::on(threads, || LdltSolver::factor(&a, &s))
            .expect("deep chain factors without overflow");
        assert_eq!(f.n(), a.n);
    }
}

#[test]
fn ldlt_orderings_and_sparse_solves_real_and_complex() {
    let a = grid2d_lower(14, 6.0f64, -1.0);
    let b: Vec<f64> = (0..a.n).map(|i| (i % 5) as f64 - 2.0).collect();
    for ord in [OrderingMethod::Rcm, OrderingMethod::Auto] {
        let x = LdltSolver::factor(&a, &Settings::default().with_ordering(ord))
            .unwrap()
            .solve(&b)
            .unwrap();
        assert!(
            backward_error(&a, &x, &b) <= solve_backward_error(a.n, U64),
            "{ord:?}"
        );
    }

    let tr = tridiag_lower(20, 4.0f64, -1.0);
    let bt: Vec<f64> = (0..tr.n).map(|i| i as f64 - 9.5).collect();
    let xt = LdltSolver::factor(&tr, &Settings::default())
        .unwrap()
        .solve(&bt)
        .unwrap();
    assert!(backward_error(&tr, &xt, &bt) <= solve_backward_error(tr.n, U64));

    let ctr = tridiag_lower(16, c64(4.0, 0.5), c64(-1.0, 0.1));
    let bct: Vec<_> = (0..ctr.n)
        .map(|i| c64(i as f64 - 7.5, 1.0 - i as f64))
        .collect();
    let xct = LdltSolver::factor(&ctr, &Settings::default())
        .unwrap()
        .solve(&bct)
        .unwrap();
    assert!(backward_error(&ctr, &xct, &bct) <= solve_backward_error(ctr.n, UC64));

    let cg = grid2d_lower(12, c64(4.0, 0.5), c64(-1.0, 0.1));
    let bcg: Vec<_> = (0..cg.n).map(|i| c64((i % 11) as f64 - 5.0, 1.0)).collect();
    let xcg = LdltSolver::factor(&cg, &Settings::default())
        .unwrap()
        .solve(&bcg)
        .unwrap();
    assert!(backward_error(&cg, &xcg, &bcg) <= solve_backward_error(cg.n, UC64));
}

#[test]
fn indefinite_2x2_and_grids_real_and_complex() {
    let a2 = CscMatrix::<f64>::from_triplets(2, &[0, 1], &[0, 0], &[0.0, 1.0]).unwrap();
    let f2 = LdltSolver::factor(&a2, &Settings::default()).unwrap();
    assert!(two_by_two(&f2) > 0);
    assert_eq!(
        (
            f2.inertia().positive,
            f2.inertia().negative,
            f2.inertia().zero
        ),
        (1, 1, 0)
    );
    let b2 = [1.0f64, -2.0];
    assert!(backward_error(&a2, &f2.solve(&b2).unwrap(), &b2) <= solve_backward_error(2, U64));

    let ar = grid2d_lower(10, 0.5f64, -1.0);
    let br: Vec<f64> = (0..ar.n).map(|i| (i % 7) as f64 - 3.0).collect();
    let fr = LdltSolver::factor(&ar, &Settings::default()).unwrap();
    assert!(
        two_by_two(&fr) > 0
            && fr.inertia().negative > 0
            && fr.inertia().positive + fr.inertia().negative == ar.n
    );
    assert!(backward_error(&ar, &fr.solve(&br).unwrap(), &br) <= solve_backward_error(ar.n, U64));

    let ac = grid2d_lower(9, c64(0.4, 0.3), c64(-1.0, 0.1));
    let bc: Vec<_> = (0..ac.n).map(|i| c64((i % 5) as f64 - 2.0, 0.5)).collect();
    let fc = LdltSolver::factor(&ac, &Settings::default()).unwrap();
    assert!(two_by_two(&fc) > 0 && fc.inertia().total() == ac.n);
    assert!(backward_error(&ac, &fc.solve(&bc).unwrap(), &bc) <= solve_backward_error(ac.n, UC64));
}

#[test]
fn dense_fronts_blocked_multi_panel_real_and_complex() {
    let n = 100;
    let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..n {
        for i in j..n {
            rows.push(i);
            cols.push(j);
            vals.push(if i == j {
                n as f64 + 1.0
            } else {
                ((i + 2 * j) % 5) as f64 - 2.0
            });
        }
    }
    let ar = CscMatrix::<f64>::from_triplets(n, &rows, &cols, &vals).unwrap();
    let br: Vec<f64> = (0..n).map(|i| (i % 7) as f64 - 3.0).collect();
    let xr = LdltSolver::factor(&ar, &Settings::default())
        .unwrap()
        .solve(&br)
        .unwrap();
    assert!(backward_error(&ar, &xr, &br) <= solve_backward_error(n, U64));

    let cvals: Vec<_> = rows
        .iter()
        .zip(&cols)
        .map(|(&i, &j)| {
            if i == j {
                c64(n as f64, 1.0)
            } else {
                c64(((i + 3 * j) % 5) as f64 - 2.0, 0.2)
            }
        })
        .collect();
    let ac = CscMatrix::from_triplets(n, &rows, &cols, &cvals).unwrap();
    let bc = vec![c64(1.0, 0.5); n];
    let xc = LdltSolver::factor(&ac, &Settings::default())
        .unwrap()
        .solve(&bc)
        .unwrap();
    assert!(backward_error(&ac, &xc, &bc) <= solve_backward_error(n, UC64));
}

#[test]
fn static_pivot_perturbation_rescues_singular_only() {
    let sing = CscMatrix::from_triplets(
        3,
        &[0, 2, 1],
        &[0, 0, 1],
        &[c64(2.0, 1.0), c64(-1.0, 0.3), c64(0.0, 0.0)],
    )
    .unwrap();
    assert!(LdltSolver::factor(&sing, &Settings::default()).is_err());

    let opts = Settings::preconditioner(1e-8);
    let fs = LdltSolver::factor(&sing, &opts).unwrap();
    assert!(fs.n_perturbed() >= 1);
    let xs = fs.solve(&[c64(1.0, 0.0); 3]).unwrap();
    assert!(xs.iter().all(|v| v.norm().is_finite()));

    let reg = tridiag_lower(16, c64(4.0, 0.5), c64(-1.0, 0.1));
    assert_eq!(LdltSolver::factor(&reg, &opts).unwrap().n_perturbed(), 0);
}

#[test]
fn two_by_two_inertia_and_min_sv_handle_zero_and_extreme_scales() {
    use super::bunch_kaufman::classify_2x2_inertia;
    use super::solver::two_by_two_min_sv;
    use crate::scaling::ScalingStrategy;
    use crate::test_constants::gamma;

    let huge = 1.0e200_f64;
    let tiny = 1.0e-200_f64;
    assert_eq!(classify_2x2_inertia(0.0_f64, 0.0, 0.0), (0, 0, 2));
    assert_eq!(classify_2x2_inertia(2.0_f64, 2.0, 2.0), (1, 0, 1));
    assert_eq!(classify_2x2_inertia(-2.0_f64, 2.0, -2.0), (0, 1, 1));
    assert_eq!(classify_2x2_inertia(0.0_f64, huge, 0.0), (1, 1, 0));
    assert_eq!(classify_2x2_inertia(0.0_f64, tiny, 0.0), (1, 1, 0));
    assert_eq!(
        classify_2x2_inertia(2.0 * huge, huge, 2.0 * huge),
        (2, 0, 0)
    );
    assert_eq!(
        classify_2x2_inertia(-2.0 * tiny, tiny, -2.0 * tiny),
        (0, 2, 0)
    );

    assert_eq!(two_by_two_min_sv(0.0_f64, 0.0, 0.0), 0.0);
    assert_eq!(two_by_two_min_sv(2.0_f64, 2.0, 2.0), 0.0);
    for s in [huge, tiny] {
        let sv_diag = two_by_two_min_sv(3.0 * s, s, 3.0 * s);
        assert!((sv_diag - 2.0 * s).abs() <= gamma(4, U64) * (2.0 * s));

        let sv_off = two_by_two_min_sv(0.0, s, 0.0);
        assert!((sv_off - s).abs() <= gamma(4, U64) * s);

        let sv_c = two_by_two_min_sv(c64(0.0, s), c64(s, 0.0), c64(0.0, s));
        let want_c = std::f64::consts::SQRT_2 * s;
        assert!((sv_c - want_c).abs() <= gamma(4, UC64) * want_c);
    }

    let big = 1.0e100_f64;
    let a = CscMatrix::<f64>::from_triplets(2, &[0, 1], &[0, 0], &[0.0, big]).unwrap();
    let opts = Settings::default().with_scaling(ScalingStrategy::Identity);
    let f = LdltSolver::factor(&a, &opts).unwrap();
    assert_eq!(
        (f.inertia().positive, f.inertia().negative, f.inertia().zero),
        (1, 1, 0)
    );
    let mp = f.diagnostics().numeric.min_pivot.unwrap();
    assert!(mp.is_finite() && (mp - big).abs() <= gamma(4, U64) * big);
}

#[test]
fn ldlt_scaling_without_clone_and_early_front_release() {
    use crate::scaling::ScalingStrategy;

    let ar = grid2d_lower(10, 4.5_f64, -1.0);
    let br: Vec<f64> = (0..ar.n).map(|i| ((i * 5) % 11) as f64 - 5.0).collect();
    let sym_r = LdltSymbolic::analyze(&ar, &Settings::default()).unwrap();
    let ext = vec![0.5_f64; ar.n];
    for strat in [
        ScalingStrategy::InfNorm,
        ScalingStrategy::Mc64Symmetric,
        ScalingStrategy::External(ext.clone()),
    ] {
        let f = sym_r
            .factor(&ar, &Settings::default().with_scaling(strat))
            .unwrap();
        assert!(
            backward_error(&ar, &f.solve(&br).unwrap(), &br) <= solve_backward_error(ar.n, U64)
        );
    }
    assert!(matches!(
        sym_r.factor(
            &ar,
            &Settings::default().with_scaling(ScalingStrategy::External(vec![1.0; ar.n - 1])),
        ),
        Err(crate::RslabError::InvalidInput(_))
    ));

    let ac = grid2d_lower(10, c64(4.5, 0.4), c64(-1.0, 0.1));
    let bc: Vec<_> = (0..ac.n)
        .map(|i| c64(((i * 7) % 9) as f64 - 4.0, 0.5))
        .collect();
    let sym_c = LdltSymbolic::analyze(&ac, &Settings::default()).unwrap();
    for strat in [
        ScalingStrategy::InfNorm,
        ScalingStrategy::Mc64Symmetric,
        ScalingStrategy::External(ext),
    ] {
        let f = sym_c
            .factor(&ac, &Settings::default().with_scaling(strat))
            .unwrap();
        assert!(
            backward_error(&ac, &f.solve(&bc).unwrap(), &bc) <= solve_backward_error(ac.n, UC64)
        );
    }

    let wide = grid2d_lower(70, 4.5_f64, -1.0);
    let bw: Vec<f64> = (0..wide.n).map(|i| ((i * 3) % 13) as f64 - 6.0).collect();
    let early_opts = Settings::default()
        .with_ordering(OrderingMethod::MetisND)
        .tuned(|t| {
            t.kernels.fork_min_flops = 0;
            t.kernels.par_gemm = 0;
        });
    let sym_w = LdltSymbolic::analyze(&wide, &early_opts).unwrap();
    assert!(sym_w
        .front_dims()
        .iter()
        .any(|&(ncol, _)| ncol >= crate::constants::PANEL_BLOCK));
    let plan1 = crate::test_pool::on(1, || sym_w.memory_plan::<f64>(&early_opts, 1));
    let (plan4, fw) = crate::test_pool::on(4, || {
        let plan = sym_w.memory_plan::<f64>(&early_opts, 1);
        let solver = sym_w.factor(&wide, &early_opts).unwrap();
        (plan, solver)
    });
    assert!(plan4.factor_peak_bytes > plan1.factor_peak_bytes);
    assert!(plan4.factor_bytes >= fw.heap_bytes());
    assert!(
        backward_error(&wide, &fw.solve(&bw).unwrap(), &bw) <= solve_backward_error(wide.n, U64)
    );
}

/// Symmetric indefinite 2D grid whose diagonals are tiny (`diag`) compared to
/// off-diagonal couplings, with a deterministic seed perturbing off-diagonals
/// so supernodes have weak local diagonals and stable pivots in ancestors.
fn sym_off_diagonal_pivots(m: usize, diag: f64, seed: u64) -> CscMatrix<f64> {
    let n = m * m;
    let mut rng = crate::rng::Rng::new(seed);
    let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    for y in 0..m {
        for x in 0..m {
            let i = y * m + x;
            rows.push(i);
            cols.push(i);
            vals.push(if (x + y) % 2 == 0 { diag } else { 2.0 });
            if x + 1 < m {
                let r = rng.unit();
                rows.push(i + 1);
                cols.push(i);
                vals.push(if r < 0.5 { -0.5 - r } else { r });
            }
            if y + 1 < m {
                let r = rng.unit();
                rows.push(i + m);
                cols.push(i);
                vals.push(if r < 0.5 { -0.5 - r } else { r });
            }
        }
    }
    CscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap()
}

#[test]
fn delayed_pivots_stability_determinism_memory_and_fallback() {
    use crate::scaling::ScalingStrategy;
    use crate::sparse::rhs::SparseRhs;

    let s_on = Settings::default()
        .with_delayed_pivots(true)
        .with_scaling(ScalingStrategy::Identity);
    let s_off = Settings::default()
        .with_delayed_pivots(false)
        .with_scaling(ScalingStrategy::Identity);

    // Explicit threshold with delayed pivoting produces no ignored-setting warnings.
    let s_custom = s_on.clone().with_pivot_threshold(0.02);
    assert!(
        LdltSolver::factor(&sym_off_diagonal_pivots(12, 1e-8, 5), &s_custom)
            .unwrap()
            .diagnostics()
            .warnings
            .is_empty()
    );

    let a = sym_off_diagonal_pivots(24, 1e-10, 3);
    let b: Vec<f64> = (0..a.n).map(|i| ((i * 7 % 13) as f64) - 6.0).collect();
    let confined = LdltSolver::factor(&a, &s_off).unwrap();
    assert_eq!(confined.diagnostics().numeric.delayed, Some(0));
    let delayed = LdltSolver::factor(&a, &s_on).unwrap();
    assert!(
        delayed.diagnostics().warnings.is_empty(),
        "unexpected warnings: {:?}",
        delayed.diagnostics().warnings
    );
    let dn = delayed.diagnostics().numeric;
    assert!(dn.delayed.unwrap() > 0);
    let bound = solve_backward_error(a.n, U64);
    assert!(backward_error(&a, &delayed.solve(&b).unwrap(), &b) <= bound);
    assert!(backward_error(&a, &confined.solve(&b).unwrap(), &b) > bound);

    // Port matrix on a delayed LDL^T factor agrees with dense B^T X.
    let port_cols: Vec<Vec<(usize, f64)>> = (0..12)
        .map(|k| vec![(k * 17 % a.n, 1.0), ((k * 31 + 5) % a.n, -0.5)])
        .collect();
    let rhs = SparseRhs::from_columns(a.n, &port_cols).unwrap();
    let z = delayed.port_matrix(&rhs).unwrap();
    let x_dense = delayed.solve_many(&rhs.to_dense(), rhs.ncols()).unwrap();
    let z_ref = rhs.transpose_times(&x_dense, rhs.ncols()).unwrap();
    let z_scale = z_ref.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let z_diff = z
        .iter()
        .zip(&z_ref)
        .map(|(p, q)| (p - q).abs())
        .fold(0.0f64, f64::max);
    assert!(z_diff <= bound * z_scale.max(1.0) * (a.n as f64));

    // Zero-diagonal bipartite saddle split across supernodes fails confined,
    // succeeds with delayed pivoting.
    let saddle = sym_off_diagonal_pivots(12, 0.0, 7);
    let bs: Vec<f64> = (0..saddle.n).map(|i| (i % 5) as f64 - 2.0).collect();
    assert!(LdltSolver::factor(&saddle, &s_off).is_err());
    let fs = LdltSolver::factor(&saddle, &s_on).unwrap();
    assert!(fs.diagnostics().numeric.delayed.unwrap() > 0);
    assert!(
        backward_error(&saddle, &fs.solve(&bs).unwrap(), &bs)
            <= solve_backward_error(saddle.n, U64)
    );

    // Allowance overflow cleanly falls back to non-delayed factorization.
    let sym = LdltSymbolic::analyze(&a, &s_on).unwrap();
    let pools = super::bunch_kaufman::BkPools::new();
    let with = super::factor::factor_numeric_with_growth(
        sym.symbolic_analysis(),
        &a,
        None,
        &s_on,
        1.0,
        None,
        &pools,
    )
    .unwrap();
    let dropped = super::factor::factor_numeric_with_growth(
        sym.symbolic_analysis(),
        &a,
        None,
        &s_on,
        1e-9,
        None,
        &pools,
    )
    .unwrap();
    assert!(
        with.delayed > 0 && !with.delays_dropped && dropped.delays_dropped && dropped.delayed == 0
    );

    // Thread determinism, memory plan, and refactor.
    let run = |t: usize| {
        let f = crate::test_pool::on(t, || LdltSolver::factor(&a, &s_on).unwrap());
        (f.solve(&b).unwrap(), f.diagnostics().numeric.delayed)
    };
    let ((x1, d1), (x4, d4), (x4b, _)) = (run(1), run(4), run(4));
    assert!(d1.unwrap() > 0 && d1 == d4);
    assert!(x1.iter().zip(&x4).all(|(p, q)| p.to_bits() == q.to_bits()));
    assert!(x4.iter().zip(&x4b).all(|(p, q)| p.to_bits() == q.to_bits()));

    let plan = sym.memory_plan::<f64>(&s_on, 1);
    let mut fr = sym.factor(&a, &s_on).unwrap();
    assert!(plan.factor_bytes >= fr.heap_bytes());
    sym.refactor(&a, &s_on, &mut fr).unwrap();
    assert!(fr
        .solve(&b)
        .unwrap()
        .iter()
        .zip(&x1)
        .all(|(p, q)| p.to_bits() == q.to_bits()));

    // Complex symmetric with delayed pivoting.
    let a16 = sym_off_diagonal_pivots(16, 1e-8, 9);
    let z_map = |v: f64, i: usize| c64(v, 0.25 * v * ((i % 3) as f64 - 1.0));
    let ac = CscMatrix {
        n: a16.n,
        col_ptr: a16.col_ptr.clone(),
        row_idx: a16.row_idx.clone(),
        values: a16
            .values
            .iter()
            .enumerate()
            .map(|(i, &v)| z_map(v, i))
            .collect(),
    };
    let bc: Vec<_> = (0..ac.n).map(|i| z_map(1.0 + (i % 4) as f64, i)).collect();
    let fc = LdltSolver::factor(&ac, &s_on).unwrap();
    assert!(fc.diagnostics().numeric.delayed.unwrap() > 0);
    assert!(backward_error(&ac, &fc.solve(&bc).unwrap(), &bc) <= solve_backward_error(ac.n, UC64));

    // Single precision accuracy improvement over confined Bunch-Kaufman.
    let a32 = CscMatrix {
        n: a16.n,
        col_ptr: a16.col_ptr,
        row_idx: a16.row_idx,
        values: a16.values.iter().map(|&v| v as f32).collect(),
    };
    let b32: Vec<f32> = (0..a32.n).map(|i| (i % 4) as f32 - 1.5).collect();
    let r0 = backward_error(
        &a32,
        &LdltSolver::factor(&a32, &s_off)
            .unwrap()
            .solve(&b32)
            .unwrap(),
        &b32,
    );
    let r1 = backward_error(
        &a32,
        &LdltSolver::factor(&a32, &s_on)
            .unwrap()
            .solve(&b32)
            .unwrap(),
        &b32,
    );
    assert!(r1 < 0.1 * r0, "f32 delayed {r1:.1e} vs confined {r0:.1e}");
}
