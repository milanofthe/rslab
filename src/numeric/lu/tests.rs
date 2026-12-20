use super::factor::factor_general_lu_numeric;
use super::solver::*;
use crate::numeric::krylov::Factorization;
use crate::numeric::settings::Settings;
use crate::numeric::supernodal::Li;
use crate::scalar::Scalar;
use crate::scaling::ScalingStrategy;
use crate::sparse::general::GeneralCsc;
use crate::test_constants::{
    fixed_refinement, forward_error, gamma, solve_backward_error, varah_condition, U64, UC32, UC64,
};
use crate::test_grid::{
    grid2d_general, shifted_scaled_grid, tridiag_general, tridiag_lower, unsymmetric_holes,
};
use crate::test_residual::backward_error;
use num_complex::Complex;

fn c64(re: f64, im: f64) -> Complex<f64> {
    Complex::new(re, im)
}

fn componentwise(a: &GeneralCsc<f64>, x: &[f64], b: &[f64]) -> f64 {
    let mut r = b.to_vec();
    let mut d: Vec<f64> = b.iter().map(|v| v.abs()).collect();
    for j in 0..a.n {
        for k in a.col_ptr[j]..a.col_ptr[j + 1] {
            r[a.row_idx[k]] -= a.values[k] * x[j];
            d[a.row_idx[k]] += a.values[k].abs() * x[j].abs();
        }
    }
    r.iter()
        .zip(&d)
        .map(|(ri, di)| if *di > 0.0 { ri.abs() / di } else { 0.0 })
        .fold(0.0, f64::max)
}

fn magnitudes<T: Scalar>(a: &GeneralCsc<T>) -> Vec<(usize, usize, f64)> {
    (0..a.n)
        .flat_map(|j| {
            (a.col_ptr[j]..a.col_ptr[j + 1])
                .map(move |k| (a.row_idx[k], j, a.values[k].magnitude()))
        })
        .collect()
}

// https://github.com/milanofthe/rslab/issues/288
#[test]
fn lu_matching_and_iterated_equilibration() {
    let a = shifted_scaled_grid(40);
    let n = a.n;
    let b: Vec<f64> = (0..n).map(|i| ((i * 31) % 17) as f64 - 8.0).collect();
    let opts = Settings::default();
    let s = LuSolver::factor(&a, &opts).unwrap();
    assert_eq!(s.diagnostics().decisions.scaling, "Mc64RowMatching");
    let x = s.solve(&b).unwrap();
    assert!(componentwise(&a, &x, &b) <= solve_backward_error(n, U64));
    let s0 = LuSolver::factor(&a, &opts.with_matching(false));
    assert!(s0.is_err() || s0.unwrap().diagnostics().decisions.scaling == "TwoSidedRowCol");

    let m = 40usize;
    let rs = |i: usize| 10f64.powi(((i * 7919) % 13) as i32 - 6);
    let cs = |j: usize| 10f64.powi(((j * 104729) % 13) as i32 - 6);
    let mut g = grid2d_general(m, 4.0, -0.6, -1.4, -1.0, -1.0);
    for j in 0..g.n {
        for k in g.col_ptr[j]..g.col_ptr[j + 1] {
            g.values[k] *= rs(g.row_idx[k]) * cs(j);
        }
    }
    let p_opts = Settings::preconditioner(1e-6).with_matching(false);
    assert!(matches!(
        p_opts.pivoting.on_zero_pivot,
        crate::ZeroPivotAction::PerturbToEps { .. }
    ));
    let one = LuSolver::factor(&g, &p_opts).unwrap();
    assert_eq!(one.diagnostics().decisions.scaling, "TwoSidedRowCol");
    assert!(one.perturbations().len() > 10);
    assert!(componentwise(&g, &one.solve(&b).unwrap(), &b) > solve_backward_error(n, U64));

    let ruiz =
        LuSolver::factor(&g, &p_opts.clone().with_scaling(ScalingStrategy::InfNorm)).unwrap();
    assert_eq!(ruiz.diagnostics().decisions.scaling, "TwoSidedRuiz");
    assert!(ruiz.diagnostics().warnings.is_empty() && ruiz.perturbations().is_empty());
    assert!(componentwise(&g, &ruiz.solve(&b).unwrap(), &b) <= solve_backward_error(n, U64));

    let mut matched = p_opts.with_matching(true);
    matched.tuning.negligible_diagonal = 2.0;
    let sm = LuSolver::factor(&g, &matched).unwrap();
    assert_eq!(sm.diagnostics().decisions.scaling, "Mc64RowMatching");
    assert_eq!(
        sm.solve(&b).unwrap(),
        LuSolver::factor(&g, &matched.with_scaling(ScalingStrategy::InfNorm))
            .unwrap()
            .solve(&b)
            .unwrap()
    );
}

#[test]
fn lu_solves_real_complex_f32_and_pivoting_knobs() {
    let a = tridiag_general(20, 4.0f64, -1.0, -2.0);
    let b: Vec<f64> = (0..a.n).map(|i| i as f64 - 9.5).collect();
    let f = LuSolver::factor(&a, &Settings::default()).unwrap();
    assert!(backward_error(&a, &f.solve(&b).unwrap(), &b) <= solve_backward_error(a.n, U64));
    let nrhs = 5;
    let bm: Vec<f64> = (0..a.n * nrhs).map(|k| (k % 7) as f64 - 3.0).collect();
    let xm = f.solve_many(&bm, nrhs).unwrap();
    for col in 0..nrhs {
        let xc = f.solve(&bm[col * a.n..(col + 1) * a.n]).unwrap();
        assert_eq!(&xm[col * a.n..(col + 1) * a.n], &xc[..]);
    }

    let small_diag = grid2d_general(
        6,
        c64(0.3, 0.05),
        c64(2.0, 0.3),
        c64(1.5, -0.2),
        c64(1.8, 0.1),
        c64(2.2, 0.4),
    );
    let bc: Vec<_> = (0..small_diag.n)
        .map(|i| c64((i % 5) as f64 - 2.0, 1.0))
        .collect();
    let fc = LuSolver::factor(&small_diag, &Settings::default()).unwrap();
    assert!(
        backward_error(&small_diag, &fc.solve(&bc).unwrap(), &bc)
            <= solve_backward_error(small_diag.n, UC64)
    );

    let dom = grid2d_general(
        7,
        c64(12.0, 1.0),
        c64(-1.0, 0.2),
        c64(-1.3, -0.1),
        c64(-1.1, 0.3),
        c64(-0.9, 0.15),
    );
    let bd: Vec<_> = (0..dom.n).map(|i| c64((i % 5) as f64 - 2.0, 1.0)).collect();
    for u in [0.0f64, 0.1, 0.5, 1.0] {
        let fd = LuSolver::factor(&dom, &Settings::default().with_pivot_threshold(u)).unwrap();
        assert!(
            backward_error(&dom, &fd.solve(&bd).unwrap(), &bd) <= solve_backward_error(dom.n, UC64)
        );
    }
    assert_eq!(
        Settings::default()
            .with_pivot_threshold(5.0)
            .pivoting
            .threshold,
        Some(1.0)
    );
    assert_eq!(
        Settings::default()
            .with_pivot_threshold(-2.0)
            .pivoting
            .threshold,
        Some(0.0)
    );

    let c32 = |re: f32, im: f32| Complex::<f32>::new(re, im);
    let a32 = grid2d_general(
        10,
        c32(20.0, 2.0),
        c32(-1.0, 0.2),
        c32(-2.0, 0.1),
        c32(-1.5, 0.3),
        c32(-0.5, 0.4),
    );
    let b32: Vec<_> = (0..a32.n).map(|i| c32((i % 5) as f32 - 2.0, 1.0)).collect();
    let f32s = LuSolver::factor(&a32, &Settings::default()).unwrap();
    assert!(
        backward_error(&a32, &f32s.solve(&b32).unwrap(), &b32) <= solve_backward_error(a32.n, UC32)
    );
}

// https://github.com/milanofthe/rslab/issues/288
#[test]
fn lu_block_solve_is_the_single_solve_to_rounding() {
    let mut rng = crate::rng::Rng::new(12345);
    let mut rnd = move || rng.range(-0.5, 0.5);
    let mut g2 = grid2d_general(
        60,
        c64(4.5, 0.0),
        c64(-1.0, 0.0),
        c64(-1.0, 0.0),
        c64(-1.0, 0.0),
        c64(-1.0, 0.0),
    );
    for v in &mut g2.values {
        *v += c64(0.3 * rnd(), 0.2 * rnd());
    }
    let g3_r = crate::test_grid::grid3d_conv(24);
    let g3 = GeneralCsc {
        n: g3_r.n,
        col_ptr: g3_r.col_ptr,
        row_idx: g3_r.row_idx,
        values: g3_r
            .values
            .iter()
            .map(|&v| c64(v + 0.3 * rnd(), 0.2 * rnd()))
            .collect(),
    };
    for a in [g2, g3] {
        let solver = LuSolver::factor(&a, &Settings::default()).unwrap();
        for nrhs in [2usize, 3, 5] {
            let b: Vec<_> = (0..a.n * nrhs).map(|_| c64(rnd(), rnd())).collect();
            let x = solver.solve_many(&b, nrhs).unwrap();
            for col in 0..nrhs {
                let bc = &b[col * a.n..(col + 1) * a.n];
                let xc = solver.solve(bc).unwrap();
                let omega = backward_error(&a, &x[col * a.n..(col + 1) * a.n], bc)
                    .max(backward_error(&a, &xc, bc));
                assert!(
                    omega <= solve_backward_error(a.n, UC64),
                    "n {} nrhs {nrhs} col {col}: {omega:e}",
                    a.n
                );
            }
        }
    }
}

#[test]
fn lu_phased_static_reuse_and_given_ordering() {
    let base = grid2d_general(
        8,
        c64(1.0, 0.0),
        c64(-1.0, 0.2),
        c64(-1.0, 0.2),
        c64(-1.0, 0.2),
        c64(-1.0, 0.2),
    );
    let analysis = LuSymbolic::analyze(&base, &Settings::default()).unwrap();
    assert_eq!(analysis.n(), base.n);
    let b: Vec<_> = (0..base.n).map(|i| c64(i as f64 - 4.0, 0.7)).collect();
    let static_opts = Settings::default().with_pivot_threshold(0.0);
    for shift in [0.0, 2.5, -1.0] {
        let a = grid2d_general(
            8,
            c64(9.0 + shift, 1.0),
            c64(-1.0, 0.2),
            c64(-1.0, 0.2),
            c64(-1.0, 0.2),
            c64(-1.0, 0.2),
        );
        let phased = analysis.factor(&a, &Settings::default()).unwrap();
        let one_shot = LuSolver::factor(&a, &Settings::default()).unwrap();
        assert_eq!(phased.solve(&b).unwrap(), one_shot.solve(&b).unwrap());
        let sf = analysis.factor(&a, &static_opts).unwrap();
        let xs = sf
            .solve_refined(&a, &b, &crate::RefinePolicy::steps(2))
            .unwrap()
            .0;
        assert!(backward_error(&a, &xs, &b) <= fixed_refinement(a.n, UC64) + gamma(6, UC64));
    }

    let mut a = grid2d_general(12, 4.5f64, -1.0, -1.2, -1.0, -1.2);
    for j in 0..a.n {
        for k in a.col_ptr[j]..a.col_ptr[j + 1] {
            if a.row_idx[k] == j {
                a.values[k] += 0.01 * j as f64;
            }
        }
    }
    let o = Settings::default().with_matching(false);
    let s0 = LuSymbolic::analyze(&a, &o).unwrap();
    let f0 = s0.factor(&a, &o).unwrap();
    let o1 = o.clone().with_permutation(s0.permutation().into());
    let s1 = LuSymbolic::analyze(&a, &o1).unwrap();
    assert_eq!(s1.permutation(), s0.permutation());
    let f1 = s1.factor(&a, &o1).unwrap();
    let bf: Vec<f64> = (0..a.n).map(|i| (i % 5) as f64 - 2.0).collect();
    assert_eq!(
        (f1.factor_nnz(), f1.solve(&bf).unwrap()),
        (f0.factor_nnz(), f0.solve(&bf).unwrap())
    );
    let bad: Vec<usize> = (0..a.n).map(|i| i / 2).collect();
    assert!(LuSymbolic::analyze(&a, &o.with_permutation(bad.into())).is_err());
}

#[test]
fn exact_structure_matching_pattern_drop_and_transpose() {
    for (seed, matching) in [(7u64, false), (11, true), (13, true)] {
        let a = unsymmetric_holes(600, 3, seed, matching);
        let opts = Settings::default().with_matching(matching);
        let lusym = LuSymbolic::analyze(&a, &opts).unwrap();
        assert_eq!(lusym.has_matching(), matching);
        let (sym, _) = lusym.symb.sym_and_levels().unwrap();
        assert!(sym.pattern.col_ptr.is_empty() && sym.pattern.row_idx.is_empty());
        let num =
            factor_general_lu_numeric(&lusym, &a, &opts, 0.0, None, &super::node::LuPools::new())
                .unwrap();
        let sched = lusym.symb.ll_schedule().unwrap();
        let st = &lusym.structure;
        let (mut exact, mut symmetric, mut k) = (0usize, 0usize, 0usize);
        for (s, sn) in sym.supernodes.iter().enumerate() {
            if sn.ncol == 0 {
                continue;
            }
            let lk = &num.l.rows[num.l.row_ptr[k]..num.l.row_ptr[k + 1]];
            let uk = &num.ut.rows[num.ut.row_ptr[k]..num.ut.row_ptr[k + 1]];
            let (lrows, ucols) = (&st.rows_l(s)[sn.ncol..], &st.cols_u(s)[sn.ncol..]);
            assert!(lk.len() <= lrows.len());
            assert!(uk.iter().all(|&g| ucols.binary_search(&(g as Li)).is_ok()));
            exact += lrows.len() + ucols.len();
            symmetric += 2 * (sched.rows(s).len() - sn.ncol);
            k += 1;
        }
        assert!(exact < symmetric);
    }

    let opts = Settings::default();
    for holes in [false, true] {
        let a = unsymmetric_holes(500, 3, 9, holes);
        let lusym = LuSymbolic::analyze(&a, &opts).unwrap();
        assert_eq!(lusym.has_matching(), holes, "holes = {holes}");
        let s = lusym.factor(&a, &opts).unwrap();
        let b: Vec<f64> = (0..a.n).map(|i| ((i * 7) % 11) as f64 - 5.0).collect();
        let x = s.solve_transpose(&b).unwrap();
        assert!(backward_error(&a.transpose(), &x, &b) <= solve_backward_error(a.n, U64));
        let f: &dyn Factorization<f64> = &s;
        assert_eq!(f.solve_transpose(&b).unwrap(), x);
    }

    let ac = grid2d_general(
        30,
        c64(4.0, 0.3),
        c64(-1.2, 0.1) * c64(0.5, 0.4),
        c64(-1.2, 0.1),
        c64(-0.7, -0.2) * c64(0.5, 0.4),
        c64(-0.7, -0.2),
    );
    let sc = LuSolver::factor(
        &ac,
        &Settings::default().with_ordering(crate::OrderingMethod::MetisND),
    )
    .unwrap();
    let bc: Vec<_> = (0..ac.n).map(|i| c64((i % 5) as f64 - 2.0, 1.0)).collect();
    assert!(
        backward_error(&ac.transpose(), &sc.solve_transpose(&bc).unwrap(), &bc)
            <= solve_backward_error(ac.n, UC64)
    );
}

#[test]
fn every_direct_solver_is_a_factorization() {
    use crate::{KluSolver, LdltSolver};
    let n = 200;
    let lower = tridiag_lower(n, 4.0f64, -1.0);
    let full = tridiag_general(n, 4.0f64, -1.0, -1.0);
    let s = Settings::default();
    let solvers: Vec<Box<dyn Factorization<f64>>> = vec![
        Box::new(LdltSolver::factor(&lower, &s).unwrap()),
        Box::new(LuSolver::factor(&full, &s).unwrap()),
        Box::new(KluSolver::factor(&full, &s).unwrap()),
    ];
    let b: Vec<f64> = (0..2 * n).map(|i| (i % 9) as f64 - 4.0).collect();
    let reference = solvers[0].solve_many(&b, 2).unwrap();
    let cond = varah_condition(n, magnitudes(&full));
    let solved = forward_error(cond, solve_backward_error(n, U64));
    let refined = forward_error(cond, crate::constants::REFINE_TARGET);
    let xnorm = reference.iter().fold(0.0f64, |m, v| m.max(v.abs())) / (1.0 - solved);
    for (k, f) in solvers.iter().enumerate() {
        assert_eq!((f.n(), f.n_perturbed()), (n, 0));
        let x = f.solve_many(&b, 2).unwrap();
        assert!(x
            .iter()
            .zip(&reference)
            .all(|(p, q)| (p - q).abs() <= 2.0 * solved * xnorm));
        let (xr, out) = f
            .solve_refined(&full, &b[..n], &crate::RefinePolicy::default())
            .unwrap();
        assert!(out.certified && (xr[0] - x[0]).abs() <= (solved + refined) * xnorm);
        assert_eq!(f.diagnostics().solves.calls, if k == 0 { 3 } else { 2 });
    }
}

fn off_diagonal_pivots(k: usize, diag: f64, seed: u64) -> GeneralCsc<f64> {
    let mut rng = crate::rng::Rng::new(seed);
    let mut a = grid2d_general(k, 2.0, -1.0, -1.0, -1.0, -1.0);
    for j in 0..a.n {
        let (r0, c0) = (j / k, j % k);
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            if a.row_idx[p] == j {
                a.values[p] = if (r0 + c0) % 2 == 0 { diag } else { 2.0 };
            } else {
                let x = rng.unit();
                a.values[p] = if x < 0.5 { -0.5 - x } else { x };
            }
        }
    }
    a
}

fn unsymmetric_off_diagonal_pivots(k: usize, diag: f64, seed: u64) -> GeneralCsc<f64> {
    let g = off_diagonal_pivots(k, diag, seed);
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..g.n {
        for p in g.col_ptr[j]..g.col_ptr[j + 1] {
            let i = g.row_idx[p];
            if !(i < j && (i + j).is_multiple_of(3)) {
                r.push(i);
                c.push(j);
                v.push(g.values[p]);
            }
        }
    }
    GeneralCsc::from_triplets(g.n, &r, &c, &v).unwrap()
}

#[test]
fn delayed_pivots_stability_determinism_memory_and_fallback() {
    let s_on = Settings::default().with_delayed_pivots(true);
    let s_off = Settings::default().with_delayed_pivots(false);

    let a = off_diagonal_pivots(24, 1e-9, 3);
    let b: Vec<f64> = (0..a.n).map(|i| ((i * 7 % 13) as f64) - 6.0).collect();
    let confined = LuSolver::factor(&a, &s_off).unwrap();
    let forced = confined.diagnostics().numeric.forced.unwrap();
    assert_eq!(confined.diagnostics().numeric.delayed, Some(0));
    assert!(forced > 0);
    let delayed = LuSolver::factor(&a, &s_on).unwrap();
    let dn = delayed.diagnostics().numeric;
    assert!(dn.delayed.unwrap() > 0 && dn.forced.unwrap() < forced);
    let bound = solve_backward_error(a.n, U64);
    assert!(backward_error(&a, &delayed.solve(&b).unwrap(), &b) <= bound);
    assert!(backward_error(&a, &confined.solve(&b).unwrap(), &b) > bound);
    assert!(backward_error(&a.transpose(), &delayed.solve_transpose(&b).unwrap(), &b) <= bound);

    let lusym = LuSymbolic::analyze(&a, &s_on).unwrap();
    let pools = super::node::LuPools::new();
    let with = factor_general_lu_numeric(&lusym, &a, &s_on, 1.0, None, &pools).unwrap();
    let dropped = factor_general_lu_numeric(&lusym, &a, &s_on, 1e-9, None, &pools).unwrap();
    assert!(
        with.delayed > 0 && !with.delays_dropped && dropped.delays_dropped && dropped.delayed == 0
    );

    let a30 = off_diagonal_pivots(30, 1e-9, 5);
    let b30: Vec<f64> = (0..a30.n).map(|i| (i % 5) as f64 - 2.0).collect();
    let run = |t: usize| {
        let f = crate::test_pool::on(t, || LuSolver::factor(&a30, &s_on).unwrap());
        (f.solve(&b30).unwrap(), f.diagnostics().numeric.delayed)
    };
    let ((x1, d1), (x4, d4), (x4b, _)) = (run(1), run(4), run(4));
    assert!(d1.unwrap() > 0 && d1 == d4);
    let b30_err = solve_backward_error(a30.n, U64);
    assert!(
        backward_error(&a30, &x1, &b30) <= b30_err && backward_error(&a30, &x4, &b30) <= b30_err
    );
    assert!(x4.iter().zip(&x4b).all(|(p, q)| p.to_bits() == q.to_bits()));

    let sym30 = LuSymbolic::analyze(&a30, &s_on).unwrap();
    let plan = sym30.memory_plan::<f64>(&s_on, 1);
    let mut f30 = sym30.factor(&a30, &s_on).unwrap();
    assert!(plan.factor_bytes >= f30.heap_bytes());
    sym30.refactor(&a30, &s_on, &mut f30).unwrap();
    assert!(f30
        .solve(&b30)
        .unwrap()
        .iter()
        .zip(&x1)
        .all(|(p, q)| p.to_bits() == q.to_bits()));

    let a20 = off_diagonal_pivots(20, 1e-7, 9);
    let z = |v: f64, i: usize| c64(v, 0.25 * v * ((i % 3) as f64 - 1.0));
    let ac = GeneralCsc {
        n: a20.n,
        col_ptr: a20.col_ptr.clone(),
        row_idx: a20.row_idx.clone(),
        values: a20
            .values
            .iter()
            .enumerate()
            .map(|(i, &v)| z(v, i))
            .collect(),
    };
    let bc: Vec<_> = (0..a20.n).map(|i| z(1.0 + (i % 4) as f64, i)).collect();
    let fc = LuSolver::factor(&ac, &s_on).unwrap();
    assert!(fc.diagnostics().numeric.delayed.unwrap() > 0);
    assert!(backward_error(&ac, &fc.solve(&bc).unwrap(), &bc) <= solve_backward_error(a20.n, UC64));

    let a32 = GeneralCsc {
        n: a20.n,
        col_ptr: a20.col_ptr,
        row_idx: a20.row_idx,
        values: a20.values.iter().map(|&v| v as f32).collect(),
    };
    let b32: Vec<f32> = (0..a32.n).map(|i| (i % 4) as f32 - 1.5).collect();
    let r0 = backward_error(
        &a32,
        &LuSolver::factor(&a32, &s_off).unwrap().solve(&b32).unwrap(),
        &b32,
    );
    let r1 = backward_error(
        &a32,
        &LuSolver::factor(&a32, &s_on).unwrap().solve(&b32).unwrap(),
        &b32,
    );
    assert!(r1 < 0.1 * r0, "f32 delayed {r1:.1e} vs confined {r0:.1e}");

    let au = unsymmetric_off_diagonal_pivots(26, 1e-9, 11);
    let bu: Vec<f64> = (0..au.n).map(|i| ((i * 5 % 11) as f64) - 5.0).collect();
    let fu = LuSolver::factor(&au, &s_on).unwrap();
    let du = fu.diagnostics().numeric;
    assert!(du.delayed.unwrap() > 0 && du.forced == Some(0));
    assert!(backward_error(&au, &fu.solve(&bu).unwrap(), &bu) <= solve_backward_error(au.n, U64));
}

#[test]
fn forked_update_and_parallel_row_passes() {
    let forked = |s: &Settings| {
        s.clone().tuned(|t| {
            t.kernels.fork_min_flops = 0;
            t.kernels.par_gemm = 0;
        })
    };
    let cases = [
        (
            unsymmetric_holes(600, 3, 7, false),
            Settings::default().with_matching(false),
        ),
        (
            unsymmetric_holes(600, 3, 11, true),
            Settings::default().with_matching(true),
        ),
        (
            unsymmetric_off_diagonal_pivots(26, 1e-9, 11),
            Settings::default().with_delayed_pivots(true),
        ),
    ];
    for (c, (a, s)) in cases.iter().enumerate() {
        let b: Vec<f64> = (0..a.n).map(|i| ((i * 7 % 13) as f64) - 6.0).collect();
        for (path, opts) in [("seq", s.clone()), ("forked", forked(s))] {
            let x = LuSolver::factor(a, &opts).unwrap().solve(&b).unwrap();
            assert!(
                backward_error(a, &x, &b) <= solve_backward_error(a.n, U64),
                "case {c} {path}"
            );
        }
    }

    use super::node::{deep_scale, deep_update};
    use crate::parallel::FreeTestPool;
    use rspool::{install, Pool};
    let run = crate::constants::LU_DEEP_ROWS;
    let (rows, cols) = (3 * run + run / 2, 16usize);
    let mut rng = crate::rng::Rng::new(7);
    let mut rnd = move || rng.range(-0.5, 0.5);
    let lrect: Vec<f64> = (0..rows * cols).map(|_| rnd()).collect();
    let kb = cols / 2;
    let u: Vec<f64> = (kb..cols).map(|_| rnd()).collect();
    let mut serial: Vec<f64> = (0..rows).map(|_| rnd()).collect();
    let mut parallel = serial.clone();
    let pinv = rnd();
    let wide = |f: &mut dyn FnMut()| {
        let pool = std::sync::Arc::new(FreeTestPool::new(4));
        install(pool.clone() as std::sync::Arc<dyn Pool>, f);
        pool.widest()
    };
    let top_s = deep_update(&lrect, rows, kb, &u, &mut serial, true, false);
    let mut top_p = 0.0;
    assert!(wide(&mut || top_p = deep_update(&lrect, rows, kb, &u, &mut parallel, true, true)) > 1);
    assert_eq!(top_s.to_bits(), top_p.to_bits());
    assert!(serial
        .iter()
        .zip(&parallel)
        .all(|(p, q)| p.to_bits() == q.to_bits()));
    deep_scale(&mut serial, pinv, false);
    assert!(wide(&mut || deep_scale(&mut parallel, pinv, true)) > 1);
    assert!(serial
        .iter()
        .zip(&parallel)
        .all(|(p, q)| p.to_bits() == q.to_bits()));
}

#[test]
fn force_accept_floor_uses_scaled_magnitudes() {
    let scale = 1.0e20_f64;
    let a = grid2d_general(8, 5.0 * scale, -scale, -scale, -scale, -scale);
    let b: Vec<f64> = (0..a.n).map(|i| ((i % 7) as f64 - 3.0) * scale).collect();
    let opts = Settings::default().with_zero_pivot(crate::ZeroPivotAction::ForceAccept);
    let f = LuSolver::factor(&a, &opts).unwrap();
    assert_eq!(f.n_perturbed(), 0);
    let x = f.solve(&b).unwrap();
    assert!(backward_error(&a, &x, &b) <= solve_backward_error(a.n, U64));

    let sing = GeneralCsc::from_triplets(
        3,
        &[0, 2, 0, 1, 2],
        &[0, 0, 2, 1, 2],
        &[4.0 * scale, -scale, -scale, 0.0, 4.0 * scale],
    )
    .unwrap();
    let fs = LuSolver::factor(&sing, &opts).unwrap();
    assert_eq!(fs.n_perturbed(), 1);
    let xs = fs.solve(&[scale, scale, scale]).unwrap();
    assert!(xs.iter().all(|v| v.is_finite()));
}

#[test]
fn lu_heap_bytes_counts_pivots_and_releases_early_fronts() {
    let a = grid2d_general(70, 4.5_f64, -1.0, -0.9, -1.0, -0.9);
    let b: Vec<f64> = (0..a.n).map(|i| ((i * 7) % 13) as f64 - 6.0).collect();
    let opts = Settings::default()
        .with_ordering(crate::OrderingMethod::MetisND)
        .tuned(|t| {
            t.kernels.fork_min_flops = 0;
            t.kernels.par_gemm = 0;
        });
    let sym = LuSymbolic::analyze(&a, &opts).unwrap();
    let (inner_sym, _) = sym.symb.sym_and_levels().unwrap();
    let sched = sym.symb.ll_schedule().unwrap();
    let plan1 = crate::test_pool::on(1, || sym.memory_plan::<f64>(&opts, 1));
    let (plan4, f) = crate::test_pool::on(4, || {
        let targets = super::node::early_targets_lu::<f64>(
            inner_sym,
            sched,
            &sym.structure,
            &opts.kernel().k,
            false,
        );
        assert!(!targets.is_empty());
        let plan = sym.memory_plan::<f64>(&opts, 1);
        let solver = sym.factor(&a, &opts).unwrap();
        (plan, solver)
    });
    assert!(plan4.factor_peak_bytes > plan1.factor_peak_bytes);
    assert!(plan4.factor_bytes >= f.heap_bytes());
    let x = f.solve(&b).unwrap();
    assert!(backward_error(&a, &x, &b) <= solve_backward_error(a.n, U64));

    let mut cloned = f.clone();
    let cloned_before = cloned.heap_bytes();
    assert!(f.heap_bytes() > cloned_before);
    crate::test_pool::on(4, || sym.refactor(&a, &opts, &mut cloned)).unwrap();
    assert!(cloned.heap_bytes() > cloned_before);
    assert!(plan4.factor_peak_bytes >= cloned.heap_bytes());
}
