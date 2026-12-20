//! The memory plan predicts, before any numeric work, the heap the factor
//! will hold and what the first factorization adds to the analysis; both are
//! checked here against the heap the built objects report.

use num_complex::Complex64;
use rslab::{KluSymbolic, LdltSymbolic, LuSymbolic, MemoryPlan, Scalar, Settings};

pub mod common;
use common::grid::{grid2d_general, grid2d_lower};

fn close(what: &str, predicted: u64, actual: u64, tol: f64) {
    assert!(
        predicted >= actual && predicted as f64 <= actual as f64 * (1.0 + tol),
        "{what}: predicted {predicted} is not within {tol} above the built {actual}"
    );
}

fn check_plan(what: &str, plan: &MemoryPlan, factor_bytes: u64, sym_bytes: u64) {
    close(
        &format!("{what} factor"),
        plan.factor_bytes,
        factor_bytes,
        0.01,
    );
    close(
        &format!("{what} analysis"),
        plan.analysis_bytes + plan.analysis_growth_bytes,
        sym_bytes,
        0.01,
    );
}

fn check_all<T: Scalar>() {
    let opts = Settings::default();
    let sym_a = grid2d_lower::<T>(60, T::from_real(4.5), T::from_real(-1.0));
    let sym = LdltSymbolic::analyze(&sym_a, &opts).unwrap();
    let plan = sym.memory_plan::<T>(&opts, 3);
    let f = sym.factor(&sym_a, &opts).unwrap();
    check_plan("ldlt", &plan, f.heap_bytes(), sym.heap_bytes());
    assert!(plan.peak_bytes() >= plan.resident_bytes() + plan.solve_bytes);
    assert_eq!((plan.threads, plan.nrhs), (4, 3));
    assert_eq!(sym.memory_plan::<T>(&opts, 1).analysis_growth_bytes, 0);

    let full_a = grid2d_general::<T>(
        60,
        T::from_real(4.5),
        T::from_real(-1.0),
        T::from_real(-0.9),
        T::from_real(-1.0),
        T::from_real(-0.9),
    );
    let lu_sym = LuSymbolic::analyze(&full_a, &opts).unwrap();
    let lu_plan = lu_sym.memory_plan::<T>(&opts, 1);
    let lu_f = lu_sym.factor(&full_a, &opts).unwrap();
    check_plan("lu", &lu_plan, lu_f.heap_bytes(), lu_sym.heap_bytes());

    let klu_sym = KluSymbolic::analyze(&full_a, &opts).unwrap();
    let klu_plan = klu_sym.memory_plan::<T>(&opts, 1);
    let klu_f = klu_sym.factor(&full_a, &opts).unwrap();
    close(
        "klu factor",
        klu_plan.factor_bytes,
        klu_f.heap_bytes(),
        0.01,
    );
    assert_eq!(klu_plan.analysis_bytes, klu_sym.heap_bytes());
}

#[test]
fn plans_match_the_built_factors() {
    common::on(4, || {
        check_all::<f64>();
        check_all::<Complex64>();
    });
}

#[test]
fn scratch_grows_with_the_workers() {
    let opts = Settings::default();
    let a = grid2d_lower::<f64>(60, 4.5, -1.0);
    let sym = LdltSymbolic::analyze(&a, &opts).unwrap();
    let at = |t: usize| common::on(t, || sym.memory_plan::<f64>(&opts, 1));
    let (one, many) = (at(1), at(16));
    assert!(many.factor_peak_bytes > one.factor_peak_bytes);
    assert_eq!(many.factor_bytes, one.factor_bytes);

    let early_opts = Settings::default()
        .with_ordering(rslab::OrderingMethod::MetisND)
        .tuned(|t| {
            t.kernels.fork_min_flops = 0;
            t.kernels.par_gemm = 0;
        });
    let wide_sym = grid2d_lower::<f64>(70, 4.5, -1.0);
    let ldlt_sym = LdltSymbolic::analyze(&wide_sym, &early_opts).unwrap();
    let ldlt_one = common::on(1, || ldlt_sym.memory_plan::<f64>(&early_opts, 1));
    let ldlt_four = common::on(4, || ldlt_sym.memory_plan::<f64>(&early_opts, 1));
    assert!(ldlt_four.factor_peak_bytes > ldlt_one.factor_peak_bytes);
    assert_eq!(ldlt_four.factor_bytes, ldlt_one.factor_bytes);

    let wide_gen = grid2d_general::<f64>(70, 4.5, -1.0, -0.9, -1.0, -0.9);
    let lu_sym = LuSymbolic::analyze(&wide_gen, &early_opts).unwrap();
    let lu_one = common::on(1, || lu_sym.memory_plan::<f64>(&early_opts, 1));
    let lu_four = common::on(4, || lu_sym.memory_plan::<f64>(&early_opts, 1));
    assert!(lu_four.factor_peak_bytes > lu_one.factor_peak_bytes);
    assert_eq!(lu_four.factor_bytes, lu_one.factor_bytes);
}
