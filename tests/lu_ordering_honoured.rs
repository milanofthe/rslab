//! `LuSolver::factor(a, opts)` and `LdltSolver::factor(a, opts)` must analyze
//! with the caller's ordering setting rather than silently defaulting to AMD.

pub mod common;

use common::grid::{grid2d_general, grid2d_lower};
use num_complex::Complex;
use rslab::{LdltSolver, LuSolver, OrderingMethod, Settings};

#[test]
fn factor_honours_the_ordering_in_the_settings() {
    let off = Complex::new(-1.0, 0.0);
    let a = grid2d_general(60, Complex::new(4.0, 0.1), off, off, off, off);
    let fill = |m: OrderingMethod| {
        LuSolver::factor(&a, &Settings::exact().with_ordering(m))
            .unwrap()
            .factor_nnz()
    };
    let (amd, nd, rcm) = (
        fill(OrderingMethod::Amd),
        fill(OrderingMethod::MetisND),
        fill(OrderingMethod::Rcm),
    );
    // https://github.com/milanofthe/rslab/issues/294
    assert!(
        rcm > amd * 3 / 2 && rcm > nd * 3 / 2,
        "RCM should fill far above AMD and ND: amd {amd} nd {nd} rcm {rcm}"
    );
    assert_ne!(amd, rcm);

    let sym = grid2d_lower(60, 4.0f64, -1.0);
    let sym_fill = |m: OrderingMethod| {
        LdltSolver::factor(&sym, &Settings::exact().with_ordering(m))
            .unwrap()
            .factor_nnz()
    };
    let (amd, rcm) = (sym_fill(OrderingMethod::Amd), sym_fill(OrderingMethod::Rcm));
    assert!(
        rcm > amd * 3 / 2,
        "RCM should fill far above AMD on LDLT: amd {amd} rcm {rcm}"
    );
}
