//! The LDL^T factor reports its growth (`NumericReport::growth`), and the
//! backward error of a solve without refinement stays within the bound that
//! the growth gives ([`ldlt_backward_error`]). The growth does not depend on
//! the thread count where the factor does not.
//!
//! The constructed matrices are `[[I, B], [B^T, C]]` with `B` of ones on
//! some columns of the trailing block, factored in the given order with the
//! narrowest panel, so that a panel ends between the two rows of a pair and
//! its last column sees no other entry of its column. The first is the
//! matrix of #372: after the unit pivots the trailing block is `[[d, 1], [1,
//! 0]] / 8` (after the one-pass scaling), whose 1x1 pivot `d / 8` a test of
//! the last column of a panel accepts. The second places a zero diagonal at
//! the last column of a panel and its mate at the first of the next,
//! factored with a pivot floor. The grids are factored with the default
//! settings.

pub mod common;

use common::backward_error;
use common::constants::{ldlt_backward_error, U64, UC64};
use rslab::matgen::{fem, stencil};
use rslab::{CscMatrix, LdltSolver, Scalar, Settings};
use std::sync::Arc;

const PANEL: usize = 8;
const THREADS: [usize; 3] = [1, 2, 8];

fn bordered(
    lead: usize,
    trail: usize,
    ones: &[usize],
    c: &[(usize, usize, f64)],
) -> CscMatrix<f64> {
    let n = lead + trail;
    let (mut r, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..lead {
        r.push(j);
        k.push(j);
        v.push(1.0);
        for &t in ones {
            r.push(lead + t);
            k.push(j);
            v.push(1.0);
        }
    }
    for &(i, j, x) in c {
        r.push(lead + i);
        k.push(lead + j);
        v.push(x);
    }
    CscMatrix::from_triplets(n, &r, &k, &v).unwrap()
}

fn identity_order(n: usize, panel: Option<usize>) -> Settings {
    let mut s = Settings::default().with_permutation(Arc::from((0..n).collect::<Vec<_>>()));
    if let Some(nb) = panel {
        s.tuning.kernels.panel_nb = nb;
    }
    s
}

fn growth_of<T: Scalar>(f: &LdltSolver<T>) -> f64 {
    let g = f.diagnostics().numeric.growth;
    g.expect("the LDL^T factor reports its growth")
}

fn growth_bounds_error<T: Scalar>(a: &CscMatrix<T>, s: &Settings, u: f64) -> (f64, f64) {
    let b: Vec<T> = (0..a.n)
        .map(|i| T::from_real(((7 * i) % 13) as f64 - 6.0))
        .collect();
    let runs: Vec<(f64, Vec<T>, f64)> = THREADS
        .iter()
        .map(|&t| {
            common::on(t, || {
                let f = LdltSolver::factor(a, s).unwrap();
                let g = growth_of(&f);
                let x = f.solve(&b).unwrap();
                let omega = backward_error(a, &x, &b);
                let bound = ldlt_backward_error(a.n, u, g);
                assert!(
                    omega <= bound,
                    "{t} threads: backward error {omega:.2e} above {bound:.2e} of growth {g:.2e}"
                );
                (g, x, omega)
            })
        })
        .collect();
    let (g1, x1, omega1) = &runs[0];
    for (&t, (g, x, _)) in THREADS.iter().zip(&runs) {
        if x == x1 {
            assert_eq!(
                g.to_bits(),
                g1.to_bits(),
                "the same factor at {t} threads reports growth {g:e} against {g1:e} at one"
            );
        }
    }
    (*g1, *omega1)
}

#[test]
fn a_pivot_accepted_on_the_rows_of_its_panel_bounds_the_error_by_its_growth() {
    let d = 1e-10;
    let a = bordered(7, 2, &[0, 1], &[(0, 0, 7.0 + d), (1, 0, 8.0), (1, 1, 7.0)]);
    growth_bounds_error(&a, &identity_order(a.n, Some(PANEL)), U64);
    growth_bounds_error(&a, &identity_order(a.n, None), U64);
}

#[test]
fn a_zero_diagonal_pair_across_a_panel_edge_bounds_the_error_by_its_growth() {
    let pair = [
        (0, 0, 0.0),
        (1, 0, 1.0),
        (1, 1, 9.0),
        (2, 1, 8.0),
        (2, 2, 9.0),
    ];
    let a = bordered(7, 3, &[1, 2], &pair);
    let floor = 1e-8;
    let mut s = identity_order(a.n, Some(PANEL));
    s.pivoting = Settings::preconditioner(floor).pivoting;
    growth_bounds_error(&a, &s, U64);
}

#[test]
fn grids_bound_the_error_by_their_growth() {
    let opts = stencil::StencilOpts::default();
    let s = Settings::default();
    let side = 12;
    let laplace = stencil::laplacian::<f64>(&[side, side, side], &opts);
    growth_bounds_error(&laplace, &s, U64);
    let k2 = num_complex::Complex::new(2.0, 0.0);
    let helmholtz = stencil::helmholtz(&[side, side, side], k2, &opts);
    growth_bounds_error(&helmholtz, &s, UC64);
    let saddle_side = 8;
    for beta in [1e-2, 1e-4] {
        let saddle = fem::saddle_point::<f64>(&[saddle_side; 3], beta);
        growth_bounds_error(&saddle, &s, U64);
    }
}
