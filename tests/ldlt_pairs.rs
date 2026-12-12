pub mod common;

use common::backward_error;
use common::constants::{solve_backward_error, U64};
use rslab::{AutoBackend, AutoSolver, GeneralCsc, Settings, SolveWork};

const SIDE: usize = 10;
const SOURCES: usize = 32;

fn sourced_grid() -> GeneralCsc<f64> {
    let nodes = SIDE * SIDE * SIDE;
    let n = nodes + 2 * SOURCES;
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    let mut conductance = |a: usize, b: usize, g: f64| {
        r.extend([a, b, a, b]);
        c.extend([a, b, b, a]);
        v.extend([g, g, -g, -g]);
    };
    for p in 0..nodes {
        for stride in [1, SIDE, SIDE * SIDE] {
            if (p / stride) % SIDE + 1 < SIDE {
                conductance(SOURCES + p, SOURCES + p + stride, 1e-3);
            }
        }
    }
    for s in 0..SOURCES {
        conductance(s, SOURCES + (s * 7919) % nodes, 1e-2);
    }
    for s in 0..SOURCES {
        let branch = SOURCES + nodes + s;
        r.extend([s, branch, branch]);
        c.extend([branch, s, branch]);
        v.extend([1.0, 1.0, 0.0]);
    }
    GeneralCsc::from_triplets(n, &r, &c, &v).unwrap()
}

#[test]
fn zero_diagonal_source_rows_factor_by_ldlt_in_their_pairs() {
    let a = sourced_grid();
    let s = AutoSolver::factor(&a, &Settings::default()).unwrap();
    assert_eq!(
        s.backend(),
        Some(AutoBackend::Ldlt),
        "every source row pairs with its node, so the symmetric matrix factors by LDL^T"
    );
    let b: Vec<f64> = (0..a.n)
        .map(|i| ((i * 37) % 101) as f64 / 101.0 - 0.5)
        .collect();
    let mut x = vec![0.0; a.n];
    s.solve_into(&b, &mut x, &mut SolveWork::new()).unwrap();
    let (omega, bound) = (backward_error(&a, &x, &b), solve_backward_error(a.n, U64));
    assert!(
        omega <= bound,
        "backward error {omega:.2e} above {bound:.2e}"
    );
}
