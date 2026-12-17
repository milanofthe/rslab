//! Column-renumbering amalgamation strategy tests.

pub mod common;

use common::grid::tridiag_lower;
use rslab::symbolic::SymbolicFactorization;
use rslab::{Amalgamation, AmalgamationStrategy, CscMatrix, OrderingMethod, Settings};

fn analyze(
    m: &CscMatrix<f64>,
    strategy: AmalgamationStrategy,
    nemin: usize,
) -> SymbolicFactorization {
    let settings = Settings::default()
        .with_ordering(OrderingMethod::Amd)
        .tuned(|t| {
            t.amalgamation = Amalgamation {
                nemin,
                strategy,
                ..Default::default()
            };
        });
    rslab::symbolic::analyze(m.n, &m.col_ptr, &m.row_idx, &settings).unwrap()
}

fn arrow_matrix(n: usize) -> CscMatrix {
    let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..n - 1 {
        rows.extend([j, n - 1]);
        cols.extend([j, j]);
        vals.extend([2.0, -1.0]);
    }
    rows.push(n - 1);
    cols.push(n - 1);
    vals.push((n - 1) as f64 + 0.5);
    CscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap()
}

#[test]
fn arrow_and_fan_collapse_under_renumber() {
    for (n, nemin) in [(8, 32), (33, 64)] {
        let m = arrow_matrix(n);
        let adj = analyze(&m, AmalgamationStrategy::Adjacency, nemin);
        assert!(adj.supernodes.len() >= 2, "n={n}: adjacency under-merges");
        let renum = analyze(&m, AmalgamationStrategy::Renumber, nemin);
        assert_eq!(renum.supernodes.len(), 1, "n={n}: renumber collapses to 1");
        assert_eq!(renum.supernodes[0].ncol, n);
    }
}

#[test]
fn tridiagonal_renumber_is_at_least_as_aggressive() {
    let m = tridiag_lower(8, 2.0, -1.0);
    let adj = analyze(&m, AmalgamationStrategy::Adjacency, 32);
    let renum = analyze(&m, AmalgamationStrategy::Renumber, 32);
    assert!(renum.supernodes.len() <= adj.supernodes.len());
    assert_eq!(adj.supernodes.iter().map(|s| s.ncol).sum::<usize>(), 8);
    assert_eq!(renum.supernodes.iter().map(|s| s.ncol).sum::<usize>(), 8);
}

#[test]
fn perm_is_valid_bijection_under_renumber() {
    for n in [4, 8, 33, 64] {
        let sym = analyze(&arrow_matrix(n), AmalgamationStrategy::Renumber, 32);
        let mut sorted = sym.perm.clone();
        sorted.sort();
        assert_eq!(sorted, (0..n).collect::<Vec<_>>(), "n={n}");
        for i in 0..n {
            assert_eq!(sym.perm[sym.perm_inv[i]], i);
            assert_eq!(sym.perm_inv[sym.perm[i]], i);
        }
    }
}
