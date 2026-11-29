//! The null space of sparse matrices with bounded entries against the null
//! spaces their structure and values give exactly.

use rslab::{null_space, Bounded, NullSpace};

fn formed(v: f64) -> Bounded {
    Bounded {
        val: v,
        err: f64::EPSILON * v.abs(),
    }
}

fn run(nrows: usize, ncols: usize, a: &[(usize, usize, f64)]) -> NullSpace {
    let e: Vec<_> = a.iter().map(|&(r, c, v)| (r, c, formed(v))).collect();
    null_space(nrows, ncols, &e)
}

fn matches(v: &[(usize, Bounded)], exact: &[f64]) {
    for (c, &want) in exact.iter().enumerate() {
        let got = (v.iter().find(|(j, _)| *j == c)).map_or(Bounded::exact(0.0), |e| e.1);
        assert!(
            (got.val - want).abs() <= got.err,
            "entry {c}: {} against {want}, stated within {:.3e}",
            got.val,
            got.err
        );
    }
}

#[test]
fn a_regular_matrix_has_no_null_space() {
    let k = run(2, 2, &[(0, 0, 2.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 3.0)]);
    assert!(k.free.is_empty());
}

#[test]
fn a_zero_column_is_its_own_null_vector() {
    let k = run(2, 3, &[(0, 0, 1.0), (1, 2, 1.0)]);
    assert_eq!(k.free, [1]);
    matches(&k.vectors[0], &[0.0, 1.0, 0.0]);
}

#[test]
fn a_singular_laplacian_with_entries_twelve_decades_apart_has_the_constant_vector() {
    let (c1, c2) = (1e-6, 1e-15);
    let a = [
        (0, 0, c1),
        (0, 1, -c1),
        (1, 0, -c1),
        (1, 1, c1 + c2),
        (1, 2, -c2),
        (2, 1, -c2),
        (2, 2, c2),
    ];
    let k = run(3, 3, &a);
    assert_eq!(k.free.len(), 1, "the rows sum to zero, the rank is two");
    matches(&k.vectors[0], &[1.0, 1.0, 1.0]);
}

#[test]
fn a_dependent_column_is_found_past_the_pivots() {
    let a = [
        (0, 0, 1.0),
        (0, 1, 2.0),
        (0, 2, 3.0),
        (1, 0, 4.0),
        (1, 1, 5.0),
        (1, 2, 6.0),
    ];
    let k = run(2, 3, &a);
    assert_eq!(k.free.len(), 1);
    let direction = [1.0, -2.0, 1.0];
    let at = direction[k.free[0]];
    let exact: Vec<f64> = direction.iter().map(|d| d / at).collect();
    matches(&k.vectors[0], &exact);
}
