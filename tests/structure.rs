//! Maximum matchings and the column-surplus block of the Dulmage-Mendelsohn
//! decomposition on patterns whose answer follows from their structure.

use rslab::Matching;

fn csc(n: usize, cols: &[&[usize]]) -> (Vec<usize>, Vec<usize>) {
    assert_eq!(cols.len(), n);
    let mut col_ptr = vec![0];
    let mut row_idx = Vec::new();
    for rows in cols {
        row_idx.extend_from_slice(rows);
        col_ptr.push(row_idx.len());
    }
    (col_ptr, row_idx)
}

#[test]
fn a_permuted_diagonal_is_matched_in_full_without_surplus() {
    let (p, i) = csc(3, &[&[2], &[0], &[1]]);
    let m = Matching::maximum(3, &p, &i);
    assert_eq!(m.size(), 3);
    for (col, row) in [(0, 2), (1, 0), (2, 1)] {
        assert_eq!(m.row_of(col), Some(row));
        assert_eq!(m.col_of(row), Some(col));
    }
    assert_eq!(m.surplus_columns(&p, &i), [false; 3]);
}

#[test]
fn two_columns_on_one_row_are_both_surplus_whichever_is_matched() {
    let (p, i) = csc(3, &[&[0], &[0], &[1, 2]]);
    let m = Matching::maximum(3, &p, &i);
    assert_eq!(m.size(), 2, "the first two columns share their only row");
    assert_eq!(
        m.surplus_columns(&p, &i),
        [true, true, false],
        "an alternating path joins the two, the third is matched apart"
    );
}

#[test]
fn an_empty_column_is_surplus_and_reaches_the_columns_on_its_path() {
    let (p, i) = csc(3, &[&[], &[0], &[0, 1]]);
    let m = Matching::maximum(3, &p, &i);
    assert_eq!(m.size(), 2);
    assert_eq!(m.row_of(0), None, "a column without entries is unmatched");
    assert_eq!(
        m.surplus_columns(&p, &i),
        [true, false, false],
        "no entry leaves the empty column, so nothing else is reached"
    );
    let (p, i) = csc(3, &[&[0], &[0], &[]]);
    let m = Matching::maximum(3, &p, &i);
    assert_eq!(m.surplus_columns(&p, &i), [true, true, true]);
}
