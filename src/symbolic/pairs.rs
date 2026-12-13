//! The 2x2 pairs of a symmetric indefinite matrix.
//!
//! A row whose diagonal fails the 1x1 test of Bunch-Kaufman against its own
//! largest off-diagonal entry (`|a_zz| < alpha max_j |a_zj|`) pairs with the
//! column of that entry, where that column is not paired yet. The analysis
//! orders the pair as one vertex: both columns take the union of the two
//! patterns, which makes them indistinguishable, and the later one follows
//! the earlier in the permutation. The two columns then form one
//! fundamental supernode, in which they are adjacent. The Bunch-Kaufman
//! test of the kernel reads the rows of the current panel, so the kernel
//! pivots the pair as a 2x2 block where both columns lie in one panel. Where
//! a panel edge falls between them, the first column is the last of its
//! panel and is pivoted as a 1x1 block; the growth of the factor
//! ([`NumericReport::growth`](crate::NumericReport::growth)) shows the
//! effect.

use crate::error::RslabError;
use crate::numeric::ldlt::bk_alpha;
use crate::scalar::Scalar;
use crate::sparse::csc::{CscMatrix, CscPattern, PatternIndex};

pub(crate) fn mates<T: Scalar>(a: &CscMatrix<T>) -> Option<Vec<Option<usize>>> {
    let n = a.n;
    let mut diag = vec![0.0f64; n];
    let mut best = vec![(0.0f64, 0usize); n];
    for (j, w) in a.col_ptr.windows(2).enumerate() {
        for k in w[0]..w[1] {
            let (i, m) = (a.row_idx[k], a.values[k].magnitude());
            if i == j {
                diag[j] += m;
                continue;
            }
            for (at, other) in [(j, i), (i, j)] {
                if m > best[at].0 {
                    best[at] = (m, other);
                }
            }
        }
    }
    let alpha = bk_alpha();
    let mut mate = vec![None; n];
    let mut any = false;
    for z in 0..n {
        let (m, p) = best[z];
        if mate[z].is_none() && mate[p].is_none() && m > 0.0 && diag[z] < alpha * m {
            mate[z] = Some(p);
            mate[p] = Some(z);
            any = true;
        }
    }
    any.then_some(mate)
}

pub(crate) fn united(
    full: &CscPattern<i32>,
    mate: &[Option<usize>],
) -> Result<CscPattern<i32>, RslabError> {
    let n = full.n;
    let mut col_ptr = Vec::with_capacity(n + 1);
    col_ptr.push(0usize);
    let mut row_idx: Vec<usize> = Vec::with_capacity(full.row_idx.len());
    let mut rows = Vec::new();
    for v in 0..n {
        rows.clear();
        for u in std::iter::once(v).chain(mate[v]) {
            for &r in full.col(u) {
                let r = r.get();
                rows.push(r);
                rows.extend(mate[r]);
            }
        }
        rows.sort_unstable();
        rows.dedup();
        row_idx.extend_from_slice(&rows);
        col_ptr.push(row_idx.len());
    }
    if row_idx.len() > i32::MAX as usize {
        return Err(RslabError::InvalidInput(
            "matrix too large for i32-indexed ordering crates".to_string(),
        ));
    }
    Ok(CscPattern {
        n,
        col_ptr: col_ptr.into_iter().map(i32::of).collect(),
        row_idx: row_idx.into_iter().map(i32::of).collect(),
    })
}

pub(crate) fn adjacent(perm: &[usize], mate: &[Option<usize>]) -> Vec<usize> {
    let mut placed = vec![false; perm.len()];
    let mut out = Vec::with_capacity(perm.len());
    for &v in perm {
        for u in std::iter::once(v).chain(mate[v]) {
            if !std::mem::replace(&mut placed[u], true) {
                out.push(u);
            }
        }
    }
    out
}
