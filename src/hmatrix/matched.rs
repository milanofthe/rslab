//! The blocks of the matched form of an operator from the blocks of the
//! operator.

use crate::scalar::Scalar;
use crate::scaling::Transversal;

use super::low_rank::LowRank;
use super::matrix::BlockSource;

/// The [`BlockSource`] of the matched form `B` of an operator from the
/// source of the operator and a [`Transversal`] of it: the matrix of this
/// source has the large entries of the operator on its diagonal, and
/// [`Transversal::around`] makes its LU a preconditioner of the operator.
///
/// Row `k` of `B` is the row of the operator that is matched to column `k`.
/// A cluster of the tree therefore holds the columns of its unknowns and
/// the rows matched to them, and the source of the operator is asked for
/// the admissibility of the same pair of clusters, for the entries and for
/// the factors of the matched rows.
pub struct MatchedBlocks<'a, S> {
    source: &'a S,
    transversal: &'a Transversal,
}

impl<'a, S> MatchedBlocks<'a, S> {
    /// The blocks of the form of the operator of `source` that
    /// `transversal` matches.
    pub fn new(source: &'a S, transversal: &'a Transversal) -> Self {
        MatchedBlocks {
            source,
            transversal,
        }
    }

    fn matched(&self, rows: &[usize]) -> Vec<usize> {
        rows.iter().map(|&k| self.transversal.row_of(k)).collect()
    }
}

impl<T: Scalar, S: BlockSource<T>> BlockSource<T> for MatchedBlocks<'_, S> {
    fn admissible(&self, rows: usize, cols: usize) -> bool {
        self.source.admissible(rows, cols)
    }

    fn dense(&self, rows: &[usize], cols: &[usize], out: &mut [T]) {
        self.source.dense(&self.matched(rows), cols, out);
        for (c, &j) in cols.iter().enumerate() {
            for (r, &k) in rows.iter().enumerate() {
                let entry = &mut out[c * rows.len() + r];
                *entry = *entry * T::from_real(self.transversal.scale(k, j));
            }
        }
    }

    fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<T>> {
        let matched = self.matched(rows);
        let mut block = self.source.low_rank(&matched, cols)?;
        block.scale(
            |r| self.transversal.row_scale[matched[r]],
            |c| self.transversal.col_scale[cols[c]],
        );
        Some(block)
    }
}
