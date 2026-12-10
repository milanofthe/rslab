//! Single entries of a hierarchical matrix. The leaves tile the matrix, so
//! an entry lies in the one leaf that holds its row and its column. The
//! rows are cut into bands at the row ranges of the leaves, and a band
//! lists the leaves that cross it by their first column.
//! <https://github.com/milanofthe/rslab/issues/341>

use crate::scalar::Scalar;

use super::matrix::{Held, Leaf};
use super::product::Place;

#[derive(Clone, Debug)]
pub(super) struct Index {
    row_at: Vec<usize>,
    col_at: Option<Vec<usize>>,
    bands: Vec<usize>,
    across: Vec<Vec<(usize, usize)>>,
}

fn inverse(order: &[usize]) -> Vec<usize> {
    let mut at = vec![0; order.len()];
    for (position, &unknown) in order.iter().enumerate() {
        at[unknown] = position;
    }
    at
}

fn at<S: Scalar, T: Scalar>(leaf: &Leaf<S>, row: usize, col: usize, wide: impl Fn(S) -> T) -> T {
    match leaf {
        Leaf::Dense(entries) => wide(entries[(row, col)]),
        Leaf::LowRank(block) => {
            let (u, v) = block.factors();
            let terms = (0..block.rank()).map(|k| wide(u.get(row, k)) * wide(v.get(col, k)));
            terms.fold(T::zero(), |sum, term| sum + term)
        }
    }
}

impl Index {
    pub(super) fn new<T: Scalar>(
        order: &[usize],
        columns: Option<&[usize]>,
        places: &[Place],
        leaves: &[Held<T>],
    ) -> Self {
        let ends = (0..leaves.len()).map(|leaf| places[leaf].row + leaves[leaf].rows());
        let mut bands: Vec<usize> = places.iter().map(|place| place.row).chain(ends).collect();
        bands.sort_unstable();
        bands.dedup();
        let mut across = vec![Vec::new(); bands.len()];
        for (leaf, place) in places.iter().enumerate() {
            let first = bands.partition_point(|&start| start < place.row);
            let last = bands.partition_point(|&start| start < place.row + leaves[leaf].rows());
            for band in &mut across[first..last] {
                band.push((place.col, leaf));
            }
        }
        across.iter_mut().for_each(|band| band.sort_unstable());
        Index {
            row_at: inverse(order),
            col_at: columns.map(inverse),
            bands,
            across,
        }
    }

    fn leaf<T: Scalar>(&self, leaves: &[Held<T>], row: usize, col: usize) -> Option<usize> {
        let band = self
            .bands
            .partition_point(|&start| start <= row)
            .checked_sub(1)?;
        let across = &self.across[band];
        let (first, leaf) = *across.get(
            across
                .partition_point(|&(first, _)| first <= col)
                .checked_sub(1)?,
        )?;
        (col < first + leaves[leaf].cols()).then_some(leaf)
    }

    pub(super) fn entry<T: Scalar>(
        &self,
        places: &[Place],
        leaves: &[Held<T>],
        (i, j): (usize, usize),
    ) -> T {
        let positions = (
            self.row_at[i],
            self.col_at.as_ref().unwrap_or(&self.row_at)[j],
        );
        let found = |(row, col): (usize, usize)| {
            let leaf = self.leaf(leaves, row, col)?;
            let (row, col) = (row - places[leaf].row, col - places[leaf].col);
            Some(match &leaves[leaf] {
                Held::Full(leaf) => at(leaf, row, col, |entry| entry),
                Held::Low(leaf) => at(leaf, row, col, T::promote),
            })
        };
        found(positions)
            .or_else(|| found((positions.1, positions.0)))
            .unwrap_or_else(T::zero)
    }
}
