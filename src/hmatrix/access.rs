//! Single entries and blocks of a hierarchical matrix. The leaves tile the
//! matrix, so an entry lies in the one leaf that holds its row and its
//! column. The rows are cut into bands at the row ranges of the leaves, and
//! a band lists the leaves that cross it by their first column. A block of
//! any rows and columns is read from the parts of the leaves that the bands
//! of its rows and the range of its columns meet. A part names the rows
//! and the columns of the block that a leaf holds, each with its index in
//! the block and its offset in the leaf, and a leaf above the diagonal of
//! a matrix in symmetric storage holds its part transposed.
//! <https://github.com/milanofthe/rslab/issues/341>

use crate::dense::mat::{gemm, Mat, MatRef};
use crate::dense::qr::Bound;
use crate::error::RslabError;
use crate::scalar::Scalar;

use super::low_rank::LowRank;
use super::matrix::{Held, Leaf};
use super::product::Place;

#[derive(Clone, Debug)]
pub(super) struct Index {
    col_at: Option<Vec<usize>>,
    bands: Vec<usize>,
    across: Vec<Vec<(usize, usize)>>,
}

pub(super) fn inverse(order: &[usize]) -> Vec<usize> {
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
        position: &[usize],
        (i, j): (usize, usize),
    ) -> T {
        let positions = (position[i], self.col_at.as_deref().unwrap_or(position)[j]);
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

type At = (usize, usize);

pub(super) struct Part {
    pub(super) leaf: usize,
    transposed: bool,
    pub(super) rows: Vec<At>,
    pub(super) cols: Vec<At>,
}

fn within(sorted: &[At], start: usize, len: usize) -> &[At] {
    let first = sorted.partition_point(|&(at, _)| at < start);
    let last = sorted.partition_point(|&(at, _)| at < start + len);
    &sorted[first..last]
}

impl Part {
    fn gathered<S: Scalar, T: Scalar>(
        of: MatRef<'_, S>,
        at: &[At],
        wide: impl Fn(S) -> T,
    ) -> Mat<T> {
        Mat::from_fn(at.len(), of.cols(), |i, k| wide(of.get(at[i].1, k)))
    }

    fn entries<S: Scalar, T: Scalar>(&self, entries: &Mat<S>, wide: impl Fn(S) -> T) -> Mat<T> {
        Mat::from_fn(self.rows.len(), self.cols.len(), |i, j| {
            let (row, col) = (self.rows[i].1, self.cols[j].1);
            wide(match self.transposed {
                true => entries[(col, row)],
                false => entries[(row, col)],
            })
        })
    }

    fn sides<'a, S>(&self, block: &'a LowRank<S>) -> (MatRef<'a, S>, MatRef<'a, S>)
    where
        S: Scalar,
    {
        let (u, v) = block.factors();
        match self.transposed {
            true => (v, u),
            false => (u, v),
        }
    }

    pub(super) fn write<S: Scalar, T: Scalar>(
        &self,
        leaf: &Leaf<S>,
        m: usize,
        out: &mut [T],
        wide: impl Fn(S) -> T + Copy,
    ) {
        let part = match leaf {
            Leaf::Dense(entries) => self.entries(entries, wide),
            Leaf::LowRank(block) => {
                let (u, v) = self.sides(block);
                let (u, v) = (
                    Self::gathered(u, &self.rows, wide),
                    Self::gathered(v, &self.cols, wide),
                );
                let mut part = Mat::zeros(self.rows.len(), self.cols.len());
                gemm(part.as_mut(), false, u.as_ref(), v.as_ref().t(), T::one());
                part
            }
        };
        for (j, &(col, _)) in self.cols.iter().enumerate() {
            for (i, &(row, _)) in self.rows.iter().enumerate() {
                out[col * m + row] = part[(i, j)];
            }
        }
    }

    pub(super) fn factors<S: Scalar, T: Scalar>(
        &self,
        leaf: &Leaf<S>,
        tol: f64,
        wide: impl Fn(S) -> T + Copy,
    ) -> Result<(Mat<T>, Mat<T>), RslabError> {
        Ok(match leaf {
            Leaf::Dense(entries) if tol == 0.0 => {
                let entries = self.entries(entries, wide);
                match entries.rows() <= entries.cols() {
                    true => (Mat::identity(entries.rows()), entries.as_ref().t().to_mat()),
                    false => (entries, Mat::identity(self.cols.len())),
                }
            }
            Leaf::Dense(entries) => {
                let compressed =
                    LowRank::compressed(self.entries(entries, wide), Bound::Relative(tol))?;
                let (u, v) = compressed.factors();
                (u.to_mat(), v.to_mat())
            }
            Leaf::LowRank(block) => {
                let (u, v) = self.sides(block);
                (
                    Self::gathered(u, &self.rows, wide),
                    Self::gathered(v, &self.cols, wide),
                )
            }
        })
    }
}

impl Index {
    pub(super) fn sorted(
        &self,
        position: &[usize],
        rows: &[usize],
        cols: &[usize],
    ) -> (Vec<At>, Vec<At>) {
        let at = |of: &[usize], unknowns: &[usize]| {
            let mut sorted: Vec<At> = (unknowns.iter().enumerate())
                .map(|(k, &unknown)| (of[unknown], k))
                .collect();
            sorted.sort_unstable();
            sorted
        };
        (
            at(position, rows),
            at(self.col_at.as_deref().unwrap_or(position), cols),
        )
    }

    pub(super) fn parts<T: Scalar>(
        &self,
        places: &[Place],
        leaves: &[Held<T>],
        (rows, cols): (&[At], &[At]),
        transposed: bool,
    ) -> Vec<Part> {
        let (Some(&(top, _)), Some(&(bottom, _))) = (rows.first(), rows.last()) else {
            return Vec::new();
        };
        let (Some(&(left, _)), Some(&(right, _))) = (cols.first(), cols.last()) else {
            return Vec::new();
        };
        let first = self
            .bands
            .partition_point(|&start| start <= top)
            .saturating_sub(1);
        let last = self.bands.partition_point(|&start| start <= bottom);
        let mut found: Vec<usize> = Vec::new();
        for across in &self.across[first..last] {
            let reach = across.partition_point(|&(start, _)| start <= right);
            found.extend(
                across[..reach]
                    .iter()
                    .filter(|&&(start, leaf)| start + leaves[leaf].cols() > left)
                    .map(|&(_, leaf)| leaf),
            );
        }
        found.sort_unstable();
        found.dedup();
        let offsets = |hits: &[At], start: usize| -> Vec<At> {
            hits.iter().map(|&(at, k)| (k, at - start)).collect()
        };
        found
            .into_iter()
            .filter_map(|leaf| {
                let (place, held) = (places[leaf], &leaves[leaf]);
                let down = within(rows, place.row, held.rows());
                let across = within(cols, place.col, held.cols());
                if down.is_empty() || across.is_empty() {
                    return None;
                }
                let (down, across) = (offsets(down, place.row), offsets(across, place.col));
                let (rows, cols) = if transposed {
                    (across, down)
                } else {
                    (down, across)
                };
                Some(Part {
                    leaf,
                    transposed,
                    rows,
                    cols,
                })
            })
            .collect()
    }
}
