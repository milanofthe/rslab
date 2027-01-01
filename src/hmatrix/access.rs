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
use crate::ordering::inverse;
use crate::scalar::Scalar;

use super::low_rank::LowRank;
use super::matrix::{Entries, HMatrix, Held, Leaf};
use super::product::Place;

#[derive(Clone, Debug)]
pub(super) struct Index {
    col_at: Option<Vec<usize>>,
    band_of: Vec<usize>,
    across: Vec<Vec<(usize, usize, usize)>>,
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

pub(super) fn held_entry<T: Scalar>(held: &Held<T>, row: usize, col: usize) -> T {
    match held {
        Held::Full(leaf) => at(leaf, row, col, |entry| entry),
        Held::Low(leaf) => at(leaf, row, col, T::promote),
    }
}

pub(super) fn band_map(mut cuts: Vec<usize>) -> (usize, Vec<usize>) {
    cuts.sort_unstable();
    cuts.dedup();
    let mut band_of = vec![0; cuts.last().copied().unwrap_or(0) + 1];
    for (band, ends) in cuts.windows(2).enumerate() {
        band_of[ends[0]..ends[1]].fill(band);
    }
    if let Some(&end) = cuts.last() {
        band_of[end] = cuts.len().saturating_sub(1);
    }
    (cuts.len(), band_of)
}

impl Index {
    pub(super) fn new<T: Scalar>(
        columns: Option<&[usize]>,
        places: &[Place],
        leaves: &[Held<T>],
    ) -> Self {
        let ends = (0..leaves.len()).map(|leaf| places[leaf].row + leaves[leaf].rows());
        let cuts: Vec<usize> = places.iter().map(|place| place.row).chain(ends).collect();
        let (band_count, band_of) = band_map(cuts);
        let mut across = vec![Vec::new(); band_count];
        for (leaf, place) in places.iter().enumerate() {
            let first = band_of[place.row];
            let last = band_of[place.row + leaves[leaf].rows()];
            let col_end = place.col + leaves[leaf].cols();
            for band in &mut across[first..last] {
                band.push((place.col, col_end, leaf));
            }
        }
        across
            .iter_mut()
            .for_each(|band| band.sort_unstable_by_key(|&(start, _, _)| start));
        Index {
            col_at: columns.map(inverse),
            band_of,
            across,
        }
    }

    pub(super) fn entry<T: Scalar>(
        &self,
        places: &[Place],
        leaves: &[Held<T>],
        position: &[usize],
        (i, j): (usize, usize),
    ) -> T {
        let (row, col) = (position[i], self.col_at.as_deref().unwrap_or(position)[j]);
        self.at(places, leaves, row, col)
    }

    fn at<T: Scalar>(&self, places: &[Place], leaves: &[Held<T>], row: usize, col: usize) -> T {
        let (leaf, flip) = self.locate(row, col);
        let (row, col) = if flip { (col, row) } else { (row, col) };
        let p = places[leaf];
        held_entry(&leaves[leaf], row - p.row, col - p.col)
    }

    fn locate(&self, mut row: usize, mut col: usize) -> (usize, bool) {
        let mut across = &self.across[self.band_of[row]];
        let flip = col < across[0].0;
        if flip {
            std::mem::swap(&mut row, &mut col);
            across = &self.across[self.band_of[row]];
        }
        let index = across.partition_point(|&(first, _, _)| first <= col) - 1;
        (across[index].2, flip)
    }
}

pub(super) type At = (usize, usize);

pub(super) struct Part {
    pub(super) leaf: usize,
    transposed: bool,
    pub(super) rows: Vec<At>,
    pub(super) cols: Vec<At>,
}

pub(super) fn validate_unknowns(
    rows: &[usize],
    cols: &[usize],
    (m_total, n_total): (usize, usize),
) -> Result<(), RslabError> {
    for (unknowns, len) in [(rows, m_total), (cols, n_total)] {
        if let Some(&outside) = unknowns.iter().find(|&&unknown| unknown >= len) {
            return Err(RslabError::InvalidInput(format!(
                "unknown {outside} of {len}"
            )));
        }
    }
    Ok(())
}

pub(super) fn validate_dense_block(
    rows: &[usize],
    cols: &[usize],
    dims: (usize, usize),
    out_len: usize,
) -> Result<(), RslabError> {
    let expected = rows.len() * cols.len();
    if out_len != expected {
        return Err(RslabError::DimensionMismatch {
            expected,
            got: out_len,
        });
    }
    validate_unknowns(rows, cols, dims)
}

pub(super) fn within(sorted: &[At], start: usize, len: usize) -> &[At] {
    let first = sorted.partition_point(|&(at, _)| at < start);
    let last = sorted.partition_point(|&(at, _)| at < start + len);
    &sorted[first..last]
}

pub(super) fn sort_positions(position: &[usize], unknowns: &[usize]) -> Vec<At> {
    let mut sorted: Vec<At> = unknowns
        .iter()
        .enumerate()
        .map(|(k, &unknown)| (position[unknown], k))
        .collect();
    sorted.sort_unstable();
    sorted
}

pub(super) fn scan_touched_bands_into<K: Ord + Copy>(
    band_of: &[usize],
    across_bands: &[Vec<(usize, usize, K)>],
    rows: &[At],
    cols: &[At],
    found: &mut Vec<K>,
) {
    found.clear();
    if rows.is_empty() || cols.is_empty() {
        return;
    }
    let mut prev_band = usize::MAX;
    for &(row_pos, _) in rows {
        let band = band_of[row_pos];
        if band == prev_band {
            continue;
        }
        prev_band = band;
        let across = &across_bands[band];
        if across.is_empty() {
            continue;
        }
        let mut c = 0;
        while c < cols.len() {
            let col_pos = cols[c].0;
            let pos = across.partition_point(|&(start, _, _)| start <= col_pos);
            if pos == 0 {
                let first_col = across[0].0;
                c += cols[c..].partition_point(|&(at, _)| at < first_col);
                continue;
            }
            let (_, end, item) = across[pos - 1];
            if col_pos < end {
                found.push(item);
                c += cols[c..].partition_point(|&(at, _)| at < end);
            } else if pos < across.len() {
                let next_start = across[pos].0;
                c += cols[c..].partition_point(|&(at, _)| at < next_start);
            } else {
                break;
            }
        }
    }
    found.sort_unstable();
    found.dedup();
}

pub(super) fn scan_touched_bands<K: Ord + Copy>(
    band_of: &[usize],
    across_bands: &[Vec<(usize, usize, K)>],
    rows: &[At],
    cols: &[At],
) -> Vec<K> {
    let mut found = Vec::new();
    scan_touched_bands_into(band_of, across_bands, rows, cols, &mut found);
    found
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
        (
            sort_positions(position, rows),
            sort_positions(self.col_at.as_deref().unwrap_or(position), cols),
        )
    }

    pub(super) fn parts<T: Scalar>(
        &self,
        places: &[Place],
        leaves: &[Held<T>],
        (rows, cols): (&[At], &[At]),
        transposed: bool,
    ) -> Vec<Part> {
        let found = scan_touched_bands(&self.band_of, &self.across, rows, cols);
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

struct Projection<'a, S: Scalar, T: Scalar, F> {
    h: &'a HMatrix<S>,
    index: &'a Index,
    rows: Vec<(usize, T)>,
    cols: Vec<(usize, T)>,
    convert: F,
}

impl<S: Scalar, T: Scalar, F: Fn(S) -> T + Sync> Projection<'_, S, T, F> {
    fn restricted(&self) -> Option<LowRank<T>> {
        let (k, flip) = self
            .index
            .locate(self.rows.first()?.0, self.cols.first()?.0);
        let (leaf, p) = (&self.h.leaves[k], self.h.places[k]);
        let (m, n) = (self.rows.len(), self.cols.len());
        if !leaf.factored() || leaf.rank() * (m + n) >= m * n {
            return None;
        }
        let (rows, cols) = if flip {
            (&self.cols, &self.rows)
        } else {
            (&self.rows, &self.cols)
        };
        if !rows
            .iter()
            .all(|&(i, _)| i.wrapping_sub(p.row) < leaf.rows())
            || !cols
                .iter()
                .all(|&(j, _)| j.wrapping_sub(p.col) < leaf.cols())
        {
            return None;
        }
        fn gather<S: Scalar, T: Scalar>(
            b: &LowRank<S>,
            p: Place,
            rows: &[(usize, T)],
            cols: &[(usize, T)],
            wide: impl Fn(S) -> T,
        ) -> (Mat<T>, Mat<T>) {
            let take = |matrix: MatRef<'_, S>, axis: &[(usize, T)], start| {
                Mat::from_fn(axis.len(), b.rank(), |i, k| {
                    axis[i].1 * wide(matrix.get(axis[i].0 - start, k))
                })
            };
            let (u, v) = b.factors();
            (take(u, rows, p.row), take(v, cols, p.col))
        }
        let (u, v) = match leaf {
            Held::Full(Leaf::LowRank(b)) => gather(b, p, rows, cols, &self.convert),
            Held::Low(Leaf::LowRank(b)) => {
                gather(b, p, rows, cols, |x| (self.convert)(S::promote(x)))
            }
            _ => return None,
        };
        Some(if flip {
            LowRank::from_mats(v, u)
        } else {
            LowRank::from_mats(u, v)
        })
    }

    fn line(&self, fixed: usize, ids: &[usize], out: &mut [T], column: bool) {
        let (axis, other) = if column {
            (&self.cols, &self.rows)
        } else {
            (&self.rows, &self.cols)
        };
        let (a, scale) = axis[fixed];
        let mut span = 0..0;
        let (mut leaf, mut offset, mut flip) = (0, 0, false);
        for (&id, dst) in ids.iter().zip(out) {
            let (b, d) = other[id];
            if !span.contains(&b) {
                let (i, j) = if column { (b, a) } else { (a, b) };
                let (k, mirrored) = self.index.locate(i, j);
                leaf = k;
                flip = mirrored != column;
                let p = self.h.places[k];
                let block = &self.h.leaves[k];
                (offset, span) = if flip {
                    (a - p.col, p.row..p.row + block.rows())
                } else {
                    (a - p.row, p.col..p.col + block.cols())
                };
            }
            let at = b - span.start;
            let (i, j) = if flip { (at, offset) } else { (offset, at) };
            *dst = (self.convert)(held_entry(&self.h.leaves[leaf], i, j)) * (scale * d);
        }
    }
}

impl<S: Scalar, T: Scalar, F: Fn(S) -> T + Sync> Entries<T> for Projection<'_, S, T, F> {
    fn entry(&self, i: usize, j: usize) -> T {
        let ((r, a), (c, b)) = (self.rows[i], self.cols[j]);
        (self.convert)(self.index.at(&self.h.places, &self.h.leaves, r, c)) * (a * b)
    }

    fn row(&self, i: usize, cols: &[usize], out: &mut [T]) {
        self.line(i, cols, out, false);
    }

    fn col(&self, j: usize, rows: &[usize], out: &mut [T]) {
        self.line(j, rows, out, true);
    }
}

impl<S: Scalar> HMatrix<S> {
    /// Compresses a scaled restriction in the target field. Each axis gives
    /// source unknowns and their weights in output order. The weights on
    /// columns act without conjugation. The conversion must preserve sums and
    /// products. The Frobenius bound applies after scaling.
    /// A restriction of one low-rank leaf reuses its factors. Across leaves
    /// the cross approximation reads lines directly, without forming a sum
    /// whose rank is the sum of all the source ranks. Returns `None` if
    /// compression fails or requires dense storage.
    ///
    /// Panics for indices outside the matrix.
    pub fn projected_block<T: Scalar>(
        &self,
        rows: impl Iterator<Item = (usize, T)>,
        cols: impl Iterator<Item = (usize, T)>,
        convert: impl Fn(S) -> T + Sync,
        bound: Bound,
    ) -> Option<LowRank<T>> {
        let index = self.index();
        let col_at = index.col_at.as_deref().unwrap_or(&self.position);
        let block = Projection {
            h: self,
            index,
            rows: rows.map(|(i, d)| (self.position[i], d)).collect(),
            cols: cols.map(|(j, d)| (col_at[j], d)).collect(),
            convert,
        };
        let (m, n) = (block.rows.len(), block.cols.len());
        if let Some(mut factors) = block.restricted() {
            factors.truncate_frobenius(bound).ok()?;
            return Some(factors);
        }
        let ids: Vec<_> = (0..m.max(n)).collect();
        super::cross(&block, &ids[..m], &ids[..n], bound)
    }
}
