//! The product of a hierarchical matrix (or an off-diagonal coupling block of
//! an H-LU factor) with vectors as a schedule over the output. The rows are
//! cut into slabs whose blocks hold about the same number of scalars, at least
//! a fixed number of them, every slab is written by one task, and a task
//! applies the leaves that reach into its slab in a fixed order, so the
//! product has the same bits on any number of threads. A block of low rank
//! that reaches into several slabs is projected onto its column factor once,
//! ahead of the slabs. A symmetric matrix holds the blocks on and above its
//! diagonal, and a block above the diagonal is applied a second time,
//! transposed. A block that is held in the lower precision is widened part by
//! part as it is applied.
//! <https://github.com/milanofthe/rslab/issues/341>

use crate::constants::{DENSE_LU_BLOCK, PRODUCT_SLABS_MIN, PRODUCT_SLAB_SCALARS};
use crate::dense::mat::{gemm, MatMut, MatRef};
use crate::scalar::Scalar;
use rspool::{chunks_mut, Work};

use super::matrix::{Held, Leaf, APPLY_RATE};

#[derive(Clone, Copy, Debug)]
pub(super) struct Place {
    pub(super) row: usize,
    pub(super) col: usize,
}

#[derive(Clone, Copy, Debug)]
struct Apply {
    leaf: usize,
    transposed: bool,
}

#[derive(Clone, Debug)]
struct Slab {
    start: usize,
    len: usize,
    applies: Vec<(Apply, Option<usize>)>,
}

#[derive(Clone, Debug)]
pub(super) struct Schedule {
    row_origin: usize,
    col_origin: usize,
    slabs: Vec<Slab>,
    ahead: Vec<Apply>,
    ahead_at: Vec<usize>,
    work: f64,
    work_ahead: f64,
}

#[derive(Clone, Copy)]
pub(super) enum Part {
    Entries(usize, usize),
    Left(usize, usize),
    Right,
}

pub(super) trait Entry<T: Scalar>: Sync {
    fn rows(&self) -> usize;
    fn cols(&self) -> usize;
    fn stored(&self) -> usize;
    fn rank(&self) -> usize;
    fn factored(&self) -> bool;
    fn lent<'s>(
        &'s self,
        transposed: bool,
        of: Part,
        wide: &'s mut Vec<T>,
    ) -> Option<MatRef<'s, T>>;
}

impl<T: Scalar> Entry<T> for Held<T> {
    fn rows(&self) -> usize {
        Held::rows(self)
    }

    fn cols(&self) -> usize {
        Held::cols(self)
    }

    fn stored(&self) -> usize {
        Held::stored(self)
    }

    fn rank(&self) -> usize {
        Held::rank(self)
    }

    fn factored(&self) -> bool {
        Held::factored(self)
    }

    fn lent<'s>(
        &'s self,
        transposed: bool,
        of: Part,
        wide: &'s mut Vec<T>,
    ) -> Option<MatRef<'s, T>> {
        match self {
            Held::Full(leaf) => part(leaf, transposed, of).map(|(view, turn)| turned(view, turn)),
            Held::Low(leaf) => {
                let (low, turn) = part(leaf, transposed, of)?;
                widen(low, wide);
                Some(turned(
                    MatRef::from_col_major(wide, low.rows(), low.cols()),
                    turn,
                ))
            }
        }
    }
}

impl<T: Scalar> Entry<T> for Leaf<T> {
    fn rows(&self) -> usize {
        Leaf::rows(self)
    }

    fn cols(&self) -> usize {
        Leaf::cols(self)
    }

    fn stored(&self) -> usize {
        Leaf::stored(self)
    }

    fn rank(&self) -> usize {
        Leaf::rank(self)
    }

    fn factored(&self) -> bool {
        matches!(self, Leaf::LowRank(_))
    }

    fn lent<'s>(
        &'s self,
        transposed: bool,
        of: Part,
        _wide: &'s mut Vec<T>,
    ) -> Option<MatRef<'s, T>> {
        part(self, transposed, of).map(|(view, turn)| turned(view, turn))
    }
}

struct Blocks<'a, L> {
    row_origin: usize,
    col_origin: usize,
    places: &'a [Place],
    leaves: &'a [L],
}

fn rows<S: Scalar>(of: MatRef<'_, S>, within: usize, len: usize) -> MatRef<'_, S> {
    of.sub(within, len, 0, of.cols())
}

fn cols<S: Scalar>(of: MatRef<'_, S>, within: usize, len: usize) -> MatRef<'_, S> {
    of.sub(0, of.rows(), within, len)
}

fn turned<S: Scalar>(view: MatRef<'_, S>, turn: bool) -> MatRef<'_, S> {
    if turn {
        view.t()
    } else {
        view
    }
}

fn part<S: Scalar>(leaf: &Leaf<S>, transposed: bool, part: Part) -> Option<(MatRef<'_, S>, bool)> {
    Some(match (leaf, part) {
        (Leaf::Dense(entries), Part::Entries(within, len)) if transposed => {
            (cols(entries.as_ref(), within, len), true)
        }
        (Leaf::Dense(entries), Part::Entries(within, len)) => {
            (rows(entries.as_ref(), within, len), false)
        }
        (Leaf::LowRank(block), Part::Left(within, len)) if transposed => {
            (rows(block.factors().1, within, len), false)
        }
        (Leaf::LowRank(block), Part::Left(within, len)) => {
            (rows(block.factors().0, within, len), false)
        }
        (Leaf::LowRank(block), Part::Right) if transposed => (block.factors().0, false),
        (Leaf::LowRank(block), Part::Right) => (block.factors().1, false),
        _ => return None,
    })
}

fn widen<T: Scalar>(low: MatRef<'_, T::Low>, wide: &mut Vec<T>) {
    wide.clear();
    for j in 0..low.cols() {
        match low.col(j) {
            Some(column) => wide.extend(column.iter().map(|&entry| T::promote(entry))),
            None => wide.extend((0..low.rows()).map(|i| T::promote(low.get(i, j)))),
        }
    }
}

impl<L> Blocks<'_, L> {
    fn span<T: Scalar>(&self, apply: Apply, is_source: bool) -> (usize, usize)
    where
        L: Entry<T>,
    {
        let (place, leaf) = (self.places[apply.leaf], &self.leaves[apply.leaf]);
        let origin = if is_source {
            self.col_origin
        } else {
            self.row_origin
        };
        if apply.transposed ^ is_source {
            (place.col - origin, leaf.cols())
        } else {
            (place.row - origin, leaf.rows())
        }
    }

    fn onto<T: Scalar>(&self, apply: Apply) -> (usize, usize)
    where
        L: Entry<T>,
    {
        self.span(apply, false)
    }

    fn from<T: Scalar>(&self, apply: Apply) -> (usize, usize)
    where
        L: Entry<T>,
    {
        self.span(apply, true)
    }

    fn project<T: Scalar>(&self, apply: Apply, x: MatRef<'_, T>, wide: &mut Vec<T>, inner: &mut [T])
    where
        L: Entry<T>,
    {
        let (rank, columns) = (self.leaves[apply.leaf].rank(), x.cols());
        if rank == 0 {
            return;
        }
        if let Some(right) = self.leaves[apply.leaf].lent(apply.transposed, Part::Right, wide) {
            let (start, len) = self.from(apply);
            let onto = MatMut::from_col_major(inner, rank, columns);
            gemm(
                onto,
                false,
                right.t(),
                x.sub(start, len, 0, columns),
                T::one(),
            );
        }
    }

    fn apply_add<T: Scalar>(
        &self,
        (apply, alpha): (Apply, T),
        (within, len): (usize, usize),
        projection: Option<MatRef<'_, T>>,
        x: MatRef<'_, T>,
        onto: MatMut<'_, T>,
        (wide, inner): &mut (Vec<T>, Vec<T>),
    ) where
        L: Entry<T>,
    {
        if let Some(entries) =
            self.leaves[apply.leaf].lent(apply.transposed, Part::Entries(within, len), wide)
        {
            let (start, columns) = self.from(apply);
            gemm(
                onto,
                true,
                entries,
                x.sub(start, columns, 0, x.cols()),
                alpha,
            );
            return;
        }
        let rank = self.leaves[apply.leaf].rank();
        if rank == 0 {
            return;
        }
        let held = match projection {
            Some(held) => held,
            None => {
                inner.clear();
                inner.resize(rank * x.cols(), T::zero());
                self.project(apply, x, wide, inner);
                MatRef::from_col_major(inner, rank, x.cols())
            }
        };
        if let Some(left) =
            self.leaves[apply.leaf].lent(apply.transposed, Part::Left(within, len), wide)
        {
            gemm(onto, true, left, held, alpha);
        }
    }
}

fn cuts(rows: usize, spans: impl Iterator<Item = (usize, usize, f64)>) -> Vec<usize> {
    let (mut slope, mut starts, mut total) = (vec![0.0; rows + 1], vec![false; rows], 0.0);
    for (start, len, work) in spans.filter(|&(_, len, _)| len > 0) {
        slope[start] += work / len as f64;
        slope[start + len] -= work / len as f64;
        starts[start] = true;
        total += work;
    }
    if total == 0.0 {
        return vec![0, rows];
    }
    let of_a_slab = (total / PRODUCT_SLABS_MIN as f64).min(PRODUCT_SLAB_SCALARS as f64);
    let share = |slab: usize| slab as f64 * of_a_slab;
    let fine = starts.iter().filter(|&&s| s).count() < PRODUCT_SLABS_MIN;
    let (mut cuts, mut done, mut rate, mut next) = (vec![0], 0.0, 0.0, 1);
    for row in 0..rows {
        let can_cut = if fine {
            let last = *cuts.last().unwrap_or(&0);
            (starts[row] || (row - last >= DENSE_LU_BLOCK && row.is_multiple_of(DENSE_LU_BLOCK)))
                && rows - row >= DENSE_LU_BLOCK
        } else {
            starts[row]
        };
        if can_cut && done > share(next) {
            cuts.push(row);
            while done > share(next) {
                next += 1;
            }
        }
        rate += slope[row];
        done += rate;
    }
    cuts.push(rows);
    cuts
}

impl Schedule {
    pub(super) fn new<T: Scalar, L: Entry<T>>(
        rows: usize,
        places: &[Place],
        leaves: &[L],
        mirrored: bool,
    ) -> Self {
        let direct = (0..leaves.len()).map(|leaf| Apply {
            leaf,
            transposed: false,
        });
        let above = |leaf: &usize| mirrored && places[*leaf].row != places[*leaf].col;
        let mirror = (0..leaves.len()).filter(above).map(|leaf| Apply {
            leaf,
            transposed: true,
        });
        Self::build(rows, (0, 0), places, leaves, direct.chain(mirror))
    }

    pub(super) fn for_leaves<T: Scalar, L: Entry<T>>(
        rows: usize,
        origin: (usize, usize),
        places: &[Place],
        leaves: &[L],
        subset: &[usize],
    ) -> Self {
        let applies = subset.iter().map(|&leaf| Apply {
            leaf,
            transposed: false,
        });
        Self::build(rows, origin, places, leaves, applies)
    }

    fn build<T: Scalar, L: Entry<T>>(
        rows: usize,
        (row_origin, col_origin): (usize, usize),
        places: &[Place],
        leaves: &[L],
        applies: impl Iterator<Item = Apply>,
    ) -> Self {
        let blocks = Blocks {
            row_origin,
            col_origin,
            places,
            leaves,
        };
        let applies: Vec<Apply> = applies
            .filter(|&apply| blocks.onto::<T>(apply).1 > 0 && leaves[apply.leaf].stored() > 0)
            .collect();
        let stored = |apply: &Apply| leaves[apply.leaf].stored() as f64;
        let span = |apply: &Apply| {
            let (start, len) = blocks.onto::<T>(*apply);
            (start, len, stored(apply))
        };
        let cuts = cuts(rows, applies.iter().map(span));
        let slab = |ends: &[usize]| Slab {
            start: ends[0],
            len: ends[1] - ends[0],
            applies: Vec::new(),
        };
        let mut slabs: Vec<Slab> = cuts.windows(2).map(slab).collect();
        let (mut ahead, mut work, mut work_ahead) = (Vec::new(), 0.0, 0.0);
        for apply in applies {
            let (start, len) = blocks.onto::<T>(apply);
            let first = cuts.partition_point(|&cut| cut <= start) - 1;
            let last = cuts.partition_point(|&cut| cut < start + len) - 1;
            let projected = (first < last && leaves[apply.leaf].factored()).then(|| {
                work_ahead += (leaves[apply.leaf].rank() * blocks.from::<T>(apply).1) as f64;
                ahead.push(apply);
                ahead.len() - 1
            });
            work += stored(&apply);
            for slab in &mut slabs[first..=last] {
                slab.applies.push((apply, projected));
            }
        }
        let ranks = ahead.iter().map(|apply: &Apply| leaves[apply.leaf].rank());
        let ahead_at = std::iter::once(0)
            .chain(ranks.scan(0, |before, rank| {
                *before += rank;
                Some(*before)
            }))
            .collect();
        Schedule {
            row_origin,
            col_origin,
            slabs,
            ahead,
            ahead_at,
            work,
            work_ahead,
        }
    }

    pub(super) fn slabs_len(&self) -> usize {
        self.slabs.len()
    }

    pub(super) fn ahead(&self) -> usize {
        self.ahead_at[self.ahead.len()]
    }

    pub(super) fn apply_add<T: Scalar, L: Entry<T>>(
        &self,
        places: &[Place],
        leaves: &[L],
        alpha: T,
        x: MatRef<'_, T>,
        y: MatMut<'_, T>,
    ) {
        let blocks = Blocks {
            row_origin: self.row_origin,
            col_origin: self.col_origin,
            places,
            leaves,
        };
        let columns = x.cols();
        let rate = APPLY_RATE.of::<T>();
        let held = if self.ahead.is_empty() {
            Vec::new()
        } else {
            let mut held = vec![T::zero(); self.ahead() * columns];
            let mut parts: Vec<&mut [T]> = Vec::with_capacity(self.ahead.len());
            let mut rest = &mut held[..];
            for ends in self.ahead_at.windows(2) {
                let (part, after) = rest.split_at_mut((ends[1] - ends[0]) * columns);
                parts.push(part);
                rest = after;
            }
            let flops = self.work_ahead * columns as f64;
            chunks_mut(&mut parts, 1, Work::of(flops, rate), |first, chunk| {
                let mut wide = Vec::new();
                for (inner, &apply) in chunk.iter_mut().zip(&self.ahead[first..]) {
                    blocks.project(apply, x, &mut wide, inner);
                }
            });
            held
        };
        let projection = |at: usize| {
            let (from, rank) = (self.ahead_at[at], self.ahead_at[at + 1] - self.ahead_at[at]);
            MatRef::from_col_major(&held[from * columns..][..rank * columns], rank, columns)
        };
        let mut outputs = Vec::with_capacity(self.slabs.len());
        let mut rest = y;
        for slab in &self.slabs {
            let (output, below) = rest.split_rows(slab.len);
            outputs.push(output);
            rest = below;
        }
        let flops = self.work * columns as f64;
        chunks_mut(&mut outputs, 1, Work::of(flops, rate), |first, part| {
            let mut scratch = (Vec::new(), Vec::new());
            for (output, slab) in part.iter_mut().zip(&self.slabs[first..]) {
                for &(apply, cut) in &slab.applies {
                    let (start, len) = blocks.onto::<T>(apply);
                    let (lo, hi) = (
                        start.max(slab.start),
                        (start + len).min(slab.start + slab.len),
                    );
                    let onto = output.rb_mut().sub(lo - slab.start, hi - lo, 0, columns);
                    let held = cut.map(projection);
                    blocks.apply_add(
                        (apply, alpha),
                        (lo - start, hi - lo),
                        held,
                        x,
                        onto,
                        &mut scratch,
                    );
                }
            }
        });
    }
}
