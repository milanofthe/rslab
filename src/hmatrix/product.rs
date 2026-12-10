//! The product of a hierarchical matrix with vectors as a schedule over
//! the output. The rows are cut into slabs whose blocks hold about the same
//! number of scalars, at least a fixed number of them, every slab is
//! written by one task, and a task applies the leaves that reach into
//! its slab in a fixed order, so the product has the same bits on any
//! number of threads. A block of low rank that reaches into several slabs
//! is projected onto its column factor once, ahead of the slabs. A
//! symmetric matrix holds the blocks on and above its diagonal, and a block
//! above the diagonal is applied a second time, transposed. A block that
//! is held in the lower precision is widened part by part as it is applied.
//! <https://github.com/milanofthe/rslab/issues/341>

use crate::constants::{PRODUCT_SLABS_MIN, PRODUCT_SLAB_SCALARS};
use crate::dense::mat::{gemm, MatMut, MatRef};
use crate::parallel::{chunks_mut, Here, Work};
use crate::scalar::Scalar;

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
    slabs: Vec<Slab>,
    ahead: Vec<Apply>,
    ahead_at: Vec<usize>,
    work: f64,
    work_ahead: f64,
}

struct Blocks<'a, T: Scalar> {
    places: &'a [Place],
    leaves: &'a [Held<T>],
}

#[derive(Clone, Copy)]
enum Part {
    Entries(usize, usize),
    Left(usize, usize),
    Right,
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

struct Scratch<T> {
    wide: Vec<T>,
    inner: Vec<T>,
}

impl<T> Scratch<T> {
    fn new() -> Self {
        Scratch {
            wide: Vec::new(),
            inner: Vec::new(),
        }
    }
}

impl<T: Scalar> Blocks<'_, T> {
    fn onto(&self, apply: Apply) -> (usize, usize) {
        let (place, leaf) = (self.places[apply.leaf], &self.leaves[apply.leaf]);
        if apply.transposed {
            (place.col, leaf.cols())
        } else {
            (place.row, leaf.rows())
        }
    }

    fn from(&self, apply: Apply) -> (usize, usize) {
        self.onto(Apply {
            transposed: !apply.transposed,
            ..apply
        })
    }

    fn lent<'s>(&'s self, apply: Apply, of: Part, wide: &'s mut Vec<T>) -> Option<MatRef<'s, T>> {
        match &self.leaves[apply.leaf] {
            Held::Full(leaf) => {
                part(leaf, apply.transposed, of).map(|(view, turn)| turned(view, turn))
            }
            Held::Low(leaf) => {
                let (low, turn) = part(leaf, apply.transposed, of)?;
                widen(low, wide);
                Some(turned(
                    MatRef::from_col_major(wide, low.rows(), low.cols()),
                    turn,
                ))
            }
        }
    }

    fn project(&self, apply: Apply, x: MatRef<'_, T>, wide: &mut Vec<T>, inner: &mut [T]) {
        let (rank, columns) = (self.leaves[apply.leaf].rank(), x.cols());
        if let Some(right) = self.lent(apply, Part::Right, wide) {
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

    fn apply_add(
        &self,
        apply: Apply,
        (within, len): (usize, usize),
        projection: Option<MatRef<'_, T>>,
        x: MatRef<'_, T>,
        onto: MatMut<'_, T>,
        scratch: &mut Scratch<T>,
    ) {
        let Scratch { wide, inner } = scratch;
        if let Some(entries) = self.lent(apply, Part::Entries(within, len), wide) {
            let (start, columns) = self.from(apply);
            gemm(
                onto,
                true,
                entries,
                x.sub(start, columns, 0, x.cols()),
                T::one(),
            );
            return;
        }
        let rank = self.leaves[apply.leaf].rank();
        let held = match projection {
            Some(held) => held,
            None => {
                inner.clear();
                inner.resize(rank * x.cols(), T::zero());
                self.project(apply, x, wide, inner);
                MatRef::from_col_major(inner, rank, x.cols())
            }
        };
        if let Some(left) = self.lent(apply, Part::Left(within, len), wide) {
            gemm(onto, true, left, held, T::one());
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
    let of_a_slab = (total / PRODUCT_SLABS_MIN as f64).min(PRODUCT_SLAB_SCALARS as f64);
    let share = |slab: usize| slab as f64 * of_a_slab;
    let (mut cuts, mut done, mut rate, mut next) = (vec![0], 0.0, 0.0, 1);
    for row in 0..rows {
        if starts[row] && done > share(next) {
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
    pub(super) fn new<T: Scalar>(
        rows: usize,
        places: &[Place],
        leaves: &[Held<T>],
        mirrored: bool,
    ) -> Self {
        let blocks = Blocks { places, leaves };
        let direct = (0..leaves.len()).map(|leaf| Apply {
            leaf,
            transposed: false,
        });
        let above = |leaf: &usize| mirrored && places[*leaf].row != places[*leaf].col;
        let mirror = (0..leaves.len()).filter(above).map(|leaf| Apply {
            leaf,
            transposed: true,
        });
        let applies: Vec<Apply> = (direct.chain(mirror))
            .filter(|&apply| blocks.onto(apply).1 > 0)
            .collect();
        let stored = |apply: &Apply| leaves[apply.leaf].stored() as f64;
        let span = |apply: &Apply| {
            let (start, len) = blocks.onto(*apply);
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
            let (start, len) = blocks.onto(apply);
            let first = cuts.partition_point(|&cut| cut <= start) - 1;
            let last = cuts.partition_point(|&cut| cut < start + len) - 1;
            let projected = (first < last && leaves[apply.leaf].factored()).then(|| {
                work_ahead += (leaves[apply.leaf].rank() * blocks.from(apply).1) as f64;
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
            slabs,
            ahead,
            ahead_at,
            work,
            work_ahead,
        }
    }

    pub(super) fn ahead(&self) -> usize {
        self.ahead_at[self.ahead.len()]
    }

    pub(super) fn apply_add<T: Scalar>(
        &self,
        places: &[Place],
        leaves: &[Held<T>],
        x: MatRef<'_, T>,
        y: MatMut<'_, T>,
    ) {
        let blocks = Blocks { places, leaves };
        let columns = x.cols();
        let rate = APPLY_RATE.of::<T>();
        let mut held = vec![T::zero(); self.ahead() * columns];
        let mut parts: Vec<&mut [T]> = Vec::with_capacity(self.ahead.len());
        let mut rest = &mut held[..];
        for ends in self.ahead_at.windows(2) {
            let (part, after) = rest.split_at_mut((ends[1] - ends[0]) * columns);
            parts.push(part);
            rest = after;
        }
        let flops = self.work_ahead * columns as f64;
        chunks_mut::<Here, _>(&mut parts, 1, Work::of(flops, rate), |first, chunk| {
            let mut wide = Vec::new();
            for (inner, &apply) in chunk.iter_mut().zip(&self.ahead[first..]) {
                blocks.project(apply, x, &mut wide, inner);
            }
        });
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
        chunks_mut::<Here, _>(&mut outputs, 1, Work::of(flops, rate), |first, part| {
            let mut scratch = Scratch::new();
            for (output, slab) in part.iter_mut().zip(&self.slabs[first..]) {
                for &(apply, cut) in &slab.applies {
                    let (start, len) = blocks.onto(apply);
                    let (lo, hi) = (
                        start.max(slab.start),
                        (start + len).min(slab.start + slab.len),
                    );
                    let onto = output.rb_mut().sub(lo - slab.start, hi - lo, 0, columns);
                    let held = cut.map(projection);
                    blocks.apply_add(apply, (lo - start, hi - lo), held, x, onto, &mut scratch);
                }
            }
        });
    }
}
