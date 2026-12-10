//! The product of a hierarchical matrix with vectors as a schedule over
//! the output. The rows are cut into slabs whose blocks hold about the same
//! number of scalars, every slab is written by one task, and a task applies the leaves that reach into
//! its slab in a fixed order, so the product has the same bits on any
//! number of threads. A block of low rank that reaches into several slabs
//! is projected onto its column factor once, ahead of the slabs. A
//! symmetric matrix holds the blocks on and above its diagonal, and a block
//! above the diagonal is applied a second time, transposed.
//! <https://github.com/milanofthe/rslab/issues/341>

use crate::constants::PRODUCT_SLAB_SCALARS;
use crate::dense::mat::{gemm, Mat, MatMut, MatRef};
use crate::parallel::{chunks_mut, Here, Work};
use crate::scalar::Scalar;

use super::matrix::{Leaf, APPLY_RATE};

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
    work: f64,
    work_ahead: f64,
}

struct Blocks<'a, T> {
    places: &'a [Place],
    leaves: &'a [Leaf<T>],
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

    fn factors(&self, apply: Apply) -> Option<(MatRef<'_, T>, MatRef<'_, T>)> {
        match &self.leaves[apply.leaf] {
            Leaf::LowRank(block) if apply.transposed => {
                Some((block.factors().1, block.factors().0))
            }
            Leaf::LowRank(block) => Some(block.factors()),
            Leaf::Dense(_) => None,
        }
    }

    fn projected(&self, apply: Apply, x: MatRef<'_, T>) -> Mat<T> {
        let mut inner = Mat::zeros(self.leaves[apply.leaf].rank(), x.cols());
        if let Some((_, right)) = self.factors(apply) {
            let (start, len) = self.from(apply);
            let from = x.sub(start, len, 0, x.cols());
            gemm(inner.as_mut(), false, right.t(), from, T::one());
        }
        inner
    }

    fn apply_add(
        &self,
        apply: Apply,
        (within, len): (usize, usize),
        projection: Option<&Mat<T>>,
        x: MatRef<'_, T>,
        onto: MatMut<'_, T>,
    ) {
        match (&self.leaves[apply.leaf], self.factors(apply)) {
            (Leaf::Dense(entries), _) => {
                let entries = if apply.transposed {
                    entries.as_ref().t()
                } else {
                    entries.as_ref()
                };
                let (start, columns) = self.from(apply);
                let from = x.sub(start, columns, 0, x.cols());
                gemm(
                    onto,
                    true,
                    entries.sub(within, len, 0, columns),
                    from,
                    T::one(),
                );
            }
            (_, Some((left, _))) => {
                let rows = left.sub(within, len, 0, left.cols());
                match projection {
                    Some(inner) => gemm(onto, true, rows, inner.as_ref(), T::one()),
                    None => gemm(
                        onto,
                        true,
                        rows,
                        self.projected(apply, x).as_ref(),
                        T::one(),
                    ),
                }
            }
            (Leaf::LowRank(_), None) => {}
        }
    }
}

fn cuts(rows: usize, spans: impl Iterator<Item = (usize, usize, f64)>) -> Vec<usize> {
    let (mut slope, mut starts) = (vec![0.0; rows + 1], vec![false; rows]);
    for (start, len, work) in spans.filter(|&(_, len, _)| len > 0) {
        slope[start] += work / len as f64;
        slope[start + len] -= work / len as f64;
        starts[start] = true;
    }
    let share = |slab: usize| slab as f64 * PRODUCT_SLAB_SCALARS as f64;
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
        leaves: &[Leaf<T>],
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
            let projected = (first < last && blocks.factors(apply).is_some()).then(|| {
                work_ahead += (leaves[apply.leaf].rank() * blocks.from(apply).1) as f64;
                ahead.push(apply);
                ahead.len() - 1
            });
            work += stored(&apply);
            for slab in &mut slabs[first..=last] {
                slab.applies.push((apply, projected));
            }
        }
        Schedule {
            slabs,
            ahead,
            work,
            work_ahead,
        }
    }

    pub(super) fn apply_add<T: Scalar>(
        &self,
        places: &[Place],
        leaves: &[Leaf<T>],
        x: MatRef<'_, T>,
        y: MatMut<'_, T>,
    ) {
        let blocks = Blocks { places, leaves };
        let columns = x.cols();
        let rate = APPLY_RATE.of::<T>();
        let mut ahead: Vec<Mat<T>> = self.ahead.iter().map(|_| Mat::zeros(0, 0)).collect();
        let flops = self.work_ahead * columns as f64;
        chunks_mut::<Here, _>(&mut ahead, 1, Work::of(flops, rate), |first, part| {
            for (inner, &apply) in part.iter_mut().zip(&self.ahead[first..]) {
                *inner = blocks.projected(apply, x);
            }
        });
        let mut outputs = Vec::with_capacity(self.slabs.len());
        let mut rest = y;
        for slab in &self.slabs {
            let (output, below) = rest.split_rows(slab.len);
            outputs.push(output);
            rest = below;
        }
        let flops = self.work * columns as f64;
        chunks_mut::<Here, _>(&mut outputs, 1, Work::of(flops, rate), |first, part| {
            for (output, slab) in part.iter_mut().zip(&self.slabs[first..]) {
                for &(apply, projection) in &slab.applies {
                    let (start, len) = blocks.onto(apply);
                    let (lo, hi) = (
                        start.max(slab.start),
                        (start + len).min(slab.start + slab.len),
                    );
                    let onto = output.rb_mut().sub(lo - slab.start, hi - lo, 0, columns);
                    let held = projection.map(|at| &ahead[at]);
                    blocks.apply_add(apply, (lo - start, hi - lo), held, x, onto);
                }
            }
        });
    }
}
