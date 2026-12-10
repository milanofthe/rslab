//! The product of a hierarchical matrix with vectors as a schedule over
//! the output. The rows are cut into slabs of about equal work, every slab
//! is written by one task, and a task applies the leaves that reach into
//! its slab in a fixed order, so the product has the same bits on any
//! number of threads. A block of low rank that reaches into several slabs
//! is projected onto its column factor once, ahead of the slabs.
//! <https://github.com/milanofthe/rslab/issues/341>

use crate::constants::PRODUCT_SLABS;
use crate::dense::mat::{gemm, Mat, MatMut, MatRef};
use crate::parallel::{chunks_mut, Here, Work};
use crate::scalar::Scalar;

use super::matrix::{Leaf, APPLY_RATE};

#[derive(Clone, Copy, Debug)]
pub(super) struct Place {
    pub(super) row: usize,
    pub(super) col: usize,
}

#[derive(Clone, Debug)]
struct Slab {
    start: usize,
    len: usize,
    leaves: Vec<(usize, Option<usize>)>,
}

#[derive(Clone, Debug)]
pub(super) struct Schedule {
    slabs: Vec<Slab>,
    ahead: Vec<usize>,
    work: f64,
    work_ahead: f64,
}

fn cuts(rows: usize, spans: impl Iterator<Item = (usize, usize, f64)>) -> Vec<usize> {
    let (mut slope, mut starts, mut total) = (vec![0.0; rows + 1], vec![false; rows], 0.0);
    for (start, len, work) in spans.filter(|&(_, len, _)| len > 0) {
        slope[start] += work / len as f64;
        slope[start + len] -= work / len as f64;
        starts[start] = true;
        total += work;
    }
    let share = |slab: usize| total * slab as f64 / PRODUCT_SLABS as f64;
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
    pub(super) fn new<T: Scalar>(rows: usize, places: &[Place], leaves: &[Leaf<T>]) -> Self {
        let span = |at: usize| {
            (
                places[at].row,
                leaves[at].rows(),
                leaves[at].stored() as f64,
            )
        };
        let cuts = cuts(rows, (0..leaves.len()).map(span));
        let slab = |ends: &[usize]| Slab {
            start: ends[0],
            len: ends[1] - ends[0],
            leaves: Vec::new(),
        };
        let mut slabs: Vec<Slab> = cuts.windows(2).map(slab).collect();
        let (mut ahead, mut work, mut work_ahead) = (Vec::new(), 0.0, 0.0);
        for at in (0..leaves.len()).filter(|&at| leaves[at].rows() > 0) {
            let (start, len, stored) = span(at);
            let first = cuts.partition_point(|&cut| cut <= start) - 1;
            let last = cuts.partition_point(|&cut| cut < start + len) - 1;
            let projected = match &leaves[at] {
                Leaf::LowRank(block) if first < last => {
                    work_ahead += (block.rank() * block.cols()) as f64;
                    ahead.push(at);
                    Some(ahead.len() - 1)
                }
                _ => None,
            };
            work += stored;
            for slab in &mut slabs[first..=last] {
                slab.leaves.push((at, projected));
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
        let columns = x.cols();
        let rate = APPLY_RATE.of::<T>();
        let projected = |at: usize| {
            let mut inner = Mat::zeros(leaves[at].rank(), columns);
            if let Leaf::LowRank(block) = &leaves[at] {
                let from = x.sub(places[at].col, block.cols(), 0, columns);
                gemm(inner.as_mut(), false, block.factors().1.t(), from, T::one());
            }
            inner
        };
        let mut ahead: Vec<Mat<T>> = self.ahead.iter().map(|_| Mat::zeros(0, 0)).collect();
        let flops = self.work_ahead * columns as f64;
        chunks_mut::<Here, _>(&mut ahead, 1, Work::of(flops, rate), |first, part| {
            for (inner, &at) in part.iter_mut().zip(&self.ahead[first..]) {
                *inner = projected(at);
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
                for &(at, projection) in &slab.leaves {
                    let (lo, hi) = (
                        places[at].row.max(slab.start),
                        (places[at].row + leaves[at].rows()).min(slab.start + slab.len),
                    );
                    let onto = output.rb_mut().sub(lo - slab.start, hi - lo, 0, columns);
                    let within = lo - places[at].row;
                    match &leaves[at] {
                        Leaf::Dense(entries) => {
                            let rows = entries.as_ref().sub(within, hi - lo, 0, entries.cols());
                            let from = x.sub(places[at].col, entries.cols(), 0, columns);
                            gemm(onto, true, rows, from, T::one());
                        }
                        Leaf::LowRank(block) => {
                            let rows = block.factors().0.sub(within, hi - lo, 0, block.rank());
                            match projection {
                                Some(held) => {
                                    gemm(onto, true, rows, ahead[held].as_ref(), T::one())
                                }
                                None => gemm(onto, true, rows, projected(at).as_ref(), T::one()),
                            }
                        }
                    }
                }
            }
        });
    }
}
