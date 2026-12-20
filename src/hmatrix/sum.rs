//! The updates a block of the elimination has received and not yet passed
//! on: a [`Sum`] of low-rank terms, truncated each time the terms since the
//! last truncation have doubled its columns. A sum drops a part of at most
//! a [`Bound`] that its block gives it, which is the tolerance of the
//! factorization times the scale of the weakest leaf the sum reaches, so
//! that every leaf takes its part at the accuracy of its own entries. A sum on a block that is small against its
//! rank is held dense ([`SUM_DENSE_GAIN`]), and a dense sum that enters a
//! larger one is compressed first. A leaf is dense where its factors would
//! hold more scalars than its entries.
//!
//! A sum takes a term on a part of its block ([`Sum::add`]), passes its
//! part on a half of its block down ([`Sum::add_part_of`]), takes the sum
//! of a half ([`Sum::add_part`]) and ends in a leaf ([`Sum::add_to`]).
//! <https://github.com/milanofthe/rslab/issues/311>

use crate::constants::SUM_DENSE_GAIN;
use crate::dense::mat::{add, gemm, Mat, MatRef};
use crate::dense::qr::Bound;
use crate::error::RslabError;
use crate::scalar::Scalar;

use super::low_rank::LowRank;
use super::matrix::Leaf;

pub(super) enum Sum<T> {
    Factored { terms: LowRank<T>, settled: usize },
    Dense(Mat<T>),
}

fn dense_is_smaller(rows: usize, cols: usize, rank: usize) -> bool {
    (rows + cols) * rank >= rows * cols
}

fn dense_is_cheaper(rows: usize, cols: usize, rank: usize) -> bool {
    dense_is_smaller(rows, cols, SUM_DENSE_GAIN * rank)
}

fn entries_of<T: Scalar>(block: &LowRank<T>) -> Mat<T> {
    let (u, v) = block.factors();
    let mut entries = Mat::zeros(block.rows(), block.cols());
    gemm(entries.as_mut(), false, u, v.t(), T::one());
    entries
}

impl<T: Scalar> Sum<T> {
    pub(super) fn zero(rows: usize, cols: usize) -> Self {
        Sum::Factored {
            terms: LowRank::zero(rows, cols),
            settled: 0,
        }
    }

    fn dims(&self) -> (usize, usize) {
        match self {
            Sum::Factored { terms, .. } => (terms.rows(), terms.cols()),
            Sum::Dense(entries) => (entries.rows(), entries.cols()),
        }
    }

    pub(super) fn add(
        &mut self,
        sign: T,
        at: (usize, usize),
        u: MatRef<'_, T>,
        v: MatRef<'_, T>,
        bound: Bound,
    ) -> Result<(), RslabError> {
        if u.cols() == 0 {
            return Ok(());
        }
        let (rows, cols) = self.dims();
        if let Sum::Factored { terms, .. } = self {
            if dense_is_smaller(rows, cols, terms.rank() + u.cols()) {
                *self = Sum::Dense(entries_of(terms));
            }
        }
        let (terms, settled) = match self {
            Sum::Dense(entries) => {
                let part = entries.as_mut().sub(at.0, u.rows(), at.1, v.rows());
                gemm(part, true, u, v.t(), sign);
                return Ok(());
            }
            Sum::Factored { terms, settled } => (terms, settled),
        };
        terms.append(sign, at, u, v);
        if *settled == 0 {
            *settled = terms.rank();
        } else if terms.rank() >= 2 * *settled {
            terms.truncate_to(bound)?;
            *settled = terms.rank();
        }
        if dense_is_cheaper(rows, cols, terms.rank()) {
            *self = Sum::Dense(entries_of(terms));
        }
        Ok(())
    }

    fn add_block(
        &mut self,
        at: (usize, usize),
        block: MatRef<'_, T>,
        bound: Bound,
    ) -> Result<(), RslabError> {
        if let Sum::Dense(entries) = self {
            let part = entries.as_mut().sub(at.0, block.rows(), at.1, block.cols());
            add(part, T::one(), block);
            return Ok(());
        }
        let compressed = LowRank::compressed(block.to_mat(), bound)?;
        let (u, v) = compressed.factors();
        self.add(T::one(), at, u, v, bound)
    }

    pub(super) fn settle(&mut self, bound: Bound) -> Result<(), RslabError> {
        if let Sum::Factored { terms, settled } = self {
            if terms.rank() > *settled {
                terms.truncate_to(bound)?;
                *settled = terms.rank();
            }
        }
        Ok(())
    }

    pub(super) fn add_part_of(
        &mut self,
        whole: &Sum<T>,
        at: (usize, usize),
        bound: Bound,
    ) -> Result<(), RslabError> {
        let (rows, cols) = self.dims();
        match whole {
            Sum::Factored { terms, .. } => {
                let (u, v) = terms.factors();
                let (u, v) = (
                    u.sub(at.0, rows, 0, u.cols()),
                    v.sub(at.1, cols, 0, v.cols()),
                );
                self.add(T::one(), (0, 0), u, v, bound)
            }
            Sum::Dense(entries) => {
                self.add_block((0, 0), entries.as_ref().sub(at.0, rows, at.1, cols), bound)
            }
        }
    }

    pub(super) fn add_part(
        &mut self,
        part: &Sum<T>,
        at: (usize, usize),
        bound: Bound,
    ) -> Result<(), RslabError> {
        match part {
            Sum::Factored { terms, .. } => {
                let (u, v) = terms.factors();
                self.add(T::one(), at, u, v, bound)
            }
            Sum::Dense(entries) => self.add_block(at, entries.as_ref(), bound),
        }
    }

    pub(super) fn add_to(self, leaf: &mut Leaf<T>, bound: Bound) -> Result<(), RslabError> {
        match (&mut *leaf, self) {
            (_, Sum::Factored { terms, .. }) if terms.rank() == 0 => {}
            (Leaf::Dense(entries), Sum::Factored { terms, .. }) => {
                let (u, v) = terms.factors();
                gemm(entries.as_mut(), true, u, v.t(), T::one());
            }
            (Leaf::Dense(entries), Sum::Dense(more)) => {
                add(entries.as_mut(), T::one(), more.as_ref())
            }
            (Leaf::LowRank(block), Sum::Factored { terms, .. }) => {
                let (u, v) = terms.factors();
                block.append_exact(T::one(), (0, 0), u, v);
                drop(terms);
                block.truncate_to(bound)?;
                if dense_is_smaller(block.rows(), block.cols(), block.rank()) {
                    *leaf = Leaf::Dense(entries_of(block));
                }
            }
            (Leaf::LowRank(block), Sum::Dense(mut entries)) => {
                let (u, v) = block.factors();
                gemm(entries.as_mut(), true, u, v.t(), T::one());
                *leaf = Leaf::Dense(Mat::zeros(0, 0));
                let compressed = LowRank::compressed(entries.clone(), bound)?;
                let (rows, cols) = (entries.rows(), entries.cols());
                *leaf = if dense_is_smaller(rows, cols, compressed.rank()) {
                    Leaf::Dense(entries)
                } else {
                    Leaf::LowRank(compressed)
                };
            }
        }
        Ok(())
    }

    pub(super) fn into_h2_leaf(self, bound: Bound) -> Result<Leaf<T>, RslabError> {
        match self {
            Sum::Factored { mut terms, .. } => {
                if terms.rank() > 0 {
                    terms.truncate_to(bound)?;
                }
                let full = terms.rows().min(terms.cols());
                if full > 0 && terms.rank() >= full {
                    Ok(Leaf::Dense(entries_of(&terms)))
                } else {
                    Ok(Leaf::LowRank(terms))
                }
            }
            Sum::Dense(entries) => {
                let (rows, cols) = (entries.rows(), entries.cols());
                let full = rows.min(cols);
                if full == 0 {
                    return Ok(Leaf::LowRank(LowRank::zero(rows, cols)));
                }
                let compressed = LowRank::compressed(entries.clone(), bound)?;
                if compressed.rank() >= full {
                    Ok(Leaf::Dense(entries))
                } else {
                    Ok(Leaf::LowRank(compressed))
                }
            }
        }
    }
}
