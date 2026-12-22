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

    pub(super) fn merge_full(&mut self, other: Sum<T>, bound: Bound) -> Result<(), RslabError> {
        debug_assert_eq!(self.dims(), other.dims());
        match (&mut *self, other) {
            (_, Sum::Factored { terms, .. }) if terms.rank() == 0 => Ok(()),
            (Sum::Factored { terms, .. }, rhs) if terms.rank() == 0 => {
                *self = rhs;
                Ok(())
            }
            (Sum::Dense(a), Sum::Dense(b)) => {
                add(a.as_mut(), T::one(), b.as_ref());
                Ok(())
            }
            (Sum::Dense(a), Sum::Factored { terms, .. }) => {
                let (u, v) = terms.factors();
                gemm(a.as_mut(), true, u, v.t(), T::one());
                Ok(())
            }
            (Sum::Factored { terms, .. }, Sum::Dense(mut b)) => {
                let (u, v) = terms.factors();
                gemm(b.as_mut(), true, u, v.t(), T::one());
                *self = Sum::Dense(b);
                Ok(())
            }
            (Sum::Factored { .. }, Sum::Factored { terms, .. }) => {
                let (u, v) = terms.factors();
                self.add(T::one(), (0, 0), u, v, bound)
            }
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
}

#[cfg(test)]
mod tests {
    use num_complex::Complex;

    use super::*;
    use crate::dense::tests::{distance, frobenius, random, Sample};
    use crate::rng::Rng;
    use crate::test_constants::LAPACK_THRESHOLD;

    fn as_dense<T: Scalar>(sum: &Sum<T>) -> Mat<T> {
        match sum {
            Sum::Dense(entries) => entries.clone(),
            Sum::Factored { terms, .. } => entries_of(terms),
        }
    }

    fn dense_sum<T: Scalar>(a: &Mat<T>, b: &Mat<T>) -> Mat<T> {
        assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
        Mat::from_fn(a.rows(), a.cols(), |i, j| a[(i, j)] + b[(i, j)])
    }

    fn factored_sum<T: Sample>(u: &Mat<T>, v: &Mat<T>, bound: Bound) -> Sum<T> {
        let mut sum = Sum::zero(u.rows(), v.rows());
        sum.add(T::one(), (0, 0), u.as_ref(), v.as_ref(), bound)
            .unwrap();
        assert!(matches!(sum, Sum::Factored { .. }));
        sum
    }

    fn merge_full_cases<T: Sample>() {
        let mut rng = Rng::new(71);
        let (m, n, k) = (40, 36, 2);
        let tol = LAPACK_THRESHOLD * m.max(n) as f64 * T::UNIT_ROUNDOFF;
        let bound = Bound::Relative(tol);

        let da: Mat<T> = random(m, n, &mut rng);
        let db: Mat<T> = random(m, n, &mut rng);
        let u1: Mat<T> = random(m, k, &mut rng);
        let v1: Mat<T> = random(n, k, &mut rng);
        let u2: Mat<T> = random(m, k, &mut rng);
        let v2: Mat<T> = random(n, k, &mut rng);

        let check_dense_merge = |mut lhs: Sum<T>, rhs: Sum<T>, a: &Mat<T>, b: &Mat<T>| {
            lhs.merge_full(rhs, bound).unwrap();
            assert!(matches!(lhs, Sum::Dense(_)));
            let expected = dense_sum(a, b);
            assert!(distance(&as_dense(&lhs), &expected) <= tol * (frobenius(a) + frobenius(b)));
        };

        check_dense_merge(Sum::Dense(da.clone()), Sum::Dense(db.clone()), &da, &db);

        let f1 = factored_sum(&u1, &v1, bound);
        let f1_dense = as_dense(&f1);
        check_dense_merge(Sum::Dense(da.clone()), f1, &da, &f1_dense);
        check_dense_merge(
            factored_sum(&u1, &v1, bound),
            Sum::Dense(db.clone()),
            &f1_dense,
            &db,
        );

        let mut ff = factored_sum(&u1, &v1, bound);
        let f2 = factored_sum(&u2, &v2, bound);
        let f2_dense = as_dense(&f2);
        ff.merge_full(f2, bound).unwrap();
        assert!(matches!(ff, Sum::Factored { .. }));
        let expected_ff = dense_sum(&f1_dense, &f2_dense);
        let ff_limit = ((2 * k) as f64).sqrt() * tol * frobenius(&expected_ff)
            + tol * (frobenius(&f1_dense) + frobenius(&f2_dense));
        assert!(distance(&as_dense(&ff), &expected_ff) <= ff_limit);

        let mut dup = factored_sum(&u1, &v1, bound);
        let dup_rhs = factored_sum(&u1, &v1, bound);
        let expected_dup = dense_sum(&f1_dense, &f1_dense);
        dup.merge_full(dup_rhs, bound).unwrap();
        assert!(matches!(&dup, Sum::Factored { terms, .. } if terms.rank() == k));
        let dup_limit = ((2 * k) as f64).sqrt() * tol * frobenius(&expected_dup)
            + tol * (frobenius(&f1_dense) + frobenius(&f1_dense));
        assert!(distance(&as_dense(&dup), &expected_dup) <= dup_limit);

        let k_promote = 3;
        let up1: Mat<T> = random(m, k_promote, &mut rng);
        let vp1: Mat<T> = random(n, k_promote, &mut rng);
        let up2: Mat<T> = random(m, k_promote, &mut rng);
        let vp2: Mat<T> = random(n, k_promote, &mut rng);
        let mut promoted = factored_sum(&up1, &vp1, bound);
        let promoted_rhs = factored_sum(&up2, &vp2, bound);
        let p1_dense = as_dense(&promoted);
        let p2_dense = as_dense(&promoted_rhs);
        let expected_p = dense_sum(&p1_dense, &p2_dense);
        promoted.merge_full(promoted_rhs, bound).unwrap();
        assert!(matches!(promoted, Sum::Dense(_)));
        let p_limit = ((2 * k_promote) as f64).sqrt() * tol * frobenius(&expected_p)
            + tol * (frobenius(&p1_dense) + frobenius(&p2_dense));
        assert!(distance(&as_dense(&promoted), &expected_p) <= p_limit);

        let mut z_dense = Sum::zero(m, n);
        z_dense.merge_full(Sum::Dense(da.clone()), bound).unwrap();
        assert!(matches!(z_dense, Sum::Dense(_)));
        assert_eq!(as_dense(&z_dense), da);

        let mut z_factored = Sum::zero(m, n);
        z_factored
            .merge_full(factored_sum(&u1, &v1, bound), bound)
            .unwrap();
        assert!(matches!(&z_factored, Sum::Factored { terms, .. } if terms.rank() == k));
        assert_eq!(as_dense(&z_factored), f1_dense);

        let mut dense_z = Sum::Dense(da.clone());
        dense_z.merge_full(Sum::zero(m, n), bound).unwrap();
        assert!(matches!(dense_z, Sum::Dense(_)));
        assert_eq!(as_dense(&dense_z), da);

        let mut factored_z = factored_sum(&u1, &v1, bound);
        factored_z.merge_full(Sum::zero(m, n), bound).unwrap();
        assert!(matches!(&factored_z, Sum::Factored { terms, .. } if terms.rank() == k));
        assert_eq!(as_dense(&factored_z), f1_dense);

        let mut z_z: Sum<T> = Sum::zero(m, n);
        z_z.merge_full(Sum::zero(m, n), bound).unwrap();
        assert!(matches!(&z_z, Sum::Factored { terms, .. } if terms.rank() == 0));
    }

    #[test]
    fn merge_full_f64() {
        merge_full_cases::<f64>();
    }

    #[test]
    fn merge_full_complex_f64() {
        merge_full_cases::<Complex<f64>>();
    }
}
