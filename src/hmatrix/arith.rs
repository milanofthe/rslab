//! The truncated sums and products of blocks: a low-rank term added to a
//! block ([`Block::add_low_rank`]) and the product of two blocks subtracted
//! from a third ([`Block::mul_sub`]), every sum of low-rank terms truncated
//! at a tolerance ([`LowRank::truncate`]).
//!
//! A product with a low-rank or a dense factor is of low rank and enters as
//! such. Two split factors multiply half by half, into the four blocks of a
//! split target, or into four low-rank blocks that enter a target without
//! halves as one.
//! <https://github.com/milanofthe/rslab/issues/311>

use crate::dense::mat::{gemm, Mat, MatRef};
use crate::error::RslabError;
use crate::scalar::Scalar;

use super::low_rank::LowRank;
use super::matrix::{Block, Quad};

impl<T: Scalar> Quad<T> {
    fn of_rank_zero(rows: [usize; 2], cols: [usize; 2]) -> Self {
        let kids = [(0, 0), (0, 1), (1, 0), (1, 1)]
            .map(|(i, j)| Block::LowRank(LowRank::zero(rows[i], cols[j])));
        Quad { rows, cols, kids }
    }

    fn mul_sub(&mut self, a: &Quad<T>, b: &Quad<T>, tol: f64) -> Result<(), RslabError> {
        for (at, target) in self.kids.iter_mut().enumerate() {
            let (i, j) = (at / 2, at % 2);
            target.mul_sub(&a.kids[2 * i], &b.kids[j], tol)?;
            target.mul_sub(&a.kids[2 * i + 1], &b.kids[2 + j], tol)?;
        }
        Ok(())
    }
}

impl<T: Scalar> Block<T> {
    pub(super) fn to_dense(&self) -> Mat<T> {
        let (rows, cols) = self.dims();
        let mut dense = Mat::zeros(rows, cols);
        self.apply_add(
            false,
            T::one(),
            Mat::identity(cols).as_ref(),
            dense.as_mut(),
        );
        dense
    }

    fn to_low_rank(&self) -> LowRank<T> {
        let (rows, cols) = self.dims();
        match self {
            Block::LowRank(block) => block.clone(),
            Block::Dense(entries) if rows <= cols => {
                LowRank::of_factors(Mat::identity(rows), entries.as_ref().t().to_mat())
            }
            Block::Dense(entries) => LowRank::of_factors(entries.clone(), Mat::identity(cols)),
            Block::Split(quad) => {
                let mut sum = LowRank::zero(rows, cols);
                for (at, kid) in quad.kids.iter().enumerate() {
                    let part = kid.to_low_rank();
                    let (u, v) = part.factors();
                    let (above, left) = ([0, quad.rows[0]][at / 2], [0, quad.cols[0]][at % 2]);
                    let padded = |f: MatRef<'_, T>, before: usize, all: usize| {
                        Mat::from_fn(all, f.cols(), |i, c| match i.checked_sub(before) {
                            Some(at) if at < f.rows() => f.get(at, c),
                            _ => T::zero(),
                        })
                    };
                    sum.append(
                        T::one(),
                        padded(u, above, rows).as_ref(),
                        padded(v, left, cols).as_ref(),
                    );
                }
                sum
            }
        }
    }

    pub(super) fn add_low_rank(
        &mut self,
        sign: T,
        u: MatRef<'_, T>,
        v: MatRef<'_, T>,
        tol: f64,
    ) -> Result<(), RslabError> {
        if u.cols() == 0 {
            return Ok(());
        }
        match self {
            Block::Dense(entries) => gemm(entries.as_mut(), true, u, v.t(), sign),
            Block::LowRank(block) => {
                block.append(sign, u, v);
                block.truncate(tol)?;
            }
            Block::Split(quad) => {
                let ((u0, u1), (v0, v1)) = (u.split_rows(quad.rows[0]), v.split_rows(quad.cols[0]));
                for (kid, (u, v)) in
                    quad.kids
                        .iter_mut()
                        .zip([(u0, v0), (u0, v1), (u1, v0), (u1, v1)])
                {
                    kid.add_low_rank(sign, u, v, tol)?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn mul_sub(
        &mut self,
        a: &Block<T>,
        b: &Block<T>,
        tol: f64,
    ) -> Result<(), RslabError> {
        let ((rows, inner), (_, cols)) = (a.dims(), b.dims());
        let times_b = |x: MatRef<'_, T>| {
            let mut b_t_x = Mat::zeros(cols, x.cols());
            b.apply_add(true, T::one(), x, b_t_x.as_mut());
            b_t_x
        };
        let a_times = |x: MatRef<'_, T>| {
            let mut a_x = Mat::zeros(rows, x.cols());
            a.apply_add(false, T::one(), x, a_x.as_mut());
            a_x
        };
        let minus = -T::one();
        match (a, b, &mut *self) {
            (Block::Dense(a), Block::Dense(b), Block::Dense(c)) => {
                gemm(c.as_mut(), true, a.as_ref(), b.as_ref(), minus);
                Ok(())
            }
            (Block::LowRank(a), _, _) => {
                let (u, v) = a.factors();
                self.add_low_rank(minus, u, times_b(v).as_ref(), tol)
            }
            (_, Block::LowRank(b), _) => {
                let (u, v) = b.factors();
                self.add_low_rank(minus, a_times(u).as_ref(), v, tol)
            }
            (Block::Dense(a), _, _) if rows <= inner => self.add_low_rank(
                minus,
                Mat::identity(rows).as_ref(),
                times_b(a.as_ref().t()).as_ref(),
                tol,
            ),
            (Block::Dense(a), _, _) => self.add_low_rank(
                minus,
                a.as_ref(),
                times_b(Mat::identity(inner).as_ref()).as_ref(),
                tol,
            ),
            (_, Block::Dense(b), _) if cols <= inner => self.add_low_rank(
                minus,
                a_times(b.as_ref()).as_ref(),
                Mat::identity(cols).as_ref(),
                tol,
            ),
            (_, Block::Dense(b), _) => self.add_low_rank(
                minus,
                a_times(Mat::identity(inner).as_ref()).as_ref(),
                b.as_ref().t(),
                tol,
            ),
            (Block::Split(a), Block::Split(b), Block::Split(c)) => c.mul_sub(a, b, tol),
            (Block::Split(a), Block::Split(b), _) => {
                let mut parts = Quad::of_rank_zero(a.rows, b.cols);
                parts.mul_sub(a, b, tol)?;
                let sum = Block::Split(Box::new(parts)).to_low_rank();
                let (u, v) = sum.factors();
                self.add_low_rank(T::one(), u, v, tol)
            }
        }
    }
}
