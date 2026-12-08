//! The LU factorization of a hierarchical matrix and the solves with it.
//!
//! The factors keep the blocks of the matrix: `L` is unit lower and `U`
//! upper triangular in the blocks, and a diagonal leaf is a dense LU with
//! partial pivoting. No pivot leaves its leaf, so the rows of a leaf must
//! hold a pivot for each of its columns once the leaves before it are
//! eliminated.
//! <https://github.com/milanofthe/rslab/issues/311>

use crate::dense::lu::Lu;
use crate::dense::mat::{Mat, MatMut};
use crate::error::RslabError;
use crate::numeric::krylov::Preconditioner;
use crate::scalar::Scalar;

use super::matrix::{Block, HMatrix};

enum Factor<T> {
    Leaf(Lu<T>),
    Split(Box<Halves<T>>),
}

struct Halves<T> {
    first: Factor<T>,
    second: Factor<T>,
    lower: Block<T>,
    upper: Block<T>,
    rows_of_first: usize,
}

fn factored<T: Scalar>(diagonal: Block<T>, tol: f64) -> Result<Factor<T>, RslabError> {
    match diagonal {
        Block::Dense(entries) => Lu::factor(entries, 0.0)
            .map(Factor::Leaf)
            .ok_or(RslabError::NumericallyRankDeficient),
        Block::LowRank(_) => Err(RslabError::InvalidInput(
            "a block of a cluster with itself is admissible".to_string(),
        )),
        Block::Split(quad) => {
            let rows_of_first = quad.rows[0];
            let [a, mut upper, mut lower, mut d] = quad.kids;
            let first = factored(a, tol)?;
            first.solve_lower(&mut upper, tol)?;
            first.solve_upper(&mut lower, tol)?;
            d.mul_sub(&lower, &upper, tol)?;
            let second = factored(d, tol)?;
            Ok(Factor::Split(Box::new(Halves {
                first,
                second,
                lower,
                upper,
                rows_of_first,
            })))
        }
    }
}

impl<T: Scalar> Factor<T> {
    fn forward(&self, x: MatMut<'_, T>) {
        match self {
            Factor::Leaf(lu) => lu.forward(x),
            Factor::Split(halves) => {
                let (mut x0, mut x1) = x.split_rows(halves.rows_of_first);
                halves.first.forward(x0.rb_mut());
                halves
                    .lower
                    .apply_add(false, -T::one(), x0.rb(), x1.rb_mut());
                halves.second.forward(x1);
            }
        }
    }

    fn backward(&self, x: MatMut<'_, T>) {
        match self {
            Factor::Leaf(lu) => lu.backward(x),
            Factor::Split(halves) => {
                let (mut x0, mut x1) = x.split_rows(halves.rows_of_first);
                halves.second.backward(x1.rb_mut());
                halves
                    .upper
                    .apply_add(false, -T::one(), x1.rb(), x0.rb_mut());
                halves.first.backward(x0);
            }
        }
    }

    fn backward_transposed(&self, x: MatMut<'_, T>) {
        match self {
            Factor::Leaf(lu) => lu.backward_transposed(x),
            Factor::Split(halves) => {
                let (mut x0, mut x1) = x.split_rows(halves.rows_of_first);
                halves.first.backward_transposed(x0.rb_mut());
                halves
                    .upper
                    .apply_add(true, -T::one(), x0.rb(), x1.rb_mut());
                halves.second.backward_transposed(x1);
            }
        }
    }

    fn solve_lower(&self, b: &mut Block<T>, tol: f64) -> Result<(), RslabError> {
        match (self, &mut *b) {
            (_, Block::Dense(entries)) => self.forward(entries.as_mut()),
            (_, Block::LowRank(block)) => self.forward(block.factors_mut().0),
            (Factor::Split(halves), Block::Split(quad)) => {
                let [b00, b01, b10, b11] = &mut quad.kids;
                halves.first.solve_lower(b00, tol)?;
                halves.first.solve_lower(b01, tol)?;
                b10.mul_sub(&halves.lower, b00, tol)?;
                b11.mul_sub(&halves.lower, b01, tol)?;
                halves.second.solve_lower(b10, tol)?;
                halves.second.solve_lower(b11, tol)?;
            }
            (Factor::Leaf(_), Block::Split(_)) => {
                let mut dense = b.to_dense();
                self.forward(dense.as_mut());
                *b = Block::Dense(dense);
            }
        }
        Ok(())
    }

    fn solve_upper(&self, b: &mut Block<T>, tol: f64) -> Result<(), RslabError> {
        match (self, &mut *b) {
            (_, Block::Dense(entries)) => self.backward_transposed(entries.as_mut().t()),
            (_, Block::LowRank(block)) => self.backward_transposed(block.factors_mut().1),
            (Factor::Split(halves), Block::Split(quad)) => {
                let [b00, b01, b10, b11] = &mut quad.kids;
                halves.first.solve_upper(b00, tol)?;
                halves.first.solve_upper(b10, tol)?;
                b01.mul_sub(b00, &halves.upper, tol)?;
                b11.mul_sub(b10, &halves.upper, tol)?;
                halves.second.solve_upper(b01, tol)?;
                halves.second.solve_upper(b11, tol)?;
            }
            (Factor::Leaf(_), Block::Split(_)) => {
                let mut dense = b.to_dense();
                self.backward_transposed(dense.as_mut().t());
                *b = Block::Dense(dense);
            }
        }
        Ok(())
    }

    fn for_each_block(&self, f: &mut impl FnMut(&Block<T>)) {
        if let Factor::Split(halves) = self {
            halves.first.for_each_block(f);
            f(&halves.lower);
            f(&halves.upper);
            halves.second.for_each_block(f);
        }
    }

    fn leaf_entries(&self) -> usize {
        match self {
            Factor::Leaf(lu) => lu.n() * lu.n(),
            Factor::Split(halves) => halves.first.leaf_entries() + halves.second.leaf_entries(),
        }
    }
}

/// The LU factorization of an [`HMatrix`] at a truncation tolerance
/// ([`HMatrix::lu`]): a [`Preconditioner`] for the Krylov solvers, and at a
/// tolerance near the rounding of the scalar a direct solver.
pub struct HLu<T> {
    order: Vec<usize>,
    root: Factor<T>,
}

impl<T: Scalar> HMatrix<T> {
    /// The LU factorization of the matrix in its blocks. Every sum of
    /// low-rank terms that the elimination makes is truncated at `tol`
    /// times its largest singular value ([`LowRank::truncate`]), so a
    /// smaller tolerance gives factors of higher ranks that are closer to
    /// those of the matrix, and a tolerance of zero drops nothing.
    ///
    /// The matrix itself is kept, so the factors take their memory beside
    /// it.
    ///
    /// Fails with [`RslabError::NumericallyRankDeficient`] where a diagonal
    /// leaf has no pivot above zero for one of its columns, with
    /// [`RslabError::InvalidInput`] where the block of a cluster with itself
    /// is of low rank, and with [`RslabError::NotConverged`] where a
    /// truncation meets entries that are not finite.
    ///
    /// [`LowRank::truncate`]: super::LowRank::truncate
    pub fn lu(&self, tol: f64) -> Result<HLu<T>, RslabError> {
        Ok(HLu {
            order: self.order.clone(),
            root: factored(self.root.clone(), tol)?,
        })
    }
}

impl<T: Scalar> HLu<T> {
    /// The scalars the factors hold.
    pub fn stored(&self) -> usize {
        let mut scalars = self.root.leaf_entries();
        self.root
            .for_each_block(&mut |block| scalars += block.stored());
        scalars
    }

    /// The largest rank of a low-rank block of the factors.
    pub fn max_rank(&self) -> usize {
        let mut largest = 0;
        self.root
            .for_each_block(&mut |block| largest = largest.max(block.max_rank()));
        largest
    }
}

impl<T: Scalar> Preconditioner<T> for HLu<T> {
    fn apply(&self, r: &[T], z: &mut [T]) -> Result<(), RslabError> {
        self.apply_block(r, z, 1, self.order.len())
    }

    fn apply_block(&self, r: &[T], z: &mut [T], s: usize, n: usize) -> Result<(), RslabError> {
        for (got, expected) in [(n, self.order.len()), (r.len(), n * s), (z.len(), n * s)] {
            if got != expected {
                return Err(RslabError::DimensionMismatch { expected, got });
            }
        }
        let mut x = Mat::from_fn(n, s, |p, c| r[c * n + self.order[p]]);
        self.root.forward(x.as_mut());
        self.root.backward(x.as_mut());
        for c in 0..s {
            for (p, &unknown) in self.order.iter().enumerate() {
                z[c * n + unknown] = x[(p, c)];
            }
        }
        Ok(())
    }
}
