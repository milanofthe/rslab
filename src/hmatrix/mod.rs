//! The building blocks of hierarchical matrices: a dense operator whose
//! far interactions are of low rank, held as blocks that are dense or
//! factored (<https://github.com/milanofthe/rslab/issues/310>).
//!
//! [`LowRank`] is a block `U V^T` in factored form. The caller compresses
//! an admissible block of its operator into the factors (by a cross
//! approximation or an interpolation), and a sum of such blocks is
//! truncated back to the rank its singular values call for.
//!
//! [`HMatrix`] is the operator on a [`ClusterTree`] of its unknowns, built
//! from the blocks a [`BlockSource`] fills, and a
//! [`LinearOperator`](crate::LinearOperator) for the Krylov solvers.
//!
//! [`HLu`] is its LU factorization at a truncation tolerance
//! ([`HMatrix::lu`]), a [`Preconditioner`](crate::Preconditioner) that holds
//! the far interactions of the operator as well as the near ones.
//!
//! [`MatchedBlocks`] puts the large entries of an operator on the diagonal
//! before it is factored, by a [`Transversal`](crate::Transversal) of it:
//! the LU pivots within a diagonal leaf alone.

mod low_rank;
mod lu;
mod matched;
mod matrix;
mod plan;
mod sum;
#[cfg(test)]
mod tests;
mod tree;

pub use low_rank::LowRank;
pub use lu::HLu;
pub use matched::MatchedBlocks;
pub use matrix::{dense_block, BlockSource, HMatrix};
pub use tree::{Cluster, ClusterTree};
