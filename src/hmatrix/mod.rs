//! The building blocks of hierarchical matrices: a dense operator whose
//! far interactions are of low rank, held as blocks that are dense or
//! factored (<https://github.com/milanofthe/rslab/issues/310>).
//!
//! [`LowRank`] is a block `U V^T` in factored form. An admissible block of
//! an operator is compressed into the factors from its entries by the
//! adaptive cross approximation ([`cross`]) or by a way of the caller, and
//! a sum of such blocks is truncated back to the rank its singular values
//! call for.
//!
//! [`HMatrix`] is the operator on a [`ClusterTree`] of its unknowns, built
//! from the blocks a [`BlockSource`] fills, and a
//! [`LinearOperator`](crate::LinearOperator) for the Krylov solvers. The
//! tree comes from the caller or from the boxes of the supports of the
//! unknowns ([`ClusterTree::bisected`], [`Bounds`]).
//!
//! [`HLu`] is its LU factorization at a truncation tolerance
//! ([`HMatrix::lu`]), a [`Preconditioner`](crate::Preconditioner) that holds
//! the far interactions of the operator as well as the near ones.
//!
//! The LU pivots within a diagonal leaf alone. An operator whose large
//! entries lie outside the diagonal leaves is factored in its matched form
//! ([`Transversal`](crate::Transversal)), which has them on the diagonal.

mod access;
mod basis;
mod coupling;
mod cross;
mod geometry;
mod h2_compose;
mod h2_factor;
mod h2_lu;
mod h2_matrix;
#[cfg(test)]
mod h2_tests;
mod low_rank;
mod lu;
mod matrix;
mod plan;
mod product;
mod sum;
#[cfg(test)]
mod tests;
mod tree;

pub use crate::dense::qr::Bound;
pub use basis::{BasisWeight, ClusterBasis, H2Options};
pub use cross::cross;
pub use geometry::{Bounds, Halving};
pub use h2_compose::{H2ComposePlan, H2Term, SparseMap};
pub use h2_lu::H2Lu;
pub use h2_matrix::H2Matrix;
pub use low_rank::LowRank;
pub use lu::HLu;
pub use matrix::{BlockSource, Entries, HMatrix};
pub use tree::{Cluster, ClusterTree};
