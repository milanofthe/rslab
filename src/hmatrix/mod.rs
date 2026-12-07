//! The building blocks of hierarchical matrices: a dense operator whose
//! far interactions are of low rank, held as blocks that are dense or
//! factored (<https://github.com/milanofthe/rslab/issues/310>).
//!
//! [`LowRank`] is a block `U V^T` in factored form. The caller compresses
//! an admissible block of its operator into the factors (by a cross
//! approximation or an interpolation), and a sum of such blocks is
//! truncated back to the rank its singular values call for.

mod low_rank;
#[cfg(test)]
mod tests;

pub use low_rank::LowRank;
