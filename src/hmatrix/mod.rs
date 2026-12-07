//! Hierarchical matrices: a dense operator as blocks that are dense or of
//! low rank, with their arithmetic at a truncation tolerance
//! (<https://github.com/milanofthe/rslab/issues/310>).
//!
//! The building block is [`LowRank`], a block `U V^T` in factored form: the
//! caller compresses an admissible block of its operator into the factors
//! (by a cross approximation or an interpolation), and the sums of such
//! blocks are truncated back to the rank their singular values call for.

mod low_rank;
#[cfg(test)]
mod tests;

pub use low_rank::LowRank;
