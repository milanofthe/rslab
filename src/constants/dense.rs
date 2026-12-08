//! The dense kernels of the hierarchical matrices.

/// Sweeps the one-sided Jacobi SVD takes at most over all column pairs
/// (1).
/// Used by: `dense::svd::jacobi_svd`.
/// Why: the iteration converges quadratically and takes 5 to 10 sweeps in
/// practice (Demmel and Veselic 1992); a matrix that needs more than this
/// holds entries that are not finite.
/// Contract: results (only where the budget is met: the SVD then fails).
pub const JACOBI_SWEEPS: usize = 60;

/// Columns from which the dense LU and its triangular solves split in two
/// halves joined by a GEMM; below, they run as scalar loops (columns).
/// Used by: `dense::lu`.
/// Why: a GEMM call's setup outweighs a tiny product, as for
/// [`SCALAR_GATE`](super::SCALAR_GATE), whose 4096 flops are a product of
/// this size cubed.
/// Contract: rounding (scalar multiply-add against the FMA of the GEMM).
pub const DENSE_LU_BLOCK: usize = 16;

/// Scalars of the entries of a block over those of the factors of its sum
/// of updates below which the sum is held dense (1).
/// Used by: `hmatrix::sum`.
/// Why: a term enters a dense sum by one GEMM, and a factored sum by a
/// truncation every time its columns have doubled, which costs several
/// times the GEMM on a small block. An LU of 18496 unknowns in leaves of 64
/// on one thread took 50.6 s at 1 (a dense sum only where it is the
/// smaller one), 37.8 s at 4, 43.8 s at 8, 47.1 s at 16 and 51.8 s at 32,
/// at a peak memory of 1.9, 2.3, 2.9, 4.3 and 5.2 GB.
/// Contract: rounding (the truncations a sum goes through).
pub const SUM_DENSE_GAIN: usize = 4;
