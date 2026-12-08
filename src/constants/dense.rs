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
