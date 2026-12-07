//! The dense kernels of the hierarchical matrices.

/// Sweeps the one-sided Jacobi SVD takes at most over all column pairs
/// (1).
/// Used by: `dense::svd::jacobi_svd`.
/// Why: the iteration converges quadratically and takes 5 to 10 sweeps in
/// practice (Demmel and Veselic 1992); a matrix that needs more than this
/// holds entries that are not finite.
/// Contract: results (only where the budget is met: the SVD then fails).
pub const JACOBI_SWEEPS: usize = 60;
