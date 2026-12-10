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

/// Entries of a block that the cross approximation reads where its rule to
/// end holds, on rows it has not read yet (1).
/// Used by: `hmatrix::cross`.
/// Why: the rule looks at one row and one column, so a part of the block
/// that none of the rows read so far touches stays unseen. The chance that
/// this many entries all miss a part that holds a quarter of the block is
/// 0.75^48 = 1.0e-6, and they cost less than one row of a large block.
/// Contract: results (the rows a cross approximation reads).
pub const CROSS_PROBE_ENTRIES: usize = 48;

/// Entries of a block that factors of rank zero or one are compared with
/// before they are taken (1).
/// Used by: `hmatrix::cross`.
/// Why: a first row that misses the block ends the approximation at once
/// with factors that explain nothing. The comparison is to catch that case
/// and no small error, so a few entries do.
/// Contract: results (whether another first row is tried).
pub const CROSS_CHECK_ENTRIES: usize = 12;

/// Largest misfit of factors of rank zero or one on a compared entry, as a
/// share of the largest compared entry (1).
/// Used by: `hmatrix::cross`.
/// Why: factors that miss the block are off by the entry itself, a share
/// of one, and factors that follow it are off by the tolerance. The value
/// lies two orders below the first and above any tolerance of a block.
/// Contract: results (whether another first row is tried).
pub const CROSS_CHECK_MISFIT: f64 = 1e-2;

/// Rows, evenly spaced over a block, that the cross approximation tries as
/// its first row (1).
/// Used by: `hmatrix::cross`.
/// Why: the first row has to touch the block. The first of them that holds
/// an entry is taken, and the others are tried where factors of rank zero
/// or one do not follow the block.
/// Contract: results (the rows a cross approximation reads).
pub const CROSS_FIRST_ROWS: usize = 5;
