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

/// Order up to which the `f64` dense LU runs unblocked SIMD column elimination
/// before switching to recursive GEMM-blocked elimination (rows).
/// Used by: `dense::lu`.
/// Why: a `64 x 64` column-major `f64` matrix takes 32 KiB and stays in L1
/// cache, where contiguous SIMD FMA column updates outpace GEMM packing;
/// above 64 the recursive split into `gemm` wins.
/// Contract: rounding (unblocked SIMD FMA against GEMM blocking).
pub const DENSE_LU_UNBLOCKED_MAX: usize = 64;

/// Right-hand side columns up to which a small column-major triangular solve
/// runs directly over contiguous columns instead of recursing into GEMM
/// (columns).
/// Used by: `dense::lu::Lu::forward`, `dense::lu::Lu::backward`.
/// Why: for narrow right-hand sides on leaf-sized factors (up to
/// [`DENSE_LU_UNBLOCKED_MAX`]), direct contiguous column updates avoid
/// repeated small-GEMM packing and negative-stride reversals.
/// Contract: rounding (column AXPY order against GEMM blocking).
pub const DENSE_TRI_DIRECT_COLS: usize = 4;

/// Maximum system order vectorized across systems in `dense::solve_batch_into`
/// (rows).
/// Used by: `dense::batch_lu`.
/// Why: matches [`DENSE_LU_BLOCK`]; systems up to 16 fit their transposed
/// SIMD-lane workspace in L1 cache and registers, while larger systems gain
/// more from within-system SIMD and GEMM blocking.
/// Contract: timing.
pub const DENSE_BATCH_MAX_N: usize = 16;

/// Right-hand sides handled per pass in the cross-system SIMD batch kernel
/// (right-hand sides).
/// Used by: `dense::batch_lu`.
/// Why: four right-hand side columns per lane group keep the stack workspace
/// small while amortizing the LU factorization over every right-hand side.
/// Contract: timing.
pub const DENSE_BATCH_MAX_K: usize = 4;

/// Maximum `f64` SIMD lane width supported for stack lane staging buffers
/// (lanes).
/// Used by: `dense::batch_lu`.
/// Why: AVX-512 holds 8 `f64` lanes per 512-bit register; AVX2 holds 4 and
/// SSE2/NEON hold 2.
/// Contract: timing.
pub const DENSE_MAX_SIMD_LANES: usize = 8;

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

/// Columns of a panel of the Hessenberg reduction (columns).
/// Used by: `dense::hessenberg::reduce`.
/// Why: a panel's columns are reduced with products of the trailing matrix
/// by one vector each, and the rest of the matrix once per panel with
/// products of this inner size. On a Ryzen 9 5950X on one thread the
/// eigenvalues of random complex f64 matrices took 0.514 and 2.69 ms at
/// order 50 and 100 with panels of 32 (LAPACK's `ILAENV` size of
/// `xGEHRD`), 0.470 and 2.53 ms with 16, 0.465 and 2.53 ms with 8, and
/// 0.582 and 3.26 ms with 1; at order 560 and 1000 the panels of 16, 24
/// and 32 took the same time within 2% for all four types on one thread
/// and on 8 workers.
/// Contract: rounding (the order of the updates).
pub const HESSENBERG_PANEL: usize = 16;

/// Rows from which the QR iteration of the Schur form, and of a deflation
/// window, runs as multishift sweeps with aggressive early deflation;
/// below, as the double-shift iteration with two shifts per step (rows).
/// Used by: `dense::schur::multishift`, `dense::schur::aed`.
/// Why: where the two meet in time. LAPACK's `IPARMQ` takes 75. On a Ryzen
/// 9 5950X on one thread the eigenvalues of random matrices of order 100
/// took 1.88, 4.11, 1.41 and 3.33 ms (f64, complex f64, f32, complex f32)
/// from 75 and 1.63, 3.87, 1.17 and 3.20 ms from 120; at order 160, 6.13,
/// 12.69, 4.25 and 8.94 ms from 120 and 5.36, 13.46, 3.64 and 11.03 ms from
/// 200.
/// Contract: rounding (the shifts and the order of the steps).
pub const SCHUR_BLOCKED_MIN: usize = 120;

/// Sweeps without a deflation after which a sweep takes exceptional
/// shifts (1).
/// Used by: `dense::schur::multishift`.
/// Why: LAPACK's `KEXSH` of `xLAQR0`.
/// Contract: rounding (the shifts of a stalled iteration).
pub const SCHUR_EXCEPTIONAL_PERIOD: usize = 6;

/// Sweeps without a deflation after which the deflation window doubles
/// (1).
/// Used by: `dense::schur::multishift`.
/// Why: LAPACK's `KEXNW` of `xLAQR0`.
/// Contract: rounding (the windows of a stalled iteration).
pub const SCHUR_GROWING_WINDOW: usize = 5;

/// Share of the deflation window that deflates from which the next window
/// follows at once, without a sweep in between (1).
/// Used by: `dense::schur::multishift`.
/// Why: LAPACK's `NIBBLE` of `IPARMQ` (14 percent).
/// Contract: rounding (when a sweep runs).
pub const SCHUR_NIBBLE: f64 = 0.14;

/// Shifts of a multishift sweep, and rows of its deflation window, per root
/// of the rows of the active block (1).
/// Used by: `dense::schur::multishift`.
/// Why: LAPACK's `IPARMQ` takes about the rows over their binary
/// logarithm up to 590 rows and 64 shifts up to 3000, with windows half as
/// wide again from 500 rows. On a Ryzen 9 5950X on one thread the
/// eigenvalues of random matrices of order 320, 560, 1000 and 2000 (f64)
/// took 26.1, 92.7, 360 and 2404 ms with three quarters of those shifts and
/// windows as wide as the shifts, 25.8, 91.6, 363 and 2202 ms at 1.5 per
/// root, and 27.3, 91.6, 358 and 2153 ms at 2 per root; complex f32 took
/// 38.1, 127.5, 471 and 2976 ms, 38.0, 122.5, 484 and 2900 ms, and 38.8,
/// 126.1, 479 and 2831 ms.
/// Contract: rounding (the shifts and the order of the steps).
pub const SCHUR_SHIFTS_PER_ROOT: f64 = 1.5;

/// Shifts of a sweep from which its reflections are gathered in a small
/// unitary matrix and the rest of the matrix is updated by products with it
/// (shifts).
/// Used by: `dense::schur::sweep`.
/// Why: LAPACK's `KACMIN` of `IPARMQ`.
/// Contract: rounding (the order of the updates).
pub const SWEEP_ACCUMULATE_SHIFTS: usize = 14;

/// Times a reflection rescales a column whose length is below the safe
/// minimum over the unit roundoff before it gives up rescaling (1).
/// Used by: `dense::hessenberg::larfg`.
/// Why: LAPACK's `xLARFG` (20); each rescaling multiplies by the inverse
/// of that floor, so a column of nonzero length reaches it in one or two.
/// Contract: results (only for columns of subnormal length).
pub const LARFG_RESCALES: usize = 20;

/// Rows of a piece of the product of the trailing matrix by a reflection
/// in a panel of the Hessenberg reduction, which runs on the lent workers
/// by pieces of rows (rows).
/// Used by: `dense::hessenberg::reduce`.
/// Why: the product reads the trailing matrix once and is bound by memory.
/// Machine: a Ryzen 9 5950X on 8 workers, the eigenvalues of random
/// matrices of order 1000: the reduction took 139 ms (f64) and 211 ms
/// (complex f64) in pieces of 16 rows, 65 and 148 ms in pieces of 128, 78
/// and 268 ms in pieces of 512, and 88 and 405 ms in one piece.
/// Contract: timing (each row is the same product in any piece).
pub const HESSENBERG_PRODUCT_ROWS: usize = 128;

/// Rows of the reflection that moves a bulge of two shifts one row down the
/// subdiagonal of a Hessenberg matrix (rows).
/// Used by: `dense::schur` (the double-shift steps, the sweeps, the swaps
/// of a block of two with one of one).
/// Why: the bulge of two shifts spans the column of the shifts and the two
/// rows below it.
/// Contract: definition.
pub const BULGE_ROWS: usize = 3;

/// Most rows of the two adjacent diagonal blocks of a real Schur form that
/// a swap exchanges (rows).
/// Used by: `dense::schur::reorder`.
/// Why: two blocks of two.
/// Contract: definition.
pub const SWAP_ROWS: usize = 4;

/// Rows of the active block that the budget of the QR iteration counts at
/// least (rows).
/// Used by: `dense::schur::lahqr`, `dense::schur::multishift`.
/// Why: LAPACK's `ITMAX = 30 * max(10, nh)` of `xLAHQR` and `xLAQR0`.
/// Contract: results (only where the iteration does not converge).
pub const QR_BUDGET_MIN_ROWS: usize = 10;

/// Units of roundoff of the discriminant of a real block of two from which
/// its eigenvalues are taken as real and the block is split (1).
/// Used by: `dense::schur::lahqr::lanv2`.
/// Why: LAPACK's `MULTPL` of `xLANV2`.
/// Contract: rounding (where a block of two with nearly equal eigenvalues
/// splits).
pub const LANV2_SPLIT_ULPS: f64 = 4.0;

/// Units of roundoff of the largest entry of two blocks up to which the
/// entries that a swap of the blocks zeroes may be off before it is refused
/// (1).
/// Used by: `dense::schur::reorder::swap`.
/// Why: LAPACK's `TEN` of `xLAEXC`.
/// Contract: results (whether a swap of ill-conditioned blocks happens).
pub const SWAP_TEST_ULPS: f64 = 10.0;

/// Parts of the matrix of which a deflation window spans at most one, and
/// the shifts of a sweep at most one of twice as many (1).
/// Used by: `dense::schur::multishift`.
/// Why: LAPACK's `NWMAX = (N - 1) / 3` and `NSMAX = (N - 3) / 6` of
/// `xLAQR0`, which keep the window and the sweep's workspace inside the
/// matrix.
/// Contract: rounding (the widths of windows and sweeps of small matrices).
pub const SCHUR_WINDOW_SHARE: usize = 3;

/// See [`SCHUR_WINDOW_SHARE`] (1).
/// Used by: `dense::schur::multishift`.
/// Why: LAPACK's `NSMAX = (N - 3) / 6` of `xLAQR0`.
/// Contract: rounding (the shifts of sweeps on small matrices).
pub const SCHUR_SHIFT_SHARE: usize = 6;
