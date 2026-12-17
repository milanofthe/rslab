//! Routing thresholds for the automatic path's dense backend
//! (`AutoBackend::Dense`).

/// Matrix order up to which [`AutoSymbolic`](crate::AutoSymbolic) always routes
/// to [`AutoBackend::Dense`](crate::AutoBackend::Dense) when exact pivoting is
/// requested, regardless of sparsity (rows).
/// Used by: `numeric::auto`.
/// Why: measured on a Ryzen 9 9900X (serial refactor + solve on 3-nnz/row
/// oscillator Jacobians): dense LU beats KLU at n = 2 (17 vs 133 ns), n = 8
/// (185 vs 330 ns), and n = 16 (418 vs 618 ns), crossing over at n = 20
/// (646 vs 506 ns).
/// Contract: results (the backend chosen).
pub const AUTO_DENSE_ALWAYS_MAX_N: usize = 16;

/// Maximum matrix order considered for [`AutoBackend::Dense`](crate::AutoBackend::Dense)
/// on dense or fill-heavy patterns (rows).
/// Used by: `numeric::auto`.
/// Why: measured on a Ryzen 9 9900X on dense matrices: unblocked SIMD dense LU
/// beats KLU by 1.6x to 3.9x up to n = 64 (8.9 us vs 15.3 us at n = 64),
/// matching [`DENSE_LU_UNBLOCKED_MAX`](super::DENSE_LU_UNBLOCKED_MAX).
/// Contract: results (the backend chosen).
pub const AUTO_DENSE_MAX_N: usize = 64;

/// Minimum input density `nnz / n^2` at which patterns with order between
/// [`AUTO_DENSE_ALWAYS_MAX_N`] and [`AUTO_DENSE_MAX_N`] route directly to
/// [`AutoBackend::Dense`](crate::AutoBackend::Dense) without sparse ordering
/// (1).
/// Used by: `numeric::auto`.
/// Why: above a quarter full at orders up to 64, sparse fill rapidly approaches
/// dense and SIMD dense LU outperforms KLU's indirect updates.
/// Contract: results (the backend chosen).
pub const AUTO_DENSE_MIN_DENSITY: f64 = 0.25;

/// Minimum predicted KLU factor fill `factor_nnz / n^2` at which sparser
/// patterns with order up to [`AUTO_DENSE_MAX_N`] route to
/// [`AutoBackend::Dense`](crate::AutoBackend::Dense) (1).
/// Used by: `numeric::auto`.
/// Why: when KLU's predicted factor already fills at least half of the square,
/// dense SIMD LU performs comparable arithmetic with no indirect indexing.
/// Contract: results (the backend chosen).
pub const AUTO_DENSE_FILL_FRACTION: f64 = 0.5;
