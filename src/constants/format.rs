//! Units and report formatting. None of these touch the numerics.

/// The SI prefix mega (1): megabytes, millions of unknowns or nonzeros per
/// second.
/// Used by: `diagnostics`, `memory::MemoryPlan`'s display.
/// Why: the unit (decimal megabytes, as the reports have always used).
/// Contract: format.
pub const MEGA: f64 = 1e6;

/// Words of the Matrix Market banner
/// `%%MatrixMarket matrix coordinate <field> <symmetry>` (words).
/// Used by: `io::mtx::read_mtx_any`.
/// Why: the format.
/// Contract: format.
pub const MTX_BANNER_WORDS: usize = 5;

/// Fields of the Matrix Market size line `rows cols entries` (fields).
/// Used by: `io::mtx::parse_mtx_with`.
/// Why: the format.
/// Contract: format.
pub const MTX_SIZE_FIELDS: usize = 3;
