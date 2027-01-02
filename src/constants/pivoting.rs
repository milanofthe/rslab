//! Pivoting, matching and refinement of the factor paths, and the routing
//! of the automatic path. Defaults of
//! [`Pivoting`](crate::Pivoting), the row matching,
//! [`RefinePolicy`](crate::RefinePolicy) and
//! [`Settings`](crate::Settings).

/// Threshold partial pivoting of the LU path, `u` (1): the diagonal stays
/// the pivot unless it falls below `u * |colmax|` in its fully-summed block.
/// Used by: `Pivoting::threshold` on LU.
/// Why: the customary sparse LU compromise between stability and keeping
/// the analyzed structure (MA48 and UMFPACK use 0.1).
/// Contract: results.
pub const LU_PIVOT_THRESHOLD: f64 = 0.1;

/// Threshold pivoting of the delayed LDL^T path, `u` (1): a 1x1 or 2x2 pivot
/// is accepted when its multipliers over the whole front stay within `1 / u`.
/// Used by: `Pivoting::threshold` on delayed LDL^T.
/// Why: the customary sparse symmetric indefinite compromise between stability
/// and fill (Duff and Reid 1983, MA57, MUMPS `SYM=2`, and SPRAL-SSIDS use
/// 0.01).
/// Contract: results.
pub const LDLT_PIVOT_THRESHOLD: f64 = 0.01;

/// Delayed pivoting of the LU path: the growth of the factor's panels the
/// delayed pivots may cause, a fraction of the panels the analysis
/// predicts (1). The memory plan reserves it; a factorization that would
/// need more is redone without delays.
/// Used by: `numeric::lu::factor` (with `Pivoting::delayed`).
/// Why: measured with the row matching on every column on MoM
/// near matrices (rslab#204): 5 to 6 percent on pa180a (74.6k unknowns,
/// 3.1k to 3.8k delays) and tia130a (15.8k, 0.6k to 0.7k delays) at 1 and
/// 170 to 180 GHz, 1 percent on the kit spiral and momstack; four times the
/// largest.
/// Contract: results (whether the delays are kept).
pub const LU_DELAY_ALLOWANCE: f64 = 0.25;

/// Delayed pivoting of the LDL^T path: the growth of the factor's panels the
/// delayed pivots may cause, a fraction of the panels the analysis predicts
/// (1). The memory plan reserves it; a factorization that would need more is
/// redone without delays.
/// Used by: `numeric::ldlt::factor` (with `Pivoting::delayed`).
/// Why: matches [`LU_DELAY_ALLOWANCE`] so symmetric and general delayed paths
/// share the same growth budget.
/// Contract: results (whether the delays are kept).
pub const LDLT_DELAY_ALLOWANCE: f64 = 0.25;

/// A diagonal entry counts as missing below this fraction of its column's
/// largest magnitude; the LU row matching runs when any is missing (1).
/// Used by: `Tuning::negligible_diagonal`.
/// Why: tuned default.
/// Contract: results (whether the matching runs).
pub const MATCHING_NEGLIGIBLE_DIAGONAL: f64 = 1e-10;

/// Most refinement steps of a refined solve (steps).
/// Used by: `RefinePolicy::default`.
/// Why: two steps is what a well-conditioned system needs to reach the
/// roundoff floor.
/// Contract: results (of refined solves).
pub const REFINE_MAX_STEPS: usize = 2;

/// Backward error at which refinement stops (1).
/// Used by: `RefinePolicy::default`.
/// Why: a few units of double roundoff, below which the measure itself is
/// noise.
/// Contract: results (of refined solves).
pub const REFINE_TARGET: f64 = 4.0 * f64::EPSILON;

/// The flops per factor entry, as KLU's analysis predicts them, from which
/// the automatic path takes a pattern as supernodal work (flops per entry).
/// Used by: `numeric::auto`.
/// Why: below it KLU's refactor is faster on every matrix class measured,
/// above it the supernodal kernels win by a growing factor.
/// Contract: results (the path chosen).
pub const AUTO_SUPERNODAL_FLOPS_PER_ENTRY: f64 = 25.0;

/// Tolerance of the value-symmetry test that selects LDL^T on a
/// structurally symmetric supernodal pattern (1).
/// Used by: `Settings::symmetry_tol`.
/// Why: exact symmetry; LDL^T of a nearly symmetric matrix is opt-in.
/// Contract: results (the path chosen).
pub const AUTO_SYMMETRY_TOL: f64 = 0.0;
