//! Approximate Minimum Degree (AMD) fill-reducing ordering.
//!
//! Standalone implementation of the in-place quotient-graph AMD
//! algorithm (Amestoy, Davis & Duff 1996, 2004), including mass
//! elimination, supervariable detection, aggressive absorption and
//! dense-row deferral. The ordering matches SuiteSparse / faer on the
//! pinned oracle fixture suite. See the crate README for scope and
//! references.
//!
//! The elimination itself runs on the shared quotient-graph engine
//! of `rslab-ordering-core` with the minimum-degree metric. The
//! public surface conforms to the ordering-crate contract of
//! `rslab-ordering-core`: `CscPattern`, `OrderingError` and
//! `CONTRACT_VERSION` are re-exported from it.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod stats;

pub use rslab_ordering_core::{CscPattern, OrderingError, CONTRACT_VERSION};
pub use stats::AmdStats;

use rslab_ordering_core::quotient_graph::{order, MinDegree, WorkspaceOptions};

/// Tunable parameters for AMD ordering.
///
/// Defaults match faer / SuiteSparse: `aggressive = true`,
/// `dense_alpha = 10.0`.
#[derive(Debug, Clone)]
pub struct AmdOptions {
    /// Enable aggressive element absorption in the Pass-2 degree
    /// loop (faer `amd.rs:404-407`).
    pub aggressive: bool,
    /// Dense-row threshold multiplier. A variable with initial
    /// degree exceeding `min(max(16, floor(dense_alpha * sqrt(n))), n)`
    /// is deferred to the end of the ordering - the `max(16)` floor is
    /// applied before the `min(n)` cap, matching faer `amd.rs:173-179`
    /// / SuiteSparse AMD (the order matters: it guarantees the
    /// threshold is `<= n`). A negative value uses a raw threshold of
    /// `n - 2` in place of `dense_alpha * sqrt(n)`, with the same
    /// `max(16)`/`min(n)` clamps; for `n >= 18` that is exactly
    /// `n - 2`, suppressing deferral for all but true hubs of degree
    /// `n - 1`.
    pub dense_alpha: f64,
    /// Called with the variables eliminated so far out of `n`, at most
    /// about a hundred times per ordering, the last time with `n`. `None`
    /// (default) counts nothing.
    pub progress: Option<rslab_ordering_core::Progress>,
}

impl Default for AmdOptions {
    fn default() -> Self {
        Self {
            aggressive: true,
            dense_alpha: rslab_ordering_core::constants::DENSE_ALPHA,
            progress: None,
        }
    }
}

/// Compute a fill-reducing AMD ordering.
///
/// Returns a permutation `perm` (new-to-old) such that factoring
/// `P*A*P^T` with `P[k] = perm[k]` produces less fill than the
/// natural ordering. The input must be the full symmetric pattern
/// (both halves present).
pub fn amd_order(pattern: &CscPattern<'_>) -> Result<Vec<i32>, OrderingError> {
    amd_order_opts(pattern, &AmdOptions::default()).map(|(perm, _)| perm)
}

/// Compute an AMD ordering with explicit options.
///
/// Returns `(perm, amd_stats)`.
pub fn amd_order_opts(
    pattern: &CscPattern<'_>,
    opts: &AmdOptions,
) -> Result<(Vec<i32>, AmdStats), OrderingError> {
    let ws_opts = WorkspaceOptions {
        dense_alpha: opts.dense_alpha,
    };
    let (perm, diag) =
        order::<MinDegree>(pattern, &ws_opts, opts.aggressive, opts.progress.as_ref())?;
    let amd_stats = AmdStats {
        ncmpa: diag.ncmpa,
        n_clear_flag: 0,
        n_mass_elim: diag.n_mass_elim,
        n_supervar_merge: diag.n_supervar_merge,
        n_dense_deferred: diag.ndense.max(0) as u32,
        ndiv: diag.flops.ndiv.max(0.0) as u64,
        nms_lu: diag.flops.nms_lu.max(0.0) as u64,
        nms_ldl: diag.flops.nms_ldl.max(0.0) as u64,
        work: diag.work,
    };
    Ok((perm, amd_stats))
}
