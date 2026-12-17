//! Shared quotient-graph machinery for AMD-family bottom-up
//! orderings.
//!
//! This module hosts the workspace, elimination loop, and assembly-
//! tree postorder used by `rslab-amd` and `rslab-amf`.
//! Both orderings share the quotient-graph data structures
//! (`PE / IW / LEN / NV / ELEN`), the standard / aggressive element
//! absorption logic, the mass-elimination fast path, the
//! supervariable hash bucket detection, and the inline garbage
//! collector. They differ only in the *selection metric* -
//! approximate degree (AMD) vs approximate fill (AMF) - which is
//! abstracted behind the [`Metric`] trait: [`MinDegree`] selects the
//! AMD step functions, [`MinFill`] the parallel `create_element_amf` /
//! `select_pivot_amf` / `finalize_step_amf` family in `algo.rs`. The
//! parallel step functions keep the AMD path bit-identical to
//! SuiteSparse.
//!
//! Reference: Amestoy, Davis, Duff (1996) "An approximate minimum
//! degree ordering algorithm," SIAM J. Matrix Analysis 17:886-905;
//! Amestoy (1999) habilitation thesis (AMF metric).

#![allow(missing_docs)]

mod algo;
mod metric;
mod workspace;

pub use algo::{
    create_element, finalize_permutation, finalize_step, run_elimination, select_pivot, StepFlops,
};
pub use metric::{Metric, MinDegree, MinFill};
pub use workspace::{clear_flag, flip, Workspace, NONE};

use crate::{CscPattern, OrderingError, Progress};

/// Tunable parameters for the shared quotient-graph workspace.
///
/// Only the workspace-relevant parameters live here. Crate-specific
/// knobs (e.g. `aggressive` for the elimination loop) are passed
/// directly to the relevant entry point.
#[derive(Debug, Clone)]
pub struct WorkspaceOptions {
    /// Dense-row threshold multiplier (Davis 1996 section 5). A variable
    /// with initial degree exceeding
    /// `min(max(16, floor(dense_alpha * sqrt(n))), n)` is deferred to
    /// the end of the ordering - the `max(16)` floor is applied before
    /// the `min(n)` cap, matching faer `amd.rs:173-179`. A negative
    /// value uses a raw threshold of `n - 2` with the same clamps; for
    /// `n >= 18` that is exactly `n - 2`, suppressing deferral for
    /// everything but true hubs of degree `n - 1`.
    pub dense_alpha: f64,
}

impl Default for WorkspaceOptions {
    fn default() -> Self {
        Self {
            dense_alpha: crate::constants::DENSE_ALPHA,
        }
    }
}

/// Diagnostic counters extracted from a completed [`Workspace`].
///
/// Surfaced by [`order`] alongside the permutation so callers can
/// build crate-specific stats structs without re-borrowing the
/// workspace internals.
#[derive(Debug, Clone, Copy, Default)]
pub struct OrderDiagnostics {
    pub ncmpa: u32,
    pub n_mass_elim: u32,
    pub n_supervar_merge: u32,
    pub ndense: i32,
    pub flops: StepFlops,
}

/// Run a metric-driven AMD-family ordering on a full-symmetric
/// pattern, returning the permutation plus diagnostic counters.
///
/// Equivalent to:
///
/// ```ignore
/// let mut ws = Workspace::new(pattern, opts)?;
/// let flops = run_elimination::<M>(&mut ws, aggressive, progress)?;
/// let perm = finalize_permutation(&mut ws);
/// ```
///
/// `M` selects the metric (and, transitively, the step functions of the
/// elimination loop).
/// AMD uses [`MinDegree`], AMF uses [`MinFill`]. `progress` hears of
/// the eliminated variables.
pub fn order<M: Metric>(
    pattern: &CscPattern<'_>,
    opts: &WorkspaceOptions,
    aggressive: bool,
    progress: Option<&Progress>,
) -> Result<(Vec<i32>, OrderDiagnostics), OrderingError> {
    order_weighted::<M>(pattern, None, opts, aggressive, progress)
}

/// Run [`order`] on a vertex-weighted compressed graph, where `weights[i]`
/// (at least 1) is the number of indistinguishable original variables
/// represented by vertex `i`. Passing `None` is bit-identical to [`order`].
pub fn order_weighted<M: Metric>(
    pattern: &CscPattern<'_>,
    weights: Option<&[i32]>,
    opts: &WorkspaceOptions,
    aggressive: bool,
    progress: Option<&Progress>,
) -> Result<(Vec<i32>, OrderDiagnostics), OrderingError> {
    let n_total = match weights {
        Some(w) => {
            if w.len() != pattern.n || w.iter().any(|&x| x < 1) {
                return Err(OrderingError::MalformedInput);
            }
            w.iter()
                .try_fold(0usize, |acc, &x| acc.checked_add(x as usize))
                .ok_or(OrderingError::IndexOverflow)?
        }
        None => pattern.n,
    };
    let n_buckets = M::n_buckets(n_total);
    let mut ws = Workspace::new_with_weights(pattern, weights, opts, n_buckets)?;
    let flops = run_elimination::<M>(&mut ws, aggressive, progress)?;
    let diag = OrderDiagnostics {
        ncmpa: ws.ncmpa,
        n_mass_elim: ws.n_mass_elim,
        n_supervar_merge: ws.n_supervar_merge,
        ndense: ws.ndense,
        flops,
    };
    let perm = finalize_permutation(&mut ws);
    Ok((perm, diag))
}
