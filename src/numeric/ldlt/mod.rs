//! Sparse LDL^T factorization over any [`Scalar`] field: the real (`f64`)
//! and the complex-*symmetric* (`Complex<f64>`, PARDISO `mtype 6`) case, on
//! the value-agnostic symbolic analysis (ordering, elimination tree,
//! supernode amalgamation), with a supernodal left-looking kernel.
//!
//! ## Pivoting scope
//!
//! * By default (`pivoting.delayed == false`), pivoting is restricted to the
//!   **fully-summed block** of each supernode: dense Bunch-Kaufman with 1x1 and
//!   2x2 pivots, so an indefinite block (a KKT saddle, a circuit's
//!   zero-diagonal source row next to its node) factors whenever the pair sits
//!   in one supernode, which the amalgamation makes the common case.
//! * With `pivoting.delayed == true` (and `pivoting.threshold`), a column whose
//!   candidate 1x1 and 2x2 pivots fail the threshold over the full front
//!   (off-block rows included) is deferred to the parent supernode (`delay`).
//!   A fully-summed block that is still singular at a root surfaces as
//!   [`RslabError::NumericallyRankDeficient`] in exact mode, or lifts to the
//!   floor in static-pivot mode ([`ZeroPivotAction`]) and reports it in
//!   [`perturbations`](crate::LdltSolver::perturbations).
//! * The global factor `L` is kept in supernodal panel form
//!   (`PanelFactor`): each supernode's dense panel, once its last consumer
//!   is done, is finished in place (off-block rows into elimination order,
//!   the 2x2 couplings cleared) and becomes the stored
//!   factor, so the memory peak is the resident panels themselves (see the
//!   a-priori [`MemoryEstimate`](crate::diagnostics::MemoryEstimate)).

mod bunch_kaufman;
mod delay;
mod factor;
mod gemm;
mod node;
mod pivots;
mod solver;
#[cfg(test)]
mod tests;

pub(crate) use bunch_kaufman::bk_alpha;
pub(crate) use pivots::LdltPivots;
pub use solver::{LdltSolver, LdltSymbolic};
