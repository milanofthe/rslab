//! Every number the solver is tuned, bounded or defined by: thresholds,
//! budgets and size limits, tolerances, and the defaults of the settings
//! structs. One place per crate (`rslab_metis::constants` and
//! `rslab_ordering_core::constants` hold the ordering crates' own), so a
//! value is read, compared and changed here and nowhere else;
//! `tests/constants_guard.rs` fails on a numeric literal elsewhere.
//!
//! Each constant states its unit, what reads it, why it has its value, and
//! its contract:
//!
//! - **results**: changing it changes the computed bits (a different factor,
//!   ordering or iterate).
//! - **rounding**: changes the rounding of the result, not its accuracy.
//! - **definition**: part of an algorithm's definition.
//! - **timing**: scheduling or memory only, the result is bit-identical.
//! - **estimate**: feeds a prediction or a report, never the numerics.
//! - **format**: a unit, a file format or an API value.
//!
//! `tests/contract_snapshot.rs` pins the exact value of every results,
//! rounding and definition constant, so changing one takes an explicit edit
//! there.
//!
//! The submodules are re-exported flat, so a value is
//! `crate::constants::NAME` wherever in this tree it is defined.
//!
//! Published algorithm coefficients (the Bunch-Kaufman `alpha`, the FNV-1a
//! hash) stay next to their algorithm; the guard lists them as exemptions.

mod auto;
mod dense;
mod format;
mod kernels;
mod klu;
mod krylov;
mod memory;
mod numeric;
mod ordering;
mod parallel;
mod pivoting;
mod precision;
mod scaling;
mod solve;

pub use auto::*;
pub use dense::*;
pub use format::*;
pub use kernels::*;
pub use klu::*;
pub use krylov::*;
pub use memory::*;
pub use numeric::*;
pub use ordering::*;
pub use parallel::*;
pub use pivoting::*;
pub use precision::*;
pub use scaling::*;
pub use solve::*;

/// Blocks per worker `rslab_metis` cuts the contraction of nested dissection
/// into, shared with `symbolic::ordering_graph`.
pub use rslab_metis::constants::FINE_PIECES_PER_WORKER;
/// ns per vertex of a nested-dissection subproblem, shared with
/// `symbolic::ordering_graph`.
pub use rslab_metis::constants::ND_NS_PER_VERTEX;
/// The steps every progress is reported in, the ordering crates' and this
/// crate's alike.
pub use rslab_ordering_core::constants::PROGRESS_STEPS;
