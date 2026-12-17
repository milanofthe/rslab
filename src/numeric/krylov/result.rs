//! Outcome and progress types of the Krylov solvers.

use super::settings::{BasisSwitch, BlockBasis};

/// Why a Krylov iteration stopped (audit finding L5). Additive diagnostic
/// alongside the boolean `converged`: `Converged` is exactly `converged == true`,
/// and the two failure states distinguish a hit iteration budget (`MaxIter`)
/// from an algebraic breakdown of the short-recurrence denominator (`Breakdown`).
///
/// Only the states the solvers genuinely distinguish are represented:
/// * COCG / COCR report all three - a zero bilinear denominator (`p^TAp` or `r^Tz`
///   in COCG, the residual-norm form in COCR), reachable on an indefinite
///   complex-symmetric operator, is a real `Breakdown` before convergence.
/// * GMRES / FGMRES / GCRO-DR / block-GMRES never report `Breakdown`: a
///   rank-deficient Arnoldi step is a *happy* breakdown that yields the exact
///   solution (so it surfaces as `Converged`), and every other non-converged
///   exit is the iteration budget, i.e. `MaxIter`. There is no stagnation
///   detector, so `Stagnation` is intentionally absent rather than guessed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The relative residual reached `tol`.
    Converged,
    /// The iteration budget `max_iter` was exhausted first.
    MaxIter,
    /// A short-recurrence denominator went to zero before convergence
    /// (COCG / COCR only).
    Breakdown,
    /// The progress monitor requested an early stop (block GMRES only): the
    /// caller's per-cycle callback returned `false`, typically a stagnation
    /// detector cutting a solve that stopped contracting, instead of burning
    /// the remaining iteration budget.
    Stalled,
}

impl StopReason {
    /// Lowercase tag for the Python bindings and logging: `"converged"`,
    /// `"max_iter"`, `"breakdown"`, or `"stalled"`.
    pub fn as_str(self) -> &'static str {
        match self {
            StopReason::Converged => "converged",
            StopReason::MaxIter => "max_iter",
            StopReason::Breakdown => "breakdown",
            StopReason::Stalled => "stalled",
        }
    }
}

/// Outcome of a Krylov solve.
#[derive(Debug, Clone)]
pub struct KrylovResult<T> {
    /// The computed solution.
    pub x: Vec<T>,
    /// Number of iterations actually performed, zero if the start vector
    /// already met the tolerance. [`gmres_recycled`](super::gmres_recycled)
    /// counts the applies that rebuild its recycle space as iterations.
    pub iters: usize,
    /// `true` if `||b - Ax|| / ||b|| <= tol` was reached within `max_iter`.
    pub converged: bool,
    /// Final relative residual `||b - Ax|| / ||b||`, formed from the returned
    /// `x`.
    pub final_res: f64,
    /// Why the iteration stopped (`converged` is `stop == Converged`).
    pub stop: StopReason,
}

impl<T: crate::scalar::Scalar> KrylovResult<T> {
    pub(super) fn zero_rhs(n: usize) -> Self {
        KrylovResult {
            x: vec![T::zero(); n],
            iters: 0,
            converged: true,
            final_res: 0.0,
            stop: StopReason::Converged,
        }
    }

    pub(super) fn finish(
        x: Vec<T>,
        iters: usize,
        final_res: f64,
        tol: f64,
        breakdown: bool,
    ) -> Self {
        let converged = final_res <= tol;
        KrylovResult {
            x,
            iters,
            converged,
            final_res,
            stop: if converged {
                StopReason::Converged
            } else if breakdown {
                StopReason::Breakdown
            } else {
                StopReason::MaxIter
            },
        }
    }
}

/// Outcome of a block (multi-RHS) Krylov solve.
#[derive(Debug, Clone)]
pub struct BlockKrylovResult<T> {
    /// Solutions, column-major `nxs` (RHS `c` is the slice `[c*n, (c+1)*n)`).
    pub x: Vec<T>,
    /// Block iterations performed: steps of the batched applies, each advancing
    /// every column stepping.
    pub iters: usize,
    /// `true` iff **every** RHS reached `tol`.
    pub converged: bool,
    /// Per-RHS final relative residual `||b_c - A x_c|| / ||b_c||`.
    pub final_res: Vec<f64>,
    /// Why the block iteration stopped: `Converged` when every RHS met `tol`,
    /// `Stalled` when the monitor cancelled it, else `MaxIter`.
    pub stop: StopReason,
    /// Cycles closed before the restart because the bases filled the memory
    /// ([`KrylovSettings::room_bytes`](super::KrylovSettings::room_bytes),
    /// [`BlockGmres::within`](super::BlockGmres::within)), over all calls so far.
    pub closed: usize,
    /// The representation the bases ended in.
    pub basis: BlockBasis,
    /// The representations they were lowered to for memory and when
    /// ([`KrylovSettings::downgrade`](super::KrylovSettings::downgrade)), over all calls so far.
    pub lowered: Vec<BasisSwitch>,
}

/// What the monitor of a block GMRES ([`BlockGmres::solve`](super::BlockGmres::solve))
/// receives after every check of true residuals.
#[derive(Debug, Clone, Copy)]
pub struct BlockProgress<'p> {
    /// Block iterations of this call.
    pub iterations: usize,
    /// The worst over the columns not waiting: their last true residuals and
    /// their open cycles' estimates, a non-finite one counting as infinite.
    pub worst: f64,
    /// The columns stepping next.
    pub active: usize,
    /// The columns waiting for memory ([`KrylovSettings::room_bytes`](super::KrylovSettings::room_bytes),
    /// [`BlockGmres::within`](super::BlockGmres::within)).
    pub waiting: usize,
    /// The columns whose true residual this check formed.
    pub checked: &'p [usize],
    /// The columns of `checked` whose cycles close for memory short of the
    /// restart: the check ends no cycle of theirs.
    pub closing: &'p [usize],
    /// Every column's last true relative residual, `None` once it stepped since.
    pub residuals: &'p [Option<f64>],
    /// Heap bytes the solve holds ([`BlockGmres::resident_bytes`](super::BlockGmres::resident_bytes)).
    pub resident: u64,
    /// The representation of the bases.
    pub basis: BlockBasis,
    /// The representations they were lowered to for memory and when
    /// ([`KrylovSettings::downgrade`](super::KrylovSettings::downgrade)), over all calls so far.
    pub lowered: &'p [BasisSwitch],
}

/// What the step monitor of a block GMRES ([`BlockGmres::solve_watched`](super::BlockGmres::solve_watched))
/// receives after every block step: the residuals the open cycles would hand
/// out now (their least-squares estimates, in exact arithmetic the true
/// residuals), between the checks of true residuals.
#[derive(Debug, Clone, Copy)]
pub struct StepProgress<'p> {
    /// Block iterations of this call.
    pub iterations: usize,
    /// The worst over the columns not waiting: an open cycle's estimate, else
    /// the last true residual, a non-finite one counting as infinite.
    pub worst: f64,
    /// The columns stepping next.
    pub active: usize,
    /// Per column its estimate where its cycle is open, else its last true
    /// residual (`None` where it has none yet).
    pub estimates: &'p [Option<f64>],
    /// The representation of the bases.
    pub basis: BlockBasis,
}
