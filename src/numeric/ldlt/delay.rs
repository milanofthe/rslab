//! Delayed pivots of the LDL^T factorization: what each front leaves behind
//! for its parent and the emit.
//!
//! When `pivoting.delayed` is enabled, the threshold test of a candidate 1x1
//! or 2x2 pivot runs over the whole column(s) of the front, off-block rows
//! included. When no fully-summed 1x1 or 2x2 pivot passes the threshold, the
//! column (and its symmetric row) is deferred to the parent front, carried up
//! with its trailing Schur complement after this front's accepted pivots.
//! Because the pattern is structurally symmetric and every child's off-block
//! row list is a subset of its parent's row set, delayed columns never add
//! off-block rows beyond the symbolic schedule.
//!
//! Where pivots may be delayed, fronts claim their slots from a lazy
//! [`PanelArena`](crate::numeric::supernodal::panel::PanelArena) sized with
//! [`LDLT_DELAY_ALLOWANCE`](crate::constants::LDLT_DELAY_ALLOWANCE) headroom
//! (reserved in the memory plan). If a factorization would exceed that room,
//! it stops and is factored again without delays, reported as a warning.

use crate::numeric::supernodal::{Li, LlSchedule};

pub(super) struct LdltNodePivots<T> {
    /// Pivots taken: the columns of the finished panel.
    pub npiv: usize,
    /// Fully-summed indices (elimination order), the accepted pivots first in
    /// pivot order, then the delayed columns passed to the parent.
    pub rows: Vec<Li>,
    /// When pivots were delayed (`npiv < rows.len()`): the finished panel's
    /// off-block rows (`[delayed..., own_off...]`), empty otherwise.
    pub off: Vec<Li>,
    /// Block-diagonal `D` for the `npiv` accepted pivots of this front.
    pub d_diag: Vec<T>,
    pub d_subdiag: Vec<T>,
    pub two_by_two: Vec<bool>,
    /// Pivots that failed the threshold and could not be delayed (at a root).
    pub forced: usize,
    /// Lower triangle of the trailing Schur complement for the delayed
    /// columns, stored column by column: for delayed column `j` in
    /// `0..passed`, entries over `off[j..off.len()]`.
    pub passed_vals: Vec<T>,
}

impl<T> Default for LdltNodePivots<T> {
    fn default() -> Self {
        LdltNodePivots {
            npiv: 0,
            rows: Vec::new(),
            off: Vec::new(),
            d_diag: Vec::new(),
            d_subdiag: Vec::new(),
            two_by_two: Vec::new(),
            forced: 0,
            passed_vals: Vec::new(),
        }
    }
}

impl<T> LdltNodePivots<T> {
    #[inline]
    pub(super) fn passed(&self) -> usize {
        self.rows.len() - self.npiv
    }

    #[inline]
    pub(super) fn off_rows<'a>(&'a self, sched: &'a LlSchedule, k: usize, ncol: usize) -> &'a [Li] {
        if self.passed() > 0 {
            &self.off
        } else {
            &sched.rows(k)[ncol..]
        }
    }
}
