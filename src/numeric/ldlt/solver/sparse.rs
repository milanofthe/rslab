//! Sparse right-hand sides on the `LDL^T` factor: the reach of a sparse
//! column and the port matrix `Z = B^T A^-1 B` from forward sweeps limited
//! to it (see
//! `numeric::supernodal::solve::sparse` for the method).

use super::{LdltSolver, LdltSymbolic};
use crate::error::RslabError;
#[cfg(all(test, feature = "matgen"))]
use crate::numeric::ldlt::LdltPivots;
use crate::numeric::settings::Settings;
#[cfg(all(test, feature = "matgen"))]
use crate::numeric::supernodal::solve::SolvePlan;
use crate::numeric::supernodal::solve::{
    symbolic_port_matrix_bytes, symbolic_sparse_reach, SparseReach,
};
use crate::scalar::Scalar;
use crate::sparse::rhs::SparseRhs;

impl LdltSymbolic {
    /// How much of the factor the forward sweep of a right-hand side with
    /// nonzeros in `rows` reaches, predicted from the symbolic structure
    /// before any numeric factorization. Matches
    /// [`LdltSolver::sparse_reach`] for the same `rows`.
    pub fn sparse_reach(&self, rows: &[usize]) -> Result<SparseReach, RslabError> {
        let n = self.symbolic.n;
        if let Some(&r) = rows.iter().find(|&&r| r >= n) {
            return Err(RslabError::InvalidInput(format!(
                "row {r} out of range for n = {n}"
            )));
        }
        let (Some((sym, _)), Some(sched)) =
            (self.symbolic.sym_and_levels(), self.symbolic.ll_schedule())
        else {
            return Ok(SparseReach {
                supernodes: 0,
                columns: 0,
                panel_entries: 0,
                total_supernodes: 0,
                total_panel_entries: 0,
            });
        };
        Ok(symbolic_sparse_reach(sym, sched, rows))
    }

    /// Like [`LdltSymbolic::memory_plan`], with [`MemoryPlan::solve_bytes`](crate::MemoryPlan::solve_bytes)
    /// sized for [`LdltSolver::port_matrix`] on `b` (blocked forward sweeps
    /// restricted to each group's sparse reach) instead of dense `n x nrhs`
    /// right-hand-side and solution buffers.
    pub fn port_matrix_memory_plan<T: Scalar>(
        &self,
        opts: &Settings,
        b: &SparseRhs<T>,
    ) -> Result<crate::MemoryPlan, RslabError> {
        let n = self.symbolic.n;
        if b.n() != n {
            return Err(RslabError::DimensionMismatch {
                expected: n,
                got: b.n(),
            });
        }
        let mut plan = self.memory_plan::<T>(opts, 0);
        plan.nrhs = b.ncols();
        if let (Some((sym, _)), Some(sched)) =
            (self.symbolic.sym_and_levels(), self.symbolic.ll_schedule())
        {
            plan.solve_bytes = symbolic_port_matrix_bytes(sym, sched, b, plan.threads, opts.serial);
        }
        Ok(plan)
    }
}

impl<T: Scalar> LdltSolver<T> {
    fn check_sparse(&self, n: usize) -> Result<(), RslabError> {
        if !self.factored {
            return Err(RslabError::InvalidInput(
                "the last refactorization failed; refactor before solving".to_string(),
            ));
        }
        if n != self.factors.n {
            return Err(RslabError::DimensionMismatch {
                expected: self.factors.n,
                got: n,
            });
        }
        Ok(())
    }

    /// How much of the factor the forward sweep of a right-hand side with
    /// nonzeros in the rows `rows` reaches: the supernodes, unknowns and
    /// panel entries [`port_matrix`](Self::port_matrix) sweeps for it.
    pub fn sparse_reach(&self, rows: &[usize]) -> Result<SparseReach, RslabError> {
        self.check_sparse(self.factors.n)?;
        if let Some(&r) = rows.iter().find(|&&r| r >= self.factors.n) {
            return Err(RslabError::InvalidInput(format!(
                "row {r} out of range for n = {}",
                self.factors.n
            )));
        }
        Ok(self.plan.sparse_reach(&self.factors.perm, rows))
    }

    /// The port matrix `Z = B^T A^-1 B` (the plain transpose: for a complex
    /// symmetric `A` not the adjoint) of a sparse block `B`, column-major
    /// `ncols x ncols` and exactly symmetric. Computed as `Y^T D^-1 Y` with
    /// `Y = L^-1 P^T S B` from forward sweeps limited to the columns' reach,
    /// with no backward sweep; `Y` is stored on the rows of the reach only
    /// ([`sparse_reach`](Self::sparse_reach) gives its size). The 2x2 blocks of
    /// `D` and the equilibration `S` are taken in. Agrees with `B^T X` from
    /// [`solve_many`](Self::solve_many) to rounding. The same bits for every
    /// thread count.
    pub fn port_matrix(&self, b: &SparseRhs<T>) -> Result<Vec<T>, RslabError> {
        self.check_sparse(b.n())?;
        let _s = rsprobe::scope!("port matrix");
        let z = self.plan.port_matrix(&self.factors, &self.scale, b)?;
        crate::numeric::direct::record(self, b.ncols(), 0);
        Ok(z)
    }

    #[cfg(all(test, feature = "matgen"))]
    pub(crate) fn parts(&self) -> (&SolvePlan<T>, &LdltPivots<T>, &[f64]) {
        (&self.plan, &self.factors, &self.scale)
    }
}
