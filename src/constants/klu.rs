//! The KLU path: the work of the parallel factorization and refactorization.

/// Replay work of a column beyond its fmadds (its scatter, pivot and
/// emitted `L` column) (fmadds).
/// Used by: `klu::factor::compute_replay_plan`, `KluSymbolic::memory_plan`.
/// Why: the fixed per-column cost of the replay loop relative to one fmadd.
/// Contract: timing (the work a refactor decides its parallel replay on,
/// same bits).
pub const COL_WORK: u64 = 32;

/// Columns of a supernode the dense kernel of the KLU refactorization and
/// solve applies in one pass over the gathered rows (columns): the kernel's
/// unroll, part of its structure, not a tuned gate.
/// Used by: `klu::supernode::apply`, `klu::supernode::dense_pays`.
/// Why: the gathered rows are loaded and stored once per pass; four
/// multiply-adds a row keep the pass bound by the `L` values it reads.
/// Contract: timing (the order of the additions into a row, last bits).
pub const KLU_SN_PASS: usize = 4;

/// Memory accesses of one `L` entry in the column-by-column replay of a
/// supernode (accesses): its row index, its `L` value, the read and the
/// write of the work vector entry.
/// Used by: `klu::supernode::dense_pays`, which charges `4 (t + w s)` for a
/// supernode of `w` columns over `s` shared rows with `t = w (w - 1) / 2`
/// entries in its triangle.
/// Why: the count of the accesses of the replay loop.
/// Contract: timing (the order of the additions into a row, last bits).
pub const KLU_SN_COLUMN_ACCESSES: usize = 4;

/// Memory accesses of one triangle entry in the dense kernel of a
/// supernode (accesses): its `L` value, the read and the write of the work
/// vector entry. A shared-row entry costs only its `L` value.
/// Used by: `klu::supernode::dense_pays`.
/// Why: the count of the accesses of the triangle loop of
/// `klu::supernode::apply`.
/// Contract: timing (the order of the additions into a row, last bits).
pub const KLU_SN_TRIANGLE_ACCESSES: usize = 3;

/// Memory accesses of one shared row of a supernode in one pass of the
/// dense kernel (accesses): the read and the write of `tmp`. A supernode of
/// `w` columns takes `w / P + w % P` passes with `P` = [`KLU_SN_PASS`].
/// Used by: `klu::supernode::dense_pays`.
/// Why: the count of the accesses of a pass of `klu::supernode::apply`.
/// Contract: timing (the order of the additions into a row, last bits).
pub const KLU_SN_PASS_ACCESSES: usize = 2;

/// Memory accesses of one shared row of a supernode for its gather and its
/// scatter in the dense kernel (accesses): the gather reads the index and
/// the work vector entry and writes `tmp`, the scatter reads the index and
/// `tmp`, writes the work vector entry and clears `tmp`.
/// Used by: `klu::supernode::dense_pays`. With the other access counts a
/// supernode of four columns or more is always applied densely, and one of
/// two or three columns only without shared rows.
/// Why: the count of the accesses of the gather and the scatter of
/// `klu::supernode::apply`.
/// Contract: timing (the order of the additions into a row, last bits).
pub const KLU_SN_GATHER_SCATTER_ACCESSES: usize = 7;

/// Columns one worker claims at a time in the pipelined replay (columns).
/// Used by: `KluSolver::refactor` (pipelined replay).
/// Why: a column waits on the `L` columns it reads, so a longer run only
/// serializes columns that could overlap.
/// Contract: timing.
pub const PIPE_RUN: usize = 1;

/// ns per input entry of a block's first factorization (the reach, the
/// pivot search, the fill), in ns per entry.
/// Used by: `KluSymbolic::factor` (whether its blocks factor side by side).
/// Why: a few fmadds of fill and a depth-first reach per entry.
/// Machine: an estimate, not measured at run time.
/// Contract: timing.
pub const KLU_FACTOR_NS_PER_ENTRY: f32 = 25.0;

/// ns per stored factor entry of one KLU triangular solve (ns per entry).
/// Used by: `KluSolver` (whether a multi-RHS or block solve enters the pool).
/// Why: measured at 1.37 ns per factor entry on `convdiff2d-klu 192`
/// (1.94M entries in 2.66 ms on Ryzen 9 9900X) and 1.6 to 2.2 ns on the
/// SuiteSparse circuit corpus.
/// Contract: timing.
pub const KLU_SOLVE_NS_PER_ENTRY: f32 = 1.5;

/// Stored `L + U` entries in a BTF block from which `KluSolver` builds a
/// subtree-parallel solve plan for that block (entries).
/// Used by: `klu::solve_plan::SolveTree::build_all`.
/// Why: measured on Ryzen 9 9900X: below 2^20 entries (`convdiff2d-klu 128`,
/// 650k entries, 0.37 ms) the tree overhead matches the parallel gain, while
/// at 1.94M entries (`convdiff2d-klu 192`) single-RHS solve drops from
/// 2.35 ms to 1.45 ms and refine from 8.7 ms to 4.5 ms.
/// Contract: timing.
pub const KLU_SOLVE_TREE_MIN_NNZ: usize = 1 << 20;

/// Prior ns per replay work unit (fmadd) of a KLU refactorization.
/// Used by: `KluSolver::refactor` to choose parallel ways from the first call.
/// Why: measured at 0.17 ns per work unit on `convdiff2d-klu 192` and 0.15 to
/// 0.5 ns on the SuiteSparse circuit corpus.
/// Contract: timing.
pub const KLU_REPLAY_NS_PER_WORK: f32 = 0.25;

/// KLU's diagonal-preference pivot threshold (1): the diagonal is the pivot
/// while `|a_jj| >= KLU_PIVOT_THRESHOLD * max_i |a_ij|`. Not the LU path's
/// [`LU_PIVOT_THRESHOLD`](super::LU_PIVOT_THRESHOLD): KLU keeps the
/// BTF/AMD-chosen diagonal unless it is numerically tiny.
/// Used by: `Pivoting::threshold` on KLU.
/// Why: SuiteSparse KLU's default.
/// Contract: results.
pub const KLU_PIVOT_THRESHOLD: f64 = 1e-3;
