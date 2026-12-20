//! KLU-style sparse LU: BTF + per-block left-looking Gilbert-Peierls.
//!
//! The third direct path next to the supernodal LDL^T and LU, built for
//! circuit-shaped matrices: extremely sparse, unsymmetric, near-triangularizable,
//! with diagonal blocks far too small for supernodal/BLAS-3 kernels to pay off.
//! Algorithmic reference: SuiteSparse KLU (Davis & Palamadai Natarajan); this is
//! an independent pure-Rust implementation, no FFI.
//!
//! Pipeline:
//!
//! 1. **Analyze** ([`KluSymbolic::analyze`]): maximum transversal + Tarjan SCC
//!    ([`crate::ordering::btf`]) permute the matrix to block *upper* triangular
//!    form with a zero-free diagonal (structural singularity is detected here),
//!    then AMD orders each irreducible diagonal block on its symmetrized
//!    pattern. With [`Ordering::contest`](crate::Ordering::contest) AMF
//!    orders every block whose AMD order has fill as well, and a block
//!    whose AMF order differs keeps both orders (it is contested).
//! 2. **Factor** ([`KluSymbolic::factor`]): each diagonal block is factored by
//!    a left-looking Gilbert-Peierls LU, per-column depth-first reach on the
//!    growing L pattern, so the numeric work is proportional to the flop count,
//!    with threshold partial pivoting that prefers the (structurally nonzero)
//!    diagonal. A contested block is factored in both of its orders, and the
//!    factor keeps the one that its refactorization reads with fewer memory
//!    accesses (the cost model of the supernode kernel), AMD on a tie.
//!    Off-block entries are not factored; they only enter the block
//!    back-substitution. Optional row-max scaling equilibrates the rows first.
//! 3. **Refactor** ([`KluSolver::refactor`]): numeric-only re-factorization for
//!    a matrix with the *same* pattern (frequency sweeps, Newton steps): the
//!    stored pattern and pivot sequence are replayed with no symbolic work and
//!    no pivot search. A changed pattern is detected and rejected; a pivot that
//!    became zero under the frozen pivot order fails cleanly so the caller can
//!    re-[`factor`](KluSymbolic::factor) with pivoting.
//!
//! Each block factors sequentially, and independent blocks may factor in
//! parallel on the workers the caller lends; the results are bit-identical across runs and
//! thread counts.

use crate::constants::{KLU_FACTOR_ARRAYS, KLU_L_RESERVE, KLU_U_RESERVE, VEC_MIN_CAP};
use crate::error::RslabError;
use crate::numeric::supernodal::PanelPtr;
use crate::ordering::btf;
use crate::scalar::{fmadd, Scalar};
use crate::sparse::general::GeneralCsc;

mod factor;
mod refactor;
mod solve_plan;
mod solver;
mod supernode;
mod symbolic;
#[cfg(test)]
mod tests;

use crate::numeric::settings::{FactorPath, Settings};
use factor::{factor_csc, factor_impl, row_scale_inv_raw};
pub(crate) use symbolic::KluOrdering;

const UNSET: usize = usize::MAX;

// https://github.com/milanofthe/rslab/issues/290
type Ki = u32;
const KI_UNSET: Ki = Ki::MAX;
const KI_FBIT: Ki = 1 << (Ki::BITS - 1);

/// Symbolic analysis for the KLU path: the BTF block structure plus the
/// per-block fill-reducing ordering. Analyze once, then factor any number of
/// matrices sharing the pattern.
#[derive(Debug, Clone)]
pub struct KluSymbolic {
    n: usize,
    nnz: usize,
    pre_row_perm: Vec<usize>,
    col_perm: Vec<usize>,
    block_ptr: Vec<usize>,
    pat_col_ptr: Vec<usize>,
    pat_row_idx: Vec<usize>,
    predicted: KluEstimate,
    second: Option<symbolic::SecondOrder>,
    fill: std::sync::OnceLock<KluFill>,
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct KluEstimate {
    pub(crate) factor_nnz: u64,
    pub(crate) flops: u64,
}

#[derive(Debug, Clone)]
struct KluFill {
    l_nnz: u64,
    u_nnz: u64,
    f_nnz: u64,
    flops: u64,
    seq_arrays: (u64, u64),
    seq_block: (u64, u64),
    par_blocks: (u64, u64),
    replay: Vec<(u64, usize)>,
}

#[derive(Debug, Clone, Copy, Default)]
struct BlockCaps {
    l: usize,
    u: usize,
    f: usize,
    diag: usize,
    prog: usize,
    per_column: usize,
    colptr: [usize; 3],
}

impl BlockCaps {
    fn fill(&mut self, bn: usize, annz: usize, [l, u, f]: [usize; KLU_FACTOR_ARRAYS]) {
        use crate::memory::grown;
        let push = |cap: usize, len: usize| {
            let mut c = cap;
            while c < len {
                c = (2 * c).max(VEC_MIN_CAP);
            }
            c
        };
        let reserve = if bn == 1 { 0 } else { annz };
        self.per_column = grown(self.per_column, bn);
        self.l = push(grown(self.l, KLU_L_RESERVE * reserve), l);
        self.u = push(grown(self.u, KLU_U_RESERVE * reserve), u);
        self.f = push(self.f, f);
        self.diag = push(grown(self.diag, bn), bn);
        self.prog = push(grown(self.prog, reserve), annz - f);
        for c in &mut self.colptr {
            *c = push(*c, bn + 1);
        }
    }

    fn bytes(&self) -> (u64, u64) {
        let (idx, word) = (std::mem::size_of::<Ki>(), std::mem::size_of::<usize>());
        let vals = self.l + self.u + self.f + self.diag;
        let other = idx * (self.l + self.u + 2 * self.f)
            + word * self.prog
            + (2 * idx + idx + std::mem::size_of::<bool>()) * self.per_column
            + word * self.colptr.iter().sum::<usize>();
        (vals as u64, other as u64)
    }
}

#[derive(Debug, Clone)]
struct KluFactors<T> {
    interrupt: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    serial: bool,
    n: usize,
    block_ptr: Vec<usize>,
    row_perm: Vec<usize>,
    input_col_ptr: Vec<usize>,
    col_perm: Vec<usize>,
    rs_inv: Vec<f64>,
    scaled: bool,
    l_colptr: Vec<usize>,
    l_rowidx: Vec<Ki>,
    l_val: Vec<T>,
    u_colptr: Vec<usize>,
    u_rowidx: Vec<Ki>,
    u_val: Vec<T>,
    udiag: Vec<T>,
    sn_last: Vec<Ki>,
    u_sn_first: Vec<Ki>,
    u_dense: Vec<bool>,
    l_widest: usize,
    u_widest: usize,
    f_colptr: Vec<usize>,
    f_rowidx: Vec<Ki>,
    f_val: Vec<T>,
    input_rows: Vec<Ki>,
    scatter_target: Vec<Ki>,
    plan: ReplayPlan,
    btf_solve: solve_plan::BtfSolvePlan,
    solve_trees: Vec<solve_plan::SolveTree>,
    rs_next: Vec<f64>,
    scratch: ReplayScratch<T>,
    modes: Vec<Mode>,
    tuned: Tuned,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Serial,
    Levels,
    Pipelined(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Way {
    Serial,
    Blocks(usize),
    Each(Mode),
}

#[derive(Debug, Clone, Default)]
struct Tuned {
    threads: usize,
    fastest: crate::parallel::Fastest,
    ways: Vec<Way>,
    ns_per_work: f64,
    current: Option<Way>,
}

#[derive(Debug, Clone, Default)]
struct ReplayPlan {
    blocks: Vec<BlockPlan>,
    total: u64,
    largest: u64,
    #[cfg(test)]
    forced: Option<Mode>,
}

#[derive(Debug, Clone)]
struct BlockPlan {
    block: usize,
    work: u64,
    has_wide: bool,
    level_ptr: Vec<u32>,
    level_cols: Vec<Ki>,
    level_work: Vec<u64>,
}

// https://github.com/milanofthe/rslab/issues/290
#[derive(Debug)]
struct WorkerBuf<T> {
    x: Vec<T>,
    panel: Vec<T>,
}

impl<T> Default for WorkerBuf<T> {
    fn default() -> Self {
        Self {
            x: Vec::new(),
            panel: Vec::new(),
        }
    }
}

#[derive(Debug)]
struct ReplayScratch<T> {
    serial: Vec<T>,
    serial_panel: Vec<T>,
    workers: Vec<std::sync::Mutex<WorkerBuf<T>>>,
    epoch: u32,
    done: Vec<std::sync::atomic::AtomicU32>,
}

impl<T> Default for ReplayScratch<T> {
    fn default() -> Self {
        Self {
            serial: Vec::new(),
            serial_panel: Vec::new(),
            workers: Vec::new(),
            epoch: 0,
            done: Vec::new(),
        }
    }
}

impl<T> Clone for ReplayScratch<T> {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl<T> ReplayScratch<T> {
    fn next(&mut self, n: usize) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.done.clear();
            self.epoch = 1;
        }
        self.done
            .resize_with(n, || std::sync::atomic::AtomicU32::new(0));
    }
}

/// KLU solver handle: factor (or analyze+factor), then solve / refactor.
#[derive(Debug, Clone)]
pub struct KluSolver<T> {
    factors: KluFactors<T>,
    diagnostics: crate::diagnostics::Diagnostics,
    solves: crate::diagnostics::SolveCounter,
    works: crate::numeric::direct::WorkPool<T>,
    factored: bool,
}

fn pattern_mismatch() -> RslabError {
    RslabError::InvalidInput(
        "klu: matrix pattern does not match the symbolic analysis / stored factorization"
            .to_string(),
    )
}

fn check_index_range(n: usize, nnz: usize) -> Result<(), RslabError> {
    if n as u64 >= KI_FBIT as u64 || nnz as u64 >= KI_FBIT as u64 {
        return Err(RslabError::InvalidInput(
            "klu: dimension/nnz exceeds the 31-bit index range of this path".to_string(),
        ));
    }
    Ok(())
}

#[inline]
fn take_prefix<'a, U>(slice: &mut &'a mut [U], len: usize) -> &'a mut [U] {
    let (head, tail) = std::mem::take(slice).split_at_mut(len);
    *slice = tail;
    head
}

#[inline(always)]
unsafe fn axpy<T: Scalar>(x: &mut [T], off: usize, rows: &[Ki], vals: *const T, a: T) {
    for (i, &r) in rows.iter().enumerate() {
        debug_assert!(r as usize - off < x.len());
        let t = x.get_unchecked_mut(r as usize - off);
        *t = fmadd(a, *vals.add(i), *t);
    }
}

#[inline]
pub(crate) fn interrupt_check(
    flag: Option<&std::sync::atomic::AtomicBool>,
) -> Result<(), RslabError> {
    match flag {
        Some(f) if f.load(std::sync::atomic::Ordering::Relaxed) => Err(RslabError::Interrupted),
        _ => Ok(()),
    }
}
