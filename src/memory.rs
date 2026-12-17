//! Heap accounting and the memory plan: the bytes an object holds, from its
//! containers' capacities, and the heap a factorization will need, predicted
//! from the analysis before any numeric work.
//!
//! The plan counts what exists exactly (the analysis's own heap) and models
//! the rest from the code that allocates it: the factor's panels and solve
//! schedule from the symbolic structure, and each kernel's scratch from the
//! same shape decisions the kernel takes (see the `*_scratch` functions next
//! to the kernels). Buffers grown by `Vec`'s amortized doubling are counted
//! at the capacity the allocator hands out ([`grown`]).

use crate::constants::{GEMM_SLAB, NODES_PER_WORKER, SCRATCH_KEEP};
use crate::symbolic::SymbolicFactorization;
use std::fmt;

pub(crate) fn vec_bytes<T>(v: &Vec<T>) -> u64 {
    (v.capacity() * std::mem::size_of::<T>()) as u64
}

pub(crate) fn nested_bytes<T>(v: &Vec<Vec<T>>) -> u64 {
    vec_bytes(v) + v.iter().map(vec_bytes).sum::<u64>()
}

pub(crate) trait HeapBytes {
    fn heap_bytes(&self) -> u64;
}

impl<T> HeapBytes for Vec<T> {
    fn heap_bytes(&self) -> u64 {
        vec_bytes(self)
    }
}

impl<A: HeapBytes, B: HeapBytes, C: HeapBytes> HeapBytes for (A, B, C) {
    fn heap_bytes(&self) -> u64 {
        self.0.heap_bytes() + self.1.heap_bytes() + self.2.heap_bytes()
    }
}

pub(crate) fn grown(cap: usize, need: usize) -> usize {
    if need <= cap {
        cap
    } else {
        need.max(2 * cap)
    }
}

pub(crate) fn pushed(len: usize) -> usize {
    if len == 0 {
        0
    } else {
        len.next_power_of_two().max(crate::constants::VEC_MIN_CAP)
    }
}

// https://github.com/milanofthe/rslab/issues/288
#[inline]
pub(crate) fn grow<T: crate::Scalar>(v: &mut Vec<T>, len: usize) {
    if v.len() < len {
        v.resize(len, T::zero());
    }
}

/// The heap one factorization needs, in bytes, predicted from the analysis
/// before any numeric work: for a preflight check against the memory
/// available, and for scheduling several factorizations side by side.
///
/// Counts the solver's own heap: the analysis, the factor, the kernels'
/// scratch and the solve's work vectors. The caller's matrix and
/// right-hand sides, thread stacks and the allocator's cached pages come on
/// top. The model is an upper bound on what the allocator is asked for,
/// validated against a counting allocator over the benchmark corpus
/// (`benches/memory_peak.py`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct MemoryPlan {
    /// Workers the plan is for (the kernels' scratch scales with them).
    pub threads: usize,
    /// Right-hand sides per solve the plan is for.
    pub nrhs: usize,
    /// Heap the analysis holds now.
    pub analysis_bytes: u64,
    /// What the first factorization adds to the analysis (the permuted input
    /// program it keeps for every later one); zero once it has been factored.
    pub analysis_growth_bytes: u64,
    /// Heap the factor holds: its values, pivots and solve schedule.
    pub factor_bytes: u64,
    /// Heap peak of the factorization above what was live when it began,
    /// the analysis growth included.
    pub factor_peak_bytes: u64,
    /// Heap peak of one solve of `nrhs` right-hand sides, the returned
    /// solution included.
    pub solve_bytes: u64,
    /// Heap kept after the factorization for the next one: the workers'
    /// global-to-local maps, which live on in the threads of the pool the
    /// calling thread keeps, and the kernels' scratch pools a refactorized
    /// solver holds.
    pub kept_bytes: u64,
}

impl MemoryPlan {
    /// Heap held while the factor is kept for solves: the analysis (grown by
    /// the first factorization), the factor and what the workers keep.
    pub fn resident_bytes(&self) -> u64 {
        self.analysis_bytes + self.analysis_growth_bytes + self.factor_bytes + self.kept_bytes
    }

    /// Heap peak from here on: the factorization with the analysis held,
    /// then a solve with both held. The number a preflight check compares
    /// against the memory available.
    pub fn peak_bytes(&self) -> u64 {
        (self.analysis_bytes + self.factor_peak_bytes).max(self.resident_bytes() + self.solve_bytes)
    }

    /// Does the peak fit in `available_bytes`?
    pub fn fits_in(&self, available_bytes: u64) -> bool {
        self.peak_bytes() <= available_bytes
    }
}

impl fmt::Display for MemoryPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mb = |b: u64| b as f64 / crate::constants::MEGA;
        write!(
            f,
            "peak {:.0} MB at {} threads (analysis {:.0} MB, factor {:.0} MB, \
             kept {:.0} MB, factorization +{:.0} MB, solve of {} rhs +{:.0} MB)",
            mb(self.peak_bytes()),
            self.threads,
            mb(self.analysis_bytes + self.analysis_growth_bytes),
            mb(self.factor_bytes),
            mb(self.kept_bytes),
            mb(self.factor_peak_bytes),
            self.nrhs,
            mb(self.solve_bytes),
        )
    }
}

pub(crate) fn worker_bytes(n: usize, maps: usize, workers: usize) -> (u64, u64) {
    let idx = std::mem::size_of::<u32>();
    let during = workers * (NODES_PER_WORKER * maps * idx * n + GEMM_SLAB);
    let kept = (workers * maps * idx * n) as u64;
    (during as u64, kept)
}

pub(crate) fn pooled_bytes(pools: usize, workers: usize, largest: u64) -> u64 {
    (pools * NODES_PER_WORKER * workers.max(1)) as u64 * largest.min(SCRATCH_KEEP)
}

pub(crate) struct SupernodalPlanInputs {
    pub nrhs: usize,
    pub analysis_bytes: u64,
    pub nnz: usize,
    pub input_built: bool,
    pub general: bool,
    pub factor: usize,
    pub during_fixed: usize,
    pub after: u64,
    pub pools: usize,
    pub value_bytes: usize,
    pub solve_per_rhs: u64,
}

pub(crate) fn supernodal_plan(
    sym: &SymbolicFactorization,
    threads: usize,
    p: SupernodalPlanInputs,
    node_scratch: impl Fn(usize) -> u64,
) -> MemoryPlan {
    let (growth, growth_build) = crate::numeric::supernodal::InputProgram::planned_bytes(
        p.input_built,
        sym.n,
        p.nnz,
        p.general,
    );
    let ns = sym.supernodes.len();
    let scratch: Vec<u64> = (0..ns).map(node_scratch).collect();
    let maps = if p.general { 2 } else { 1 };
    let (workers, kept) = worker_bytes(sym.n, maps, threads);
    let largest = scratch.iter().copied().max().unwrap_or(0);
    let pooled = pooled_bytes(p.pools, threads, largest);
    let nodes = concurrent_peak(sym, threads, |s| scratch[s]);
    let during = p.during_fixed as u64 + workers + pooled + nodes;
    MemoryPlan {
        threads,
        nrhs: p.nrhs,
        analysis_bytes: p.analysis_bytes,
        analysis_growth_bytes: growth as u64,
        factor_bytes: p.factor as u64,
        factor_peak_bytes: (growth_build as u64).max(growth as u64 + during.max(p.after))
            + crate::constants::BOOKKEEPING,
        solve_bytes: (p.nrhs * p.value_bytes) as u64 * (2 * sym.n as u64 + p.solve_per_rhs),
        kept_bytes: kept + pooled,
    }
}

pub(crate) fn concurrent_peak(
    sym: &SymbolicFactorization,
    workers: usize,
    weight: impl Fn(usize) -> u64,
) -> u64 {
    let cap = NODES_PER_WORKER * workers.max(1) + 1;
    let merge = |a: &[u64], b: &[u64]| -> Vec<u64> {
        let len = (a.len() + b.len() - 1).min(cap);
        let mut out = vec![0u64; len];
        for (i, &x) in a.iter().enumerate() {
            for (j, &y) in b.iter().enumerate().take(len - i) {
                out[i + j] = out[i + j].max(x + y);
            }
        }
        out
    };
    let nodes = &sym.supernodes;
    let mut best: Vec<Vec<u64>> = vec![Vec::new(); nodes.len()];
    let mut is_child = vec![false; nodes.len()];
    for s in 0..nodes.len() {
        let mut acc = vec![0u64];
        for &c in &nodes[s].children {
            debug_assert!(c < s, "supernodes in postorder");
            acc = merge(&acc, &std::mem::take(&mut best[c]));
            is_child[c] = true;
        }
        let own = weight(s);
        if acc.len() == 1 {
            acc.push(own);
        } else {
            acc[1..].iter_mut().for_each(|v| *v = (*v).max(own));
        }
        best[s] = acc;
    }
    let mut all = vec![0u64];
    for s in (0..nodes.len()).filter(|&s| !is_child[s]) {
        all = merge(&all, &best[s]);
    }
    all.into_iter().max().unwrap_or(0)
}
