//! The supernodal analysis shared by the LDL^T and LU paths: fill-reducing
//! ordering, elimination tree, supernodes and assembly-tree levels, computed
//! once per pattern, with the lazily built permutation program and
//! left-looking schedule every factorization of the pattern reuses.

use crate::error::RslabError;
use crate::numeric::settings::Settings;
use crate::numeric::supernodal::LlSchedule;
use crate::scalar::Scalar;
use crate::sparse::csc::CscPattern;
use crate::symbolic::SymbolicFactorization;

pub(crate) fn require_factored(factored: bool) -> Result<(), RslabError> {
    if factored {
        Ok(())
    } else {
        Err(RslabError::InvalidInput(
            "the last refactorization failed; refactor before solving".to_string(),
        ))
    }
}

#[inline]
pub(crate) fn run_serial<R>(serial: bool, f: impl FnOnce() -> R) -> R {
    if serial {
        rspool::with_threads(1, f)
    } else {
        f()
    }
}

pub(crate) struct EarlySlots<T>(
    Vec<std::cell::UnsafeCell<(std::sync::atomic::AtomicBool, std::sync::OnceLock<T>)>>,
);

// SAFETY: concurrent early tasks synchronize through the slot's atomic flag and `OnceLock`
// while the node's forest gate is open; `release_node` mutates a slot once after its gate
// closes and `factor_node` finishes, with no concurrent or subsequent access.
unsafe impl<T: Send + Sync> Sync for EarlySlots<T> {}

impl<T> EarlySlots<T> {
    pub(crate) fn from_slots(
        slots: Vec<(std::sync::atomic::AtomicBool, std::sync::OnceLock<T>)>,
    ) -> Self {
        Self(slots.into_iter().map(std::cell::UnsafeCell::new).collect())
    }

    pub(crate) unsafe fn release_node(&self, early_map: &[u32], s: usize) {
        if let Some(&ei) = early_map.get(s) {
            if ei != u32::MAX {
                let slot = &mut *self.0[ei as usize].get();
                let _ = slot.1.take();
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn populated_count(&self) -> usize {
        self.0
            .iter()
            .filter(|cell| {
                // SAFETY: called in tests after the forest has joined with no concurrent writers.
                unsafe { (*cell.get()).1.get().is_some() }
            })
            .count()
    }
}

impl<T> std::ops::Index<usize> for EarlySlots<T> {
    type Output = (std::sync::atomic::AtomicBool, std::sync::OnceLock<T>);

    #[inline]
    fn index(&self, ei: usize) -> &Self::Output {
        // SAFETY: reads happen only while the node's forest gate is open or inside its own
        // `factor_node`, strictly before `release_node` mutates the slot.
        unsafe { &*self.0[ei].get() }
    }
}

pub(crate) struct EarlyNodePlan {
    pub supernode: usize,
    pub nrow_l: usize,
    pub cn_u: usize,
    pub n_spans: usize,
}

pub(crate) fn early_peak_bytes(
    sym: &SymbolicFactorization,
    nodes: &[EarlyNodePlan],
    slot_bytes: usize,
    threads: usize,
    general: bool,
) -> usize {
    if threads <= 1 || nodes.is_empty() {
        return 0;
    }
    use crate::constants::{PANEL_BLOCK, UPDATE_UNITS_PER_WORKER};
    use crate::numeric::supernodal::{Li, Span};
    use std::mem::size_of;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    let nb = PANEL_BLOCK;
    let target = threads.max(1) * UPDATE_UNITS_PER_WORKER;
    let unit_meta = size_of::<AtomicUsize>() + size_of::<AtomicBool>();
    let l_op_size = size_of::<(u32, u32, u32, u32, u32)>();
    let l_op_vec = size_of::<Vec<(u32, u32, u32, u32, u32)>>();
    let u_op_size = size_of::<(u32, u32, u32)>();
    let u_op_vec = size_of::<Vec<(u32, u32, u32)>>();
    let bounds_size = size_of::<(usize, usize, usize, usize)>();

    let mut total = (sym.supernodes.len() + 1) * size_of::<usize>();
    let mut triggers = 0usize;
    for node in nodes {
        let sn = &sym.supernodes[node.supernode];
        let (first, ncol) = (sn.first_col, sn.ncol);
        let ncb = ncol.div_ceil(nb);
        let nrb = ncb + (node.nrow_l - ncol).div_ceil(nb);
        let l_units = (ncb + 2 * target).min(ncb * nrb);
        let gloc_copies = if general { 2 } else { 1 };
        let gloc = gloc_copies * (sym.n - first) * size_of::<Li>();
        let spans = node.n_spans * size_of::<Span>();
        let l_ops = l_units * (l_op_vec + node.n_spans * l_op_size);
        let extra = if general {
            let u_units = node.cn_u.div_ceil(nb);
            let lb_ub = 2 * ncol * size_of::<usize>();
            let u_ops = u_units * (u_op_vec + node.n_spans * u_op_size);
            lb_ub + u_ops + u_units * unit_meta
        } else {
            l_units * bounds_size
        };
        total += slot_bytes
            + size_of::<AtomicUsize>()
            + gloc
            + spans
            + l_ops
            + l_units * unit_meta
            + extra;

        let ch = &sn.children;
        if ch.len() >= 2 {
            triggers += ch.len() - 1;
            let c_last = ch.iter().copied().max().unwrap_or(0);
            let gch = &sym.supernodes[c_last].children;
            triggers += gch.len();
            if gch.len() >= 2 {
                let gc_last = gch.iter().copied().max().unwrap_or(c_last);
                triggers += sym.supernodes[gc_last].children.len();
            }
        }
    }
    total + triggers * size_of::<usize>()
}

pub(crate) fn plan_early_peak<E>(
    sym: &SymbolicFactorization,
    enabled: bool,
    threads: usize,
    general: bool,
    mut plan_node: impl FnMut(usize) -> Option<EarlyNodePlan>,
) -> usize {
    let nodes: Vec<EarlyNodePlan> = if enabled && threads > 1 {
        (0..sym.supernodes.len())
            .filter_map(|s| {
                let sn = &sym.supernodes[s];
                (sn.children.len() >= 2 && sn.ncol >= crate::constants::PANEL_BLOCK)
                    .then(|| plan_node(s))
                    .flatten()
            })
            .collect()
    } else {
        Vec::new()
    };
    early_peak_bytes(
        sym,
        &nodes,
        std::mem::size_of::<(std::sync::atomic::AtomicBool, std::sync::OnceLock<E>)>(),
        threads,
        general,
    )
}

pub(crate) struct MemoryPlanParts {
    pub panels: usize,
    pub rows: usize,
    pub factor: usize,
    pub cells: usize,
    pub slots: usize,
    pub early_peak: usize,
    pub layout_build: u64,
    pub solve_per_rhs: u64,
}

pub(crate) fn memory_estimate<T: Scalar>(
    panels: u64,
    plan: &crate::MemoryPlan,
    factor_flops: u64,
    critical_path_flops: u64,
    max_tree_width: u64,
) -> crate::diagnostics::MemoryEstimate {
    let value_bytes = std::mem::size_of::<T>();
    let panel_bytes = panels * value_bytes as u64;
    crate::diagnostics::MemoryEstimate {
        value_bytes,
        factor_nnz: panels,
        factor_bytes: plan.factor_bytes,
        panels_all_bytes: panel_bytes,
        panel_live_peak_bytes: panel_bytes,
        transient_peak_bytes: plan.peak_bytes(),
        factor_flops,
        critical_path_flops,
        max_tree_width,
    }
}

pub(crate) struct SupernodalAnalysis {
    pub(crate) inner: Option<SymbolicInner>,
    pub(crate) n: usize,
    pub(crate) nnz: usize,
}

impl SupernodalAnalysis {
    pub(crate) fn heap_bytes(&self) -> u64 {
        self.inner.as_ref().map_or(0, |i| {
            i.sym.heap_bytes()
                + crate::memory::nested_bytes(&i.by_level)
                + i.input.get().map_or(0, |p| p.heap_bytes())
                + i.ll_schedule.heap_bytes()
        })
    }

    /// The fill-reducing ordering the analysis settled on (`perm[k]` the column that became
    /// column `k`); empty for `n = 0`.
    pub fn permutation(&self) -> &[usize] {
        self.inner.as_ref().map_or(&[], |i| &i.sym.perm[..])
    }
}

pub(crate) struct SymbolicInner {
    pub(crate) sym: SymbolicFactorization,
    pub(crate) by_level: Vec<Vec<usize>>,
    pub(crate) input: std::sync::OnceLock<crate::numeric::supernodal::InputProgram>,
    pub(crate) ll_schedule: LlSchedule,
}

impl SymbolicInner {
    pub(crate) fn schedule(&self) -> &LlSchedule {
        &self.ll_schedule
    }
}

impl SupernodalAnalysis {
    /// The analyzed dimension.
    pub fn n(&self) -> usize {
        self.n
    }

    pub(crate) fn sym_and_levels(&self) -> Option<(&SymbolicFactorization, &[Vec<usize>])> {
        self.inner.as_ref().map(|i| (&i.sym, i.by_level.as_slice()))
    }

    pub(crate) fn ll_schedule(&self) -> Option<&LlSchedule> {
        self.inner.as_ref().map(SymbolicInner::schedule)
    }

    /// Per-supernode frontal-matrix dimensions `(ncol, nrow)`: the number of
    /// eliminated columns and the full front height. The raw material for
    /// factorization-cost diagnostics - front-size distribution (small vs dense
    /// fronts -> BLAS-2 vs BLAS-3 efficiency) and a factor-flop estimate.
    pub fn front_dims(&self) -> Vec<(usize, usize)> {
        match &self.inner {
            Some(i) => i.sym.supernodes.iter().map(|s| (s.ncol, s.nrow)).collect(),
            None => Vec::new(),
        }
    }

    pub fn n_supernodes(&self) -> usize {
        self.inner.as_ref().map_or(0, |i| i.sym.supernodes.len())
    }

    /// Rows of the largest front after amalgamation.
    pub fn max_front(&self) -> usize {
        self.inner
            .as_ref()
            .and_then(|i| i.sym.supernodes.iter().map(|s| s.nrow).max())
            .unwrap_or(0)
    }

    pub(crate) fn probe(&self, nnz: usize, requested: crate::symbolic::OrderingMethod) {
        rsprobe::add!("nonzeros", nnz);
        rsprobe::add!("supernodes", self.n_supernodes());
        rsprobe::trace!("{}", self.describe(nnz, requested));
    }

    fn describe(&self, nnz: usize, requested: crate::symbolic::OrderingMethod) -> String {
        let d = self.decisions(requested);
        let asked = match d.ordering_used == d.ordering_requested {
            true => String::new(),
            false => format!(" (requested {})", d.ordering_requested),
        };
        format!(
            "n={} nnz(A)={nnz} ordering={}{asked} supernodes={} max_front={} levels={}",
            self.n, d.ordering_used, d.n_supernodes, d.max_front, d.tree_levels
        )
    }

    /// The decisions the analysis took on its own (what `Auto` resolved to),
    /// for the [`Diagnostics`](crate::Diagnostics) of every factorization
    /// reusing it. `requested` is the ordering the caller asked for.
    pub fn decisions(
        &self,
        requested: crate::symbolic::OrderingMethod,
    ) -> crate::diagnostics::Decisions {
        let mut d = crate::diagnostics::Decisions {
            ordering_requested: format!("{requested:?}"),
            n_supernodes: self.n_supernodes(),
            max_front: self.max_front(),
            tree_levels: self.n_levels(),
            ..Default::default()
        };
        match &self.inner {
            Some(i) => {
                d.ordering_used = format!("{:?}", i.sym.resolved_method);
                d.amalgamation = format!("{:?}", i.sym.resolved_amalgamation);
            }
            None => d.ordering_used = d.ordering_requested.clone(),
        }
        d
    }

    /// Number of assembly-tree levels (the level-parallel factorization depth).
    pub fn n_levels(&self) -> usize {
        self.inner.as_ref().map_or(0, |i| i.by_level.len())
    }

    pub(crate) fn level_widths(&self) -> Vec<usize> {
        self.inner
            .as_ref()
            .map_or_else(Vec::new, |i| i.by_level.iter().map(|lv| lv.len()).collect())
    }

    pub(crate) fn input_built(&self) -> bool {
        self.inner.as_ref().is_some_and(|i| i.input.get().is_some())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn memory_plan<T: Scalar>(
        &self,
        opts: &Settings,
        nrhs: usize,
        nnz: usize,
        analysis_bytes: u64,
        input_built: bool,
        general: bool,
        pools: usize,
        parts: impl FnOnce(&SymbolicFactorization, &LlSchedule, usize) -> MemoryPlanParts,
        node_scratch: impl Fn(&SymbolicFactorization, &LlSchedule, &crate::Kernels, usize, usize) -> u64,
    ) -> crate::MemoryPlan {
        run_serial(opts.serial, || {
            let threads = rspool::threads();
            let (Some((sym, _)), Some(sched)) = (self.sym_and_levels(), self.ll_schedule()) else {
                return crate::MemoryPlan {
                    threads,
                    nrhs,
                    ..Default::default()
                };
            };
            let vb = std::mem::size_of::<T>();
            let k = opts.kernel().k;
            let (n, ns) = (sym.n, sym.supernodes.len());
            let p = parts(sym, sched, threads);
            let sides = if general { 2 } else { 1 };
            let scale_bytes = 2 * sides * std::mem::size_of::<f64>() * n;
            let idx = std::mem::size_of::<crate::numeric::supernodal::Li>();
            let after = p.factor as u64
                + (idx * p.rows + sides * std::mem::size_of::<Vec<u32>>() * ns) as u64
                + p.layout_build;
            crate::memory::supernodal_plan(
                sym,
                threads,
                crate::memory::SupernodalPlanInputs {
                    nrhs,
                    analysis_bytes,
                    nnz,
                    input_built,
                    general,
                    factor: p.factor,
                    during_fixed: scale_bytes + vb * p.panels + p.cells + p.slots + p.early_peak,
                    after,
                    pools,
                    value_bytes: vb,
                    solve_per_rhs: p.solve_per_rhs,
                },
                |s| node_scratch(sym, sched, &k, threads, s),
            )
        })
    }

    pub(crate) fn finish_diagnostics(
        &self,
        requested: crate::symbolic::OrderingMethod,
        scaling: impl Into<String>,
        mut d: crate::diagnostics::Diagnostics,
    ) -> crate::diagnostics::Diagnostics {
        let mut decisions = self.decisions(requested);
        decisions.scaling = scaling.into();
        decisions.method = "LeftLooking".to_string();
        d.threads = rspool::threads();
        d.decisions = decisions;
        d.probe();
        d
    }
}

pub(crate) fn analyze_with(
    pattern: CscPattern<i32>,
    nnz: usize,
    opts: &Settings,
    amd: Option<&[usize]>,
    mate: Option<&[Option<usize>]>,
) -> Result<SupernodalAnalysis, RslabError> {
    let n = pattern.n;
    if n == 0 {
        return Ok(SupernodalAnalysis {
            inner: None,
            n: 0,
            nnz,
        });
    }
    let mut sym = crate::symbolic::analyze_pattern_from(pattern, opts, amd, mate)?;
    let ll_schedule = {
        let _s = rsprobe::scope!(DEBUG, "schedule");
        LlSchedule::build(&sym)
    };
    // https://github.com/milanofthe/rslab/issues/289
    sym.pattern = CscPattern {
        n,
        col_ptr: Vec::new(),
        row_idx: Vec::new(),
    };

    let nsuper = sym.supernodes.len();
    let mut level = vec![0usize; nsuper];
    let mut max_level = 0usize;
    for s in 0..nsuper {
        let mut lv = 0usize;
        for &ch in &sym.supernodes[s].children {
            lv = lv.max(level[ch] + 1);
        }
        level[s] = lv;
        max_level = max_level.max(lv);
    }
    let mut by_level: Vec<Vec<usize>> = vec![Vec::new(); max_level + 1];
    for (s, &lv) in level.iter().enumerate() {
        by_level[lv].push(s);
    }

    Ok(SupernodalAnalysis {
        inner: Some(SymbolicInner {
            sym,
            by_level,
            input: std::sync::OnceLock::new(),
            ll_schedule,
        }),
        n,
        nnz,
    })
}
