//! The public LU interface: the reusable analysis on the symmetrized pattern
//! (with the optional MC64 row matching), the factor handle and its solves.

use super::factor::factor_general_lu_numeric;
use super::factors::LuPivots;
use super::structure::LuStructure;
use crate::constants::{LU_DELAY_ALLOWANCE, LU_SCRATCH_POOLS};

static DIAGONAL_RATE: rspool::Rate = rspool::Rate::new(crate::constants::SCAN_NS_PER_ENTRY);

use crate::error::RslabError;
use crate::numeric::settings::Settings;
use crate::numeric::supernodal::analysis::{
    analyze_with, memory_estimate, require_factored, run_serial, MemoryPlanParts,
};
use crate::numeric::supernodal::panel::{PanelFactor, PanelStorage};
use crate::scalar::Scalar;
use crate::sparse::general::GeneralCsc;

// https://github.com/milanofthe/rslab/issues/288
fn diagonal_needs_matching<T: Scalar>(a: &GeneralCsc<T>, negligible: f64) -> bool {
    let scan = rspool::Work::of(a.nnz() as f64, &DIAGONAL_RATE);
    crate::parallel::any(a.n, scan, |j| {
        let (rows, vals) = (
            &a.row_idx[a.col_ptr[j]..a.col_ptr[j + 1]],
            &a.values[a.col_ptr[j]..a.col_ptr[j + 1]],
        );
        let top = vals.iter().map(|v| v.magnitude()).fold(0.0, f64::max);
        let diag = rows.binary_search(&j).map_or(0.0, |p| vals[p].magnitude());
        diag.is_nan() || diag <= negligible * top
    })
}

pub struct LuSymbolic {
    pub(super) symb: crate::numeric::supernodal::analysis::SupernodalAnalysis,
    pub(super) n: usize,
    pub(super) nnz: usize,
    pub(super) matching: Option<crate::scaling::Transversal>,
    pub(super) requested_ordering: crate::symbolic::OrderingMethod,
    pub(super) est_cache: crate::diagnostics::EstimateCache,
    pub(super) input: std::sync::OnceLock<crate::numeric::supernodal::InputProgram>,
    pub(super) structure: LuStructure,
}

impl LuSymbolic {
    /// Heap bytes this analysis holds: the ordering, the supernodes, the
    /// schedule, the exact structures and, once a factorization has built
    /// it, the input program every later factorization reuses.
    /// The analysis stays alive while it is factored, so these bytes are part
    /// of every factorization's footprint.
    pub fn heap_bytes(&self) -> u64 {
        use crate::memory::vec_bytes;
        self.symb.heap_bytes()
            + self.structure.heap_bytes()
            + self.input.get().map_or(0, |p| p.heap_bytes())
            + self.matching.as_ref().map_or(0, |m| {
                vec_bytes(&m.row_of) + vec_bytes(&m.row_scale) + vec_bytes(&m.col_scale)
            })
    }

    /// The fill-reducing column ordering of the analysis (`perm[k]` the column of the
    /// (row-matched) matrix that became column `k`): pass it to
    /// [`Settings::with_permutation`] to analyse a nearby pattern without a new
    /// ordering.
    pub fn permutation(&self) -> &[usize] {
        self.symb.permutation()
    }

    /// PARDISO phase 1: analyze the symmetrized pattern `A union A^T` of `a`
    /// (values ignored, so any matrix with the target pattern works), with
    /// the row matching where the diagonal needs it. Reuse the result across
    /// many [`factor`](Self::factor) calls that share the pattern.
    pub fn analyze<T: Scalar>(
        a: &GeneralCsc<T>,
        opts: &Settings,
    ) -> Result<LuSymbolic, RslabError> {
        Self::analyze_from(a, opts, None)
    }

    pub(crate) fn analyze_from<T: Scalar>(
        a: &GeneralCsc<T>,
        opts: &Settings,
        amd: Option<&[usize]>,
    ) -> Result<LuSymbolic, RslabError> {
        run_serial(opts.serial, || {
            a.validate()?;
            let n = a.n;
            let nnz = a.row_idx.len();
            if n == 0 {
                return Ok(LuSymbolic {
                    symb: analyze_with(
                        crate::symbolic::full_pattern(0, &[0], &[])?,
                        0,
                        opts,
                        None,
                        None,
                    )?,
                    n: 0,
                    nnz: 0,
                    matching: None,
                    requested_ordering: opts.ordering.method,
                    est_cache: Default::default(),
                    input: std::sync::OnceLock::new(),
                    structure: LuStructure::empty(),
                });
            }
            let _s = rsprobe::scope!("analyze");
            let matching = if opts.pivoting.delayed
                || (opts.matching && diagonal_needs_matching(a, opts.tuning.negligible_diagonal))
            {
                let cache = {
                    let _s = rsprobe::scope!(DEBUG, "matching");
                    crate::scaling::mc64::compute_matching_general(a)?
                };
                match crate::scaling::Transversal::complete(cache) {
                    Ok(transversal) => Some(transversal),
                    Err(matched) => {
                        rsprobe::warn!(
                            "structurally rank-deficient ({matched} of {n} columns matched); row matching skipped"
                        );
                        None
                    }
                }
            } else {
                None
            };
            let (pattern, lower_nnz) = {
                let row_map = matching.as_ref().map(crate::scaling::Transversal::row_map);
                let row_map = row_map.as_deref();
                crate::symbolic::symmetrized(n, |j| {
                    a.row_idx[a.col_ptr[j]..a.col_ptr[j + 1]]
                        .iter()
                        .map(move |&r| row_map.map_or(r, |m| m[r]))
                })?
            };
            let symb = analyze_with(pattern, lower_nnz, opts, amd, None)?;
            let structure = match (symb.sym_and_levels(), symb.ll_schedule()) {
                (Some((sym, levels)), Some(sched)) => {
                    let row_map = matching.as_ref().map(crate::scaling::Transversal::row_map);
                    let _s = rsprobe::scope!(DEBUG, "structure");
                    {
                        LuStructure::build(
                            &a.col_ptr,
                            &a.row_idx,
                            row_map.as_deref(),
                            sym,
                            levels,
                            sched,
                        )
                    }
                }
                _ => LuStructure::empty(),
            };
            symb.probe(nnz, opts.ordering.method);
            Ok(LuSymbolic {
                symb,
                n,
                nnz,
                matching,
                requested_ordering: opts.ordering.method,
                est_cache: Default::default(),
                input: std::sync::OnceLock::new(),
                structure,
            })
        })
    }

    /// Whether the analysis carries an MC64 row matching.
    pub fn has_matching(&self) -> bool {
        self.matching.is_some()
    }

    /// PARDISO **phases 2-3**: equilibrate and LU-factor `a`, reusing this
    /// analysis, into a ready-to-solve [`LuSolver`]. `a` must share the analyzed
    /// pattern. The unsymmetric twin of [`LdltSymbolic::factor`].
    ///
    /// [`LdltSymbolic::factor`]: crate::numeric::ldlt::LdltSymbolic::factor
    pub fn factor<T: Scalar>(
        &self,
        a: &GeneralCsc<T>,
        opts: &Settings,
    ) -> Result<LuSolver<T>, RslabError> {
        run_serial(opts.serial, || {
            let _s = rsprobe::scope!("factor");
            let pools = super::node::LuPools::new();
            let (l, ut, factors, nnz, diagnostics, opts) = self.numeric(a, opts, None, &pools)?;
            let (plan_l, plan_u) = {
                let _s = rsprobe::scope!("solve layout");
                let plan = crate::numeric::supernodal::solve::SolvePlan::from_panels;
                (
                    plan(
                        l,
                        &factors.supernode_parent,
                        true,
                        opts.tuning.solve,
                        opts.serial,
                    ),
                    plan(
                        ut,
                        &factors.supernode_parent,
                        false,
                        opts.tuning.solve,
                        opts.serial,
                    ),
                )
            };
            Ok(LuSolver {
                factors,
                plan_l,
                plan_u,
                nnz,
                diagnostics,
                solves: Default::default(),
                works: Default::default(),
                factored: true,
                pools,
            })
        })
    }

    /// Factor `a` again into `lu`, a factor of this analysis (the next
    /// Newton step): the numeric factorization of [`factor`](Self::factor),
    /// its panels written into `lu`'s buffers and `lu`'s solve schedules and
    /// sweep times kept. The same bits as a fresh
    /// [`factor`](Self::factor). After an error `lu` holds no factor and
    /// refuses to solve until a refactorization succeeds.
    pub fn refactor<T: Scalar>(
        &self,
        a: &GeneralCsc<T>,
        opts: &Settings,
        lu: &mut LuSolver<T>,
    ) -> Result<(), RslabError> {
        run_serial(opts.serial, || {
            let _s = rsprobe::scope!("refactor");
            lu.factored = false;
            let storage = (lu.plan_l.take_storage(), lu.plan_u.take_storage());
            let (l, ut, factors, nnz, diagnostics, opts) =
                self.numeric(a, opts, Some(storage), &lu.pools)?;
            {
                let _s = rsprobe::scope!("solve layout");
                lu.plan_l.refill(
                    l,
                    &factors.supernode_parent,
                    true,
                    opts.tuning.solve,
                    opts.serial,
                );
                lu.plan_u.refill(
                    ut,
                    &factors.supernode_parent,
                    false,
                    opts.tuning.solve,
                    opts.serial,
                );
            }
            lu.factors = factors;
            lu.nnz = nnz;
            lu.diagnostics = diagnostics;
            lu.factored = true;
            Ok(())
        })
    }

    // https://github.com/milanofthe/rslab/issues/288
    #[allow(clippy::type_complexity)]
    fn numeric<T: Scalar>(
        &self,
        a: &GeneralCsc<T>,
        opts: &Settings,
        storage: Option<(PanelStorage<T>, PanelStorage<T>)>,
        pools: &super::node::LuPools<T>,
    ) -> Result<
        (
            PanelFactor<T>,
            PanelFactor<T>,
            LuPivots<T>,
            usize,
            crate::diagnostics::Diagnostics,
            Settings,
        ),
        RslabError,
    > {
        let estimate = self.estimate_memory::<T>();
        let mut warnings = opts.ignored_on(crate::numeric::settings::FactorPath::Lu);
        let growth = super::factor::delay_growth(opts);
        let numeric = factor_general_lu_numeric(self, a, opts, growth, storage, pools)?;
        let nnz = numeric.factor_nnz() as u64;
        let factor_bytes = numeric.bytes() as u64;
        let (delayed, forced) = (numeric.delayed, numeric.forced);
        if numeric.delays_dropped {
            warnings.push(format!(
                "delayed pivots exceed their allowance (LU_DELAY_ALLOWANCE = {LU_DELAY_ALLOWANCE}); \
                 factored without delays"
            ));
        }
        let (l, ut, factors) = numeric.into_parts();
        let scaling = match (
            &self.matching,
            &opts.equilibration(crate::numeric::settings::FactorPath::Lu),
        ) {
            (Some(_), _) => "Mc64RowMatching",
            (None, crate::scaling::ScalingStrategy::InfNorm) => "TwoSidedRuiz",
            (None, crate::scaling::ScalingStrategy::Identity) => "Identity",
            (None, _) => "TwoSidedRowCol",
        };
        let diagnostics = self.symb.finish_diagnostics(
            self.requested_ordering,
            scaling,
            crate::diagnostics::Diagnostics {
                n: self.n,
                nnz_a: self.nnz as u64,
                factor_nnz: nnz,
                factor_bytes,
                estimate: Some(estimate),
                numeric: crate::diagnostics::NumericReport {
                    perturbed: factors.floors.len(),
                    delayed: Some(delayed),
                    forced: Some(forced),
                    ..Default::default()
                },
                warnings,
                ..Default::default()
            },
        );
        Ok((l, ut, factors, nnz as usize, diagnostics, opts.clone()))
    }

    /// The analyzed dimension.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Per-supernode frontal-matrix dimensions `(ncol, nrow)` of the symmetrized
    /// pattern - for factorization-cost diagnostics (front-size distribution and
    /// a factor-flop estimate). See `SupernodalAnalysis::front_dims`.
    pub fn front_dims(&self) -> Vec<(usize, usize)> {
        self.symb.front_dims()
    }

    /// Number of assembly-tree levels (level-parallel factorization depth).
    pub fn n_levels(&self) -> usize {
        self.symb.n_levels()
    }

    /// Supernode count per assembly-tree level (available tree-parallelism by
    /// depth). See `SupernodalAnalysis::level_widths`.
    pub fn level_widths(&self) -> Vec<usize> {
        self.symb.level_widths()
    }

    /// **A-priori** peak-memory estimate for factoring a matrix of scalar type `T`
    /// with this analysis - computed purely from the symbolic structure, *before*
    /// any numeric work, so a scheduler can fail-fast or pick an approximation when
    /// the estimate exceeds the memory budget. Deterministic and reproducible.
    /// Exact symbolic factor fill (the compact L+U value count summed over
    /// supernodes), the reliable memory-backstop metric. Unlike
    /// [`MemoryEstimate::factor_nnz`](crate::diagnostics::MemoryEstimate::factor_nnz),
    /// a dense-panel upper bound that overshoots the real fill ~6-7x
    /// non-uniformly across orderings, this tracks the actually-stored fill.
    pub fn symbolic_factor_nnz(&self) -> usize {
        let Some((sym, _)) = self.symb.sym_and_levels() else {
            return 0;
        };
        let Some(sched) = self.symb.ll_schedule() else {
            return 0;
        };
        (0..sym.supernodes.len())
            .map(|s| {
                let nc = sym.supernodes[s].ncol;
                let cnrow = sched.rows(s).len().saturating_sub(nc);
                let l = nc * (nc + 1) / 2 + cnrow * nc;
                let u = nc * (nc + 1) / 2 + nc * cnrow;
                l + u
            })
            .sum()
    }

    // https://github.com/milanofthe/rslab/issues/288
    pub fn estimate_memory<T: Scalar>(&self) -> crate::diagnostics::MemoryEstimate {
        self.est_cache.get::<T>(|| self.estimate_memory_for::<T>())
    }

    fn estimate_memory_for<T: Scalar>(&self) -> crate::diagnostics::MemoryEstimate {
        let value_bytes = std::mem::size_of::<T>();
        let Some((sym, _)) = self.symb.sym_and_levels() else {
            return crate::diagnostics::MemoryEstimate {
                value_bytes,
                ..Default::default()
            };
        };
        let st = &self.structure;
        let nsuper = sym.supernodes.len();
        let panels: u64 = (0..nsuper)
            .map(|s| ((st.rows_l(s).len() + st.cols_u(s).len()) * sym.supernodes[s].ncol) as u64)
            .sum();
        let settings = Settings::default();
        let plan = self.memory_plan::<T>(&settings, 1);
        let factor_flops = (0..nsuper)
            .map(|s| {
                let nc = sym.supernodes[s].ncol as u64;
                (st.rows_l(s).len() * st.cols_u(s).len()) as u64 * nc
            })
            .sum();
        memory_estimate::<T>(panels, &plan, factor_flops, 0, 0)
    }

    /// The heap a factorization of scalar type `T` under `opts` needs, and a
    /// solve of `nrhs` right-hand sides after it, predicted from this
    /// analysis before any numeric work: for a preflight check
    /// ([`MemoryPlan::fits_in`](crate::MemoryPlan::fits_in)) and for
    /// scheduling factorizations side by side. The kernels' scratch grows
    /// with the worker count, so plan with the threads the factorization
    /// will run on.
    pub fn memory_plan<T: Scalar>(&self, opts: &Settings, nrhs: usize) -> crate::MemoryPlan {
        let st = &self.structure;
        self.symb.memory_plan::<T>(
            opts,
            nrhs,
            self.nnz,
            self.heap_bytes(),
            self.input.get().is_some(),
            true,
            LU_SCRATCH_POOLS,
            |sym, sched, threads| {
                let vb = std::mem::size_of::<T>();
                let (n, ns) = (sym.n, sym.supernodes.len());
                let w = |s: usize| sym.supernodes[s].ncol;
                let delay_growth = super::factor::delay_growth(opts);
                let (l_slots, u_slots) = super::factor::lu_slots(sym, st);
                let allowance = super::factor::delay_allowance(&l_slots, &u_slots, delay_growth);
                let panels: usize = l_slots
                    .iter()
                    .chain(&u_slots)
                    .map(|&(v, _)| v)
                    .sum::<usize>()
                    + allowance;
                let rows: usize = l_slots.iter().chain(&u_slots).map(|&(_, m)| m).sum();
                let passing: usize = if delay_growth > 0.0 {
                    (0..ns)
                        .map(|s| st.rows_l(s).len() + st.cols_u(s).len())
                        .sum()
                } else {
                    0
                };
                use crate::numeric::supernodal::solve::layout_size_for;
                let layout_l =
                    layout_size_for(sym, &|s| &st.rows_l(s)[w(s)..], &opts.tuning.solve, threads);
                let layout_u =
                    layout_size_for(sym, &|s| &st.cols_u(s)[w(s)..], &opts.tuning.solve, threads);
                let (idx, word) = (
                    std::mem::size_of::<crate::numeric::supernodal::Li>(),
                    std::mem::size_of::<usize>(),
                );
                let pivot_entries: usize = (0..ns)
                    .map(|s| {
                        let ws = w(s);
                        if ws == 0 {
                            0
                        } else {
                            ws.max(crate::constants::VEC_MIN_CAP)
                        }
                    })
                    .sum();
                let pivots_held = ns * std::mem::size_of::<super::delay::NodePivots<T>>()
                    + 2 * idx * pivot_entries
                    + idx * passing;
                let factor = vb * (panels + n)
                    + (layout_l.held + layout_u.held) as usize
                    + (std::mem::size_of::<[usize; 2]>() + std::mem::size_of::<[f64; 2]>()) * n
                    + word * ns
                    + pivots_held;
                let cells = super::factor::LlEmit::<T>::planned_bytes(n, ns, passing);
                let slots = word * (0..ns).map(|s| st.rows_l(s).len()).sum::<usize>() + idx * rows;
                let k = opts.kernel().k;
                let early_peak = crate::numeric::supernodal::analysis::plan_early_peak::<
                    super::node::EarlyLuFront<T>,
                >(sym, delay_growth == 0.0, threads, true, |s| {
                    let sn = &sym.supernodes[s];
                    let plan = super::node::lu_cmod_plan::<T>(sym, s, sched, st, &k);
                    plan.forks
                        .then_some(crate::numeric::supernodal::analysis::EarlyNodePlan {
                            supernode: s,
                            nrow_l: st.rows_l(s).len(),
                            cn_u: st.cols_u(s).len() - sn.ncol,
                            n_spans: plan.spans.len(),
                        })
                });
                MemoryPlanParts {
                    panels,
                    rows,
                    factor,
                    cells,
                    slots,
                    early_peak,
                    layout_build: layout_l.build.max(layout_u.build),
                    solve_per_rhs: layout_l.solve_per_rhs.max(layout_u.solve_per_rhs),
                }
            },
            |sym, sched, k, threads, s| {
                super::node::lu_node_scratch::<T>(s, sym, sched, st, k, threads)
            },
        )
    }
}

/// A factored unsymmetric LU solver, ready to solve against many right-hand
/// sides, the unsymmetric twin of [`LdltSolver`](crate::numeric::ldlt::LdltSolver).
/// Build via [`LuSymbolic::factor`] (analyze once, factor many) or the one-shot
/// [`LuSolver::factor`].
#[derive(Clone)]
pub struct LuSolver<T> {
    factors: LuPivots<T>,
    pub(crate) plan_l: crate::numeric::supernodal::solve::SolvePlan<T>,
    pub(crate) plan_u: crate::numeric::supernodal::solve::SolvePlan<T>,
    nnz: usize,
    diagnostics: crate::diagnostics::Diagnostics,
    solves: crate::diagnostics::SolveCounter,
    works: crate::numeric::direct::WorkPool<T>,
    factored: bool,
    pools: super::node::LuPools<T>,
}

impl<T: Scalar> LuSolver<T> {
    /// Heap bytes this factor holds: its values in solve layout, the pivots,
    /// the permutations and the solve schedule. `L` and `U^T` each have their own.
    pub fn heap_bytes(&self) -> u64 {
        use crate::memory::vec_bytes;
        let pivots = self.pools.pivots.lock().unwrap_or_else(|e| e.into_inner());
        let mut pivot_bytes =
            (pivots.len() * std::mem::size_of::<super::delay::NodePivots<T>>()) as u64;
        for s in 0..pivots.len() {
            // SAFETY: `pivots` is locked exclusively by this call; no factorization writes it.
            let pv = unsafe { pivots.get(s) };
            pivot_bytes += vec_bytes(&pv.rows)
                + vec_bytes(&pv.cols)
                + vec_bytes(&pv.off_l)
                + vec_bytes(&pv.off_u)
                + vec_bytes(&pv.passed_cols)
                + vec_bytes(&pv.passed_rows);
        }
        self.plan_l.heap_bytes()
            + self.plan_u.heap_bytes()
            + self.factors.heap_bytes()
            + pivot_bytes
    }

    /// One-shot analyze + equilibrate + factor of a general matrix `A`.
    pub fn factor(a: &GeneralCsc<T>, opts: &Settings) -> Result<Self, RslabError> {
        LuSymbolic::analyze(a, opts)?.factor(a, opts)
    }

    /// Per-call diagnostics: measured factor time, fill, thread budget, and the
    /// a-priori [`MemoryEstimate`](crate::diagnostics::MemoryEstimate).
    /// Everything this factorization can tell about itself (see
    /// [`Diagnostics`](crate::Diagnostics)), the solve-phase accumulators
    /// included. A snapshot.
    pub fn diagnostics(&self) -> crate::diagnostics::Diagnostics {
        self.diagnostics.snapshot_with(
            &self.solves,
            (self.factored && !self.plan_u.diag_inv().is_empty()).then(|| {
                1.0 / self
                    .plan_u
                    .diag_inv()
                    .iter()
                    .map(|v| v.magnitude())
                    .fold(0.0, f64::max)
            }),
        )
    }

    /// Stored fill `nnz(L) + nnz(U)`.
    pub fn factor_nnz(&self) -> usize {
        self.nnz
    }

    /// The matrix dimension.
    pub fn n(&self) -> usize {
        self.factors.n
    }
}

impl<T: Scalar> crate::numeric::direct::SolveCore<T> for LuSolver<T> {
    const NAME: &'static str = "lu";

    fn dim(&self) -> usize {
        self.factors.n
    }

    fn counter(&self) -> &crate::diagnostics::SolveCounter {
        &self.solves
    }
    fn works(&self) -> &crate::numeric::direct::WorkPool<T> {
        &self.works
    }

    fn perturbations(&self) -> &[crate::PivotFloor<T>] {
        &self.factors.floors
    }

    fn log_det_raw(&self) -> Result<crate::numeric::direct::LogDet<T>, RslabError> {
        require_factored(self.factored)?;
        let f = &self.factors;
        let mut d = crate::numeric::direct::LogDet::one();
        for &r in self.plan_u.diag_inv() {
            d.div(r);
        }
        d.permutation(&f.perm_row);
        d.permutation(&f.perm);
        for &s in f.d_row.iter().chain(&f.d_col) {
            d.div_scale(s);
        }
        Ok(d)
    }

    fn solve_raw_into(
        &self,
        b: &[T],
        nrhs: usize,
        transpose: bool,
        x: &mut [T],
        work: &mut crate::SolveWork<T>,
    ) -> Result<(), RslabError> {
        require_factored(self.factored)?;
        let f = &self.factors;
        let n = f.n;
        let (gather, g_scale, scatter, s_scale) = if transpose {
            (&f.perm, &f.d_col, &f.perm_row, &f.d_row)
        } else {
            (&f.perm_row, &f.d_row, &f.perm, &f.d_col)
        };
        let y = &mut work.y;
        let (first, last) = if transpose {
            (&self.plan_u, &self.plan_l)
        } else {
            (&self.plan_l, &self.plan_u)
        };
        first.sweep(&mut work.plan, nrhs, |pw| {
            let pool = pw.on_pool();
            crate::numeric::direct::gather_scaled(b, nrhs, gather, g_scale, y, pool);
            first.forward_block(nrhs, y, pw);
        });
        last.sweep(&mut work.plan, nrhs, |pw| {
            last.backward_block(nrhs, y, pw);
            let pool = pw.on_pool();
            crate::numeric::direct::scatter_scaled(y, nrhs, scatter, s_scale, x, pool);
        });
        debug_assert_eq!(scatter.len(), n);
        Ok(())
    }
}

crate::numeric::direct::direct_solver!(LuSolver);
