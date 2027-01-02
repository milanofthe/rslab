//! High-level generic sparse symmetric direct solver.
//!
//! [`LdltSolver`] wraps the supernodal factorization
//! ([`crate::numeric::ldlt`]) with symmetric equilibration and
//! a convenient factor-once / solve-many interface. It works for both `f64`
//! (real symmetric) and `Complex<f64>` (complex symmetric, PARDISO `mtype 6`).
//!
//! ## Equilibration
//!
//! Before factoring, the matrix is symmetrically scaled `A_hat = D A D` with a
//! **real** diagonal `D = diag(s)`, `s_i = 1/sqrt(r_i)`, where `r_i = max_j |A_ij|` is
//! the row magnitude. This one-pass infinity-norm equilibration improves
//! conditioning and, because it uses off-diagonal magnitudes, tolerates a zero
//! diagonal (common in complex-symmetric and saddle-point systems). Solving
//! `A x = b` becomes: factor `A_hat`, then `x = D * (A_hat^-1 * (D b))`.
//!
//! ## Solves
//!
//! The numeric factorization produces the factor in supernodal panel form
//! (`PanelFactor`: dense column panels per front, one shared row
//! list each), which the solve plan of [`crate::numeric::supernodal::solve`]
//! takes as its storage; the `solve-layout` diagnostics stage is the tree
//! schedule built over it. [`LdltSolver::solve`] and
//! [`LdltSolver::solve_many`] then run tree-parallel sweeps whose result is
//! bit-identical for every thread count.

use super::factor::{factor_numeric, LdltNumeric};
use super::pivots::LdltPivots;
use crate::constants::{DISCRIMINANT_FACTOR, LDLT_SCRATCH_POOLS};
use crate::error::RslabError;
use crate::numeric::settings::Settings;
use crate::numeric::supernodal::analysis::{
    analyze_with as analyze_pattern_with, memory_estimate, require_factored, run_serial,
    MemoryPlanParts, SupernodalAnalysis,
};
use crate::numeric::supernodal::panel::PanelFactor;
use crate::scalar::Scalar;
use crate::sparse::csc::CscMatrix;

mod sparse;

/// A factored sparse symmetric matrix, ready to solve against many right-hand
/// sides. Generic over the scalar field `T` (`f64` or `Complex<f64>`).
#[derive(Clone)]
pub struct LdltSolver<T> {
    factors: LdltPivots<T>,
    scale: Vec<f64>,
    diagnostics: crate::diagnostics::Diagnostics,
    solves: crate::diagnostics::SolveCounter,
    works: crate::numeric::direct::WorkPool<T>,
    pub(crate) plan: crate::numeric::supernodal::solve::SolvePlan<T>,
    factored: bool,
    pools: super::bunch_kaufman::BkPools<T>,
}

impl<T: Scalar> LdltSolver<T> {
    /// Heap bytes this factor holds: its values in solve layout, the pivots,
    /// the permutations and the solve schedule.
    pub fn heap_bytes(&self) -> u64 {
        self.plan.heap_bytes() + self.factors.heap_bytes() + crate::memory::vec_bytes(&self.scale)
    }

    /// The matrix dimension.
    pub fn n(&self) -> usize {
        self.factors.n
    }

    /// Per-call diagnostics for this factorization: measured factor time, fill,
    /// thread budget, and the a-priori [`MemoryEstimate`](crate::diagnostics::MemoryEstimate).
    /// Everything this factorization can tell about itself (see
    /// [`Diagnostics`](crate::Diagnostics)), the solve-phase accumulators
    /// included. A snapshot.
    pub fn diagnostics(&self) -> crate::diagnostics::Diagnostics {
        let mut d = self.diagnostics.clone();
        d.solves = self.solves.snapshot();
        d.numeric.min_pivot = (self.factored && self.factors.n > 0).then(|| self.min_pivot());
        d.numeric.growth = d.numeric.growth.filter(|_| self.factored);
        d
    }

    fn min_pivot(&self) -> f64 {
        let f = &self.factors;
        let mut m = f64::INFINITY;
        let mut k = 0;
        while k < f.n {
            if f.two_by_two[k] {
                let (a, b, c) = (f.d_diag[k], f.d_subdiag[k], f.d_diag[k + 1]);
                m = m.min(two_by_two_min_sv(a, b, c));
                k += 2;
            } else {
                m = m.min(f.d_diag[k].magnitude());
                k += 1;
            }
        }
        m
    }

    /// Number of stored nonzeros in the global lower-triangular factor `L`
    /// (the fill). The primary sparse memory metric: RLA stores only `L` of
    /// the symmetric factorization, against which a general LU stores both
    /// `L` and `U` of the full (two-triangle) matrix.
    pub fn factor_nnz(&self) -> usize {
        self.diagnostics.factor_nnz as usize
    }

    /// Inertia (counts of positive/negative/zero eigenvalues) of the factored
    /// matrix. **Exact only for a real symmetric matrix** (`T = f64`/`f32`);
    /// equilibration uses a real diagonal `D > 0`, so the signs are preserved.
    /// For a complex-symmetric matrix the eigenvalues are complex and have no
    /// sign - there it is advisory (classified by each pivot's real part).
    pub fn inertia(&self) -> &crate::inertia::Inertia {
        &self.factors.inertia
    }

    /// Analyze, equilibrate and factor `A = P^T L D L^T P` in one call; for
    /// the *analyze once, factor many* workflow use [`LdltSymbolic`].
    pub fn factor(a: &CscMatrix<T>, opts: &Settings) -> Result<Self, RslabError> {
        LdltSymbolic::analyze(a, opts)?.factor(a, opts)
    }
}

pub(super) fn two_by_two_min_sv<T: Scalar>(a: T, b: T, c: T) -> f64 {
    let (s, [(ar, ai), (br, bi), (cr, ci)]) = super::bunch_kaufman::scale_2x2(a, b, c);
    if s == 0.0 || !s.is_finite() {
        return s;
    }
    let det_re = (ar * cr - ai * ci) - (br * br - bi * bi);
    let det_im = (ar * ci + ai * cr) - 2.0 * br * bi;
    let det = det_re.hypot(det_im);
    let fro = (ar * ar + ai * ai) + 2.0 * (br * br + bi * bi) + (cr * cr + ci * ci);
    let disc = (fro * fro - DISCRIMINANT_FACTOR * det * det)
        .max(0.0)
        .sqrt();
    let smax = ((fro + disc) / 2.0).sqrt();
    if smax > 0.0 {
        s * (det / smax)
    } else {
        0.0
    }
}

impl<T: Scalar> crate::numeric::direct::SolveCore<T> for LdltSolver<T> {
    const NAME: &'static str = "ldlt";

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
        let mut k = 0;
        while k < f.n {
            if f.two_by_two[k] {
                let off = f.d_subdiag[k];
                d.mul(f.d_diag[k] * f.d_diag[k + 1] - off * off);
                k += 2;
            } else {
                d.mul(f.d_diag[k]);
                k += 1;
            }
        }
        for &s in &self.scale {
            d.div_scale(s);
            d.div_scale(s);
        }
        Ok(d)
    }

    fn solve_raw_into(
        &self,
        b: &[T],
        nrhs: usize,
        _transpose: bool,
        x: &mut [T],
        work: &mut crate::SolveWork<T>,
    ) -> Result<(), RslabError> {
        require_factored(self.factored)?;
        let n = self.factors.n;
        let y = &mut work.y;
        let (perm, scale) = (&self.factors.perm[..], &self.scale[..]);
        self.plan.sweep(&mut work.plan, nrhs, |pw| {
            let pool = pw.on_pool();
            crate::numeric::direct::gather_scaled(b, nrhs, perm, scale, y, pool);
            self.plan.solve_block_inner(&self.factors, y, nrhs, pw)?;
            crate::numeric::direct::scatter_scaled(y, nrhs, perm, scale, x, pool);
            Ok::<(), RslabError>(())
        })?;
        debug_assert_eq!(perm.len(), n);
        Ok(())
    }
}

crate::numeric::direct::direct_solver!(LdltSolver);

// https://github.com/milanofthe/rslab/issues/288
fn equilibration<T: Scalar>(
    a: &CscMatrix<T>,
    strategy: &crate::scaling::ScalingStrategy,
) -> Result<Option<Vec<f64>>, RslabError> {
    use crate::scaling::ScalingStrategy;
    let scale = match strategy {
        ScalingStrategy::OnePassInfNorm => crate::scaling::compute_onepass(a).0,
        ScalingStrategy::InfNorm => crate::scaling::compute_infnorm(a).0,
        ScalingStrategy::Identity => return Ok(None),
        ScalingStrategy::External(s) => {
            if s.len() != a.n {
                return Err(RslabError::InvalidInput(format!(
                    "external scaling has length {} but matrix has n={}",
                    s.len(),
                    a.n,
                )));
            }
            s.clone()
        }
        other => {
            if let Some(real) = (a as &dyn std::any::Any).downcast_ref::<CscMatrix<f64>>() {
                crate::scaling::compute_scaling(real, other)?.0
            } else {
                let mag = CscMatrix::<f64> {
                    n: a.n,
                    col_ptr: a.col_ptr.clone(),
                    row_idx: a.row_idx.clone(),
                    values: a.values.iter().map(|v| v.magnitude()).collect(),
                };
                crate::scaling::compute_scaling(&mag, other)?.0
            }
        }
    };
    Ok(Some(scale))
}

/// Reusable PARDISO-style **phase-1 analysis** for [`LdltSolver`].
///
/// Analyze a sparsity pattern once, then [`factor`](Self::factor) many value
/// sets that share it - FEM Newton steps, time stepping, or a frequency sweep
/// where only the matrix entries change. The analysis (fill-reducing ordering,
/// supernodes, assembly-tree levels) is the expensive value-independent part;
/// reusing it across factorizations is the core PARDISO efficiency win.
///
/// One analysis serves any scalar field: the same [`LdltSymbolic`] can
/// [`factor`](Self::factor) an `f64` matrix and a `Complex<f64>` matrix that
/// share the pattern.
///
/// ```
/// use rslab::{LdltSymbolic, Settings, CscMatrix};
/// # fn demo(pattern_vals: &[f64], updated_vals: &[f64]) -> Result<(), rslab::RslabError> {
/// let a = CscMatrix::<f64>::from_triplets(2, &[0, 1], &[0, 1], &[2.0, 3.0])?;
/// let analysis = LdltSymbolic::analyze(&a, &Settings::default())?;        // phase 1, once
/// let f1 = analysis.factor(&a, &Settings::default())?; // phase 2/3
/// let _x = f1.solve(&[1.0, 1.0])?;
/// // ... later, same pattern, new values: analysis.factor(&a2, &opts)? ...
/// # Ok(()) }
/// ```
pub struct LdltSymbolic {
    symbolic: SupernodalAnalysis,
    nnz: usize,
    requested_ordering: crate::symbolic::OrderingMethod,
    est_cache: crate::diagnostics::EstimateCache,
}

impl LdltSymbolic {
    /// Heap bytes this analysis holds: the ordering, the supernodes, the
    /// schedule and, once a factorization has built it, the input program
    /// every later factorization reuses.
    /// The analysis stays alive while it is factored, so these bytes are part
    /// of every factorization's footprint.
    pub fn heap_bytes(&self) -> u64 {
        self.symbolic.heap_bytes()
    }

    /// Phase 1: analyze the sparsity pattern of `a` under the ordering and
    /// amalgamation settings. The values only pair the rows whose diagonal
    /// is too small for a 1x1 pivot (`|a_zz| < alpha max_j |a_zj|`, alpha of
    /// Bunch-Kaufman) with their largest off-diagonal entry, and the
    /// analysis places each pair on adjacent columns of one supernode. The
    /// factorization pivots a pair as a 2x2 block where both columns lie in
    /// one panel of the kernel; where a panel edge falls between them, it
    /// pivots the first column alone. A zero-valued template pairs nothing.
    pub fn analyze<T: Scalar>(a: &CscMatrix<T>, opts: &Settings) -> Result<Self, RslabError> {
        Self::analyze_from(a, opts, None)
    }

    pub(crate) fn analyze_from<T: Scalar>(
        a: &CscMatrix<T>,
        opts: &Settings,
        amd: Option<&[usize]>,
    ) -> Result<Self, RslabError> {
        run_serial(opts.serial, || {
            a.validate()?;
            let _s = rsprobe::scope!("analyze");
            let pattern = crate::symbolic::full_pattern(a.n, &a.col_ptr, &a.row_idx)?;
            let mate = crate::symbolic::pairs::mates(a);
            let symbolic =
                analyze_pattern_with(pattern, a.row_idx.len(), opts, amd, mate.as_deref())?;
            let sym = Self {
                symbolic,
                nnz: a.row_idx.len(),
                requested_ordering: opts.ordering.method,
                est_cache: Default::default(),
            };
            sym.symbolic.probe(a.row_idx.len(), opts.ordering.method);
            Ok(sym)
        })
    }

    /// The analyzed matrix dimension.
    pub fn n(&self) -> usize {
        self.symbolic.n()
    }

    /// Per-supernode frontal dimensions `(ncol, nrow)` of the analyzed pattern.
    /// See `SupernodalAnalysis::front_dims`.
    pub fn front_dims(&self) -> Vec<(usize, usize)> {
        self.symbolic.front_dims()
    }

    /// Number of assembly-tree levels (level-parallel factorization depth).
    pub fn n_levels(&self) -> usize {
        self.symbolic.n_levels()
    }

    /// Supernode count per assembly-tree level (available tree-parallelism by
    /// depth). See `SupernodalAnalysis::level_widths`.
    pub fn level_widths(&self) -> Vec<usize> {
        self.symbolic.level_widths()
    }

    /// **A-priori** peak-memory estimate for factoring a matrix of scalar type `T`
    /// (LDL^T path) - a pure, deterministic function of the symbolic structure, for
    /// fail-fast / scheduling before any numeric work. See
    /// [`LuSymbolic::estimate_memory`](crate::LuSymbolic::estimate_memory).
    /// Exact symbolic factor fill (nonzeros, from the column counts, x1.2 slack),
    /// the reliable memory-backstop metric. Unlike
    /// [`MemoryEstimate::factor_nnz`](crate::diagnostics::MemoryEstimate::factor_nnz),
    /// which is a dense-supernode *upper bound* that overshoots the real fill
    /// non-uniformly across orderings (so comparing two of them can pick the worse
    /// one), this tracks the actual stored fill and is comparable across orderings.
    pub fn symbolic_factor_nnz(&self) -> usize {
        self.symbolic
            .sym_and_levels()
            .map(|(s, _)| s.factor_nnz)
            .unwrap_or(0)
    }

    // https://github.com/milanofthe/rslab/issues/288
    pub fn estimate_memory<T: Scalar>(&self) -> crate::diagnostics::MemoryEstimate {
        self.est_cache.get::<T>(|| self.estimate_memory_for::<T>())
    }

    fn estimate_memory_for<T: Scalar>(&self) -> crate::diagnostics::MemoryEstimate {
        let value_bytes = std::mem::size_of::<T>();
        let (Some((sym, levels)), Some(sched)) =
            (self.symbolic.sym_and_levels(), self.symbolic.ll_schedule())
        else {
            return crate::diagnostics::MemoryEstimate {
                value_bytes,
                ..Default::default()
            };
        };
        let nsuper = sym.supernodes.len();
        let dims = |s: usize| (sym.supernodes[s].ncol as u64, sched.rows(s).len() as u64);
        let panels: u64 = (0..nsuper)
            .map(|s| {
                let (nc, nr) = dims(s);
                nr * nc
            })
            .sum();
        let settings = Settings::default();
        let plan = self.memory_plan::<T>(&settings, 1);
        let mut crit = vec![0u64; nsuper];
        let mut cp = 0u64;
        let mut flops = 0u64;
        for s in 0..nsuper {
            debug_assert!(sym.supernodes[s].children.iter().all(|&c| c < s));
            let (nc, nr) = dims(s);
            let ff = nr * nr * nc;
            flops += ff;
            let cmax = sym.supernodes[s]
                .children
                .iter()
                .map(|&c| crit[c])
                .max()
                .unwrap_or(0);
            crit[s] = ff + cmax;
            cp = cp.max(crit[s]);
        }
        memory_estimate::<T>(
            panels,
            &plan,
            flops,
            cp,
            levels.iter().map(|l| l.len()).max().unwrap_or(1) as u64,
        )
    }

    /// The heap a factorization of scalar type `T` under `opts` needs, and a
    /// solve of `nrhs` right-hand sides after it, predicted from this
    /// analysis before any numeric work: for a preflight check
    /// ([`MemoryPlan::fits_in`](crate::MemoryPlan::fits_in)) and for
    /// scheduling factorizations side by side. The kernels' scratch grows
    /// with the worker count, so plan with the threads the factorization
    /// will run on.
    pub fn memory_plan<T: Scalar>(&self, opts: &Settings, nrhs: usize) -> crate::MemoryPlan {
        self.symbolic.memory_plan::<T>(
            opts,
            nrhs,
            self.nnz,
            self.heap_bytes(),
            self.symbolic.input_built(),
            false,
            LDLT_SCRATCH_POOLS,
            |sym, sched, threads| {
                let vb = std::mem::size_of::<T>();
                let (n, ns) = (sym.n, sym.supernodes.len());
                let w = |s: usize| sym.supernodes[s].ncol;
                let r = |s: usize| sched.rows(s).len();
                let delay_growth = super::factor::delay_growth(opts);
                let slots_v = super::factor::ldlt_slots(sym, sched);
                let allowance = super::factor::delay_allowance(&slots_v, delay_growth);
                let panels: usize = slots_v.iter().map(|&(v, _)| v).sum::<usize>() + allowance;
                let rows: usize = slots_v.iter().map(|&(_, m)| m).sum();
                let passing: usize = if delay_growth > 0.0 {
                    (0..ns).map(r).sum()
                } else {
                    0
                };
                let layout = crate::numeric::supernodal::solve::layout_size_for(
                    sym,
                    &|s| &sched.rows(s)[w(s)..],
                    &opts.tuning.solve,
                    threads,
                );
                let (idx, word) = (
                    std::mem::size_of::<crate::numeric::supernodal::Li>(),
                    std::mem::size_of::<usize>(),
                );
                let factor = vb * panels
                    + layout.held as usize
                    + n * (std::mem::size_of::<[T; 4]>()
                        + std::mem::size_of::<bool>()
                        + std::mem::size_of::<usize>()
                        + std::mem::size_of::<f64>())
                    + word * ns;
                let cells = super::factor::LlEmitLdlt::<T>::planned_bytes(n, ns, passing);
                let slots: usize = (0..ns)
                    .map(|s| {
                        w(s) * (std::mem::size_of::<[T; 2]>() + std::mem::size_of::<bool>())
                            + word * r(s)
                    })
                    .sum::<usize>()
                    + idx * rows;
                let k = opts.kernel().k;
                let early_peak = crate::numeric::supernodal::analysis::plan_early_peak::<
                    super::node::EarlyLdltFront<T>,
                >(sym, true, threads, false, |s| {
                    let plan =
                        crate::numeric::supernodal::CmodPlan::symmetric::<T>(sym, s, sched, &k);
                    plan.forks
                        .then_some(crate::numeric::supernodal::analysis::EarlyNodePlan {
                            supernode: s,
                            nrow_l: r(s),
                            cn_u: 0,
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
                    layout_build: layout.build,
                    solve_per_rhs: layout.solve_per_rhs,
                }
            },
            |sym, sched, k, threads, s| {
                super::node::ll_node_scratch::<T>(s, sym, sched, k, threads)
            },
        )
    }

    /// Phases 2-3: equilibrate and factor `a`, reusing this analysis. `a` must
    /// carry the same sparsity pattern the analysis was built from (same `n`
    /// and `nnz`), otherwise an [`RslabError::InvalidInput`] is returned.
    pub fn factor<T: Scalar>(
        &self,
        a: &CscMatrix<T>,
        opts: &Settings,
    ) -> Result<LdltSolver<T>, RslabError> {
        run_serial(opts.serial, || {
            let _s = rsprobe::scope!("factor");
            let pools = super::bunch_kaufman::BkPools::new();
            let (factor, factors, scale, diagnostics, opts) =
                self.numeric(a, opts, None, &pools)?;
            let plan = {
                let _s = rsprobe::scope!("solve layout");
                crate::numeric::supernodal::solve::SolvePlan::from_panels(
                    factor,
                    &factors.supernode_parent,
                    true,
                    opts.tuning.solve,
                    opts.serial,
                )
            };
            Ok(LdltSolver {
                factors,
                scale,
                diagnostics,
                solves: Default::default(),
                works: Default::default(),
                plan,
                factored: true,
                pools,
            })
        })
    }

    /// Factor `a` again into `ldlt`, a factor of this analysis (the next
    /// Newton step): the numeric factorization of [`factor`](Self::factor),
    /// its panels written into `ldlt`'s buffer and `ldlt`'s solve schedule
    /// and sweep times kept. The same bits as a fresh
    /// [`factor`](Self::factor). After an error `ldlt` holds no factor and
    /// refuses to solve until a refactorization succeeds.
    pub fn refactor<T: Scalar>(
        &self,
        a: &CscMatrix<T>,
        opts: &Settings,
        ldlt: &mut LdltSolver<T>,
    ) -> Result<(), RslabError> {
        run_serial(opts.serial, || {
            let _s = rsprobe::scope!("refactor");
            ldlt.factored = false;
            let storage = ldlt.plan.take_storage();
            let (factor, factors, scale, diagnostics, opts) =
                self.numeric(a, opts, Some(storage), &ldlt.pools)?;
            {
                let _s = rsprobe::scope!("solve layout");
                ldlt.plan.refill(
                    factor,
                    &factors.supernode_parent,
                    true,
                    opts.tuning.solve,
                    opts.serial,
                );
            }
            ldlt.factors = factors;
            ldlt.scale = scale;
            ldlt.diagnostics = diagnostics;
            ldlt.factored = true;
            Ok(())
        })
    }

    #[cfg(test)]
    pub(super) fn symbolic_analysis(&self) -> &SupernodalAnalysis {
        &self.symbolic
    }

    #[allow(clippy::type_complexity)]
    fn numeric<T: Scalar>(
        &self,
        a: &CscMatrix<T>,
        opts: &Settings,
        storage: Option<crate::numeric::supernodal::panel::PanelStorage<T>>,
        pools: &super::bunch_kaufman::BkPools<T>,
    ) -> Result<
        (
            PanelFactor<T>,
            LdltPivots<T>,
            Vec<f64>,
            crate::diagnostics::Diagnostics,
            Settings,
        ),
        RslabError,
    > {
        a.validate()?;
        let estimate = self.estimate_memory::<T>();
        let mut warnings = opts.ignored_on(crate::numeric::settings::FactorPath::Ldlt);
        let scale = {
            let _s = rsprobe::scope!("scale");
            equilibration(
                a,
                &opts.equilibration(crate::numeric::settings::FactorPath::Ldlt),
            )?
        };
        let numeric = factor_numeric(&self.symbolic, a, scale.as_deref(), opts, storage, pools)?;
        let scale = scale.unwrap_or_else(|| vec![1.0; a.n]);
        let factor_nnz = (numeric.factor.nnz() - numeric.n_zeros) as u64;
        let factor_bytes = numeric.factor.bytes() as u64;
        let LdltNumeric {
            factor,
            pivots: factors,
            growth,
            delayed,
            forced,
            delays_dropped,
            ..
        } = numeric;
        if delays_dropped {
            warnings.push(format!(
                "delayed pivots exceed their allowance (LDLT_DELAY_ALLOWANCE = {}); \
                 factored without delays",
                crate::constants::LDLT_DELAY_ALLOWANCE
            ));
        }
        let diagnostics = self.symbolic.finish_diagnostics(
            self.requested_ordering,
            format!("{:?}", opts.scaling),
            crate::diagnostics::Diagnostics {
                n: a.n,
                nnz_a: self.nnz as u64,
                factor_nnz,
                factor_bytes,
                estimate: Some(estimate),
                numeric: crate::diagnostics::NumericReport {
                    perturbed: factors.floors.len(),
                    two_by_two: Some(factors.two_by_two.iter().filter(|&&b| b).count()),
                    inertia: Some((
                        factors.inertia.positive,
                        factors.inertia.negative,
                        factors.inertia.zero,
                    )),
                    growth: (a.n > 0).then_some(growth),
                    delayed: Some(delayed),
                    forced: Some(forced),
                    ..Default::default()
                },
                warnings,
                ..Default::default()
            },
        );
        Ok((factor, factors, scale, diagnostics, opts.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scaling::ScalingStrategy;
    use crate::test_constants::{fixed_refinement, gamma, solve_backward_error, U64, UC64};
    use crate::test_grid::{grid2d_lower, grid3d_lower, tridiag_lower};
    use crate::test_residual::backward_error;
    use num_complex::Complex;

    fn c64(re: f64, im: f64) -> Complex<f64> {
        Complex::new(re, im)
    }

    #[test]
    fn race_is_pareto_and_critical_path_populated() {
        let a = grid3d_lower(24, 6.5);
        let amd_fill = LdltSymbolic::analyze(
            &a,
            &Settings::default().with_ordering(crate::symbolic::OrderingMethod::Amd),
        )
        .unwrap()
        .symbolic_factor_nnz();
        let s = Settings::default();
        let sym = LdltSymbolic::analyze(&a, &s).unwrap();
        assert!(sym.symbolic_factor_nnz() <= amd_fill);
        let est = sym.estimate_memory::<f64>();
        assert!(
            est.critical_path_flops > 0
                && est.critical_path_flops <= est.factor_flops
                && est.max_tree_width >= 1
        );
        let solver = sym.factor(&a, &s).unwrap();
        let b: Vec<f64> = (0..a.n).map(|i| (i % 7) as f64 - 3.0).collect();
        assert!(
            backward_error(&a, &solver.solve(&b).unwrap(), &b) <= solve_backward_error(a.n, U64)
        );
    }

    // https://github.com/milanofthe/rslab/issues/288
    #[cfg(feature = "matgen")]
    #[test]
    fn race_finds_nd_class_win_on_curl_curl() {
        let a = crate::matgen::fem::curl_curl(&[22, 22, 22], 0.8, 0.1);
        let amd_fill = LdltSymbolic::analyze(
            &a,
            &Settings::default().with_ordering(crate::symbolic::OrderingMethod::Amd),
        )
        .unwrap()
        .symbolic_factor_nnz();
        let sym = LdltSymbolic::analyze(&a, &Settings::default()).unwrap();
        assert!((sym.symbolic_factor_nnz() as f64) < amd_fill as f64 * 0.75);
    }

    #[test]
    fn scaling_strategies_badly_scaled_and_inertia() {
        let n = 12;
        let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for j in 0..n {
            rows.push(j);
            cols.push(j);
            vals.push(10.0_f64.powi(j as i32 - 6));
            if j + 1 < n {
                rows.push(j + 1);
                cols.push(j);
                vals.push(1.0);
            }
        }
        let a = CscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
        let b: Vec<f64> = (0..n).map(|i| (i as f64) + 1.0).collect();
        let x = LdltSolver::factor(&a, &Settings::default())
            .unwrap()
            .solve(&b)
            .unwrap();
        let mut ax = vec![0.0; n];
        a.symv(&x, &mut ax);
        let mut abs_ax = vec![0.0; n];
        crate::refine::RefineOperator::apply_abs(&a, &x, &mut abs_ax);
        let omega = (0..n)
            .map(|i| (ax[i] - b[i]).abs() / (abs_ax[i] + b[i].abs()))
            .fold(0.0, f64::max);
        assert!(omega <= solve_backward_error(n, U64));

        let g = grid2d_lower(6, 6.0f64, -1.0);
        let bg: Vec<f64> = (0..g.n).map(|i| (i % 7) as f64 - 3.0).collect();
        let sym = LdltSymbolic::analyze(&g, &Settings::default()).unwrap();
        for strat in [
            ScalingStrategy::OnePassInfNorm,
            ScalingStrategy::Identity,
            ScalingStrategy::InfNorm,
            ScalingStrategy::Mc64Symmetric,
        ] {
            let f = sym
                .factor(&g, &Settings::default().with_scaling(strat))
                .unwrap();
            assert!(
                backward_error(&g, &f.solve(&bg).unwrap(), &bg) <= solve_backward_error(g.n, U64)
            );
        }
        assert_eq!(
            Settings::default().equilibration(crate::numeric::settings::FactorPath::Ldlt),
            ScalingStrategy::OnePassInfNorm
        );

        let diag = [2.0_f64, -3.0, 4.0, -1.0, 5.0];
        let idx: Vec<usize> = (0..diag.len()).collect();
        let ad = CscMatrix::from_triplets(diag.len(), &idx, &idx, &diag).unwrap();
        let fd = LdltSolver::factor(&ad, &Settings::default()).unwrap();
        assert_eq!(
            (
                fd.inertia().positive,
                fd.inertia().negative,
                fd.inertia().zero,
                fd.inertia().total()
            ),
            (3, 2, 0, 5)
        );
    }

    #[test]
    fn phased_knobs_solve_many_refined_and_errors() {
        let tr = tridiag_lower(7, 4.0f64, -1.0);
        let f = LdltSolver::factor(&tr, &Settings::default()).unwrap();
        let nrhs = 4;
        let bm: Vec<f64> = (0..tr.n * nrhs).map(|k| (k % 5) as f64 - 2.0).collect();
        let xm = f.solve_many(&bm, nrhs).unwrap();
        for c in 0..nrhs {
            assert_eq!(
                &xm[c * tr.n..(c + 1) * tr.n],
                &f.solve(&bm[c * tr.n..(c + 1) * tr.n]).unwrap()[..]
            );
        }

        let n = 8;
        let tmpl = tridiag_lower(n, c64(1.0, 0.0), c64(1.0, 0.0));
        let analysis = LdltSymbolic::analyze(&tmpl, &Settings::default()).unwrap();
        assert_eq!(analysis.n(), n);
        let b: Vec<_> = (0..n).map(|i| c64(i as f64 - 4.0, 1.0)).collect();
        for shift in [0.0, 2.0, -1.5] {
            let a = tridiag_lower(n, c64(4.0 + shift, 1.0), c64(-1.0, 0.2));
            let xp = analysis
                .factor(&a, &Settings::default())
                .unwrap()
                .solve(&b)
                .unwrap();
            let xo = LdltSolver::factor(&a, &Settings::default())
                .unwrap()
                .solve(&b)
                .unwrap();
            assert_eq!(xp, xo);
            assert!(backward_error(&a, &xp, &b) <= solve_backward_error(n, UC64));
        }

        let g = grid2d_lower(8, c64(4.0, 0.5), c64(-1.0, 0.1));
        let bg: Vec<_> = (0..g.n).map(|i| c64(i as f64 - 30.0, 1.0)).collect();
        for opts in [
            Settings::default().with_ordering(crate::OrderingMethod::Amd),
            Settings::default().with_ordering(crate::OrderingMethod::MetisND),
            Settings::default().tuned(|t| t.amalgamation.nemin = 1),
            Settings::default().tuned(|t| t.amalgamation.relax = None),
        ] {
            let fg = LdltSymbolic::analyze(&g, &opts)
                .unwrap()
                .factor(&g, &Settings::default())
                .unwrap();
            assert!(
                backward_error(&g, &fg.solve(&bg).unwrap(), &bg) <= solve_backward_error(g.n, UC64)
            );
        }

        let ar = tridiag_lower(30, c64(3.0, 0.4), c64(-1.0, 0.2));
        let br: Vec<_> = (0..ar.n).map(|i| c64(i as f64 - 15.0, 2.0)).collect();
        let fr = LdltSolver::factor(&ar, &Settings::default()).unwrap();
        let r_plain = backward_error(&ar, &fr.solve(&br).unwrap(), &br);
        let x_ref = fr
            .solve_refined(&ar, &br, &crate::RefinePolicy::steps(3))
            .unwrap()
            .0;
        let r_ref = backward_error(&ar, &x_ref, &br);
        assert!(r_ref <= r_plain && r_ref <= fixed_refinement(ar.n, UC64) + gamma(4, UC64));

        let d3 =
            CscMatrix::<f64>::from_triplets(3, &[0, 1, 2], &[0, 1, 2], &[2.0, 2.0, 2.0]).unwrap();
        let d3_extra = CscMatrix::<f64>::from_triplets(
            3,
            &[0, 1, 1, 2],
            &[0, 0, 1, 2],
            &[2.0, -1.0, 2.0, 2.0],
        )
        .unwrap();
        let sym3 = LdltSymbolic::analyze(&d3, &Settings::default()).unwrap();
        assert!(sym3.factor(&d3_extra, &Settings::default()).is_err());
        let s3 = sym3.factor(&d3, &Settings::default()).unwrap();
        assert!(matches!(
            s3.solve(&[1.0, 2.0]),
            Err(RslabError::DimensionMismatch { .. })
        ));
    }
}
