//! Solver settings shared by the LDL^T and LU paths: the numeric and
//! analysis knobs of [`SolverSettings`], grouped by phase, the static-pivot
//! policy, and the worker-thread policy with the scoped pools the
//! factorizations run in.
//!
//! Every tuning constant of the analysis, the kernels and the solve is a
//! field here, with the tuned value as its default. The groups compose
//! with struct update syntax:
//!
//! ```
//! use rslab::{KernelSettings, SolverSettings};
//! let mut s = SolverSettings::default();
//! s.ordering.nd.fm_passes = 4;
//! s.kernels = KernelSettings { panel_nb: 32, ..Default::default() };
//! ```

use crate::constants::*;
use crate::scaling::ScalingStrategy;
use crate::symbolic::{AmalgamationStrategy, OrderingMethod, RelaxAmalgamation};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

pub use rslab_amd::AmdOptions;
pub use rslab_amf::AmfOptions;
pub use rslab_metis::MetisOptions;

/// Action to take when a near-zero pivot is encountered during factorization.
#[derive(Debug, Clone, PartialEq)]
pub enum ZeroPivotAction {
    /// Accept the tiny pivot at face value (zero the column, count as a zero in
    /// the inertia signature, flag for iterative refinement). The perturbation
    /// magnitude is unbounded - use only when downstream code tolerates sign
    /// loss in the perturbed positions and re-checks inertia.
    ForceAccept,
    /// Return [`RslabError::NumericallyRankDeficient`](crate::RslabError::NumericallyRankDeficient).
    Fail,
    /// Replace the tiny pivot with `sign(d) * max(|d|, abs_floor)`, keeping the
    /// column live (LAPACK / MA57-style static pivoting). The factor satisfies
    /// `L*D*L^T = A + delta ` for the produced `L`, `D`; `delta ` is bounded in the worst
    /// case by `||A[:,k]||^2 / abs_floor`, so drive iterative refinement against
    /// the unperturbed `A` for tight tolerances. The factor reports `delta`
    /// in `A`'s indices ([`LuSolver::perturbations`](crate::LuSolver::perturbations)),
    /// and [`RefineSystem::Factored`](crate::RefineSystem::Factored) refines
    /// against `A + delta` instead, to the factor's own accuracy whatever its
    /// size. The pivots it is compared
    /// with are those of the equilibrated matrix (entries of order one), so
    /// `abs_floor` is relative to it: about `sqrt(eps)` (1e-8) lifts only
    /// pivots that vanish to working precision, a larger floor also lifts
    /// genuine small pivots (the charge block of a saddle system has them at
    /// 1e-8 to 1e-6) and the factor becomes one of a perturbed matrix.
    /// [`NumericReport::min_pivot`](crate::diagnostics::NumericReport::min_pivot)
    /// shows how close the pivots came.
    PerturbToEps { abs_floor: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FactorPath {
    Ldlt,
    Lu,
}

/// Settings of the sparse LDL^T and LU factorizations. Defaults give an
/// **exact** complete factorization that fails on rank deficiency; relaxing
/// [`pivoting`](Self::pivoting) turns it into a robust preconditioner. The
/// analysis groups
/// ([`ordering`](Self::ordering), [`amalgamation`](Self::amalgamation)) are
/// read when analyzing, the rest when factoring and solving.
#[derive(Debug, Clone)]
pub struct SolverSettings {
    /// Pivot selection and the near-zero pivot policy.
    pub pivoting: PivotSettings,
    /// Equilibration: `A_hat = D A D` on the LDL^T path, the two-sided
    /// `A_hat = D_r A D_c` on the LU path, which reads
    /// [`OnePassInfNorm`](ScalingStrategy::OnePassInfNorm) (the default, one
    /// step), [`InfNorm`](ScalingStrategy::InfNorm) (iterated until every row
    /// and column maximum is one) and [`Identity`](ScalingStrategy::Identity)
    /// (none); the symmetric strategies are ignored there, and under the LU's
    /// row matching the matching's own scaling is the equilibration.
    pub scaling: ScalingStrategy,
    /// The row matching of the LU path.
    pub matching: MatchingSettings,
    /// The fill-reducing ordering. Analyze-time.
    pub ordering: OrderingSettings,
    /// How columns merge into supernodes. Analyze-time.
    pub amalgamation: AmalgamationSettings,
    /// Blocking and scheduling of the dense kernels. They change the
    /// rounding at most, never the answer beyond it.
    pub kernels: KernelSettings,
    /// Scheduling of the triangular solves.
    pub solve: SolveSettings,
    /// Caller-owned cancellation flag for the numeric factorization. The solver
    /// only ever *reads* it, at supernode and dense-panel boundaries; on the
    /// first observation of `true` the factorization stops and returns
    /// [`RslabError::Interrupted`](crate::RslabError::Interrupted). Re-arming
    /// after an interrupt is the caller's `store(false)`. Default `None`.
    pub interrupt: Option<Arc<AtomicBool>>,
}

/// Pivot selection.
#[derive(Debug, Clone, PartialEq)]
pub struct PivotSettings {
    /// Threshold partial pivoting of the LU path, `u in [0, 1]`: the diagonal
    /// stays the pivot unless it falls below `u * |colmax|`, the largest
    /// entry of its column in the front (its off-block rows included); then
    /// the largest fully-summed entry pivots. `1` is full partial pivoting,
    /// `0` keeps the diagonal unless it is exactly zero. Default `0.1`. The
    /// LDL^T path pivots by Bunch-Kaufman and ignores it.
    pub threshold: f64,
    /// Delayed pivoting of the LU path: where no fully-summed row of a
    /// column passes the threshold over its whole column (the stable pivot
    /// lies in a row of an ancestor), the column and a row are passed to the
    /// parent front, which pivots them with its own; the analysis then runs
    /// the row matching on every column (MC64, the pairing that keeps the
    /// delays few), whatever [`MatchingSettings`] says. The memory plan
    /// reserves the growth the delays may cause; a factorization whose
    /// delays would need more is redone without them, with a warning.
    /// Default `false`: every pivot stays in its front, and one that fails
    /// the threshold over its column counts as
    /// [`forced`](crate::NumericReport::forced). The LDL^T path ignores it.
    pub delayed: bool,
    /// What a pivot that is still too small does. Default
    /// [`Fail`](ZeroPivotAction::Fail).
    pub on_zero_pivot: ZeroPivotAction,
}

impl Default for PivotSettings {
    fn default() -> Self {
        Self {
            threshold: LU_PIVOT_THRESHOLD,
            delayed: false,
            on_zero_pivot: ZeroPivotAction::Fail,
        }
    }
}

/// Maximum-product row matching (MC64) before the LU analysis: rows are
/// permuted so the matched, largest-product entries form the diagonal and
/// both sides are scaled to make them unit magnitude, which keeps the
/// block-restricted pivoting stable (on the ibmpg1 power grid the residual
/// improves from 4e-5 to roundoff). With a usable diagonal the permutation
/// costs fill and pivot quality, so it is applied only where needed.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchingSettings {
    /// Allow the matching. Default `true`; `false` never matches.
    pub enabled: bool,
    /// A diagonal entry counts as missing below this fraction of its
    /// column's largest magnitude; the matching runs when any is missing.
    /// Default `1e-10`.
    pub negligible_diagonal: f64,
}

impl Default for MatchingSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            negligible_diagonal: MATCHING_NEGLIGIBLE_DIAGONAL,
        }
    }
}

/// The fill-reducing ordering.
#[derive(Debug, Clone)]
pub struct OrderingSettings {
    /// The method. Default [`Auto`](OrderingMethod::Auto), the race of
    /// [`race`](Self::race) on exact fill.
    pub method: OrderingMethod,
    /// An ordering to use instead of computing one (`perm[k]` the column that
    /// becomes column `k`). For a sequence of nearby patterns the previous
    /// analysis's [`LuSymbolic::permutation`](crate::LuSymbolic::permutation)
    /// keeps its fill quality at the cost of the elimination tree and column
    /// counts alone. With the LU row matching the ordering is one of the
    /// row-matched matrix, so it carries over only where the matching does.
    pub permutation: Option<Arc<[usize]>>,
    /// Order the graph of indistinguishable-vertex groups only when the
    /// groups shrink it to at most this share of its vertices. Default
    /// `0.95`.
    pub compress_max_ratio: f64,
    /// The ordering race of [`OrderingMethod::Auto`].
    pub race: RaceSettings,
    /// Nested dissection.
    pub nd: MetisOptions,
    /// Approximate minimum degree.
    pub amd: AmdOptions,
    /// Approximate minimum fill.
    pub amf: AmfOptions,
}

impl Default for OrderingSettings {
    fn default() -> Self {
        Self {
            method: OrderingMethod::Auto,
            permutation: None,
            compress_max_ratio: COMPRESS_MAX_RATIO,
            race: RaceSettings::default(),
            nd: MetisOptions::default(),
            amd: AmdOptions::default(),
            amf: AmfOptions::default(),
        }
    }
}

/// The ordering race: the cheap candidates always run, nested dissection
/// joins where the predicted factorization can pay for it, and the smallest
/// exact factor wins, candidate order breaking ties.
#[derive(Debug, Clone, PartialEq)]
pub struct RaceSettings {
    /// The cheap candidates, run concurrently. Default AMD, AMF, RCM;
    /// nested dissection and `Auto` are not allowed here.
    pub candidates: Vec<OrderingMethod>,
    /// Nested dissection joins only above this many unknowns. Default
    /// `10_000`.
    pub nd_min_n: usize,
    /// ... and only when the best cheap candidate predicts at least this
    /// factor time, in flops per worker or on the longest elimination chain.
    /// Default `1.25e9`.
    pub nd_min_work: u64,
    /// Workers the time prediction assumes. Default `4`.
    pub assumed_workers: usize,
    /// Keep the best of several dissection seeds on heavy factorizations.
    /// Buys up to a few percent of fill (15 percent on 3D meshes) for more
    /// dissections, which pays over many refactorizations of one analysis.
    /// Default `false`.
    pub ensemble: bool,
    /// Seeds of the ensemble, `nd.seed` upwards. Default `3`.
    pub ensemble_size: usize,
    /// The ensemble runs from this predicted flop count (sum of squared
    /// column counts). Default `5e10`.
    pub ensemble_min_flops: u64,
}

impl Default for RaceSettings {
    fn default() -> Self {
        Self {
            candidates: vec![
                OrderingMethod::Amd,
                OrderingMethod::Amf,
                OrderingMethod::Rcm,
            ],
            nd_min_n: RACE_ND_MIN_N,
            nd_min_work: RACE_ND_MIN_WORK,
            assumed_workers: RACE_ASSUMED_WORKERS,
            ensemble: false,
            ensemble_size: RACE_ENSEMBLE_SIZE,
            ensemble_min_flops: RACE_ENSEMBLE_MIN_FLOPS,
        }
    }
}

/// How columns merge into supernodes.
#[derive(Debug, Clone, PartialEq)]
pub struct AmalgamationSettings {
    /// Supernodes narrower than this merge into their parent when the parent
    /// is narrower too. Default `16`; `1` turns the size rule off.
    pub nemin: usize,
    /// Relaxed amalgamation: merge beyond the size rule while the merged
    /// supernode stays within `max_width` columns and adds at most
    /// `max_extra_rows` rows of explicit zeros. Wider fronts run their
    /// updates at a higher GEMM rank for a little fill; on grid classes the
    /// padded zeros cost more than that buys, so it is off by default.
    pub relax: Option<RelaxAmalgamation>,
    /// Relaxed amalgamation applies from this many unknowns. Default `1024`.
    pub relax_min_n: usize,
    /// How merges reach non-adjacent children. Default
    /// [`Auto`](AmalgamationStrategy::Auto).
    pub strategy: AmalgamationStrategy,
    /// `Auto` treats a tree as path-like, and does not renumber, when fewer
    /// than this share of its internal nodes have several children. Default
    /// `0.05`.
    pub path_like_fraction: f64,
    /// Merges into a root supernode stop at `root_cap_fraction * n` columns,
    /// at most `root_cap_max`, from `root_cap_min_n` unknowns: a wide
    /// top-level Schur complement (interior-point KKT systems) otherwise
    /// grows one dense root block. Defaults `1024`, `0.05`, `2048`.
    pub root_cap_min_n: usize,
    /// See [`root_cap_min_n`](Self::root_cap_min_n).
    pub root_cap_fraction: f64,
    /// See [`root_cap_min_n`](Self::root_cap_min_n).
    pub root_cap_max: usize,
}

impl Default for AmalgamationSettings {
    fn default() -> Self {
        Self {
            nemin: NEMIN,
            relax: None,
            relax_min_n: RELAX_MIN_N,
            strategy: AmalgamationStrategy::Auto,
            path_like_fraction: PATH_LIKE_FRACTION,
            root_cap_min_n: ROOT_CAP_MIN_N,
            root_cap_fraction: ROOT_CAP_FRACTION,
            root_cap_max: ROOT_CAP_MAX,
        }
    }
}

/// Blocking and scheduling of the dense kernels, in flops of the update
/// they gate unless noted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelSettings {
    /// Bunch-Kaufman panel width. Changes the pivot search window (a
    /// different, equally valid factor). Default `64`, at least 8.
    pub panel_nb: usize,
    /// Below this an update runs as a scalar loop instead of a SIMD GEMM.
    /// Default `4096`.
    pub scalar_gate: usize,
    /// From this an update GEMM takes the parallel path (its kernel and
    /// blocking, which fix the rounding of complex products), on as many
    /// threads as its work is worth there, one included
    /// ([`crate::parallel`]). Default `1e6`.
    pub par_gemm: usize,
    /// From this a panel's trailing update takes the parallel path, on as
    /// many threads as it is worth. Default `8e6`.
    pub par_cdiv: usize,
    /// From this the work of one supernode takes the forking path: its
    /// updates (cmod flops) in column slabs and its panel factorization
    /// (cdiv work `nrow * ncol^2`) in parallel sections, each on as many
    /// threads as it is worth. A small node that forks pays the join-steal
    /// latency: its waiting thread steals other work, often a whole sibling
    /// subtree, and the node's chain stalls (74 ms of cmod at 0.03 Gflop
    /// measured on a 1046x170 node). The path fixes the rounding, so this
    /// is a structural gate, never one of time. Default `1e8`.
    pub fork_min_flops: usize,
    /// Column tile of the lower-triangular Schur GEMM. Default `256`.
    pub schur_tile: usize,
    /// Columns per sub-block of the deferred trailing sweep in the
    /// Bunch-Kaufman panel (the rank of its GEMMs). Default `16`.
    pub trailing_block: usize,
    /// A complex product runs as real products on split planes when its
    /// flops `m n k` are at least this many times its plane copies
    /// `m k + k n + m n`; thin products lose on the copies. Default `64`.
    pub complex_split_min_ratio: usize,
    /// Tile edge of that split, which bounds its scratch. Default `256`.
    pub complex_split_tile: usize,
    /// Use the SIMD GEMM for the LDL^T Schur update (vs the scalar loop).
    /// Default `true`.
    pub use_gemm_schur: bool,
    /// Nodes with at least this many columns factor in panels of at least
    /// [`wide_panel_nb`](Self::wide_panel_nb) columns, on both paths: the
    /// deferred Schur GEMM's inner dimension is the panel width, too thin
    /// at the default width to reach peak on root-class panels. Changes the
    /// pivot window of those nodes. Default `512`.
    pub wide_panel_min_ncol: usize,
    /// The least panel width of those wide nodes. Default `128`.
    pub wide_panel_nb: usize,
    /// Panel width of the LU path's panel factorization (the LDL^T path's
    /// is [`panel_nb`](Self::panel_nb)). Changes the pivot window. Default
    /// `32`, at least 1.
    pub lu_panel_nb: usize,
    /// Rows per task of the parallel `U12` triangular solve in the LU
    /// panel factorization. Default `256`.
    pub trsm_rows: usize,
}

impl KernelSettings {
    pub(crate) fn panel_width(&self, base: usize, ncol: usize) -> usize {
        if ncol >= self.wide_panel_min_ncol {
            base.max(self.wide_panel_nb)
        } else {
            base
        }
    }

    pub(crate) fn cdiv_par(&self, nrow: usize, ncol: usize) -> usize {
        if nrow * ncol * ncol >= self.fork_min_flops {
            self.par_cdiv
        } else {
            usize::MAX
        }
    }
}

impl Default for KernelSettings {
    fn default() -> Self {
        Self {
            panel_nb: PANEL_NB,
            scalar_gate: SCALAR_GATE,
            par_gemm: PAR_GEMM_MIN_FLOPS,
            par_cdiv: PAR_CDIV_MIN_FLOPS,
            fork_min_flops: FORK_MIN_FLOPS,
            schur_tile: SCHUR_TILE,
            trailing_block: TRAILING_BLOCK,
            complex_split_min_ratio: COMPLEX_SPLIT_MIN_RATIO,
            complex_split_tile: COMPLEX_SPLIT_TILE,
            use_gemm_schur: true,
            wide_panel_min_ncol: WIDE_PANEL_MIN_NCOL,
            wide_panel_nb: WIDE_PANEL_NB,
            lu_panel_nb: LU_PANEL_NB,
            trsm_rows: TRSM_ROWS,
        }
    }
}

/// Scheduling of the supernodal triangular solves. The result does not
/// depend on the thread count; these change at most the rounding. The nodes'
/// products run as GEMMs, in row chunks on the pool where their work is
/// worth it there ([`crate::parallel`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SolveSettings {
    /// Independent leaf subtrees the tree is cut into for the parallel
    /// sweeps. Default
    /// [`SOLVE_LEAF_SUBTREES`](crate::constants::SOLVE_LEAF_SUBTREES).
    pub leaf_subtrees: usize,
    /// A fixed gate in place of the time gate: the work of a triangular
    /// sweep from which it runs on the thread pool, in the factor's panel
    /// entries times the right-hand sides, up to four (not the fmadds of
    /// [`KluSettings::par_min_work`](crate::KluSettings::par_min_work)).
    /// Default `None`: a sweep runs the way the sweeps of its work were
    /// measured fastest, on the pool or on the calling thread
    /// ([`crate::parallel`]), starting on the pool from
    /// [`SOLVE_PAR_MIN_ENTRY_RHS`](crate::constants::SOLVE_PAR_MIN_ENTRY_RHS)
    /// before either is measured. The same bits either way.
    pub par_min_work: Option<usize>,
    /// Work of a row chunk of an ancestor's products on the pool, in panel
    /// entries times right-hand sides. Default
    /// [`SOLVE_GEMM_TASK`](crate::constants::SOLVE_GEMM_TASK). The same bits
    /// for any value.
    pub gemm_task: usize,
}

impl Default for SolveSettings {
    fn default() -> Self {
        Self {
            leaf_subtrees: SOLVE_LEAF_SUBTREES,
            par_min_work: None,
            gemm_task: SOLVE_GEMM_TASK,
        }
    }
}

impl Default for SolverSettings {
    fn default() -> Self {
        Self {
            pivoting: PivotSettings::default(),
            scaling: ScalingStrategy::OnePassInfNorm,
            matching: MatchingSettings::default(),
            ordering: OrderingSettings::default(),
            amalgamation: AmalgamationSettings::default(),
            kernels: KernelSettings::default(),
            solve: SolveSettings::default(),
            interrupt: None,
        }
    }
}

impl SolverSettings {
    /// Exact, complete factorization (the default): fail on a singular pivot.
    pub fn exact() -> Self {
        Self::default()
    }

    /// Robust never-fail preconditioner: static pivoting lifts any pivot below
    /// `abs_floor` (typically `eps_rel * ||A||`) to it, so the factorization
    /// always succeeds.
    pub fn preconditioner(abs_floor: f64) -> Self {
        Self::default().with_zero_pivot(ZeroPivotAction::PerturbToEps { abs_floor })
    }

    /// Set the near-zero pivot policy.
    pub fn with_zero_pivot(mut self, action: ZeroPivotAction) -> Self {
        self.pivoting.on_zero_pivot = action;
        self
    }

    /// Set the LU pivot threshold `u`, clamped to `[0, 1]` (see
    /// [`PivotSettings::threshold`]).
    pub fn with_pivot_threshold(mut self, u: f64) -> Self {
        self.pivoting.threshold = u.clamp(0.0, 1.0);
        self
    }

    /// Turn the LU path's delayed pivoting on or off (see
    /// [`PivotSettings::delayed`]).
    pub fn with_delayed_pivots(mut self, on: bool) -> Self {
        self.pivoting.delayed = on;
        self
    }

    /// Set the ordering method. Analyze-time.
    pub fn with_ordering(mut self, method: OrderingMethod) -> Self {
        self.ordering.method = method;
        self
    }

    /// Analyze with this ordering instead of computing one (see
    /// [`OrderingSettings::permutation`]).
    pub fn with_permutation(mut self, perm: Arc<[usize]>) -> Self {
        self.ordering.permutation = Some(perm);
        self
    }

    /// Run the nested-dissection seed ensemble (see
    /// [`RaceSettings::ensemble`]).
    pub fn with_nd_ensemble(mut self, on: bool) -> Self {
        self.ordering.race.ensemble = on;
        self
    }

    /// Set the amalgamation `nemin`. Analyze-time.
    pub fn with_nemin(mut self, nemin: usize) -> Self {
        self.amalgamation.nemin = nemin;
        self
    }

    /// Set the relaxed amalgamation (`None` for none). Analyze-time.
    pub fn with_relax(mut self, relax: Option<RelaxAmalgamation>) -> Self {
        self.amalgamation.relax = relax;
        self
    }

    /// Set the symmetric equilibration of the LDL^T path.
    pub fn with_scaling(mut self, scaling: ScalingStrategy) -> Self {
        self.scaling = scaling;
        self
    }

    /// Allow or forbid the LU row matching (see [`MatchingSettings`]).
    pub fn with_matching(mut self, on: bool) -> Self {
        self.matching.enabled = on;
        self
    }

    /// Arm the numeric factorization with a caller-owned cancellation flag
    /// (see [`interrupt`](Self::interrupt)).
    pub fn with_interrupt(mut self, flag: Arc<AtomicBool>) -> Self {
        self.interrupt = Some(flag);
        self
    }

    pub(crate) fn kernel(&self) -> crate::numeric::gemm_tuning::KernelTuning<'_> {
        crate::numeric::gemm_tuning::KernelTuning {
            k: KernelSettings {
                panel_nb: self.kernels.panel_nb.max(PANEL_NB_MIN),
                lu_panel_nb: self.kernels.lu_panel_nb.max(1),
                trsm_rows: self.kernels.trsm_rows.max(1),
                ..self.kernels
            },
            pivot_threshold: self.pivoting.threshold.clamp(0.0, 1.0),
            interrupt: self.interrupt.as_deref(),
            workers: crate::parallel::threads(),
        }
    }

    pub(crate) fn ignored_on(&self, path: FactorPath) -> Vec<String> {
        let d = SolverSettings::default();
        let mut out = Vec::new();
        match path {
            FactorPath::Ldlt => {
                if self.pivoting.threshold != d.pivoting.threshold {
                    out.push(format!(
                        "pivoting.threshold = {} is ignored by the LDL^T path (Bunch-Kaufman \
                         pivots the fully-summed block)",
                        self.pivoting.threshold
                    ));
                }
                if self.pivoting.delayed {
                    out.push(
                        "pivoting.delayed is ignored by the LDL^T path (Bunch-Kaufman pivots \
                         within the fully-summed block)"
                            .to_string(),
                    );
                }
                if self.matching != d.matching {
                    out.push("matching is ignored by the LDL^T path (an LU setting)".to_string());
                }
                if self.kernels.lu_panel_nb != d.kernels.lu_panel_nb {
                    out.push(format!(
                        "kernels.lu_panel_nb = {} is ignored by the LDL^T path (an LU kernel knob)",
                        self.kernels.lu_panel_nb
                    ));
                }
                if self.kernels.trsm_rows != d.kernels.trsm_rows {
                    out.push(format!(
                        "kernels.trsm_rows = {} is ignored by the LDL^T path (an LU kernel knob)",
                        self.kernels.trsm_rows
                    ));
                }
            }
            FactorPath::Lu => {
                if matches!(
                    self.scaling,
                    ScalingStrategy::Mc64Symmetric | ScalingStrategy::External(_)
                ) {
                    out.push(format!(
                        "scaling = {:?} is ignored by the LU path (a symmetric scaling; the LU \
                         equilibrates rows and columns one-pass, iterated or not at all)",
                        self.scaling
                    ));
                }
                if self.kernels.panel_nb != d.kernels.panel_nb {
                    out.push(format!(
                        "kernels.panel_nb = {} is ignored by the LU path (an LDL^T kernel knob)",
                        self.kernels.panel_nb
                    ));
                }
                if self.kernels.use_gemm_schur != d.kernels.use_gemm_schur {
                    out.push(
                        "kernels.use_gemm_schur is ignored by the LU path (an LDL^T kernel knob)"
                            .to_string(),
                    );
                }
            }
        }
        out
    }
}
