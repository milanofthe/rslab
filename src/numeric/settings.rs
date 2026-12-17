//! The settings of every analysis and factorization: the decisions of a
//! caller ([`Settings`]), and the tuned values of the analysis, the kernels
//! and the solves ([`Tuning`]), which hold the values of
//! [`constants`](crate::constants) and are set by tests and benchmarks only.
//!
//! ```
//! use rslab::{OrderingMethod, Settings};
//! let s = Settings::default()
//!     .with_ordering(OrderingMethod::Amd)
//!     .with_pivot_threshold(0.5);
//! ```

use crate::constants::*;
use crate::scaling::ScalingStrategy;
use crate::symbolic::{AmalgamationStrategy, OrderingMethod, RelaxAmalgamation};
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// Action to take when a near-zero pivot is encountered during factorization.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum ZeroPivotAction {
    /// Accept the tiny pivot at face value (zero the column, count as a zero in
    /// the inertia signature, flag for iterative refinement). The perturbation
    /// magnitude is unbounded - use only when downstream code tolerates sign
    /// loss in the perturbed positions and re-checks inertia.
    ForceAccept,
    /// Return [`RslabError::NumericallyRankDeficient`](crate::RslabError::NumericallyRankDeficient).
    #[default]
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
    Klu,
    Ldlt,
    Lu,
}

/// The settings of the KLU, LU and LDL^T paths and of the automatic route
/// between them. An option that means the same on two paths is one field;
/// a path reports in its diagnostics' warnings an option that it ignores.
/// The analysis reads [`ordering`](Self::ordering) and
/// [`matching`](Self::matching), the factorization the rest.
#[derive(Debug, Clone)]
pub struct Settings {
    /// The fill-reducing ordering.
    pub ordering: Ordering,
    /// Pivot selection and the near-zero pivot policy.
    pub pivoting: Pivoting,
    /// The equilibration. `None` takes the one of the path that factors:
    /// [`RowMax`](ScalingStrategy::RowMax) on KLU,
    /// [`OnePassInfNorm`](ScalingStrategy::OnePassInfNorm) on LU and LDL^T.
    /// KLU implements `RowMax` and `Identity`; the LU path the two-sided
    /// `A_hat = D_r A D_c` of `OnePassInfNorm`, `InfNorm` (iterated until
    /// every row and column maximum is one) and `Identity`, and under its row
    /// matching the matching's own scaling; the LDL^T path the symmetric
    /// `A_hat = D A D` of every strategy but `RowMax`.
    pub scaling: Option<ScalingStrategy>,
    /// Allow the maximum-product row matching (MC64). On KLU its matched,
    /// largest-product entries are the transversal of the block triangular
    /// form, so the diagonal preference rarely has to leave the diagonal; on
    /// the ibmpg1 power grid the structural transversal leaves 14k of 45k
    /// columns to off-diagonal pivots and the fill at seven times the
    /// symbolic estimate. On LU it permutes and scales the rows where a
    /// diagonal entry is negligible, which keeps the block-restricted
    /// pivoting stable (on ibmpg1 the residual improves from 4e-5 to
    /// roundoff). Value dependent; a refactorization keeps the matching.
    /// Default `true`.
    pub matching: bool,
    /// The tolerance of the value-symmetry test with which the automatic
    /// route takes LDL^T on a structurally symmetric supernodal pattern:
    /// `|a_ij - a_ji| <= tol * max|a|`. Default `0`, exact symmetry; above
    /// it LDL^T factors the lower triangle of a matrix symmetric only within
    /// `tol`.
    pub symmetry_tol: f64,
    /// Caller-owned cancellation flag of the numeric phase. The solver only
    /// ever *reads* it, at supernode, panel and block boundaries and inside
    /// the pipelined KLU refactor at column boundaries; on the first
    /// observation of `true` the factorization stops and returns
    /// [`RslabError::Interrupted`](crate::RslabError::Interrupted). The flag
    /// of a factorization is carried into its factors, so a later
    /// refactorization observes it too. Re-arming after an interrupt is the
    /// caller's `store(false)`. Default `None`.
    pub interrupt: Option<Arc<AtomicBool>>,
    /// Run factorizations, refactorizations, and solves strictly on the calling
    /// thread without entering `rspool`. Use this when calling rslab inside
    /// your own parallel section. Default `false`.
    pub serial: bool,
    #[doc(hidden)]
    pub tuning: Tuning,
}

/// The fill-reducing ordering.
#[derive(Debug, Clone, Default)]
pub struct Ordering {
    /// The method of the supernodal paths. Default
    /// [`Auto`](OrderingMethod::Auto), a race of the orderings on exact
    /// fill. KLU orders each block of its block triangular form by AMD (see
    /// [`contest`](Self::contest)).
    pub method: OrderingMethod,
    /// An ordering to use instead of computing one (`perm[k]` the column that
    /// becomes column `k`). For a sequence of nearby patterns the previous
    /// analysis's [`LuSymbolic::permutation`](crate::LuSymbolic::permutation)
    /// keeps its fill quality at the cost of the elimination tree and column
    /// counts alone. With the LU row matching the ordering is one of the
    /// row-matched matrix, so it carries over only where the matching does.
    pub permutation: Option<Arc<[usize]>>,
    /// Keep the best of several nested-dissection seeds on heavy
    /// factorizations under [`Auto`](OrderingMethod::Auto). Buys up to a few
    /// percent of fill (15 percent on 3D meshes) for more dissections, which
    /// pays over many refactorizations of one analysis. Default `false`.
    pub ensemble: bool,
    /// On the KLU path, order every block whose AMD order has fill with AMF
    /// as well, and keep per block the order that the first numerical
    /// factorization shows its refactorization to read with fewer memory
    /// accesses. Buys a faster refactorization and solve on the matrices
    /// where AMF wins for a second ordering in the analysis and a second
    /// factorization of these blocks in the first numerical factorization,
    /// which pays over many refactorizations of one analysis. Default
    /// `false`.
    pub contest: bool,
}

/// Pivot selection.
/// Pivot selection.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Pivoting {
    /// Threshold partial pivoting of KLU and of the LU path, `u in [0, 1]`:
    /// the diagonal stays the pivot unless it falls below `u * |colmax|`,
    /// the largest entry of its column (on LU within the front, its
    /// off-block rows included); then the largest eligible entry pivots. `1`
    /// is full partial pivoting, `0` keeps the diagonal unless it is exactly
    /// zero. `None` takes the threshold of the path that factors:
    /// [`KLU_PIVOT_THRESHOLD`](crate::constants::KLU_PIVOT_THRESHOLD) on KLU,
    /// [`LU_PIVOT_THRESHOLD`](crate::constants::LU_PIVOT_THRESHOLD) on LU. The
    /// LDL^T path pivots by Bunch-Kaufman and ignores it.
    pub threshold: Option<f64>,
    /// Delayed pivoting of the LU path: where no fully-summed row of a
    /// column passes the threshold over its whole column (the stable pivot
    /// lies in a row of an ancestor), the column and a row are passed to the
    /// parent front, which pivots them with its own; the analysis then runs
    /// the row matching on every column (MC64, the pairing that keeps the
    /// delays few), whatever [`matching`](Settings::matching) says. The
    /// memory plan reserves the growth the delays may cause; a factorization
    /// whose delays would need more is redone without them, with a warning.
    /// Default `false`: every pivot stays in its front, and one that fails
    /// the threshold over its column counts as
    /// [`forced`](crate::NumericReport::forced). Read by the LU path alone.
    pub delayed: bool,
    /// What a pivot that is still too small does on the supernodal paths.
    /// Default [`Fail`](ZeroPivotAction::Fail).
    pub on_zero_pivot: ZeroPivotAction,
}

/// The ordering race: the cheap candidates always run, nested dissection
/// joins where the predicted factorization can pay for it, and the smallest
/// exact factor wins, candidate order breaking ties.
#[derive(Debug, Clone, PartialEq)]
pub struct Race {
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
    /// The ensemble runs from this predicted flop count (sum of squared
    /// column counts). Default `5e10`.
    pub ensemble_min_flops: u64,
}

impl Default for Race {
    fn default() -> Self {
        Self {
            candidates: vec![
                OrderingMethod::Amd,
                OrderingMethod::Amf,
                OrderingMethod::Rcm,
            ],
            nd_min_n: RACE_ND_MIN_N,
            nd_min_work: RACE_ND_MIN_WORK,
            ensemble_min_flops: RACE_ENSEMBLE_MIN_FLOPS,
        }
    }
}

/// How columns merge into supernodes.
#[derive(Debug, Clone, PartialEq)]
pub struct Amalgamation {
    /// Supernodes narrower than this merge into their parent when the parent
    /// is narrower too. Default `16`; `1` turns the size rule off.
    pub nemin: usize,
    /// Relaxed amalgamation: merge beyond the size rule while the merged
    /// supernode stays within `max_width` columns and adds at most
    /// `max_extra_rows` rows of explicit zeros. Wider fronts run their
    /// updates at a higher GEMM rank for a little fill; on grid classes the
    /// padded zeros cost more than that buys, so it is off by default.
    pub relax: Option<RelaxAmalgamation>,
    /// How merges reach non-adjacent children. Default
    /// [`Auto`](AmalgamationStrategy::Auto).
    pub strategy: AmalgamationStrategy,
}

impl Default for Amalgamation {
    fn default() -> Self {
        Self {
            nemin: NEMIN,
            relax: None,
            strategy: AmalgamationStrategy::Auto,
        }
    }
}

/// Blocking and scheduling of the dense kernels, in flops of the update
/// they gate unless noted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kernels {
    /// Bunch-Kaufman panel width. Changes the pivot search window (a
    /// different, equally valid factor). Default `64`, at least 8.
    pub panel_nb: usize,
    /// Below this an update runs as a scalar loop instead of a SIMD GEMM.
    /// Default `4096`.
    pub scalar_gate: usize,
    /// From this an update GEMM takes the parallel path (its kernel and
    /// blocking, which fix the rounding of complex products), on as many
    /// threads as its work is worth there, one included
    /// ([`rspool`]). Default `1e6`.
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
}

impl Default for Kernels {
    fn default() -> Self {
        Self {
            panel_nb: PANEL_NB,
            scalar_gate: SCALAR_GATE,
            par_gemm: PAR_GEMM_MIN_FLOPS,
            par_cdiv: PAR_CDIV_MIN_FLOPS,
            fork_min_flops: FORK_MIN_FLOPS,
        }
    }
}

/// Scheduling of the supernodal triangular solves. The result does not
/// depend on the thread count; these change at most the rounding. The nodes'
/// products run as GEMMs, in row chunks on the pool where their work is
/// worth it there ([`rspool`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sweeps {
    /// Independent leaf subtrees the tree is cut into for the parallel
    /// sweeps. Default
    /// [`SOLVE_LEAF_SUBTREES`](crate::constants::SOLVE_LEAF_SUBTREES).
    pub leaf_subtrees: usize,
    /// Work of a row chunk of an ancestor's products on the pool, in panel
    /// entries times right-hand sides. Default
    /// [`SOLVE_GEMM_TASK`](crate::constants::SOLVE_GEMM_TASK). The same bits
    /// for any value.
    pub gemm_task: usize,
}

impl Default for Sweeps {
    fn default() -> Self {
        Self {
            leaf_subtrees: SOLVE_LEAF_SUBTREES,
            gemm_task: SOLVE_GEMM_TASK,
        }
    }
}

/// The tuned values of the analysis, the kernels and the solves, by
/// default those of [`constants`](crate::constants). They change the time
/// and the rounding, never the answer beyond it; tests and benchmarks set
/// them to reach a path on a small input or to measure a value.
#[derive(Debug, Clone)]
pub struct Tuning {
    /// The ordering race of [`OrderingMethod::Auto`].
    pub race: Race,
    /// How columns merge into supernodes.
    pub amalgamation: Amalgamation,
    /// Blocking and scheduling of the dense kernels.
    pub kernels: Kernels,
    /// Scheduling of the supernodal triangular solves.
    pub solve: Sweeps,
    /// A diagonal entry counts as missing below this fraction of its
    /// column's largest magnitude; the LU row matching runs when any is
    /// missing.
    pub negligible_diagonal: f64,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            race: Race::default(),
            amalgamation: Amalgamation::default(),
            kernels: Kernels::default(),
            solve: Sweeps::default(),
            negligible_diagonal: MATCHING_NEGLIGIBLE_DIAGONAL,
        }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            ordering: Ordering::default(),
            pivoting: Pivoting::default(),
            scaling: None,
            matching: true,
            symmetry_tol: AUTO_SYMMETRY_TOL,
            interrupt: None,
            serial: false,
            tuning: Tuning::default(),
        }
    }
}

impl Settings {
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

    /// Set the pivot threshold `u`, clamped to `[0, 1]` (see
    /// [`Pivoting::threshold`]).
    pub fn with_pivot_threshold(mut self, u: f64) -> Self {
        self.pivoting.threshold = Some(u.clamp(0.0, 1.0));
        self
    }

    /// Turn the LU path's delayed pivoting on or off (see
    /// [`Pivoting::delayed`]).
    pub fn with_delayed_pivots(mut self, on: bool) -> Self {
        self.pivoting.delayed = on;
        self
    }

    /// Set the ordering method.
    pub fn with_ordering(mut self, method: OrderingMethod) -> Self {
        self.ordering.method = method;
        self
    }

    /// Analyze with this ordering instead of computing one (see
    /// [`Ordering::permutation`]).
    pub fn with_permutation(mut self, perm: Arc<[usize]>) -> Self {
        self.ordering.permutation = Some(perm);
        self
    }

    /// Run the nested-dissection seed ensemble (see [`Ordering::ensemble`]).
    pub fn with_nd_ensemble(mut self, on: bool) -> Self {
        self.ordering.ensemble = on;
        self
    }

    /// Keep AMD or AMF per block on the KLU path (see
    /// [`Ordering::contest`]).
    pub fn with_klu_contest(mut self, on: bool) -> Self {
        self.ordering.contest = on;
        self
    }

    /// Set the equilibration (see [`scaling`](Self::scaling)).
    pub fn with_scaling(mut self, scaling: ScalingStrategy) -> Self {
        self.scaling = Some(scaling);
        self
    }

    /// Allow or forbid the row matching (see [`matching`](Self::matching)).
    pub fn with_matching(mut self, on: bool) -> Self {
        self.matching = on;
        self
    }

    /// Set the tolerance of the automatic route's value-symmetry test (see
    /// [`symmetry_tol`](Self::symmetry_tol)).
    pub fn with_symmetry_tol(mut self, tol: f64) -> Self {
        self.symmetry_tol = tol;
        self
    }

    /// Arm the numeric factorization with a caller-owned cancellation flag
    /// (see [`interrupt`](Self::interrupt)).
    pub fn with_interrupt(mut self, flag: Arc<AtomicBool>) -> Self {
        self.interrupt = Some(flag);
        self
    }

    /// Run strictly on the calling thread without entering `rspool` (see
    /// [`serial`](Self::serial)).
    pub fn with_serial(mut self, on: bool) -> Self {
        self.serial = on;
        self
    }

    #[doc(hidden)]
    pub fn tuned(mut self, tune: impl FnOnce(&mut Tuning)) -> Self {
        tune(&mut self.tuning);
        self
    }

    pub(crate) fn interrupted(&self) -> Result<(), crate::RslabError> {
        crate::numeric::klu::interrupt_check(self.interrupt.as_deref())
    }

    pub(crate) fn threshold(&self, path: FactorPath) -> f64 {
        let default = match path {
            FactorPath::Klu => KLU_PIVOT_THRESHOLD,
            FactorPath::Ldlt | FactorPath::Lu => LU_PIVOT_THRESHOLD,
        };
        self.pivoting.threshold.unwrap_or(default).clamp(0.0, 1.0)
    }

    pub(crate) fn equilibration(&self, path: FactorPath) -> ScalingStrategy {
        use ScalingStrategy::*;
        match (path, &self.scaling) {
            (FactorPath::Klu, Some(Identity)) => Identity,
            (FactorPath::Klu, _) => RowMax,
            (FactorPath::Lu, Some(s @ (InfNorm | Identity))) => s.clone(),
            (FactorPath::Ldlt, Some(s)) if *s != RowMax => s.clone(),
            (FactorPath::Ldlt | FactorPath::Lu, _) => OnePassInfNorm,
        }
    }

    pub(crate) fn row_scaled(&self) -> bool {
        self.equilibration(FactorPath::Klu) == ScalingStrategy::RowMax
    }

    pub(crate) fn kernel(&self) -> crate::numeric::gemm_tuning::KernelTuning<'_> {
        let k = &self.tuning.kernels;
        crate::numeric::gemm_tuning::KernelTuning {
            k: Kernels {
                panel_nb: k.panel_nb.max(PANEL_NB_MIN),
                ..*k
            },
            pivot_threshold: self.threshold(FactorPath::Lu),
            interrupt: self.interrupt.as_deref(),
            workers: if self.serial { 1 } else { rspool::threads() },
        }
    }

    pub(crate) fn ignored_on(&self, path: FactorPath) -> Vec<String> {
        let mut out = Vec::new();
        let mut ignored = |what: String, why: &str| out.push(format!("{what} is ignored by {why}"));
        if let Some(s) = self
            .scaling
            .as_ref()
            .filter(|s| **s != self.equilibration(path))
        {
            ignored(
                format!("scaling = {s:?}"),
                match path {
                    FactorPath::Klu => "KLU (row maxima or none)",
                    FactorPath::Lu => {
                        "the LU path (it equilibrates rows and columns one-pass, iterated or \
                         not at all)"
                    }
                    FactorPath::Ldlt => "the LDL^T path (a one-sided scaling)",
                },
            );
        }
        match path {
            FactorPath::Ldlt => {
                if let Some(u) = self.pivoting.threshold {
                    ignored(
                        format!("pivoting.threshold = {u}"),
                        "the LDL^T path (Bunch-Kaufman pivots the fully-summed block)",
                    );
                }
                if !self.matching {
                    ignored("matching = false".to_string(), "the LDL^T path");
                }
                if self.pivoting.delayed {
                    ignored(
                        "pivoting.delayed".to_string(),
                        "the LDL^T path (Bunch-Kaufman pivots within the fully-summed block)",
                    );
                }
            }
            FactorPath::Klu => {
                if self.pivoting.delayed {
                    ignored(
                        "pivoting.delayed".to_string(),
                        "KLU (no fronts to delay to)",
                    );
                }
                if self.pivoting.on_zero_pivot != ZeroPivotAction::Fail {
                    ignored(
                        format!("pivoting.on_zero_pivot = {:?}", self.pivoting.on_zero_pivot),
                        "KLU",
                    );
                }
                if self.ordering.method != OrderingMethod::Auto
                    || self.ordering.permutation.is_some()
                {
                    ignored("the ordering".to_string(), "KLU (AMD or AMF on each block)");
                }
            }
            FactorPath::Lu => {}
        }
        out
    }
}
