//! The automatic path: one fixed pattern, many value sets, each factored by
//! the path its work calls for, in place.
//!
//! [`AutoSymbolic`] holds a [`CscLayout`] and its analysis, shared by every
//! [`AutoSolver`] over it (one per solve loop or sweep worker). The analysis
//! routes the pattern by the work KLU's analysis predicts for it: a pattern
//! whose flops per factor entry stay below
//! [`AUTO_SUPERNODAL_FLOPS_PER_ENTRY`](crate::constants::AUTO_SUPERNODAL_FLOPS_PER_ENTRY) is sparse work and goes to
//! [`KluSolver`], whose numeric-only refactor replays the frozen pivots; a
//! pattern above it (large fronts, as in a power grid or a mesh) goes to the
//! supernodal paths, whose blocked kernels turn that work into dense
//! products, as does a pattern whose settings ask for a near-zero pivot
//! policy other than failing, which KLU does not implement:
//!
//! * [`LdltSolver`] when the pattern is structurally symmetric and the
//!   values of the factorization at hand are symmetric (checked per
//!   factorization, `O(nnz)`), at half the work of an LU;
//! * [`LuSolver`] otherwise, and whenever the LDL^T factorization fails.
//!
//! Every factorization after a path's first refactors into that path's
//! factor in place, and a value set equal to the last factored one keeps its
//! factor without any numeric work. The solves are those of the three
//! solvers ([`solve_into`](AutoSolver::solve_into) in lent work allocates
//! nothing), and an [`AutoSolver`] is a [`Factorization`](crate::Factorization)
//! and a [`Preconditioner`](crate::Preconditioner) like them.

use std::sync::{Arc, OnceLock};

use crate::error::RslabError;
use crate::numeric::direct::{SolveCore, SolveWork};
use crate::numeric::klu::{KluOrdering, KluSolver, KluSymbolic};
use crate::numeric::ldlt::{LdltSolver, LdltSymbolic};
use crate::numeric::lu::{LuSolver, LuSymbolic};
use crate::numeric::settings::Settings;
use crate::numeric::supernodal::analysis::run_serial;
use crate::pencil::Pencil;
use crate::scalar::Scalar;
use crate::sparse::csc::CscMatrix;
use crate::sparse::general::GeneralCsc;
use crate::sparse::layout::CscLayout;

/// The path a factorization of the automatic path took.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AutoBackend {
    /// Unblocked or fixed-size dense LU with partial pivoting on small or dense
    /// patterns.
    Dense,
    Klu,
    Ldlt,
    Lu,
}

struct LdltCandidate {
    tpair: Vec<usize>,
    lower_from: Vec<usize>,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    sym: LdltSymbolic,
}

impl LdltCandidate {
    fn build<T: Scalar>(
        layout: &CscLayout,
        values: &[T],
        opts: &Settings,
        amd: &[usize],
    ) -> Result<Option<Self>, RslabError> {
        let Some(tpair) = layout.transpose_slots() else {
            return Ok(None);
        };
        let (n, cp, ri) = (layout.n(), layout.col_ptr(), layout.row_idx());
        let mut col_ptr = Vec::with_capacity(n + 1);
        col_ptr.push(0);
        let (mut row_idx, mut lower_from) = (Vec::new(), Vec::new());
        for c in 0..n {
            for (k, &r) in (cp[c]..cp[c + 1]).zip(&ri[cp[c]..cp[c + 1]]) {
                if r >= c {
                    row_idx.push(r);
                    lower_from.push(k);
                }
            }
            col_ptr.push(row_idx.len());
        }
        let lower = CscMatrix {
            n,
            col_ptr: col_ptr.clone(),
            row_idx: row_idx.clone(),
            values: lower_from.iter().map(|&k| values[k]).collect(),
        };
        let sym = match LdltSymbolic::analyze_from(&lower, opts, Some(amd)) {
            Ok(sym) => sym,
            Err(RslabError::Interrupted) => return Err(RslabError::Interrupted),
            Err(_) => return Ok(None),
        };
        Ok(Some(Self {
            tpair,
            lower_from,
            col_ptr,
            row_idx,
            sym,
        }))
    }

    fn equals_transpose<T: Scalar>(&self, vals: &[T], tol: f64) -> bool {
        if tol == 0.0 {
            return (vals.iter().zip(&self.tpair)).all(|(&v, &t)| v == vals[t]);
        }
        let bound = tol * vals.iter().fold(0.0f64, |m, v| m.max(v.magnitude()));
        (vals.iter().zip(&self.tpair)).all(|(&v, &t)| (v - vals[t]).magnitude() <= bound)
    }

    fn lower<T: Scalar>(&self, vals: &[T], lower: &mut Option<CscMatrix<T>>) {
        let m = lower.get_or_insert_with(|| CscMatrix {
            n: self.col_ptr.len() - 1,
            col_ptr: self.col_ptr.clone(),
            row_idx: self.row_idx.clone(),
            values: vec![T::zero(); self.row_idx.len()],
        });
        for (v, &k) in m.values.iter_mut().zip(&self.lower_from) {
            *v = vals[k];
        }
    }

    fn heap_bytes(&self) -> u64 {
        use crate::memory::vec_bytes;
        vec_bytes(&self.tpair)
            + vec_bytes(&self.lower_from)
            + vec_bytes(&self.col_ptr)
            + vec_bytes(&self.row_idx)
            + self.sym.heap_bytes()
    }
}

struct DenseRoute {
    slots: Vec<usize>,
    full: bool,
}

impl DenseRoute {
    fn build(layout: &CscLayout) -> Self {
        let (n, cp, ri) = (layout.n(), layout.col_ptr(), layout.row_idx());
        let mut slots = Vec::with_capacity(ri.len());
        for j in 0..n {
            for &r in &ri[cp[j]..cp[j + 1]] {
                slots.push(j * n + r);
            }
        }
        let full = slots.len() == n * n && slots.iter().enumerate().all(|(k, &s)| k == s);
        Self { slots, full }
    }

    fn heap_bytes(&self) -> u64 {
        crate::memory::vec_bytes(&self.slots)
    }
}

enum Route {
    Dense(DenseRoute),
    Klu(Box<KluSymbolic>),
    Supernodal {
        ldlt: Option<Box<LdltCandidate>>,
        /// Made when a value set first needs it (eagerly by
        /// [`AutoSymbolic::analyze`]).
        lu: OnceLock<Box<LuSymbolic>>,
        /// The routing KLU analysis' ordering (minimum degree within its
        /// blocks): the minimum-degree candidate of the supernodal analyses'
        /// ordering race, which therefore does not order the pattern so
        /// again.
        amd: Vec<usize>,
    },
}

/// A fixed pattern ([`CscLayout`]) with the analysis of the path its work
/// selected, shared by every [`AutoSolver`] over it.
///
/// The analysis reads values (KLU's and LU's row matchings), so it is made
/// on a value set: [`analyze`](Self::analyze) takes a reference one, and a
/// pattern from [`new`](Self::new) is analyzed on the values of its first
/// factorization. Concurrent solvers over one pattern should share an
/// analyzed one, so the result does not depend on which factors first.
pub struct AutoSymbolic {
    layout: CscLayout,
    route: OnceLock<Route>,
}

impl AutoSymbolic {
    /// The pattern of `layout`, analyzed at its first factorization. Fails
    /// with [`RslabError::StructurallySingular`] if no value set can make it
    /// regular.
    pub fn new(layout: CscLayout) -> Result<Self, RslabError> {
        if layout.structural_rank() < layout.n() {
            return Err(RslabError::StructurallySingular);
        }
        Ok(Self {
            layout,
            route: OnceLock::new(),
        })
    }

    /// The pattern of `layout`, analyzed now on `values` (one per slot):
    /// every factorization is then independent of the order solvers factor
    /// in.
    pub fn analyze<T: Scalar>(
        layout: CscLayout,
        values: &[T],
        settings: &Settings,
    ) -> Result<Self, RslabError> {
        let sym = Self::new(layout)?;
        let a = sym.layout.matrix(values.to_vec());
        let route = sym.route(&a, settings, true)?;
        let _ = sym.route.set(route);
        Ok(sym)
    }

    pub fn layout(&self) -> &CscLayout {
        &self.layout
    }

    /// The matrix dimension.
    pub fn n(&self) -> usize {
        self.layout.n()
    }

    /// Whether the pattern routed to the dense LU path; `None` before its
    /// analysis.
    pub fn is_dense(&self) -> Option<bool> {
        self.route.get().map(|r| matches!(r, Route::Dense(_)))
    }

    /// Whether the pattern routed to the supernodal paths; `None` before its
    /// analysis.
    pub fn is_supernodal(&self) -> Option<bool> {
        self.route
            .get()
            .map(|r| matches!(r, Route::Supernodal { .. }))
    }

    /// Heap bytes the layout and the analyses made so far hold.
    pub fn heap_bytes(&self) -> u64 {
        self.layout.heap_bytes()
            + match self.route.get() {
                None => 0,
                Some(Route::Dense(d)) => d.heap_bytes(),
                Some(Route::Klu(k)) => k.heap_bytes(),
                Some(Route::Supernodal { ldlt, lu, amd }) => {
                    ldlt.as_ref().map_or(0, |c| c.heap_bytes())
                        + lu.get().map_or(0, |s| s.heap_bytes())
                        + crate::memory::vec_bytes(amd)
                }
            }
    }

    /// The heap a solver over this pattern needs (see
    /// [`MemoryPlan`](crate::MemoryPlan)), for `nrhs` right-hand sides per
    /// solve; `None` before the analysis. On the supernodal paths a solver
    /// keeps the LDL^T and the LU factor side by side once value sets of both
    /// kinds came, so their resident footprints add (the LU's where it is
    /// analyzed), and the factorization peak accounts for factoring one path
    /// while the other path's resident factor and scratch remain allocated.
    pub fn memory_plan<T: Scalar>(
        &self,
        settings: &Settings,
        nrhs: usize,
    ) -> Option<crate::MemoryPlan> {
        run_serial(settings.serial, || match self.route.get()? {
            Route::Dense(_) => {
                let n = self.layout.n() as u64;
                let factor_bytes = n * n * std::mem::size_of::<T>() as u64
                    + n * std::mem::size_of::<usize>() as u64;
                Some(crate::MemoryPlan {
                    threads: 1,
                    nrhs,
                    analysis_bytes: self.heap_bytes(),
                    analysis_growth_bytes: 0,
                    factor_bytes,
                    factor_peak_bytes: factor_bytes,
                    solve_bytes: 0,
                    kept_bytes: 0,
                })
            }
            Route::Klu(k) => {
                let mut plan = k.memory_plan::<T>(settings, nrhs);
                plan.analysis_bytes = self.heap_bytes();
                Some(plan)
            }
            Route::Supernodal { ldlt, lu, .. } => {
                let opts = settings;
                let lower_bytes = ldlt.as_ref().map_or(0, |c| {
                    (c.col_ptr.len() + c.row_idx.len()) * std::mem::size_of::<usize>()
                        + c.row_idx.len() * std::mem::size_of::<T>()
                }) as u64;
                let a = ldlt.as_ref().map(|c| {
                    let mut p = c.sym.memory_plan::<T>(opts, nrhs);
                    p.factor_bytes += lower_bytes;
                    p.factor_peak_bytes += lower_bytes;
                    p
                });
                let b = lu.get().map(|s| s.memory_plan::<T>(opts, nrhs));
                match (a, b) {
                    (Some(a), Some(b)) => {
                        let a_held = a.analysis_growth_bytes + a.factor_bytes + a.kept_bytes;
                        let b_held = b.analysis_growth_bytes + b.factor_bytes + b.kept_bytes;
                        Some(crate::MemoryPlan {
                            threads: a.threads.max(b.threads),
                            nrhs,
                            analysis_bytes: self.heap_bytes(),
                            analysis_growth_bytes: a.analysis_growth_bytes
                                + b.analysis_growth_bytes,
                            factor_bytes: a.factor_bytes + b.factor_bytes,
                            factor_peak_bytes: (a.factor_peak_bytes + b_held)
                                .max(b.factor_peak_bytes + a_held),
                            solve_bytes: a.solve_bytes.max(b.solve_bytes),
                            kept_bytes: a.kept_bytes + b.kept_bytes,
                        })
                    }
                    (Some(mut p), None) | (None, Some(mut p)) => {
                        p.analysis_bytes = self.heap_bytes();
                        Some(p)
                    }
                    (None, None) => None,
                }
            }
        })
    }

    /// A solver over this pattern, for one solve loop or one sweep worker.
    pub fn factorizer<T: Scalar>(&self) -> AutoSolver<'_, T> {
        AutoSolver::over(Analysis::Borrowed(self))
    }

    fn route<T: Scalar>(
        &self,
        a: &GeneralCsc<T>,
        settings: &Settings,
        eager: bool,
    ) -> Result<Route, RslabError> {
        run_serial(settings.serial, || {
            let n = a.n;
            let exact_pivots = settings.pivoting.on_zero_pivot == crate::ZeroPivotAction::Fail;
            let n2 = (n as f64) * (n as f64);
            if exact_pivots
                && (n <= crate::constants::AUTO_DENSE_ALWAYS_MAX_N
                    || (n <= crate::constants::AUTO_DENSE_MAX_N
                        && a.nnz() as f64 >= crate::constants::AUTO_DENSE_MIN_DENSITY * n2))
            {
                rsprobe::trace!("auto: n={n} nnz={} -> dense", a.nnz());
                return Ok(Route::Dense(DenseRoute::build(&self.layout)));
            }
            let ordering = KluOrdering::amd(a, settings)?;
            let predicted = ordering.estimate();
            if exact_pivots
                && n <= crate::constants::AUTO_DENSE_MAX_N
                && predicted.factor_nnz as f64 >= crate::constants::AUTO_DENSE_FILL_FRACTION * n2
            {
                rsprobe::trace!(
                    "auto: n={n} nnz={} pred_nnz={} -> dense",
                    a.nnz(),
                    predicted.factor_nnz
                );
                return Ok(Route::Dense(DenseRoute::build(&self.layout)));
            }
            let per_entry = predicted.flops as f64 / predicted.factor_nnz.max(1) as f64;
            let supernodal = per_entry >= crate::constants::AUTO_SUPERNODAL_FLOPS_PER_ENTRY
                || settings.pivoting.on_zero_pivot != crate::ZeroPivotAction::Fail;
            rsprobe::trace!(
                "auto: n={} nnz={} flops/entry={per_entry:.1} -> {}",
                a.n,
                a.nnz(),
                if supernodal { "supernodal" } else { "klu" }
            );
            if !supernodal {
                let klu = KluSymbolic::from_ordering(a, ordering.contest(a, settings)?);
                return Ok(Route::Klu(Box::new(klu)));
            }
            let amd = ordering.into_col_perm();
            let opts = settings;
            let lu = OnceLock::new();
            if eager {
                let _ = lu.set(Box::new(LuSymbolic::analyze_from(a, opts, Some(&amd))?));
            }
            Ok(Route::Supernodal {
                ldlt: LdltCandidate::build(&self.layout, &a.values, opts, &amd)?.map(Box::new),
                lu,
                amd,
            })
        })
    }
}

#[derive(Clone)]
enum Analysis<'s> {
    Borrowed(&'s AutoSymbolic),
    Held(Arc<AutoSymbolic>),
}

impl Analysis<'_> {
    fn get(&self) -> &AutoSymbolic {
        match self {
            Analysis::Borrowed(s) => s,
            Analysis::Held(s) => s,
        }
    }
}

fn in_place<S>(
    slot: &mut Option<S>,
    refactor: impl FnOnce(&mut S) -> Result<(), RslabError>,
    factor: impl FnOnce() -> Result<S, RslabError>,
) -> Result<(), RslabError> {
    match slot {
        Some(s) => refactor(s),
        None => {
            *slot = Some(factor()?);
            Ok(())
        }
    }
}

#[derive(Clone)]
struct DenseFactor<T> {
    n: usize,
    packed: Vec<T>,
    pivots: Vec<usize>,
}

impl<T: Scalar> DenseFactor<T> {
    fn new(n: usize) -> Self {
        Self {
            n,
            packed: vec![T::zero(); n * n],
            pivots: vec![0; n],
        }
    }

    fn heap_bytes(&self) -> u64 {
        crate::memory::vec_bytes(&self.packed) + crate::memory::vec_bytes(&self.pivots)
    }

    fn diagnostics(&self, nnz_a: usize) -> crate::Diagnostics {
        let n = self.n;
        let factor_nnz = (n * n) as u64;
        let mut d = crate::Diagnostics {
            threads: 1,
            n,
            nnz_a: nnz_a as u64,
            factor_nnz,
            factor_bytes: self.heap_bytes(),
            decisions: crate::Decisions {
                method: "Dense".to_string(),
                scaling: "Identity".to_string(),
                ..Default::default()
            },
            ..Default::default()
        };
        d.numeric.min_pivot = (n > 0).then(|| {
            (0..n)
                .map(|k| self.packed[k * n + k].magnitude())
                .fold(f64::MAX, f64::min)
        });
        d
    }
}

enum ActiveFactor<'a, T> {
    Dense(&'a DenseFactor<T>),
    Klu(&'a KluSolver<T>),
    Ldlt(&'a LdltSolver<T>),
    Lu(&'a LuSolver<T>),
}

fn no_factor_err() -> RslabError {
    RslabError::InvalidInput("auto: no successful factorization to solve with".to_string())
}

/// A factorization on the automatic path: the values to factor (one per
/// slot of the layout), each path's factor, kept while another path serves
/// a value set so that its next factorization is again in place, and the
/// path the last successful factorization took.
///
/// [`AutoSymbolic::factorizer`] makes one over a shared analysis for a
/// solve loop ([`assemble`](Self::assemble) or
/// [`values_mut`](Self::values_mut), then [`refactor`](Self::refactor);
/// or a member of a [`Pencil`] with [`factor_member`](Self::factor_member));
/// [`AutoSolver::factor`] analyzes and factors one matrix, like the
/// one-shot forms of the other solvers. The solves are theirs: `solve`,
/// `solve_many`, `solve_transpose`, the `_into` forms in lent
/// [`SolveWork`], and the refined ones.
#[derive(Clone)]
pub struct AutoSolver<'s, T> {
    sym: Analysis<'s>,
    csc: GeneralCsc<T>,
    lower: Option<CscMatrix<T>>,
    dense: Option<DenseFactor<T>>,
    klu: Option<KluSolver<T>>,
    ldlt: Option<LdltSolver<T>>,
    lu: Option<LuSolver<T>>,
    active: Option<AutoBackend>,
    prev: Vec<T>,
    member: Option<(u64, u64, T)>,
    member_extra: Vec<T>,
    solves: crate::diagnostics::SolveCounter,
    works: crate::numeric::direct::WorkPool<T>,
    pinned: bool,
    own: Option<KluSolver<T>>,
}

impl<T: Scalar> AutoSolver<'static, T> {
    /// A solver holding a share of `sym`, so it outlives any borrow (the
    /// [`factorizer`](AutoSymbolic::factorizer) of a held analysis).
    pub fn new(sym: Arc<AutoSymbolic>) -> Self {
        AutoSolver::over(Analysis::Held(sym))
    }

    /// Analyze and factor `a` on the path its work selects, the solver holding
    /// its analysis: the one-shot form.
    pub fn factor(a: &GeneralCsc<T>, settings: &Settings) -> Result<Self, RslabError> {
        let sym = AutoSymbolic::new(CscLayout::of(a)?)?;
        let mut s = AutoSolver::new(Arc::new(sym));
        s.values_mut().copy_from_slice(&a.values);
        s.refactor(settings)?;
        Ok(s)
    }
}

impl<'s, T: Scalar> AutoSolver<'s, T> {
    fn over(sym: Analysis<'s>) -> Self {
        let layout = sym.get().layout();
        let csc = layout.matrix(vec![T::zero(); layout.nnz()]);
        Self {
            sym,
            csc,
            lower: None,
            dense: None,
            klu: None,
            ldlt: None,
            lu: None,
            active: None,
            prev: Vec::new(),
            member: None,
            member_extra: Vec::new(),
            solves: Default::default(),
            works: Default::default(),
            pinned: false,
            own: None,
        }
    }

    /// The factorization this solver holds as the origin of independent
    /// points (the frequencies of a sweep): a copy that factors every value
    /// set from it. The fork replays the origin's pivot order; where a pivot
    /// vanishes it factors that value set afresh without adopting the new
    /// order. So what a fork makes of a value set depends on the value set
    /// and the origin alone, never on what the fork factored before: forks
    /// of one origin factor the points in any grouping, on any threads, to
    /// the same bits. A fork of an origin without a factor factors every
    /// value set afresh. (The supernodal paths factor every value set as a
    /// fresh factorization would, a fork or not.)
    pub fn fork(&self) -> Self {
        let mut f = self.clone();
        f.pinned = true;
        if f.own.take().is_some() {
            f.active = None;
            f.prev.clear();
            f.member = None;
        }
        f
    }

    fn active_factor(&self) -> Option<ActiveFactor<'_, T>> {
        match self.active? {
            AutoBackend::Dense => self.dense.as_ref().map(ActiveFactor::Dense),
            AutoBackend::Klu => self
                .own
                .as_ref()
                .or(self.klu.as_ref())
                .map(ActiveFactor::Klu),
            AutoBackend::Ldlt => self.ldlt.as_ref().map(ActiveFactor::Ldlt),
            AutoBackend::Lu => self.lu.as_ref().map(ActiveFactor::Lu),
        }
    }

    /// The values the next [`refactor`](Self::refactor) factors, one per
    /// slot of the layout.
    pub fn values_mut(&mut self) -> &mut [T] {
        self.member = None;
        &mut self.csc.values
    }

    /// The matrix the next (or the last) factorization factors.
    pub fn matrix(&self) -> &GeneralCsc<T> {
        &self.csc
    }

    /// Load the entry values `entries` (the layout's entry order,
    /// duplicates summed), see [`CscLayout::scatter`].
    pub fn assemble(&mut self, entries: &[T]) {
        self.member = None;
        let layout = self.sym.get().layout();
        layout.scatter(entries, &mut self.csc.values);
    }

    /// Factor member `(alpha, extra)` of `pencil` (whose layout this
    /// analysis is over, see [`Pencil::fill`]) in place, as
    /// [`refactor`](Self::refactor) does. The factor is kept, with no fill
    /// and no comparison of values, when the pencil, its generation (see
    /// [`Pencil::update`]), `alpha` and `extra` equal those of the last
    /// successful factorization. `Ok(true)`: numeric work ran. After an
    /// error no factor is held.
    pub fn factor_member(
        &mut self,
        pencil: &Pencil,
        alpha: T,
        extra: &[T],
        settings: &Settings,
    ) -> Result<bool, RslabError> {
        let (id, generation) = pencil.key();
        if self.active.is_some()
            && self.member == Some((id, generation, alpha))
            && self.member_extra == extra
        {
            return Ok(false);
        }
        if pencil.layout().nnz() != self.csc.values.len() || extra.len() != pencil.extras() {
            return Err(RslabError::DimensionMismatch {
                expected: self.csc.values.len(),
                got: pencil.layout().nnz(),
            });
        }
        pencil.fill(alpha, extra, &mut self.csc.values);
        self.factor_now(settings)?;
        self.member = Some((id, generation, alpha));
        self.member_extra.clear();
        self.member_extra.extend_from_slice(extra);
        Ok(true)
    }

    /// The path of the last successful factorization; `None` without one.
    pub fn backend(&self) -> Option<AutoBackend> {
        self.active
    }

    /// Copy `values` (one per CSC slot of the layout) and factor in place.
    pub fn refactor_values(
        &mut self,
        values: &[T],
        settings: &Settings,
    ) -> Result<AutoBackend, RslabError> {
        let expected = self.csc.values.len();
        if values.len() != expected {
            return Err(RslabError::DimensionMismatch {
                expected,
                got: values.len(),
            });
        }
        self.values_mut().copy_from_slice(values);
        self.refactor(settings)
    }

    /// Factor the loaded values, in place of the last factor of the path
    /// they take. A value set equal to the last factored one keeps its
    /// factor; after an error no factor is held.
    pub fn refactor(&mut self, settings: &Settings) -> Result<AutoBackend, RslabError> {
        if let Some(b) = self.active {
            // https://github.com/milanofthe/rslab/issues/290
            if self.prev == self.csc.values {
                return Ok(b);
            }
        }
        let b = self.factor_now(settings)?;
        self.prev.extend_from_slice(&self.csc.values);
        Ok(b)
    }

    fn factor_now(&mut self, settings: &Settings) -> Result<AutoBackend, RslabError> {
        self.active = None;
        self.prev.clear();
        self.member = None;
        let b = self.factor_values(settings)?;
        self.active = Some(b);
        Ok(b)
    }

    fn factor_values(&mut self, settings: &Settings) -> Result<AutoBackend, RslabError> {
        run_serial(settings.serial, || {
            let sym = self.sym.get();
            let route = match sym.route.get() {
                Some(r) => r,
                None => {
                    let r = sym.route(&self.csc, settings, false)?;
                    sym.route.get_or_init(|| r)
                }
            };
            let csc = &self.csc;
            match route {
                Route::Dense(d) => {
                    settings.interrupted()?;
                    let df = self.dense.get_or_insert_with(|| DenseFactor::new(csc.n));
                    if d.full {
                        df.packed.copy_from_slice(&csc.values);
                    } else {
                        df.packed.fill(T::zero());
                        for (&v, &slot) in csc.values.iter().zip(&d.slots) {
                            df.packed[slot] = v;
                        }
                    }
                    crate::dense::lu::factor_cm_raw(df.n, &mut df.packed, &mut df.pivots)?;
                    Ok(AutoBackend::Dense)
                }
                Route::Klu(ks) => {
                    settings.interrupted()?;
                    if let Some(s) = &mut self.klu {
                        match s.refactor_values(&csc.values) {
                            Ok(()) => {
                                self.own = None;
                                return Ok(AutoBackend::Klu);
                            }
                            Err(RslabError::Interrupted) => return Err(RslabError::Interrupted),
                            Err(_) => {}
                        }
                    }
                    if self.pinned {
                        self.own = None;
                        self.own = Some(ks.factor(csc, settings)?);
                        return Ok(AutoBackend::Klu);
                    }
                    self.klu = None;
                    self.klu = Some(ks.factor(csc, settings)?);
                    Ok(AutoBackend::Klu)
                }
                Route::Supernodal { ldlt, lu, amd } => {
                    let opts = settings;
                    if let Some(cand) = ldlt {
                        if cand.equals_transpose(&csc.values, settings.symmetry_tol) {
                            cand.lower(&csc.values, &mut self.lower);
                            if let Some(lower) = &self.lower {
                                match in_place(
                                    &mut self.ldlt,
                                    |s| cand.sym.refactor(lower, opts, s),
                                    || cand.sym.factor(lower, opts),
                                ) {
                                    Ok(()) => return Ok(AutoBackend::Ldlt),
                                    Err(RslabError::Interrupted) => {
                                        return Err(RslabError::Interrupted);
                                    }
                                    Err(_) => {}
                                }
                            }
                        }
                    }
                    let ls = match lu.get() {
                        Some(s) => s,
                        None => {
                            let s = LuSymbolic::analyze_from(csc, opts, Some(amd))?;
                            lu.get_or_init(|| Box::new(s))
                        }
                    };
                    in_place(
                        &mut self.lu,
                        |s| ls.refactor(csc, opts, s),
                        || ls.factor(csc, opts),
                    )?;
                    Ok(AutoBackend::Lu)
                }
            }
        })
    }

    /// The matrix dimension.
    pub fn n(&self) -> usize {
        self.csc.n
    }

    /// Stored entries of the active factor; `0` without one.
    pub fn factor_nnz(&self) -> usize {
        match self.active_factor() {
            Some(ActiveFactor::Dense(df)) => df.n * df.n,
            Some(ActiveFactor::Klu(s)) => s.factor_nnz(),
            Some(ActiveFactor::Ldlt(s)) => s.factor_nnz(),
            Some(ActiveFactor::Lu(s)) => s.factor_nnz(),
            None => 0,
        }
    }

    /// The active factor's [`Diagnostics`](crate::Diagnostics) with this
    /// solver's solve accounts; empty without a factor.
    pub fn diagnostics(&self) -> crate::Diagnostics {
        let mut d = match self.active_factor() {
            Some(ActiveFactor::Dense(df)) => df.diagnostics(self.csc.values.len()),
            Some(ActiveFactor::Klu(s)) => s.diagnostics(),
            Some(ActiveFactor::Ldlt(s)) => s.diagnostics(),
            Some(ActiveFactor::Lu(s)) => s.diagnostics(),
            None => crate::Diagnostics::default(),
        };
        d.solves = self.solves.snapshot();
        d
    }

    /// Heap bytes this solver holds: its values, every factor it keeps, and
    /// an analysis no other holds.
    pub fn heap_bytes(&self) -> u64 {
        use crate::memory::vec_bytes;
        let own = match &self.sym {
            Analysis::Held(s) if Arc::strong_count(s) == 1 => s.heap_bytes(),
            _ => 0,
        };
        own + vec_bytes(&self.csc.col_ptr)
            + vec_bytes(&self.csc.row_idx)
            + vec_bytes(&self.csc.values)
            + vec_bytes(&self.prev)
            + vec_bytes(&self.member_extra)
            + self.lower.as_ref().map_or(0, |m| {
                vec_bytes(&m.col_ptr) + vec_bytes(&m.row_idx) + vec_bytes(&m.values)
            })
            + self.dense.as_ref().map_or(0, DenseFactor::heap_bytes)
            + self.klu.as_ref().map_or(0, |s| s.heap_bytes())
            + self.own.as_ref().map_or(0, |s| s.heap_bytes())
            + self.ldlt.as_ref().map_or(0, |s| s.heap_bytes())
            + self.lu.as_ref().map_or(0, |s| s.heap_bytes())
    }
}

impl<T: Scalar> SolveCore<T> for AutoSolver<'_, T> {
    const NAME: &'static str = "auto";

    fn dim(&self) -> usize {
        self.csc.n
    }

    fn solve_raw_into(
        &self,
        b: &[T],
        nrhs: usize,
        transpose: bool,
        x: &mut [T],
        work: &mut SolveWork<T>,
    ) -> Result<(), RslabError> {
        match self.active_factor() {
            Some(ActiveFactor::Dense(df)) => {
                x.copy_from_slice(b);
                crate::dense::lu::solve_cm_raw(df.n, &df.packed, &df.pivots, x, nrhs, transpose);
                Ok(())
            }
            Some(ActiveFactor::Klu(s)) => s.solve_raw_into(b, nrhs, transpose, x, work),
            Some(ActiveFactor::Ldlt(s)) => s.solve_raw_into(b, nrhs, transpose, x, work),
            Some(ActiveFactor::Lu(s)) => s.solve_raw_into(b, nrhs, transpose, x, work),
            None => Err(no_factor_err()),
        }
    }

    fn counter(&self) -> &crate::diagnostics::SolveCounter {
        &self.solves
    }
    fn works(&self) -> &crate::numeric::direct::WorkPool<T> {
        &self.works
    }

    fn perturbations(&self) -> &[crate::PivotFloor<T>] {
        match self.active_factor() {
            Some(ActiveFactor::Dense(_)) => &[],
            Some(ActiveFactor::Klu(s)) => s.perturbations(),
            Some(ActiveFactor::Ldlt(s)) => s.perturbations(),
            Some(ActiveFactor::Lu(s)) => s.perturbations(),
            None => &[],
        }
    }

    fn log_det_raw(&self) -> Result<crate::numeric::direct::LogDet<T>, RslabError> {
        match self.active_factor() {
            Some(ActiveFactor::Dense(df)) => {
                Ok(crate::dense::lu::log_det_cm(df.n, &df.packed, &df.pivots))
            }
            Some(ActiveFactor::Klu(s)) => s.log_det_raw(),
            Some(ActiveFactor::Ldlt(s)) => s.log_det_raw(),
            Some(ActiveFactor::Lu(s)) => s.log_det_raw(),
            None => Err(no_factor_err()),
        }
    }
}

crate::numeric::direct::direct_solver!(AutoSolver<'s>);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_constants::{solve_backward_error, U64, UC64};
    use crate::test_grid::grid;
    use crate::test_residual::backward_error;
    use num_complex::Complex;

    fn layout(n: usize, rows: &[usize], cols: &[usize]) -> AutoSymbolic {
        AutoSymbolic::new(CscLayout::new(n, rows, cols).unwrap()).unwrap()
    }

    fn close(x: &[f64], want: &[f64]) -> bool {
        x.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-12)
    }

    fn bits(x: &[f64]) -> Vec<u64> {
        x.iter().map(|v| v.to_bits()).collect()
    }

    fn laplacian(rows: &[usize], cols: &[usize]) -> Vec<f64> {
        rows.iter()
            .zip(cols)
            .map(|(&r, &c)| if r == c { 4.0 } else { -1.0 })
            .collect()
    }

    fn row_sums<T: Scalar>(n: usize, rows: &[usize], vals: &[T]) -> Vec<T> {
        let mut b = vec![T::zero(); n];
        for (&r, &v) in rows.iter().zip(vals) {
            b[r] = b[r] + v;
        }
        b
    }

    #[test]
    fn small_assembly_solves_singular_memo_and_forks() {
        let s = Settings::default();

        let sym = layout(2, &[0, 0, 0, 1], &[0, 0, 1, 1]);
        let mut f = sym.factorizer::<f64>();
        f.assemble(&[1.5, 0.5, 1.0, 3.0]);
        assert_eq!(f.refactor(&s).unwrap(), AutoBackend::Dense);
        assert!(close(&f.solve(&[5.0, 6.0]).unwrap(), &[1.5, 2.0]));
        assert!(close(&f.solve_transpose(&[2.0, 7.0]).unwrap(), &[1.0, 2.0]));
        let (mut x, mut w) = ([0.0; 4], SolveWork::new());
        f.solve_many_into(&[5.0, 6.0, 2.0, 3.0], 2, &mut x, &mut w)
            .unwrap();
        assert!(close(&x, &[1.5, 2.0, 0.5, 1.0]));
        assert!(f.diagnostics().solves.rhs == 4 && f.heap_bytes() > 0 && f.factor_nnz() >= 3);

        let sym2 = layout(2, &[0, 0, 1, 1], &[0, 1, 0, 1]);
        let mut g = sym2.factorizer::<f64>();
        g.assemble(&[2.0, 1.0, 0.0, 3.0]);
        assert_eq!(g.refactor(&s).unwrap(), AutoBackend::Dense);
        assert!(close(&g.solve(&[5.0, 6.0]).unwrap(), &[1.5, 2.0]));
        g.assemble(&[1.0, 2.0, 2.0, 4.0]);
        assert!(g.refactor(&s).is_err() && g.backend().is_none() && g.solve(&[1.0, 1.0]).is_err());
        g.assemble(&[1.0, 2.0, 2.0, 5.0]);
        g.refactor(&s).unwrap();
        assert!(matches!(
            AutoSymbolic::new(CscLayout::new(2, &[0, 1], &[0, 0]).unwrap()),
            Err(RslabError::StructurallySingular)
        ));

        let kn = 24;
        let (mut krows, mut kcols) = (Vec::new(), Vec::new());
        for i in 0..kn {
            krows.push(i);
            kcols.push(i);
            if i + 1 < kn {
                krows.extend([i, i + 1]);
                kcols.extend([i + 1, i]);
            }
        }
        let ksym = layout(kn, &krows, &kcols);
        let mut kvals = laplacian(&krows, &kcols);
        let kb: Vec<f64> = (0..kn).map(|i| 1.0 + i as f64).collect();
        let mut origin = ksym.factorizer::<f64>();
        origin.assemble(&kvals);
        assert_eq!(origin.refactor(&s).unwrap(), AutoBackend::Klu);
        let mut a = origin.fork();
        let mut zero_diag = kvals.clone();
        zero_diag[0] = 0.0;
        a.assemble(&zero_diag);
        assert_eq!(a.refactor(&s).unwrap(), AutoBackend::Klu);
        assert!(a.own.is_some());
        kvals[0] = 2.0;
        a.assemble(&kvals);
        a.refactor(&s).unwrap();
        let mut fresh = origin.fork();
        fresh.assemble(&kvals);
        fresh.refactor(&s).unwrap();
        assert_eq!(
            bits(&a.solve(&kb).unwrap()),
            bits(&fresh.solve(&kb).unwrap())
        );

        let mut failed = ksym.factorizer::<f64>();
        failed.assemble(&vec![0.0; krows.len()]);
        assert!(failed.refactor(&s).is_err());
        let mut p2 = laplacian(&krows, &kcols);
        p2[0] = 1e-5;
        let (mut fa, mut fb, mut own) = (failed.fork(), failed.fork(), ksym.factorizer::<f64>());
        fa.assemble(&laplacian(&krows, &kcols));
        fa.refactor(&s).unwrap();
        for solver in [&mut fa, &mut fb, &mut own] {
            solver.assemble(&p2);
            solver.refactor(&s).unwrap();
        }
        let xo = bits(&own.solve(&kb).unwrap());
        assert_eq!(
            (bits(&fa.solve(&kb).unwrap()), bits(&fb.solve(&kb).unwrap())),
            (xo.clone(), xo)
        );

        let flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let si = Settings::default().with_interrupt(flag.clone());
        let u_sym = layout(2, &[0, 1], &[0, 1]);
        let mut u = u_sym.factorizer::<f64>();
        u.assemble(&[2.0, 4.0]);
        assert_eq!(u.refactor(&si).unwrap(), AutoBackend::Dense);
        flag.store(true, std::sync::atomic::Ordering::Relaxed);
        u.assemble(&[2.0, 4.0]);
        assert_eq!(u.refactor(&si).unwrap(), AutoBackend::Dense);
        assert!(close(&u.solve(&[2.0, 4.0]).unwrap(), &[1.0, 1.0]));
        u.assemble(&[2.0, 5.0]);
        assert!(u.refactor(&si).is_err());
    }

    #[test]
    fn sparse_work_takes_klu_at_any_size() {
        let n = 20_000;
        let (mut rows, mut cols) = (Vec::new(), Vec::new());
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            if i + 1 < n {
                rows.extend([i, i + 1]);
                cols.extend([i + 1, i]);
            }
        }
        let sym = layout(n, &rows, &cols);
        let mut f = sym.factorizer::<f64>();
        f.assemble(&laplacian(&rows, &cols));
        assert_eq!(f.refactor(&Settings::default()).unwrap(), AutoBackend::Klu);
        assert_eq!(sym.is_supernodal(), Some(false));
    }

    #[test]
    fn dense_work_backend_switching_one_shot_symmetry_tol_and_complex() {
        let (rows, cols) = grid(130);
        let n = 130 * 130;
        let s = Settings::default();
        let sym = Arc::new(layout(n, &rows, &cols));
        let vals = laplacian(&rows, &cols);
        let b = row_sums(n, &rows, &vals);

        let mut f = AutoSolver::<f64>::new(sym.clone());
        f.assemble(&vals);
        assert_eq!(f.refactor(&s).unwrap(), AutoBackend::Ldlt);
        let x = f.solve(&b).unwrap();
        assert!(close(&x, &vec![1.0; n]));

        let a_csc = GeneralCsc::from_triplets(n, &rows, &cols, &vals).unwrap();
        let one = AutoSolver::factor(&a_csc, &s).unwrap();
        assert_eq!(
            (one.backend(), bits(&one.solve(&b).unwrap())),
            (f.backend(), bits(&x))
        );
        let fac: &dyn crate::Factorization<f64> = &one;
        assert_eq!((fac.n(), fac.n_perturbed()), (n, 0));

        let mut asym = vals.clone();
        asym[1] = -0.5;
        f.assemble(&asym);
        assert_eq!(f.refactor(&s).unwrap(), AutoBackend::Lu);
        assert!(close(
            &f.solve(&row_sums(n, &rows, &asym)).unwrap(),
            &vec![1.0; n]
        ));
        assert!(close(
            &f.solve_transpose(&row_sums(n, &cols, &asym)).unwrap(),
            &vec![1.0; n]
        ));
        let plan = sym.memory_plan::<f64>(&s, 1).unwrap();
        assert!(plan.factor_bytes > 0 && plan.analysis_bytes > 0);

        f.assemble(&vals);
        assert_eq!(f.refactor(&s).unwrap(), AutoBackend::Ldlt);
        assert_eq!(bits(&f.solve(&b).unwrap()), bits(&x));

        let skew = 1e-14;
        let mut skewed = vals;
        skewed[1] *= 1.0 + skew;
        let mut exact = AutoSolver::<f64>::new(sym.clone());
        exact.assemble(&skewed);
        assert_eq!(exact.refactor(&s).unwrap(), AutoBackend::Lu);
        let mut within = AutoSolver::<f64>::new(sym);
        within.assemble(&skewed);
        let s_tol = s.clone().with_symmetry_tol(1e-12);
        assert_eq!(within.refactor(&s_tol).unwrap(), AutoBackend::Ldlt);
        let bs = row_sums(n, &rows, &skewed);
        let askew = GeneralCsc::from_triplets(n, &rows, &cols, &skewed).unwrap();
        let mut row_abs = vec![0.0; n];
        for (&r, &v) in rows.iter().zip(&skewed) {
            row_abs[r] += v.abs();
        }
        let a_norm = row_abs.into_iter().fold(0.0, f64::max);
        let omega = solve_backward_error(n, U64);
        assert!(backward_error(&askew, &exact.solve(&bs).unwrap(), &bs) <= omega);
        assert!(
            backward_error(&askew, &within.solve(&bs).unwrap(), &bs)
                <= omega + skewed[1].abs() * skew / a_norm
        );

        let cvals: Vec<Complex<f64>> = rows
            .iter()
            .zip(&cols)
            .map(|(&r, &k)| {
                if r == k {
                    Complex::new(4.0, 0.5)
                } else {
                    Complex::new(-1.0, 0.1)
                }
            })
            .collect();
        let lay = CscLayout::new(n, &rows, &cols).unwrap();
        let mut ref_vals = vec![Complex::new(0.0, 0.0); lay.nnz()];
        lay.scatter(&cvals, &mut ref_vals);
        let csym = AutoSymbolic::analyze(lay, &ref_vals, &s).unwrap();
        assert_eq!(csym.is_supernodal(), Some(true));
        let mut cf = csym.factorizer::<Complex<f64>>();
        cf.values_mut().copy_from_slice(&ref_vals);
        assert_eq!(cf.refactor(&s).unwrap(), AutoBackend::Ldlt);
        let bc = row_sums(n, &rows, &cvals);
        let xc = cf.solve(&bc).unwrap();
        assert!(
            backward_error(
                &GeneralCsc::from_triplets(n, &rows, &cols, &cvals).unwrap(),
                &xc,
                &bc
            ) <= solve_backward_error(n, UC64)
        );
    }

    #[test]
    fn interrupted_is_not_swallowed_by_klu_or_ldlt_fallback() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let n_ldlt = 10;
        let (mut lrows, mut lcols) = (Vec::new(), Vec::new());
        for i in 0..n_ldlt {
            lrows.push(i);
            lcols.push(i);
            if i + 1 < n_ldlt {
                lrows.extend([i, i + 1]);
                lcols.extend([i + 1, i]);
            }
        }
        let lsym = layout(n_ldlt, &lrows, &lcols);
        let mut lvals = laplacian(&lrows, &lcols);
        let flag = Arc::new(AtomicBool::new(false));
        let s_super = Settings::preconditioner(1e-12).with_interrupt(flag.clone());
        let mut fs = lsym.factorizer::<f64>();
        fs.assemble(&lvals);
        assert_eq!(fs.refactor(&s_super).unwrap(), AutoBackend::Ldlt);
        assert!(fs.lu.is_none());

        lvals[0] = 5.0;
        fs.assemble(&lvals);
        flag.store(true, Ordering::Relaxed);
        assert!(matches!(
            fs.refactor(&s_super),
            Err(RslabError::Interrupted)
        ));
        assert!(fs.lu.is_none());
        assert!(fs.backend().is_none());

        let n_klu = 24;
        let (mut krows, mut kcols) = (Vec::new(), Vec::new());
        for i in 0..n_klu {
            krows.push(i);
            kcols.push(i);
            if i + 1 < n_klu {
                krows.extend([i, i + 1]);
                kcols.extend([i + 1, i]);
            }
        }
        let ksym = layout(n_klu, &krows, &kcols);
        let mut kvals = laplacian(&krows, &kcols);
        flag.store(false, Ordering::Relaxed);
        let s_klu = Settings::default().with_interrupt(flag.clone());
        let mut fk = ksym.factorizer::<f64>();
        fk.assemble(&kvals);
        assert_eq!(fk.refactor(&s_klu).unwrap(), AutoBackend::Klu);
        assert!(fk.klu.is_some());

        kvals[0] = 5.0;
        fk.assemble(&kvals);
        flag.store(true, Ordering::Relaxed);
        assert!(matches!(fk.refactor(&s_klu), Err(RslabError::Interrupted)));
        assert!(fk.klu.is_some());
        assert!(fk.backend().is_none());

        flag.store(false, Ordering::Relaxed);
        assert_eq!(fk.refactor(&s_klu).unwrap(), AutoBackend::Klu);
        let kb = row_sums(n_klu, &krows, &kvals);
        let kcsc = GeneralCsc::from_triplets(n_klu, &krows, &kcols, &kvals).unwrap();
        assert!(
            backward_error(&kcsc, &fk.solve(&kb).unwrap(), &kb) <= solve_backward_error(n_klu, U64)
        );
    }

    #[test]
    fn settings_serial_never_enters_rspool_and_plans_single_thread() {
        struct ForbidPool;

        impl rspool::Pool for ForbidPool {
            fn threads(&self) -> usize {
                4
            }
            fn dispatch(&self) -> rspool::Dispatch {
                rspool::Dispatch::free(4)
            }
            fn run(&self, _: usize, _: &rspool::Piece<'_>) {
                panic!("Settings::serial entered rspool::Pool::run");
            }
            fn run_width(&self, _: usize, _: usize, _: &rspool::Piece<'_>) {
                panic!("Settings::serial entered rspool::Pool::run_width");
            }
            fn enter(&self, _: &mut (dyn FnMut() + Send)) {
                panic!("Settings::serial entered rspool::Pool::enter");
            }
            fn join(&self, _: &mut (dyn FnMut() + Send), _: &mut (dyn FnMut() + Send)) {
                panic!("Settings::serial entered rspool::Pool::join");
            }
            fn scope<'s>(&self, _: usize, _: &mut (dyn FnMut(&dyn rspool::Spawn<'s>) + Send)) {
                panic!("Settings::serial entered rspool::Pool::scope");
            }
            fn background(&self, _: rspool::Job, _: bool) {
                panic!("Settings::serial entered rspool::Pool::background");
            }
        }

        let serial = Settings::default().with_serial(true).tuned(|t| {
            t.kernels.fork_min_flops = 0;
            t.kernels.par_gemm = 0;
            t.kernels.par_cdiv = 0;
            t.solve.gemm_task = 1;
        });

        let lower = crate::test_grid::grid2d_lower(12, 5.0_f64, -1.0);
        let gen = crate::test_grid::grid2d_general(12, 5.0_f64, -1.0, -1.0, -1.0, -1.0);
        let n = lower.n;
        let b1: Vec<f64> = (0..n).map(|i| (i % 7) as f64 - 3.0).collect();
        let b4: Vec<f64> = (0..4 * n).map(|i| (i % 11) as f64 - 5.0).collect();
        let rhs_sparse =
            crate::SparseRhs::from_columns(n, &[vec![(0, 1.0_f64)], vec![(n - 1, 1.0_f64)]])
                .unwrap();

        let bn = 24;
        let kn = 2 * bn;
        let (mut krows, mut kcols) = (Vec::new(), Vec::new());
        for blk in 0..2 {
            let off = blk * bn;
            for i in 0..bn {
                krows.push(off + i);
                kcols.push(off + i);
                if i + 1 < bn {
                    krows.extend([off + i, off + i + 1]);
                    kcols.extend([off + i + 1, off + i]);
                }
            }
        }
        let kvals = laplacian(&krows, &kcols);
        let kcsc = GeneralCsc::from_triplets(kn, &krows, &kcols, &kvals).unwrap();
        let kb1: Vec<f64> = (0..kn).map(|i| (i % 5) as f64 - 2.0).collect();
        let kb4: Vec<f64> = (0..4 * kn).map(|i| (i % 9) as f64 - 4.0).collect();

        rspool::install(Arc::new(ForbidPool), || {
            let lsym = LdltSymbolic::analyze(&lower, &serial).unwrap();
            assert_eq!(lsym.memory_plan::<f64>(&serial, 4).threads, 1);
            let mut lf = lsym.factor(&lower, &serial).unwrap();
            assert_eq!(lf.diagnostics().threads, 1);
            let lx = lf.solve(&b1).unwrap();
            assert!(backward_error(&lower, &lx, &b1) <= solve_backward_error(n, U64));
            let _ = lf.solve_many(&b4, 4).unwrap();
            let _ = lf.port_matrix(&rhs_sparse).unwrap();
            lsym.refactor(&lower, &serial, &mut lf).unwrap();
            assert_eq!(lf.diagnostics().threads, 1);

            let usym = LuSymbolic::analyze(&gen, &serial).unwrap();
            assert_eq!(usym.memory_plan::<f64>(&serial, 4).threads, 1);
            let mut uf = usym.factor(&gen, &serial).unwrap();
            assert_eq!(uf.diagnostics().threads, 1);
            let ux = uf.solve(&b1).unwrap();
            assert!(backward_error(&gen, &ux, &b1) <= solve_backward_error(n, U64));
            let _ = uf.solve_many(&b4, 4).unwrap();
            let _ = uf.solve_transpose(&b1).unwrap();
            usym.refactor(&gen, &serial, &mut uf).unwrap();
            assert_eq!(uf.diagnostics().threads, 1);

            let serial_delay = serial.clone().with_delayed_pivots(true);
            let df = LuSolver::factor(&gen, &serial_delay).unwrap();
            assert_eq!(df.diagnostics().threads, 1);

            let ksym = KluSymbolic::analyze(&kcsc, &serial).unwrap();
            assert_eq!(ksym.memory_plan::<f64>(&serial, 4).threads, 1);
            let mut kf = ksym.factor(&kcsc, &serial).unwrap();
            let kx = kf.solve(&kb1).unwrap();
            assert!(backward_error(&kcsc, &kx, &kb1) <= solve_backward_error(kn, U64));
            let _ = kf.solve_many(&kb4, 4).unwrap();
            let _ = kf.solve_transpose(&kb1).unwrap();
            kf.refactor(&kcsc).unwrap();

            let klay = CscLayout::new(kn, &krows, &kcols).unwrap();
            let mut kref = vec![0.0; klay.nnz()];
            klay.scatter(&kvals, &mut kref);
            let asym_klu = AutoSymbolic::analyze(klay, &kref, &serial).unwrap();
            assert_eq!(asym_klu.memory_plan::<f64>(&serial, 4).unwrap().threads, 1);
            let mut af_klu = asym_klu.factorizer::<f64>();
            af_klu.assemble(&kvals);
            assert_eq!(af_klu.refactor(&serial).unwrap(), AutoBackend::Klu);
            let _ = af_klu.solve_many(&kb4, 4).unwrap();

            let (grows, gcols) = grid(12);
            let gvals = laplacian(&grows, &gcols);
            let glay = CscLayout::new(n, &grows, &gcols).unwrap();
            let mut gref = vec![0.0; glay.nnz()];
            glay.scatter(&gvals, &mut gref);
            let serial_super = serial
                .clone()
                .with_zero_pivot(crate::ZeroPivotAction::ForceAccept);
            let asym_super = AutoSymbolic::analyze(glay, &gref, &serial_super).unwrap();
            assert_eq!(
                asym_super
                    .memory_plan::<f64>(&serial_super, 4)
                    .unwrap()
                    .threads,
                1
            );
            let mut af_super = asym_super.factorizer::<f64>();
            af_super.assemble(&gvals);
            assert_eq!(af_super.refactor(&serial_super).unwrap(), AutoBackend::Ldlt);
            let _ = af_super.solve_many(&b4, 4).unwrap();
        });
    }

    #[test]
    fn supernodal_memory_plan_accounts_for_concurrent_ldlt_and_lu() {
        let (rows, cols) = grid(40);
        let n = 40 * 40;
        let vals = laplacian(&rows, &cols);
        let lay = CscLayout::new(n, &rows, &cols).unwrap();
        let mut ref_vals = vec![0.0; lay.nnz()];
        lay.scatter(&vals, &mut ref_vals);
        let opts = Settings::default().with_zero_pivot(crate::ZeroPivotAction::ForceAccept);
        let sym = AutoSymbolic::analyze(lay, &ref_vals, &opts).unwrap();
        let plan = sym.memory_plan::<f64>(&opts, 1).unwrap();
        assert_eq!(plan.analysis_bytes, sym.heap_bytes());
        assert!(plan.peak_bytes() >= plan.resident_bytes() + plan.solve_bytes);

        let Route::Supernodal {
            ldlt: Some(cand),
            lu,
            ..
        } = sym.route.get().unwrap()
        else {
            panic!("expected supernodal route with LDLT candidate");
        };
        let lu_sym = lu.get().unwrap();
        let a = cand.sym.memory_plan::<f64>(&opts, 1);
        let b = lu_sym.memory_plan::<f64>(&opts, 1);
        assert!(plan.factor_peak_bytes > a.factor_peak_bytes.max(b.factor_peak_bytes));
        assert!(
            plan.factor_peak_bytes
                >= a.factor_peak_bytes + b.analysis_growth_bytes + b.factor_bytes + b.kept_bytes
        );
        assert!(
            plan.factor_peak_bytes
                >= b.factor_peak_bytes + a.analysis_growth_bytes + a.factor_bytes + a.kept_bytes
        );
    }
}
