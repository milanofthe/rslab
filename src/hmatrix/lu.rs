//! The LU factorization of a hierarchical matrix and the solves with it.
//!
//! The factors keep the blocks of the matrix: `L` is unit lower and `U`
//! upper triangular in the blocks, and a diagonal leaf is a dense LU with
//! partial pivoting. No pivot leaves its leaf, so the rows of a leaf must
//! hold a pivot for each of its columns once the leaves before it are
//! eliminated.
//!
//! The elimination runs the operations of its [`Plan`] on the current
//! workers ([`rspool`]), each once the operations it waits for
//! have run, so the factors are the same on any number of threads.
//!
//! A solve passes through the diagonal blocks one after the other, each
//! waiting for the products with the blocks before it. The products of a
//! large block run side by side on its halves. A diagonal block whose
//! factors hold at most
//! [`SWEEP_GROUP_SCALARS`](crate::constants::SWEEP_GROUP_SCALARS) takes a
//! block of right-hand sides in groups of
//! [`SWEEP_GROUP_COLS`](crate::constants::SWEEP_GROUP_COLS) columns, each
//! group passing through it on its own and the groups side by side. The
//! groups are the same on any number of threads, and so is the result.
//! <https://github.com/milanofthe/rslab/issues/311>

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use crate::constants::{
    COUPLING_PANEL_MIN_COLS, COUPLING_SCHEDULE_MIN_SCALARS, DIAG_COL_PARALLEL_MIN_COLS,
    FORK_MIN_FLOPS, SOLVE_LEAF_COL_GROUP, SOLVE_LEAF_COL_MIN, SWEEP_GROUP_COLS,
    SWEEP_GROUP_SCALARS,
};
use crate::dense::lu::Lu;
use crate::dense::mat::{DisjointMat, Mat, MatMut, MatRef};
use crate::dense::qr::Bound;
use crate::error::RslabError;
use crate::numeric::krylov::{ApplyMode, Preconditioner};
use crate::ordering::inverse;
use crate::parallel::{ErrorSlot, Ordered, Scratch};
use crate::scalar::Scalar;
use rspool::{join, map, map_owned, ranges, threads, Work};

use super::low_rank::LowRank;
use super::matrix::{
    apply_precond_block_converted, Blocks, HMatrix, Held, Kind, Leaf, Leaves, Node, APPLY_RATE,
    COPY_RATE,
};
use super::plan::{Op, Plan, Side};
use super::product::{Place, Schedule};
use super::sum::Sum;

pub(super) fn lock<X>(held: &Mutex<X>) -> MutexGuard<'_, X> {
    held.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy)]
pub(super) enum Sweep {
    Forward,
    Backward,
    BackwardTransposed,
}

pub(super) struct Scheduled<'a, T> {
    pub(super) places: &'a [Place],
    pub(super) leaves: &'a [Leaf<T>],
    pub(super) schedules: &'a [[Option<Box<Schedule>>; 2]],
    pub(super) ahead_scratch: &'a Scratch<Vec<T>>,
}

impl<T> Clone for Scheduled<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Scheduled<'_, T> {}

pub(super) fn leaf_pivot<P>(pivots: &[OnceLock<P>], leaf: usize) -> Result<&P, RslabError> {
    pivots[leaf].get().ok_or_else(|| {
        RslabError::InvalidInput("a solve with a leaf that is not factored".to_string())
    })
}

pub(super) fn sweep_side_by_side<T: Scalar>(
    work: Work<'_>,
    x: MatMut<'_, T>,
    group: usize,
    run: impl Fn(MatMut<'_, T>) -> Result<(), RslabError> + Sync,
) -> Result<(), RslabError> {
    let rows = x.rows();
    let cols = x.cols();
    let n_groups = cols.div_ceil(group);
    let x = DisjointMat::new(x);
    let errors = ErrorSlot::new();
    ranges(n_groups, work, |range| {
        for g in range {
            if errors.is_failed() {
                return;
            }
            let c0 = g * group;
            let nc = (cols - c0).min(group);
            // SAFETY: each group index `g` owns the disjoint column slice `c0..c0 + nc`.
            let part = unsafe { x.sub_mut(0, rows, c0, nc) };
            if let Err(e) = run(part) {
                errors.record(e);
            }
        }
    });
    errors.finish()
}

pub(super) fn sweep_leaf_target<T: Scalar>(
    nodes: &[Node],
    pivot: usize,
    target: MatMut<'_, T>,
    run: impl Fn(MatMut<'_, T>) -> Result<(), RslabError> + Sync,
) -> Result<(), RslabError> {
    let work_scalars = nodes[pivot].stored.saturating_mul(target.cols());
    if target.cols() >= SOLVE_LEAF_COL_MIN && work_scalars >= FORK_MIN_FLOPS {
        let work = Work::of(work_scalars as f64, APPLY_RATE.of::<T>());
        sweep_side_by_side(work, target, SOLVE_LEAF_COL_GROUP, run)
    } else {
        run(target)
    }
}

pub(super) fn apply_scheduled_coupling<T: Scalar, L: Leaves<T> + ?Sized>(
    blocks: Blocks<'_, L>,
    apply: Option<Scheduled<'_, T>>,
    coupling: usize,
    transposed: bool,
    solved: MatRef<'_, T>,
    open: MatMut<'_, T>,
) {
    if let Some(sched) = apply {
        let work_scalars = blocks.nodes[coupling].stored.saturating_mul(solved.cols());
        if work_scalars >= COUPLING_SCHEDULE_MIN_SCALARS {
            if let Some(schedule) = sched.schedules[coupling][usize::from(transposed)].as_deref() {
                schedule.apply_add_in(
                    sched.places,
                    sched.leaves,
                    -T::one(),
                    solved,
                    open,
                    sched.ahead_scratch,
                );
                return;
            }
            let cols = solved.cols();
            if cols >= 2 * COUPLING_PANEL_MIN_COLS {
                let rows = open.rows();
                let n_groups = cols.div_ceil(COUPLING_PANEL_MIN_COLS);
                let open = DisjointMat::new(open);
                let work = Work::of(work_scalars as f64, APPLY_RATE.of::<T>());
                ranges(n_groups, work, |range| {
                    for g in range {
                        let c0 = g * COUPLING_PANEL_MIN_COLS;
                        let nc = (cols - c0).min(COUPLING_PANEL_MIN_COLS);
                        // SAFETY: each group index `g` writes to the disjoint columns `c0..c0 + nc`.
                        let dst = unsafe { open.sub_mut(0, rows, c0, nc) };
                        blocks.apply_add(
                            coupling,
                            transposed,
                            -T::one(),
                            solved.sub(0, solved.rows(), c0, nc),
                            dst,
                        );
                    }
                });
                return;
            }
        }
    }
    blocks.apply_add(coupling, transposed, -T::one(), solved, open);
}

pub(super) struct Factors<'a, T, P, L: ?Sized> {
    pub(super) blocks: Blocks<'a, L>,
    pub(super) pivots: &'a [OnceLock<P>],
    pub(super) apply: Option<Scheduled<'a, T>>,
    pub(super) grouped: bool,
}

impl<T, P, L: ?Sized> Clone for Factors<'_, T, P, L> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, P, L: ?Sized> Copy for Factors<'_, T, P, L> {}

impl<T: Scalar, P: Send + Sync, L: Leaves<T> + ?Sized> Factors<'_, T, P, L> {
    fn sweep<Pass: SweepRule>(
        self,
        at: usize,
        pass: Pass,
        x: MatMut<'_, T>,
    ) -> Result<(), RslabError>
    where
        P: LeafSweep<T, Pass>,
    {
        let alone = Factors {
            apply: None,
            grouped: false,
            ..self
        };
        sweep_grouped(
            self.blocks.nodes,
            at,
            self.grouped,
            x,
            |part| alone.sweep(at, pass, part),
            |x| {
                SweepState {
                    nodes: self.blocks.nodes,
                    pivots: self.pivots,
                }
                .sweep(
                    at,
                    pass,
                    x,
                    |node, p, v| self.sweep(node, p, v),
                    |coupling, transposed, solved, open| {
                        apply_scheduled_coupling(
                            self.blocks,
                            self.apply,
                            coupling,
                            transposed,
                            solved,
                            open,
                        );
                    },
                )
            },
        )
    }
}

pub(super) trait LeafSweep<T: Scalar, Pass> {
    fn sweep_leaf(&self, pass: Pass, x: MatMut<'_, T>);
}

pub(super) trait FactorPasses<T: Scalar>: Send + Sync + Sized {
    type Pass: SweepRule + 'static;
    const PASSES: &'static [Self::Pass];
}

pub(super) struct SplitPlan {
    pub(super) split_rows: usize,
    pub(super) reverse: bool,
    pub(super) first: usize,
    pub(super) second: usize,
    pub(super) coupling: Option<(usize, bool)>,
}

pub(super) trait SweepRule: Copy + Sync {
    fn scoped<R>(f: impl FnOnce() -> R) -> R;
    fn plan_split(self, nodes: &[Node], kind: Kind) -> Result<SplitPlan, RslabError>;
}

impl<T: Scalar> LeafSweep<T, Sweep> for Lu<T> {
    fn sweep_leaf(&self, pass: Sweep, x: MatMut<'_, T>) {
        match pass {
            Sweep::Forward => self.forward(x),
            Sweep::Backward => self.backward(x),
            Sweep::BackwardTransposed => self.backward_transposed(x),
        }
    }
}

impl<T: Scalar> FactorPasses<T> for Lu<T> {
    type Pass = Sweep;
    const PASSES: &'static [Sweep] = &[Sweep::Forward, Sweep::Backward];
}

impl SweepRule for Sweep {
    fn scoped<R>(f: impl FnOnce() -> R) -> R {
        let _s = rsprobe::scope!("hlu_apply");
        f()
    }

    fn plan_split(self, nodes: &[Node], kind: Kind) -> Result<SplitPlan, RslabError> {
        let Kind::Split(kids) = kind else {
            return Err(RslabError::InvalidInput(
                "an unsymmetric LU sweep met a symmetric split".to_string(),
            ));
        };
        let split_rows = nodes[kids[0]].rows;
        Ok(match self {
            Sweep::Forward => SplitPlan {
                split_rows,
                reverse: false,
                first: kids[0],
                second: kids[3],
                coupling: Some((kids[2], false)),
            },
            Sweep::Backward => SplitPlan {
                split_rows,
                reverse: true,
                first: kids[3],
                second: kids[0],
                coupling: Some((kids[1], false)),
            },
            Sweep::BackwardTransposed => SplitPlan {
                split_rows,
                reverse: false,
                first: kids[0],
                second: kids[3],
                coupling: Some((kids[1], true)),
            },
        })
    }
}

pub(super) struct SweepState<'a, P> {
    pub(super) nodes: &'a [Node],
    pub(super) pivots: &'a [OnceLock<P>],
}

impl<P> SweepState<'_, P> {
    pub(super) fn sweep<T: Scalar, Pass: SweepRule>(
        &self,
        at: usize,
        pass: Pass,
        x: MatMut<'_, T>,
        recurse: impl Fn(usize, Pass, MatMut<'_, T>) -> Result<(), RslabError> + Sync,
        couple: impl FnOnce(usize, bool, MatRef<'_, T>, MatMut<'_, T>),
    ) -> Result<(), RslabError>
    where
        P: LeafSweep<T, Pass>,
    {
        if let Kind::Leaf(leaf) = self.nodes[at].kind {
            leaf_pivot(self.pivots, leaf)?.sweep_leaf(pass, x);
            return Ok(());
        }
        let step = pass.plan_split(self.nodes, self.nodes[at].kind)?;
        let cols = x.cols();
        let (x0, x1) = x.split_rows(step.split_rows);
        let (mut solved, mut open) = if step.reverse { (x1, x0) } else { (x0, x1) };
        if let Some((block, transposed)) = step.coupling {
            recurse(step.first, pass, solved.rb_mut())?;
            couple(block, transposed, solved.rb(), open.rb_mut());
            recurse(step.second, pass, open)
        } else if self.nodes[at].stored.saturating_mul(cols) >= COUPLING_SCHEDULE_MIN_SCALARS {
            let flops = (self.nodes[at].stored * cols) as f64;
            let (r0, r1) = join(
                Work::of(flops, APPLY_RATE.of::<T>()),
                || recurse(step.first, pass, solved),
                || recurse(step.second, pass, open),
            );
            r0?;
            r1
        } else {
            recurse(step.first, pass, solved)?;
            recurse(step.second, pass, open)
        }
    }
}

pub(super) fn sweep_store<
    T: Scalar,
    Pass: SweepRule,
    P: LeafSweep<T, Pass> + Send + Sync,
    S: FactorStore<T>,
>(
    nodes: &[Node],
    pivots: &[OnceLock<P>],
    store: &S,
    at: usize,
    pass: Pass,
    x: MatMut<'_, T>,
) -> Result<(), RslabError> {
    SweepState { nodes, pivots }.sweep(
        at,
        pass,
        x,
        |node, p, v| sweep_store(nodes, pivots, store, node, p, v),
        |coupling, transposed, solved, open| {
            store.apply_add(coupling, transposed, -T::one(), solved, open);
        },
    )
}

pub(super) fn sweep_grouped<T: Scalar>(
    nodes: &[Node],
    at: usize,
    grouped: bool,
    x: MatMut<'_, T>,
    alone: impl Fn(MatMut<'_, T>) -> Result<(), RslabError> + Sync,
    single: impl FnOnce(MatMut<'_, T>) -> Result<(), RslabError>,
) -> Result<(), RslabError> {
    let small = nodes[at].stored <= SWEEP_GROUP_SCALARS;
    if grouped && small && x.cols() > SWEEP_GROUP_COLS {
        let work = Work::of((nodes[at].stored * x.cols()) as f64, APPLY_RATE.of::<T>());
        sweep_side_by_side(work, x, SWEEP_GROUP_COLS, alone)
    } else {
        single(x)
    }
}

pub(super) fn factor_dense_leaf<T: Scalar, P>(
    held: Leaf<T>,
    raised: &AtomicUsize,
    slot: &OnceLock<P>,
    factor: impl FnOnce(Mat<T>) -> Option<(P, usize)>,
) -> Result<(), RslabError> {
    let Leaf::Dense(entries) = held else {
        return Err(RslabError::InvalidInput(
            "a block of a cluster with itself is admissible".to_string(),
        ));
    };
    let (fac, count) = factor(entries).ok_or(RslabError::NumericallyRankDeficient)?;
    raised.fetch_add(count, Ordering::Relaxed);
    slot.get_or_init(|| fac);
    Ok(())
}

pub(super) struct FactorBlocks<T, P> {
    pub(super) order: Vec<usize>,
    pub(super) position: Vec<usize>,
    pub(super) nodes: Vec<Node>,
    pub(super) leaves: Vec<Leaf<T>>,
    pub(super) places: Vec<Place>,
    pub(super) schedules: Vec<[Option<Box<Schedule>>; 2]>,
    pub(super) diag_leaves: Vec<(usize, usize, usize)>,
    pub(super) pivots: Vec<OnceLock<P>>,
    pub(super) raised: usize,
    pub(super) scratch: Scratch<Vec<T>>,
    pub(super) ahead_scratch: Scratch<Vec<T>>,
}

fn collect_diag_leaves(nodes: &[Node]) -> Vec<(usize, usize, usize)> {
    fn walk(nodes: &[Node], at: usize, row0: usize, out: &mut Vec<(usize, usize, usize)>) {
        match nodes[at].kind {
            Kind::Leaf(leaf) => out.push((leaf, row0, nodes[at].rows)),
            Kind::Split([k00, _, _, k11]) => {
                let r0 = nodes[k00].rows;
                walk(nodes, k00, row0, out);
                walk(nodes, k11, row0 + r0, out);
            }
            Kind::SymSplit([first, _, second]) => {
                let r0 = nodes[first].rows;
                walk(nodes, first, row0, out);
                walk(nodes, second, row0 + r0, out);
            }
        }
    }
    let mut out = Vec::new();
    if !nodes.is_empty() {
        walk(nodes, 0, 0, &mut out);
    }
    out
}

impl<T: Scalar, P: Send + Sync> FactorBlocks<T, P> {
    pub(super) fn finish(
        order: Vec<usize>,
        mut nodes: Vec<Node>,
        leaves: Vec<Leaf<T>>,
        places: Vec<Place>,
        pivots: Vec<OnceLock<P>>,
        raised: usize,
        pivot_stored: impl Fn(&P) -> usize,
    ) -> Self {
        update_node_stored(&mut nodes, &leaves, &pivots, pivot_stored);
        let schedules = build_coupling_schedules(&nodes, &places, &leaves);
        let diag_leaves = collect_diag_leaves(&nodes);
        let position = inverse(&order);
        let blocks = FactorBlocks {
            order,
            position,
            nodes,
            leaves,
            places,
            schedules,
            diag_leaves,
            pivots,
            raised,
            scratch: Scratch::default(),
            ahead_scratch: Scratch::default(),
        };
        rsprobe::max!(DEBUG, "max_rank", blocks.max_rank());
        blocks
    }

    pub(super) fn stored(&self, pivot_stored: impl Fn(&P) -> usize) -> usize {
        let pivots = self.pivots.iter().filter_map(OnceLock::get);
        self.leaves.iter().map(Leaf::stored).sum::<usize>()
            + pivots.map(pivot_stored).sum::<usize>()
    }

    pub(super) fn max_rank(&self) -> usize {
        self.leaves.iter().map(Leaf::rank).max().unwrap_or(0)
    }

    fn apply_diag_pass<Pass: SweepRule>(
        &self,
        pass: Pass,
        x: MatMut<'_, T>,
    ) -> Result<(), RslabError>
    where
        P: LeafSweep<T, Pass>,
    {
        let (n, cols) = (x.rows(), x.cols());
        let work = Work::of((n * cols) as f64, COPY_RATE.of::<T>());
        if cols >= DIAG_COL_PARALLEL_MIN_COLS {
            let x = DisjointMat::new(x);
            let errors = ErrorSlot::new();
            ranges(cols, work, |range| {
                if errors.is_failed() || range.is_empty() {
                    return;
                }
                // SAFETY: `ranges` partitions columns `0..cols` disjointly across workers.
                let mut strip = unsafe { x.sub_mut(0, n, range.start, range.len()) };
                for &(leaf, _, rows) in &self.diag_leaves {
                    let (head, tail) = strip.split_rows(rows);
                    match leaf_pivot(&self.pivots, leaf) {
                        Ok(pivot) => pivot.sweep_leaf(pass, head),
                        Err(e) => {
                            errors.record(e);
                            return;
                        }
                    }
                    strip = tail;
                }
                debug_assert_eq!(strip.rows(), 0);
            });
            return errors.finish();
        }
        let x = DisjointMat::new(x);
        let errors = ErrorSlot::new();
        ranges(self.diag_leaves.len(), work, |range| {
            for &(leaf, row_start, rows) in &self.diag_leaves[range] {
                if errors.is_failed() {
                    return;
                }
                // SAFETY: `self.diag_leaves` partition rows `0..n` disjointly.
                let slice = unsafe { x.sub_mut(row_start, rows, 0, cols) };
                match leaf_pivot(&self.pivots, leaf) {
                    Ok(pivot) => pivot.sweep_leaf(pass, slice),
                    Err(e) => errors.record(e),
                }
            }
        });
        errors.finish()
    }

    pub(super) fn apply_block_same(
        &self,
        r: &[T],
        z: &mut [T],
        s: usize,
        n: usize,
        scale: Option<&[f64]>,
        add: bool,
    ) -> Result<(), RslabError>
    where
        P: FactorPasses<T> + LeafSweep<T, P::Pass>,
    {
        self.apply_passes_converted((r, z), (s, n), (scale, add), (|e| e, |e| e))
    }

    pub(super) fn apply_block_wide<H: Scalar<Low = T>>(
        &self,
        rhs: (&[H], &mut [H]),
        dims: (usize, usize),
        mode: (Option<&[f64]>, bool),
    ) -> Result<(), RslabError>
    where
        P: FactorPasses<T> + LeafSweep<T, P::Pass>,
    {
        self.apply_passes_converted(rhs, dims, mode, (|e: H| e.demote(), H::promote))
    }

    fn apply_passes_converted<S: Scalar>(
        &self,
        (r, z): (&[S], &mut [S]),
        (s, n): (usize, usize),
        (scale, add): (Option<&[f64]>, bool),
        (demote, promote): (impl Fn(S) -> T + Sync, impl Fn(T) -> S + Sync),
    ) -> Result<(), RslabError>
    where
        P: FactorPasses<T> + LeafSweep<T, P::Pass>,
    {
        if let Some(d) = scale {
            if d.len() != n {
                return Err(RslabError::DimensionMismatch {
                    expected: n,
                    got: d.len(),
                });
            }
        }
        P::Pass::scoped(|| {
            let factors = Factors {
                blocks: Blocks {
                    nodes: &self.nodes,
                    leaves: &self.leaves[..],
                },
                pivots: &self.pivots[..],
                apply: Some(Scheduled {
                    places: &self.places[..],
                    leaves: &self.leaves[..],
                    schedules: &self.schedules[..],
                    ahead_scratch: &self.ahead_scratch,
                }),
                grouped: true,
            };
            apply_precond_block_converted(
                (&self.order, &self.position),
                (r, z),
                (s, n),
                &self.scratch,
                add,
                (
                    |row, entry| match scale {
                        Some(d) => demote(entry * S::from_real(d[row])),
                        None => demote(entry),
                    },
                    |row, entry| match scale {
                        Some(d) => promote(entry) * S::from_real(d[row]),
                        None => promote(entry),
                    },
                ),
                |mut x| {
                    for &pass in P::PASSES {
                        let diag_flat = self.diag_leaves.len() > 1
                            && !matches!(self.nodes[0].kind, Kind::Leaf(_))
                            && pass
                                .plan_split(&self.nodes, self.nodes[0].kind)?
                                .coupling
                                .is_none();
                        if diag_flat {
                            self.apply_diag_pass(pass, x.rb_mut())?;
                        } else {
                            factors.sweep(0, pass, x.rb_mut())?;
                        }
                    }
                    Ok(())
                },
            )
        })
    }
}

#[derive(Clone, Copy)]
pub(super) enum BlockKind {
    Split,
    Dense,
    LowRank(usize),
}

pub(super) enum LowRankRef<'a, T> {
    Borrowed(&'a LowRank<T>),
    Owned(LowRank<T>),
}

impl<T> LowRankRef<'_, T> {
    pub(super) fn as_ref(&self) -> &LowRank<T> {
        match self {
            LowRankRef::Borrowed(l) => l,
            LowRankRef::Owned(l) => l,
        }
    }
}

pub(super) trait FactorStore<T: Scalar>: Sync {
    fn leaf_count(&self) -> usize;
    fn apply_add(&self, at: usize, transposed: bool, alpha: T, x: MatRef<'_, T>, y: MatMut<'_, T>);
    fn to_dense(&self, at: usize, transposed: bool, out: MatMut<'_, T>);
    fn block_kind(&self, at: usize) -> BlockKind;
    fn dense_leaf(&self, at: usize) -> Option<&Mat<T>>;
    fn low_rank_leaf(&self, at: usize) -> Option<LowRankRef<'_, T>>;
    fn take_for_factor(&self, leaf: usize) -> Result<Leaf<T>, RslabError>;
    fn take_for_solve(&self, leaf: usize, bound: Bound) -> Result<Leaf<T>, RslabError>;
    fn finish_solve(&self, block: usize, leaf: usize, solved: Leaf<T>) -> Result<(), RslabError>;
    fn finish_done(&self, _at: usize) -> Result<(), RslabError> {
        Ok(())
    }
}

pub(super) struct H1Store<'a, T> {
    pub(super) nodes: &'a [Node],
    pub(super) leaves: Ordered<Leaf<T>>,
}

type SettledSlot<T> = Option<(Arc<Sum<T>>, usize)>;

pub(super) struct SumTable<T> {
    dims: Vec<(usize, usize)>,
    sums: Vec<Mutex<Option<Box<Sum<T>>>>>,
    settled: Vec<Mutex<SettledSlot<T>>>,
}

fn low_rank_truncation_work(rows: usize, cols: usize, rank: usize) -> usize {
    rows.saturating_add(cols)
        .saturating_mul(rank)
        .saturating_mul(rank)
}

fn sum_work<T: Scalar>(sum: &Sum<T>) -> usize {
    match sum {
        Sum::Dense(entries) => {
            let (r, c) = (entries.rows(), entries.cols());
            r.saturating_mul(c).saturating_mul(r.min(c))
        }
        Sum::Factored { terms, .. } => {
            low_rank_truncation_work(terms.rows(), terms.cols(), terms.rank())
        }
    }
}

fn settle_work<T: Scalar>(sum: &Sum<T>) -> usize {
    match sum {
        Sum::Factored { terms, settled } if terms.rank() > *settled => {
            low_rank_truncation_work(terms.rows(), terms.cols(), terms.rank())
        }
        _ => 0,
    }
}

fn join_push<T: Scalar, X: Sync>(
    items: &[X],
    ops: usize,
    f: &(impl Fn(&X) -> Result<(), RslabError> + Sync),
) -> Result<(), RslabError> {
    match items {
        [] => Ok(()),
        [only] => f(only),
        _ => {
            let (left, right) = items.split_at(items.len() / 2);
            let left_ops = ops / items.len() * left.len();
            let right_ops = ops - left_ops;
            let (r0, r1) = join(
                Work::of(ops as f64, APPLY_RATE.of::<T>()),
                || join_push::<T, X>(left, left_ops, f),
                || join_push::<T, X>(right, right_ops, f),
            );
            r0?;
            r1
        }
    }
}

type MergeSlot<T> = Option<(Box<Sum<T>>, (usize, usize))>;

fn join_settle<T: Scalar>(
    items: &mut [MergeSlot<T>],
    works: &[usize],
    bound: Bound,
) -> Result<(), RslabError> {
    debug_assert_eq!(items.len(), works.len());
    let total = works.iter().copied().fold(0usize, usize::saturating_add);
    if total == 0 {
        return Ok(());
    }
    if total < FORK_MIN_FLOPS || items.len() == 1 {
        for (item, &work) in items.iter_mut().zip(works) {
            if work > 0 {
                if let Some((part, _)) = item {
                    part.settle(bound)?;
                }
            }
        }
        return Ok(());
    }
    let mid = items.len() / 2;
    let (left_items, right_items) = items.split_at_mut(mid);
    let (left_works, right_works) = works.split_at(mid);
    let left_total = left_works
        .iter()
        .copied()
        .fold(0usize, usize::saturating_add);
    let right_total = right_works
        .iter()
        .copied()
        .fold(0usize, usize::saturating_add);
    if left_total > 0 && right_total > 0 {
        let (r0, r1) = join(
            Work::of(total as f64, APPLY_RATE.of::<T>()),
            || join_settle(left_items, left_works, bound),
            || join_settle(right_items, right_works, bound),
        );
        r0?;
        r1
    } else if left_total > 0 {
        join_settle(left_items, left_works, bound)
    } else {
        join_settle(right_items, right_works, bound)
    }
}

impl<T: Scalar> SumTable<T> {
    pub(super) fn new(dims: Vec<(usize, usize)>) -> Self {
        let n = dims.len();
        let sums = (0..n).map(|_| Mutex::new(None)).collect();
        let settled = (0..n).map(|_| Mutex::new(None)).collect();
        SumTable {
            dims,
            sums,
            settled,
        }
    }

    pub(super) fn take(&self, at: usize) -> Option<Box<Sum<T>>> {
        lock(&self.sums[at]).take()
    }

    pub(super) fn with<R>(&self, at: usize, f: impl FnOnce(&mut Sum<T>) -> R) -> R {
        let (rows, cols) = self.dims[at];
        let mut held = lock(&self.sums[at]);
        let sum = held.get_or_insert_with(|| Box::new(Sum::zero(rows, cols)));
        f(sum)
    }

    pub(super) fn settle(&self, at: usize, kids: usize, bound: Bound) -> Result<(), RslabError> {
        let _s = rsprobe::scope!(TRACE, "settle");
        let Some(mut whole) = self.take(at) else {
            return Ok(());
        };
        whole.settle(bound)?;
        *lock(&self.settled[at]) = Some((Arc::new(*whole), kids));
        Ok(())
    }

    pub(super) fn push_to(
        &self,
        from: usize,
        into: usize,
        place: (usize, usize),
        bound: Bound,
    ) -> Result<(), RslabError> {
        let _s = rsprobe::scope!(TRACE, "push");
        let whole = {
            let mut slot = lock(&self.settled[from]);
            let Some((arc, rem)) = slot.as_mut() else {
                return Ok(());
            };
            let cloned = Arc::clone(arc);
            *rem -= 1;
            if *rem == 0 {
                *slot = None;
            }
            cloned
        };
        self.with(into, |sum| sum.add_part_of(&whole, place, bound))
    }

    pub(super) fn combine(&self, into: usize, src: usize, bound: Bound) -> Result<(), RslabError> {
        let _s = rsprobe::scope!(TRACE, "combine");
        let Some(other) = self.take(src) else {
            return Ok(());
        };
        self.with(into, |sum| sum.merge_full(*other, bound))
    }

    pub(super) fn push(
        &self,
        at: usize,
        kids: impl IntoIterator<Item = (usize, (usize, usize))>,
        bound: Bound,
    ) -> Result<(), RslabError> {
        let _s = rsprobe::scope!(TRACE, "push");
        let Some(mut whole) = self.take(at) else {
            return Ok(());
        };
        whole.settle(bound)?;
        let mut buf = [
            (0usize, (0usize, 0usize)),
            (0, (0, 0)),
            (0, (0, 0)),
            (0, (0, 0)),
        ];
        let mut len = 0usize;
        let mut iter = kids.into_iter();
        while len < buf.len() {
            let Some(item) = iter.next() else {
                break;
            };
            buf[len] = item;
            len += 1;
        }
        let work_ops = sum_work(&whole);
        if len > 1 && work_ops >= FORK_MIN_FLOPS {
            join_push::<T, _>(&buf[..len], work_ops, &|&(kid, place)| {
                self.with(kid, |sum| sum.add_part_of(&whole, place, bound))
            })?;
        } else {
            for &(kid, place) in &buf[..len] {
                self.with(kid, |sum| sum.add_part_of(&whole, place, bound))?;
            }
        }
        for (kid, place) in iter {
            self.with(kid, |sum| sum.add_part_of(&whole, place, bound))?;
        }
        Ok(())
    }

    pub(super) fn merge(
        &self,
        at: usize,
        kids: impl IntoIterator<Item = (usize, (usize, usize))>,
        bound: Bound,
    ) -> Result<(), RslabError> {
        let _s = rsprobe::scope!(TRACE, "merge");
        let mut parts: [MergeSlot<T>; 4] = [None, None, None, None];
        let mut works = [0usize, 0, 0, 0];
        let mut len = 0usize;
        let mut iter = kids.into_iter();
        while len < parts.len() {
            let Some((kid, place)) = iter.next() else {
                break;
            };
            if let Some(part) = self.take(kid) {
                works[len] = settle_work(&part);
                parts[len] = Some((part, place));
                len += 1;
            }
        }
        if len > 0 {
            join_settle(&mut parts[..len], &works[..len], bound)?;
            self.with(at, |sum| {
                for (part, place) in parts[..len].iter().flatten() {
                    sum.add_part(part, *place, bound)?;
                }
                Ok::<(), RslabError>(())
            })?;
        }
        for (kid, place) in iter {
            let Some(mut part) = self.take(kid) else {
                continue;
            };
            part.settle(bound)?;
            self.with(at, |sum| sum.add_part(&part, place, bound))?;
        }
        Ok(())
    }
}

pub(super) fn run_graph_ops(
    ops_len: usize,
    build_graph: impl FnOnce() -> crate::parallel::Graph,
    run_op: impl Fn(usize) -> Result<(), RslabError> + Sync,
) -> Result<(), RslabError> {
    if threads() == 1 {
        (0..ops_len).try_for_each(run_op)?;
    } else {
        let graph = {
            let _s = rsprobe::scope!(DEBUG, "graph");
            build_graph()
        };
        let (failed, error) = (AtomicBool::new(false), Mutex::new(None));
        let probed = rsprobe::active!(DEBUG);
        let took: Vec<AtomicU64> = if probed {
            (0..ops_len).map(|_| AtomicU64::new(0)).collect()
        } else {
            Vec::new()
        };
        graph.run(&|at| {
            if failed.load(Ordering::Relaxed) {
                return;
            }
            let started = probed.then(rsprobe::Instant::now);
            if let Err(e) = run_op(at) {
                failed.store(true, Ordering::Relaxed);
                lock(&error).get_or_insert(e);
            }
            if let Some(started) = started {
                took[at].store(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
        });
        if probed {
            let took: Vec<u64> = took.iter().map(|ns| ns.load(Ordering::Relaxed)).collect();
            let chain = graph.longest(&took);
            rsprobe::time!(DEBUG, "work_ns", took.iter().sum::<u64>());
            rsprobe::time!(
                DEBUG,
                "chain_ns",
                chain.iter().map(|&at| took[at]).sum::<u64>()
            );
        }
        if let Some(e) = error.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(e);
        }
    }
    Ok(())
}

impl<T: Scalar> FactorStore<T> for H1Store<'_, T> {
    fn leaf_count(&self) -> usize {
        self.leaves.len()
    }

    fn apply_add(&self, at: usize, transposed: bool, alpha: T, x: MatRef<'_, T>, y: MatMut<'_, T>) {
        let blocks = Blocks {
            nodes: self.nodes,
            leaves: &self.leaves,
        };
        blocks.apply_add(at, transposed, alpha, x, y);
    }

    fn to_dense(&self, at: usize, transposed: bool, out: MatMut<'_, T>) {
        let blocks = Blocks {
            nodes: self.nodes,
            leaves: &self.leaves,
        };
        blocks.to_dense(at, transposed, out);
    }

    fn block_kind(&self, at: usize) -> BlockKind {
        let Some(node) = self.nodes.get(at) else {
            return BlockKind::Split;
        };
        let Kind::Leaf(leaf) = node.kind else {
            return BlockKind::Split;
        };
        match self.leaves.read(leaf) {
            Leaf::Dense(_) => BlockKind::Dense,
            Leaf::LowRank(lr) => BlockKind::LowRank(lr.rank()),
        }
    }

    fn dense_leaf(&self, at: usize) -> Option<&Mat<T>> {
        let Kind::Leaf(leaf) = self.nodes.get(at)?.kind else {
            return None;
        };
        match self.leaves.read(leaf) {
            Leaf::Dense(m) => Some(m),
            Leaf::LowRank(_) => None,
        }
    }

    fn low_rank_leaf(&self, at: usize) -> Option<LowRankRef<'_, T>> {
        let Kind::Leaf(leaf) = self.nodes.get(at)?.kind else {
            return None;
        };
        match self.leaves.read(leaf) {
            Leaf::LowRank(lr) => Some(LowRankRef::Borrowed(lr)),
            Leaf::Dense(_) => None,
        }
    }

    fn take_for_factor(&self, leaf: usize) -> Result<Leaf<T>, RslabError> {
        // SAFETY: the graph runs Factor after all updates to leaf and before
        // any downstream read of leaf.
        let held = unsafe { self.leaves.write(leaf) };
        Ok(std::mem::replace(held, Leaf::Dense(Mat::zeros(0, 0))))
    }

    fn take_for_solve(&self, leaf: usize, _bound: Bound) -> Result<Leaf<T>, RslabError> {
        // SAFETY: the graph runs Solve after all updates to leaf and before
        // any downstream read of leaf.
        let held = unsafe { self.leaves.write(leaf) };
        Ok(std::mem::replace(held, Leaf::Dense(Mat::zeros(0, 0))))
    }

    fn finish_solve(&self, _block: usize, leaf: usize, solved: Leaf<T>) -> Result<(), RslabError> {
        // SAFETY: exclusive ownership of leaf during Solve.
        let held = unsafe { self.leaves.write(leaf) };
        *held = solved;
        Ok(())
    }
}

struct Elimination<'a, T, S> {
    plan: &'a Plan<'a>,
    store: &'a S,
    work: ElimWork<T, Lu<T>>,
    bound: Bound,
    floor: f64,
}

impl<T: Scalar, S: FactorStore<T>> Elimination<'_, T, S> {
    fn sweep_pivot(&self, at: usize, pass: Sweep, x: MatMut<'_, T>) -> Result<(), RslabError> {
        sweep_store(self.plan.nodes, &self.work.pivots, self.store, at, pass, x)
    }

    fn product(&self, into: usize, left: usize, right: usize) -> Result<(), RslabError> {
        let (plan, one) = (self.plan, T::one());
        let (rows, inner, cols) = (
            plan.spots[left].rows as usize,
            plan.spots[left].cols as usize,
            plan.spots[right].cols as usize,
        );
        let left_times = |x: MatRef<'_, T>| {
            let mut product = Mat::zeros(rows, x.cols());
            self.store.apply_add(left, false, one, x, product.as_mut());
            product
        };
        let times_right = |x: MatRef<'_, T>| {
            let mut product = Mat::zeros(cols, x.cols());
            self.store.apply_add(right, true, one, x, product.as_mut());
            product
        };
        let add = |u: MatRef<'_, T>, v: MatRef<'_, T>| {
            let _s = rsprobe::scope!(TRACE, "add");
            self.work
                .sums
                .with(into, |sum| sum.add(-one, (0, 0), u, v, self.bound))
        };
        let dense_of = |at: usize, transposed: bool, r: usize, c: usize| {
            let mut out = Mat::zeros(r, c);
            self.store.to_dense(at, transposed, out.as_mut());
            out
        };
        match (self.store.block_kind(left), self.store.block_kind(right)) {
            (BlockKind::LowRank(0), _) | (_, BlockKind::LowRank(0)) => Ok(()),
            (BlockKind::LowRank(ra), BlockKind::LowRank(rb)) if rb < ra => {
                let Some(b) = self.store.low_rank_leaf(right) else {
                    return Ok(());
                };
                let (u, v) = b.as_ref().factors();
                add(left_times(u).as_ref(), v)
            }
            (BlockKind::LowRank(_), _) => {
                let Some(a) = self.store.low_rank_leaf(left) else {
                    return Ok(());
                };
                let (u, v) = a.as_ref().factors();
                add(u, times_right(v).as_ref())
            }
            (_, BlockKind::LowRank(_)) => {
                let Some(b) = self.store.low_rank_leaf(right) else {
                    return Ok(());
                };
                let (u, v) = b.as_ref().factors();
                add(left_times(u).as_ref(), v)
            }
            (BlockKind::Dense, BlockKind::Dense) => {
                let (Some(a), Some(b)) =
                    (self.store.dense_leaf(left), self.store.dense_leaf(right))
                else {
                    return Ok(());
                };
                add(a.as_ref(), b.as_ref().t())
            }
            (BlockKind::Dense, BlockKind::Split) if rows <= inner => {
                let Some(a) = self.store.dense_leaf(left) else {
                    return Ok(());
                };
                add(
                    Mat::identity(rows).as_ref(),
                    times_right(a.as_ref().t()).as_ref(),
                )
            }
            (BlockKind::Dense, BlockKind::Split) => {
                let Some(a) = self.store.dense_leaf(left) else {
                    return Ok(());
                };
                add(a.as_ref(), dense_of(right, true, cols, inner).as_ref())
            }
            (BlockKind::Split, BlockKind::Dense) if cols <= inner => {
                let Some(b) = self.store.dense_leaf(right) else {
                    return Ok(());
                };
                add(
                    left_times(b.as_ref()).as_ref(),
                    Mat::identity(cols).as_ref(),
                )
            }
            (BlockKind::Split, BlockKind::Dense) => {
                let Some(b) = self.store.dense_leaf(right) else {
                    return Ok(());
                };
                add(dense_of(left, false, rows, inner).as_ref(), b.as_ref().t())
            }
            (BlockKind::Split, BlockKind::Split) => add(
                dense_of(left, false, rows, inner).as_ref(),
                dense_of(right, true, cols, inner).as_ref(),
            ),
        }
    }
}

pub(super) trait ElimKernel<T: Scalar, P, S: FactorStore<T>>: Sync {
    fn plan(&self) -> &Plan<'_>;
    fn store(&self) -> &S;
    fn work(&self) -> &ElimWork<T, P>;
    fn bound(&self) -> Bound;
    fn product(
        &self,
        into: usize,
        left: usize,
        diag: usize,
        right: usize,
    ) -> Result<(), RslabError>;
    fn factor_leaf(&self, entries: Mat<T>) -> Option<(P, usize)>;
    fn solve_leaf(&self, side: Side, pivot: usize, held: &mut Leaf<T>) -> Result<(), RslabError>;
}

pub(super) fn execute_plan<T: Scalar, P, S: FactorStore<T>, K: ElimKernel<T, P, S>>(
    kernel: &K,
    barriers: &[bool],
) -> Result<(), RslabError> {
    let plan = kernel.plan();
    run_graph_ops(
        plan.ops.len(),
        || plan.graph_with_barriers(barriers),
        |at| {
            kernel.work().run_op(
                (plan, kernel.store(), kernel.bound()),
                plan.ops[at],
                |into, left, diag, right| kernel.product(into, left, diag, right),
                |entries| kernel.factor_leaf(entries),
                |side, pivot, held| kernel.solve_leaf(side, pivot, held),
            )
        },
    )
}

impl<T: Scalar, S: FactorStore<T>> ElimKernel<T, Lu<T>, S> for Elimination<'_, T, S> {
    fn plan(&self) -> &Plan<'_> {
        self.plan
    }
    fn store(&self) -> &S {
        self.store
    }
    fn work(&self) -> &ElimWork<T, Lu<T>> {
        &self.work
    }
    fn bound(&self) -> Bound {
        self.bound
    }
    fn product(&self, into: usize, left: usize, _: usize, right: usize) -> Result<(), RslabError> {
        self.product(into, left, right)
    }
    fn factor_leaf(&self, entries: Mat<T>) -> Option<(Lu<T>, usize)> {
        Lu::factor_raising(entries, self.floor)
    }
    fn solve_leaf(&self, side: Side, pivot: usize, held: &mut Leaf<T>) -> Result<(), RslabError> {
        let (pass, target) = match (held, side) {
            (Leaf::Dense(entries), Side::Lower) => (Sweep::Forward, entries.as_mut()),
            (Leaf::LowRank(block), Side::Lower) => (Sweep::Forward, block.factors_mut().0),
            (Leaf::Dense(entries), Side::Upper) => {
                (Sweep::BackwardTransposed, entries.as_mut().t())
            }
            (Leaf::LowRank(block), Side::Upper) => {
                (Sweep::BackwardTransposed, block.factors_mut().1)
            }
        };
        sweep_leaf_target(self.plan.nodes, pivot, target, |group| {
            self.sweep_pivot(pivot, pass, group)
        })
    }
}

pub(super) struct ElimWork<T, P> {
    pub(super) pivots: Vec<OnceLock<P>>,
    pub(super) sums: SumTable<T>,
    pub(super) raised: AtomicUsize,
}

impl<T: Scalar, P> ElimWork<T, P> {
    pub(super) fn for_plan(plan: &Plan<'_>, leaf_count: usize) -> Self {
        let dims = plan
            .spots
            .iter()
            .map(|s| (s.rows as usize, s.cols as usize))
            .collect();
        ElimWork {
            pivots: (0..leaf_count).map(|_| OnceLock::new()).collect(),
            sums: SumTable::new(dims),
            raised: AtomicUsize::new(0),
        }
    }

    pub(super) fn run_op<S: FactorStore<T>>(
        &self,
        (plan, store, bound): (&Plan<'_>, &S, Bound),
        op: Op,
        product: impl FnOnce(usize, usize, usize, usize) -> Result<(), RslabError>,
        factor: impl FnOnce(Mat<T>) -> Option<(P, usize)>,
        solve: impl FnOnce(Side, usize, &mut Leaf<T>) -> Result<(), RslabError>,
    ) -> Result<(), RslabError> {
        match op {
            Op::Settle { at, kids } => self.sums.settle(at as usize, kids as usize, bound),
            Op::PushTo {
                from,
                into,
                row,
                col,
            } => self.sums.push_to(
                from as usize,
                into as usize,
                (row as usize, col as usize),
                bound,
            ),
            Op::Merge(at) => {
                let at = at as usize;
                self.sums.merge(at, plan.spot_places(at), bound)
            }
            Op::Product {
                into,
                left,
                diag,
                right,
            } => {
                let _s = rsprobe::scope!(TRACE, "product");
                product(into as usize, left as usize, diag as usize, right as usize)
            }
            Op::Combine { into, src } => self.sums.combine(into as usize, src as usize, bound),
            Op::Done(at) => store.finish_done(at as usize),
            Op::Factor { at, leaf } => {
                let _s = rsprobe::scope!(TRACE, "leaf");
                let (at, leaf) = (at as usize, leaf as usize);
                let mut held = store.take_for_factor(leaf)?;
                if let Some(sum) = self.sums.take(at) {
                    sum.add_to(&mut held, bound)?;
                }
                factor_dense_leaf(held, &self.raised, &self.pivots[leaf], factor)
            }
            Op::Solve {
                side,
                pivot,
                block,
                leaf,
            } => {
                let _s = rsprobe::scope!(TRACE, "solve");
                let (pivot, block, leaf) = (pivot as usize, block as usize, leaf as usize);
                let mut held = store.take_for_solve(leaf, bound)?;
                if let Some(sum) = self.sums.take(block) {
                    sum.add_to(&mut held, bound)?;
                }
                {
                    let _s = rsprobe::scope!(TRACE, "sweep");
                    solve(side, pivot, &mut held)?;
                }
                store.finish_solve(block, leaf, held)
            }
        }
    }
}

pub(super) type Pivots<T> = Vec<OnceLock<Lu<T>>>;

pub(super) fn run_elimination<T: Scalar, S: FactorStore<T>>(
    plan: &Plan<'_>,
    store: &S,
    barriers: &[bool],
    bound: Bound,
    floor: f64,
) -> Result<(Pivots<T>, usize), RslabError> {
    let elim = Elimination {
        plan,
        store,
        work: ElimWork::for_plan(plan, store.leaf_count()),
        bound,
        floor,
    };
    execute_plan(&elim, barriers)?;
    let raised = elim.work.raised.into_inner();
    Ok((elim.work.pivots, raised))
}

/// The LU factorization of an [`HMatrix`] at a truncation tolerance
/// ([`HMatrix::lu`]): a [`Preconditioner`] for the Krylov solvers, and at a
/// tolerance near the rounding of the scalar a direct solver.
pub struct HLu<T> {
    pub(super) inner: FactorBlocks<T, Lu<T>>,
}

pub(super) struct FactorInput<T> {
    pub(super) order: Vec<usize>,
    pub(super) position: Vec<usize>,
    pub(super) nodes: Vec<Node>,
    pub(super) leaves: Vec<Leaf<T>>,
    pub(super) places: Vec<Place>,
    pub(super) bound: Bound,
}

impl<T: Scalar> HMatrix<T> {
    pub(super) fn borrow_leaves(
        &self,
        expected_mirrored: bool,
        tol: f64,
    ) -> Result<FactorInput<T>, RslabError> {
        let (bound, entries) = self.prepare_factor(expected_mirrored, tol)?;
        let leaves = self.copy_truncated_leaves(bound, entries)?;
        Ok(FactorInput {
            order: self.order.clone(),
            position: self.position.clone(),
            nodes: self.nodes.clone(),
            leaves,
            places: self.places.clone(),
            bound,
        })
    }

    pub(super) fn take_leaves(
        self,
        expected_mirrored: bool,
        tol: f64,
    ) -> Result<FactorInput<T>, RslabError> {
        let (bound, entries) = self.prepare_factor(expected_mirrored, tol)?;
        let leaves = cut_owned_leaves(self.leaves, bound, entries)?;
        Ok(FactorInput {
            order: self.order,
            position: self.position,
            nodes: self.nodes,
            leaves,
            places: self.places,
            bound,
        })
    }

    fn prepare_factor(
        &self,
        expected_mirrored: bool,
        tol: f64,
    ) -> Result<(Bound, Work<'static>), RslabError> {
        if self.mirrored != expected_mirrored || self.nodes.is_empty() {
            let msg = if expected_mirrored {
                "LDL^T takes a symmetric HMatrix built with build_symmetric"
            } else {
                "the LU takes a square matrix on one tree that holds every block"
            };
            return Err(RslabError::InvalidInput(msg.into()));
        }
        Ok(self.diagonal_bound(tol))
    }

    /// The LU factorization of the matrix in its blocks. The updates of a
    /// block are gathered as a sum of low-rank terms. A block of the matrix,
    /// a sum of updates and a block that takes its sum each drop the
    /// singular values of at most `tol` times the scale of the diagonal of
    /// the matrix, which is the Frobenius norm of its diagonal leaves over
    /// the square root of its order: the root mean square of the singular
    /// values of the blocks that the pivots come from. The factors are
    /// therefore accurate to `tol` against the diagonal of the matrix and
    /// not against each block: a block far weaker than the diagonal keeps
    /// less rank than its own entries call for, down to none. A smaller
    /// tolerance gives factors of higher ranks that are closer to those of
    /// the matrix, and a tolerance of zero drops nothing.
    ///
    /// The elimination runs on the current workers ([`rspool`]),
    /// and its factors do not depend on their number. The matrix itself is
    /// kept, so the factors take their memory beside it; [`into_lu`] gives
    /// the same factors in the memory of the matrix.
    ///
    /// A pivot of a diagonal leaf whose magnitude is at most `floor` is
    /// raised to `floor` in its own direction, which gives the factors of a
    /// matrix perturbed in that pivot ([`HLu::raised`] counts them). The
    /// floor is on the scale of the entries of the matrix; one of zero
    /// raises nothing.
    ///
    /// Fails with [`RslabError::NumericallyRankDeficient`] where a diagonal
    /// leaf has a pivot that is zero under a floor of zero, with
    /// [`RslabError::InvalidInput`] where the block of a cluster with itself
    /// is of low rank or the matrix holds a triangle alone or lies between
    /// two trees ([`HMatrix::build_symmetric`], [`HMatrix::build_between`]),
    /// and with [`RslabError::NotConverged`]
    /// where a truncation meets entries that are not finite.
    ///
    /// [`into_lu`]: Self::into_lu
    pub fn lu(&self, tol: f64, floor: f64) -> Result<HLu<T>, RslabError> {
        let _s = rsprobe::scope!("hlu");
        eliminated(self.borrow_leaves(false, tol)?, floor)
    }

    /// The LU factorization of [`lu`](Self::lu) in the memory of the
    /// matrix, which it takes: no block is held twice.
    pub fn into_lu(self, tol: f64, floor: f64) -> Result<HLu<T>, RslabError> {
        let _s = rsprobe::scope!("hlu");
        eliminated(self.take_leaves(false, tol)?, floor)
    }

    pub(super) fn copy_truncated_leaves(
        &self,
        bound: Bound,
        entries: Work<'static>,
    ) -> Result<Vec<Leaf<T>>, RslabError> {
        let _s = rsprobe::scope!(DEBUG, "copy");
        let mut order: Vec<usize> = (0..self.leaves.len()).collect();
        order.sort_unstable_by_key(|&at| {
            let leaf = &self.leaves[at];
            std::cmp::Reverse(low_rank_truncation_work(
                leaf.rows(),
                leaf.cols(),
                leaf.rank(),
            ))
        });
        let cut = map(order.len(), entries, |idx| {
            let leaf = order[idx];
            let out = match &self.leaves[leaf] {
                Held::Full(Leaf::LowRank(block)) => Leaf::LowRank(block.truncated_copy(bound)?),
                Held::Full(Leaf::Dense(entries)) => Leaf::Dense(entries.clone()),
                Held::Low(_) => cut_held(self.leaves[leaf].clone(), bound)?,
            };
            Ok((leaf, out))
        });
        reorder_leaves(self.leaves.len(), cut)
    }
}

fn reorder_leaves<T>(
    n: usize,
    items: impl IntoIterator<Item = Result<(usize, Leaf<T>), RslabError>>,
) -> Result<Vec<Leaf<T>>, RslabError> {
    let mut slots: Vec<Option<Leaf<T>>> = (0..n).map(|_| None).collect();
    for item in items {
        let (at, leaf) = item?;
        slots[at] = Some(leaf);
    }
    Ok(slots.into_iter().flatten().collect())
}

pub(super) fn cut_owned_leaves<T: Scalar>(
    leaves: Vec<Held<T>>,
    bound: Bound,
    entries: Work<'static>,
) -> Result<Vec<Leaf<T>>, RslabError> {
    let _s = rsprobe::scope!(DEBUG, "cut");
    let n = leaves.len();
    let mut indexed: Vec<(usize, Held<T>)> = leaves.into_iter().enumerate().collect();
    indexed.sort_unstable_by_key(|(_, leaf)| {
        std::cmp::Reverse(low_rank_truncation_work(
            leaf.rows(),
            leaf.cols(),
            leaf.rank(),
        ))
    });
    let cut = map_owned(indexed, entries, |(at, held)| {
        Ok((at, cut_held(held, bound)?))
    });
    reorder_leaves(n, cut)
}

pub(super) fn cut_held<T: Scalar>(held: Held<T>, bound: Bound) -> Result<Leaf<T>, RslabError> {
    let mut leaf = held.full();
    if let Leaf::LowRank(block) = &mut leaf {
        block.truncate_to(bound)?;
    }
    Ok(leaf)
}

impl<T: Scalar> HMatrix<T> {
    pub(super) fn diagonal_bound(&self, tol: f64) -> (Bound, Work<'static>) {
        let entries = Work::of(self.stored() as f64, COPY_RATE.of::<T>());
        let _s = rsprobe::scope!(DEBUG, "scale");
        let (mut diagonal, mut open) = (Vec::new(), vec![0]);
        while let Some(at) = open.pop() {
            match self.nodes.get(at).map(|node| node.kind) {
                Some(Kind::Leaf(leaf)) => diagonal.push(leaf),
                Some(Kind::Split(kids)) => open.extend([kids[0], kids[3]]),
                Some(Kind::SymSplit(kids)) => open.extend([kids[0], kids[2]]),
                None => {}
            }
        }
        let norms = map(diagonal.len(), entries, |at| {
            let leaf = diagonal[at];
            match &self.leaves[leaf] {
                Held::Full(l) => l.frobenius(),
                Held::Low(_) => self.leaves[leaf].clone().full().frobenius(),
            }
        });
        let squares: f64 = norms.iter().map(|norm| norm * norm).sum();
        let bound = Bound::Absolute(tol * (squares / self.order.len().max(1) as f64).sqrt());
        (bound, entries)
    }
}

pub(super) fn collect_leaves(nodes: &[Node], at: usize, out: &mut Vec<usize>) {
    match nodes[at].kind {
        Kind::Leaf(leaf) => out.push(leaf),
        Kind::Split(kids) => {
            for kid in kids {
                collect_leaves(nodes, kid, out);
            }
        }
        Kind::SymSplit(kids) => {
            for kid in kids {
                collect_leaves(nodes, kid, out);
            }
        }
    }
}

pub(super) fn for_each_off_diag_coupling(
    nodes: &[Node],
    mut f: impl FnMut(usize, usize, (usize, usize), bool),
) {
    let mut stack = vec![(0usize, 0usize, 0usize)];
    while let Some((at, row0, col0)) = stack.pop() {
        let parent_stored = nodes[at].stored;
        match nodes[at].kind {
            Kind::Split(kids) => {
                let r0 = nodes[kids[0]].rows;
                let c0 = nodes[kids[0]].cols;
                f(kids[2], parent_stored, (row0 + r0, col0), false);
                f(kids[1], parent_stored, (row0, col0 + c0), true);
                stack.push((kids[0], row0, col0));
                stack.push((kids[3], row0 + r0, col0 + c0));
            }
            Kind::SymSplit([first, upper, second]) => {
                let r0 = nodes[first].rows;
                f(upper, parent_stored, (row0, col0 + r0), true);
                stack.push((first, row0, col0));
                stack.push((second, row0 + r0, col0 + r0));
            }
            Kind::Leaf(_) => {}
        }
    }
}

pub(super) fn build_coupling_schedules<T: Scalar>(
    nodes: &[Node],
    places: &[Place],
    leaves: &[Leaf<T>],
) -> Vec<[Option<Box<Schedule>>; 2]> {
    let mut schedules: Vec<[Option<Box<Schedule>>; 2]> =
        (0..nodes.len()).map(|_| [None, None]).collect();
    let mut subset = Vec::new();
    for_each_off_diag_coupling(nodes, |coupling, parent_stored, origin, need_transposed| {
        let stored = nodes[coupling].stored;
        let unreachable = parent_stored <= SWEEP_GROUP_SCALARS
            && stored.saturating_mul(SWEEP_GROUP_COLS) < COUPLING_SCHEDULE_MIN_SCALARS;
        if !unreachable && matches!(nodes[coupling].kind, Kind::Split(_)) && stored > 0 {
            subset.clear();
            collect_leaves(nodes, coupling, &mut subset);
            let normal =
                Schedule::for_leaves(nodes[coupling].rows, origin, places, leaves, &subset, false);
            if normal.slabs_len() > 1 {
                schedules[coupling][0] = Some(Box::new(normal));
            }
            if need_transposed {
                let transposed = Schedule::for_leaves(
                    nodes[coupling].cols,
                    (origin.1, origin.0),
                    places,
                    leaves,
                    &subset,
                    true,
                );
                if transposed.slabs_len() > 1 {
                    schedules[coupling][1] = Some(Box::new(transposed));
                }
            }
        }
    });
    schedules
}

pub(super) fn update_node_stored<T: Scalar, P>(
    nodes: &mut [Node],
    leaves: &[Leaf<T>],
    pivots: &[OnceLock<P>],
    pivot_stored: impl Fn(&P) -> usize,
) {
    for at in (0..nodes.len()).rev() {
        nodes[at].stored = match nodes[at].kind {
            Kind::Leaf(leaf) => pivots[leaf]
                .get()
                .map_or_else(|| leaves[leaf].stored(), &pivot_stored),
            Kind::Split(kids) => kids.iter().map(|&kid| nodes[kid].stored).sum(),
            Kind::SymSplit(kids) => kids.iter().map(|&kid| nodes[kid].stored).sum(),
        };
    }
}

pub(super) fn run_h1_elimination<T: Scalar, P: Send + Sync>(
    input: FactorInput<T>,
    pivot_stored: impl Fn(&P) -> usize,
    eliminate: impl FnOnce(&H1Store<'_, T>, Bound) -> Result<(Vec<OnceLock<P>>, usize), RslabError>,
) -> Result<(FactorBlocks<T, P>, Vec<usize>), RslabError> {
    let FactorInput {
        order,
        position,
        nodes,
        leaves,
        places,
        bound,
    } = input;
    let (leaves, pivots, raised) = {
        let store = H1Store {
            nodes: &nodes,
            leaves: Ordered::new(leaves),
        };
        let (pivots, raised) = eliminate(&store, bound)?;
        (store.leaves.into_inner(), pivots, raised)
    };
    let inner = FactorBlocks::finish(order, nodes, leaves, places, pivots, raised, pivot_stored);
    Ok((inner, position))
}

fn eliminated<T: Scalar>(input: FactorInput<T>, floor: f64) -> Result<HLu<T>, RslabError> {
    let (inner, _) = run_h1_elimination(
        input,
        |lu: &Lu<T>| lu.n() * lu.n(),
        |store, bound| {
            let plan = {
                let _s = rsprobe::scope!(DEBUG, "plan");
                Plan::new(store.nodes)?
            };
            run_elimination(&plan, store, &[], bound, floor)
        },
    )?;
    Ok(HLu { inner })
}

impl<T: Scalar> HLu<T> {
    /// The scalars the factors hold.
    pub fn stored(&self) -> usize {
        self.inner.stored(|lu| lu.n() * lu.n())
    }

    /// The pivots that the factorization raised to its floor.
    pub fn raised(&self) -> usize {
        self.inner.raised
    }

    /// The largest rank of a low-rank block of the factors.
    pub fn max_rank(&self) -> usize {
        self.inner.max_rank()
    }
}

impl<T: Scalar, P: FactorPasses<T> + LeafSweep<T, P::Pass>> Preconditioner<T>
    for FactorBlocks<T, P>
{
    fn apply(&self, r: &[T], z: &mut [T]) -> Result<(), RslabError> {
        self.apply_block_same(r, z, 1, self.order.len(), None, false)
    }

    fn apply_block(&self, r: &[T], z: &mut [T], s: usize, n: usize) -> Result<(), RslabError> {
        self.apply_block_same(r, z, s, n, None, false)
    }

    fn apply_block_scaled(
        &self,
        (r, z): (&[T], &mut [T]),
        (s, n): (usize, usize),
        mode: ApplyMode<'_>,
    ) -> Option<Result<(), RslabError>> {
        Some(self.apply_block_same(r, z, s, n, mode.scale, mode.add))
    }

    fn apply_block_converted<H: Scalar<Low = T>>(
        &self,
        vecs: (&[H], &mut [H]),
        dims: (usize, usize),
        mode: ApplyMode<'_>,
    ) -> Option<Result<(), RslabError>> {
        Some(self.apply_block_wide(vecs, dims, (mode.scale, mode.add)))
    }
}

impl<T: Scalar> Preconditioner<T> for HLu<T> {
    fn apply(&self, r: &[T], z: &mut [T]) -> Result<(), RslabError> {
        self.inner.apply(r, z)
    }

    fn apply_block(&self, r: &[T], z: &mut [T], s: usize, n: usize) -> Result<(), RslabError> {
        self.inner.apply_block(r, z, s, n)
    }

    fn apply_block_scaled(
        &self,
        vecs: (&[T], &mut [T]),
        dims: (usize, usize),
        mode: ApplyMode<'_>,
    ) -> Option<Result<(), RslabError>> {
        self.inner.apply_block_scaled(vecs, dims, mode)
    }

    fn apply_block_converted<H: Scalar<Low = T>>(
        &self,
        vecs: (&[H], &mut [H]),
        dims: (usize, usize),
        mode: ApplyMode<'_>,
    ) -> Option<Result<(), RslabError>> {
        self.inner.apply_block_converted(vecs, dims, mode)
    }
}
