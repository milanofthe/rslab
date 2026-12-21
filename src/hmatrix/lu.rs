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
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::constants::{COUPLING_SCHEDULE_MIN_SCALARS, SWEEP_GROUP_COLS, SWEEP_GROUP_SCALARS};
use crate::dense::lu::Lu;
use crate::dense::mat::{Mat, MatMut, MatRef};
use crate::dense::qr::Bound;
use crate::error::RslabError;
use crate::numeric::krylov::Preconditioner;
use crate::parallel::Ordered;
use crate::scalar::Scalar;
use rspool::{chunks_mut, map, map_owned, threads, Work};

use super::low_rank::LowRank;
use super::matrix::{
    apply_precond_block, Blocks, HMatrix, Held, Kind, Leaf, Leaves, Node, APPLY_RATE, COPY_RATE,
};
use super::plan::{Op, Plan, Side};
use super::product::{Place, Schedule};
use super::sum::Sum;

fn lock<X>(held: &Mutex<X>) -> MutexGuard<'_, X> {
    held.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy)]
enum Sweep {
    Forward,
    Backward,
    BackwardTransposed,
}

struct Scheduled<'a, T> {
    places: &'a [Place],
    leaves: &'a [Leaf<T>],
    schedules: &'a [Option<Box<Schedule>>],
}

impl<T> Clone for Scheduled<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Scheduled<'_, T> {}

struct Factors<'a, T, L: ?Sized> {
    blocks: Blocks<'a, L>,
    pivots: &'a [OnceLock<Lu<T>>],
    apply: Option<Scheduled<'a, T>>,
    grouped: bool,
}

impl<T, L: ?Sized> Clone for Factors<'_, T, L> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, L: ?Sized> Copy for Factors<'_, T, L> {}

fn sweep_node<T: Scalar>(
    nodes: &[Node],
    pivots: &[OnceLock<Lu<T>>],
    at: usize,
    pass: Sweep,
    x: MatMut<'_, T>,
    mut recurse: impl FnMut(usize, Sweep, MatMut<'_, T>) -> Result<(), RslabError>,
    apply_coupling: impl FnOnce(usize, bool, MatRef<'_, T>, MatMut<'_, T>),
) -> Result<(), RslabError> {
    let kids = match nodes[at].kind {
        Kind::Leaf(leaf) => {
            let lu = pivots[leaf].get().ok_or_else(|| {
                RslabError::InvalidInput("a solve with a leaf that is not factored".to_string())
            })?;
            match pass {
                Sweep::Forward => lu.forward(x),
                Sweep::Backward => lu.backward(x),
                Sweep::BackwardTransposed => lu.backward_transposed(x),
            }
            return Ok(());
        }
        Kind::Split(kids) => kids,
        Kind::SymSplit(_) => {
            return Err(RslabError::InvalidInput(
                "an unsymmetric LU sweep met a symmetric split".to_string(),
            ));
        }
    };
    let (x0, x1) = x.split_rows(nodes[kids[0]].rows);
    let (coupling, transposed) = match pass {
        Sweep::Forward => (kids[2], false),
        Sweep::Backward => (kids[1], false),
        Sweep::BackwardTransposed => (kids[1], true),
    };
    let ((before, mut solved), (after, mut open)) = match pass {
        Sweep::Backward => ((kids[3], x1), (kids[0], x0)),
        Sweep::Forward | Sweep::BackwardTransposed => ((kids[0], x0), (kids[3], x1)),
    };
    recurse(before, pass, solved.rb_mut())?;
    apply_coupling(coupling, transposed, solved.rb(), open.rb_mut());
    recurse(after, pass, open)
}

impl<T: Scalar, L: Leaves<T> + ?Sized> Factors<'_, T, L> {
    fn side_by_side(
        self,
        at: usize,
        pass: Sweep,
        mut x: MatMut<'_, T>,
        group: usize,
    ) -> Result<(), RslabError> {
        let cols = x.cols();
        let n_groups = cols.div_ceil(group);
        let mut groups = Vec::with_capacity(n_groups);
        for _ in 0..n_groups - 1 {
            let (left, right) = x.split_cols(group);
            groups.push(left);
            x = right;
        }
        groups.push(x);
        let alone = Factors {
            apply: None,
            grouped: false,
            ..self
        };
        let flops = (self.blocks.nodes[at].stored * cols) as f64;
        let failed = AtomicBool::new(false);
        let error: Mutex<Option<RslabError>> = Mutex::new(None);
        chunks_mut(
            &mut groups,
            1,
            Work::of(flops, APPLY_RATE.of::<T>()),
            |_, chunk| {
                for part in chunk {
                    if failed.load(Ordering::Relaxed) {
                        return;
                    }
                    if let Err(e) = alone.sweep(at, pass, part.rb_mut()) {
                        failed.store(true, Ordering::Relaxed);
                        lock(&error).get_or_insert(e);
                    }
                }
            },
        );
        match error.into_inner().unwrap_or_else(|e| e.into_inner()) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn sweep(self, at: usize, pass: Sweep, x: MatMut<'_, T>) -> Result<(), RslabError> {
        let small = self.blocks.nodes[at].stored <= SWEEP_GROUP_SCALARS;
        if self.grouped && small && x.cols() > SWEEP_GROUP_COLS {
            return self.side_by_side(at, pass, x, SWEEP_GROUP_COLS);
        }
        sweep_node(
            self.blocks.nodes,
            self.pivots,
            at,
            pass,
            x,
            |node, p, v| self.sweep(node, p, v),
            |coupling, transposed, solved, open| {
                if !transposed {
                    if let Some(sched) = self.apply {
                        let enough_work = self.blocks.nodes[coupling]
                            .stored
                            .saturating_mul(solved.cols())
                            >= COUPLING_SCHEDULE_MIN_SCALARS;
                        if enough_work {
                            if let Some(schedule) = sched.schedules[coupling].as_deref() {
                                schedule.apply_add(
                                    sched.places,
                                    sched.leaves,
                                    -T::one(),
                                    solved,
                                    open,
                                );
                                return;
                            }
                        }
                    }
                }
                self.blocks
                    .apply_add(coupling, transposed, -T::one(), solved, open);
            },
        )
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
    fn as_ref(&self) -> &LowRank<T> {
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

struct H1Store<'a, T> {
    nodes: &'a [Node],
    leaves: Ordered<Leaf<T>>,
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
    pivots: Vec<OnceLock<Lu<T>>>,
    sums: Vec<Mutex<Option<Box<Sum<T>>>>>,
    bound: Bound,
    floor: f64,
    raised: AtomicUsize,
}

impl<T: Scalar, S: FactorStore<T>> Elimination<'_, T, S> {
    fn taken(&self, at: usize) -> Option<Box<Sum<T>>> {
        lock(&self.sums[at]).take()
    }

    fn with_sum<R>(&self, at: usize, f: impl FnOnce(&mut Sum<T>) -> R) -> R {
        let spot = self.plan.spots[at];
        let mut held = lock(&self.sums[at]);
        let sum =
            held.get_or_insert_with(|| Box::new(Sum::zero(spot.rows as usize, spot.cols as usize)));
        f(sum)
    }

    fn sweep_pivot(&self, at: usize, pass: Sweep, x: MatMut<'_, T>) -> Result<(), RslabError> {
        sweep_node(
            self.plan.nodes,
            &self.pivots,
            at,
            pass,
            x,
            |node, p, v| self.sweep_pivot(node, p, v),
            |coupling, transposed, solved, open| {
                self.store
                    .apply_add(coupling, transposed, -T::one(), solved, open);
            },
        )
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
            self.with_sum(into, |sum| sum.add(-one, (0, 0), u, v, self.bound))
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

    fn run(&self, op: Op) -> Result<(), RslabError> {
        let plan = self.plan;
        let halves = |at: usize| {
            let kids = plan.spots[at].kids.map(|kids| plan.places(kids));
            kids.into_iter().flatten()
        };
        match op {
            Op::Push(at) => {
                let _s = rsprobe::scope!(TRACE, "push");
                let at = at as usize;
                let Some(mut whole) = self.taken(at) else {
                    return Ok(());
                };
                whole.settle(self.bound)?;
                for (kid, place) in halves(at) {
                    self.with_sum(kid, |sum| sum.add_part_of(&whole, place, self.bound))?;
                }
                Ok(())
            }
            Op::Merge(at) => {
                let _s = rsprobe::scope!(TRACE, "merge");
                let at = at as usize;
                for (kid, place) in halves(at) {
                    let Some(mut part) = self.taken(kid) else {
                        continue;
                    };
                    part.settle(self.bound)?;
                    self.with_sum(at, |sum| sum.add_part(&part, place, self.bound))?;
                }
                Ok(())
            }
            Op::Product { into, left, right } => {
                let _s = rsprobe::scope!(TRACE, "product");
                self.product(into as usize, left as usize, right as usize)
            }
            Op::Done(at) => self.store.finish_done(at as usize),
            Op::Factor { at, leaf } => {
                let _s = rsprobe::scope!(TRACE, "leaf");
                let (at, leaf) = (at as usize, leaf as usize);
                let mut held = self.store.take_for_factor(leaf)?;
                if let Some(sum) = self.taken(at) {
                    sum.add_to(&mut held, self.bound)?;
                }
                let Leaf::Dense(entries) = held else {
                    return Err(RslabError::InvalidInput(
                        "a block of a cluster with itself is admissible".to_string(),
                    ));
                };
                let (lu, raised) = Lu::factor_raising(entries, self.floor)
                    .ok_or(RslabError::NumericallyRankDeficient)?;
                self.raised.fetch_add(raised, Ordering::Relaxed);
                self.pivots[leaf].get_or_init(|| lu);
                Ok(())
            }
            Op::Solve {
                side,
                pivot,
                block,
                leaf,
            } => {
                let _s = rsprobe::scope!(TRACE, "solve");
                let (pivot, block, leaf) = (pivot as usize, block as usize, leaf as usize);
                let mut held = self.store.take_for_solve(leaf, self.bound)?;
                if let Some(sum) = self.taken(block) {
                    sum.add_to(&mut held, self.bound)?;
                }
                {
                    let _s = rsprobe::scope!(TRACE, "sweep");
                    match (&mut held, side) {
                        (Leaf::Dense(entries), Side::Lower) => {
                            self.sweep_pivot(pivot, Sweep::Forward, entries.as_mut())?;
                        }
                        (Leaf::LowRank(block), Side::Lower) => {
                            self.sweep_pivot(pivot, Sweep::Forward, block.factors_mut().0)?;
                        }
                        (Leaf::Dense(entries), Side::Upper) => {
                            self.sweep_pivot(
                                pivot,
                                Sweep::BackwardTransposed,
                                entries.as_mut().t(),
                            )?;
                        }
                        (Leaf::LowRank(block), Side::Upper) => {
                            self.sweep_pivot(
                                pivot,
                                Sweep::BackwardTransposed,
                                block.factors_mut().1,
                            )?;
                        }
                    }
                }
                self.store.finish_solve(block, leaf, held)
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
    let work = Elimination {
        plan,
        store,
        pivots: (0..store.leaf_count()).map(|_| OnceLock::new()).collect(),
        sums: (0..plan.spots.len()).map(|_| Mutex::new(None)).collect(),
        bound,
        floor,
        raised: AtomicUsize::new(0),
    };
    if threads() == 1 {
        plan.ops.iter().try_for_each(|&op| work.run(op))?;
    } else {
        let graph = {
            let _s = rsprobe::scope!(DEBUG, "graph");
            plan.graph_with_barriers(barriers)
        };
        let (failed, error) = (AtomicBool::new(false), Mutex::new(None));
        let probed = rsprobe::active!(DEBUG);
        let took: Vec<AtomicU64> = if probed {
            plan.ops.iter().map(|_| AtomicU64::new(0)).collect()
        } else {
            Vec::new()
        };
        graph.run(&|at| {
            if failed.load(Ordering::Relaxed) {
                return;
            }
            let started = probed.then(rsprobe::Instant::now);
            if let Err(e) = work.run(plan.ops[at]) {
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
    let raised = work.raised.into_inner();
    Ok((work.pivots, raised))
}

/// The LU factorization of an [`HMatrix`] at a truncation tolerance
/// ([`HMatrix::lu`]): a [`Preconditioner`] for the Krylov solvers, and at a
/// tolerance near the rounding of the scalar a direct solver.
pub struct HLu<T> {
    pub(super) order: Vec<usize>,
    pub(super) nodes: Vec<Node>,
    pub(super) leaves: Vec<Leaf<T>>,
    pub(super) places: Vec<Place>,
    pub(super) schedules: Vec<Option<Box<Schedule>>>,
    pub(super) pivots: Vec<OnceLock<Lu<T>>>,
    pub(super) raised: usize,
}

impl<T: Scalar> HMatrix<T> {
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
        let (bound, entries) = self.lu_setup(tol)?;
        let leaves = {
            let _s = rsprobe::scope!(DEBUG, "copy");
            let cut = map(self.leaves.len(), entries, |leaf| {
                match &self.leaves[leaf] {
                    Held::Full(Leaf::LowRank(block)) => {
                        Ok(Leaf::LowRank(block.truncated_copy(bound)?))
                    }
                    Held::Full(Leaf::Dense(entries)) => Ok(Leaf::Dense(entries.clone())),
                    Held::Low(_) => cut_held(self.leaves[leaf].clone(), bound),
                }
            });
            cut.into_iter().collect::<Result<Vec<_>, RslabError>>()?
        };
        eliminated(
            self.order.clone(),
            self.nodes.clone(),
            leaves,
            self.places.clone(),
            bound,
            floor,
        )
    }

    /// The LU factorization of [`lu`](Self::lu) in the memory of the
    /// matrix, which it takes: no block is held twice.
    pub fn into_lu(self, tol: f64, floor: f64) -> Result<HLu<T>, RslabError> {
        let _s = rsprobe::scope!("hlu");
        let (bound, entries) = self.lu_setup(tol)?;
        let leaves = {
            let _s = rsprobe::scope!(DEBUG, "cut");
            let cut = map_owned(self.leaves, entries, |held| cut_held(held, bound));
            cut.into_iter().collect::<Result<Vec<_>, RslabError>>()?
        };
        eliminated(self.order, self.nodes, leaves, self.places, bound, floor)
    }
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

    fn lu_setup(&self, tol: f64) -> Result<(Bound, Work<'static>), RslabError> {
        self.holds_every_block()?;
        Ok(self.diagonal_bound(tol))
    }

    fn holds_every_block(&self) -> Result<(), RslabError> {
        if self.mirrored || self.nodes.is_empty() {
            return Err(RslabError::InvalidInput(
                "the LU takes a square matrix on one tree that holds every block".into(),
            ));
        }
        Ok(())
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

pub(super) fn for_each_off_diag_coupling(nodes: &[Node], mut f: impl FnMut(usize, (usize, usize))) {
    let mut stack = vec![(0usize, 0usize, 0usize)];
    while let Some((at, row0, col0)) = stack.pop() {
        let Kind::Split(kids) = nodes[at].kind else {
            continue;
        };
        let r0 = nodes[kids[0]].rows;
        let c0 = nodes[kids[0]].cols;
        f(kids[2], (row0 + r0, col0));
        f(kids[1], (row0, col0 + c0));
        stack.push((kids[0], row0, col0));
        stack.push((kids[3], row0 + r0, col0 + c0));
    }
}

fn build_coupling_schedules<T: Scalar>(
    nodes: &[Node],
    places: &[Place],
    leaves: &[Leaf<T>],
) -> Vec<Option<Box<Schedule>>> {
    let mut schedules: Vec<Option<Box<Schedule>>> = (0..nodes.len()).map(|_| None).collect();
    let mut subset = Vec::new();
    for_each_off_diag_coupling(nodes, |coupling, origin| {
        if matches!(nodes[coupling].kind, Kind::Split(_)) && nodes[coupling].stored > 0 {
            subset.clear();
            collect_leaves(nodes, coupling, &mut subset);
            let sched = Schedule::for_leaves(nodes[coupling].rows, origin, places, leaves, &subset);
            if sched.slabs_len() > 1 {
                schedules[coupling] = Some(Box::new(sched));
            }
        }
    });
    schedules
}

fn eliminated<T: Scalar>(
    order: Vec<usize>,
    mut nodes: Vec<Node>,
    leaves: Vec<Leaf<T>>,
    places: Vec<Place>,
    bound: Bound,
    floor: f64,
) -> Result<HLu<T>, RslabError> {
    let (leaves, pivots, raised) = {
        let plan = {
            let _s = rsprobe::scope!(DEBUG, "plan");
            Plan::new(&nodes)?
        };
        let store = H1Store {
            nodes: &nodes,
            leaves: Ordered::new(leaves),
        };
        let (pivots, raised) = run_elimination(&plan, &store, &[], bound, floor)?;
        (store.leaves.into_inner(), pivots, raised)
    };
    for at in (0..nodes.len()).rev() {
        nodes[at].stored = match nodes[at].kind {
            Kind::Leaf(leaf) => pivots[leaf]
                .get()
                .map_or_else(|| leaves[leaf].stored(), |lu| lu.n() * lu.n()),
            Kind::Split(kids) => kids.iter().map(|&kid| nodes[kid].stored).sum(),
            Kind::SymSplit(kids) => kids.iter().map(|&kid| nodes[kid].stored).sum(),
        };
    }
    let schedules = build_coupling_schedules(&nodes, &places, &leaves);
    let hlu = HLu {
        order,
        nodes,
        leaves,
        places,
        schedules,
        pivots,
        raised,
    };
    rsprobe::max!(DEBUG, "max_rank", hlu.max_rank());
    Ok(hlu)
}

impl<T: Scalar> HLu<T> {
    /// The scalars the factors hold.
    pub fn stored(&self) -> usize {
        let pivots = self.pivots.iter().filter_map(OnceLock::get);
        self.leaves.iter().map(Leaf::stored).sum::<usize>()
            + pivots.map(|lu| lu.n() * lu.n()).sum::<usize>()
    }

    /// The pivots that the factorization raised to its floor.
    pub fn raised(&self) -> usize {
        self.raised
    }

    /// The largest rank of a low-rank block of the factors.
    pub fn max_rank(&self) -> usize {
        self.leaves.iter().map(Leaf::rank).max().unwrap_or(0)
    }
}

impl<T: Scalar> Preconditioner<T> for HLu<T> {
    fn apply(&self, r: &[T], z: &mut [T]) -> Result<(), RslabError> {
        self.apply_block(r, z, 1, self.order.len())
    }

    fn apply_block(&self, r: &[T], z: &mut [T], s: usize, n: usize) -> Result<(), RslabError> {
        let _s = rsprobe::scope!("hlu_apply");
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
            }),
            grouped: true,
        };
        apply_precond_block(&self.order, r, z, s, n, |x| {
            factors.sweep(0, Sweep::Forward, x.as_mut())?;
            factors.sweep(0, Sweep::Backward, x.as_mut())
        })
    }
}
