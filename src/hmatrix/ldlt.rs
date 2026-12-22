//! Symmetric and complex-symmetric LDL^T factorization of a hierarchical
//! matrix (`A = L D L^T`, without conjugation), storing only the upper
//! triangle of the block tree and Bunch-Kaufman 1x1 / 2x2 diagonal leaves.
//!
//! At every symmetric split `[[A00, A01], [A01^T, A11]]`:
//! 1. Factor `A00 = L00 D0 L00^T`.
//! 2. Solve the single off-diagonal block `U01 = D0^{-1} L00^{-1} A01`.
//! 3. Update only the upper triangle of `A11` by `-U01^T D0 U01`.
//!
//! Every Schur and triangular-solve update has the single form
//! `into -= left^T D_diag right`, run on the current [`rspool`] workers in
//! DAG order so the factors are independent of the thread count.
//! <https://github.com/milanofthe/rslab/issues/452>

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::dense::ldlt::Ldlt;
use crate::dense::mat::{Mat, MatMut, MatRef};
use crate::dense::qr::Bound;
use crate::error::RslabError;
use crate::numeric::krylov::Preconditioner;
use crate::parallel::Ordered;
use crate::scalar::Scalar;
use rspool::{map, scope, Spawn, Work};

use super::low_rank::LowRank;
use super::lu::{
    execute_plan, leaf_pivot, lock, run_h1_elimination, sweep_store, BlockKind, ElimKernel,
    ElimWork, FactorBlocks, FactorInput, FactorStore, H1Store, LeafSweep, SplitPlan, SumTable,
    SweepRule, SweepState,
};
use super::matrix::{Blocks, HMatrix, Kind, Leaf, Leaves, Node, APPLY_RATE};
use super::plan::{for_each_quad, Op, Plan, Side, NONE};
use super::sum::Sum;

#[derive(Clone, Copy)]
enum SymSweep {
    Forward,
    Diagonal,
    Backward,
}

type Pending = Vec<(usize, usize, usize)>;

fn build_sym_plan(nodes: &[Node]) -> Result<Plan<'_>, RslabError> {
    let mut plan = Plan::empty(nodes);
    plan_ldlt(&mut plan, 0, Vec::new(), NONE, NONE)?;
    Ok(plan)
}

fn push_sym_product(
    plan: &mut Plan<'_>,
    into: usize,
    left: usize,
    diag: usize,
    right: usize,
    gate: u32,
) {
    plan.push_op(
        Op::Product {
            into: into as u32,
            left: left as u32,
            diag: diag as u32,
            right: right as u32,
        },
        gate,
    );
}

fn split_pending_sym(
    plan: &mut Plan<'_>,
    into: usize,
    pending: Pending,
    gate: u32,
) -> [Pending; 3] {
    let mut quadrants: [Pending; 3] = Default::default();
    for (left, diag, right) in pending {
        if let (Some(l), Some(d), Some(r)) =
            (plan.halves(left), plan.sym_halves(diag), plan.halves(right))
        {
            quadrants[0].push((l[0], d[0], r[0]));
            quadrants[0].push((l[2], d[2], r[2]));
            quadrants[1].push((l[0], d[0], r[1]));
            quadrants[1].push((l[2], d[2], r[3]));
            quadrants[2].push((l[1], d[0], r[1]));
            quadrants[2].push((l[3], d[2], r[3]));
        } else {
            push_sym_product(plan, into, left, diag, right, gate);
        }
    }
    quadrants
}

fn split_pending_full(
    plan: &mut Plan<'_>,
    into: usize,
    pending: Pending,
    gate: u32,
) -> [Pending; 4] {
    let mut quadrants: [Pending; 4] = Default::default();
    for (left, diag, right) in pending {
        if let (Some(l), Some(d), Some(r)) =
            (plan.halves(left), plan.sym_halves(diag), plan.halves(right))
        {
            for (at, dst) in quadrants.iter_mut().enumerate() {
                let (i, j) = (at / 2, at % 2);
                dst.push((l[i], d[0], r[j]));
                dst.push((l[2 + i], d[2], r[2 + j]));
            }
        } else {
            push_sym_product(plan, into, left, diag, right, gate);
        }
    }
    quadrants
}

fn flush_sym_leaf(plan: &mut Plan<'_>, at: usize, pending: Pending, gate: u32) {
    for (left, diag, right) in pending {
        sym_update(plan, at, at, left, diag, right, gate);
    }
    plan.merge(at);
}

fn plan_ldlt(
    plan: &mut Plan<'_>,
    diagonal: usize,
    pending: Pending,
    gate: u32,
    sibling_gate: u32,
) -> Result<u32, RslabError> {
    let [first, upper, second] = match plan.nodes[diagonal].kind {
        Kind::SymSplit(kids) => kids,
        Kind::Leaf(leaf) => {
            flush_sym_leaf(plan, diagonal, pending, gate);
            return Ok(plan.push_op(
                Op::Factor {
                    at: diagonal as u32,
                    leaf: leaf as u32,
                },
                NONE,
            ));
        }
        Kind::Split(_) => {
            return Err(RslabError::InvalidInput(
                "symmetric LDL^T met an unsymmetric diagonal split".to_string(),
            ));
        }
    };
    let [q0, q1, mut q2] = split_pending_sym(plan, diagonal, pending, gate);
    plan.push_op(Op::Push(diagonal as u32), gate);
    let first_done = plan_ldlt(plan, first, q0, NONE, NONE)?;
    plan_sym_solve(plan, first, upper, q1, sibling_gate)?;
    q2.push((upper, first, upper));
    plan_ldlt(plan, second, q2, sibling_gate, first_done)?;
    Ok(plan.push_op(Op::Done(diagonal as u32), NONE))
}

fn plan_sym_solve(
    plan: &mut Plan<'_>,
    pivot: usize,
    block: usize,
    pending: Pending,
    gate: u32,
) -> Result<(), RslabError> {
    if let Kind::Leaf(leaf) = plan.nodes[block].kind {
        flush_sym_leaf(plan, block, pending, gate);
        plan.push_op(
            Op::Solve {
                side: Side::Lower,
                pivot: pivot as u32,
                block: block as u32,
                leaf: leaf as u32,
            },
            NONE,
        );
        return Ok(());
    }
    let (Kind::SymSplit(p), Kind::Split(b)) = (plan.nodes[pivot].kind, plan.nodes[block].kind)
    else {
        return Err(RslabError::InvalidInput(
            "a symmetric block has halves incompatible with its diagonal cluster".to_string(),
        ));
    };
    let [q0, q1, mut q2, mut q3] = split_pending_full(plan, block, pending, gate);
    plan.push_op(Op::Push(block as u32), gate);
    plan_sym_solve(plan, p[0], b[0], q0, NONE)?;
    plan_sym_solve(plan, p[0], b[1], q1, NONE)?;
    q2.push((p[1], p[0], b[0]));
    q3.push((p[1], p[0], b[1]));
    plan_sym_solve(plan, p[2], b[2], q2, NONE)?;
    plan_sym_solve(plan, p[2], b[3], q3, NONE)?;
    plan.push_op(Op::Done(block as u32), NONE);
    Ok(())
}

fn sym_update(
    plan: &mut Plan<'_>,
    owner: usize,
    into: usize,
    left: usize,
    diag: usize,
    right: usize,
    gate: u32,
) {
    let (Some(l), Some(d), Some(r)) =
        (plan.halves(left), plan.sym_halves(diag), plan.halves(right))
    else {
        push_sym_product(plan, into, left, diag, right, gate);
        return;
    };
    let kids = plan.ensure_quad_kids(into, owner, |spots, i, j| {
        (spots[l[i]].cols, spots[r[j]].cols)
    });
    for_each_quad(kids, |child, i, j| {
        sym_update(plan, owner, child, l[i], d[0], r[j], gate);
        sym_update(plan, owner, child, l[2 + i], d[2], r[2 + j], gate);
    });
}

impl<T: Scalar> LeafSweep<T, SymSweep> for Ldlt<T> {
    fn sweep_leaf(&self, pass: SymSweep, x: MatMut<'_, T>) {
        match pass {
            SymSweep::Forward => self.forward(x),
            SymSweep::Diagonal => self.diagonal(x),
            SymSweep::Backward => self.backward(x),
        }
    }
}

impl SweepRule for SymSweep {
    fn plan_split(self, nodes: &[Node], kind: Kind) -> Result<SplitPlan, RslabError> {
        let Kind::SymSplit([first, upper, second]) = kind else {
            return Err(RslabError::InvalidInput(
                "symmetric sweep met an unsymmetric diagonal split".to_string(),
            ));
        };
        let split_rows = nodes[first].rows;
        Ok(match self {
            SymSweep::Forward => SplitPlan {
                split_rows,
                reverse: false,
                first,
                second,
                coupling: Some((upper, true)),
            },
            SymSweep::Diagonal => SplitPlan {
                split_rows,
                reverse: false,
                first,
                second,
                coupling: None,
            },
            SymSweep::Backward => SplitPlan {
                split_rows,
                reverse: true,
                first: second,
                second: first,
                coupling: Some((upper, false)),
            },
        })
    }
}

fn mul_diagonal_sweep<T: Scalar>(
    nodes: &[Node],
    pivots: &[OnceLock<Ldlt<T>>],
    diag: usize,
    x: MatRef<'_, T>,
    y: MatMut<'_, T>,
) -> Result<(), RslabError> {
    match nodes[diag].kind {
        Kind::Leaf(leaf) => {
            leaf_pivot(pivots, leaf)?.mul_diagonal(x, y);
            Ok(())
        }
        Kind::SymSplit([first, _, second]) => {
            let r = nodes[first].rows;
            let (x0, x1) = x.split_rows(r);
            let (y0, y1) = y.split_rows(r);
            mul_diagonal_sweep(nodes, pivots, first, x0, y0)?;
            mul_diagonal_sweep(nodes, pivots, second, x1, y1)
        }
        Kind::Split(_) => Err(RslabError::InvalidInput(
            "diagonal scale met an unsymmetric split".to_string(),
        )),
    }
}

struct SymElimination<'a, T> {
    plan: &'a Plan<'a>,
    store: &'a H1Store<'a, T>,
    work: ElimWork<T, Ldlt<T>>,
    bound: Bound,
    floor: f64,
}

impl<T: Scalar> SymElimination<'_, T> {
    fn sweep_pivot(&self, at: usize, pass: SymSweep, x: MatMut<'_, T>) -> Result<(), RslabError> {
        sweep_store(self.plan.nodes, &self.work.pivots, self.store, at, pass, x)
    }

    fn mul_d(&self, diag: usize, x: MatRef<'_, T>) -> Result<Mat<T>, RslabError> {
        let mut out = Mat::zeros(x.rows(), x.cols());
        mul_diagonal_sweep(self.plan.nodes, &self.work.pivots, diag, x, out.as_mut())?;
        Ok(out)
    }

    fn apply_t(&self, node: usize, rows: usize, x: MatRef<'_, T>) -> Mat<T> {
        let mut out = Mat::zeros(rows, x.cols());
        self.store.apply_add(node, true, T::one(), x, out.as_mut());
        out
    }

    fn dense_of(&self, node: usize, transposed: bool, r: usize, c: usize) -> Mat<T> {
        let mut out = Mat::zeros(r, c);
        self.store.to_dense(node, transposed, out.as_mut());
        out
    }

    fn add_neg(&self, into: usize, u: MatRef<'_, T>, v: MatRef<'_, T>) -> Result<(), RslabError> {
        let _s = rsprobe::scope!(TRACE, "add");
        self.work
            .sums
            .with(into, |sum| sum.add(-T::one(), (0, 0), u, v, self.bound))
    }

    fn product(
        &self,
        into: usize,
        left: usize,
        diag: usize,
        right: usize,
    ) -> Result<(), RslabError> {
        let (inner, rows, cols) = (
            self.plan.spots[left].rows as usize,
            self.plan.spots[left].cols as usize,
            self.plan.spots[right].cols as usize,
        );
        match (self.store.block_kind(left), self.store.block_kind(right)) {
            (BlockKind::LowRank(0), _) | (_, BlockKind::LowRank(0)) => Ok(()),
            (BlockKind::LowRank(ra), rk) if !matches!(rk, BlockKind::LowRank(rb) if rb < ra) => {
                let Some(a) = self.store.low_rank_leaf(left) else {
                    return Ok(());
                };
                let (u, v) = a.as_ref().factors();
                let du = self.mul_d(diag, u)?;
                self.add_neg(into, v, self.apply_t(right, cols, du.as_ref()).as_ref())
            }
            (_, BlockKind::LowRank(_)) => {
                let Some(b) = self.store.low_rank_leaf(right) else {
                    return Ok(());
                };
                let (u, v) = b.as_ref().factors();
                let du = self.mul_d(diag, u)?;
                self.add_neg(into, self.apply_t(left, rows, du.as_ref()).as_ref(), v)
            }
            (BlockKind::Dense, BlockKind::Split) if rows <= inner => {
                let Some(a) = self.store.dense_leaf(left) else {
                    return Ok(());
                };
                let da = self.mul_d(diag, a.as_ref())?;
                self.add_neg(
                    into,
                    Mat::identity(rows).as_ref(),
                    self.apply_t(right, cols, da.as_ref()).as_ref(),
                )
            }
            (BlockKind::Split, BlockKind::Dense) if cols <= inner => {
                let Some(b) = self.store.dense_leaf(right) else {
                    return Ok(());
                };
                let db = self.mul_d(diag, b.as_ref())?;
                self.add_neg(
                    into,
                    self.apply_t(left, rows, db.as_ref()).as_ref(),
                    Mat::identity(cols).as_ref(),
                )
            }
            _ => {
                let r_mat = self.dense_of(right, false, inner, cols);
                let dr = self.mul_d(diag, r_mat.as_ref())?;
                let lt = self.dense_of(left, true, rows, inner);
                self.add_neg(into, lt.as_ref(), dr.as_ref().t())
            }
        }
    }
}

impl<'a, T: Scalar> ElimKernel<T, Ldlt<T>, H1Store<'a, T>> for SymElimination<'a, T> {
    fn plan(&self) -> &Plan<'_> {
        self.plan
    }
    fn store(&self) -> &H1Store<'a, T> {
        self.store
    }
    fn work(&self) -> &ElimWork<T, Ldlt<T>> {
        &self.work
    }
    fn bound(&self) -> Bound {
        self.bound
    }
    fn product(
        &self,
        into: usize,
        left: usize,
        diag: usize,
        right: usize,
    ) -> Result<(), RslabError> {
        self.product(into, left, diag, right)
    }
    fn factor_leaf(&self, entries: Mat<T>) -> Option<(Ldlt<T>, usize)> {
        Ldlt::factor_raising(entries, self.floor)
    }
    fn solve_leaf(&self, _: Side, pivot: usize, held: &mut Leaf<T>) -> Result<(), RslabError> {
        let target = match held {
            Leaf::Dense(entries) => entries.as_mut(),
            Leaf::LowRank(lr) => lr.factors_mut().0,
        };
        self.sweep_pivot(pivot, SymSweep::Forward, target)?;
        let target = match held {
            Leaf::Dense(entries) => entries.as_mut(),
            Leaf::LowRank(lr) => lr.factors_mut().0,
        };
        self.sweep_pivot(pivot, SymSweep::Diagonal, target)
    }
}

/// The symmetric LDL^T factorization (`A = L D L^T`, without conjugation) of a
/// symmetric [`HMatrix`] at a truncation tolerance ([`HMatrix::ldlt`],
/// [`HMatrix::into_ldlt`]).
pub struct HLdlt<T> {
    inner: FactorBlocks<T, Ldlt<T>>,
    position: Vec<usize>,
}

fn eliminated_sym<T: Scalar>(input: FactorInput<T>, floor: f64) -> Result<HLdlt<T>, RslabError> {
    let (inner, position) = run_h1_elimination(input, Ldlt::stored, |store, bound| {
        let plan = {
            let _s = rsprobe::scope!(DEBUG, "plan");
            build_sym_plan(store.nodes)?
        };
        let elim = SymElimination {
            plan: &plan,
            store,
            work: ElimWork::for_plan(&plan, store.leaf_count()),
            bound,
            floor,
        };
        execute_plan(&elim, &[])?;
        Ok((elim.work.pivots, elim.work.raised.into_inner()))
    })?;
    Ok(HLdlt { inner, position })
}

impl<T: Scalar> HMatrix<T> {
    /// The symmetric LDL^T factorization (`A = L D L^T`, without conjugation)
    /// of a matrix built with [`HMatrix::build_symmetric`], keeping the matrix.
    /// [`into_ldlt`](Self::into_ldlt) factors in place without copying blocks.
    pub fn ldlt(&self, tol: f64, floor: f64) -> Result<HLdlt<T>, RslabError> {
        let _s = rsprobe::scope!("hldlt");
        eliminated_sym(self.borrow_leaves(true, tol)?, floor)
    }

    /// The symmetric LDL^T factorization of [`ldlt`](Self::ldlt) in place,
    /// consuming the matrix so no block is held twice.
    pub fn into_ldlt(self, tol: f64, floor: f64) -> Result<HLdlt<T>, RslabError> {
        let _s = rsprobe::scope!("hldlt");
        eliminated_sym(self.take_leaves(true, tol)?, floor)
    }
}

impl<T: Scalar> HLdlt<T> {
    /// The scalars held by the symmetric factors (upper triangle + diagonal leaves).
    pub fn stored(&self) -> usize {
        self.inner.stored(Ldlt::stored)
    }

    /// The number of pivots raised to the floor during factorization.
    pub fn raised(&self) -> usize {
        self.inner.raised
    }

    /// The largest rank of a low-rank block in the factors.
    pub fn max_rank(&self) -> usize {
        self.inner.max_rank()
    }

    /// Matrix order `n`.
    pub fn n(&self) -> usize {
        self.inner.order.len()
    }

    /// Algebraic symmetric inverse `X = (L D L^T)^{-1}` on the same block tree,
    /// truncated against `tol` times the root-mean-square Frobenius norm of the
    /// inverted diagonal leaves (scale-invariant).
    ///
    /// Runs recursively in `O(N log^2 N)` time over the symmetric block tree:
    /// `X00_0 = inv(first)`, `X11 = inv(second)`, `Y01 = L00^{-T} U01`,
    /// `X01 = -Y01 X11`, and `X00 = X00_0 - Y01 X01^T` (upper triangle only).
    pub fn invert(&self, tol: f64) -> Result<HMatrix<T>, RslabError> {
        let _s = rsprobe::scope!("hldlt_invert");
        let n = self.inner.order.len();
        if n == 0 {
            return Ok(HMatrix::from_symmetric_leaves(
                self.inner.order.clone(),
                self.position.clone(),
                self.inner.nodes.clone(),
                self.inner.leaves.clone(),
                self.inner.places.clone(),
            ));
        }

        let work_diag = Work::of(self.stored() as f64, APPLY_RATE.of::<T>());
        let init_x: Vec<(Leaf<T>, f64)> = map(self.inner.leaves.len(), work_diag, |leaf| {
            if let Some(fac) = self.inner.pivots[leaf].get() {
                let inv = fac.invert();
                let sq: f64 = inv
                    .col_major()
                    .iter()
                    .map(|v| {
                        let m = v.magnitude();
                        m * m
                    })
                    .sum();
                (Leaf::Dense(inv), sq)
            } else {
                match &self.inner.leaves[leaf] {
                    Leaf::Dense(m) => (Leaf::Dense(Mat::zeros(m.rows(), m.cols())), 0.0),
                    Leaf::LowRank(lr) => (Leaf::LowRank(LowRank::zero(lr.rows(), lr.cols())), 0.0),
                }
            }
        });
        let squares: f64 = init_x.iter().map(|(_, sq)| *sq).sum();
        let x_bound = Bound::Absolute(tol * (squares / n.max(1) as f64).sqrt());
        let y_bound = Bound::Relative(tol).halved();

        let u_overrides: Vec<Option<Leaf<T>>> = if tol > 0.0 {
            let trunc_ops: f64 = self
                .inner
                .leaves
                .iter()
                .map(|l| match l {
                    Leaf::LowRank(lr) => l.stored() as f64 * lr.rank().max(1) as f64,
                    Leaf::Dense(_) => 0.0,
                })
                .sum();
            let work_trunc = Work::of(trunc_ops, APPLY_RATE.of::<T>());
            let results = map(self.inner.leaves.len(), work_trunc, |leaf| {
                if let Leaf::LowRank(lr) = &self.inner.leaves[leaf] {
                    if lr.rank() > 0 {
                        let truncated = lr.truncated_copy(y_bound)?;
                        if truncated.rank() < lr.rank() {
                            return Ok::<_, RslabError>(Some(Leaf::LowRank(truncated)));
                        }
                    }
                }
                Ok(None)
            });
            let mut overrides = Vec::with_capacity(results.len());
            for item in results {
                overrides.push(item?);
            }
            overrides
        } else {
            Vec::new()
        };
        let u_leaves = TruncatedLeaves {
            base: &self.inner.leaves,
            overrides: u_overrides,
        };
        let node_work = compute_node_work(&self.inner.nodes, &u_leaves, &self.inner.pivots);

        let node_dims: Vec<(usize, usize)> = self
            .inner
            .nodes
            .iter()
            .map(|nd| (nd.rows, nd.cols))
            .collect();
        let x_leaves = Ordered::new(init_x.into_iter().map(|(l, _)| l).collect());
        let y_leaves = Ordered::new(
            (0..self.inner.leaves.len())
                .map(|_| Leaf::Dense(Mat::zeros(0, 0)))
                .collect(),
        );
        {
            let ctx = InvertCtx {
                nodes: &self.inner.nodes,
                node_work: &node_work,
                u_leaves: &u_leaves,
                pivots: &self.inner.pivots,
                x_leaves: &x_leaves,
                y_leaves: &y_leaves,
                x_sums: SumTable::new(node_dims.clone()),
                y_sums: SumTable::new(node_dims),
                x_bound,
                y_bound,
                failed: AtomicBool::new(false),
                error: Mutex::new(None),
            };
            let root_ops = node_work.first().copied().unwrap_or(0.0) * (n as f64).log2().max(1.0);
            let root_work = Work::of(root_ops, APPLY_RATE.of::<T>());
            scope(root_work, |sc| {
                ctx.invert_node_in(sc, 0, cont(|_| {}));
            });
            ctx.finish()?;
        }
        drop(y_leaves);
        drop(u_leaves);
        let mut x_final = x_leaves.into_inner();
        let half = T::from_real(0.5);
        for (leaf, place) in x_final.iter_mut().zip(&self.inner.places) {
            if place.row == place.col {
                if let Leaf::Dense(mat) = leaf {
                    let m = mat.rows();
                    for j in 0..m {
                        for i in (j + 1)..m {
                            let avg = (mat[(i, j)] + mat[(j, i)]) * half;
                            mat[(i, j)] = avg;
                            mat[(j, i)] = avg;
                        }
                    }
                }
            }
        }
        Ok(HMatrix::from_symmetric_leaves(
            self.inner.order.clone(),
            self.position.clone(),
            self.inner.nodes.clone(),
            x_final,
            self.inner.places.clone(),
        ))
    }
}

struct TruncatedLeaves<'a, T> {
    base: &'a [Leaf<T>],
    overrides: Vec<Option<Leaf<T>>>,
}

impl<T: Scalar> Leaves<T> for TruncatedLeaves<'_, T> {
    fn get(&self, leaf: usize) -> &Leaf<T> {
        self.overrides
            .get(leaf)
            .and_then(|o| o.as_ref())
            .unwrap_or(&self.base[leaf])
    }
}

struct InvertCtx<'a, T> {
    nodes: &'a [Node],
    node_work: &'a [f64],
    u_leaves: &'a TruncatedLeaves<'a, T>,
    pivots: &'a [OnceLock<Ldlt<T>>],
    x_leaves: &'a Ordered<Leaf<T>>,
    y_leaves: &'a Ordered<Leaf<T>>,
    x_sums: SumTable<T>,
    y_sums: SumTable<T>,
    x_bound: Bound,
    y_bound: Bound,
    failed: AtomicBool,
    error: Mutex<Option<RslabError>>,
}

fn compute_node_work<T: Scalar, L: Leaves<T> + ?Sized>(
    nodes: &[Node],
    leaves: &L,
    pivots: &[OnceLock<Ldlt<T>>],
) -> Vec<f64> {
    let mut work = vec![0.0_f64; nodes.len()];
    for at in (0..nodes.len()).rev() {
        work[at] = match nodes[at].kind {
            Kind::Leaf(leaf) => {
                if pivots[leaf].get().is_some() {
                    let n = nodes[at].rows as f64;
                    n * n * n
                } else {
                    match leaves.get(leaf) {
                        Leaf::Dense(m) => {
                            let (r, c) = (m.rows() as f64, m.cols() as f64);
                            r * c * r.min(c)
                        }
                        Leaf::LowRank(lr) => {
                            let rank = lr.rank() as f64;
                            (lr.rows() + lr.cols()) as f64 * rank * rank
                        }
                    }
                }
            }
            Kind::Split(kids) => kids.iter().map(|&k| work[k]).sum(),
            Kind::SymSplit(kids) => kids.iter().map(|&k| work[k]).sum(),
        };
    }
    work
}

fn clear_subtree_leaves<T: Scalar>(nodes: &[Node], leaves: &Ordered<Leaf<T>>, at: usize) {
    match nodes[at].kind {
        Kind::Leaf(leaf) => {
            // SAFETY: callers clear a finished upper subtree after all reads of it complete.
            *unsafe { leaves.write(leaf) } = Leaf::Dense(Mat::zeros(0, 0));
        }
        Kind::Split(kids) => {
            for kid in kids {
                clear_subtree_leaves(nodes, leaves, kid);
            }
        }
        Kind::SymSplit(kids) => {
            for kid in kids {
                clear_subtree_leaves(nodes, leaves, kid);
            }
        }
    }
}

fn worth_fork<T: Scalar>(ops: f64) -> bool {
    Work::of(ops, APPLY_RATE.of::<T>()).width(2) >= 2
}

type Cont<'s> = Box<dyn FnOnce(&dyn Spawn<'s>) + Send + 's>;

fn cont<'s>(f: impl FnOnce(&dyn Spawn<'s>) + Send + 's) -> Cont<'s> {
    Box::new(f)
}

fn spawn<'s>(sc: &dyn Spawn<'s>, f: impl FnOnce(&dyn Spawn<'s>) + Send + 's) {
    sc.spawn(Box::new(f));
}

struct JoinLatch<'s> {
    remaining: AtomicUsize,
    then: Mutex<Option<Cont<'s>>>,
}

impl<'s> JoinLatch<'s> {
    fn new(count: usize, then: Cont<'s>) -> Arc<Self> {
        Arc::new(JoinLatch {
            remaining: AtomicUsize::new(count),
            then: Mutex::new(Some(then)),
        })
    }

    fn arrive(&self, sc: &dyn Spawn<'s>) {
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            if let Some(then) = lock(&self.then).take() {
                then(sc);
            }
        }
    }
}

fn node_children(nodes: &[Node], at: usize, transposed: bool) -> Option<[(usize, bool); 4]> {
    match nodes[at].kind {
        Kind::Leaf(_) => None,
        Kind::Split([k00, k01, k10, k11]) => Some(if transposed {
            [(k00, true), (k10, true), (k01, true), (k11, true)]
        } else {
            [(k00, false), (k01, false), (k10, false), (k11, false)]
        }),
        Kind::SymSplit([first, upper, second]) => Some([
            (first, false),
            (upper, false),
            (upper, true),
            (second, false),
        ]),
    }
}

fn node_places(nodes: &[Node], at: usize) -> Vec<(usize, (usize, usize))> {
    match nodes[at].kind {
        Kind::Leaf(_) => Vec::new(),
        Kind::SymSplit([k0, k1, k2]) => {
            let r = nodes[k0].rows;
            vec![(k0, (0, 0)), (k1, (0, r)), (k2, (r, r))]
        }
        Kind::Split([k0, k1, k2, k3]) => {
            let (r, c) = (nodes[k0].rows, nodes[k0].cols);
            vec![(k0, (0, 0)), (k1, (0, c)), (k2, (r, 0)), (k3, (r, c))]
        }
    }
}

fn node_dims(nodes: &[Node], at: usize, transposed: bool) -> (usize, usize) {
    let node = nodes[at];
    if transposed {
        (node.cols, node.rows)
    } else {
        (node.rows, node.cols)
    }
}

fn leaf_kind<T: Scalar, L: Leaves<T> + ?Sized>(nodes: &[Node], leaves: &L, at: usize) -> BlockKind {
    match nodes[at].kind {
        Kind::Leaf(leaf) => match leaves.get(leaf) {
            Leaf::Dense(_) => BlockKind::Dense,
            Leaf::LowRank(lr) => BlockKind::LowRank(lr.rank()),
        },
        Kind::Split(_) | Kind::SymSplit(_) => BlockKind::Split,
    }
}

struct Operand<'a, L: ?Sized> {
    leaves: &'a L,
    node: usize,
    transposed: bool,
}

impl<L: ?Sized> Clone for Operand<'_, L> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<L: ?Sized> Copy for Operand<'_, L> {}

impl<'a, L: ?Sized> Operand<'a, L> {
    fn new(leaves: &'a L, node: usize, transposed: bool) -> Self {
        Operand {
            leaves,
            node,
            transposed,
        }
    }

    fn sub(self, (node, transposed): (usize, bool)) -> Self {
        Operand {
            leaves: self.leaves,
            node,
            transposed,
        }
    }
}

fn leaf_product_uv<T, LL, RL>(
    nodes: &[Node],
    left: Operand<'_, LL>,
    right: Operand<'_, RL>,
) -> Option<(Mat<T>, Mat<T>)>
where
    T: Scalar,
    LL: Leaves<T> + ?Sized,
    RL: Leaves<T> + ?Sized,
{
    let (rows, inner) = node_dims(nodes, left.node, left.transposed);
    let (_, cols) = node_dims(nodes, right.node, right.transposed);
    let l_blocks = Blocks {
        nodes,
        leaves: left.leaves,
    };
    let r_blocks = Blocks {
        nodes,
        leaves: right.leaves,
    };
    fn lr_factors<T: Scalar>(
        leaf_ref: &Leaf<T>,
        t: bool,
    ) -> Option<(MatRef<'_, T>, MatRef<'_, T>)> {
        match leaf_ref {
            Leaf::LowRank(lr) => {
                let (u, v) = lr.factors();
                Some(if t { (v, u) } else { (u, v) })
            }
            Leaf::Dense(_) => None,
        }
    }

    match (
        leaf_kind(nodes, left.leaves, left.node),
        leaf_kind(nodes, right.leaves, right.node),
    ) {
        (BlockKind::LowRank(0), _) | (_, BlockKind::LowRank(0)) => None,
        (BlockKind::LowRank(ra), rk) if !matches!(rk, BlockKind::LowRank(rb) if rb < ra) => {
            let Kind::Leaf(ll) = nodes[left.node].kind else {
                return None;
            };
            let (lu, lv) = lr_factors(left.leaves.get(ll), left.transposed)?;
            Some((
                lu.to_mat(),
                r_blocks.apply_into(right.node, !right.transposed, cols, lv),
            ))
        }
        (_, BlockKind::LowRank(_)) => {
            let Kind::Leaf(rl) = nodes[right.node].kind else {
                return None;
            };
            let (ru, rv) = lr_factors(right.leaves.get(rl), right.transposed)?;
            Some((
                l_blocks.apply_into(left.node, left.transposed, rows, ru),
                rv.to_mat(),
            ))
        }
        (BlockKind::Dense, BlockKind::Split) if rows <= inner => {
            let a_t = l_blocks.dense_into(left.node, !left.transposed, inner, rows);
            Some((
                Mat::identity(rows),
                r_blocks.apply_into(right.node, !right.transposed, cols, a_t.as_ref()),
            ))
        }
        (BlockKind::Split, BlockKind::Dense) if cols <= inner => {
            let b = r_blocks.dense_into(right.node, right.transposed, inner, cols);
            Some((
                l_blocks.apply_into(left.node, left.transposed, rows, b.as_ref()),
                Mat::identity(cols),
            ))
        }
        _ => {
            let a = l_blocks.dense_into(left.node, left.transposed, rows, inner);
            let b_t = r_blocks.dense_into(right.node, !right.transposed, cols, inner);
            Some((a, b_t))
        }
    }
}

fn accum_into_sum<T, LL, RL>(
    nodes: &[Node],
    left: Operand<'_, LL>,
    right: Operand<'_, RL>,
    alpha: T,
    at: (usize, usize),
    sum: &mut Sum<T>,
    bound: Bound,
) -> Result<(), RslabError>
where
    T: Scalar,
    LL: Leaves<T> + ?Sized,
    RL: Leaves<T> + ?Sized,
{
    if let (Some(lc), Some(rc)) = (
        node_children(nodes, left.node, left.transposed),
        node_children(nodes, right.node, right.transposed),
    ) {
        let (r0, _) = node_dims(nodes, lc[0].0, lc[0].1);
        let (_, c0) = node_dims(nodes, rc[0].0, rc[0].1);
        let quads = [
            ((0, 0), lc[0], rc[0], lc[1], rc[2]),
            ((0, c0), lc[0], rc[1], lc[1], rc[3]),
            ((r0, 0), lc[2], rc[0], lc[3], rc[2]),
            ((r0, c0), lc[2], rc[1], lc[3], rc[3]),
        ];
        for ((dr, dc), la, ra, lb, rb) in quads {
            let off = (at.0 + dr, at.1 + dc);
            accum_into_sum(nodes, left.sub(la), right.sub(ra), alpha, off, sum, bound)?;
            accum_into_sum(nodes, left.sub(lb), right.sub(rb), alpha, off, sum, bound)?;
        }
        return Ok(());
    }
    if let Some((u, v)) = leaf_product_uv(nodes, left, right) {
        sum.add(alpha, at, u.as_ref(), v.as_ref(), bound)?;
    }
    Ok(())
}

type MulPair = ((usize, bool), (usize, bool));

struct AccumParams<'a, T, LL: ?Sized, RL: ?Sized> {
    nodes: &'a [Node],
    node_work: &'a [f64],
    left_leaves: &'a LL,
    right_leaves: &'a RL,
    alpha: T,
    sums: &'a SumTable<T>,
    bound: Bound,
    failed: &'a AtomicBool,
    error: &'a Mutex<Option<RslabError>>,
}

impl<T: Copy, LL: ?Sized, RL: ?Sized> Clone for AccumParams<'_, T, LL, RL> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: Copy, LL: ?Sized, RL: ?Sized> Copy for AccumParams<'_, T, LL, RL> {}

impl<T, LL, RL> AccumParams<'_, T, LL, RL>
where
    T: Scalar,
    LL: Leaves<T> + ?Sized,
    RL: Leaves<T> + ?Sized,
{
    fn is_failed(self) -> bool {
        self.failed.load(Ordering::Relaxed)
    }

    fn record_err(self, err: RslabError) {
        self.failed.store(true, Ordering::Relaxed);
        lock(self.error).get_or_insert(err);
    }

    fn add_leaf_product(
        self,
        left: (usize, bool),
        right: (usize, bool),
        into_node: usize,
    ) -> Result<(), RslabError> {
        let l = Operand::new(self.left_leaves, left.0, left.1);
        let r = Operand::new(self.right_leaves, right.0, right.1);
        if let Some((u, v)) = leaf_product_uv(self.nodes, l, r) {
            self.sums.with(into_node, |sum| {
                sum.add(self.alpha, (0, 0), u.as_ref(), v.as_ref(), self.bound)
            })?;
        }
        Ok(())
    }

    fn accum_one_serial(
        self,
        left: (usize, bool),
        right: (usize, bool),
        into_node: usize,
    ) -> Result<(), RslabError> {
        match (
            self.nodes[into_node].kind,
            node_children(self.nodes, left.0, left.1),
            node_children(self.nodes, right.0, right.1),
        ) {
            (kind @ (Kind::SymSplit(_) | Kind::Split(_)), Some(lc), Some(rc)) => {
                for (dst, p0, p1) in split_mul_branches(kind, lc, rc) {
                    self.accum_one_serial(p0.0, p0.1, dst)?;
                    self.accum_one_serial(p1.0, p1.1, dst)?;
                }
                Ok(())
            }
            (Kind::Leaf(_), Some(_), Some(_)) => {
                let l = Operand::new(self.left_leaves, left.0, left.1);
                let r = Operand::new(self.right_leaves, right.0, right.1);
                self.sums.with(into_node, |sum| {
                    accum_into_sum(self.nodes, l, r, self.alpha, (0, 0), sum, self.bound)
                })
            }
            _ => self.add_leaf_product(left, right, into_node),
        }
    }
}

fn split_mul_branches(
    kind: Kind,
    lc: [(usize, bool); 4],
    rc: [(usize, bool); 4],
) -> Vec<(usize, MulPair, MulPair)> {
    let q00 = ((lc[0], rc[0]), (lc[1], rc[2]));
    let q01 = ((lc[0], rc[1]), (lc[1], rc[3]));
    let q10 = ((lc[2], rc[0]), (lc[3], rc[2]));
    let q11 = ((lc[2], rc[1]), (lc[3], rc[3]));
    match kind {
        Kind::SymSplit([i00, i01, i11]) => vec![
            (i00, q00.0, q00.1),
            (i01, q01.0, q01.1),
            (i11, q11.0, q11.1),
        ],
        Kind::Split([i00, i01, i10, i11]) => vec![
            (i00, q00.0, q00.1),
            (i01, q01.0, q01.1),
            (i10, q10.0, q10.1),
            (i11, q11.0, q11.1),
        ],
        Kind::Leaf(_) => Vec::new(),
    }
}

fn accum_h_mul_add_in<'s, T, LL, RL>(
    sc: &dyn Spawn<'s>,
    params: AccumParams<'s, T, LL, RL>,
    into_node: usize,
    pairs: Vec<MulPair>,
    done: Cont<'s>,
) where
    T: Scalar,
    LL: Leaves<T> + ?Sized + 's,
    RL: Leaves<T> + ?Sized + 's,
{
    if params.is_failed() || pairs.is_empty() {
        done(sc);
        return;
    }
    let ops: f64 = pairs
        .iter()
        .map(|&(l, r)| params.node_work[l.0].max(params.node_work[r.0]))
        .sum();
    if !worth_fork::<T>(ops) || matches!(params.nodes[into_node].kind, Kind::Leaf(_)) {
        for (l, r) in pairs {
            if let Err(e) = params.accum_one_serial(l, r, into_node) {
                params.record_err(e);
                break;
            }
        }
        done(sc);
        return;
    }

    let kind = params.nodes[into_node].kind;
    let kids: &[usize] = match &params.nodes[into_node].kind {
        Kind::SymSplit(kids) => kids,
        Kind::Split(kids) => kids,
        Kind::Leaf(_) => &[],
    };
    let mut by_child: Vec<(usize, Vec<MulPair>)> = kids.iter().map(|&c| (c, Vec::new())).collect();
    for (l, r) in pairs {
        if let (Some(lc), Some(rc)) = (
            node_children(params.nodes, l.0, l.1),
            node_children(params.nodes, r.0, r.1),
        ) {
            for (slot, (_, p0, p1)) in by_child.iter_mut().zip(split_mul_branches(kind, lc, rc)) {
                slot.1.push(p0);
                slot.1.push(p1);
            }
        } else if let Err(e) = params.add_leaf_product(l, r, into_node) {
            params.record_err(e);
            done(sc);
            return;
        }
    }
    let branches: Vec<(usize, Vec<MulPair>)> = by_child
        .into_iter()
        .filter(|(_, p)| !p.is_empty())
        .collect();

    match branches.len() {
        0 => done(sc),
        1 => {
            if let Some((child, child_pairs)) = branches.into_iter().next() {
                accum_h_mul_add_in(sc, params, child, child_pairs, done);
            }
        }
        n => {
            let latch = JoinLatch::new(n, done);
            let mut iter = branches.into_iter();
            if let Some((first_child, first_pairs)) = iter.next() {
                for (child, child_pairs) in iter {
                    let latch_i = Arc::clone(&latch);
                    spawn(sc, move |sc| {
                        accum_h_mul_add_in(
                            sc,
                            params,
                            child,
                            child_pairs,
                            cont(move |sc| latch_i.arrive(sc)),
                        );
                    });
                }
                accum_h_mul_add_in(
                    sc,
                    params,
                    first_child,
                    first_pairs,
                    cont(move |sc| latch.arrive(sc)),
                );
            }
        }
    }
}

fn flush_sums_serial<T: Scalar>(
    nodes: &[Node],
    sums: &SumTable<T>,
    leaves: &Ordered<Leaf<T>>,
    at: usize,
    bound: Bound,
) -> Result<(), RslabError> {
    let kids: &[usize] = match &nodes[at].kind {
        Kind::Leaf(leaf) => {
            if let Some(sum) = sums.take(at) {
                // SAFETY: caller ensures exclusive ownership of at's subtree leaves.
                let held = unsafe { leaves.write(*leaf) };
                sum.add_to(held, bound)?;
            }
            return Ok(());
        }
        Kind::SymSplit(kids) => kids,
        Kind::Split(kids) => kids,
    };
    sums.push(at, node_places(nodes, at), bound)?;
    for &kid in kids {
        flush_sums_serial(nodes, sums, leaves, kid, bound)?;
    }
    Ok(())
}

impl<T: Scalar> InvertCtx<'_, T> {
    fn is_failed(&self) -> bool {
        self.failed.load(Ordering::Relaxed)
    }

    fn record_err(&self, err: RslabError) {
        self.failed.store(true, Ordering::Relaxed);
        lock(&self.error).get_or_insert(err);
    }

    fn finish(self) -> Result<(), RslabError> {
        match self.error.into_inner().unwrap_or_else(|e| e.into_inner()) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn accum_params<'a, LL: ?Sized, RL: ?Sized>(
        &'a self,
        left_leaves: &'a LL,
        right_leaves: &'a RL,
        sums: &'a SumTable<T>,
        bound: Bound,
    ) -> AccumParams<'a, T, LL, RL> {
        AccumParams {
            nodes: self.nodes,
            node_work: self.node_work,
            left_leaves,
            right_leaves,
            alpha: -T::one(),
            sums,
            bound,
            failed: &self.failed,
            error: &self.error,
        }
    }

    fn y_params(&self) -> AccumParams<'_, T, TruncatedLeaves<'_, T>, Ordered<Leaf<T>>> {
        self.accum_params(self.u_leaves, self.y_leaves, &self.y_sums, self.y_bound)
    }

    fn x_params(&self) -> AccumParams<'_, T, Ordered<Leaf<T>>, Ordered<Leaf<T>>> {
        self.accum_params(self.y_leaves, self.x_leaves, &self.x_sums, self.x_bound)
    }

    fn sweep_backward(&self, pivot: usize, x: MatMut<'_, T>) -> Result<(), RslabError> {
        let blocks = Blocks {
            nodes: self.nodes,
            leaves: self.u_leaves,
        };
        SweepState {
            nodes: self.nodes,
            pivots: self.pivots,
        }
        .sweep(
            pivot,
            SymSweep::Backward,
            x,
            |node, _, v| self.sweep_backward(node, v),
            |upper, transposed, solved, open| {
                blocks.apply_add(upper, transposed, -T::one(), solved, open);
            },
        )
    }

    fn update_top_serial(&self, p_up: usize, src: usize, dst: usize) -> Result<(), RslabError> {
        self.y_params()
            .accum_one_serial((p_up, false), (src, false), dst)
    }

    fn update_top_in<'s>(
        &'s self,
        sc: &dyn Spawn<'s>,
        p_up: usize,
        src: usize,
        dst: usize,
        done: Cont<'s>,
    ) {
        accum_h_mul_add_in(
            sc,
            self.y_params(),
            dst,
            vec![((p_up, false), (src, false))],
            done,
        );
    }

    fn accum_x_serial(
        &self,
        left: (usize, bool),
        right: (usize, bool),
        dst: usize,
    ) -> Result<(), RslabError> {
        self.x_params().accum_one_serial(left, right, dst)
    }

    fn accum_x_in<'s>(
        &'s self,
        sc: &dyn Spawn<'s>,
        left: (usize, bool),
        right: (usize, bool),
        dst: usize,
        done: Cont<'s>,
    ) {
        accum_h_mul_add_in(sc, self.x_params(), dst, vec![(left, right)], done);
    }

    fn solve_lt_serial(&self, pivot: usize, block: usize) -> Result<(), RslabError> {
        match (self.nodes[pivot].kind, self.nodes[block].kind) {
            (Kind::SymSplit([p0, p_up, p1]), Kind::Split([b00, b01, b10, b11])) => {
                self.y_sums
                    .push(block, node_places(self.nodes, block), self.y_bound)?;
                self.solve_lt_serial(p1, b10)?;
                self.update_top_serial(p_up, b10, b00)?;
                self.solve_lt_serial(p0, b00)?;
                self.solve_lt_serial(p1, b11)?;
                self.update_top_serial(p_up, b11, b01)?;
                self.solve_lt_serial(p0, b01)
            }
            (_, Kind::Leaf(leaf)) => {
                // SAFETY: exclusive ownership of y_leaves[leaf] during solve_lt(block).
                let held = unsafe { self.y_leaves.write(leaf) };
                *held = self.u_leaves.get(leaf).clone();
                if let Some(sum) = self.y_sums.take(block) {
                    sum.add_to(held, self.y_bound)?;
                }
                match held {
                    Leaf::Dense(entries) => self.sweep_backward(pivot, entries.as_mut()),
                    Leaf::LowRank(lr) => self.sweep_backward(pivot, lr.factors_mut().0),
                }
            }
            _ => Err(RslabError::InvalidInput(
                "invert solve_lt met incompatible node kinds".to_string(),
            )),
        }
    }

    fn flush_x_in<'s>(&'s self, sc: &dyn Spawn<'s>, at: usize, done: Cont<'s>) {
        if self.is_failed() {
            done(sc);
            return;
        }
        if !worth_fork::<T>(self.node_work[at]) || matches!(self.nodes[at].kind, Kind::Leaf(_)) {
            if let Err(e) =
                flush_sums_serial(self.nodes, &self.x_sums, self.x_leaves, at, self.x_bound)
            {
                self.record_err(e);
            }
            done(sc);
            return;
        }
        let kids: &[usize] = match &self.nodes[at].kind {
            Kind::SymSplit(kids) => kids,
            Kind::Split(kids) => kids,
            Kind::Leaf(_) => {
                done(sc);
                return;
            }
        };
        if let Err(e) = self
            .x_sums
            .push(at, node_places(self.nodes, at), self.x_bound)
        {
            self.record_err(e);
            done(sc);
            return;
        }
        let latch = JoinLatch::new(kids.len(), done);
        for &kid in &kids[1..] {
            let latch_i = Arc::clone(&latch);
            spawn(sc, move |sc| {
                self.flush_x_in(sc, kid, cont(move |sc| latch_i.arrive(sc)));
            });
        }
        self.flush_x_in(sc, kids[0], cont(move |sc| latch.arrive(sc)));
    }

    fn solve_lt_col<'s>(
        &'s self,
        sc: &dyn Spawn<'s>,
        (p0, p_up, p1): (usize, usize, usize),
        (bottom, top): (usize, usize),
        done: Cont<'s>,
    ) {
        self.solve_lt_in(
            sc,
            p1,
            bottom,
            cont(move |sc| {
                if self.is_failed() {
                    done(sc);
                    return;
                }
                self.update_top_in(
                    sc,
                    p_up,
                    bottom,
                    top,
                    cont(move |sc| {
                        if self.is_failed() {
                            done(sc);
                            return;
                        }
                        self.solve_lt_in(sc, p0, top, done);
                    }),
                );
            }),
        );
    }

    fn solve_lt_in<'s>(&'s self, sc: &dyn Spawn<'s>, pivot: usize, block: usize, done: Cont<'s>) {
        if self.is_failed() {
            done(sc);
            return;
        }
        if !worth_fork::<T>(self.node_work[block])
            || matches!(self.nodes[block].kind, Kind::Leaf(_))
        {
            if let Err(e) = self.solve_lt_serial(pivot, block) {
                self.record_err(e);
            }
            done(sc);
            return;
        }
        let (Kind::SymSplit([p0, p_up, p1]), Kind::Split([b00, b01, b10, b11])) =
            (self.nodes[pivot].kind, self.nodes[block].kind)
        else {
            self.record_err(RslabError::InvalidInput(
                "invert solve_lt met incompatible node kinds".to_string(),
            ));
            done(sc);
            return;
        };
        if let Err(e) = self
            .y_sums
            .push(block, node_places(self.nodes, block), self.y_bound)
        {
            self.record_err(e);
            done(sc);
            return;
        }
        let latch = JoinLatch::new(2, done);
        let latch_right = Arc::clone(&latch);
        spawn(sc, move |sc| {
            self.solve_lt_col(
                sc,
                (p0, p_up, p1),
                (b11, b01),
                cont(move |sc| latch_right.arrive(sc)),
            );
        });
        self.solve_lt_col(
            sc,
            (p0, p_up, p1),
            (b10, b00),
            cont(move |sc| latch.arrive(sc)),
        );
    }

    fn invert_node_serial(&self, at: usize) -> Result<(), RslabError> {
        let [first, upper, second] = match self.nodes[at].kind {
            Kind::Leaf(_) => return Ok(()),
            Kind::SymSplit(kids) => kids,
            Kind::Split(_) => {
                return Err(RslabError::InvalidInput(
                    "invert met an unsymmetric diagonal split".to_string(),
                ));
            }
        };
        self.invert_node_serial(first)?;
        self.invert_node_serial(second)?;
        self.solve_lt_serial(first, upper)?;
        self.accum_x_serial((upper, false), (second, false), upper)?;
        flush_sums_serial(self.nodes, &self.x_sums, self.x_leaves, upper, self.x_bound)?;
        self.accum_x_serial((upper, false), (upper, true), first)?;
        clear_subtree_leaves(self.nodes, self.y_leaves, upper);
        flush_sums_serial(self.nodes, &self.x_sums, self.x_leaves, first, self.x_bound)
    }

    fn invert_node_in<'s>(&'s self, sc: &dyn Spawn<'s>, at: usize, done: Cont<'s>) {
        if self.is_failed() {
            done(sc);
            return;
        }
        let [first, upper, second] = match self.nodes[at].kind {
            Kind::Leaf(_) => {
                done(sc);
                return;
            }
            Kind::SymSplit(kids) => kids,
            Kind::Split(_) => {
                self.record_err(RslabError::InvalidInput(
                    "invert met an unsymmetric diagonal split".to_string(),
                ));
                done(sc);
                return;
            }
        };
        if !worth_fork::<T>(self.node_work[at]) {
            if let Err(e) = self.invert_node_serial(at) {
                self.record_err(e);
            }
            done(sc);
            return;
        }

        let latch_x00 = JoinLatch::new(
            2,
            cont(move |sc| {
                if self.is_failed() {
                    done(sc);
                    return;
                }
                self.accum_x_in(
                    sc,
                    (upper, false),
                    (upper, true),
                    first,
                    cont(move |sc| {
                        clear_subtree_leaves(self.nodes, self.y_leaves, upper);
                        if self.is_failed() {
                            done(sc);
                            return;
                        }
                        self.flush_x_in(sc, first, done);
                    }),
                );
            }),
        );

        let latch_x00_from_x01 = Arc::clone(&latch_x00);
        let latch_x01 = JoinLatch::new(
            2,
            cont(move |sc| {
                if self.is_failed() {
                    latch_x00_from_x01.arrive(sc);
                    return;
                }
                self.accum_x_in(
                    sc,
                    (upper, false),
                    (second, false),
                    upper,
                    cont(move |sc| {
                        if self.is_failed() {
                            latch_x00_from_x01.arrive(sc);
                            return;
                        }
                        self.flush_x_in(sc, upper, cont(move |sc| latch_x00_from_x01.arrive(sc)));
                    }),
                );
            }),
        );

        let latch_second = Arc::clone(&latch_x01);
        spawn(sc, move |sc| {
            self.invert_node_in(sc, second, cont(move |sc| latch_second.arrive(sc)));
        });
        spawn(sc, move |sc| {
            self.solve_lt_in(sc, first, upper, cont(move |sc| latch_x01.arrive(sc)));
        });
        self.invert_node_in(sc, first, cont(move |sc| latch_x00.arrive(sc)));
    }
}

const SYM_PASSES: [SymSweep; 3] = [SymSweep::Forward, SymSweep::Diagonal, SymSweep::Backward];

impl<T: Scalar> Preconditioner<T> for HLdlt<T> {
    fn apply(&self, r: &[T], z: &mut [T]) -> Result<(), RslabError> {
        self.apply_block(r, z, 1, self.inner.order.len())
    }

    fn apply_block(&self, r: &[T], z: &mut [T], s: usize, n: usize) -> Result<(), RslabError> {
        let _s = rsprobe::scope!("hldlt_apply");
        self.inner.apply_passes(r, z, s, n, &SYM_PASSES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hmatrix::{cross, BlockSource, Bounds, ClusterTree, Entries, Halving, LowRank};
    use crate::numeric::krylov::{LinearOperator, MixedPrecision};
    use crate::test_constants::{solve_backward_error, LAPACK_THRESHOLD, U64, UC32, UC64};
    use num_complex::Complex;

    struct PotentialKernel {
        pts: Vec<[f64; 3]>,
        boxes: Vec<Bounds>,
        eta: f64,
        tol: f64,
        complex: bool,
    }

    impl Entries<f64> for PotentialKernel {
        fn entry(&self, i: usize, j: usize) -> f64 {
            let r = Bounds::point(self.pts[i]).gap(&Bounds::point(self.pts[j]));
            let diag = if i == j { 6.0 } else { 0.0 };
            diag + 1.0 / (r + 0.05)
        }
    }

    impl Entries<Complex<f64>> for PotentialKernel {
        fn entry(&self, i: usize, j: usize) -> Complex<f64> {
            let r = Bounds::point(self.pts[i]).gap(&Bounds::point(self.pts[j]));
            let diag = if i == j {
                Complex::new(5.0, if self.complex { 1.5 } else { 0.0 })
            } else {
                Complex::new(0.0, 0.0)
            };
            let phase = Complex::new((2.0 * r).cos(), -(2.0 * r).sin());
            diag + phase / (r + 0.05)
        }
    }

    impl<T: Scalar> BlockSource<T> for PotentialKernel
    where
        Self: Entries<T>,
    {
        fn admissible(&self, rows: usize, cols: usize) -> bool {
            rows != cols && self.boxes[rows].apart(&self.boxes[cols], self.eta)
        }
        fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<T>> {
            cross(self, rows, cols, Bound::Relative(self.tol))
        }
    }

    fn grid_points(nx: usize, ny: usize) -> Vec<[f64; 3]> {
        let mut pts = Vec::with_capacity(nx * ny);
        for iy in 0..ny {
            for ix in 0..nx {
                pts.push([ix as f64 * 0.1, iy as f64 * 0.1, 0.0]);
            }
        }
        pts
    }

    fn rel_err<T: Scalar>(a: &[T], b: &[T]) -> f64 {
        let num = a
            .iter()
            .zip(b)
            .map(|(&x, &y)| (x - y).magnitude().powi(2))
            .sum::<f64>()
            .sqrt();
        let den = b
            .iter()
            .map(|&y| y.magnitude().powi(2))
            .sum::<f64>()
            .sqrt()
            .max(f64::MIN_POSITIVE);
        num / den
    }

    fn h_solve_bound(n: usize, tol: f64, u: f64) -> f64 {
        LAPACK_THRESHOLD * (n as f64).sqrt() * tol + solve_backward_error(n, u)
    }

    #[test]
    fn symmetric_hldlt_real_and_complex_accuracy_and_half_storage() {
        let pts = grid_points(16, 16);
        let n = pts.len();
        let supports: Vec<_> = pts.iter().map(|&p| Bounds::point(p)).collect();
        let tree = ClusterTree::bisected(&supports, 16, Halving::Median).unwrap();
        let boxes = tree.bounds(|u| supports[u]);
        let src = PotentialKernel {
            pts,
            boxes,
            eta: 1.5,
            tol: 1e-8,
            complex: true,
        };

        let full = HMatrix::<Complex<f64>>::build(&tree, &src).unwrap();
        let sym = HMatrix::<Complex<f64>>::build_symmetric(&tree, &src).unwrap();
        assert!(sym.stored() < full.stored() * 6 / 10);

        let tol = 1e-7;
        let hlu = full.lu(tol, 0.0).unwrap();
        let hldlt = sym.ldlt(tol, 0.0).unwrap();
        assert_eq!(hldlt.raised(), 0);
        assert!(
            hldlt.stored() < hlu.stored() * 6 / 10,
            "expected HLdlt ({}) ~ half of HLu ({})",
            hldlt.stored(),
            hlu.stored()
        );

        let s = 4;
        let mut rhs = vec![Complex::new(0.0, 0.0); n * s];
        for c in 0..s {
            for i in 0..n {
                rhs[c * n + i] = Complex::new(((i + 1) as f64).sin(), ((c + 1) as f64) * 0.2);
            }
        }
        let mut x = vec![Complex::new(0.0, 0.0); n * s];
        hldlt.apply_block(&rhs, &mut x, s, n).unwrap();
        let mut ax = vec![Complex::new(0.0, 0.0); n * s];
        sym.apply_block(&x, &mut ax, s);
        let err = rel_err(&ax, &rhs);
        let factor_bound = h_solve_bound(n, tol, UC64);
        assert!(err <= factor_bound, "complex HLdlt residual {err:.2e}");

        let inv = hldlt.invert(tol).unwrap();
        let mut ix = vec![Complex::new(0.0, 0.0); n * s];
        inv.apply_block(&rhs, &mut ix, s);
        sym.apply_block(&ix, &mut ax, s);
        let inv_err = rel_err(&ax, &rhs);
        let invert_bound = 2.0 * factor_bound;
        assert!(
            inv_err <= invert_bound,
            "complex HLdlt::invert residual {inv_err:.2e}"
        );
        let sym_entry_bound = solve_backward_error(n, UC64);
        for i in (0..n).step_by(17) {
            for j in (0..n).step_by(23) {
                let d = (inv.entry(i, j) - inv.entry(j, i)).magnitude();
                let scale = inv.entry(i, j).magnitude().max(1.0);
                assert!(
                    d <= sym_entry_bound * scale,
                    "asymmetric inverse at ({i},{j}): {d:.2e}"
                );
            }
        }

        let tol32 = 1e-4;
        let hldlt_f32 = sym.demoted().into_ldlt(tol32, 1e-7).unwrap();
        let inv_f32 = hldlt_f32.invert(tol32).unwrap();
        let rhs32: Vec<Complex<f32>> = rhs.iter().map(|v| v.demote()).collect();
        let mut ix32 = vec![Complex::new(0.0_f32, 0.0_f32); n * s];
        inv_f32.apply_block(&rhs32, &mut ix32, s);
        let ix32_64: Vec<Complex<f64>> = ix32.iter().map(|&v| Complex::<f64>::promote(v)).collect();
        sym.apply_block(&ix32_64, &mut ax, s);
        let inv32_err = rel_err(&ax, &rhs);
        let bound32 = h_solve_bound(n, tol32, UC32);
        assert!(
            inv32_err <= 2.0 * bound32,
            "complex f32 HLdlt::invert residual {inv32_err:.2e}"
        );

        let mp = MixedPrecision::new(hldlt_f32);
        let mut x32 = vec![Complex::new(0.0, 0.0); n * s];
        mp.apply_block(&rhs, &mut x32, s, n).unwrap();
        sym.apply_block(&x32, &mut ax, s);
        let err32 = rel_err(&ax, &rhs);
        assert!(err32 <= bound32, "complex f32 HLdlt residual {err32:.2e}");
    }

    #[test]
    fn symmetric_hldlt_indefinite_saddle_with_grouped_tree() {
        let m = 96;
        let n = 2 * m;
        let mut pts = Vec::with_capacity(n);
        for i in 0..m {
            pts.push([i as f64 * 0.1, 0.0, 0.0]);
        }
        for a in 0..m {
            pts.push([a as f64 * 0.1 + 0.05, 0.0, 0.0]);
        }
        let supports: Vec<_> = pts.iter().map(|&p| Bounds::point(p)).collect();
        let groups: Vec<Vec<usize>> = (0..m).map(|k| vec![k, m + k]).collect();
        let tree =
            ClusterTree::bisected_in_groups(&supports, &groups, 16, Halving::Median).unwrap();
        let boxes = tree.bounds(|u| supports[u]);

        struct SaddleSrc {
            m: usize,
            pts: Vec<[f64; 3]>,
            boxes: Vec<Bounds>,
        }
        impl Entries<Complex<f64>> for SaddleSrc {
            fn entry(&self, i: usize, j: usize) -> Complex<f64> {
                let m = self.m;
                if i < m && j < m {
                    let r = Bounds::point(self.pts[i]).gap(&Bounds::point(self.pts[j]));
                    let zs = if i == j && !i.is_multiple_of(4) {
                        Complex::new(0.2, 0.0)
                    } else {
                        Complex::new(0.0, 0.0)
                    };
                    zs + Complex::new(0.0, 1e-3 / (r + 0.05))
                } else if i < m && j >= m {
                    let a = j - m;
                    if a == i {
                        Complex::new(-1.0, 0.0)
                    } else if i + 1 == a {
                        Complex::new(1.0, 0.0)
                    } else {
                        Complex::new(0.0, 0.0)
                    }
                } else if i >= m && j < m {
                    let a = i - m;
                    if a == j {
                        Complex::new(-1.0, 0.0)
                    } else if j + 1 == a {
                        Complex::new(1.0, 0.0)
                    } else {
                        Complex::new(0.0, 0.0)
                    }
                } else {
                    let (a, b) = (i - m, j - m);
                    let r = Bounds::point(self.pts[m + a]).gap(&Bounds::point(self.pts[m + b]));
                    Complex::new(0.0, -1e-4 / (r + 0.05))
                }
            }
        }
        impl BlockSource<Complex<f64>> for SaddleSrc {
            fn admissible(&self, rows: usize, cols: usize) -> bool {
                rows != cols && self.boxes[rows].apart(&self.boxes[cols], 1.5)
            }
            fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<Complex<f64>>> {
                cross(self, rows, cols, Bound::Absolute(1e-8))
            }
        }

        let tol = 1e-9;
        let src = SaddleSrc { m, pts, boxes };
        let sym = HMatrix::<Complex<f64>>::build_symmetric(&tree, &src).unwrap();
        let hldlt = sym.ldlt(tol, 0.0).unwrap();
        assert_eq!(hldlt.raised(), 0);

        let rhs: Vec<Complex<f64>> = (0..n)
            .map(|i| Complex::new(((i + 1) as f64 * 0.13).cos(), ((i + 1) as f64 * 0.07).sin()))
            .collect();
        let mut x = vec![Complex::new(0.0, 0.0); n];
        hldlt.apply(&rhs, &mut x).unwrap();
        let mut ax = vec![Complex::new(0.0, 0.0); n];
        sym.apply(&x, &mut ax);
        let err = rel_err(&ax, &rhs);
        let bound = h_solve_bound(n, tol, UC64);
        assert!(err <= bound, "indefinite saddle HLdlt residual {err:.2e}");

        let inv = hldlt.invert(tol).unwrap();
        let mut ix = vec![Complex::new(0.0, 0.0); n];
        inv.apply(&rhs, &mut ix);
        sym.apply(&ix, &mut ax);
        let inv_err = rel_err(&ax, &rhs);
        assert!(
            inv_err <= 2.0 * bound,
            "indefinite saddle HLdlt::invert residual {inv_err:.2e}"
        );
    }

    #[test]
    fn symmetric_hldlt_and_invert_scale_invariance_determinism_and_errors() {
        let pts = grid_points(12, 12);
        let n = pts.len();
        let supports: Vec<_> = pts.iter().map(|&p| Bounds::point(p)).collect();
        let tree = ClusterTree::bisected(&supports, 16, Halving::Median).unwrap();
        let boxes = tree.bounds(|u| supports[u]);

        let base_src = PotentialKernel {
            pts: pts.clone(),
            boxes: boxes.clone(),
            eta: 1.5,
            tol: 1e-8,
            complex: false,
        };
        let full_r = HMatrix::<f64>::build(&tree, &base_src).unwrap();
        let sym_r = HMatrix::<f64>::build_symmetric(&tree, &base_src).unwrap();
        let reject_tol = 1e-6;
        assert!(sym_r.lu(reject_tol, 0.0).is_err());
        assert!(full_r.ldlt(reject_tol, 0.0).is_err());

        struct Scaled<'a> {
            inner: &'a PotentialKernel,
            scale: f64,
        }
        impl Entries<f64> for Scaled<'_> {
            fn entry(&self, i: usize, j: usize) -> f64 {
                self.scale * Entries::<f64>::entry(self.inner, i, j)
            }
        }
        impl BlockSource<f64> for Scaled<'_> {
            fn admissible(&self, rows: usize, cols: usize) -> bool {
                BlockSource::<f64>::admissible(self.inner, rows, cols)
            }
            fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<f64>> {
                cross(self, rows, cols, Bound::Relative(1e-8))
            }
        }

        let tol = 1e-7;
        let bound = h_solve_bound(n, tol, U64);
        let rhs: Vec<f64> = (0..n).map(|i| ((i + 1) as f64 * 0.17).sin()).collect();
        for scale in [1e-9_f64, 1.0, 1e9_f64] {
            let sc_src = Scaled {
                inner: &base_src,
                scale,
            };
            let h = HMatrix::<f64>::build_symmetric(&tree, &sc_src).unwrap();
            let fac = h.ldlt(tol, 0.0).unwrap();
            let inv = fac.invert(tol).unwrap();
            let mut x = vec![0.0; n];
            fac.apply(&rhs, &mut x).unwrap();
            let mut ax = vec![0.0; n];
            h.apply(&x, &mut ax);
            assert!(rel_err(&ax, &rhs) <= bound, "scale {scale} ldlt err");

            let mut ix = vec![0.0; n];
            inv.apply(&rhs, &mut ix);
            h.apply(&ix, &mut ax);
            assert!(
                rel_err(&ax, &rhs) <= 2.0 * bound,
                "scale {scale} invert err"
            );
        }

        let run_on = |t: usize| {
            crate::test_pool::on(t, || {
                let fac = sym_r.ldlt(tol, 0.0).unwrap();
                let inv = fac.invert(tol).unwrap();
                let mut x = vec![0.0; n];
                fac.apply(&rhs, &mut x).unwrap();
                let mut ix = vec![0.0; n];
                inv.apply(&rhs, &mut ix);
                (fac.stored(), inv.stored(), x, ix)
            })
        };
        let (s1, is1, x1, ix1) = run_on(1);
        let (s4, is4, x4, ix4) = run_on(4);
        let det_bound = solve_backward_error(n, U64);
        assert_eq!(s1, s4, "HLdlt stored differs between 1 and 4 threads");
        assert_eq!(
            is1, is4,
            "HLdlt::invert stored differs between 1 and 4 threads"
        );
        assert!(
            rel_err(&x1, &x4) <= det_bound,
            "HLdlt solve differs across threads"
        );
        assert!(
            rel_err(&ix1, &ix4) <= det_bound,
            "HLdlt::invert differs across threads"
        );

        let diag: Vec<f64> = (0..n)
            .map(|i| 0.5 + ((i * 7 + 3) % 11) as f64 * 0.2)
            .collect();
        let sym_sc = sym_r.scaled_symmetric(&diag).unwrap();
        let mut y_sc = vec![0.0; n];
        sym_sc.apply(&rhs, &mut y_sc);
        let d_rhs: Vec<f64> = rhs.iter().zip(&diag).map(|(&x, &d)| x * d).collect();
        let mut y_ref = vec![0.0; n];
        sym_r.apply(&d_rhs, &mut y_ref);
        for (o, &d) in y_ref.iter_mut().zip(&diag) {
            *o *= d;
        }
        assert!(
            rel_err(&y_sc, &y_ref) <= det_bound,
            "scaled_symmetric mismatch"
        );
    }

    #[test]
    fn symmetric_hldlt_invert_coarser_tol_p_regime_and_scale_invariance() {
        let pts = grid_points(16, 16);
        let n = pts.len();
        let supports: Vec<_> = pts.iter().map(|&p| Bounds::point(p)).collect();
        let tree = ClusterTree::bisected(&supports, 16, Halving::Median).unwrap();
        let boxes = tree.bounds(|u| supports[u]);
        let src = PotentialKernel {
            pts,
            boxes,
            eta: 1.5,
            tol: 1e-6,
            complex: true,
        };

        let factor_tol = 1e-5;
        let invert_tol = 3e-4;
        let sym = HMatrix::<Complex<f64>>::build_symmetric(&tree, &src).unwrap();
        let s = 4;
        let mut rhs = vec![Complex::new(0.0, 0.0); n * s];
        for c in 0..s {
            for i in 0..n {
                rhs[c * n + i] =
                    Complex::new(((i + 1) as f64 * 0.11).sin(), ((c + 1) as f64 * 0.23).cos());
            }
        }
        let rhs32: Vec<Complex<f32>> = rhs.iter().map(|v| v.demote()).collect();

        let run_f64 = |t: usize| {
            crate::test_pool::on(t, || {
                let fac = sym.ldlt(factor_tol, 0.0).unwrap();
                let inv = fac.invert(invert_tol).unwrap();
                let mut ix = vec![Complex::new(0.0, 0.0); n * s];
                inv.apply_block(&rhs, &mut ix, s);
                (inv, ix)
            })
        };
        let (inv64_1, ix64_1) = run_f64(1);
        let (inv64_4, ix64_4) = run_f64(4);
        assert_eq!(
            inv64_1.stored(),
            inv64_4.stored(),
            "complex f64 P-regime invert stored differs between 1 and 4 threads"
        );
        let det64 = solve_backward_error(n, UC64);
        assert!(
            rel_err(&ix64_1, &ix64_4) <= det64,
            "complex f64 P-regime invert differs across threads"
        );
        let mut ax = vec![Complex::new(0.0, 0.0); n * s];
        sym.apply_block(&ix64_4, &mut ax, s);
        let bound64 = 2.0 * h_solve_bound(n, invert_tol, UC64);
        let err64 = rel_err(&ax, &rhs);
        assert!(
            err64 <= bound64,
            "complex f64 P-regime invert residual {err64:.2e} > {bound64:.2e}"
        );
        for i in (0..n).step_by(17) {
            for j in (0..n).step_by(23) {
                let d = (inv64_4.entry(i, j) - inv64_4.entry(j, i)).magnitude();
                let scale = inv64_4.entry(i, j).magnitude().max(1.0);
                assert!(
                    d <= det64 * scale,
                    "complex f64 asymmetric inverse at ({i},{j}): {d:.2e}"
                );
            }
        }

        let run_f32 = |t: usize| {
            crate::test_pool::on(t, || {
                let fac = sym.demoted().into_ldlt(factor_tol, 1e-7).unwrap();
                let inv = fac.invert(invert_tol).unwrap();
                let mut ix = vec![Complex::new(0.0_f32, 0.0_f32); n * s];
                inv.apply_block(&rhs32, &mut ix, s);
                (inv, ix)
            })
        };
        let (inv32_1, ix32_1) = run_f32(1);
        let (inv32_4, ix32_4) = run_f32(4);
        assert_eq!(
            inv32_1.stored(),
            inv32_4.stored(),
            "complex f32 P-regime invert stored differs between 1 and 4 threads"
        );
        let det32 = solve_backward_error(n, UC32);
        assert!(
            rel_err(&ix32_1, &ix32_4) <= det32,
            "complex f32 P-regime invert differs across threads"
        );
        let ix32_64: Vec<Complex<f64>> =
            ix32_4.iter().map(|&v| Complex::<f64>::promote(v)).collect();
        sym.apply_block(&ix32_64, &mut ax, s);
        let bound32 = 2.0 * h_solve_bound(n, invert_tol, UC32);
        let err32 = rel_err(&ax, &rhs);
        assert!(
            err32 <= bound32,
            "complex f32 P-regime invert residual {err32:.2e} > {bound32:.2e}"
        );
        for i in (0..n).step_by(17) {
            for j in (0..n).step_by(23) {
                let d = (inv32_4.entry(i, j) - inv32_4.entry(j, i)).magnitude();
                let scale = inv32_4.entry(i, j).magnitude().max(1.0);
                assert!(
                    d <= det32 * scale,
                    "complex f32 asymmetric inverse at ({i},{j}): {d:.2e}"
                );
            }
        }

        struct ScaledComplex<'a> {
            inner: &'a PotentialKernel,
            scale: f64,
        }
        impl Entries<Complex<f64>> for ScaledComplex<'_> {
            fn entry(&self, i: usize, j: usize) -> Complex<f64> {
                Entries::<Complex<f64>>::entry(self.inner, i, j) * self.scale
            }
        }
        impl BlockSource<Complex<f64>> for ScaledComplex<'_> {
            fn admissible(&self, rows: usize, cols: usize) -> bool {
                BlockSource::<Complex<f64>>::admissible(self.inner, rows, cols)
            }
            fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<Complex<f64>>> {
                cross(self, rows, cols, Bound::Relative(self.inner.tol))
            }
        }
        for scale in [1e-9_f64, 1e12_f64] {
            let sc_src = ScaledComplex { inner: &src, scale };
            let h = HMatrix::<Complex<f64>>::build_symmetric(&tree, &sc_src).unwrap();
            let fac = h.ldlt(factor_tol, 0.0).unwrap();
            let inv = fac.invert(invert_tol).unwrap();
            let mut ix = vec![Complex::new(0.0, 0.0); n * s];
            inv.apply_block(&rhs, &mut ix, s);
            h.apply_block(&ix, &mut ax, s);
            let err = rel_err(&ax, &rhs);
            assert!(
                err <= bound64,
                "complex f64 P-regime invert residual at scale {scale:.0e}: {err:.2e} > {bound64:.2e}"
            );
        }
    }
}
