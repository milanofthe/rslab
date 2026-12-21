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
use std::sync::{Mutex, MutexGuard, OnceLock};

use crate::constants::{COUPLING_SCHEDULE_MIN_SCALARS, SWEEP_GROUP_COLS, SWEEP_GROUP_SCALARS};
use crate::dense::ldlt::Ldlt;
use crate::dense::mat::{Mat, MatMut, MatRef};
use crate::dense::qr::Bound;
use crate::error::RslabError;
use crate::numeric::krylov::Preconditioner;
use crate::parallel::{Graph, Ordered};
use crate::scalar::Scalar;
use rspool::{chunks_mut, join, map, map_owned, threads, Work};

use super::lu::{collect_leaves, cut_held, BlockKind};
use super::matrix::{apply_precond_block, Blocks, HMatrix, Held, Kind, Leaf, Node, APPLY_RATE};
use super::product::{Place, Schedule};
use super::sum::Sum;

const NONE: u32 = u32::MAX;

fn lock<X>(held: &Mutex<X>) -> MutexGuard<'_, X> {
    held.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy)]
enum SymSweep {
    Forward,
    Diagonal,
    Backward,
}

#[derive(Clone, Copy, Debug)]
enum SymOp {
    Push(u32),
    Merge(u32),
    Product {
        into: u32,
        left: u32,
        diag: u32,
        right: u32,
    },
    Factor {
        at: u32,
        leaf: u32,
    },
    Solve {
        pivot: u32,
        block: u32,
        leaf: u32,
    },
    Done(u32),
}

#[derive(Clone, Copy, Debug)]
enum SpotKids {
    None,
    Sym([u32; 3]),
    Full([u32; 4]),
}

#[derive(Clone, Copy, Debug)]
struct Spot {
    rows: u32,
    cols: u32,
    kids: SpotKids,
}

struct SymPlan<'a> {
    nodes: &'a [Node],
    spots: Vec<Spot>,
    ops: Vec<SymOp>,
    spot_owner: Vec<u32>,
    gates: Vec<(u32, u32)>,
}

struct Uses {
    writer: Vec<u32>,
    readers: Vec<Vec<u32>>,
    seen: Vec<u32>,
    edges: Vec<(u32, u32)>,
}

impl Uses {
    fn after(&mut self, op: u32, before: u32) {
        if before != NONE && before != op && self.seen[before as usize] != op {
            self.seen[before as usize] = op;
            self.edges.push((before, op));
        }
    }

    fn read(&mut self, op: u32, resource: usize) {
        self.after(op, self.writer[resource]);
        self.readers[resource].push(op);
    }

    fn write(&mut self, op: u32, resource: usize) {
        self.after(op, self.writer[resource]);
        for reader in std::mem::take(&mut self.readers[resource]) {
            self.after(op, reader);
        }
        self.writer[resource] = op;
    }
}

type Pending = Vec<(usize, usize, usize)>;

impl<'a> SymPlan<'a> {
    fn new(nodes: &'a [Node]) -> Result<Self, RslabError> {
        let spots = nodes
            .iter()
            .map(|node| Spot {
                rows: node.rows as u32,
                cols: node.cols as u32,
                kids: match node.kind {
                    Kind::Split(kids) => SpotKids::Full(kids.map(|k| k as u32)),
                    Kind::SymSplit(kids) => SpotKids::Sym(kids.map(|k| k as u32)),
                    Kind::Leaf(_) => SpotKids::None,
                },
            })
            .collect();
        let mut plan = SymPlan {
            nodes,
            spots,
            ops: Vec::new(),
            spot_owner: Vec::new(),
            gates: Vec::new(),
        };
        plan.ldlt(0, Vec::new(), NONE, NONE)?;
        Ok(plan)
    }

    fn full_halves(&self, at: usize) -> Option<[usize; 4]> {
        match self.nodes.get(at)?.kind {
            Kind::Split(kids) => Some(kids),
            Kind::SymSplit(_) | Kind::Leaf(_) => None,
        }
    }

    fn sym_halves(&self, at: usize) -> Option<[usize; 3]> {
        match self.nodes.get(at)?.kind {
            Kind::SymSplit(kids) => Some(kids),
            Kind::Split(_) | Kind::Leaf(_) => None,
        }
    }

    fn push_op(&mut self, op: SymOp, gate: u32) -> u32 {
        let idx = self.ops.len() as u32;
        self.ops.push(op);
        if gate != NONE {
            self.gates.push((idx, gate));
        }
        idx
    }

    fn split_pending_sym(&mut self, into: usize, pending: Pending, gate: u32) -> [Pending; 3] {
        let mut quadrants: [Pending; 3] = Default::default();
        for (left, diag, right) in pending {
            if let (Some(l), Some(d), Some(r)) = (
                self.full_halves(left),
                self.sym_halves(diag),
                self.full_halves(right),
            ) {
                // left^T D right into [first=(0,0), upper=(0,1), second=(1,1)].
                // l = [l00, l01, l10, l11], r = [r00, r01, r10, r11], d = [d0, _, d1].
                quadrants[0].push((l[0], d[0], r[0]));
                quadrants[0].push((l[2], d[2], r[2]));
                quadrants[1].push((l[0], d[0], r[1]));
                quadrants[1].push((l[2], d[2], r[3]));
                quadrants[2].push((l[1], d[0], r[1]));
                quadrants[2].push((l[3], d[2], r[3]));
            } else {
                self.push_op(
                    SymOp::Product {
                        into: into as u32,
                        left: left as u32,
                        diag: diag as u32,
                        right: right as u32,
                    },
                    gate,
                );
            }
        }
        quadrants
    }

    fn split_pending_full(&mut self, into: usize, pending: Pending, gate: u32) -> [Pending; 4] {
        let mut quadrants: [Pending; 4] = Default::default();
        for (left, diag, right) in pending {
            if let (Some(l), Some(d), Some(r)) = (
                self.full_halves(left),
                self.sym_halves(diag),
                self.full_halves(right),
            ) {
                // (i, j) quadrant of left^T D right:
                // row i of left^T uses col i of left: (l[i], d[0]) and (l[2 + i], d[2]).
                // col j of right uses col j of right: (r[j], d[0]) and (r[2 + j], d[2]).
                for (at, dst) in quadrants.iter_mut().enumerate() {
                    let (i, j) = (at / 2, at % 2);
                    dst.push((l[i], d[0], r[j]));
                    dst.push((l[2 + i], d[2], r[2 + j]));
                }
            } else {
                self.push_op(
                    SymOp::Product {
                        into: into as u32,
                        left: left as u32,
                        diag: diag as u32,
                        right: right as u32,
                    },
                    gate,
                );
            }
        }
        quadrants
    }

    fn ldlt(
        &mut self,
        diagonal: usize,
        pending: Pending,
        gate: u32,
        sibling_gate: u32,
    ) -> Result<u32, RslabError> {
        let [first, upper, second] = match self.nodes[diagonal].kind {
            Kind::SymSplit(kids) => kids,
            Kind::Leaf(leaf) => {
                for (left, diag, right) in pending {
                    self.update(diagonal, diagonal, left, diag, right, gate);
                }
                self.merge(diagonal);
                return Ok(self.push_op(
                    SymOp::Factor {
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
        let [q0, q1, mut q2] = self.split_pending_sym(diagonal, pending, gate);
        self.push_op(SymOp::Push(diagonal as u32), gate);
        let first_done = self.ldlt(first, q0, NONE, NONE)?;
        self.solve(first, upper, q1, sibling_gate)?;
        q2.push((upper, first, upper));
        self.ldlt(second, q2, sibling_gate, first_done)?;
        Ok(self.push_op(SymOp::Done(diagonal as u32), NONE))
    }

    fn solve(
        &mut self,
        pivot: usize,
        block: usize,
        pending: Pending,
        gate: u32,
    ) -> Result<(), RslabError> {
        let (p, b) = match (self.nodes[pivot].kind, self.nodes[block].kind) {
            (Kind::SymSplit(p), Kind::Split(b)) => (p, b),
            (_, Kind::Leaf(leaf)) => {
                for (left, diag, right) in pending {
                    self.update(block, block, left, diag, right, gate);
                }
                self.merge(block);
                self.push_op(
                    SymOp::Solve {
                        pivot: pivot as u32,
                        block: block as u32,
                        leaf: leaf as u32,
                    },
                    NONE,
                );
                return Ok(());
            }
            (Kind::Leaf(_), Kind::Split(_)) | (Kind::Split(_), _) | (_, Kind::SymSplit(_)) => {
                return Err(RslabError::InvalidInput(
                    "a symmetric block has halves incompatible with its diagonal cluster"
                        .to_string(),
                ));
            }
        };
        let [q0, q1, mut q2, mut q3] = self.split_pending_full(block, pending, gate);
        self.push_op(SymOp::Push(block as u32), gate);
        self.solve(p[0], b[0], q0, NONE)?;
        self.solve(p[0], b[1], q1, NONE)?;
        q2.push((p[1], p[0], b[0]));
        q3.push((p[1], p[0], b[1]));
        self.solve(p[2], b[2], q2, NONE)?;
        self.solve(p[2], b[3], q3, NONE)?;
        self.push_op(SymOp::Done(block as u32), NONE);
        Ok(())
    }

    fn update(
        &mut self,
        owner: usize,
        into: usize,
        left: usize,
        diag: usize,
        right: usize,
        gate: u32,
    ) {
        let (Some(l), Some(d), Some(r)) = (
            self.full_halves(left),
            self.sym_halves(diag),
            self.full_halves(right),
        ) else {
            self.push_op(
                SymOp::Product {
                    into: into as u32,
                    left: left as u32,
                    diag: diag as u32,
                    right: right as u32,
                },
                gate,
            );
            return;
        };
        let kids = match self.spots[into].kids {
            SpotKids::Full(kids) => kids,
            SpotKids::None => {
                let first = self.spots.len() as u32;
                for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    self.spots.push(Spot {
                        rows: self.spots[l[i]].cols,
                        cols: self.spots[r[j]].cols,
                        kids: SpotKids::None,
                    });
                    self.spot_owner.push(owner as u32);
                }
                let kids = std::array::from_fn(|kid| first + kid as u32);
                self.spots[into].kids = SpotKids::Full(kids);
                kids
            }
            SpotKids::Sym(_) => unreachable!("update only targets leaf spots"),
        };
        for (at, child) in kids.into_iter().enumerate() {
            let (i, j) = (at / 2, at % 2);
            self.update(owner, child as usize, l[i], d[0], r[j], gate);
            self.update(owner, child as usize, l[2 + i], d[2], r[2 + j], gate);
        }
    }

    fn merge(&mut self, at: usize) {
        match self.spots[at].kids {
            SpotKids::Full(kids) => {
                for kid in kids {
                    self.merge(kid as usize);
                }
                self.ops.push(SymOp::Merge(at as u32));
            }
            SpotKids::Sym(_) | SpotKids::None => {}
        }
    }

    fn spot_places(&self, at: usize) -> Vec<(usize, (usize, usize))> {
        match self.spots[at].kids {
            SpotKids::None => Vec::new(),
            SpotKids::Sym([k0, k1, k2]) => {
                let first = self.spots[k0 as usize];
                let r = first.rows as usize;
                vec![
                    (k0 as usize, (0, 0)),
                    (k1 as usize, (0, r)),
                    (k2 as usize, (r, r)),
                ]
            }
            SpotKids::Full([k0, k1, k2, k3]) => {
                let first = self.spots[k0 as usize];
                let (r, c) = (first.rows as usize, first.cols as usize);
                vec![
                    (k0 as usize, (0, 0)),
                    (k1 as usize, (0, c)),
                    (k2 as usize, (r, 0)),
                    (k3 as usize, (r, c)),
                ]
            }
        }
    }

    fn graph(&self) -> Graph {
        let sums = self.spots.len();
        let nodes = self.nodes.len();
        let resources = sums + nodes;
        let mut uses = Uses {
            writer: vec![NONE; resources],
            readers: vec![Vec::new(); resources],
            seen: vec![NONE; self.ops.len()],
            edges: Vec::new(),
        };
        let mut push_of = vec![NONE; nodes];
        let mut gate_idx = 0;
        for (op, &what) in self.ops.iter().enumerate() {
            let op = op as u32;
            if let Some(&(gop, gate)) = self.gates.get(gate_idx) {
                if gop == op {
                    uses.after(op, gate);
                    gate_idx += 1;
                }
            }
            match what {
                SymOp::Push(at) => {
                    let at = at as usize;
                    uses.write(op, at);
                    for (kid, _) in self.spot_places(at) {
                        uses.write(op, kid);
                        if kid < nodes {
                            push_of[kid] = op;
                        }
                    }
                }
                SymOp::Merge(at) => {
                    let at = at as usize;
                    uses.write(op, at);
                    for (kid, _) in self.spot_places(at) {
                        uses.write(op, kid);
                    }
                }
                SymOp::Product {
                    into,
                    left,
                    diag,
                    right,
                } => {
                    let (into, left, diag, right) =
                        (into as usize, left as usize, diag as usize, right as usize);
                    if into >= nodes {
                        let owner = self.spot_owner[into - nodes] as usize;
                        uses.after(op, push_of[owner]);
                    }
                    uses.read(op, sums + left);
                    uses.read(op, sums + diag);
                    uses.read(op, sums + right);
                    uses.write(op, into);
                }
                SymOp::Factor { at, .. } => {
                    let at = at as usize;
                    uses.write(op, at);
                    uses.write(op, sums + at);
                }
                SymOp::Solve { pivot, block, .. } => {
                    let (pivot, block) = (pivot as usize, block as usize);
                    uses.read(op, sums + pivot);
                    uses.write(op, block);
                    uses.write(op, sums + block);
                }
                SymOp::Done(at) => {
                    let at = at as usize;
                    for (kid, _) in self.spot_places(at) {
                        uses.read(op, sums + kid);
                    }
                    uses.write(op, sums + at);
                }
            }
        }
        Graph::new(self.ops.len(), &uses.edges)
    }
}

fn sweep_sym_node<T: Scalar>(
    nodes: &[Node],
    pivots: &[OnceLock<Ldlt<T>>],
    at: usize,
    pass: SymSweep,
    x: MatMut<'_, T>,
    mut recurse: impl FnMut(usize, SymSweep, MatMut<'_, T>) -> Result<(), RslabError>,
    apply_upper: impl FnOnce(usize, bool, MatRef<'_, T>, MatMut<'_, T>),
) -> Result<(), RslabError> {
    let [first, upper, second] = match nodes[at].kind {
        Kind::Leaf(leaf) => {
            let fac = pivots[leaf].get().ok_or_else(|| {
                RslabError::InvalidInput("a solve with a leaf that is not factored".to_string())
            })?;
            match pass {
                SymSweep::Forward => fac.forward(x),
                SymSweep::Diagonal => fac.diagonal(x),
                SymSweep::Backward => fac.backward(x),
            }
            return Ok(());
        }
        Kind::SymSplit(kids) => kids,
        Kind::Split(_) => {
            return Err(RslabError::InvalidInput(
                "symmetric sweep met an unsymmetric diagonal split".to_string(),
            ));
        }
    };
    let (mut x0, mut x1) = x.split_rows(nodes[first].rows);
    match pass {
        SymSweep::Forward => {
            recurse(first, pass, x0.rb_mut())?;
            apply_upper(upper, true, x0.rb(), x1.rb_mut());
            recurse(second, pass, x1)
        }
        SymSweep::Diagonal => {
            recurse(first, pass, x0)?;
            recurse(second, pass, x1)
        }
        SymSweep::Backward => {
            recurse(second, pass, x1.rb_mut())?;
            apply_upper(upper, false, x1.rb(), x0.rb_mut());
            recurse(first, pass, x0)
        }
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
            let fac = pivots[leaf].get().ok_or_else(|| {
                RslabError::InvalidInput("diagonal scale with an unfactored leaf".to_string())
            })?;
            fac.mul_diagonal(x, y);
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
    plan: &'a SymPlan<'a>,
    leaves: Ordered<Leaf<T>>,
    pivots: Vec<OnceLock<Ldlt<T>>>,
    sums: Vec<Mutex<Option<Box<Sum<T>>>>>,
    bound: Bound,
    floor: f64,
    raised: AtomicUsize,
}

impl<T: Scalar> SymElimination<'_, T> {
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

    fn blocks(&self) -> Blocks<'_, Ordered<Leaf<T>>> {
        Blocks {
            nodes: self.plan.nodes,
            leaves: &self.leaves,
        }
    }

    fn block_kind(&self, at: usize) -> BlockKind {
        let Some(node) = self.plan.nodes.get(at) else {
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
        let Kind::Leaf(leaf) = self.plan.nodes.get(at)?.kind else {
            return None;
        };
        match self.leaves.read(leaf) {
            Leaf::Dense(m) => Some(m),
            Leaf::LowRank(_) => None,
        }
    }

    fn low_rank_leaf(&self, at: usize) -> Option<&super::low_rank::LowRank<T>> {
        let Kind::Leaf(leaf) = self.plan.nodes.get(at)?.kind else {
            return None;
        };
        match self.leaves.read(leaf) {
            Leaf::LowRank(lr) => Some(lr),
            Leaf::Dense(_) => None,
        }
    }

    fn sweep_pivot(&self, at: usize, pass: SymSweep, x: MatMut<'_, T>) -> Result<(), RslabError> {
        let blocks = self.blocks();
        sweep_sym_node(
            self.plan.nodes,
            &self.pivots,
            at,
            pass,
            x,
            |node, p, v| self.sweep_pivot(node, p, v),
            |upper, transposed, solved, open| {
                blocks.apply_add(upper, transposed, -T::one(), solved, open);
            },
        )
    }

    fn mul_d(&self, diag: usize, x: MatRef<'_, T>) -> Result<Mat<T>, RslabError> {
        let mut out = Mat::zeros(x.rows(), x.cols());
        mul_diagonal_sweep(self.plan.nodes, &self.pivots, diag, x, out.as_mut())?;
        Ok(out)
    }

    /// Computes `into -= left^T * D_diag * right`.
    fn product(
        &self,
        into: usize,
        left: usize,
        diag: usize,
        right: usize,
    ) -> Result<(), RslabError> {
        let (plan, one) = (self.plan, T::one());
        let (inner, rows, cols) = (
            plan.spots[left].rows as usize,
            plan.spots[left].cols as usize,
            plan.spots[right].cols as usize,
        );
        let blocks = self.blocks();
        let left_t_times = |x: MatRef<'_, T>| {
            let mut out = Mat::zeros(rows, x.cols());
            blocks.apply_add(left, true, one, x, out.as_mut());
            out
        };
        let right_t_times = |x: MatRef<'_, T>| {
            let mut out = Mat::zeros(cols, x.cols());
            blocks.apply_add(right, true, one, x, out.as_mut());
            out
        };
        let add = |u: MatRef<'_, T>, v: MatRef<'_, T>| {
            let _s = rsprobe::scope!(TRACE, "add");
            self.with_sum(into, |sum| sum.add(-one, (0, 0), u, v, self.bound))
        };
        let dense_of = |at: usize, transposed: bool, r: usize, c: usize| {
            let mut out = Mat::zeros(r, c);
            blocks.to_dense(at, transposed, out.as_mut());
            out
        };

        match (self.block_kind(left), self.block_kind(right)) {
            (BlockKind::LowRank(0), _) | (_, BlockKind::LowRank(0)) => Ok(()),
            (BlockKind::LowRank(ra), BlockKind::LowRank(rb)) if rb < ra => {
                let Some(b) = self.low_rank_leaf(right) else {
                    return Ok(());
                };
                let (u, v) = b.factors();
                let du = self.mul_d(diag, u)?;
                add(left_t_times(du.as_ref()).as_ref(), v)
            }
            (BlockKind::LowRank(_), _) => {
                let Some(a) = self.low_rank_leaf(left) else {
                    return Ok(());
                };
                let (u, v) = a.factors();
                let du = self.mul_d(diag, u)?;
                add(v, right_t_times(du.as_ref()).as_ref())
            }
            (_, BlockKind::LowRank(_)) => {
                let Some(b) = self.low_rank_leaf(right) else {
                    return Ok(());
                };
                let (u, v) = b.factors();
                let du = self.mul_d(diag, u)?;
                add(left_t_times(du.as_ref()).as_ref(), v)
            }
            (BlockKind::Dense, BlockKind::Dense) => {
                let (Some(a), Some(b)) = (self.dense_leaf(left), self.dense_leaf(right)) else {
                    return Ok(());
                };
                let db = self.mul_d(diag, b.as_ref())?;
                add(a.as_ref().t(), db.as_ref().t())
            }
            (BlockKind::Dense, BlockKind::Split) if rows <= inner => {
                let Some(a) = self.dense_leaf(left) else {
                    return Ok(());
                };
                let da = self.mul_d(diag, a.as_ref())?;
                add(
                    Mat::identity(rows).as_ref(),
                    right_t_times(da.as_ref()).as_ref(),
                )
            }
            (BlockKind::Dense, BlockKind::Split) => {
                let Some(a) = self.dense_leaf(left) else {
                    return Ok(());
                };
                let r_dense = dense_of(right, false, inner, cols);
                let dr = self.mul_d(diag, r_dense.as_ref())?;
                add(a.as_ref().t(), dr.as_ref().t())
            }
            (BlockKind::Split, BlockKind::Dense) if cols <= inner => {
                let Some(b) = self.dense_leaf(right) else {
                    return Ok(());
                };
                let db = self.mul_d(diag, b.as_ref())?;
                add(
                    left_t_times(db.as_ref()).as_ref(),
                    Mat::identity(cols).as_ref(),
                )
            }
            (BlockKind::Split, BlockKind::Dense) => {
                let Some(b) = self.dense_leaf(right) else {
                    return Ok(());
                };
                let db = self.mul_d(diag, b.as_ref())?;
                add(dense_of(left, true, rows, inner).as_ref(), db.as_ref().t())
            }
            (BlockKind::Split, BlockKind::Split) => {
                let r_dense = dense_of(right, false, inner, cols);
                let dr = self.mul_d(diag, r_dense.as_ref())?;
                add(dense_of(left, true, rows, inner).as_ref(), dr.as_ref().t())
            }
        }
    }

    fn run(&self, op: SymOp) -> Result<(), RslabError> {
        match op {
            SymOp::Push(at) => {
                let _s = rsprobe::scope!(TRACE, "push");
                let at = at as usize;
                let Some(mut whole) = self.taken(at) else {
                    return Ok(());
                };
                whole.settle(self.bound)?;
                for (kid, place) in self.plan.spot_places(at) {
                    self.with_sum(kid, |sum| sum.add_part_of(&whole, place, self.bound))?;
                }
                Ok(())
            }
            SymOp::Merge(at) => {
                let _s = rsprobe::scope!(TRACE, "merge");
                let at = at as usize;
                for (kid, place) in self.plan.spot_places(at) {
                    let Some(mut part) = self.taken(kid) else {
                        continue;
                    };
                    part.settle(self.bound)?;
                    self.with_sum(at, |sum| sum.add_part(&part, place, self.bound))?;
                }
                Ok(())
            }
            SymOp::Product {
                into,
                left,
                diag,
                right,
            } => {
                let _s = rsprobe::scope!(TRACE, "product");
                self.product(into as usize, left as usize, diag as usize, right as usize)
            }
            SymOp::Done(_) => Ok(()),
            SymOp::Factor { at, leaf } => {
                let _s = rsprobe::scope!(TRACE, "leaf");
                let (at, leaf) = (at as usize, leaf as usize);
                // SAFETY: the graph runs Factor after all updates to leaf and before
                // any downstream read of leaf.
                let held_slot = unsafe { self.leaves.write(leaf) };
                let mut held = std::mem::replace(held_slot, Leaf::Dense(Mat::zeros(0, 0)));
                if let Some(sum) = self.taken(at) {
                    sum.add_to(&mut held, self.bound)?;
                }
                let Leaf::Dense(entries) = held else {
                    return Err(RslabError::InvalidInput(
                        "a block of a cluster with itself is admissible".to_string(),
                    ));
                };
                let (fac, raised) = Ldlt::factor_raising(entries, self.floor)
                    .ok_or(RslabError::NumericallyRankDeficient)?;
                self.raised.fetch_add(raised, Ordering::Relaxed);
                self.pivots[leaf].get_or_init(|| fac);
                Ok(())
            }
            SymOp::Solve { pivot, block, leaf } => {
                let _s = rsprobe::scope!(TRACE, "solve");
                let (pivot, block, leaf) = (pivot as usize, block as usize, leaf as usize);
                // SAFETY: exclusive ownership of leaf during Solve.
                let held_slot = unsafe { self.leaves.write(leaf) };
                let mut held = std::mem::replace(held_slot, Leaf::Dense(Mat::zeros(0, 0)));
                if let Some(sum) = self.taken(block) {
                    sum.add_to(&mut held, self.bound)?;
                }
                {
                    let _s = rsprobe::scope!(TRACE, "sweep");
                    match &mut held {
                        Leaf::Dense(entries) => {
                            self.sweep_pivot(pivot, SymSweep::Forward, entries.as_mut())?;
                            self.sweep_pivot(pivot, SymSweep::Diagonal, entries.as_mut())?;
                        }
                        Leaf::LowRank(lr) => {
                            self.sweep_pivot(pivot, SymSweep::Forward, lr.factors_mut().0)?;
                            self.sweep_pivot(pivot, SymSweep::Diagonal, lr.factors_mut().0)?;
                        }
                    }
                }
                // SAFETY: exclusive ownership of leaf during Solve.
                let held_slot = unsafe { self.leaves.write(leaf) };
                *held_slot = held;
                Ok(())
            }
        }
    }
}

struct SymScheduled<'a, T> {
    places: &'a [Place],
    leaves: &'a [Leaf<T>],
    schedules: &'a [Option<Box<Schedule>>],
}

impl<T> Clone for SymScheduled<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SymScheduled<'_, T> {}

struct SymFactors<'a, T> {
    blocks: Blocks<'a, [Leaf<T>]>,
    pivots: &'a [OnceLock<Ldlt<T>>],
    apply: Option<SymScheduled<'a, T>>,
    grouped: bool,
}

impl<T> Clone for SymFactors<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SymFactors<'_, T> {}

impl<T: Scalar> SymFactors<'_, T> {
    fn side_by_side(
        self,
        at: usize,
        pass: SymSweep,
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
        let alone = SymFactors {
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

    fn sweep(self, at: usize, pass: SymSweep, x: MatMut<'_, T>) -> Result<(), RslabError> {
        let small = self.blocks.nodes[at].stored <= SWEEP_GROUP_SCALARS;
        if self.grouped && small && x.cols() > SWEEP_GROUP_COLS {
            return self.side_by_side(at, pass, x, SWEEP_GROUP_COLS);
        }
        sweep_sym_node(
            self.blocks.nodes,
            self.pivots,
            at,
            pass,
            x,
            |node, p, v| self.sweep(node, p, v),
            |upper, transposed, solved, open| {
                if !transposed {
                    if let Some(sched) = self.apply {
                        let enough_work = self.blocks.nodes[upper]
                            .stored
                            .saturating_mul(solved.cols())
                            >= COUPLING_SCHEDULE_MIN_SCALARS;
                        if enough_work {
                            if let Some(schedule) = sched.schedules[upper].as_deref() {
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
                    .apply_add(upper, transposed, -T::one(), solved, open);
            },
        )
    }
}

fn build_sym_coupling_schedules<T: Scalar>(
    nodes: &[Node],
    places: &[Place],
    leaves: &[Leaf<T>],
) -> Vec<Option<Box<Schedule>>> {
    let mut schedules: Vec<Option<Box<Schedule>>> = (0..nodes.len()).map(|_| None).collect();
    let mut subset = Vec::new();
    let mut stack = vec![(0usize, 0usize, 0usize)];
    while let Some((at, row0, col0)) = stack.pop() {
        let Kind::SymSplit([first, upper, second]) = nodes[at].kind else {
            continue;
        };
        let r0 = nodes[first].rows;
        if matches!(nodes[upper].kind, Kind::Split(_)) && nodes[upper].stored > 0 {
            subset.clear();
            collect_leaves(nodes, upper, &mut subset);
            let sched = Schedule::for_leaves(
                nodes[upper].rows,
                (row0, col0 + r0),
                places,
                leaves,
                &subset,
            );
            if sched.slabs_len() > 1 {
                schedules[upper] = Some(Box::new(sched));
            }
        }
        stack.push((first, row0, col0));
        stack.push((second, row0 + r0, col0 + r0));
    }
    schedules
}

/// The symmetric LDL^T factorization (`A = L D L^T`, without conjugation) of a
/// symmetric [`HMatrix`] at a truncation tolerance ([`HMatrix::ldlt`],
/// [`HMatrix::into_ldlt`]).
pub struct HLdlt<T> {
    pub(super) order: Vec<usize>,
    pub(super) position: Vec<usize>,
    pub(super) nodes: Vec<Node>,
    pub(super) leaves: Vec<Leaf<T>>,
    pub(super) places: Vec<Place>,
    pub(super) schedules: Vec<Option<Box<Schedule>>>,
    pub(super) pivots: Vec<OnceLock<Ldlt<T>>>,
    pub(super) raised: usize,
}

fn eliminated_sym<T: Scalar>(
    order: Vec<usize>,
    position: Vec<usize>,
    mut nodes: Vec<Node>,
    leaves: Vec<Leaf<T>>,
    places: Vec<Place>,
    bound: Bound,
    floor: f64,
) -> Result<HLdlt<T>, RslabError> {
    let (leaves, pivots, raised) = {
        let plan = {
            let _s = rsprobe::scope!(DEBUG, "plan");
            SymPlan::new(&nodes)?
        };
        let work = SymElimination {
            plan: &plan,
            pivots: (0..leaves.len()).map(|_| OnceLock::new()).collect(),
            leaves: Ordered::new(leaves),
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
                plan.graph()
            };
            let (failed, error) = (AtomicBool::new(false), Mutex::new(None));
            graph.run(&|at| {
                if failed.load(Ordering::Relaxed) {
                    return;
                }
                if let Err(e) = work.run(plan.ops[at]) {
                    failed.store(true, Ordering::Relaxed);
                    lock(&error).get_or_insert(e);
                }
            });
            if let Some(e) = error.into_inner().unwrap_or_else(|e| e.into_inner()) {
                return Err(e);
            }
        }
        (
            work.leaves.into_inner(),
            work.pivots,
            work.raised.into_inner(),
        )
    };
    for at in (0..nodes.len()).rev() {
        nodes[at].stored = match nodes[at].kind {
            Kind::Leaf(leaf) => pivots[leaf]
                .get()
                .map_or_else(|| leaves[leaf].stored(), Ldlt::stored),
            Kind::Split(kids) => kids.iter().map(|&kid| nodes[kid].stored).sum(),
            Kind::SymSplit(kids) => kids.iter().map(|&kid| nodes[kid].stored).sum(),
        };
    }
    let schedules = build_sym_coupling_schedules(&nodes, &places, &leaves);
    let hldlt = HLdlt {
        order,
        position,
        nodes,
        leaves,
        places,
        schedules,
        pivots,
        raised,
    };
    rsprobe::max!(DEBUG, "max_rank", hldlt.max_rank());
    Ok(hldlt)
}

impl<T: Scalar> HMatrix<T> {
    fn holds_symmetric_triangle(&self) -> Result<(), RslabError> {
        if !self.mirrored || self.nodes.is_empty() {
            return Err(RslabError::InvalidInput(
                "LDL^T takes a symmetric HMatrix built with build_symmetric".into(),
            ));
        }
        Ok(())
    }

    /// The symmetric LDL^T factorization (`A = L D L^T`, without conjugation)
    /// of a matrix built with [`HMatrix::build_symmetric`], keeping the matrix.
    /// [`into_ldlt`](Self::into_ldlt) factors in place without copying blocks.
    pub fn ldlt(&self, tol: f64, floor: f64) -> Result<HLdlt<T>, RslabError> {
        let _s = rsprobe::scope!("hldlt");
        self.holds_symmetric_triangle()?;
        let (bound, entries) = self.diagonal_bound(tol);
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
        eliminated_sym(
            self.order.clone(),
            self.position.clone(),
            self.nodes.clone(),
            leaves,
            self.places.clone(),
            bound,
            floor,
        )
    }

    /// The symmetric LDL^T factorization of [`ldlt`](Self::ldlt) in place,
    /// consuming the matrix so no block is held twice.
    pub fn into_ldlt(self, tol: f64, floor: f64) -> Result<HLdlt<T>, RslabError> {
        let _s = rsprobe::scope!("hldlt");
        self.holds_symmetric_triangle()?;
        let (bound, entries) = self.diagonal_bound(tol);
        let leaves = {
            let _s = rsprobe::scope!(DEBUG, "cut");
            let cut = map_owned(self.leaves, entries, |held| cut_held(held, bound));
            cut.into_iter().collect::<Result<Vec<_>, RslabError>>()?
        };
        eliminated_sym(
            self.order,
            self.position,
            self.nodes,
            leaves,
            self.places,
            bound,
            floor,
        )
    }
}

impl<T: Scalar> HLdlt<T> {
    /// The scalars held by the symmetric factors (upper triangle + diagonal leaves).
    pub fn stored(&self) -> usize {
        let pivots = self.pivots.iter().filter_map(OnceLock::get);
        self.leaves.iter().map(Leaf::stored).sum::<usize>()
            + pivots.map(Ldlt::stored).sum::<usize>()
    }

    /// The number of pivots raised to the floor during factorization.
    pub fn raised(&self) -> usize {
        self.raised
    }

    /// The largest rank of a low-rank block in the factors.
    pub fn max_rank(&self) -> usize {
        self.leaves.iter().map(Leaf::rank).max().unwrap_or(0)
    }

    /// Matrix order `n`.
    pub fn n(&self) -> usize {
        self.order.len()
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
        let n = self.order.len();
        if n == 0 {
            return Ok(HMatrix::from_symmetric_leaves(
                self.order.clone(),
                self.position.clone(),
                self.nodes.clone(),
                self.leaves.clone(),
                self.places.clone(),
            ));
        }

        // 1) Pre-invert every diagonal leaf in parallel and measure the scale of A^{-1}.
        let work_diag = Work::of(self.stored() as f64, APPLY_RATE.of::<T>());
        let init_x: Vec<(Leaf<T>, f64)> = map(self.leaves.len(), work_diag, |leaf| {
            if let Some(fac) = self.pivots[leaf].get() {
                let inv = fac.invert();
                let mut sq = 0.0_f64;
                for &v in inv.col_major() {
                    let m = v.magnitude();
                    sq += m * m;
                }
                (Leaf::Dense(inv), sq)
            } else {
                match &self.leaves[leaf] {
                    Leaf::Dense(m) => (Leaf::Dense(Mat::zeros(m.rows(), m.cols())), 0.0),
                    Leaf::LowRank(lr) => (
                        Leaf::LowRank(super::low_rank::LowRank::zero(lr.rows(), lr.cols())),
                        0.0,
                    ),
                }
            }
        });
        let squares: f64 = init_x.iter().map(|(_, sq)| *sq).sum();
        let scale = (squares / n.max(1) as f64).sqrt();
        let bound = Bound::Absolute(tol * scale);

        let x_leaves = Ordered::new(init_x.into_iter().map(|(l, _)| l).collect());
        let y_leaves = Ordered::new(self.leaves.clone());
        let ctx = InvertCtx {
            nodes: &self.nodes,
            u_leaves: &self.leaves,
            pivots: &self.pivots,
            x_leaves: &x_leaves,
            y_leaves: &y_leaves,
            bound,
        };
        ctx.invert_node(0)?;
        drop(y_leaves);
        Ok(HMatrix::from_symmetric_leaves(
            self.order.clone(),
            self.position.clone(),
            self.nodes.clone(),
            x_leaves.into_inner(),
            self.places.clone(),
        ))
    }
}

struct InvertCtx<'a, T> {
    nodes: &'a [Node],
    u_leaves: &'a [Leaf<T>],
    pivots: &'a [OnceLock<Ldlt<T>>],
    x_leaves: &'a Ordered<Leaf<T>>,
    y_leaves: &'a Ordered<Leaf<T>>,
    bound: Bound,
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

fn node_dims(nodes: &[Node], at: usize, transposed: bool) -> (usize, usize) {
    let node = nodes[at];
    if transposed {
        (node.cols, node.rows)
    } else {
        (node.rows, node.cols)
    }
}

fn leaf_kind<T: Scalar, L: super::matrix::Leaves<T> + ?Sized>(
    nodes: &[Node],
    leaves: &L,
    at: usize,
) -> BlockKind {
    match nodes[at].kind {
        Kind::Leaf(leaf) => match leaves.get(leaf) {
            Leaf::Dense(_) => BlockKind::Dense,
            Leaf::LowRank(lr) => BlockKind::LowRank(lr.rank()),
        },
        Kind::Split(_) | Kind::SymSplit(_) => BlockKind::Split,
    }
}

/// Computes `(U, V)` such that `U V^T = op(left) * op(right)` when at least one
/// operand is a leaf (or via dense conversion if both are splits).
fn leaf_product_uv<T, LL, RL>(
    nodes: &[Node],
    left_leaves: &LL,
    (left, lt): (usize, bool),
    right_leaves: &RL,
    (right, rt): (usize, bool),
) -> Option<(Mat<T>, Mat<T>)>
where
    T: Scalar,
    LL: super::matrix::Leaves<T> + ?Sized,
    RL: super::matrix::Leaves<T> + ?Sized,
{
    let one = T::one();
    let (rows, inner) = node_dims(nodes, left, lt);
    let (_, cols) = node_dims(nodes, right, rt);
    let l_blocks = Blocks {
        nodes,
        leaves: left_leaves,
    };
    let r_blocks = Blocks {
        nodes,
        leaves: right_leaves,
    };
    let left_times = |x: MatRef<'_, T>| {
        let mut out = Mat::zeros(rows, x.cols());
        l_blocks.apply_add(left, lt, one, x, out.as_mut());
        out
    };
    let right_t_times = |x: MatRef<'_, T>| {
        let mut out = Mat::zeros(cols, x.cols());
        r_blocks.apply_add(right, !rt, one, x, out.as_mut());
        out
    };
    fn dense_of<T: Scalar, L: super::matrix::Leaves<T> + ?Sized>(
        blocks: Blocks<'_, L>,
        at: usize,
        t: bool,
        r: usize,
        c: usize,
    ) -> Mat<T> {
        let mut out = Mat::zeros(r, c);
        blocks.to_dense(at, t, out.as_mut());
        out
    }
    fn lr_factors<T: Scalar>(
        leaf_ref: &Leaf<T>,
        t: bool,
    ) -> Option<(MatRef<'_, T>, MatRef<'_, T>)> {
        match leaf_ref {
            Leaf::LowRank(lr) => {
                let (u, v) = lr.factors();
                if t {
                    Some((v, u))
                } else {
                    Some((u, v))
                }
            }
            Leaf::Dense(_) => None,
        }
    }

    match (
        leaf_kind(nodes, left_leaves, left),
        leaf_kind(nodes, right_leaves, right),
    ) {
        (BlockKind::LowRank(0), _) | (_, BlockKind::LowRank(0)) => None,
        (BlockKind::LowRank(ra), BlockKind::LowRank(rb)) if rb < ra => {
            let Kind::Leaf(rl) = nodes[right].kind else {
                return None;
            };
            let (ru, rv) = lr_factors(right_leaves.get(rl), rt)?;
            Some((left_times(ru), rv.to_mat()))
        }
        (BlockKind::LowRank(_), _) => {
            let Kind::Leaf(ll) = nodes[left].kind else {
                return None;
            };
            let (lu, lv) = lr_factors(left_leaves.get(ll), lt)?;
            Some((lu.to_mat(), right_t_times(lv)))
        }
        (_, BlockKind::LowRank(_)) => {
            let Kind::Leaf(rl) = nodes[right].kind else {
                return None;
            };
            let (ru, rv) = lr_factors(right_leaves.get(rl), rt)?;
            Some((left_times(ru), rv.to_mat()))
        }
        (BlockKind::Dense, BlockKind::Dense) => {
            let a = dense_of(l_blocks, left, lt, rows, inner);
            let b_t = dense_of(r_blocks, right, !rt, cols, inner);
            Some((a, b_t))
        }
        (BlockKind::Dense, BlockKind::Split) if rows <= inner => {
            let a_t = dense_of(l_blocks, left, !lt, inner, rows);
            Some((Mat::identity(rows), right_t_times(a_t.as_ref())))
        }
        (BlockKind::Dense, BlockKind::Split) => {
            let a = dense_of(l_blocks, left, lt, rows, inner);
            let b_t = dense_of(r_blocks, right, !rt, cols, inner);
            Some((a, b_t))
        }
        (BlockKind::Split, BlockKind::Dense) if cols <= inner => {
            let b = dense_of(r_blocks, right, rt, inner, cols);
            Some((left_times(b.as_ref()), Mat::identity(cols)))
        }
        (BlockKind::Split, BlockKind::Dense) => {
            let a = dense_of(l_blocks, left, lt, rows, inner);
            let b_t = dense_of(r_blocks, right, !rt, cols, inner);
            Some((a, b_t))
        }
        (BlockKind::Split, BlockKind::Split) => {
            let a = dense_of(l_blocks, left, lt, rows, inner);
            let b_t = dense_of(r_blocks, right, !rt, cols, inner);
            Some((a, b_t))
        }
    }
}

/// Pushes a rank-k update `alpha * u * v^T` down into the leaves of `into`
/// (upper triangle only for `SymSplit`).
fn push_uv_into<T: Scalar>(
    nodes: &[Node],
    into_leaves: &Ordered<Leaf<T>>,
    into: usize,
    alpha: T,
    u: MatRef<'_, T>,
    v: MatRef<'_, T>,
    bound: Bound,
) -> Result<(), RslabError> {
    if u.cols() == 0 {
        return Ok(());
    }
    match nodes[into].kind {
        Kind::Leaf(leaf) => {
            let mut sum = Sum::zero(u.rows(), v.rows());
            sum.add(alpha, (0, 0), u, v, bound)?;
            // SAFETY: caller ensures exclusive ownership of into's leaves.
            let held = unsafe { into_leaves.write(leaf) };
            sum.add_to(held, bound)
        }
        Kind::Split([k00, k01, k10, k11]) => {
            let r = nodes[k00].rows;
            let c = nodes[k00].cols;
            let (u0, u1) = u.split_rows(r);
            let (v0, v1) = v.split_rows(c);
            push_uv_into(nodes, into_leaves, k00, alpha, u0, v0, bound)?;
            push_uv_into(nodes, into_leaves, k01, alpha, u0, v1, bound)?;
            push_uv_into(nodes, into_leaves, k10, alpha, u1, v0, bound)?;
            push_uv_into(nodes, into_leaves, k11, alpha, u1, v1, bound)
        }
        Kind::SymSplit([first, upper, second]) => {
            let r = nodes[first].rows;
            let (u0, u1) = u.split_rows(r);
            let (v0, v1) = v.split_rows(r);
            push_uv_into(nodes, into_leaves, first, alpha, u0, v0, bound)?;
            push_uv_into(nodes, into_leaves, upper, alpha, u0, v1, bound)?;
            push_uv_into(nodes, into_leaves, second, alpha, u1, v1, bound)
        }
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

/// Accumulates `alpha * op(left) * op(right)` into `sum` at offset `at`.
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
    LL: super::matrix::Leaves<T> + ?Sized,
    RL: super::matrix::Leaves<T> + ?Sized,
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
    if let Some((u, v)) = leaf_product_uv(
        nodes,
        left.leaves,
        (left.node, left.transposed),
        right.leaves,
        (right.node, right.transposed),
    ) {
        sum.add(alpha, at, u.as_ref(), v.as_ref(), bound)?;
    }
    Ok(())
}

/// Hierarchical block multiply-add `into += alpha * op(left) * op(right)`.
fn h_mul_add<T, LL, RL>(
    nodes: &[Node],
    left: Operand<'_, LL>,
    right: Operand<'_, RL>,
    alpha: T,
    into: (&Ordered<Leaf<T>>, usize),
    bound: Bound,
) -> Result<(), RslabError>
where
    T: Scalar,
    LL: super::matrix::Leaves<T> + ?Sized,
    RL: super::matrix::Leaves<T> + ?Sized,
{
    let (into_leaves, into_node) = into;
    let work_est = || {
        let flops = (nodes[left.node].stored.max(nodes[right.node].stored)) as f64;
        Work::of(flops, APPLY_RATE.of::<T>())
    };
    match (
        nodes[into_node].kind,
        node_children(nodes, left.node, left.transposed),
        node_children(nodes, right.node, right.transposed),
    ) {
        (Kind::SymSplit([i00, i01, i11]), Some(lc), Some(rc)) => {
            let do_diag = || -> Result<(), RslabError> {
                h_mul_add(
                    nodes,
                    left.sub(lc[0]),
                    right.sub(rc[0]),
                    alpha,
                    (into_leaves, i00),
                    bound,
                )?;
                h_mul_add(
                    nodes,
                    left.sub(lc[1]),
                    right.sub(rc[2]),
                    alpha,
                    (into_leaves, i00),
                    bound,
                )?;
                h_mul_add(
                    nodes,
                    left.sub(lc[2]),
                    right.sub(rc[1]),
                    alpha,
                    (into_leaves, i11),
                    bound,
                )?;
                h_mul_add(
                    nodes,
                    left.sub(lc[3]),
                    right.sub(rc[3]),
                    alpha,
                    (into_leaves, i11),
                    bound,
                )
            };
            let do_upper = || -> Result<(), RslabError> {
                h_mul_add(
                    nodes,
                    left.sub(lc[0]),
                    right.sub(rc[1]),
                    alpha,
                    (into_leaves, i01),
                    bound,
                )?;
                h_mul_add(
                    nodes,
                    left.sub(lc[1]),
                    right.sub(rc[3]),
                    alpha,
                    (into_leaves, i01),
                    bound,
                )
            };
            let (r1, r2) = join(work_est(), do_diag, do_upper);
            r1?;
            r2
        }
        (Kind::Split([i00, i01, i10, i11]), Some(lc), Some(rc)) => {
            let do_top = || -> Result<(), RslabError> {
                h_mul_add(
                    nodes,
                    left.sub(lc[0]),
                    right.sub(rc[0]),
                    alpha,
                    (into_leaves, i00),
                    bound,
                )?;
                h_mul_add(
                    nodes,
                    left.sub(lc[1]),
                    right.sub(rc[2]),
                    alpha,
                    (into_leaves, i00),
                    bound,
                )?;
                h_mul_add(
                    nodes,
                    left.sub(lc[0]),
                    right.sub(rc[1]),
                    alpha,
                    (into_leaves, i01),
                    bound,
                )?;
                h_mul_add(
                    nodes,
                    left.sub(lc[1]),
                    right.sub(rc[3]),
                    alpha,
                    (into_leaves, i01),
                    bound,
                )
            };
            let do_bot = || -> Result<(), RslabError> {
                h_mul_add(
                    nodes,
                    left.sub(lc[2]),
                    right.sub(rc[0]),
                    alpha,
                    (into_leaves, i10),
                    bound,
                )?;
                h_mul_add(
                    nodes,
                    left.sub(lc[3]),
                    right.sub(rc[2]),
                    alpha,
                    (into_leaves, i10),
                    bound,
                )?;
                h_mul_add(
                    nodes,
                    left.sub(lc[2]),
                    right.sub(rc[1]),
                    alpha,
                    (into_leaves, i11),
                    bound,
                )?;
                h_mul_add(
                    nodes,
                    left.sub(lc[3]),
                    right.sub(rc[3]),
                    alpha,
                    (into_leaves, i11),
                    bound,
                )
            };
            let (r1, r2) = join(work_est(), do_top, do_bot);
            r1?;
            r2
        }
        (Kind::Leaf(leaf), _, _) => {
            let (rows, cols) = (nodes[into_node].rows, nodes[into_node].cols);
            let mut sum = Sum::zero(rows, cols);
            accum_into_sum(nodes, left, right, alpha, (0, 0), &mut sum, bound)?;
            // SAFETY: caller ensures exclusive ownership of into's leaf.
            let held = unsafe { into_leaves.write(leaf) };
            sum.add_to(held, bound)
        }
        (Kind::Split(_) | Kind::SymSplit(_), _, _) => {
            if let Some((u, v)) = leaf_product_uv(
                nodes,
                left.leaves,
                (left.node, left.transposed),
                right.leaves,
                (right.node, right.transposed),
            ) {
                push_uv_into(
                    nodes,
                    into_leaves,
                    into_node,
                    alpha,
                    u.as_ref(),
                    v.as_ref(),
                    bound,
                )?;
            }
            Ok(())
        }
    }
}

impl<T: Scalar> InvertCtx<'_, T> {
    fn sweep_backward(&self, pivot: usize, x: MatMut<'_, T>) -> Result<(), RslabError> {
        let blocks = Blocks {
            nodes: self.nodes,
            leaves: self.u_leaves,
        };
        sweep_sym_node(
            self.nodes,
            self.pivots,
            pivot,
            SymSweep::Backward,
            x,
            |node, _, v| self.sweep_backward(node, v),
            |upper, transposed, solved, open| {
                blocks.apply_add(upper, transposed, -T::one(), solved, open);
            },
        )
    }

    /// Solves `L_pivot^T Y = B` in place inside `y_leaves[block]`.
    fn solve_lt(&self, pivot: usize, block: usize) -> Result<(), RslabError> {
        match (self.nodes[pivot].kind, self.nodes[block].kind) {
            (Kind::SymSplit([p0, p_up, p1]), Kind::Split([b00, b01, b10, b11])) => {
                let w = Work::of(self.nodes[block].stored as f64, APPLY_RATE.of::<T>());
                // 1) Solve bottom halves L_p1^T Y1* = B1* in parallel.
                let (r1, r2) = join(w, || self.solve_lt(p1, b10), || self.solve_lt(p1, b11));
                r1?;
                r2?;
                // 2) Update top halves B0* -= U_pup * Y1* in parallel.
                let (r3, r4) = join(
                    w,
                    || {
                        h_mul_add(
                            self.nodes,
                            Operand::new(self.u_leaves, p_up, false),
                            Operand::new(self.y_leaves, b10, false),
                            -T::one(),
                            (self.y_leaves, b00),
                            self.bound,
                        )
                    },
                    || {
                        h_mul_add(
                            self.nodes,
                            Operand::new(self.u_leaves, p_up, false),
                            Operand::new(self.y_leaves, b11, false),
                            -T::one(),
                            (self.y_leaves, b01),
                            self.bound,
                        )
                    },
                );
                r3?;
                r4?;
                // 3) Solve top halves L_p0^T Y0* = B0* in parallel.
                let (r5, r6) = join(w, || self.solve_lt(p0, b00), || self.solve_lt(p0, b01));
                r5?;
                r6
            }
            (_, Kind::Leaf(leaf)) => {
                // SAFETY: exclusive ownership of y_leaves[leaf] during solve_lt(block).
                let held = unsafe { self.y_leaves.write(leaf) };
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

    fn invert_node(&self, at: usize) -> Result<(), RslabError> {
        let [first, upper, second] = match self.nodes[at].kind {
            Kind::Leaf(_) => return Ok(()),
            Kind::SymSplit(kids) => kids,
            Kind::Split(_) => {
                return Err(RslabError::InvalidInput(
                    "invert met an unsymmetric diagonal split".to_string(),
                ));
            }
        };
        let w = Work::of(self.nodes[at].stored as f64, APPLY_RATE.of::<T>());
        // Step 1: X00_0 = inv(first), X11 = inv(second), and Y01 = L0^{-T} U01
        // all touch disjoint leaves of x_leaves and y_leaves.
        let ((r_first, r_second), r_y) = join(
            w,
            || join(w, || self.invert_node(first), || self.invert_node(second)),
            || self.solve_lt(first, upper),
        );
        r_first?;
        r_second?;
        r_y?;

        // Step 2: X01 = -Y01 * X11 (into x_leaves[upper]).
        h_mul_add(
            self.nodes,
            Operand::new(self.y_leaves, upper, false),
            Operand::new(self.x_leaves, second, false),
            -T::one(),
            (self.x_leaves, upper),
            self.bound,
        )?;

        // Step 3: X00 = X00_0 - Y01 * X01^T (upper triangle of x_leaves[first]).
        h_mul_add(
            self.nodes,
            Operand::new(self.y_leaves, upper, false),
            Operand::new(self.x_leaves, upper, true),
            -T::one(),
            (self.x_leaves, first),
            self.bound,
        )
    }
}

impl<T: Scalar> Preconditioner<T> for HLdlt<T> {
    fn apply(&self, r: &[T], z: &mut [T]) -> Result<(), RslabError> {
        self.apply_block(r, z, 1, self.order.len())
    }

    fn apply_block(&self, r: &[T], z: &mut [T], s: usize, n: usize) -> Result<(), RslabError> {
        let _s = rsprobe::scope!("hldlt_apply");
        let factors = SymFactors {
            blocks: Blocks {
                nodes: &self.nodes,
                leaves: &self.leaves[..],
            },
            pivots: &self.pivots[..],
            apply: Some(SymScheduled {
                places: &self.places[..],
                leaves: &self.leaves[..],
                schedules: &self.schedules[..],
            }),
            grouped: true,
        };
        apply_precond_block(&self.order, r, z, s, n, |x| {
            factors.sweep(0, SymSweep::Forward, x.as_mut())?;
            factors.sweep(0, SymSweep::Diagonal, x.as_mut())?;
            factors.sweep(0, SymSweep::Backward, x.as_mut())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hmatrix::{cross, BlockSource, Bounds, ClusterTree, Entries, Halving, LowRank};
    use crate::numeric::krylov::{LinearOperator, MixedPrecision};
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

    impl BlockSource<f64> for PotentialKernel {
        fn admissible(&self, rows: usize, cols: usize) -> bool {
            rows != cols && self.boxes[rows].apart(&self.boxes[cols], self.eta)
        }
        fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<f64>> {
            cross(self, rows, cols, Bound::Relative(self.tol))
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

    impl BlockSource<Complex<f64>> for PotentialKernel {
        fn admissible(&self, rows: usize, cols: usize) -> bool {
            rows != cols && self.boxes[rows].apart(&self.boxes[cols], self.eta)
        }
        fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<Complex<f64>>> {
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
            .max(1e-30);
        num / den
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

        // Complex-symmetric f64: compare HLdlt against HLu.
        let full = HMatrix::<Complex<f64>>::build(&tree, &src).unwrap();
        let sym = HMatrix::<Complex<f64>>::build_symmetric(&tree, &src).unwrap();
        assert!(sym.stored() < full.stored() * 6 / 10);

        let hlu = full.lu(1e-7, 0.0).unwrap();
        let hldlt = sym.ldlt(1e-7, 0.0).unwrap();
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
        assert!(err < 1e-6, "complex HLdlt residual {err:.2e}");

        // Algebraic symmetric H-matrix inversion: X = A^{-1} as symmetric HMatrix.
        let inv = hldlt.invert(1e-7).unwrap();
        let mut ix = vec![Complex::new(0.0, 0.0); n * s];
        inv.apply_block(&rhs, &mut ix, s);
        sym.apply_block(&ix, &mut ax, s);
        let inv_err = rel_err(&ax, &rhs);
        assert!(
            inv_err < 1e-5,
            "complex HLdlt::invert residual {inv_err:.2e}"
        );
        // Verify exact symmetry of inv entries: inv(i, j) == inv(j, i).
        for i in (0..n).step_by(17) {
            for j in (0..n).step_by(23) {
                let d = (inv.entry(i, j) - inv.entry(j, i)).magnitude();
                assert!(d < 1e-12, "asymmetric inverse at ({i},{j}): {d:.2e}");
            }
        }

        // MixedPrecision f32 HLdlt + f32 invert on Complex<f64>.
        let hldlt_f32 = sym.demoted().into_ldlt(1e-4, 1e-7).unwrap();
        let inv_f32 = hldlt_f32.invert(1e-4).unwrap();
        let rhs32: Vec<Complex<f32>> = rhs.iter().map(|v| v.demote()).collect();
        let mut ix32 = vec![Complex::new(0.0_f32, 0.0_f32); n * s];
        inv_f32.apply_block(&rhs32, &mut ix32, s);
        let ix32_64: Vec<Complex<f64>> = ix32.iter().map(|&v| Complex::<f64>::promote(v)).collect();
        sym.apply_block(&ix32_64, &mut ax, s);
        let inv32_err = rel_err(&ax, &rhs);
        assert!(
            inv32_err < 5e-3,
            "complex f32 HLdlt::invert residual {inv32_err:.2e}"
        );

        let mp = MixedPrecision::new(hldlt_f32);
        let mut x32 = vec![Complex::new(0.0, 0.0); n * s];
        mp.apply_block(&rhs, &mut x32, s, n).unwrap();
        sym.apply_block(&x32, &mut ax, s);
        let err32 = rel_err(&ax, &rhs);
        assert!(err32 < 2e-3, "complex f32 HLdlt residual {err32:.2e}");
    }

    #[test]
    fn symmetric_hldlt_indefinite_saddle_with_grouped_tree() {
        // Build a 1D-mesh saddle system [[Z, -D^T], [-D, -jk0 * Y]] where Z is tiny/zero
        // on some entries and Y -> 0 (quasi-static), pairing each patch with an incident edge.
        let m = 96; // edges (nd) and patches (np = m)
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

        let src = SaddleSrc { m, pts, boxes };
        let sym = HMatrix::<Complex<f64>>::build_symmetric(&tree, &src).unwrap();
        let hldlt = sym.ldlt(1e-9, 0.0).unwrap();
        assert_eq!(hldlt.raised(), 0);

        let rhs: Vec<Complex<f64>> = (0..n)
            .map(|i| Complex::new(((i + 1) as f64 * 0.13).cos(), ((i + 1) as f64 * 0.07).sin()))
            .collect();
        let mut x = vec![Complex::new(0.0, 0.0); n];
        hldlt.apply(&rhs, &mut x).unwrap();
        let mut ax = vec![Complex::new(0.0, 0.0); n];
        sym.apply(&x, &mut ax);
        let err = rel_err(&ax, &rhs);
        assert!(err < 1e-7, "indefinite saddle HLdlt residual {err:.2e}");

        // Algebraic inversion of the indefinite saddle matrix too!
        let inv = hldlt.invert(1e-9).unwrap();
        let mut ix = vec![Complex::new(0.0, 0.0); n];
        inv.apply(&rhs, &mut ix);
        sym.apply(&ix, &mut ax);
        let inv_err = rel_err(&ax, &rhs);
        assert!(
            inv_err < 1e-6,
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

        // 1) Error contracts: lu() rejects symmetric, ldlt() rejects unsymmetric.
        let base_src = PotentialKernel {
            pts: pts.clone(),
            boxes: boxes.clone(),
            eta: 1.5,
            tol: 1e-8,
            complex: false,
        };
        let full_r = HMatrix::<f64>::build(&tree, &base_src).unwrap();
        let sym_r = HMatrix::<f64>::build_symmetric(&tree, &base_src).unwrap();
        assert!(sym_r.lu(1e-6, 0.0).is_err());
        assert!(full_r.ldlt(1e-6, 0.0).is_err());

        // 2) Real f64 HLdlt + into_ldlt + invert + scale invariance across 1e-9 and 1e+9.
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

        let rhs: Vec<f64> = (0..n).map(|i| ((i + 1) as f64 * 0.17).sin()).collect();
        for scale in [1e-9_f64, 1.0, 1e9_f64] {
            let sc_src = Scaled {
                inner: &base_src,
                scale,
            };
            let h = HMatrix::<f64>::build_symmetric(&tree, &sc_src).unwrap();
            let fac = h.ldlt(1e-7, 0.0).unwrap();
            let inv = fac.invert(1e-7).unwrap();
            let mut x = vec![0.0; n];
            fac.apply(&rhs, &mut x).unwrap();
            let mut ax = vec![0.0; n];
            h.apply(&x, &mut ax);
            assert!(rel_err(&ax, &rhs) < 1e-6, "scale {scale} ldlt err");

            let mut ix = vec![0.0; n];
            inv.apply(&rhs, &mut ix);
            h.apply(&ix, &mut ax);
            assert!(rel_err(&ax, &rhs) < 1e-5, "scale {scale} invert err");
        }

        // 3) Thread determinism: 1 thread vs 4 threads give identical stored scalars and solves.
        let run_on = |t: usize| {
            crate::test_pool::on(t, || {
                let fac = sym_r.ldlt(1e-7, 0.0).unwrap();
                let inv = fac.invert(1e-7).unwrap();
                let mut x = vec![0.0; n];
                fac.apply(&rhs, &mut x).unwrap();
                let mut ix = vec![0.0; n];
                inv.apply(&rhs, &mut ix);
                (fac.stored(), inv.stored(), x, ix)
            })
        };
        let (s1, is1, x1, ix1) = run_on(1);
        let (s4, is4, x4, ix4) = run_on(4);
        assert_eq!(s1, s4, "HLdlt stored differs between 1 and 4 threads");
        assert_eq!(
            is1, is4,
            "HLdlt::invert stored differs between 1 and 4 threads"
        );
        assert!(
            rel_err(&x1, &x4) < 1e-13,
            "HLdlt solve differs across threads"
        );
        assert!(
            rel_err(&ix1, &ix4) < 1e-13,
            "HLdlt::invert differs across threads"
        );

        // 4) scaled_symmetric: D A D matches direct product without recompression.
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
        assert!(rel_err(&y_sc, &y_ref) < 1e-14, "scaled_symmetric mismatch");
    }
}
