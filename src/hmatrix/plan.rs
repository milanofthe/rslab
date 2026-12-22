//! The LU factorization of a hierarchical matrix as a list of operations on
//! its blocks, recorded from the structure of the matrix alone
//! ([`Plan::new`]), with the operations each of them waits for
//! ([`Plan::graph`]).
//!
//! Every block has a sum of the updates it has received
//! ([`Sum`](super::sum::Sum)). Elimination is left-looking: split-by-split
//! Schur updates are carried down to each quadrant and materialized into
//! [`Op::Product`] operations right before that quadrant is eliminated or
//! solved, so updates do not pile up across the trailing matrix. A product of
//! two blocks enters the sum of the block it updates where one of its factors
//! is a leaf, and splits into the eight products of its halves otherwise. A
//! block with halves settles its whole-block sum once ([`Op::Settle`]) and
//! each half pulls its part into its own sum after its local updates finish
//! ([`Op::PushTo`]). When multiple products target the same spot, a lowering
//! pass splits each product into a parallel term evaluation ([`Op::Term`])
//! followed by a binary tree of accumulations ([`Op::Accum`]) and full-sum
//! merges ([`Op::Combine`]). A leaf that two factors with halves update takes
//! their product on halves of its own, which hold a sum and no entries, and
//! gathers their sums before it is used ([`Op::Merge`]). A leaf takes its sum
//! when it is factored (`Op::Factor`) or solved against a diagonal block
//! (`Op::Solve`), after which it is final.
//!
//! An operation waits for the last one that wrote what it reads or writes:
//! the sum of a block, or its final entries. A block with halves is final
//! once its halves are (`Op::Done`), so an operation that reads it waits
//! for one operation and not for one of each of its leaves. Inside a split
//! diagonal block `[[first, upper], [lower, second]]`, the leading sub-block
//! of `second` pipelines freely with `first`, `upper`, and `lower`, while the
//! trailing three sub-blocks of `second` wait for `first` to finish so
//! concurrent worker threads do not materialize distant Schur sums ahead of
//! time. Operations that wait for none of each other are free to run side by
//! side, and the list in its order is one valid sequence.
//! <https://github.com/milanofthe/rslab/issues/311>

use crate::constants::REDUCTION_LEAF_PRODUCTS;
use crate::error::RslabError;
use crate::parallel::Graph;

use super::matrix::{Kind, Node};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Side {
    Lower,
    Upper,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Op {
    Settle {
        at: u32,
        kids: u8,
    },
    PushTo {
        from: u32,
        into: u32,
        row: u32,
        col: u32,
    },
    Merge(u32),
    Product {
        into: u32,
        left: u32,
        diag: u32,
        right: u32,
    },
    Combine {
        into: u32,
        src: u32,
    },
    Factor {
        at: u32,
        leaf: u32,
    },
    Solve {
        side: Side,
        pivot: u32,
        block: u32,
        leaf: u32,
    },
    Done(u32),
}

pub(super) type ParentPush = Option<(u32, (usize, usize))>;

#[derive(Clone, Copy, Debug)]
pub(super) enum SpotKids {
    None,
    Sym([u32; 3]),
    Full([u32; 4]),
}

impl SpotKids {
    pub(super) fn as_slice(&self) -> &[u32] {
        match self {
            SpotKids::None => &[],
            SpotKids::Sym(kids) => kids,
            SpotKids::Full(kids) => kids,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Spot {
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) kids: SpotKids,
}

pub(super) struct Plan<'a> {
    pub(super) nodes: &'a [Node],
    pub(super) spots: Vec<Spot>,
    pub(super) ops: Vec<Op>,
    pub(super) gates: Vec<(u32, u32)>,
}

pub(super) const NONE: u32 = u32::MAX;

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

pub(super) struct GraphMeta<'a> {
    pub(super) ops_len: usize,
    pub(super) nodes: usize,
    pub(super) spots: &'a [Spot],
    pub(super) gates: &'a [(u32, u32)],
    pub(super) barriers: &'a [bool],
}

fn op_weight(spots: &[Spot], op: Op) -> u64 {
    match op {
        Op::Factor { at, .. } => {
            let n = u64::from(spots[at as usize].rows);
            n.saturating_mul(n).saturating_mul(n).max(1)
        }
        Op::Solve {
            side, pivot, block, ..
        } => {
            let spot = spots[block as usize];
            let (rows, cols) = (u64::from(spot.rows), u64::from(spot.cols));
            let pivot_dim = match side {
                Side::Lower => u64::from(spots[pivot as usize].rows),
                Side::Upper => u64::from(spots[pivot as usize].cols),
            };
            rows.saturating_mul(cols).saturating_mul(pivot_dim).max(1)
        }
        Op::Product { into, .. } | Op::Combine { into, .. } | Op::PushTo { into, .. } => {
            let spot = spots[into as usize];
            u64::from(spot.rows)
                .saturating_mul(u64::from(spot.cols))
                .max(1)
        }
        Op::Settle { at, .. } | Op::Merge(at) => {
            let spot = spots[at as usize];
            u64::from(spot.rows)
                .saturating_mul(u64::from(spot.cols))
                .max(1)
        }
        Op::Done(_) => 1,
    }
}

pub(super) fn build_op_graph(
    meta: GraphMeta<'_>,
    kids_of: impl Fn(usize, &mut Vec<usize>),
    ops: &[Op],
) -> Graph {
    let GraphMeta {
        ops_len,
        nodes,
        spots,
        gates,
        barriers,
    } = meta;
    let sums = spots.len();
    let resources = sums + nodes;
    let mut uses = Uses {
        writer: vec![NONE; resources],
        readers: vec![Vec::new(); resources],
        seen: vec![NONE; ops_len],
        edges: Vec::new(),
    };
    let mut gate_idx = 0;
    let mut desc_stack = Vec::new();
    let mut kids = Vec::new();
    for (op, &what) in ops.iter().enumerate() {
        let op = op as u32;
        if let Some(&(gop, gate)) = gates.get(gate_idx) {
            if gop == op {
                uses.after(op, gate);
                gate_idx += 1;
            }
        }
        match what {
            Op::Settle { at, .. } => {
                uses.write(op, at as usize);
            }
            Op::PushTo { from, into, .. } => {
                uses.read(op, from as usize);
                uses.write(op, into as usize);
            }
            Op::Merge(at) => {
                let at = at as usize;
                uses.write(op, at);
                kids.clear();
                kids_of(at, &mut kids);
                for &kid in &kids {
                    uses.write(op, kid);
                }
            }
            Op::Product {
                into,
                left,
                diag,
                right,
            } => {
                uses.read(op, sums + left as usize);
                if diag != NONE {
                    uses.read(op, sums + diag as usize);
                }
                uses.read(op, sums + right as usize);
                uses.write(op, into as usize);
            }
            Op::Combine { into, src } => {
                uses.write(op, src as usize);
                uses.write(op, into as usize);
            }
            Op::Factor { at, .. } => {
                let at = at as usize;
                uses.write(op, at);
                uses.write(op, sums + at);
            }
            Op::Solve { pivot, block, .. } => {
                let (pivot, block) = (pivot as usize, block as usize);
                uses.read(op, sums + pivot);
                uses.write(op, block);
                uses.write(op, sums + block);
            }
            Op::Done(at) => {
                let at = at as usize;
                if barriers.get(at).copied().unwrap_or(false) {
                    desc_stack.clear();
                    desc_stack.push(at);
                    while let Some(cur) = desc_stack.pop() {
                        uses.write(op, sums + cur);
                        kids.clear();
                        kids_of(cur, &mut kids);
                        for &kid in &kids {
                            if kid < nodes {
                                desc_stack.push(kid);
                            }
                        }
                    }
                } else {
                    kids.clear();
                    kids_of(at, &mut kids);
                    for &kid in &kids {
                        uses.read(op, sums + kid);
                    }
                    uses.write(op, sums + at);
                }
            }
        }
    }
    let edges = uses.edges;
    drop(uses.writer);
    drop(uses.readers);
    drop(uses.seen);
    let weights: Vec<u64> = ops.iter().map(|&op| op_weight(spots, op)).collect();
    Graph::new_weighted(ops_len, &edges, &weights)
}

fn alloc_quad_spots<S>(
    spots: &mut Vec<S>,
    mut make: impl FnMut(&[S], usize, usize) -> S,
) -> [u32; 4] {
    let first = spots.len() as u32;
    let built = [
        make(spots, 0, 0),
        make(spots, 0, 1),
        make(spots, 1, 0),
        make(spots, 1, 1),
    ];
    spots.extend(built);
    std::array::from_fn(|kid| first + kid as u32)
}

fn build_reduction_tree(
    spots: &mut Vec<Spot>,
    dst: u32,
    count: usize,
    targets: &mut Vec<u32>,
    combines: &mut Vec<(u32, u32)>,
) {
    if count <= REDUCTION_LEAF_PRODUCTS {
        for _ in 0..count {
            targets.push(dst);
        }
        return;
    }
    let mid = count / 2;
    let parent = spots[dst as usize];
    let rhs = spots.len() as u32;
    spots.push(Spot {
        rows: parent.rows,
        cols: parent.cols,
        kids: SpotKids::None,
    });
    build_reduction_tree(spots, dst, mid, targets, combines);
    build_reduction_tree(spots, rhs, count - mid, targets, combines);
    combines.push((dst, rhs));
}

pub(super) fn for_each_quad(kids: [u32; 4], mut f: impl FnMut(usize, usize, usize)) {
    for (at, child) in kids.into_iter().enumerate() {
        f(child as usize, at / 2, at % 2);
    }
}

impl<'a> Plan<'a> {
    pub(super) fn empty(nodes: &'a [Node]) -> Self {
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
        Plan {
            nodes,
            spots,
            ops: Vec::new(),
            gates: Vec::new(),
        }
    }

    pub(super) fn new(nodes: &'a [Node]) -> Result<Self, RslabError> {
        let mut plan = Self::empty(nodes);
        plan.lu(0, Vec::new(), None, NONE, NONE)?;
        plan.lower_fan_in();
        Ok(plan)
    }

    pub(super) fn lower_fan_in(&mut self) {
        let n_spots = self.spots.len();
        let mut counts = vec![0usize; n_spots];
        let mut last_prod = vec![NONE; n_spots];
        for (idx, &op) in self.ops.iter().enumerate() {
            if let Op::Product { into, .. } = op {
                let into = into as usize;
                counts[into] += 1;
                last_prod[into] = idx as u32;
            }
        }
        let min_fan_in = 2 * REDUCTION_LEAF_PRODUCTS;
        if !counts.iter().any(|&c| c >= min_fan_in) {
            return;
        }

        struct ReductionTree {
            targets: Vec<u32>,
            combines: Vec<(u32, u32)>,
        }
        let mut trees: Vec<Option<ReductionTree>> = (0..n_spots).map(|_| None).collect();
        let mut extra_ops = 0usize;
        for (into, &count) in counts.iter().enumerate() {
            if count >= min_fan_in {
                let mut targets = Vec::with_capacity(count);
                let mut combines = Vec::with_capacity(count / REDUCTION_LEAF_PRODUCTS);
                build_reduction_tree(
                    &mut self.spots,
                    into as u32,
                    count,
                    &mut targets,
                    &mut combines,
                );
                extra_ops += combines.len();
                trees[into] = Some(ReductionTree { targets, combines });
            }
        }

        let old_ops = std::mem::take(&mut self.ops);
        let old_gates = std::mem::take(&mut self.gates);
        let mut new_ops = Vec::with_capacity(old_ops.len() + extra_ops);
        let mut new_gates = Vec::with_capacity(old_gates.len());
        let mut old_to_new = vec![NONE; old_ops.len()];
        let mut seen = vec![0usize; n_spots];
        let mut gate_idx = 0usize;

        for (old_idx, op) in old_ops.into_iter().enumerate() {
            let old_u32 = old_idx as u32;
            let gate = match old_gates.get(gate_idx) {
                Some(&(gop, target)) if gop == old_u32 => {
                    gate_idx += 1;
                    old_to_new[target as usize]
                }
                _ => NONE,
            };
            match op {
                Op::Product {
                    into,
                    left,
                    diag,
                    right,
                } if trees[into as usize].is_some() => {
                    let into_idx = into as usize;
                    let target = trees[into_idx]
                        .as_ref()
                        .map_or(into, |t| t.targets[seen[into_idx]]);
                    seen[into_idx] += 1;
                    let new_idx = new_ops.len() as u32;
                    old_to_new[old_idx] = new_idx;
                    new_ops.push(Op::Product {
                        into: target,
                        left,
                        diag,
                        right,
                    });
                    if gate != NONE {
                        new_gates.push((new_idx, gate));
                    }
                    if old_u32 == last_prod[into_idx] {
                        if let Some(tree) = trees[into_idx].take() {
                            for (dst, src) in tree.combines {
                                new_ops.push(Op::Combine { into: dst, src });
                            }
                        }
                    }
                }
                other => {
                    let new_idx = new_ops.len() as u32;
                    old_to_new[old_idx] = new_idx;
                    new_ops.push(other);
                    if gate != NONE {
                        new_gates.push((new_idx, gate));
                    }
                }
            }
        }

        self.ops = new_ops;
        self.gates = new_gates;
    }

    pub(super) fn halves(&self, at: usize) -> Option<[usize; 4]> {
        match self.nodes.get(at)?.kind {
            Kind::Split(kids) => Some(kids),
            Kind::SymSplit(_) | Kind::Leaf(_) => None,
        }
    }

    pub(super) fn sym_halves(&self, at: usize) -> Option<[usize; 3]> {
        match self.nodes.get(at)?.kind {
            Kind::SymSplit(kids) => Some(kids),
            Kind::Split(_) | Kind::Leaf(_) => None,
        }
    }

    pub(super) fn spot_places(&self, at: usize) -> Vec<(usize, (usize, usize))> {
        match self.spots[at].kids {
            SpotKids::None => Vec::new(),
            SpotKids::Sym([k0, k1, k2]) => {
                let r = self.spots[k0 as usize].rows as usize;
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

    pub(super) fn push_op(&mut self, op: Op, gate: u32) -> u32 {
        let idx = self.ops.len() as u32;
        self.ops.push(op);
        if gate != NONE {
            self.gates.push((idx, gate));
        }
        idx
    }

    pub(super) fn settle_quad_pushes(
        &mut self,
        at: usize,
        kids: [usize; 4],
        has_local: bool,
        parent_push: ParentPush,
        gate: u32,
    ) -> [ParentPush; 4] {
        let settled = self.settle_split(at, kids.len(), has_local, parent_push, gate);
        let (r, c) = (
            self.spots[kids[0]].rows as usize,
            self.spots[kids[0]].cols as usize,
        );
        [(0, 0), (0, c), (r, 0), (r, c)].map(|place| settled.map(|from| (from, place)))
    }

    pub(super) fn push_to(&mut self, into: usize, parent_push: ParentPush) {
        if let Some((from, (row, col))) = parent_push {
            self.push_op(
                Op::PushTo {
                    from,
                    into: into as u32,
                    row: row as u32,
                    col: col as u32,
                },
                NONE,
            );
        }
    }

    pub(super) fn settle_split(
        &mut self,
        at: usize,
        kids: usize,
        had_local: bool,
        parent_push: ParentPush,
        gate: u32,
    ) -> Option<u32> {
        self.push_to(at, parent_push);
        if had_local || parent_push.is_some() {
            self.push_op(
                Op::Settle {
                    at: at as u32,
                    kids: kids as u8,
                },
                gate,
            );
            Some(at as u32)
        } else {
            None
        }
    }

    fn split_pending(
        &mut self,
        into: usize,
        pending: Vec<(usize, usize)>,
        gate: u32,
    ) -> [Vec<(usize, usize)>; 4] {
        let mut quadrants: [Vec<(usize, usize)>; 4] = Default::default();
        for (left, right) in pending {
            if let (Some(a), Some(b)) = (self.halves(left), self.halves(right)) {
                for (at, dst) in quadrants.iter_mut().enumerate() {
                    let (i, j) = (at / 2, at % 2);
                    dst.push((a[2 * i], b[j]));
                    dst.push((a[2 * i + 1], b[2 + j]));
                }
            } else {
                self.push_op(
                    Op::Product {
                        into: into as u32,
                        left: left as u32,
                        diag: NONE,
                        right: right as u32,
                    },
                    gate,
                );
            }
        }
        quadrants
    }

    fn lu(
        &mut self,
        diagonal: usize,
        pending: Vec<(usize, usize)>,
        parent_push: ParentPush,
        gate: u32,
        sibling_gate: u32,
    ) -> Result<u32, RslabError> {
        let kids @ [first, upper, lower, second] = match self.nodes[diagonal].kind {
            Kind::Split(kids) => kids,
            Kind::SymSplit(_) => {
                return Err(RslabError::InvalidInput(
                    "an unsymmetric LU plan met a symmetric split".to_string(),
                ));
            }
            Kind::Leaf(leaf) => {
                for (left, right) in pending {
                    self.update(diagonal, left, right, gate);
                }
                self.merge(diagonal);
                self.push_to(diagonal, parent_push);
                return Ok(self.push_op(
                    Op::Factor {
                        at: diagonal as u32,
                        leaf: leaf as u32,
                    },
                    NONE,
                ));
            }
        };
        let ops_before = self.ops.len();
        let [q0, q1, q2, mut q3] = self.split_pending(diagonal, pending, gate);
        let settled = self.settle_split(
            diagonal,
            kids.len(),
            self.ops.len() > ops_before,
            parent_push,
            gate,
        );
        let (r, c) = (
            self.spots[first].rows as usize,
            self.spots[first].cols as usize,
        );
        let child_push = |place| settled.map(|from| (from, place));
        let first_done = self.lu(first, q0, child_push((0, 0)), NONE, NONE)?;
        self.solve(
            Side::Lower,
            first,
            upper,
            q1,
            child_push((0, c)),
            sibling_gate,
        )?;
        self.solve(
            Side::Upper,
            first,
            lower,
            q2,
            child_push((r, 0)),
            sibling_gate,
        )?;
        q3.push((lower, upper));
        self.lu(second, q3, child_push((r, c)), sibling_gate, first_done)?;
        Ok(self.push_op(Op::Done(diagonal as u32), NONE))
    }

    fn solve(
        &mut self,
        side: Side,
        pivot: usize,
        block: usize,
        pending: Vec<(usize, usize)>,
        parent_push: ParentPush,
        gate: u32,
    ) -> Result<(), RslabError> {
        let (p, b) = match (self.nodes[pivot].kind, self.nodes[block].kind) {
            (Kind::Split(p), Kind::Split(b)) => (p, b),
            (_, Kind::Leaf(leaf)) => {
                for (left, right) in pending {
                    self.update(block, left, right, gate);
                }
                self.merge(block);
                self.push_to(block, parent_push);
                self.push_op(
                    Op::Solve {
                        side,
                        pivot: pivot as u32,
                        block: block as u32,
                        leaf: leaf as u32,
                    },
                    NONE,
                );
                return Ok(());
            }
            (Kind::Leaf(_), Kind::Split(_)) | (Kind::SymSplit(_), _) | (_, Kind::SymSplit(_)) => {
                return Err(RslabError::InvalidInput(
                    "a block has halves where one of its clusters has none".to_string(),
                ))
            }
        };
        let ops_before = self.ops.len();
        let [q0, q1, q2, q3] = self.split_pending(block, pending, gate);
        let [p0, p1, p2, p3] =
            self.settle_quad_pushes(block, b, self.ops.len() > ops_before, parent_push, gate);
        let (solved, open, coupling) = match side {
            Side::Lower => (
                [(b[0], q0, p0), (b[1], q1, p1)],
                [(b[2], q2, p2), (b[3], q3, p3)],
                p[2],
            ),
            Side::Upper => (
                [(b[0], q0, p0), (b[2], q2, p2)],
                [(b[1], q1, p1), (b[3], q3, p3)],
                p[1],
            ),
        };
        let mut solved_blocks = Vec::with_capacity(solved.len());
        for (at, q, push) in solved {
            solved_blocks.push(at);
            self.solve(side, p[0], at, q, push, NONE)?;
        }
        for ((at, mut next, push), src) in open.into_iter().zip(solved_blocks) {
            match side {
                Side::Lower => next.push((coupling, src)),
                Side::Upper => next.push((src, coupling)),
            }
            self.solve(side, p[3], at, next, push, NONE)?;
        }
        self.push_op(Op::Done(block as u32), NONE);
        Ok(())
    }

    pub(super) fn ensure_quad_kids(
        &mut self,
        into: usize,
        mut dims: impl FnMut(&[Spot], usize, usize) -> (u32, u32),
    ) -> [u32; 4] {
        match self.spots[into].kids {
            SpotKids::Full(kids) => kids,
            SpotKids::None => {
                let kids = alloc_quad_spots(&mut self.spots, |spots, i, j| {
                    let (rows, cols) = dims(spots, i, j);
                    Spot {
                        rows,
                        cols,
                        kids: SpotKids::None,
                    }
                });
                self.spots[into].kids = SpotKids::Full(kids);
                kids
            }
            SpotKids::Sym(_) => unreachable!("update only targets leaf spots"),
        }
    }

    fn update(&mut self, into: usize, left: usize, right: usize, gate: u32) {
        let (Some(a), Some(b)) = (self.halves(left), self.halves(right)) else {
            self.push_op(
                Op::Product {
                    into: into as u32,
                    left: left as u32,
                    diag: NONE,
                    right: right as u32,
                },
                gate,
            );
            return;
        };
        let kids =
            self.ensure_quad_kids(into, |spots, i, j| (spots[a[2 * i]].rows, spots[b[j]].cols));
        for_each_quad(kids, |child, i, j| {
            self.update(child, a[2 * i], b[j], gate);
            self.update(child, a[2 * i + 1], b[2 + j], gate);
        });
    }

    pub(super) fn merge(&mut self, at: usize) {
        if let SpotKids::Full(kids) = self.spots[at].kids {
            for kid in kids {
                self.merge(kid as usize);
            }
            self.ops.push(Op::Merge(at as u32));
        }
    }

    pub(super) fn graph_with_barriers(&self, barriers: &[bool]) -> Graph {
        build_op_graph(
            GraphMeta {
                ops_len: self.ops.len(),
                nodes: self.nodes.len(),
                spots: &self.spots,
                gates: &self.gates,
                barriers,
            },
            |at, out| out.extend(self.spot_places(at).into_iter().map(|(kid, _)| kid)),
            &self.ops,
        )
    }
}
