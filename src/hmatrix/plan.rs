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
//! block with halves passes its whole-block sum down to them before they are
//! eliminated ([`Op::Push`]). A leaf that two factors with halves update takes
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
        side: Side,
        pivot: u32,
        block: u32,
        leaf: u32,
    },
    Done(u32),
}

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
    pub(super) spot_owner: Vec<u32>,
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
    pub(super) sums: usize,
    pub(super) spot_owner: &'a [u32],
    pub(super) gates: &'a [(u32, u32)],
    pub(super) barriers: &'a [bool],
}

pub(super) fn build_op_graph(
    meta: GraphMeta<'_>,
    kids_of: impl Fn(usize, &mut Vec<usize>),
    ops: &[Op],
) -> Graph {
    let GraphMeta {
        ops_len,
        nodes,
        sums,
        spot_owner,
        gates,
        barriers,
    } = meta;
    let resources = sums + nodes;
    let mut uses = Uses {
        writer: vec![NONE; resources],
        readers: vec![Vec::new(); resources],
        seen: vec![NONE; ops_len],
        edges: Vec::new(),
    };
    let mut push_of = vec![NONE; nodes];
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
            Op::Push(at) => {
                let at = at as usize;
                uses.write(op, at);
                kids.clear();
                kids_of(at, &mut kids);
                for &kid in &kids {
                    uses.write(op, kid);
                    if kid < nodes {
                        push_of[kid] = op;
                    }
                }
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
                let into = into as usize;
                if into >= nodes {
                    let owner = spot_owner[into - nodes] as usize;
                    uses.after(op, push_of[owner]);
                }
                uses.read(op, sums + left as usize);
                if diag != NONE {
                    uses.read(op, sums + diag as usize);
                }
                uses.read(op, sums + right as usize);
                uses.write(op, into);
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
    drop(push_of);
    Graph::new(ops_len, &edges)
}

pub(super) fn alloc_quad_spots<S>(
    spots: &mut Vec<S>,
    spot_owner: &mut Vec<u32>,
    owner: usize,
    mut make: impl FnMut(&[S], usize, usize) -> S,
) -> [u32; 4] {
    let first = spots.len() as u32;
    let built = [
        make(spots, 0, 0),
        make(spots, 0, 1),
        make(spots, 1, 0),
        make(spots, 1, 1),
    ];
    for spot in built {
        spots.push(spot);
        spot_owner.push(owner as u32);
    }
    std::array::from_fn(|kid| first + kid as u32)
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
            spot_owner: Vec::new(),
            gates: Vec::new(),
        }
    }

    pub(super) fn new(nodes: &'a [Node]) -> Result<Self, RslabError> {
        let mut plan = Self::empty(nodes);
        plan.lu(0, Vec::new(), NONE, NONE)?;
        Ok(plan)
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
        gate: u32,
        sibling_gate: u32,
    ) -> Result<u32, RslabError> {
        let [first, upper, lower, second] = match self.nodes[diagonal].kind {
            Kind::Split(kids) => kids,
            Kind::SymSplit(_) => {
                return Err(RslabError::InvalidInput(
                    "an unsymmetric LU plan met a symmetric split".to_string(),
                ));
            }
            Kind::Leaf(leaf) => {
                for (left, right) in pending {
                    self.update(diagonal, diagonal, left, right, gate);
                }
                self.merge(diagonal);
                return Ok(self.push_op(
                    Op::Factor {
                        at: diagonal as u32,
                        leaf: leaf as u32,
                    },
                    NONE,
                ));
            }
        };
        let [q0, q1, q2, mut q3] = self.split_pending(diagonal, pending, gate);
        self.push_op(Op::Push(diagonal as u32), gate);
        let first_done = self.lu(first, q0, NONE, NONE)?;
        self.solve(Side::Lower, first, upper, q1, sibling_gate)?;
        self.solve(Side::Upper, first, lower, q2, sibling_gate)?;
        q3.push((lower, upper));
        self.lu(second, q3, sibling_gate, first_done)?;
        Ok(self.push_op(Op::Done(diagonal as u32), NONE))
    }

    fn solve(
        &mut self,
        side: Side,
        pivot: usize,
        block: usize,
        pending: Vec<(usize, usize)>,
        gate: u32,
    ) -> Result<(), RslabError> {
        let (p, b) = match (self.nodes[pivot].kind, self.nodes[block].kind) {
            (Kind::Split(p), Kind::Split(b)) => (p, b),
            (_, Kind::Leaf(leaf)) => {
                for (left, right) in pending {
                    self.update(block, block, left, right, gate);
                }
                self.merge(block);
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
        let [q0, q1, q2, q3] = self.split_pending(block, pending, gate);
        self.push_op(Op::Push(block as u32), gate);
        let (solved, open, coupling) = match side {
            Side::Lower => ([(b[0], q0), (b[1], q1)], [(b[2], q2), (b[3], q3)], p[2]),
            Side::Upper => ([(b[0], q0), (b[2], q2)], [(b[1], q1), (b[3], q3)], p[1]),
        };
        let mut solved_blocks = Vec::with_capacity(solved.len());
        for (at, q) in solved {
            solved_blocks.push(at);
            self.solve(side, p[0], at, q, NONE)?;
        }
        for ((at, mut next), src) in open.into_iter().zip(solved_blocks) {
            match side {
                Side::Lower => next.push((coupling, src)),
                Side::Upper => next.push((src, coupling)),
            }
            self.solve(side, p[3], at, next, NONE)?;
        }
        self.push_op(Op::Done(block as u32), NONE);
        Ok(())
    }

    pub(super) fn ensure_quad_kids(
        &mut self,
        into: usize,
        owner: usize,
        mut dims: impl FnMut(&[Spot], usize, usize) -> (u32, u32),
    ) -> [u32; 4] {
        match self.spots[into].kids {
            SpotKids::Full(kids) => kids,
            SpotKids::None => {
                let kids = alloc_quad_spots(
                    &mut self.spots,
                    &mut self.spot_owner,
                    owner,
                    |spots, i, j| {
                        let (rows, cols) = dims(spots, i, j);
                        Spot {
                            rows,
                            cols,
                            kids: SpotKids::None,
                        }
                    },
                );
                self.spots[into].kids = SpotKids::Full(kids);
                kids
            }
            SpotKids::Sym(_) => unreachable!("update only targets leaf spots"),
        }
    }

    fn update(&mut self, owner: usize, into: usize, left: usize, right: usize, gate: u32) {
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
        let kids = self.ensure_quad_kids(into, owner, |spots, i, j| {
            (spots[a[2 * i]].rows, spots[b[j]].cols)
        });
        for_each_quad(kids, |child, i, j| {
            self.update(owner, child, a[2 * i], b[j], gate);
            self.update(owner, child, a[2 * i + 1], b[2 + j], gate);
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
                sums: self.spots.len(),
                spot_owner: &self.spot_owner,
                gates: &self.gates,
                barriers,
            },
            |at, out| out.extend(self.spot_places(at).into_iter().map(|(kid, _)| kid)),
            &self.ops,
        )
    }
}
