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
pub(super) struct Spot {
    pub(super) rows: u32,
    pub(super) cols: u32,
    pub(super) kids: Option<[u32; 4]>,
}

pub(super) struct Plan<'a> {
    pub(super) nodes: &'a [Node],
    pub(super) spots: Vec<Spot>,
    pub(super) ops: Vec<Op>,
    spot_owner: Vec<u32>,
    gates: Vec<(u32, u32)>,
}

const NONE: u32 = u32::MAX;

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

impl<'a> Plan<'a> {
    pub(super) fn new(nodes: &'a [Node]) -> Result<Self, RslabError> {
        let spots = nodes.iter().map(|node| Spot {
            rows: node.rows as u32,
            cols: node.cols as u32,
            kids: match node.kind {
                Kind::Split(kids) => Some(kids.map(|k| k as u32)),
                Kind::SymSplit(_) | Kind::Leaf(_) => None,
            },
        });
        let mut plan = Plan {
            nodes,
            spots: spots.collect(),
            ops: Vec::new(),
            spot_owner: Vec::new(),
            gates: Vec::new(),
        };
        plan.lu(0, Vec::new(), NONE, NONE)?;
        Ok(plan)
    }

    pub(super) fn halves(&self, at: usize) -> Option<[usize; 4]> {
        match self.nodes.get(at)?.kind {
            Kind::Split(kids) => Some(kids),
            Kind::SymSplit(_) | Kind::Leaf(_) => None,
        }
    }

    pub(super) fn places(&self, kids: [u32; 4]) -> [(usize, (usize, usize)); 4] {
        let first = self.spots[kids[0] as usize];
        let (r, c) = (first.rows as usize, first.cols as usize);
        let at = [(0, 0), (0, c), (r, 0), (r, c)];
        std::array::from_fn(|kid| (kids[kid] as usize, at[kid]))
    }

    fn push_op(&mut self, op: Op, gate: u32) -> u32 {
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

    fn update(&mut self, owner: usize, into: usize, left: usize, right: usize, gate: u32) {
        let (Some(a), Some(b)) = (self.halves(left), self.halves(right)) else {
            self.push_op(
                Op::Product {
                    into: into as u32,
                    left: left as u32,
                    right: right as u32,
                },
                gate,
            );
            return;
        };
        let kids = match self.spots[into].kids {
            Some(kids) => kids,
            None => {
                let first = self.spots.len() as u32;
                for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    self.spots.push(Spot {
                        rows: self.spots[a[2 * i]].rows,
                        cols: self.spots[b[j]].cols,
                        kids: None,
                    });
                    self.spot_owner.push(owner as u32);
                }
                let kids = std::array::from_fn(|kid| first + kid as u32);
                self.spots[into].kids = Some(kids);
                kids
            }
        };
        for (at, into) in kids.into_iter().enumerate() {
            let (i, j) = (at / 2, at % 2);
            self.update(owner, into as usize, a[2 * i], b[j], gate);
            self.update(owner, into as usize, a[2 * i + 1], b[2 + j], gate);
        }
    }

    fn merge(&mut self, at: usize) {
        if let Some(kids) = self.spots[at].kids {
            for kid in kids {
                self.merge(kid as usize);
            }
            self.ops.push(Op::Merge(at as u32));
        }
    }

    pub(super) fn graph_with_barriers(&self, barriers: &[bool]) -> Graph {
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
        let mut desc_stack = Vec::new();
        for (op, &what) in self.ops.iter().enumerate() {
            let op = op as u32;
            if let Some(&(gop, gate)) = self.gates.get(gate_idx) {
                if gop == op {
                    uses.after(op, gate);
                    gate_idx += 1;
                }
            }
            match what {
                Op::Push(at) => {
                    let at = at as usize;
                    uses.write(op, at);
                    for kid in self.spots[at].kids.into_iter().flatten() {
                        let kid = kid as usize;
                        uses.write(op, kid);
                        if kid < nodes {
                            push_of[kid] = op;
                        }
                    }
                }
                Op::Merge(at) => {
                    let at = at as usize;
                    uses.write(op, at);
                    for kid in self.spots[at].kids.into_iter().flatten() {
                        uses.write(op, kid as usize);
                    }
                }
                Op::Product { into, left, right } => {
                    let (into, left, right) = (into as usize, left as usize, right as usize);
                    if into >= nodes {
                        let owner = self.spot_owner[into - nodes] as usize;
                        uses.after(op, push_of[owner]);
                    }
                    uses.read(op, sums + left);
                    uses.read(op, sums + right);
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
                            if let Some(kids) = self.spots[cur].kids {
                                for kid in kids {
                                    let kid = kid as usize;
                                    if kid < nodes {
                                        desc_stack.push(kid);
                                    }
                                }
                            }
                        }
                    } else {
                        for kid in self.spots[at].kids.into_iter().flatten() {
                            uses.read(op, sums + kid as usize);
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
        Graph::new(self.ops.len(), &edges)
    }
}
