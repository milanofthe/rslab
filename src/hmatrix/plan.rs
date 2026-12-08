//! The LU factorization of a hierarchical matrix as a list of operations on
//! its blocks, recorded from the structure of the matrix alone
//! ([`Plan::new`]), with the operations each of them waits for
//! ([`Plan::graph`]).
//!
//! Every block has a sum of the updates it has received
//! ([`Sum`](super::sum::Sum)). A product of two blocks ([`Op::Product`])
//! enters the sum of the block it updates where one of its factors is a
//! leaf, and is the eight products of the halves otherwise. A block with
//! halves passes its sum down to them before they are eliminated
//! ([`Op::Push`]). A leaf that two factors with halves update takes their
//! product on halves of its own, which hold a sum and no entries, and
//! gathers their sums before it is used ([`Op::Merge`]). A leaf takes its
//! sum when it is factored (`Op::Factor`) or solved against a diagonal
//! block (`Op::Solve`), after which it is final.
//!
//! An operation waits for the last one that wrote what it reads or writes:
//! the sum of a block, or its final entries. A block with halves is final
//! once its halves are (`Op::Done`), so an operation that reads it waits
//! for one operation and not for one of each of its leaves. Operations that
//! wait for none of each other are free to run side by side, and the list
//! in its order is one valid sequence.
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
    Push(usize),
    Merge(usize),
    Product {
        into: usize,
        left: usize,
        right: usize,
    },
    Factor {
        at: usize,
        leaf: usize,
    },
    Solve {
        side: Side,
        pivot: usize,
        block: usize,
        leaf: usize,
    },
    Done(usize),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Spot {
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) kids: Option<[usize; 4]>,
}

pub(super) struct Plan<'a> {
    pub(super) nodes: &'a [Node],
    pub(super) spots: Vec<Spot>,
    pub(super) ops: Vec<Op>,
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
            rows: node.rows,
            cols: node.cols,
            kids: match node.kind {
                Kind::Split(kids) => Some(kids),
                Kind::Leaf(_) => None,
            },
        });
        let mut plan = Plan {
            nodes,
            spots: spots.collect(),
            ops: Vec::new(),
        };
        plan.lu(0)?;
        Ok(plan)
    }

    pub(super) fn halves(&self, at: usize) -> Option<[usize; 4]> {
        match self.nodes.get(at)?.kind {
            Kind::Split(kids) => Some(kids),
            Kind::Leaf(_) => None,
        }
    }

    pub(super) fn places(&self, kids: [usize; 4]) -> [(usize, (usize, usize)); 4] {
        let first = self.spots[kids[0]];
        let at = [
            (0, 0),
            (0, first.cols),
            (first.rows, 0),
            (first.rows, first.cols),
        ];
        std::array::from_fn(|kid| (kids[kid], at[kid]))
    }

    fn lu(&mut self, diagonal: usize) -> Result<(), RslabError> {
        let [first, upper, lower, second] = match self.nodes[diagonal].kind {
            Kind::Split(kids) => kids,
            Kind::Leaf(leaf) => {
                self.merge(diagonal);
                self.ops.push(Op::Factor { at: diagonal, leaf });
                return Ok(());
            }
        };
        self.ops.push(Op::Push(diagonal));
        self.lu(first)?;
        self.solve(Side::Lower, first, upper)?;
        self.solve(Side::Upper, first, lower)?;
        self.update(second, lower, upper);
        self.lu(second)?;
        self.ops.push(Op::Done(diagonal));
        Ok(())
    }

    fn solve(&mut self, side: Side, pivot: usize, block: usize) -> Result<(), RslabError> {
        let (p, b) = match (self.nodes[pivot].kind, self.nodes[block].kind) {
            (Kind::Split(p), Kind::Split(b)) => (p, b),
            (_, Kind::Leaf(leaf)) => {
                self.merge(block);
                self.ops.push(Op::Solve {
                    side,
                    pivot,
                    block,
                    leaf,
                });
                return Ok(());
            }
            (Kind::Leaf(_), Kind::Split(_)) => {
                return Err(RslabError::InvalidInput(
                    "a block has halves where one of its clusters has none".to_string(),
                ))
            }
        };
        self.ops.push(Op::Push(block));
        let (solved, open, coupling) = match side {
            Side::Lower => ([b[0], b[1]], [b[2], b[3]], p[2]),
            Side::Upper => ([b[0], b[2]], [b[1], b[3]], p[1]),
        };
        for at in solved {
            self.solve(side, p[0], at)?;
        }
        for (into, from) in open.into_iter().zip(solved) {
            match side {
                Side::Lower => self.update(into, coupling, from),
                Side::Upper => self.update(into, from, coupling),
            }
        }
        for at in open {
            self.solve(side, p[3], at)?;
        }
        self.ops.push(Op::Done(block));
        Ok(())
    }

    fn update(&mut self, into: usize, left: usize, right: usize) {
        let (Some(a), Some(b)) = (self.halves(left), self.halves(right)) else {
            return self.ops.push(Op::Product { into, left, right });
        };
        let kids = match self.spots[into].kids {
            Some(kids) => kids,
            None => {
                let first = self.spots.len();
                for (i, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                    self.spots.push(Spot {
                        rows: self.spots[a[2 * i]].rows,
                        cols: self.spots[b[j]].cols,
                        kids: None,
                    });
                }
                let kids = std::array::from_fn(|kid| first + kid);
                self.spots[into].kids = Some(kids);
                kids
            }
        };
        for (at, into) in kids.into_iter().enumerate() {
            let (i, j) = (at / 2, at % 2);
            self.update(into, a[2 * i], b[j]);
            self.update(into, a[2 * i + 1], b[2 + j]);
        }
    }

    fn merge(&mut self, at: usize) {
        if let Some(kids) = self.spots[at].kids {
            for kid in kids {
                self.merge(kid);
            }
            self.ops.push(Op::Merge(at));
        }
    }

    pub(super) fn graph(&self) -> Graph {
        let sums = self.spots.len();
        let resources = sums + self.nodes.len();
        let mut uses = Uses {
            writer: vec![NONE; resources],
            readers: vec![Vec::new(); resources],
            seen: vec![NONE; self.ops.len()],
            edges: Vec::new(),
        };
        for (op, &what) in self.ops.iter().enumerate() {
            let op = op as u32;
            match what {
                Op::Push(at) | Op::Merge(at) => {
                    uses.write(op, at);
                    for kid in self.spots[at].kids.into_iter().flatten() {
                        uses.write(op, kid);
                    }
                }
                Op::Product { into, left, right } => {
                    uses.read(op, sums + left);
                    uses.read(op, sums + right);
                    uses.write(op, into);
                }
                Op::Factor { at, .. } => {
                    uses.write(op, at);
                    uses.write(op, sums + at);
                }
                Op::Solve { pivot, block, .. } => {
                    uses.read(op, sums + pivot);
                    uses.write(op, block);
                    uses.write(op, sums + block);
                }
                Op::Done(at) => {
                    for kid in self.spots[at].kids.into_iter().flatten() {
                        uses.read(op, sums + kid);
                    }
                    uses.write(op, sums + at);
                }
            }
        }
        Graph::new(self.ops.len(), &uses.edges)
    }
}
