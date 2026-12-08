//! A matrix as a tree of blocks over a cluster tree, built from the leaves
//! the caller fills, with its product with vectors.
//! <https://github.com/milanofthe/rslab/issues/311>

use crate::dense::mat::{gemm, Mat, MatMut, MatRef};
use crate::error::RslabError;
use crate::numeric::krylov::LinearOperator;
use crate::parallel::{map, Rayon, Work};
use crate::scalar::Scalar;

use super::low_rank::LowRank;
use super::tree::ClusterTree;

/// What the caller knows of its operator: which blocks are of low rank, and
/// the entries or the factors of a block. The unknowns are numbered as the
/// caller numbers them (the `order` of the tree maps positions to them), and
/// the clusters are indices into [`ClusterTree::clusters`].
pub trait BlockSource<T: Scalar>: Sync {
    /// Whether the block of the clusters `rows x cols` is admissible: of low
    /// rank at the accuracy the caller wants, as a rule because the two
    /// clusters lie apart.
    fn admissible(&self, rows: usize, cols: usize) -> bool;

    /// Writes the entries of the block of the unknowns `rows x cols` to
    /// `out`, column-major.
    fn dense(&self, rows: &[usize], cols: &[usize], out: &mut [T]);

    /// The factors of the admissible block of the unknowns `rows x cols`,
    /// or `None` where the block does not compress and is to be stored
    /// dense.
    fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<T>>;
}

#[derive(Clone, Debug)]
enum Block<T> {
    Dense(Mat<T>),
    LowRank(LowRank<T>),
    Split(Box<Quad<T>>),
}

#[derive(Clone, Debug)]
struct Quad<T> {
    rows: [usize; 2],
    cols: [usize; 2],
    kids: [Block<T>; 4],
}

#[derive(Clone, Copy)]
struct Leaf {
    rows: usize,
    cols: usize,
    admissible: bool,
}

fn leaves<T: Scalar>(
    tree: &ClusterTree,
    source: &impl BlockSource<T>,
    rows: usize,
    cols: usize,
    out: &mut Vec<Leaf>,
) {
    let halves = tree.clusters()[rows]
        .children
        .zip(tree.clusters()[cols].children);
    let admissible = source.admissible(rows, cols);
    match halves {
        Some(((r0, r1), (c0, c1))) if !admissible => {
            for (r, c) in [(r0, c0), (r0, c1), (r1, c0), (r1, c1)] {
                leaves(tree, source, r, c, out);
            }
        }
        _ => out.push(Leaf {
            rows,
            cols,
            admissible,
        }),
    }
}

fn filled<T: Scalar>(
    tree: &ClusterTree,
    source: &impl BlockSource<T>,
    leaf: Leaf,
) -> Result<Block<T>, RslabError> {
    let (rows, cols) = (tree.unknowns(leaf.rows), tree.unknowns(leaf.cols));
    let factors = if leaf.admissible {
        source.low_rank(rows, cols)
    } else {
        None
    };
    match factors {
        Some(block) => {
            for (got, expected) in [(block.rows(), rows.len()), (block.cols(), cols.len())] {
                if got != expected {
                    return Err(RslabError::DimensionMismatch { expected, got });
                }
            }
            Ok(Block::LowRank(block))
        }
        None => {
            let mut entries = Mat::zeros(rows.len(), cols.len());
            source.dense(rows, cols, entries.col_major_mut());
            Ok(Block::Dense(entries))
        }
    }
}

fn grown<T: Scalar>(
    tree: &ClusterTree,
    rows: usize,
    cols: usize,
    filled: &mut std::iter::Peekable<impl Iterator<Item = (Leaf, Block<T>)>>,
) -> Block<T> {
    if let Some((_, block)) = filled.next_if(|(leaf, _)| (leaf.rows, leaf.cols) == (rows, cols)) {
        return block;
    }
    let clusters = tree.clusters();
    let Some(((r0, r1), (c0, c1))) = clusters[rows].children.zip(clusters[cols].children) else {
        unreachable!("a block that is no leaf has halves on both sides")
    };
    let kids = [(r0, c0), (r0, c1), (r1, c0), (r1, c1)].map(|(r, c)| grown(tree, r, c, filled));
    Block::Split(Box::new(Quad {
        rows: [clusters[r0].len, clusters[r1].len],
        cols: [clusters[c0].len, clusters[c1].len],
        kids,
    }))
}

impl<T: Scalar> Block<T> {
    fn apply_add(&self, alpha: T, x: MatRef<'_, T>, y: MatMut<'_, T>) {
        match self {
            Block::Dense(entries) => gemm(y, true, entries.as_ref(), x, alpha),
            Block::LowRank(block) => block.apply_add_to(alpha, x, y),
            Block::Split(quad) => {
                let (x0, x1) = x.split_rows(quad.cols[0]);
                let (mut y0, mut y1) = y.split_rows(quad.rows[0]);
                quad.kids[0].apply_add(alpha, x0, y0.rb_mut());
                quad.kids[1].apply_add(alpha, x1, y0);
                quad.kids[2].apply_add(alpha, x0, y1.rb_mut());
                quad.kids[3].apply_add(alpha, x1, y1);
            }
        }
    }

    fn for_each_leaf(&self, f: &mut impl FnMut(&Block<T>)) {
        match self {
            Block::Split(quad) => quad.kids.iter().for_each(|kid| kid.for_each_leaf(f)),
            leaf => f(leaf),
        }
    }
}

/// A hierarchical matrix: a dense operator on a [`ClusterTree`] of its
/// unknowns, each block of two clusters stored as a low-rank block where the
/// two are admissible, split into the four blocks of their halves where both
/// have halves, and stored dense otherwise.
///
/// A dense block therefore has a leaf on one of its sides. A tree whose
/// clusters are halved by count keeps its leaves on two neighbouring levels,
/// so that the other side is a cluster of at most twice a leaf.
///
/// The matrix is a [`LinearOperator`] in the numbering of the caller.
#[derive(Clone, Debug)]
pub struct HMatrix<T> {
    order: Vec<usize>,
    root: Block<T>,
}

impl<T: Scalar> HMatrix<T> {
    /// The matrix of `source` on `tree`. The leaves are filled on the
    /// current workers ([`crate::parallel`]), the largest first, each by one
    /// call of [`BlockSource::dense`] or [`BlockSource::low_rank`].
    ///
    /// Fails with [`RslabError::DimensionMismatch`] where the factors of a
    /// block do not have the sizes of its clusters.
    pub fn build(tree: &ClusterTree, source: &impl BlockSource<T>) -> Result<Self, RslabError> {
        let mut todo = Vec::new();
        leaves(tree, source, 0, 0, &mut todo);
        let size = |leaf: &Leaf| tree.clusters()[leaf.rows].len * tree.clusters()[leaf.cols].len;
        let mut largest_first: Vec<usize> = (0..todo.len()).collect();
        largest_first.sort_by_key(|&k| std::cmp::Reverse(size(&todo[k])));
        let blocks = map::<Rayon, _>(todo.len(), Work::ns(f64::INFINITY), |k| {
            filled(tree, source, todo[largest_first[k]])
        });
        let mut in_order: Vec<Option<Block<T>>> = todo.iter().map(|_| None).collect();
        for (block, &k) in blocks.into_iter().zip(&largest_first) {
            in_order[k] = Some(block?);
        }
        let mut filled = todo
            .iter()
            .copied()
            .zip(in_order.into_iter().flatten())
            .peekable();
        Ok(HMatrix {
            order: tree.order().to_vec(),
            root: grown(tree, 0, 0, &mut filled),
        })
    }

    /// The scalars the blocks hold: the entries of the dense blocks and of
    /// the factors of the low-rank ones.
    pub fn stored(&self) -> usize {
        let mut scalars = 0;
        self.root.for_each_leaf(&mut |leaf| {
            scalars += match leaf {
                Block::Dense(entries) => entries.rows() * entries.cols(),
                Block::LowRank(block) => block.rank() * (block.rows() + block.cols()),
                Block::Split(_) => 0,
            }
        });
        scalars
    }

    /// The largest rank of a low-rank block.
    pub fn max_rank(&self) -> usize {
        let mut largest = 0;
        self.root.for_each_leaf(&mut |leaf| {
            if let Block::LowRank(block) = leaf {
                largest = largest.max(block.rank());
            }
        });
        largest
    }
}

impl<T: Scalar> LinearOperator<T> for HMatrix<T> {
    fn n(&self) -> usize {
        self.order.len()
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        self.apply_block(x, y, 1);
    }

    fn apply_block(&self, x: &[T], y: &mut [T], s: usize) {
        let n = self.order.len();
        assert!(
            x.len() == n * s && y.len() == n * s,
            "{s} columns of {n} entries"
        );
        let in_tree_order = Mat::from_fn(n, s, |p, c| x[c * n + self.order[p]]);
        let mut product = Mat::zeros(n, s);
        self.root
            .apply_add(T::one(), in_tree_order.as_ref(), product.as_mut());
        for c in 0..s {
            for (p, &unknown) in self.order.iter().enumerate() {
                y[c * n + unknown] = product[(p, c)];
            }
        }
    }
}
