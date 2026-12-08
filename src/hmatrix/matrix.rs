//! A matrix as a tree of blocks over a cluster tree, built from the leaves
//! the caller fills, with its product with vectors.
//! <https://github.com/milanofthe/rslab/issues/311>

use crate::dense::mat::{gemm, Mat, MatMut, MatRef};
use crate::error::RslabError;
use crate::numeric::krylov::LinearOperator;
use crate::parallel::{join, Work};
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
pub(super) enum Block<T> {
    Dense(Mat<T>),
    LowRank(LowRank<T>),
    Split(Box<Quad<T>>),
}

#[derive(Clone, Debug)]
pub(super) struct Quad<T> {
    pub(super) rows: [usize; 2],
    pub(super) cols: [usize; 2],
    pub(super) kids: [Block<T>; 4],
}

fn leaf<T: Scalar>(
    tree: &ClusterTree,
    source: &impl BlockSource<T>,
    (rows, cols): (usize, usize),
    admissible: bool,
) -> Result<Block<T>, RslabError> {
    let (rows, cols) = (tree.unknowns(rows), tree.unknowns(cols));
    let factors = if admissible {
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

fn block<T: Scalar>(
    tree: &ClusterTree,
    source: &impl BlockSource<T>,
    (rows, cols): (usize, usize),
) -> Result<Block<T>, RslabError> {
    let clusters = tree.clusters();
    let admissible = source.admissible(rows, cols);
    let ((r0, r1), (c0, c1)) = match clusters[rows].children.zip(clusters[cols].children) {
        Some(halves) if !admissible => halves,
        _ => return leaf(tree, source, (rows, cols), admissible),
    };
    let all = || Work::ns(f64::INFINITY);
    let pair = |a: (usize, usize), b: (usize, usize)| {
        join(all(), || block(tree, source, a), || block(tree, source, b))
    };
    let ((k00, k01), (k10, k11)) = join(
        all(),
        || pair((r0, c0), (r0, c1)),
        || pair((r1, c0), (r1, c1)),
    );
    Ok(Block::Split(Box::new(Quad {
        rows: [clusters[r0].len, clusters[r1].len],
        cols: [clusters[c0].len, clusters[c1].len],
        kids: [k00?, k01?, k10?, k11?],
    })))
}

impl<T: Scalar> Block<T> {
    pub(super) fn dims(&self) -> (usize, usize) {
        match self {
            Block::Dense(entries) => (entries.rows(), entries.cols()),
            Block::LowRank(block) => (block.rows(), block.cols()),
            Block::Split(quad) => (quad.rows[0] + quad.rows[1], quad.cols[0] + quad.cols[1]),
        }
    }

    pub(super) fn apply_add(&self, transposed: bool, alpha: T, x: MatRef<'_, T>, y: MatMut<'_, T>) {
        match self {
            Block::Dense(entries) if transposed => gemm(y, true, entries.as_ref().t(), x, alpha),
            Block::Dense(entries) => gemm(y, true, entries.as_ref(), x, alpha),
            Block::LowRank(block) => block.apply_add_to(transposed, alpha, x, y),
            Block::Split(quad) => {
                let (from, onto) = if transposed {
                    (quad.rows, quad.cols)
                } else {
                    (quad.cols, quad.rows)
                };
                let (x0, x1) = x.split_rows(from[0]);
                let (mut y0, mut y1) = y.split_rows(onto[0]);
                let kid =
                    |i: usize, j: usize| &quad.kids[if transposed { 2 * j + i } else { 2 * i + j }];
                kid(0, 0).apply_add(transposed, alpha, x0, y0.rb_mut());
                kid(0, 1).apply_add(transposed, alpha, x1, y0);
                kid(1, 0).apply_add(transposed, alpha, x0, y1.rb_mut());
                kid(1, 1).apply_add(transposed, alpha, x1, y1);
            }
        }
    }

    pub(super) fn for_each_leaf(&self, f: &mut impl FnMut(&Block<T>)) {
        match self {
            Block::Split(quad) => quad.kids.iter().for_each(|kid| kid.for_each_leaf(f)),
            leaf => f(leaf),
        }
    }

    pub(super) fn stored(&self) -> usize {
        let mut scalars = 0;
        self.for_each_leaf(&mut |leaf| {
            scalars += match leaf {
                Block::Dense(entries) => entries.rows() * entries.cols(),
                Block::LowRank(block) => block.rank() * (block.rows() + block.cols()),
                Block::Split(_) => 0,
            }
        });
        scalars
    }

    pub(super) fn max_rank(&self) -> usize {
        let mut largest = 0;
        self.for_each_leaf(&mut |leaf| {
            if let Block::LowRank(block) = leaf {
                largest = largest.max(block.rank());
            }
        });
        largest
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
    pub(super) order: Vec<usize>,
    pub(super) root: Block<T>,
}

impl<T: Scalar> LinearOperator<T> for HMatrix<T> {
    fn n(&self) -> usize {
        self.order.len()
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        self.multiplied(x, y, 1);
    }

    fn apply_block(&self, x: &[T], y: &mut [T], s: usize) {
        self.multiplied(x, y, s);
    }
}

impl<T: Scalar> HMatrix<T> {
    /// The matrix of `source` on `tree`. The blocks are filled on the
    /// current workers ([`crate::parallel`]), the four blocks of a split
    /// side by side, each leaf by one call of [`BlockSource::dense`] or
    /// [`BlockSource::low_rank`].
    ///
    /// Fails with [`RslabError::DimensionMismatch`] where the factors of a
    /// block do not have the sizes of its clusters.
    pub fn build(tree: &ClusterTree, source: &impl BlockSource<T>) -> Result<Self, RslabError> {
        Ok(HMatrix {
            order: tree.order().to_vec(),
            root: block(tree, source, (0, 0))?,
        })
    }

    /// The scalars the blocks hold: the entries of the dense blocks and of
    /// the factors of the low-rank ones.
    pub fn stored(&self) -> usize {
        self.root.stored()
    }

    /// The largest rank of a low-rank block.
    pub fn max_rank(&self) -> usize {
        self.root.max_rank()
    }
}

impl<T: Scalar> HMatrix<T> {
    fn multiplied(&self, x: &[T], y: &mut [T], s: usize) {
        let n = self.order.len();
        assert!(
            x.len() == n * s && y.len() == n * s,
            "{s} columns of {n} entries"
        );
        let in_tree_order = Mat::from_fn(n, s, |p, c| x[c * n + self.order[p]]);
        let mut product = Mat::zeros(n, s);
        self.root
            .apply_add(false, T::one(), in_tree_order.as_ref(), product.as_mut());
        for c in 0..s {
            for (p, &unknown) in self.order.iter().enumerate() {
                y[c * n + unknown] = product[(p, c)];
            }
        }
    }
}
