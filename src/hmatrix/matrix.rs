//! A matrix as a tree of blocks over a cluster tree, built from the leaves
//! the caller fills, with its product with vectors. The blocks are nodes
//! numbered from the root, and the leaves among them hold the entries.
//! <https://github.com/milanofthe/rslab/issues/311>

use crate::constants::{FORK_MIN_FLOPS, GEMM_NS_PER_FLOP, SCAN_NS_PER_ENTRY, SINGLE_MARGIN};
use crate::dense::mat::{gemm, norm, Mat, MatMut, MatRef};
use crate::error::RslabError;
use crate::numeric::krylov::LinearOperator;
use crate::parallel::{
    gather_columns_indexed, gather_columns_into, scatter_columns_into, Ordered, ScalarRates,
    Scratch,
};
use crate::scalar::Scalar;
use rspool::{chunks_mut, join, map, map_owned, Work};

use super::access::{validate_dense_block, validate_unknowns, Index, Part};
use super::low_rank::LowRank;
use super::product::{Place, Schedule};
use super::tree::ClusterTree;
use crate::ordering::inverse;

/// The entries of an operator: one by one, a row or a column of a block,
/// or a whole block. The unknowns are numbered as the caller numbers them.
/// A closure `Fn(usize, usize) -> T` gives its entries one by one.
pub trait Entries<T: Scalar>: Sync {
    /// The entry of the operator in the row of the unknown `i` and the
    /// column of the unknown `j`.
    fn entry(&self, i: usize, j: usize) -> T;

    /// Writes the entries of the row of the unknown `i` in the columns of
    /// the unknowns `cols` to `out`: entry by entry, unless the source
    /// fills a row in a faster way of its own.
    fn row(&self, i: usize, cols: &[usize], out: &mut [T]) {
        for (entry, &j) in out.iter_mut().zip(cols) {
            *entry = self.entry(i, j);
        }
    }

    /// Writes the entries of the column of the unknown `j` in the rows of
    /// the unknowns `rows` to `out`, as [`Entries::row`] does for a row.
    fn col(&self, j: usize, rows: &[usize], out: &mut [T]) {
        for (entry, &i) in out.iter_mut().zip(rows) {
            *entry = self.entry(i, j);
        }
    }

    /// Writes the entries of the block of the unknowns `rows x cols` to
    /// `out`, column-major: column by column ([`Entries::col`]), unless the
    /// source fills a block in a faster way of its own.
    fn dense(&self, rows: &[usize], cols: &[usize], out: &mut [T]) {
        for (column, &j) in out.chunks_exact_mut(rows.len().max(1)).zip(cols) {
            self.col(j, rows, column);
        }
    }
}

impl<T: Scalar, F: Fn(usize, usize) -> T + Sync> Entries<T> for F {
    fn entry(&self, i: usize, j: usize) -> T {
        self(i, j)
    }
}

/// What the caller knows of its operator beside its entries: which blocks
/// are of low rank, and the factors of such a block. The clusters are
/// indices into [`ClusterTree::clusters`].
pub trait BlockSource<T: Scalar>: Entries<T> {
    /// Whether the block of the clusters `rows x cols` is admissible: of low
    /// rank at the accuracy the caller wants, as a rule because the two
    /// clusters lie apart.
    fn admissible(&self, rows: usize, cols: usize) -> bool;

    /// The factors of the admissible block of the unknowns `rows x cols`,
    /// or `None` where the block does not compress and is to be stored
    /// dense ([`Entries::dense`]). A source that knows its entries alone
    /// returns [`cross`](super::cross) at its tolerance.
    fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<T>>;
}

pub(super) static APPLY_RATE: ScalarRates = ScalarRates::new(GEMM_NS_PER_FLOP);
pub(super) static COPY_RATE: ScalarRates = ScalarRates::new(SCAN_NS_PER_ENTRY);

#[derive(Clone, Debug)]
pub(super) enum Leaf<T> {
    Dense(Mat<T>),
    LowRank(LowRank<T>),
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Kind {
    Split([usize; 4]),
    SymSplit([usize; 3]),
    Leaf(usize),
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Node {
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) kind: Kind,
    pub(super) stored: usize,
}

pub(super) trait Leaves<T>: Sync {
    fn get(&self, at: usize) -> &Leaf<T>;
}

impl<T: Sync> Leaves<T> for [Leaf<T>] {
    fn get(&self, at: usize) -> &Leaf<T> {
        &self[at]
    }
}

impl<T: Send + Sync> Leaves<T> for Ordered<Leaf<T>> {
    fn get(&self, at: usize) -> &Leaf<T> {
        self.read(at)
    }
}

pub(super) struct Blocks<'a, L: ?Sized> {
    pub(super) nodes: &'a [Node],
    pub(super) leaves: &'a L,
}

impl<L: ?Sized> Clone for Blocks<'_, L> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<L: ?Sized> Copy for Blocks<'_, L> {}

pub(super) type Clusters = (usize, usize, bool);

pub(super) fn shape(
    tree: &ClusterTree,
    admissible: &impl Fn(usize, usize) -> bool,
    (rows, cols): (usize, usize),
    triangle: bool,
    nodes: &mut Vec<Node>,
    places: &mut Vec<Clusters>,
) -> usize {
    let clusters = tree.clusters();
    let empty = clusters[rows].len == 0 || clusters[cols].len == 0;
    let is_admissible = !empty && admissible(rows, cols);
    let at = nodes.len();
    nodes.push(Node {
        rows: clusters[rows].len,
        cols: clusters[cols].len,
        kind: Kind::Leaf(places.len()),
        stored: 0,
    });
    match clusters[rows].children.zip(clusters[cols].children) {
        Some(((r0, r1), (c0, c1))) if !is_admissible => {
            if triangle && rows == cols {
                let kids = [(r0, c0), (r0, c1), (r1, c1)]
                    .map(|halves| shape(tree, admissible, halves, true, nodes, places));
                nodes[at].kind = Kind::SymSplit(kids);
            } else {
                let kids = [(r0, c0), (r0, c1), (r1, c0), (r1, c1)]
                    .map(|halves| shape(tree, admissible, halves, false, nodes, places));
                nodes[at].kind = Kind::Split(kids);
            }
        }
        _ => places.push((rows, cols, is_admissible)),
    }
    at
}

pub(super) fn between(
    trees: (&ClusterTree, &ClusterTree),
    admissible: &impl Fn(usize, usize) -> bool,
    (rows, cols): (usize, usize),
    triangle: bool,
    places: &mut Vec<Clusters>,
) {
    let empty = trees.0.clusters()[rows].len == 0 || trees.1.clusters()[cols].len == 0;
    let is_admissible = !empty && admissible(rows, cols);
    let halves = |tree: &ClusterTree, cluster: usize| tree.clusters()[cluster].children;
    let on_the_diagonal = triangle && rows == cols;
    let mut block =
        |rows: usize, cols: usize| between(trees, admissible, (rows, cols), triangle, places);
    match (halves(trees.0, rows), halves(trees.1, cols)) {
        _ if is_admissible => places.push((rows, cols, true)),
        (None, None) => places.push((rows, cols, false)),
        (Some((r0, r1)), None) => [r0, r1].into_iter().for_each(|rows| block(rows, cols)),
        (None, Some((c0, c1))) => [c0, c1].into_iter().for_each(|cols| block(rows, cols)),
        (Some((r0, r1)), Some((c0, c1))) => {
            let below = (r1, c0);
            for (rows, cols) in [(r0, c0), (r0, c1), below, (r1, c1)] {
                if !(on_the_diagonal && (rows, cols) == below) {
                    block(rows, cols);
                }
            }
        }
    }
}

pub(super) fn leaf<T: Scalar>(
    trees: (&ClusterTree, &ClusterTree),
    source: &impl BlockSource<T>,
    (rows, cols, admissible): Clusters,
) -> Result<Leaf<T>, RslabError> {
    let (rows, cols) = (trees.0.unknowns(rows), trees.1.unknowns(cols));
    if rows.is_empty() || cols.is_empty() {
        return Ok(Leaf::Dense(Mat::zeros(rows.len(), cols.len())));
    }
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
            Ok(Leaf::LowRank(block))
        }
        None => {
            let mut entries = Mat::zeros(rows.len(), cols.len());
            source.dense(rows, cols, entries.col_major_mut());
            Ok(Leaf::Dense(entries))
        }
    }
}

impl ClusterTree {
    fn cluster_blocks(
        &self,
        admissible: impl Fn(usize, usize) -> bool,
        triangle: bool,
    ) -> Vec<(usize, usize, bool)> {
        let (mut nodes, mut places) = (Vec::new(), Vec::new());
        shape(self, &admissible, (0, 0), triangle, &mut nodes, &mut places);
        places
    }

    /// The blocks that an [`HMatrix`] on this tree holds, each as its two
    /// clusters `(rows, cols)` and whether `admissible` holds for them: what
    /// the matrix of an operator takes before any of its entries is formed.
    pub fn blocks(&self, admissible: impl Fn(usize, usize) -> bool) -> Vec<(usize, usize, bool)> {
        self.cluster_blocks(admissible, false)
    }

    /// The blocks that a matrix in symmetric triangle storage holds on this tree
    /// ([`HMatrix::build_triangle`]), splitting the larger side when one side
    /// is a leaf.
    pub fn blocks_of_a_triangle(
        &self,
        admissible: impl Fn(usize, usize) -> bool,
    ) -> Vec<(usize, usize, bool)> {
        let mut places = Vec::new();
        between((self, self), &admissible, (0, 0), true, &mut places);
        places
    }

    /// The blocks that a factorable symmetric matrix holds on this tree
    /// ([`HMatrix::build_symmetric`]), matching [`blocks`](Self::blocks).
    pub fn blocks_symmetric(
        &self,
        admissible: impl Fn(usize, usize) -> bool,
    ) -> Vec<(usize, usize, bool)> {
        self.cluster_blocks(admissible, true)
    }

    /// The blocks that a matrix between this tree of its rows and the tree
    /// `cols` of its columns holds ([`HMatrix::build_between`]).
    pub fn blocks_between(
        &self,
        cols: &ClusterTree,
        admissible: impl Fn(usize, usize) -> bool,
    ) -> Vec<(usize, usize, bool)> {
        let mut places = Vec::new();
        between((self, cols), &admissible, (0, 0), false, &mut places);
        places
    }
}

#[derive(Clone, Debug)]
pub(super) enum Held<T: Scalar> {
    Full(Leaf<T>),
    Low(Leaf<T::Low>),
}

impl<T: Scalar> Held<T> {
    pub(super) fn rows(&self) -> usize {
        match self {
            Held::Full(leaf) => leaf.rows(),
            Held::Low(leaf) => leaf.rows(),
        }
    }

    pub(super) fn cols(&self) -> usize {
        match self {
            Held::Full(leaf) => leaf.cols(),
            Held::Low(leaf) => leaf.cols(),
        }
    }

    pub(super) fn stored(&self) -> usize {
        match self {
            Held::Full(leaf) => leaf.stored(),
            Held::Low(leaf) => leaf.stored(),
        }
    }

    pub(super) fn rank(&self) -> usize {
        match self {
            Held::Full(leaf) => leaf.rank(),
            Held::Low(leaf) => leaf.rank(),
        }
    }

    pub(super) fn factored(&self) -> bool {
        matches!(
            self,
            Held::Full(Leaf::LowRank(_)) | Held::Low(Leaf::LowRank(_))
        )
    }

    pub(super) fn bytes(&self) -> usize {
        match self {
            Held::Full(leaf) => leaf.stored() * std::mem::size_of::<T>(),
            Held::Low(leaf) => leaf.stored() * std::mem::size_of::<T::Low>(),
        }
    }

    pub(super) fn frobenius(&self) -> f64 {
        match self {
            Held::Full(leaf) => leaf.frobenius(),
            Held::Low(leaf) => leaf.frobenius(),
        }
    }

    pub(super) fn write_to_dense(&self, transposed: bool, out: MatMut<'_, T>) {
        match self {
            Held::Full(leaf) => leaf.write_to_dense(transposed, out),
            Held::Low(_) => self.clone().full().write_to_dense(transposed, out),
        }
    }

    pub(super) fn is_low(&self) -> bool {
        matches!(self, Held::Low(_))
    }

    pub(super) fn full(self) -> Leaf<T> {
        match self {
            Held::Full(leaf) => leaf,
            Held::Low(Leaf::Dense(entries)) => Leaf::Dense(Mat::promoted(&entries)),
            Held::Low(Leaf::LowRank(block)) => Leaf::LowRank(LowRank::promoted(&block)),
        }
    }

    pub(super) fn low(&self) -> Leaf<T::Low> {
        match self {
            Held::Full(leaf) => leaf.demoted(),
            Held::Low(leaf) => leaf.clone(),
        }
    }
}

impl<T: Scalar> Leaf<T> {
    pub(super) fn demoted(&self) -> Leaf<T::Low> {
        match self {
            Leaf::Dense(entries) => Leaf::Dense(entries.demoted()),
            Leaf::LowRank(block) => Leaf::LowRank(block.demoted()),
        }
    }

    pub(super) fn apply_add(&self, transposed: bool, alpha: T, x: MatRef<'_, T>, y: MatMut<'_, T>) {
        match self {
            Leaf::Dense(entries) if transposed => gemm(y, true, entries.as_ref().t(), x, alpha),
            Leaf::Dense(entries) => gemm(y, true, entries.as_ref(), x, alpha),
            Leaf::LowRank(block) => block.apply_add_to(transposed, alpha, x, y),
        }
    }

    pub(super) fn write_to_dense(&self, transposed: bool, mut out: MatMut<'_, T>) {
        match self {
            Leaf::Dense(entries) if transposed => {
                for j in 0..entries.rows() {
                    for i in 0..entries.cols() {
                        out.set(i, j, entries[(j, i)]);
                    }
                }
            }
            Leaf::Dense(entries) => {
                for j in 0..entries.cols() {
                    for i in 0..entries.rows() {
                        out.set(i, j, entries[(i, j)]);
                    }
                }
            }
            Leaf::LowRank(block) => {
                if block.rank() == 0 {
                    return;
                }
                let (u, v) = block.factors();
                if transposed {
                    gemm(out, false, v, u.t(), T::one());
                } else {
                    gemm(out, false, u, v.t(), T::one());
                }
            }
        }
    }

    pub(super) fn rows(&self) -> usize {
        match self {
            Leaf::Dense(entries) => entries.rows(),
            Leaf::LowRank(block) => block.rows(),
        }
    }

    pub(super) fn cols(&self) -> usize {
        match self {
            Leaf::Dense(entries) => entries.cols(),
            Leaf::LowRank(block) => block.cols(),
        }
    }

    pub(super) fn stored(&self) -> usize {
        match self {
            Leaf::Dense(entries) => entries.rows() * entries.cols(),
            Leaf::LowRank(block) => block.rank() * (block.rows() + block.cols()),
        }
    }

    pub(super) fn rank(&self) -> usize {
        match self {
            Leaf::Dense(_) => 0,
            Leaf::LowRank(block) => block.rank(),
        }
    }

    pub(super) fn transposed(self) -> Self {
        match self {
            Leaf::Dense(m) => Leaf::Dense(Mat::from_fn(m.cols(), m.rows(), |i, j| m[(j, i)])),
            Leaf::LowRank(lr) => {
                let (u, v) = lr.into_factors();
                Leaf::LowRank(LowRank::from_mats(v, u))
            }
        }
    }

    pub(super) fn frobenius(&self) -> f64 {
        match self {
            Leaf::Dense(entries) => norm(entries.col_major()),
            Leaf::LowRank(block) => block.frobenius(),
        }
    }
}

fn split_kids(nodes: &[Node], kids: [usize; 4], transposed: bool) -> ([usize; 4], usize) {
    let kid = |i: usize, j: usize| kids[if transposed { 2 * j + i } else { 2 * i + j }];
    let ordered = [kid(0, 0), kid(0, 1), kid(1, 0), kid(1, 1)];
    let stored = kids
        .iter()
        .fold(0usize, |acc, &c| acc.saturating_add(nodes[c].stored));
    (ordered, stored)
}

pub(super) fn split_apply_add<T: Scalar>(
    nodes: &[Node],
    kids: [usize; 4],
    transposed: bool,
    alpha: T,
    x: MatRef<'_, T>,
    y: MatMut<'_, T>,
    f: &(impl Fn(usize, bool, T, MatRef<'_, T>, MatMut<'_, T>) + Sync),
) {
    let first = nodes[kids[0]];
    let (from, onto) = if transposed {
        (first.rows, first.cols)
    } else {
        (first.cols, first.rows)
    };
    let (x0, x1) = x.split_rows(from);
    let (mut y0, mut y1) = y.split_rows(onto);
    let ([k00, k01, k10, k11], stored) = split_kids(nodes, kids, transposed);
    let work_scalars = stored.saturating_mul(x.cols());
    if work_scalars >= FORK_MIN_FLOPS {
        join(
            Work::of(work_scalars as f64, APPLY_RATE.of::<T>()),
            || {
                f(k00, transposed, alpha, x0, y0.rb_mut());
                f(k01, transposed, alpha, x1, y0);
            },
            || {
                f(k10, transposed, alpha, x0, y1.rb_mut());
                f(k11, transposed, alpha, x1, y1);
            },
        );
    } else {
        f(k00, transposed, alpha, x0, y0.rb_mut());
        f(k01, transposed, alpha, x1, y0);
        f(k10, transposed, alpha, x0, y1.rb_mut());
        f(k11, transposed, alpha, x1, y1);
    }
}

pub(super) fn split_to_dense<T: Scalar>(
    nodes: &[Node],
    kids: [usize; 4],
    transposed: bool,
    out: MatMut<'_, T>,
    f: &(impl Fn(usize, bool, MatMut<'_, T>) + Sync),
) {
    let first = nodes[kids[0]];
    let (r, c) = if transposed {
        (first.cols, first.rows)
    } else {
        (first.rows, first.cols)
    };
    let (top, bot) = out.split_rows(r);
    let (tl, tr) = top.split_cols(c);
    let (bl, br) = bot.split_cols(c);
    let ([k00, k01, k10, k11], stored) = split_kids(nodes, kids, transposed);
    if stored >= FORK_MIN_FLOPS {
        join(
            Work::of(stored as f64, COPY_RATE.of::<T>()),
            || {
                f(k00, transposed, tl);
                f(k01, transposed, tr);
            },
            || {
                f(k10, transposed, bl);
                f(k11, transposed, br);
            },
        );
    } else {
        f(k00, transposed, tl);
        f(k01, transposed, tr);
        f(k10, transposed, bl);
        f(k11, transposed, br);
    }
}

impl<L: ?Sized> Blocks<'_, L> {
    pub(super) fn apply_into<T: Scalar>(
        self,
        at: usize,
        transposed: bool,
        rows: usize,
        x: MatRef<'_, T>,
    ) -> Mat<T>
    where
        L: Leaves<T>,
    {
        let mut out = Mat::zeros(rows, x.cols());
        self.apply_add(at, transposed, T::one(), x, out.as_mut());
        out
    }

    pub(super) fn dense_into<T: Scalar>(
        self,
        at: usize,
        transposed: bool,
        rows: usize,
        cols: usize,
    ) -> Mat<T>
    where
        L: Leaves<T>,
    {
        let mut out = Mat::zeros(rows, cols);
        self.to_dense(at, transposed, out.as_mut());
        out
    }

    pub(super) fn apply_add<T: Scalar>(
        self,
        at: usize,
        transposed: bool,
        alpha: T,
        x: MatRef<'_, T>,
        y: MatMut<'_, T>,
    ) where
        L: Leaves<T>,
    {
        match self.nodes[at].kind {
            Kind::Leaf(leaf) => self.leaves.get(leaf).apply_add(transposed, alpha, x, y),
            Kind::Split(kids) => {
                split_apply_add(
                    self.nodes,
                    kids,
                    transposed,
                    alpha,
                    x,
                    y,
                    &|c, t, a, x, y| {
                        self.apply_add(c, t, a, x, y);
                    },
                );
            }
            Kind::SymSplit([first, upper, second]) => {
                let r = self.nodes[first].rows;
                let (x0, x1) = x.split_rows(r);
                let (mut y0, mut y1) = y.split_rows(r);
                let work_scalars = self.nodes[at].stored.saturating_mul(x.cols());
                if work_scalars >= FORK_MIN_FLOPS {
                    join(
                        Work::of(work_scalars as f64, APPLY_RATE.of::<T>()),
                        || {
                            self.apply_add(first, false, alpha, x0, y0.rb_mut());
                            self.apply_add(upper, false, alpha, x1, y0);
                        },
                        || {
                            self.apply_add(upper, true, alpha, x0, y1.rb_mut());
                            self.apply_add(second, false, alpha, x1, y1);
                        },
                    );
                } else {
                    self.apply_add(first, false, alpha, x0, y0.rb_mut());
                    self.apply_add(upper, false, alpha, x1, y0);
                    self.apply_add(upper, true, alpha, x0, y1.rb_mut());
                    self.apply_add(second, false, alpha, x1, y1);
                }
            }
        }
    }

    pub(super) fn to_dense<T: Scalar>(self, at: usize, transposed: bool, out: MatMut<'_, T>)
    where
        L: Leaves<T>,
    {
        match self.nodes[at].kind {
            Kind::Leaf(leaf) => self.leaves.get(leaf).write_to_dense(transposed, out),
            Kind::Split(kids) => {
                split_to_dense(self.nodes, kids, transposed, out, &|c, t, o| {
                    self.to_dense(c, t, o);
                });
            }
            Kind::SymSplit([first, upper, second]) => {
                let r = self.nodes[first].rows;
                let (top, bot) = out.split_rows(r);
                let (tl, tr) = top.split_cols(r);
                let (bl, br) = bot.split_cols(r);
                let stored = self.nodes[at].stored;
                if stored >= FORK_MIN_FLOPS {
                    join(
                        Work::of(stored as f64, COPY_RATE.of::<T>()),
                        || {
                            self.to_dense(first, false, tl);
                            self.to_dense(upper, false, tr);
                        },
                        || {
                            self.to_dense(upper, true, bl);
                            self.to_dense(second, false, br);
                        },
                    );
                } else {
                    self.to_dense(first, false, tl);
                    self.to_dense(upper, false, tr);
                    self.to_dense(upper, true, bl);
                    self.to_dense(second, false, br);
                }
            }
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
pub struct HMatrix<T: Scalar> {
    pub(super) order: Vec<usize>,
    pub(super) position: Vec<usize>,
    pub(super) columns: Option<Vec<usize>>,
    pub(super) mirrored: bool,
    pub(super) nodes: Vec<Node>,
    pub(super) leaves: Vec<Held<T>>,
    pub(super) places: Vec<Place>,
    schedule: Schedule,
    index: std::sync::OnceLock<Index>,
    scratch: Scratch<(Vec<T>, Vec<T>)>,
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

pub(super) fn fill_blocks<T: Scalar>(
    trees: (&ClusterTree, &ClusterTree),
    source: &impl BlockSource<T>,
    clusters: &[Clusters],
) -> Result<Vec<Leaf<T>>, RslabError> {
    let size = |at: &usize| {
        let (rows, cols, _) = clusters[*at];
        trees.0.clusters()[rows].len * trees.1.clusters()[cols].len
    };
    let mut order: Vec<usize> = (0..clusters.len()).collect();
    order.sort_by_key(|at| std::cmp::Reverse(size(at)));
    let filled = map(order.len(), Work::ns(f64::INFINITY), |at| {
        leaf(trees, source, clusters[order[at]])
    });
    let mut slots: Vec<Option<Leaf<T>>> = (0..clusters.len()).map(|_| None).collect();
    for (at, block) in order.into_iter().zip(filled) {
        slots[at] = Some(block?);
    }
    Ok(slots.into_iter().flatten().collect())
}

impl<T: Scalar> HMatrix<T> {
    fn build_square(
        tree: &ClusterTree,
        source: &impl BlockSource<T>,
        mirrored: bool,
    ) -> Result<Self, RslabError> {
        let _s = rsprobe::scope!("hmatrix_build");
        let (mut nodes, mut places) = (Vec::new(), Vec::new());
        let admissible = |rows: usize, cols: usize| source.admissible(rows, cols);
        shape(tree, &admissible, (0, 0), mirrored, &mut nodes, &mut places);
        let mut matrix = Self::filled((tree, tree), source, &places, mirrored)?;
        for at in (0..nodes.len()).rev() {
            nodes[at].stored = match nodes[at].kind {
                Kind::Leaf(leaf) => matrix.leaves[leaf].stored(),
                Kind::Split(kids) => kids.iter().map(|&kid| nodes[kid].stored).sum(),
                Kind::SymSplit(kids) => kids.iter().map(|&kid| nodes[kid].stored).sum(),
            };
        }
        matrix.nodes = nodes;
        Ok(matrix)
    }

    /// The matrix of `source` on `tree`. The blocks are filled side by
    /// side on the current workers ([`rspool`]), the largest
    /// first, each by one call of [`Entries::dense`] or
    /// [`BlockSource::low_rank`].
    ///
    /// Fails with [`RslabError::DimensionMismatch`] where the factors of a
    /// block do not have the sizes of its clusters.
    pub fn build(tree: &ClusterTree, source: &impl BlockSource<T>) -> Result<Self, RslabError> {
        Self::build_square(tree, source, false)
    }

    /// The matrix of a symmetric `source` on `tree`, `A = A^T` without a
    /// conjugation, in half the memory: it holds the blocks on and above
    /// the diagonal of the block tree, and its product applies a block
    /// above the diagonal a second time, transposed. The source is asked
    /// for those blocks alone.
    ///
    /// The matrix is a [`LinearOperator`] and factors symmetrically via
    /// [`ldlt`](Self::ldlt) and [`into_ldlt`](Self::into_ldlt). [`lu`](Self::lu)
    /// takes a full matrix and fails on this one.
    ///
    /// Fails as [`build`](Self::build) does.
    pub fn build_symmetric(
        tree: &ClusterTree,
        source: &impl BlockSource<T>,
    ) -> Result<Self, RslabError> {
        Self::build_square(tree, source, true)
    }

    /// The matrix of a symmetric `source` on `tree`, `A = A^T` without a
    /// conjugation, in half the memory using unbalanced leaf splitting
    /// ([`ClusterTree::blocks_of_a_triangle`]). Suited to operator matrices on
    /// grouped trees with unequal layer depths; [`ldlt`](Self::ldlt) and
    /// [`lu`](Self::lu) fail on it.
    pub fn build_triangle(
        tree: &ClusterTree,
        source: &impl BlockSource<T>,
    ) -> Result<Self, RslabError> {
        let _s = rsprobe::scope!("hmatrix_build");
        let mut places = Vec::new();
        let admissible = |rows: usize, cols: usize| source.admissible(rows, cols);
        between((tree, tree), &admissible, (0, 0), true, &mut places);
        Self::filled((tree, tree), source, &places, true)
    }

    /// The matrix of `source` between two trees: the rows are the unknowns
    /// of `rows` and the columns those of `cols`, which number two sets of
    /// unknowns of their own. The source takes a row cluster of the first
    /// tree and a column cluster of the second, and a block splits on the
    /// side that has halves where the other is a leaf.
    ///
    /// [`product`](Self::product) multiplies it. The matrix is no
    /// [`LinearOperator`] unless it is square, and [`lu`](Self::lu) fails
    /// on it.
    ///
    /// Fails as [`build`](Self::build) does.
    pub fn build_between(
        rows: &ClusterTree,
        cols: &ClusterTree,
        source: &impl BlockSource<T>,
    ) -> Result<Self, RslabError> {
        let _s = rsprobe::scope!("hmatrix_build");
        let mut places = Vec::new();
        let admissible = |rows: usize, cols: usize| source.admissible(rows, cols);
        between((rows, cols), &admissible, (0, 0), false, &mut places);
        let mut matrix = Self::filled((rows, cols), source, &places, false)?;
        matrix.columns = Some(cols.order().to_vec());
        Ok(matrix)
    }

    fn filled(
        trees: (&ClusterTree, &ClusterTree),
        source: &impl BlockSource<T>,
        clusters: &[Clusters],
        mirrored: bool,
    ) -> Result<Self, RslabError> {
        let leaves: Vec<Held<T>> = fill_blocks(trees, source, clusters)?
            .into_iter()
            .map(Held::Full)
            .collect();
        rsprobe::max!(
            DEBUG,
            "max_rank",
            leaves.iter().map(Held::rank).max().unwrap_or(0)
        );
        let places: Vec<Place> = clusters
            .iter()
            .map(|&(rows, cols, _)| Place {
                row: trees.0.clusters()[rows].start,
                col: trees.1.clusters()[cols].start,
            })
            .collect();
        Ok(HMatrix {
            order: trees.0.order().to_vec(),
            position: inverse(trees.0.order()),
            columns: None,
            mirrored,
            schedule: Schedule::new(trees.0.n(), &places, &leaves, mirrored),
            index: std::sync::OnceLock::new(),
            scratch: Scratch::default(),
            nodes: Vec::new(),
            leaves,
            places,
        })
    }

    pub(super) fn from_symmetric_leaves(
        order: Vec<usize>,
        position: Vec<usize>,
        mut nodes: Vec<Node>,
        leaves: Vec<Leaf<T>>,
        places: Vec<Place>,
    ) -> Self {
        let leaves: Vec<Held<T>> = leaves.into_iter().map(Held::Full).collect();
        for at in (0..nodes.len()).rev() {
            nodes[at].stored = match nodes[at].kind {
                Kind::Leaf(leaf) => leaves[leaf].stored(),
                Kind::Split(kids) => kids.iter().map(|&kid| nodes[kid].stored).sum(),
                Kind::SymSplit(kids) => kids.iter().map(|&kid| nodes[kid].stored).sum(),
            };
        }
        let schedule = Schedule::new(order.len(), &places, &leaves, true);
        HMatrix {
            order,
            position,
            columns: None,
            mirrored: true,
            nodes,
            leaves,
            places,
            schedule,
            index: std::sync::OnceLock::new(),
            scratch: Scratch::default(),
        }
    }

    /// Returns `D A D` for a symmetric matrix (`self.mirrored`) and real
    /// diagonal scaling `diag` (indexed in caller numbering), scaling every
    /// dense and low-rank leaf in place on its existing block tree without
    /// recompressing any block.
    pub fn scaled_symmetric(&self, diag: &[f64]) -> Result<Self, RslabError> {
        if !self.mirrored || self.nodes.is_empty() {
            return Err(RslabError::InvalidInput(
                "scaled_symmetric takes a symmetric HMatrix built with build_symmetric".into(),
            ));
        }
        let n = self.order.len();
        if diag.len() != n {
            return Err(RslabError::DimensionMismatch {
                expected: n,
                got: diag.len(),
            });
        }
        let d_ord: Vec<f64> = self.order.iter().map(|&u| diag[u]).collect();
        fn scale_leaf<S: Scalar>(leaf: &Leaf<S>, place: Place, d_ord: &[f64]) -> Leaf<S> {
            match leaf {
                Leaf::Dense(m) => {
                    let mut out = m.clone();
                    let (rows, cols) = (out.rows(), out.cols());
                    for c in 0..cols {
                        let dc = S::from_real(d_ord[place.col + c]);
                        let col = out.col_mut(c);
                        for (r, entry) in col.iter_mut().enumerate().take(rows) {
                            *entry = *entry * S::from_real(d_ord[place.row + r]) * dc;
                        }
                    }
                    Leaf::Dense(out)
                }
                Leaf::LowRank(lr) => {
                    let mut out = lr.clone();
                    let (rows, cols, rank) = (out.rows(), out.cols(), out.rank());
                    let (mut u, mut v) = out.factors_mut();
                    for k in 0..rank {
                        for r in 0..rows {
                            let dr = S::from_real(d_ord[place.row + r]);
                            u.set(r, k, u.get(r, k) * dr);
                        }
                        for c in 0..cols {
                            let dc = S::from_real(d_ord[place.col + c]);
                            v.set(c, k, v.get(c, k) * dc);
                        }
                    }
                    Leaf::LowRank(out)
                }
            }
        }
        let entries = Work::of(self.stored() as f64, COPY_RATE.of::<T>());
        let leaves = map(self.leaves.len(), entries, |i| match &self.leaves[i] {
            Held::Full(leaf) => Held::Full(scale_leaf(leaf, self.places[i], &d_ord)),
            Held::Low(leaf) => Held::Low(scale_leaf(leaf, self.places[i], &d_ord)),
        });
        let schedule = Schedule::new(n, &self.places, &leaves, true);
        Ok(HMatrix {
            order: self.order.clone(),
            position: self.position.clone(),
            columns: None,
            mirrored: true,
            nodes: self.nodes.clone(),
            leaves,
            places: self.places.clone(),
            schedule,
            index: std::sync::OnceLock::new(),
            scratch: Scratch::default(),
        })
    }

    /// This matrix in the lower-precision field, with the same blocks: the
    /// input of an LU whose factors take half the memory, which
    /// [`MixedPrecision`](crate::MixedPrecision) applies inside an iteration
    /// in the higher field.
    pub fn demoted(&self) -> HMatrix<T::Low> {
        let entries = Work::of(self.stored() as f64, COPY_RATE.of::<T>());
        let leaves = map(self.leaves.len(), entries, |leaf| {
            Held::Full(self.leaves[leaf].low())
        });
        HMatrix {
            order: self.order.clone(),
            position: self.position.clone(),
            columns: self.columns.clone(),
            mirrored: self.mirrored,
            nodes: self.nodes.clone(),
            leaves,
            places: self.places.clone(),
            schedule: self.schedule.clone(),
            index: std::sync::OnceLock::new(),
            scratch: Scratch::default(),
        }
    }

    /// The scalars the blocks hold: the entries of the dense blocks and of
    /// the factors of the low-rank ones.
    pub fn stored(&self) -> usize {
        self.leaves.iter().map(Held::stored).sum()
    }

    /// The bytes the scalars of the blocks take, each block in its
    /// precision ([`rounded`](Self::rounded)).
    pub fn bytes(&self) -> usize {
        self.leaves.iter().map(Held::bytes).sum()
    }

    /// The bytes that a product with `s` vectors takes beside the matrix:
    /// the vectors in the order of the trees, the product, and the
    /// projections of the blocks of low rank that are held ahead.
    pub fn product_bytes(&self, s: usize) -> usize {
        let columns = self.columns.as_ref().map_or(self.order.len(), Vec::len);
        let scalars = self.order.len() + columns + self.schedule.ahead();
        scalars * s * std::mem::size_of::<T>()
    }

    /// The entry of the matrix in the row of the unknown `i` and the column
    /// of the unknown `j`, from the block that holds it. The first call
    /// builds an index of the blocks.
    ///
    /// Panics where `i` or `j` is no unknown of the rows or the columns.
    pub fn entry(&self, i: usize, j: usize) -> T {
        self.index()
            .entry(&self.places, &self.leaves, &self.position, (i, j))
    }

    fn index(&self) -> &Index {
        self.index
            .get_or_init(|| Index::new(self.columns.as_deref(), &self.places, &self.leaves))
    }

    /// Writes the entries of the block of the unknowns `rows x cols` to
    /// `out`, column-major, from the parts of the leaves that hold them:
    /// the block of any rows and columns, read on another block structure
    /// than the one of the matrix. The first call builds an index of the
    /// blocks ([`entry`](Self::entry)).
    ///
    /// Fails with [`RslabError::DimensionMismatch`] where `out` does not
    /// hold `rows.len() * cols.len()` entries, and with
    /// [`RslabError::InvalidInput`] where a row or a column is no unknown of
    /// the matrix.
    pub fn dense_block(
        &self,
        rows: &[usize],
        cols: &[usize],
        out: &mut [T],
    ) -> Result<(), RslabError> {
        let n = self.columns.as_ref().map_or(self.order.len(), Vec::len);
        validate_dense_block(rows, cols, (self.order.len(), n), out.len())?;
        out.fill(T::zero());
        for part in self.parts(rows, cols)? {
            match &self.leaves[part.leaf] {
                Held::Full(leaf) => part.write(leaf, rows.len(), out, |entry| entry),
                Held::Low(leaf) => part.write(leaf, rows.len(), out, T::promote),
            }
        }
        Ok(())
    }

    /// The block of the unknowns `rows x cols` as factors: the parts of the
    /// leaves that hold it, those of the dense leaves compressed, truncated
    /// to `tol` times its largest singular value ([`LowRank::truncate`]).
    ///
    /// Fails as [`dense_block`](Self::dense_block) does, and with
    /// [`RslabError::NotConverged`] where an SVD does not converge.
    pub fn low_rank_block(
        &self,
        rows: &[usize],
        cols: &[usize],
        tol: f64,
    ) -> Result<LowRank<T>, RslabError> {
        let (m, n) = (rows.len(), cols.len());
        let mut block = LowRank::zero(m, n);
        for part in self.parts(rows, cols)? {
            let (u, v) = match &self.leaves[part.leaf] {
                Held::Full(leaf) => part.factors(leaf, tol, |entry| entry)?,
                Held::Low(leaf) => part.factors(leaf, tol, T::promote)?,
            };
            let spread = |of: &Mat<T>, at: &[(usize, usize)], len: usize| {
                let mut full = Mat::zeros(len, of.cols());
                for (i, &(k, _)) in at.iter().enumerate() {
                    for c in 0..of.cols() {
                        full[(k, c)] = of[(i, c)];
                    }
                }
                full
            };
            let (u, v) = (spread(&u, &part.rows, m), spread(&v, &part.cols, n));
            block.append(T::one(), (0, 0), u.as_ref(), v.as_ref());
        }
        block.truncate(tol)?;
        Ok(block)
    }

    fn parts(&self, rows: &[usize], cols: &[usize]) -> Result<Vec<Part>, RslabError> {
        let index = self.index();
        let n = self.columns.as_ref().map_or(self.order.len(), Vec::len);
        validate_unknowns(rows, cols, (self.order.len(), n))?;
        let (rows, cols) = index.sorted(&self.position, rows, cols);
        let mut parts = index.parts(&self.places, &self.leaves, (&rows, &cols), false);
        if self.mirrored {
            let mirror = index.parts(&self.places, &self.leaves, (&cols, &rows), true);
            let above = |part: &Part| self.places[part.leaf].row != self.places[part.leaf].col;
            parts.extend(mirror.into_iter().filter(above));
        }
        Ok(parts)
    }

    /// The diagonal of a square matrix, entry by entry
    /// ([`entry`](Self::entry)).
    pub fn diagonal(&self) -> Vec<T> {
        (0..self.order.len()).map(|i| self.entry(i, i)).collect()
    }

    /// Appends the scalars of every block to `out`, little-endian, each in
    /// the precision it is held in: the content of the matrix, for a hash
    /// of it.
    pub fn le_bytes(&self, out: &mut Vec<u8>) {
        fn scalars<S: Scalar>(leaf: &Leaf<S>, out: &mut Vec<u8>) {
            let parts = match leaf {
                Leaf::Dense(entries) => [entries.col_major(), &[]],
                Leaf::LowRank(block) => [block.u(), block.v()],
            };
            parts
                .iter()
                .flat_map(|part| part.iter())
                .for_each(|scalar| scalar.le_bytes(out));
        }
        for held in &self.leaves {
            match held {
                Held::Full(leaf) => scalars(leaf, out),
                Held::Low(leaf) => scalars(leaf, out),
            }
        }
    }

    /// The largest rank of a low-rank block.
    pub fn max_rank(&self) -> usize {
        self.leaves.iter().map(Held::rank).max().unwrap_or(0)
    }

    /// This matrix with every block in the precision that the tolerance
    /// `tol` allows: a block is rounded to the lower-precision field where
    /// that changes it by at most `tol` times the root mean square of the
    /// norms of the blocks, with the margin of [`single_for`](crate::single_for).
    /// All blocks together then change by at most a sixteenth of `tol`
    /// times the norm of the matrix, in the Frobenius norm. At a loose
    /// tolerance every block is rounded, and at a tight one the weak
    /// blocks alone.
    ///
    /// The products stay in the field: a rounded block is widened as it is
    /// applied, so the matrix is one linear operator on the vectors of the
    /// field. [`lu`](Self::lu) factors the blocks as they are held, widened
    /// again.
    pub fn rounded(mut self, tol: f64) -> Self {
        if std::mem::size_of::<T::Low>() == std::mem::size_of::<T>() {
            return self;
        }
        let entries = Work::of(self.stored() as f64, COPY_RATE.of::<T>());
        let norms = map(self.leaves.len(), entries, |at| match &self.leaves[at] {
            Held::Full(leaf) => leaf.frobenius(),
            Held::Low(leaf) => leaf.frobenius(),
        });
        let mean = norms.iter().map(|norm| norm * norm).sum::<f64>() / norms.len().max(1) as f64;
        let rounding = SINGLE_MARGIN * <T::Low as Scalar>::EPSILON / 2.0;
        let leaves: Vec<(Held<T>, f64)> = self.leaves.into_iter().zip(norms).collect();
        self.leaves = map_owned(leaves, entries, |(held, norm)| match held {
            Held::Full(leaf) if rounding * norm <= tol * mean.sqrt() => Held::Low(leaf.demoted()),
            held => held,
        });
        self
    }
}

pub(super) fn apply_precond_block<T: Scalar>(
    order: &[usize],
    r: &[T],
    z: &mut [T],
    s: usize,
    n: usize,
    solved: impl FnOnce(&mut Mat<T>) -> Result<(), RslabError>,
) -> Result<(), RslabError> {
    if n != order.len() {
        return Err(RslabError::DimensionMismatch {
            expected: order.len(),
            got: n,
        });
    }
    in_the_order_of(order, r, s, solved, z)
}

pub(super) fn apply_precond_block_converted<S: Scalar, T: Scalar>(
    (order, position): (&[usize], &[usize]),
    (r, z): (&[S], &mut [S]),
    (s, n): (usize, usize),
    scratch: &Scratch<Vec<T>>,
    add: bool,
    (demote, promote): (impl Fn(usize, S) -> T + Sync, impl Fn(usize, T) -> S + Sync),
    apply: impl FnOnce(MatMut<'_, T>) -> Result<(), RslabError>,
) -> Result<(), RslabError> {
    if n != order.len() {
        return Err(RslabError::DimensionMismatch {
            expected: order.len(),
            got: n,
        });
    }
    debug_assert_eq!(position.len(), n);
    for (got, expected) in [(r.len(), n * s), (z.len(), n * s)] {
        if got != expected {
            return Err(RslabError::DimensionMismatch { expected, got });
        }
    }
    scratch.with(|buf| {
        let len = n * s;
        if buf.len() < len {
            buf.resize(len, T::zero());
        }
        let cols = &mut buf[..len];
        gather_columns_into(r, order, cols, demote);
        apply(MatMut::from_col_major(cols, n, s))?;
        gather_columns_indexed(cols, position, z, add, |u, _, entry| promote(u, entry));
        Ok(())
    })
}

pub(super) fn in_the_order_of<T: Scalar>(
    order: &[usize],
    x: &[T],
    s: usize,
    solved: impl FnOnce(&mut Mat<T>) -> Result<(), RslabError>,
    y: &mut [T],
) -> Result<(), RslabError> {
    let n = order.len();
    for (got, expected) in [(x.len(), n * s), (y.len(), n * s)] {
        if got != expected {
            return Err(RslabError::DimensionMismatch { expected, got });
        }
    }
    let mut raw = vec![T::zero(); n * s];
    gather_columns_into(x, order, &mut raw, |_, entry| entry);
    let mut columns = Mat::from_col_major(n, s, raw);
    solved(&mut columns)?;
    scatter_columns_into(columns.col_major(), order, y);
    Ok(())
}

impl<T: Scalar> HMatrix<T> {
    /// Writes `y <- A x` for the `s` columns of `x`, each of the unknowns of
    /// the columns of the matrix, to the `s` columns of `y`, each of the
    /// unknowns of its rows, in the numbering of the caller.
    ///
    /// Fails with [`RslabError::DimensionMismatch`] where `x` or `y` do not
    /// have these lengths.
    pub fn product(&self, x: &[T], y: &mut [T], s: usize) -> Result<(), RslabError> {
        let _s = rsprobe::scope!("hmatrix_apply");
        let from = self.columns.as_deref().unwrap_or(&self.order);
        let (m, n) = (self.order.len(), from.len());
        for (got, expected) in [(x.len(), n * s), (y.len(), m * s)] {
            if got != expected {
                return Err(RslabError::DimensionMismatch { expected, got });
            }
        }
        let moved = |entries: usize| Work::of(entries as f64, COPY_RATE.of::<T>());
        self.scratch.with(|(col_buf, prod_buf)| {
            if col_buf.len() < n * s {
                col_buf.resize(n * s, T::zero());
            }
            if prod_buf.len() < m * s {
                prod_buf.resize(m * s, T::zero());
            }
            let cols = &mut col_buf[..n * s];
            gather_columns_into(x, from, cols, |_, entry| entry);
            let prod = &mut prod_buf[..m * s];
            chunks_mut(prod, m.max(1), moved(m * s), |_, part| part.fill(T::zero()));
            let (places, leaves) = (&self.places, &self.leaves);
            self.schedule.apply_add(
                places,
                leaves,
                T::one(),
                MatRef::from_col_major(cols, n, s),
                MatMut::from_col_major(prod, m, s),
            );
            gather_columns_into(prod, &self.position, y, |_, entry| entry);
        });
        Ok(())
    }

    fn multiplied(&self, x: &[T], y: &mut [T], s: usize) {
        let n = self.order.len();
        assert!(self.product(x, y, s).is_ok(), "{s} columns of {n} entries");
    }
}

impl<T: Scalar> Entries<T> for HMatrix<T> {
    fn entry(&self, i: usize, j: usize) -> T {
        HMatrix::entry(self, i, j)
    }

    fn row(&self, i: usize, cols: &[usize], out: &mut [T]) {
        self.dense(&[i], cols, out);
    }

    fn col(&self, j: usize, rows: &[usize], out: &mut [T]) {
        self.dense(rows, &[j], out);
    }

    fn dense(&self, rows: &[usize], cols: &[usize], out: &mut [T]) {
        assert!(self.dense_block(rows, cols, out).is_ok());
    }
}
