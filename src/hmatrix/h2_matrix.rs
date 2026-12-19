//! H2 matrices with nested orthonormal cluster bases, hybrid dense or factored
//! couplings, and per-block mixed precision.
//!
//! Each far-field block `(t, s)` is represented as `U_t S_{t,s} V_s^T` over
//! nested orthonormal cluster bases `U` and `V` (`U_t^H U_t = I`,
//! `V_s^H V_s = I`), matching [`LowRank`](super::LowRank) (`U V^T`) and
//! complex-symmetric storage (`A = A^T`, where one shared [`ClusterBasis`]
//! serves both rows and columns). Each coupling `S_{t,s}` is stored dense
//! (`k_t x k_s`) or factored (`A B^T`, `(k_t + k_s) * r`), whichever holds
//! fewer scalars, and in either full precision `T` or lower precision
//! `T::Low`. Near-field blocks remain dense leaves (`Held<T>`), preserving
//! mixed-precision rounding across conversion from [`HMatrix`].

use std::any::TypeId;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::dense::mat::Mat;
use crate::error::RslabError;
use crate::numeric::krylov::LinearOperator;
use crate::ordering::inverse;
use crate::parallel::gather_columns;
use crate::scalar::Scalar;
use rspool::{chunks_mut, Work};

use super::access::{
    band_map, held_entry, scan_touched_bands, sort_positions, validate_dense_block, within, At,
};
use super::basis::{BasisBuf, ClusterBasis, H2Options, RawFar};
use super::coupling::{
    cluster_map, compress_far_blocks, coupling_apply_add, coupling_eval_subblock, coupling_mul_vec,
    dot_unconjugated, far_coupling_bytes, group_by_cluster, held_leaf_bytes, lookup_cluster,
    round_far_blocks, round_held_leaves, rounding_threshold, validate_tree_order, CompressedFar,
    FarBlock,
};
use super::matrix::{
    between, fill_blocks, shape, BlockSource, Clusters, HMatrix, Held, Leaf, APPLY_RATE, COPY_RATE,
};
use super::product::{Place, Schedule};
use super::tree::ClusterTree;

static NEXT_H2_INDEX_ID: AtomicU64 = AtomicU64::new(1);

type BasisCache<T> = HashMap<usize, Mat<T>>;

struct CachedSlot {
    key: (u64, usize, usize),
    len: usize,
    words: Vec<u64>,
}

impl CachedSlot {
    const fn empty() -> Self {
        CachedSlot {
            key: (0, 0, 0),
            len: 0,
            words: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.key = (0, 0, 0);
        self.len = 0;
    }

    fn as_slice<T: Scalar>(&self) -> &[T] {
        // SAFETY: `T` is a plain numeric `Scalar` (`Copy`, valid for all bit
        // patterns, alignment <= 8) and `words` was populated by `prepare_mut::<T>`.
        unsafe { std::slice::from_raw_parts(self.words.as_ptr().cast::<T>(), self.len) }
    }

    fn prepare_mut<T: Scalar>(&mut self, len: usize) -> &mut [T] {
        let need = (len * std::mem::size_of::<T>()).div_ceil(std::mem::size_of::<u64>());
        if self.words.len() < need {
            self.words.resize(need, 0);
        }
        // SAFETY: `T` is a plain numeric `Scalar` (`Copy`, valid for all bit
        // patterns, alignment <= 8) and `words` holds at least `len` elements.
        unsafe { std::slice::from_raw_parts_mut(self.words.as_mut_ptr().cast::<T>(), len) }
    }
}

struct EntryCache {
    type_id: TypeId,
    last_row: usize,
    last_col: usize,
    row_coupling: CachedSlot,
    col_coupling: CachedSlot,
    basis_row: CachedSlot,
    basis_col: CachedSlot,
    tmp: CachedSlot,
}

impl EntryCache {
    fn new() -> Self {
        EntryCache {
            type_id: TypeId::of::<()>(),
            last_row: usize::MAX,
            last_col: usize::MAX,
            row_coupling: CachedSlot::empty(),
            col_coupling: CachedSlot::empty(),
            basis_row: CachedSlot::empty(),
            basis_col: CachedSlot::empty(),
            tmp: CachedSlot::empty(),
        }
    }

    fn ensure_type<T: Scalar>(&mut self) {
        let tid = TypeId::of::<T>();
        if self.type_id != tid {
            self.type_id = tid;
            self.last_row = usize::MAX;
            self.last_col = usize::MAX;
            self.row_coupling.clear();
            self.col_coupling.clear();
            self.basis_row.clear();
            self.basis_col.clear();
        }
    }
}

std::thread_local! {
    static ENTRY_CACHE: RefCell<EntryCache> = RefCell::new(EntryCache::new());
}

fn eval_cached_basis_row<T: Scalar>(
    slot: &mut CachedSlot,
    tmp: &mut CachedSlot,
    basis: &ClusterBasis<T>,
    (target, pos, leaf): (usize, usize, usize),
    parents: &[usize],
) -> usize {
    let key = (basis.id(), target, pos);
    if slot.key == key {
        return slot.len;
    }
    let stride = basis.max_rank().max(1);
    let out = slot.prepare_mut::<T>(stride);
    let scratch = tmp.prepare_mut::<T>(stride);
    let len = basis.eval_row(target, pos, leaf, parents, out, scratch);
    slot.key = key;
    slot.len = len;
    len
}

fn eval_basis_submatrix<T: Scalar>(
    basis: &ClusterBasis<T>,
    cluster: usize,
    hits: &[At],
    leaf_of: &[usize],
    parents: &[usize],
    (buf_a, buf_b): (&mut Vec<T>, &mut Vec<T>),
) -> Mat<T> {
    if hits.len() == 1 {
        let rank = basis.rank(cluster);
        let mut out = Mat::zeros(1, rank);
        if rank > 0 {
            let stride = basis.max_rank().max(1);
            buf_a.resize(stride, T::zero());
            buf_b.resize(stride, T::zero());
            let pos = hits[0].0;
            let len = basis.eval_row(
                cluster,
                pos,
                leaf_of[pos],
                parents,
                &mut buf_a[..stride],
                &mut buf_b[..stride],
            );
            for (k, &val) in buf_a[..len].iter().enumerate() {
                out[(0, k)] = val;
            }
        }
        return out;
    }
    basis.eval_rows(cluster, hits)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum BlockRef {
    Near(usize),
    Far(usize),
}

#[derive(Clone, Debug)]
struct H2Index {
    id: u64,
    col_position: Option<Vec<usize>>,
    band_of: Vec<usize>,
    across: Vec<Vec<(usize, usize, BlockRef)>>,
    row_parent: Vec<usize>,
    row_leaf_of: Vec<usize>,
    col_parent: Option<Vec<usize>>,
    col_leaf_of: Option<Vec<usize>>,
}

fn tree_parents_and_leaves(tree: &ClusterTree) -> (Vec<usize>, Vec<usize>) {
    let clusters = tree.clusters();
    let mut parent = vec![0usize; clusters.len()];
    let mut leaf_of = vec![0usize; tree.n()];
    for (c, info) in clusters.iter().enumerate() {
        match info.children {
            Some((c0, c1)) => {
                parent[c0] = c;
                parent[c1] = c;
            }
            None => {
                leaf_of[info.start..info.start + info.len].fill(c);
            }
        }
    }
    (parent, leaf_of)
}

impl H2Index {
    fn new<T: Scalar>(
        row_basis: &ClusterBasis<T>,
        col_basis: Option<&ClusterBasis<T>>,
        near_places: &[Place],
        near_leaves: &[Held<T>],
        far: &[FarBlock<T>],
    ) -> Self {
        let row_tree = row_basis.tree();
        let col_tree = col_basis.map(ClusterBasis::tree);
        let col_ref = col_tree.unwrap_or(row_tree);
        let row_clusters = row_tree.clusters();
        let col_clusters = col_tree.unwrap_or(row_tree).clusters();
        let mut cuts: Vec<usize> = Vec::with_capacity(2 * (near_places.len() + far.len()));
        for (p, l) in near_places.iter().zip(near_leaves) {
            cuts.push(p.row);
            cuts.push(p.row + l.rows());
        }
        for b in far {
            let rc = row_clusters[b.row];
            cuts.push(rc.start);
            cuts.push(rc.start + rc.len);
        }
        let (band_count, band_of) = band_map(cuts);
        let mut across: Vec<Vec<(usize, usize, BlockRef)>> = vec![Vec::new(); band_count];
        for (idx, (p, l)) in near_places.iter().zip(near_leaves).enumerate() {
            let first = band_of[p.row];
            let last = band_of[p.row + l.rows()];
            let col_end = p.col + l.cols();
            for band in &mut across[first..last] {
                band.push((p.col, col_end, BlockRef::Near(idx)));
            }
        }
        for (idx, b) in far.iter().enumerate() {
            let rc = row_clusters[b.row];
            let cc = col_clusters[b.col];
            let first = band_of[rc.start];
            let last = band_of[rc.start + rc.len];
            let col_end = cc.start + cc.len;
            for band in &mut across[first..last] {
                band.push((cc.start, col_end, BlockRef::Far(idx)));
            }
        }
        for band in &mut across {
            band.sort_unstable_by_key(|&(col_start, _, _)| col_start);
        }
        let (row_parent, row_leaf_of) = tree_parents_and_leaves(row_tree);
        let (col_position, col_parent, col_leaf_of) = if col_tree.is_some() {
            let (cp, cl) = tree_parents_and_leaves(col_ref);
            (Some(inverse(col_ref.order())), Some(cp), Some(cl))
        } else {
            (None, None, None)
        };
        H2Index {
            id: NEXT_H2_INDEX_ID.fetch_add(1, Ordering::Relaxed),
            col_position,
            band_of,
            across,
            row_parent,
            row_leaf_of,
            col_parent,
            col_leaf_of,
        }
    }

    fn locate(&self, row: usize, col: usize) -> Option<(usize, BlockRef)> {
        let across = self.across.get(*self.band_of.get(row)?)?;
        let pos = across.partition_point(|&(first, _, _)| first <= col);
        if pos == 0 {
            return None;
        }
        let (first, end, block) = across[pos - 1];
        (col < end).then_some((first, block))
    }
}

pub(super) struct H2UlvParts<T: Scalar> {
    pub(super) row_basis: ClusterBasis<T>,
    pub(super) col_basis: Option<ClusterBasis<T>>,
    pub(super) mirrored: bool,
    pub(super) near_places: Vec<Place>,
    pub(super) near_leaves: Vec<Held<T>>,
    pub(super) far: Vec<FarBlock<T>>,
}

/// A hierarchical H2 matrix with nested orthonormal cluster bases, hybrid
/// dense or factored couplings, and optional per-block lower-precision storage.
///
/// Square H2 matrices implement [`LinearOperator`]. Rectangular matrices
/// between two cluster trees are multiplied with [`product`](Self::product).
#[derive(Clone, Debug)]
pub struct H2Matrix<T: Scalar> {
    row_basis: ClusterBasis<T>,
    col_basis: Option<ClusterBasis<T>>,
    row_position: Vec<usize>,
    mirrored: bool,
    near_places: Vec<Place>,
    near_leaves: Vec<Held<T>>,
    near_schedule: Schedule,
    far: Vec<FarBlock<T>>,
    far_by_row: Vec<Vec<(usize, bool)>>,
    index: OnceLock<H2Index>,
}

impl<T: Scalar> LinearOperator<T> for H2Matrix<T> {
    fn n(&self) -> usize {
        self.row_basis.tree().n()
    }

    fn apply(&self, x: &[T], y: &mut [T]) {
        assert!(self.product(x, y, 1).is_ok());
    }

    fn apply_block(&self, x: &[T], y: &mut [T], s: usize) {
        assert!(self.product(x, y, s).is_ok());
    }
}

impl<T: Scalar> HMatrix<T> {
    /// Converts this hierarchical matrix into an [`H2Matrix`] on `tree`,
    /// consuming the matrix so dense near-field leaves (including rounded
    /// lower-precision blocks) are moved without cloning and unshared low-rank
    /// factors are released once compressed.
    pub fn into_h2(self, tree: &ClusterTree, opts: &H2Options) -> Result<H2Matrix<T>, RslabError> {
        if self.columns.is_some() {
            return Err(RslabError::InvalidInput(
                "a rectangular HMatrix requires into_h2_between with both row and column trees"
                    .to_string(),
            ));
        }
        self.into_h2_between(tree, tree, opts)
    }

    /// Converts this hierarchical matrix between `row_tree` and `col_tree`
    /// into an [`H2Matrix`], consuming `self` and preserving per-block
    /// lower-precision storage on both near-field leaves and far-field
    /// couplings.
    pub fn into_h2_between(
        self,
        row_tree: &ClusterTree,
        col_tree: &ClusterTree,
        opts: &H2Options,
    ) -> Result<H2Matrix<T>, RslabError> {
        validate_tree_order(row_tree, &self.order)?;
        let col_order = self.columns.as_deref().unwrap_or(&self.order);
        validate_tree_order(col_tree, col_order)?;
        let row_map = cluster_map(row_tree);
        let col_map = cluster_map(col_tree);

        let mut near_places = Vec::new();
        let mut near_leaves = Vec::new();
        let mut raw_far: Vec<RawFar<T>> = Vec::new();

        for (place, held) in self.places.into_iter().zip(self.leaves) {
            let low_precision = held.is_low();
            if held.factored() {
                let Leaf::LowRank(lr) = held.full() else {
                    unreachable!();
                };
                let r = lookup_cluster(&row_map, place.row, lr.rows())?;
                let c = lookup_cluster(&col_map, place.col, lr.cols())?;
                raw_far.push(RawFar {
                    row: r,
                    col: c,
                    block: lr,
                    low_precision,
                });
            } else {
                near_places.push(place);
                near_leaves.push(held);
            }
        }

        let CompressedFar {
            row_basis,
            col_basis,
            far,
        } = compress_far_blocks(row_tree, col_tree, self.mirrored, raw_far, opts)?;

        let near_schedule = Schedule::new(row_tree.n(), &near_places, &near_leaves, self.mirrored);
        let far_by_row = group_by_cluster(
            row_tree.clusters().len(),
            far.iter().map(|b| (b.row, b.col)),
            self.mirrored,
        );

        Ok(H2Matrix {
            row_basis,
            col_basis,
            row_position: self.position,
            mirrored: self.mirrored,
            near_places,
            near_leaves,
            near_schedule,
            far,
            far_by_row,
            index: OnceLock::new(),
        })
    }
}

impl<T: Scalar> H2Matrix<T> {
    fn build_streaming(
        trees: (&ClusterTree, &ClusterTree),
        source: &impl BlockSource<T>,
        clusters: &[Clusters],
        mirrored: bool,
        opts: &H2Options,
    ) -> Result<Self, RslabError> {
        let mut far_specs: Vec<Clusters> = Vec::new();
        let mut near_specs: Vec<Clusters> = Vec::new();
        for &spec in clusters {
            if spec.2 {
                far_specs.push(spec);
            } else {
                near_specs.push(spec);
            }
        }

        let far_blocks = fill_blocks(trees, source, &far_specs)?;

        let mut near_places = Vec::with_capacity(near_specs.len());
        let mut near_leaves: Vec<Held<T>> = Vec::with_capacity(near_specs.len());
        let mut raw_far: Vec<RawFar<T>> = Vec::with_capacity(far_specs.len());
        for (spec, block) in far_specs.into_iter().zip(far_blocks) {
            match block {
                Leaf::LowRank(block) => raw_far.push(RawFar {
                    row: spec.0,
                    col: spec.1,
                    block,
                    low_precision: false,
                }),
                dense @ Leaf::Dense(_) => {
                    near_places.push(Place {
                        row: trees.0.clusters()[spec.0].start,
                        col: trees.1.clusters()[spec.1].start,
                    });
                    near_leaves.push(Held::Full(dense));
                }
            }
        }

        let CompressedFar {
            row_basis,
            col_basis,
            far,
        } = compress_far_blocks(trees.0, trees.1, mirrored, raw_far, opts)?;

        let near_blocks = fill_blocks(trees, source, &near_specs)?;
        for (spec, block) in near_specs.into_iter().zip(near_blocks) {
            near_places.push(Place {
                row: trees.0.clusters()[spec.0].start,
                col: trees.1.clusters()[spec.1].start,
            });
            near_leaves.push(Held::Full(block));
        }

        let near_schedule = Schedule::new(trees.0.n(), &near_places, &near_leaves, mirrored);
        let far_by_row = group_by_cluster(
            trees.0.clusters().len(),
            far.iter().map(|b| (b.row, b.col)),
            mirrored,
        );

        Ok(H2Matrix {
            row_basis,
            col_basis,
            row_position: inverse(trees.0.order()),
            mirrored,
            near_places,
            near_leaves,
            near_schedule,
            far,
            far_by_row,
            index: OnceLock::new(),
        })
    }

    /// Compresses a borrowed square or symmetric [`HMatrix`] on `tree` into an
    /// [`H2Matrix`].
    pub fn from_hmatrix(
        tree: &ClusterTree,
        matrix: &HMatrix<T>,
        opts: &H2Options,
    ) -> Result<Self, RslabError> {
        matrix.clone().into_h2(tree, opts)
    }

    /// Compresses a borrowed [`HMatrix`] between `rows` and `cols` into an
    /// [`H2Matrix`].
    pub fn from_hmatrix_between(
        rows: &ClusterTree,
        cols: &ClusterTree,
        matrix: &HMatrix<T>,
        opts: &H2Options,
    ) -> Result<Self, RslabError> {
        matrix.clone().into_h2_between(rows, cols, opts)
    }

    /// Builds an [`H2Matrix`] directly from a [`BlockSource`] on `tree`,
    /// compressing and releasing far-field factors before materializing
    /// near-field dense blocks.
    pub fn build(
        tree: &ClusterTree,
        source: &impl BlockSource<T>,
        opts: &H2Options,
    ) -> Result<Self, RslabError> {
        let (mut nodes, mut places) = (Vec::new(), Vec::new());
        let admissible = |rows: usize, cols: usize| source.admissible(rows, cols);
        shape(tree, &admissible, (0, 0), &mut nodes, &mut places);
        Self::build_streaming((tree, tree), source, &places, false, opts)
    }

    /// Builds a symmetric (`A = A^T`) [`H2Matrix`] with one shared
    /// [`ClusterBasis`] directly from a [`BlockSource`] on `tree`, compressing
    /// and releasing far-field factors before materializing near-field dense
    /// blocks.
    pub fn build_symmetric(
        tree: &ClusterTree,
        source: &impl BlockSource<T>,
        opts: &H2Options,
    ) -> Result<Self, RslabError> {
        let mut places = Vec::new();
        let admissible = |rows: usize, cols: usize| source.admissible(rows, cols);
        between((tree, tree), &admissible, (0, 0), true, &mut places);
        Self::build_streaming((tree, tree), source, &places, true, opts)
    }

    /// Builds a rectangular [`H2Matrix`] between `rows` and `cols` directly
    /// from a [`BlockSource`].
    pub fn build_between(
        rows: &ClusterTree,
        cols: &ClusterTree,
        source: &impl BlockSource<T>,
        opts: &H2Options,
    ) -> Result<Self, RslabError> {
        let mut places = Vec::new();
        let admissible = |r: usize, c: usize| source.admissible(r, c);
        between((rows, cols), &admissible, (0, 0), false, &mut places);
        Self::build_streaming((rows, cols), source, &places, false, opts)
    }

    /// Rounds weak near-field leaves and far-field couplings to `T::Low` when
    /// their rounding error lies within `tol` times the root-mean-square block
    /// norm, matching [`HMatrix::rounded`].
    pub fn rounded(mut self, tol: f64) -> Self {
        let Some(threshold) = rounding_threshold(&self.near_leaves, &self.far, tol) else {
            return self;
        };
        self.near_leaves = round_held_leaves(self.near_leaves, threshold);
        self.far = round_far_blocks(self.far, threshold);
        self.index = OnceLock::new();
        self
    }

    /// The nested cluster basis for rows.
    pub fn row_basis(&self) -> &ClusterBasis<T> {
        &self.row_basis
    }

    /// The nested cluster basis for columns (identical to [`row_basis`](Self::row_basis)
    /// when the matrix is stored symmetrically).
    pub fn col_basis(&self) -> &ClusterBasis<T> {
        self.col_basis.as_ref().unwrap_or(&self.row_basis)
    }

    /// Whether the matrix uses symmetric (`A = A^T`) storage with a shared
    /// cluster basis.
    pub fn is_symmetric(&self) -> bool {
        self.mirrored
    }

    pub(super) fn near_blocks(&self) -> (&[Place], &[Held<T>]) {
        (&self.near_places, &self.near_leaves)
    }

    pub(super) fn far_blocks(&self) -> &[FarBlock<T>] {
        &self.far
    }

    pub(super) fn has_distinct_col_basis(&self) -> bool {
        self.col_basis.is_some()
    }

    pub(super) fn into_ulv_parts(self) -> H2UlvParts<T> {
        H2UlvParts {
            row_basis: self.row_basis,
            col_basis: self.col_basis,
            mirrored: self.mirrored,
            near_places: self.near_places,
            near_leaves: self.near_leaves,
            far: self.far,
        }
    }

    /// Number of near-field dense leaf blocks.
    pub fn near_count(&self) -> usize {
        self.near_leaves.len()
    }

    /// Number of far-field coupling blocks.
    pub fn far_count(&self) -> usize {
        self.far.len()
    }

    /// Number of far-field couplings stored as dense `k_t x k_s` matrices.
    pub fn dense_coupling_count(&self) -> usize {
        self.far.iter().filter(|b| !b.coupling.factored()).count()
    }

    /// Number of far-field couplings stored as factored low-rank pairs.
    pub fn factored_coupling_count(&self) -> usize {
        self.far.iter().filter(|b| b.coupling.factored()).count()
    }

    /// Total scalars stored across cluster bases, transfer matrices, hybrid
    /// couplings, and near-field dense leaves.
    pub fn stored(&self) -> usize {
        let basis =
            self.row_basis.stored() + self.col_basis.as_ref().map_or(0, ClusterBasis::stored);
        let near: usize = self.near_leaves.iter().map(Held::stored).sum();
        let far: usize = self.far.iter().map(|b| b.coupling.stored()).sum();
        basis + near + far
    }

    /// Bytes occupied by all leaf bases and transfer matrices.
    pub fn basis_bytes(&self) -> usize {
        self.row_basis.bytes() + self.col_basis.as_ref().map_or(0, ClusterBasis::bytes)
    }

    /// Bytes occupied by all near-field dense leaves, counting each block in
    /// its stored precision.
    pub fn near_bytes(&self) -> usize {
        held_leaf_bytes(&self.near_leaves)
    }

    /// Bytes occupied by all hybrid far-field couplings, counting each
    /// coupling in its stored precision.
    pub fn far_bytes(&self) -> usize {
        far_coupling_bytes(&self.far)
    }

    /// Total bytes occupied by every stored scalar (bases, transfers,
    /// couplings, and near-field dense leaves).
    pub fn bytes(&self) -> usize {
        self.basis_bytes() + self.near_bytes() + self.far_bytes()
    }

    /// Bytes that [`product`](Self::product) allocates transiently for `s`
    /// right-hand sides beside the matrix. This total covers the reordered
    /// input and output panels, the flat row and column cluster-basis
    /// coefficient buffers, and any near-field schedule projections.
    pub fn product_bytes(&self, s: usize) -> usize {
        let m = self.row_basis.tree().n();
        let n = self.col_basis().tree().n();
        let scalars = m
            + n
            + self.row_basis.total_rank()
            + self.col_basis().total_rank()
            + self.near_schedule.ahead();
        scalars * s * std::mem::size_of::<T>()
    }

    fn index(&self) -> &H2Index {
        self.index.get_or_init(|| {
            H2Index::new(
                &self.row_basis,
                self.col_basis.as_ref(),
                &self.near_places,
                &self.near_leaves,
                &self.far,
            )
        })
    }

    /// The entry `(i, j)` in caller unknown numbering. Near-field entries are
    /// read directly without heap allocation; far-field entries are evaluated
    /// through the nested cluster bases and coupling matrix.
    ///
    /// Panics if `i` or `j` is out of bounds.
    pub fn entry(&self, i: usize, j: usize) -> T {
        let idx = self.index();
        let mut row = self.row_position[i];
        let mut col = idx.col_position.as_deref().unwrap_or(&self.row_position)[j];
        let (first_col, block) = match idx.locate(row, col) {
            Some(found) => found,
            None if self.mirrored => {
                std::mem::swap(&mut row, &mut col);
                match idx.locate(row, col) {
                    Some(found) => found,
                    None => return T::zero(),
                }
            }
            None => return T::zero(),
        };
        match block {
            BlockRef::Near(near_idx) => {
                let place = self.near_places[near_idx];
                held_entry(
                    &self.near_leaves[near_idx],
                    row - place.row,
                    col - first_col,
                )
            }
            BlockRef::Far(far_idx) => {
                let far = &self.far[far_idx];
                let col_basis = self.col_basis();
                let col_parent = idx.col_parent.as_deref().unwrap_or(&idx.row_parent);
                let col_leaf = idx.col_leaf_of.as_deref().unwrap_or(&idx.row_leaf_of);
                ENTRY_CACHE.with(|cell| {
                    let mut guard = cell.borrow_mut();
                    let cache = &mut *guard;
                    cache.ensure_type::<T>();
                    let row_key = (idx.id, far_idx, row);
                    let col_key = (idx.id, far_idx, col);
                    let row_hit = cache.row_coupling.key == row_key;
                    let col_hit = !row_hit && cache.col_coupling.key == col_key;
                    let ku = if row_hit {
                        0
                    } else {
                        eval_cached_basis_row(
                            &mut cache.basis_row,
                            &mut cache.tmp,
                            &self.row_basis,
                            (far.row, row, idx.row_leaf_of[row]),
                            &idx.row_parent,
                        )
                    };
                    let kv = if col_hit {
                        0
                    } else {
                        eval_cached_basis_row(
                            &mut cache.basis_col,
                            &mut cache.tmp,
                            col_basis,
                            (far.col, col, col_leaf[col]),
                            col_parent,
                        )
                    };
                    let prefer_col =
                        col_hit || (!row_hit && col == cache.last_col && row != cache.last_row);
                    cache.last_row = row;
                    cache.last_col = col;
                    if prefer_col {
                        if !col_hit {
                            let v = cache.basis_col.as_slice::<T>();
                            let out = cache.col_coupling.prepare_mut::<T>(ku);
                            coupling_mul_vec(&far.coupling, &v[..kv], out, false);
                            cache.col_coupling.key = col_key;
                            cache.col_coupling.len = ku;
                        }
                        let u = cache.basis_row.as_slice::<T>();
                        let w = cache.col_coupling.as_slice::<T>();
                        dot_unconjugated(&u[..ku], &w[..ku])
                    } else {
                        if !row_hit {
                            let u = cache.basis_row.as_slice::<T>();
                            let out = cache.row_coupling.prepare_mut::<T>(kv);
                            coupling_mul_vec(&far.coupling, &u[..ku], out, true);
                            cache.row_coupling.key = row_key;
                            cache.row_coupling.len = kv;
                        }
                        let w = cache.row_coupling.as_slice::<T>();
                        let v = cache.basis_col.as_slice::<T>();
                        dot_unconjugated(&w[..kv], &v[..kv])
                    }
                })
            }
        }
    }

    fn write_block_pass(
        &self,
        (blocks, transposed): (&[BlockRef], bool),
        (down_sorted, across_sorted): (&[At], &[At]),
        caches: (&mut BasisCache<T>, &mut BasisCache<T>),
        scratch: &mut (Vec<T>, Vec<T>, Vec<T>),
        (m, out): (usize, &mut [T]),
    ) {
        let idx = self.index();
        let row_clusters = self.row_basis.tree().clusters();
        let col_basis = self.col_basis();
        let col_clusters = col_basis.tree().clusters();
        let col_parent = idx.col_parent.as_deref().unwrap_or(&idx.row_parent);
        let col_leaf = idx.col_leaf_of.as_deref().unwrap_or(&idx.row_leaf_of);
        let (down_cache, across_cache) = caches;

        for &block in blocks {
            match block {
                BlockRef::Near(near_idx) => {
                    let place = self.near_places[near_idx];
                    if transposed && place.row == place.col {
                        continue;
                    }
                    let held = &self.near_leaves[near_idx];
                    let r_hits = within(down_sorted, place.row, held.rows());
                    let c_hits = within(across_sorted, place.col, held.cols());
                    if r_hits.is_empty() || c_hits.is_empty() {
                        continue;
                    }
                    for &(c_pos, c_idx) in c_hits {
                        let lc = c_pos - place.col;
                        for &(r_pos, r_idx) in r_hits {
                            let val = held_entry(held, r_pos - place.row, lc);
                            if transposed {
                                out[r_idx * m + c_idx] = val;
                            } else {
                                out[c_idx * m + r_idx] = val;
                            }
                        }
                    }
                }
                BlockRef::Far(far_idx) => {
                    let far = &self.far[far_idx];
                    if transposed && far.row == far.col {
                        continue;
                    }
                    let rc = row_clusters[far.row];
                    let cc = col_clusters[far.col];
                    let r_hits = within(down_sorted, rc.start, rc.len);
                    let c_hits = within(across_sorted, cc.start, cc.len);
                    if r_hits.is_empty() || c_hits.is_empty() {
                        continue;
                    }
                    let u_sub = down_cache.entry(far.row).or_insert_with(|| {
                        eval_basis_submatrix(
                            &self.row_basis,
                            far.row,
                            r_hits,
                            &idx.row_leaf_of,
                            &idx.row_parent,
                            (&mut scratch.0, &mut scratch.1),
                        )
                    });
                    let v_sub = across_cache.entry(far.col).or_insert_with(|| {
                        eval_basis_submatrix(
                            col_basis,
                            far.col,
                            c_hits,
                            col_leaf,
                            col_parent,
                            (&mut scratch.0, &mut scratch.1),
                        )
                    });
                    let part = coupling_eval_subblock(
                        &far.coupling,
                        u_sub.as_ref(),
                        v_sub.as_ref(),
                        &mut scratch.2,
                    );
                    for (j, &(_, c_idx)) in c_hits.iter().enumerate() {
                        for (i, &(_, r_idx)) in r_hits.iter().enumerate() {
                            if transposed {
                                out[r_idx * m + c_idx] = part[(i, j)];
                            } else {
                                out[c_idx * m + r_idx] = part[(i, j)];
                            }
                        }
                    }
                }
            }
        }
    }

    /// Writes the dense submatrix of unknowns `rows x cols` into `out` in
    /// column-major order, matching [`HMatrix::dense_block`]. Each touched
    /// cluster's basis rows are evaluated once and multiplied through the
    /// couplings with dense matrix products.
    ///
    /// Fails with [`RslabError::DimensionMismatch`] when `out` does not hold
    /// `rows.len() * cols.len()` entries, and with [`RslabError::InvalidInput`]
    /// when a row or column lies outside the matrix bounds.
    pub fn dense_block(
        &self,
        rows: &[usize],
        cols: &[usize],
        out: &mut [T],
    ) -> Result<(), RslabError> {
        let m = rows.len();
        let dims = (self.row_basis.tree().n(), self.col_basis().tree().n());
        validate_dense_block(rows, cols, dims, out.len())?;
        out.fill(T::zero());
        if m == 0 || cols.is_empty() {
            return Ok(());
        }
        let idx = self.index();
        let row_sorted = sort_positions(&self.row_position, rows);
        let col_pos = idx.col_position.as_deref().unwrap_or(&self.row_position);
        let col_sorted = sort_positions(col_pos, cols);
        let direct = scan_touched_bands(&idx.band_of, &idx.across, &row_sorted, &col_sorted);
        let mut row_cache: HashMap<usize, Mat<T>> = HashMap::new();
        let mut col_cache: HashMap<usize, Mat<T>> = HashMap::new();
        let mut scratch = (Vec::new(), Vec::new(), Vec::new());
        self.write_block_pass(
            (&direct, false),
            (&row_sorted, &col_sorted),
            (&mut row_cache, &mut col_cache),
            &mut scratch,
            (m, out),
        );
        if self.mirrored {
            let mirrored = scan_touched_bands(&idx.band_of, &idx.across, &col_sorted, &row_sorted);
            self.write_block_pass(
                (&mirrored, true),
                (&col_sorted, &row_sorted),
                (&mut col_cache, &mut row_cache),
                &mut scratch,
                (m, out),
            );
        }
        Ok(())
    }

    /// The diagonal of a square H2 matrix in caller unknown numbering.
    pub fn diagonal(&self) -> Vec<T> {
        (0..self.row_basis.tree().n())
            .map(|i| self.entry(i, i))
            .collect()
    }

    /// Demotes the H2 matrix to the lower-precision scalar type `T::Low`.
    pub fn demoted(&self) -> H2Matrix<T::Low> {
        let near_leaves: Vec<Held<T::Low>> = self
            .near_leaves
            .iter()
            .map(|held| Held::Full(held.low()))
            .collect();
        let far: Vec<FarBlock<T::Low>> = self.far.iter().map(FarBlock::demoted).collect();
        H2Matrix {
            row_basis: self.row_basis.demoted(),
            col_basis: self.col_basis.as_ref().map(ClusterBasis::demoted),
            row_position: self.row_position.clone(),
            mirrored: self.mirrored,
            near_places: self.near_places.clone(),
            near_leaves,
            near_schedule: self.near_schedule.clone(),
            far,
            far_by_row: self.far_by_row.clone(),
            index: OnceLock::new(),
        }
    }

    /// Computes `y <- A x` for `s` column vectors (`n_cols x s` into
    /// `n_rows x s`, column-major in the numbering of the caller) using the
    /// three-phase H2 product (bottom-up forward transform, parallel
    /// deterministic coupling multiply, top-down backward transform) plus the
    /// near-field dense schedule.
    pub fn product(&self, x: &[T], y: &mut [T], s: usize) -> Result<(), RslabError> {
        let row_order = self.row_basis.tree().order();
        let col_order = self.col_basis().tree().order();
        let (m, n) = (row_order.len(), col_order.len());
        for (got, expected) in [(x.len(), n * s), (y.len(), m * s)] {
            if got != expected {
                return Err(RslabError::DimensionMismatch { expected, got });
            }
        }
        if s == 0 || m == 0 || n == 0 {
            y.fill(T::zero());
            return Ok(());
        }

        let x_ordered = Mat::from_col_major(n, s, gather_columns(x, col_order, |_, entry| entry));
        let x_hat = self.col_basis().forward(x_ordered.as_ref());
        let mut y_hat = BasisBuf::zeros(&self.row_basis, s);
        let coupling_flops: f64 = self
            .far
            .iter()
            .map(|b| {
                let factor = if self.mirrored && b.row != b.col {
                    2
                } else {
                    1
                };
                (b.coupling.stored() * s * factor) as f64
            })
            .sum();
        let work = Work::of(coupling_flops, APPLY_RATE.of::<T>());
        {
            let mut y_slots = y_hat.split_all();
            chunks_mut(&mut y_slots, 1, work, |first, part| {
                let mut scratch = (Vec::new(), Vec::new());
                for (offset, dst) in part.iter_mut().enumerate() {
                    let row_cluster = first + offset;
                    if dst.rows() == 0 {
                        continue;
                    }
                    for &(far_idx, transposed) in &self.far_by_row[row_cluster] {
                        let block = &self.far[far_idx];
                        let src_cluster = if transposed { block.row } else { block.col };
                        coupling_apply_add(
                            &block.coupling,
                            transposed,
                            T::one(),
                            x_hat.slot(src_cluster),
                            dst.rb_mut(),
                            &mut scratch,
                        );
                    }
                }
            });
        }

        let mut y_ordered = Mat::zeros(m, s);
        self.row_basis.backward_add(&mut y_hat, y_ordered.as_mut());
        self.near_schedule.apply_add(
            &self.near_places,
            &self.near_leaves,
            T::one(),
            x_ordered.as_ref(),
            y_ordered.as_mut(),
        );

        let moved = Work::of((m * s) as f64, COPY_RATE.of::<T>());
        let (product, position) = (y_ordered.col_major(), &self.row_position);
        chunks_mut(y, 1, moved, |first, part| {
            for (at, entry) in (first..).zip(part) {
                *entry = product[at - at % m + position[at % m]];
            }
        });
        Ok(())
    }
}
