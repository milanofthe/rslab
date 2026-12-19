//! H2 matrices and compressed H-LU preconditioners with nested orthonormal
//! cluster bases and hybrid dense or factored couplings.
//!
//! Each far-field block `(t, s)` is represented as `U_t S_{t,s} V_s^T` over
//! nested orthonormal cluster bases `U` and `V` (`U_t^H U_t = I`,
//! `V_s^H V_s = I`), matching [`LowRank`] (`U V^T`) and complex-symmetric
//! storage (`A = A^T`, where one shared [`ClusterBasis`] serves both rows and
//! columns). Each coupling `S_{t,s}` is stored dense (`k_t x k_s`) or factored
//! (`A B^T`, `(k_t + k_s) * r`), whichever holds fewer scalars. Near-field
//! blocks remain dense leaves.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use crate::constants::{COUPLING_SCHEDULE_MIN_SCALARS, SWEEP_GROUP_COLS, SWEEP_GROUP_SCALARS};
use crate::dense::lu::Lu;
use crate::dense::mat::{gemm, Mat, MatMut, MatRef};
use crate::error::RslabError;
use crate::numeric::krylov::{LinearOperator, Preconditioner};
use crate::parallel::gather_columns;
use crate::scalar::Scalar;
use rspool::{chunks_mut, map, map_owned, Work};

use super::basis::{interaction_sample, ClusterBasis, H2Options};
use super::low_rank::LowRank;
use super::lu::{collect_leaves, HLu};
use super::matrix::{
    apply_precond_block, BlockSource, HMatrix, Kind, Leaf, Node, APPLY_RATE, COPY_RATE,
};
use super::product::{Place, Schedule};
use super::tree::ClusterTree;

#[derive(Clone, Debug)]
enum Coupling<T> {
    Dense(Mat<T>),
    Factored(LowRank<T>),
}

impl<T: Scalar> Coupling<T> {
    fn from_projected(u_hat: Mat<T>, v_hat: Mat<T>) -> Self {
        let (kt, ks, r) = (u_hat.rows(), v_hat.rows(), u_hat.cols());
        if kt == 0 || ks == 0 || r == 0 {
            return Coupling::Dense(Mat::zeros(kt, ks));
        }
        if r.saturating_mul(kt + ks) < kt.saturating_mul(ks) {
            Coupling::Factored(LowRank::from_mats(u_hat, v_hat))
        } else {
            let mut s = Mat::zeros(kt, ks);
            gemm(
                s.as_mut(),
                false,
                u_hat.as_ref(),
                v_hat.as_ref().t(),
                T::one(),
            );
            Coupling::Dense(s)
        }
    }

    fn stored(&self) -> usize {
        match self {
            Coupling::Dense(s) => s.rows() * s.cols(),
            Coupling::Factored(lr) => lr.rank() * (lr.rows() + lr.cols()),
        }
    }

    fn is_dense(&self) -> bool {
        matches!(self, Coupling::Dense(_))
    }

    fn apply_add(
        &self,
        transposed: bool,
        alpha: T,
        x: MatRef<'_, T>,
        y: MatMut<'_, T>,
        scratch: &mut Vec<T>,
    ) {
        if x.rows() == 0 || x.cols() == 0 || y.rows() == 0 {
            return;
        }
        match self {
            Coupling::Dense(s) if transposed => gemm(y, true, s.as_ref().t(), x, alpha),
            Coupling::Dense(s) => gemm(y, true, s.as_ref(), x, alpha),
            Coupling::Factored(lr) => {
                let rank = lr.rank();
                if rank == 0 {
                    return;
                }
                let (u, v) = lr.factors();
                let (left, right) = if transposed { (v, u) } else { (u, v) };
                let cols = x.cols();
                let need = rank * cols;
                scratch.clear();
                scratch.resize(need, T::zero());
                let mut inner = MatMut::from_col_major(&mut scratch[..need], rank, cols);
                gemm(inner.rb_mut(), false, right.t(), x, T::one());
                gemm(y, true, left, inner.rb(), alpha);
            }
        }
    }

    fn demoted(&self) -> Coupling<T::Low> {
        match self {
            Coupling::Dense(s) => Coupling::Dense(s.demoted()),
            Coupling::Factored(lr) => Coupling::Factored(lr.demoted()),
        }
    }
}

#[derive(Clone, Debug)]
struct FarBlock<T> {
    row: usize,
    col: usize,
    coupling: Coupling<T>,
}

impl<T: Scalar> FarBlock<T> {
    fn demoted(&self) -> FarBlock<T::Low> {
        FarBlock {
            row: self.row,
            col: self.col,
            coupling: self.coupling.demoted(),
        }
    }
}

fn cluster_map(tree: &ClusterTree) -> HashMap<(usize, usize), usize> {
    tree.clusters()
        .iter()
        .enumerate()
        .map(|(id, c)| ((c.start, c.len), id))
        .collect()
}

fn validate_tree_order(tree: &ClusterTree, order: &[usize]) -> Result<(), RslabError> {
    if tree.order() != order {
        return Err(RslabError::InvalidInput(
            "the cluster tree order does not match the matrix order".to_string(),
        ));
    }
    Ok(())
}

fn lookup_cluster(
    map: &HashMap<(usize, usize), usize>,
    start: usize,
    len: usize,
) -> Result<usize, RslabError> {
    map.get(&(start, len)).copied().ok_or_else(|| {
        RslabError::InvalidInput(format!(
            "block span ({start}, {len}) does not match any cluster of the tree"
        ))
    })
}

fn leaf_bytes<T: Scalar>(leaves: &[Leaf<T>]) -> usize {
    leaves.iter().map(Leaf::stored).sum::<usize>() * std::mem::size_of::<T>()
}

fn far_coupling_bytes<T: Scalar>(far: &[FarBlock<T>]) -> usize {
    far.iter().map(|b| b.coupling.stored()).sum::<usize>() * std::mem::size_of::<T>()
}

fn build_side_basis<T: Scalar>(
    tree: &ClusterTree,
    raw: &[(usize, usize, LowRank<T>)],
    column_side: bool,
    opts: &H2Options,
    work: Work<'_>,
) -> Result<ClusterBasis<T>, RslabError> {
    let generated: Vec<Option<Mat<T>>> = map(raw.len(), work, |idx| {
        let (u, v) = raw[idx].2.factors();
        if column_side {
            interaction_sample(v, u, opts.weight)
        } else {
            interaction_sample(u, v, opts.weight)
        }
    });
    let mut samples: Vec<Vec<Mat<T>>> = (0..tree.clusters().len()).map(|_| Vec::new()).collect();
    for ((r, c, _), sample) in raw.iter().zip(generated) {
        if let Some(m) = sample {
            let target = if column_side { *c } else { *r };
            samples[target].push(m);
        }
    }
    ClusterBasis::build(tree.clone(), &samples, opts.basis_bound)
}

struct CompressedFar<T: Scalar> {
    row_basis: ClusterBasis<T>,
    col_basis: Option<ClusterBasis<T>>,
    far: Vec<FarBlock<T>>,
}

fn compress_far_blocks<T: Scalar>(
    row_tree: &ClusterTree,
    col_tree: &ClusterTree,
    mirrored: bool,
    raw: Vec<(usize, usize, LowRank<T>)>,
    opts: &H2Options,
) -> Result<CompressedFar<T>, RslabError> {
    let total_scalars: usize = raw
        .iter()
        .map(|(_, _, lr)| lr.rank() * (lr.rows() + lr.cols()))
        .sum();
    let sample_work = Work::of(total_scalars as f64, APPLY_RATE.of::<T>());

    let (row_basis, col_basis) = if mirrored {
        let pairs = map(raw.len(), sample_work, |idx| {
            let (r, c, lr) = &raw[idx];
            let (u, v) = lr.factors();
            let left = interaction_sample(u, v, opts.weight);
            let right = (*r != *c)
                .then(|| interaction_sample(v, u, opts.weight))
                .flatten();
            [left, right]
        });
        let mut samples: Vec<Vec<Mat<T>>> =
            (0..row_tree.clusters().len()).map(|_| Vec::new()).collect();
        for ((r, c, _), [left, right]) in raw.iter().zip(pairs) {
            if let Some(m) = left {
                samples[*r].push(m);
            }
            if let Some(m) = right {
                samples[*c].push(m);
            }
        }
        let basis = ClusterBasis::build(row_tree.clone(), &samples, opts.basis_bound)?;
        (basis, None)
    } else {
        let row_basis = build_side_basis(row_tree, &raw, false, opts, sample_work)?;
        let col_basis = build_side_basis(col_tree, &raw, true, opts, sample_work)?;
        (row_basis, Some(col_basis))
    };

    let col_ref = col_basis.as_ref().unwrap_or(&row_basis);
    let far: Vec<FarBlock<T>> = map_owned(raw, sample_work, |(row, col, lr)| {
        let (u, v) = lr.factors();
        let u_hat = row_basis.project(row, u);
        let v_hat = col_ref.project(col, v);
        drop(lr);
        FarBlock {
            row,
            col,
            coupling: Coupling::from_projected(u_hat, v_hat),
        }
    });

    Ok(CompressedFar {
        row_basis,
        col_basis,
        far,
    })
}

/// A hierarchical H2 matrix with nested orthonormal cluster bases and hybrid
/// dense or factored couplings.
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
    near_leaves: Vec<Leaf<T>>,
    near_schedule: Schedule,
    far: Vec<FarBlock<T>>,
    far_by_row: Vec<Vec<(usize, bool)>>,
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
    /// consuming the matrix so dense leaves are moved without cloning and
    /// unshared low-rank factors are released once compressed.
    pub fn into_h2(self, tree: &ClusterTree, opts: &H2Options) -> Result<H2Matrix<T>, RslabError> {
        if self.columns.is_some() {
            return Err(RslabError::InvalidInput(
                "a rectangular HMatrix requires into_h2_between with both row and column trees"
                    .to_string(),
            ));
        }
        self.into_h2_between(tree, tree, opts)
    }

    /// Converts a rectangular (or square) hierarchical matrix between `rows`
    /// and `cols` into an [`H2Matrix`], consuming the matrix.
    pub fn into_h2_between(
        self,
        rows: &ClusterTree,
        cols: &ClusterTree,
        opts: &H2Options,
    ) -> Result<H2Matrix<T>, RslabError> {
        validate_tree_order(rows, &self.order)?;
        let col_order = self.columns.as_deref().unwrap_or(&self.order);
        validate_tree_order(cols, col_order)?;
        if self.mirrored && rows.clusters() != cols.clusters() {
            return Err(RslabError::InvalidInput(
                "a symmetric HMatrix requires identical row and column cluster trees".to_string(),
            ));
        }
        let row_map = cluster_map(rows);
        let col_map = cluster_map(cols);
        let mut near_places = Vec::new();
        let mut near_leaves = Vec::new();
        let mut raw_far = Vec::new();

        for (place, held) in self.places.into_iter().zip(self.leaves) {
            let leaf = held.full();
            match leaf {
                Leaf::Dense(entries) => {
                    near_places.push(place);
                    near_leaves.push(Leaf::Dense(entries));
                }
                Leaf::LowRank(lr) => {
                    let r = lookup_cluster(&row_map, place.row, lr.rows())?;
                    let c = lookup_cluster(&col_map, place.col, lr.cols())?;
                    raw_far.push((r, c, lr));
                }
            }
        }

        let CompressedFar {
            row_basis,
            col_basis,
            far,
        } = compress_far_blocks(rows, cols, self.mirrored, raw_far, opts)?;
        let near_schedule = Schedule::new(rows.n(), &near_places, &near_leaves, self.mirrored);
        let mut far_by_row: Vec<Vec<(usize, bool)>> =
            (0..rows.clusters().len()).map(|_| Vec::new()).collect();
        for (idx, block) in far.iter().enumerate() {
            far_by_row[block.row].push((idx, false));
            if self.mirrored && block.row != block.col {
                far_by_row[block.col].push((idx, true));
            }
        }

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
        })
    }
}

impl<T: Scalar> H2Matrix<T> {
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

    /// Builds an [`H2Matrix`] directly from a [`BlockSource`] on `tree`.
    pub fn build(
        tree: &ClusterTree,
        source: &impl BlockSource<T>,
        opts: &H2Options,
    ) -> Result<Self, RslabError> {
        HMatrix::build(tree, source)?.into_h2(tree, opts)
    }

    /// Builds a symmetric (`A = A^T`) [`H2Matrix`] with one shared
    /// [`ClusterBasis`] from a [`BlockSource`] on `tree`.
    pub fn build_symmetric(
        tree: &ClusterTree,
        source: &impl BlockSource<T>,
        opts: &H2Options,
    ) -> Result<Self, RslabError> {
        HMatrix::build_symmetric(tree, source)?.into_h2(tree, opts)
    }

    /// Builds a rectangular [`H2Matrix`] between `rows` and `cols` from a
    /// [`BlockSource`].
    pub fn build_between(
        rows: &ClusterTree,
        cols: &ClusterTree,
        source: &impl BlockSource<T>,
        opts: &H2Options,
    ) -> Result<Self, RslabError> {
        HMatrix::build_between(rows, cols, source)?.into_h2_between(rows, cols, opts)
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
        self.far.iter().filter(|b| b.coupling.is_dense()).count()
    }

    /// Number of far-field couplings stored as factored low-rank pairs.
    pub fn factored_coupling_count(&self) -> usize {
        self.far.iter().filter(|b| !b.coupling.is_dense()).count()
    }

    /// Total scalars stored across cluster bases, transfer matrices, hybrid
    /// couplings, and near-field dense leaves.
    pub fn stored(&self) -> usize {
        let basis =
            self.row_basis.stored() + self.col_basis.as_ref().map_or(0, ClusterBasis::stored);
        let near: usize = self.near_leaves.iter().map(Leaf::stored).sum();
        let far: usize = self.far.iter().map(|b| b.coupling.stored()).sum();
        basis + near + far
    }

    /// Bytes occupied by all leaf bases and transfer matrices.
    pub fn basis_bytes(&self) -> usize {
        self.row_basis.bytes() + self.col_basis.as_ref().map_or(0, ClusterBasis::bytes)
    }

    /// Bytes occupied by all near-field dense leaves.
    pub fn near_bytes(&self) -> usize {
        leaf_bytes(&self.near_leaves)
    }

    /// Bytes occupied by all hybrid far-field couplings.
    pub fn far_bytes(&self) -> usize {
        far_coupling_bytes(&self.far)
    }

    /// Total bytes occupied by every stored scalar (bases, transfers,
    /// couplings, and near-field dense leaves).
    pub fn bytes(&self) -> usize {
        self.basis_bytes() + self.near_bytes() + self.far_bytes()
    }

    /// Demotes the H2 matrix to the lower-precision scalar type `T::Low`.
    pub fn demoted(&self) -> H2Matrix<T::Low> {
        let near_leaves: Vec<Leaf<T::Low>> = self
            .near_leaves
            .iter()
            .map(|leaf| match leaf {
                Leaf::Dense(entries) => Leaf::Dense(entries.demoted()),
                Leaf::LowRank(lr) => Leaf::LowRank(lr.demoted()),
            })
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
        let n_row_clusters = self.row_basis.tree().clusters().len();
        let mut y_hat: Vec<Mat<T>> = (0..n_row_clusters)
            .map(|c| Mat::zeros(self.row_basis.rank(c), s))
            .collect();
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
        chunks_mut(&mut y_hat, 1, work, |first, part| {
            let mut scratch: Vec<T> = Vec::new();
            for (offset, dst) in part.iter_mut().enumerate() {
                let row_cluster = first + offset;
                if dst.rows() == 0 {
                    continue;
                }
                for &(far_idx, transposed) in &self.far_by_row[row_cluster] {
                    let block = &self.far[far_idx];
                    let src_cluster = if transposed { block.row } else { block.col };
                    block.coupling.apply_add(
                        transposed,
                        T::one(),
                        x_hat[src_cluster].as_ref(),
                        dst.as_mut(),
                        &mut scratch,
                    );
                }
            }
        });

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

struct OffDiagBlock {
    near_indices: Vec<usize>,
    near_schedule: Option<Box<Schedule>>,
    near_stored: usize,
    far_by_row: Vec<(usize, Vec<usize>)>,
    far_stored: usize,
}

/// An H-LU factorization whose off-diagonal low-rank blocks are compressed
/// onto nested orthonormal cluster bases with hybrid dense or factored
/// couplings.
///
/// Diagonal leaves keep their dense LU pivots and off-diagonal near-field
/// blocks stay dense. [`Preconditioner::apply`] and
/// [`Preconditioner::apply_block`] execute the forward and backward block
/// triangular sweeps with a single bottom-up forward transform and a single
/// top-down backward transform per cluster.
pub struct H2Lu<T: Scalar> {
    order: Vec<usize>,
    row_basis: ClusterBasis<T>,
    col_basis: ClusterBasis<T>,
    nodes: Vec<Node>,
    pivots: Vec<Option<Lu<T>>>,
    near_places: Vec<Place>,
    near_leaves: Vec<Leaf<T>>,
    far_couplings: Vec<FarBlock<T>>,
    off_diag: Vec<Option<OffDiagBlock>>,
    raised: usize,
}

fn validate_diag_tree(
    nodes: &[Node],
    at: usize,
    tree: &ClusterTree,
    cluster: usize,
) -> Result<(), RslabError> {
    let info = tree.clusters()[cluster];
    if nodes[at].rows != info.len || nodes[at].cols != info.len {
        return Err(RslabError::InvalidInput(
            "the HLu block tree does not match the cluster tree".to_string(),
        ));
    }
    match (nodes[at].kind, info.children) {
        (Kind::Leaf(_), None) => Ok(()),
        (Kind::Split(kids), Some((c0, c1))) => {
            validate_diag_tree(nodes, kids[0], tree, c0)?;
            validate_diag_tree(nodes, kids[3], tree, c1)
        }
        _ => Err(RslabError::InvalidInput(
            "the HLu diagonal leaf structure does not match the cluster tree".to_string(),
        )),
    }
}

impl<T: Scalar> HLu<T> {
    /// Compresses this [`HLu`] into an [`H2Lu`] on `tree`, consuming `self` so
    /// diagonal pivots and near-field dense leaves are moved without cloning
    /// and the original unshared low-rank factors are released immediately.
    pub fn into_h2(self, tree: &ClusterTree, opts: &H2Options) -> Result<H2Lu<T>, RslabError> {
        validate_tree_order(tree, &self.order)?;
        if self.nodes.is_empty() {
            return Err(RslabError::InvalidInput(
                "cannot compress an empty HLu into H2Lu".to_string(),
            ));
        }
        validate_diag_tree(&self.nodes, 0, tree, 0)?;

        let cmap = cluster_map(tree);
        let n_orig_leaves = self.leaves.len();
        let mut pivots: Vec<Option<Lu<T>>> = Vec::with_capacity(n_orig_leaves);
        let mut near_places = Vec::new();
        let mut near_leaves = Vec::new();
        let mut raw_far: Vec<(usize, usize, LowRank<T>)> = Vec::new();
        let mut orig_to_near: Vec<Option<usize>> = vec![None; n_orig_leaves];
        let mut orig_to_far: Vec<Option<usize>> = vec![None; n_orig_leaves];
        drop(self.schedules);

        for (orig_idx, ((place, leaf), pivot_cell)) in self
            .places
            .into_iter()
            .zip(self.leaves)
            .zip(self.pivots)
            .enumerate()
        {
            if let Some(lu) = pivot_cell.into_inner() {
                pivots.push(Some(lu));
                drop(leaf);
                continue;
            }
            pivots.push(None);
            match leaf {
                Leaf::Dense(entries) => {
                    let near_idx = near_leaves.len();
                    near_places.push(place);
                    near_leaves.push(Leaf::Dense(entries));
                    orig_to_near[orig_idx] = Some(near_idx);
                }
                Leaf::LowRank(lr) => {
                    let r = lookup_cluster(&cmap, place.row, lr.rows())?;
                    let c = lookup_cluster(&cmap, place.col, lr.cols())?;
                    let far_idx = raw_far.len();
                    raw_far.push((r, c, lr));
                    orig_to_far[orig_idx] = Some(far_idx);
                }
            }
        }

        let CompressedFar {
            row_basis,
            col_basis: col_basis_opt,
            far: far_couplings,
        } = compress_far_blocks(tree, tree, false, raw_far, opts)?;
        let col_basis = col_basis_opt.unwrap_or_else(|| row_basis.clone());
        let mut off_diag: Vec<Option<OffDiagBlock>> = (0..self.nodes.len()).map(|_| None).collect();
        let mut leaf_subset = Vec::new();
        let mut stack = vec![(0usize, 0usize, 0usize)];
        while let Some((at, row0, col0)) = stack.pop() {
            let Kind::Split(kids) = self.nodes[at].kind else {
                continue;
            };
            let r0 = self.nodes[kids[0]].rows;
            let c0 = self.nodes[kids[0]].cols;
            for &(coupling_node, origin) in
                &[(kids[2], (row0 + r0, col0)), (kids[1], (row0, col0 + c0))]
            {
                leaf_subset.clear();
                collect_leaves(&self.nodes, coupling_node, &mut leaf_subset);
                let mut near_indices = Vec::new();
                let mut near_stored = 0usize;
                let mut far_map: HashMap<usize, Vec<usize>> = HashMap::new();
                let mut far_stored = 0usize;
                for &orig in &leaf_subset {
                    if let Some(near_idx) = orig_to_near[orig] {
                        near_stored += near_leaves[near_idx].stored();
                        near_indices.push(near_idx);
                    } else if let Some(far_idx) = orig_to_far[orig] {
                        let block = &far_couplings[far_idx];
                        far_stored += block.coupling.stored();
                        far_map.entry(block.row).or_default().push(far_idx);
                    }
                }
                let near_schedule = if !near_indices.is_empty() {
                    let sched = Schedule::for_leaves(
                        self.nodes[coupling_node].rows,
                        origin,
                        &near_places,
                        &near_leaves,
                        &near_indices,
                    );
                    (sched.slabs_len() > 1).then(|| Box::new(sched))
                } else {
                    None
                };
                let mut far_by_row: Vec<(usize, Vec<usize>)> = far_map.into_iter().collect();
                far_by_row.sort_unstable_by_key(|(row_cluster, _)| *row_cluster);
                for (_, ids) in &mut far_by_row {
                    ids.sort_unstable();
                }
                off_diag[coupling_node] = Some(OffDiagBlock {
                    near_indices,
                    near_schedule,
                    near_stored,
                    far_by_row,
                    far_stored,
                });
            }
            stack.push((kids[0], row0, col0));
            stack.push((kids[3], row0 + r0, col0 + c0));
        }

        let mut nodes = self.nodes;
        for at in (0..nodes.len()).rev() {
            nodes[at].stored = match nodes[at].kind {
                Kind::Leaf(leaf) => {
                    if let Some(lu) = pivots[leaf].as_ref() {
                        lu.n() * lu.n()
                    } else if let Some(near_idx) = orig_to_near[leaf] {
                        near_leaves[near_idx].stored()
                    } else if let Some(far_idx) = orig_to_far[leaf] {
                        far_couplings[far_idx].coupling.stored()
                    } else {
                        0
                    }
                }
                Kind::Split(kids) => kids.iter().map(|&kid| nodes[kid].stored).sum(),
            };
        }

        Ok(H2Lu {
            order: self.order,
            row_basis,
            col_basis,
            nodes,
            pivots,
            near_places,
            near_leaves,
            far_couplings,
            off_diag,
            raised: self.raised,
        })
    }
}

struct SweepWork<T> {
    x_hat: Vec<Mat<T>>,
    y_hat: Vec<Mat<T>>,
    scratch: Vec<T>,
}

impl<T: Scalar> H2Lu<T> {
    /// The nested row cluster basis shared by the off-diagonal factors.
    pub fn row_basis(&self) -> &ClusterBasis<T> {
        &self.row_basis
    }

    /// The nested column cluster basis shared by the off-diagonal factors.
    pub fn col_basis(&self) -> &ClusterBasis<T> {
        &self.col_basis
    }

    /// Number of diagonal pivots raised to the floor during factorization.
    pub fn raised(&self) -> usize {
        self.raised
    }

    /// Largest basis rank across both row and column cluster bases.
    pub fn max_rank(&self) -> usize {
        self.row_basis.max_rank().max(self.col_basis.max_rank())
    }

    /// Number of far-field couplings stored dense.
    pub fn dense_coupling_count(&self) -> usize {
        self.far_couplings
            .iter()
            .filter(|b| b.coupling.is_dense())
            .count()
    }

    /// Number of far-field couplings stored factored.
    pub fn factored_coupling_count(&self) -> usize {
        self.far_couplings
            .iter()
            .filter(|b| !b.coupling.is_dense())
            .count()
    }

    /// Scalars stored in all bases, transfers, couplings, near-field dense
    /// leaves, and diagonal dense LU pivots.
    pub fn stored(&self) -> usize {
        let basis = self.row_basis.stored() + self.col_basis.stored();
        let near: usize = self.near_leaves.iter().map(Leaf::stored).sum();
        let far: usize = self.far_couplings.iter().map(|b| b.coupling.stored()).sum();
        let pivots: usize = self.pivots.iter().flatten().map(|lu| lu.n() * lu.n()).sum();
        basis + near + far + pivots
    }

    /// Bytes occupied by all row and column leaf bases and transfer matrices.
    pub fn basis_bytes(&self) -> usize {
        self.row_basis.bytes() + self.col_basis.bytes()
    }

    /// Bytes occupied by all off-diagonal near-field dense leaves.
    pub fn near_bytes(&self) -> usize {
        leaf_bytes(&self.near_leaves)
    }

    /// Bytes occupied by all hybrid far-field couplings.
    pub fn far_bytes(&self) -> usize {
        far_coupling_bytes(&self.far_couplings)
    }

    /// Bytes occupied by all diagonal dense LU pivot blocks.
    pub fn pivot_bytes(&self) -> usize {
        self.pivots
            .iter()
            .flatten()
            .map(|lu| lu.n() * lu.n())
            .sum::<usize>()
            * std::mem::size_of::<T>()
    }

    /// Total bytes occupied by every stored scalar (bases, transfers,
    /// couplings, near-field dense leaves, and diagonal pivots).
    pub fn bytes(&self) -> usize {
        self.basis_bytes() + self.near_bytes() + self.far_bytes() + self.pivot_bytes()
    }

    fn apply_off_diag(
        &self,
        coupling_node: usize,
        origin: (usize, usize),
        parallel: bool,
        src_x: MatRef<'_, T>,
        mut dst_x: MatMut<'_, T>,
        work: &mut SweepWork<T>,
    ) {
        let Some(off) = self.off_diag[coupling_node].as_ref() else {
            return;
        };
        let cols = src_x.cols();
        let minus_one = -T::one();

        if !off.near_indices.is_empty() {
            let use_schedule =
                parallel && off.near_stored.saturating_mul(cols) >= COUPLING_SCHEDULE_MIN_SCALARS;
            if use_schedule {
                if let Some(sched) = off.near_schedule.as_deref() {
                    sched.apply_add(
                        &self.near_places,
                        &self.near_leaves,
                        minus_one,
                        src_x,
                        dst_x.rb_mut(),
                    );
                } else {
                    self.apply_near_serial(&off.near_indices, origin, src_x, dst_x.rb_mut());
                }
            } else {
                self.apply_near_serial(&off.near_indices, origin, src_x, dst_x.rb_mut());
            }
        }

        if off.far_by_row.is_empty() {
            return;
        }
        let use_parallel_far = parallel
            && off.far_by_row.len() > 1
            && off.far_stored.saturating_mul(cols) >= COUPLING_SCHEDULE_MIN_SCALARS;
        if !use_parallel_far {
            for (row_cluster, ids) in &off.far_by_row {
                let dst = &mut work.y_hat[*row_cluster];
                if dst.rows() == 0 {
                    continue;
                }
                for &far_idx in ids {
                    let block = &self.far_couplings[far_idx];
                    block.coupling.apply_add(
                        false,
                        minus_one,
                        work.x_hat[block.col].as_ref(),
                        dst.as_mut(),
                        &mut work.scratch,
                    );
                }
            }
            return;
        }

        let x_hat = &work.x_hat;
        let mut targets: Vec<(&[usize], &mut Mat<T>)> = Vec::with_capacity(off.far_by_row.len());
        let mut rest: &mut [Mat<T>] = &mut work.y_hat;
        let mut base = 0usize;
        for (row_cluster, ids) in &off.far_by_row {
            let (_, tail) = rest.split_at_mut(*row_cluster - base);
            let (slot, after) = tail.split_at_mut(1);
            targets.push((ids.as_slice(), &mut slot[0]));
            rest = after;
            base = *row_cluster + 1;
        }
        let flops = (off.far_stored * cols) as f64;
        let dispatch = Work::of(flops, APPLY_RATE.of::<T>());
        chunks_mut(&mut targets, 1, dispatch, |_, part| {
            let mut local_scratch: Vec<T> = Vec::new();
            for (ids, dst) in part {
                if dst.rows() == 0 {
                    continue;
                }
                for &far_idx in *ids {
                    let block = &self.far_couplings[far_idx];
                    block.coupling.apply_add(
                        false,
                        minus_one,
                        x_hat[block.col].as_ref(),
                        dst.as_mut(),
                        &mut local_scratch,
                    );
                }
            }
        });
    }

    fn apply_near_serial(
        &self,
        indices: &[usize],
        (row_origin, col_origin): (usize, usize),
        src_x: MatRef<'_, T>,
        mut dst_x: MatMut<'_, T>,
    ) {
        let cols = src_x.cols();
        let minus_one = -T::one();
        for &near_idx in indices {
            let place = self.near_places[near_idx];
            let leaf = &self.near_leaves[near_idx];
            let r_off = place.row - row_origin;
            let c_off = place.col - col_origin;
            leaf.apply_add(
                false,
                minus_one,
                src_x.sub(c_off, leaf.cols(), 0, cols),
                dst_x.rb_mut().sub(r_off, leaf.rows(), 0, cols),
            );
        }
    }

    fn split_parent_children(
        slice: &mut [Mat<T>],
        cluster: usize,
        c0: usize,
        c1: usize,
    ) -> (&mut Mat<T>, &mut Mat<T>, &mut Mat<T>) {
        let (low, high) = if c0 < c1 { (c0, c1) } else { (c1, c0) };
        let (_, rest) = slice.split_at_mut(cluster);
        let (parent_slot, after_parent) = rest.split_at_mut(1);
        let (mid, tail) = after_parent.split_at_mut(high - cluster - 1);
        let parent = &mut parent_slot[0];
        if c0 < c1 {
            (parent, &mut mid[low - cluster - 1], &mut tail[0])
        } else {
            (parent, &mut tail[0], &mut mid[low - cluster - 1])
        }
    }

    fn transfer_cluster(
        &self,
        cluster: usize,
        c0: usize,
        c1: usize,
        buf: &mut [Mat<T>],
        forward_up: bool,
    ) {
        if buf[cluster].rows() == 0 || buf[cluster].cols() == 0 {
            return;
        }
        let (parent, child0, child1) = Self::split_parent_children(buf, cluster, c0, c1);
        if forward_up {
            self.col_basis.forward_transfer_into(
                cluster,
                child0.as_ref(),
                child1.as_ref(),
                parent.as_mut(),
            );
        } else {
            self.row_basis.backward_transfer_add(
                cluster,
                parent.as_ref(),
                child0.as_mut(),
                child1.as_mut(),
            );
        }
    }

    fn collect_subtree_clusters(&self, cluster: usize, out: &mut Vec<usize>) {
        out.push(cluster);
        if let Some((c0, c1)) = self.row_basis.tree().clusters()[cluster].children {
            self.collect_subtree_clusters(c0, out);
            self.collect_subtree_clusters(c1, out);
        }
    }

    fn sweep_side_by_side(
        &self,
        at: usize,
        cluster: usize,
        forward: bool,
        mut x: MatMut<'_, T>,
        work: &mut SweepWork<T>,
    ) -> Result<(), RslabError> {
        let cols = x.cols();
        let n_groups = cols.div_ceil(SWEEP_GROUP_COLS);
        let mut col_ranges = Vec::with_capacity(n_groups);
        let mut groups = Vec::with_capacity(n_groups);
        let mut c_start = 0usize;
        for g in 0..n_groups {
            let width = SWEEP_GROUP_COLS.min(cols - c_start);
            col_ranges.push((c_start, width));
            if g + 1 < n_groups {
                let (left, right) = x.split_cols(width);
                groups.push(left);
                x = right;
            } else {
                groups.push(x);
                break;
            }
            c_start += width;
        }

        let mut subtree = Vec::new();
        self.collect_subtree_clusters(cluster, &mut subtree);
        let n_clusters = self.row_basis.tree().clusters().len();

        let mut work_items: Vec<(MatMut<'_, T>, SweepWork<T>)> = groups
            .into_iter()
            .zip(&col_ranges)
            .map(|(x_part, &(start, width))| {
                let mut gx: Vec<Mat<T>> = (0..n_clusters).map(|_| Mat::zeros(0, 0)).collect();
                let mut gy: Vec<Mat<T>> = (0..n_clusters).map(|_| Mat::zeros(0, 0)).collect();
                for &c in &subtree {
                    let kr = self.row_basis.rank(c);
                    let kc = self.col_basis.rank(c);
                    gx[c] = Mat::zeros(kc, width);
                    let mut yh = Mat::zeros(kr, width);
                    if kr > 0 {
                        for j in 0..width {
                            yh.col_mut(j).copy_from_slice(work.y_hat[c].col(start + j));
                        }
                    }
                    gy[c] = yh;
                }
                (
                    x_part,
                    SweepWork {
                        x_hat: gx,
                        y_hat: gy,
                        scratch: Vec::new(),
                    },
                )
            })
            .collect();

        let flops = (self.nodes[at].stored * cols) as f64;
        let failed = AtomicBool::new(false);
        let error: Mutex<Option<RslabError>> = Mutex::new(None);
        chunks_mut(
            &mut work_items,
            1,
            Work::of(flops, APPLY_RATE.of::<T>()),
            |_, chunk| {
                for (x_part, gw) in chunk {
                    if failed.load(Ordering::Relaxed) {
                        return;
                    }
                    let res = self.sweep_node(at, cluster, forward, false, x_part.rb_mut(), gw);
                    if let Err(e) = res {
                        failed.store(true, Ordering::Relaxed);
                        error
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .get_or_insert(e);
                    }
                }
            },
        );
        if let Some(e) = error.into_inner().unwrap_or_else(|e| e.into_inner()) {
            return Err(e);
        }

        for ((_, gw), &(start, width)) in work_items.iter().zip(&col_ranges) {
            for &c in &subtree {
                let kc = self.col_basis.rank(c);
                if kc > 0 {
                    for j in 0..width {
                        work.x_hat[c]
                            .col_mut(start + j)
                            .copy_from_slice(gw.x_hat[c].col(j));
                    }
                }
            }
        }
        Ok(())
    }

    fn sweep_node(
        &self,
        at: usize,
        cluster: usize,
        forward: bool,
        grouped: bool,
        mut x: MatMut<'_, T>,
        work: &mut SweepWork<T>,
    ) -> Result<(), RslabError> {
        let small = self.nodes[at].stored <= SWEEP_GROUP_SCALARS;
        if grouped && small && x.cols() > SWEEP_GROUP_COLS {
            return self.sweep_side_by_side(at, cluster, forward, x, work);
        }
        let info = self.row_basis.tree().clusters()[cluster];
        match (self.nodes[at].kind, info.children) {
            (Kind::Leaf(leaf), None) => {
                self.row_basis
                    .backward_leaf_add(cluster, work.y_hat[cluster].as_ref(), x.rb_mut());
                let lu = self.pivots[leaf].as_ref().ok_or_else(|| {
                    RslabError::InvalidInput("a solve with a leaf that is not factored".to_string())
                })?;
                if forward {
                    lu.forward(x.rb_mut());
                } else {
                    lu.backward(x.rb_mut());
                }
                self.col_basis
                    .forward_leaf_into(cluster, x.rb(), work.x_hat[cluster].as_mut());
                Ok(())
            }
            (Kind::Split(kids), Some((c0, c1))) => {
                self.transfer_cluster(cluster, c0, c1, &mut work.y_hat, false);
                let len0 = self.nodes[kids[0]].rows;
                let (mut x0, mut x1) = x.split_rows(len0);
                if forward {
                    self.sweep_node(kids[0], c0, true, grouped, x0.rb_mut(), work)?;
                    self.apply_off_diag(
                        kids[2],
                        (info.start + len0, info.start),
                        grouped,
                        x0.rb(),
                        x1.rb_mut(),
                        work,
                    );
                    self.sweep_node(kids[3], c1, true, grouped, x1, work)?;
                } else {
                    self.sweep_node(kids[3], c1, false, grouped, x1.rb_mut(), work)?;
                    self.apply_off_diag(
                        kids[1],
                        (info.start, info.start + len0),
                        grouped,
                        x1.rb(),
                        x0.rb_mut(),
                        work,
                    );
                    self.sweep_node(kids[0], c0, false, grouped, x0, work)?;
                }
                self.transfer_cluster(cluster, c0, c1, &mut work.x_hat, true);
                Ok(())
            }
            _ => Err(RslabError::InvalidInput(
                "H2Lu block tree does not match cluster tree".to_string(),
            )),
        }
    }
}

impl<T: Scalar> Preconditioner<T> for H2Lu<T> {
    fn apply(&self, r: &[T], z: &mut [T]) -> Result<(), RslabError> {
        self.apply_block(r, z, 1, self.order.len())
    }

    fn apply_block(&self, r: &[T], z: &mut [T], s: usize, n: usize) -> Result<(), RslabError> {
        let n_clusters = self.row_basis.tree().clusters().len();
        apply_precond_block(&self.order, r, z, s, n, |x| {
            let mut work = SweepWork {
                x_hat: (0..n_clusters)
                    .map(|c| Mat::zeros(self.col_basis.rank(c), s))
                    .collect(),
                y_hat: (0..n_clusters)
                    .map(|c| Mat::zeros(self.row_basis.rank(c), s))
                    .collect(),
                scratch: Vec::new(),
            };
            self.sweep_node(0, 0, true, true, x.as_mut(), &mut work)?;
            for y in &mut work.y_hat {
                y.col_major_mut().fill(T::zero());
            }
            for xh in &mut work.x_hat {
                xh.col_major_mut().fill(T::zero());
            }
            self.sweep_node(0, 0, false, true, x.as_mut(), &mut work)
        })
    }
}
