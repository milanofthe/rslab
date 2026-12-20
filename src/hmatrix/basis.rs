//! Nested orthonormal cluster bases for H2 matrices and compressed H-LU
//! factors over a [`ClusterTree`].
//!
//! Each leaf cluster `t` holds an explicit orthonormal basis matrix `V_t` of
//! shape `|t| x k_t` (`V_t^H V_t = I`). Each internal cluster `t` with halves
//! `(c0, c1)` holds a transfer matrix `E_t` of shape `(k_{c0} + k_{c1}) x k_t`
//! (`E_t^H E_t = I`), whose top `k_{c0}` rows are `E_{c0}` and whose bottom
//! `k_{c1}` rows are `E_{c1}`. Recursively, `V_t = [V_{c0} E_{c0}; V_{c1} E_{c1}]`,
//! so every cluster basis has orthonormal columns without ever materializing
//! the full `|t| x k_t` matrices at internal nodes.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

static NEXT_BASIS_ID: AtomicU64 = AtomicU64::new(1);

fn next_basis_id() -> u64 {
    NEXT_BASIS_ID.fetch_add(1, Ordering::Relaxed)
}

use crate::dense::mat::{gemm, gemm_conj, norm, Mat, MatMut, MatRef};
use crate::dense::qr::{Bound, Qr};
use crate::dense::svd::svd_left;
use crate::error::RslabError;
use crate::scalar::Scalar;
use rspool::{chunks_mut, threads, Work};

use super::low_rank::LowRank;
use super::matrix::APPLY_RATE;
use super::tree::ClusterTree;

/// How interaction blocks are weighted when constructing a nested cluster
/// basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BasisWeight {
    /// Each low-rank interaction block is normalized to unit Frobenius norm
    /// before entering the cluster basis, so weak blocks retain relative
    /// accuracy alongside strong ones.
    PerBlock,
    /// Interaction blocks enter the cluster basis at their raw Frobenius scale,
    /// minimizing the global Frobenius error of the operator.
    Global,
}

/// Options that control nested cluster basis compression in [`H2Matrix`](super::H2Matrix)
/// and [`H2Lu`](super::H2Lu).
#[derive(Clone, Copy, Debug)]
pub struct H2Options {
    /// Frobenius tail truncation bound applied at each cluster when forming
    /// leaf bases and transfer matrices.
    pub basis_bound: Bound,
    /// Weighting applied to interaction blocks during basis construction.
    pub weight: BasisWeight,
}

impl H2Options {
    /// Creates options with a relative Frobenius truncation tolerance `tol`
    /// and [`BasisWeight::PerBlock`] weighting.
    pub fn new(tol: f64) -> Self {
        H2Options {
            basis_bound: Bound::Relative(tol),
            weight: BasisWeight::PerBlock,
        }
    }

    /// Creates options with an explicit [`Bound`] and
    /// [`BasisWeight::PerBlock`] weighting.
    pub fn with_bound(basis_bound: Bound) -> Self {
        H2Options {
            basis_bound,
            weight: BasisWeight::PerBlock,
        }
    }

    /// Sets the interaction block weighting used during basis construction.
    pub fn with_weight(mut self, weight: BasisWeight) -> Self {
        self.weight = weight;
        self
    }
}

#[derive(Clone, Debug)]
pub(super) enum BasisNode<T> {
    Leaf(Mat<T>),
    Transfer {
        matrix: Mat<T>,
        left_rank: usize,
        right_rank: usize,
    },
}

impl<T: Scalar> BasisNode<T> {
    pub(super) fn rank(&self) -> usize {
        match self {
            BasisNode::Leaf(v) => v.cols(),
            BasisNode::Transfer { matrix, .. } => matrix.cols(),
        }
    }

    pub(super) fn stored(&self) -> usize {
        match self {
            BasisNode::Leaf(v) => v.rows() * v.cols(),
            BasisNode::Transfer { matrix, .. } => matrix.rows() * matrix.cols(),
        }
    }

    fn demoted(&self) -> BasisNode<T::Low> {
        match self {
            BasisNode::Leaf(v) => BasisNode::Leaf(v.demoted()),
            BasisNode::Transfer {
                matrix,
                left_rank,
                right_rank,
            } => BasisNode::Transfer {
                matrix: matrix.demoted(),
                left_rank: *left_rank,
                right_rank: *right_rank,
            },
        }
    }
}

/// A nested orthonormal cluster basis on a [`ClusterTree`].
///
/// Every leaf cluster stores `V_t` (`|t| x k_t`), and every internal cluster
/// stores its transfer matrix `E_t` (`(k_{c0} + k_{c1}) x k_t`). Both have
/// orthonormal columns (`V_t^H V_t = I` and `E_t^H E_t = I`).
#[derive(Clone, Debug)]
pub struct ClusterBasis<T: Scalar> {
    id: u64,
    tree: ClusterTree,
    nodes: Vec<BasisNode<T>>,
    levels: Vec<Vec<usize>>,
    offsets: Vec<usize>,
    leaf_order: Vec<usize>,
    subtree_end: Option<Vec<usize>>,
    max_rank: usize,
}

#[derive(Clone)]
enum SlotLayout<'a> {
    Full {
        offsets: &'a [usize],
        base_rank: usize,
    },
    Compact {
        clusters: Vec<usize>,
        offsets: Vec<usize>,
    },
}

impl SlotLayout<'_> {
    fn rank_range(&self, cluster: usize) -> (usize, usize) {
        match self {
            SlotLayout::Full { offsets, base_rank } => (
                offsets[cluster] - base_rank,
                offsets[cluster + 1] - base_rank,
            ),
            SlotLayout::Compact { clusters, offsets } => {
                let Ok(idx) = clusters.binary_search(&cluster) else {
                    unreachable!("cluster present in subtree buffer");
                };
                (offsets[idx], offsets[idx + 1])
            }
        }
    }
}

pub(super) struct BasisBuf<'a, T> {
    data: Vec<T>,
    layout: SlotLayout<'a>,
    cols: usize,
}

impl<'a, T: Scalar> BasisBuf<'a, T> {
    pub(super) fn zeros(basis: &'a ClusterBasis<T>, cols: usize) -> Self {
        let total = basis.total_rank();
        BasisBuf {
            data: vec![T::zero(); total * cols],
            layout: SlotLayout::Full {
                offsets: &basis.offsets,
                base_rank: 0,
            },
            cols,
        }
    }

    pub(super) fn zeros_for_subtree(
        basis: &'a ClusterBasis<T>,
        root: usize,
        subtree: &[usize],
        cols: usize,
    ) -> Self {
        if let Some(end) = basis.subtree_end.as_ref().map(|ends| ends[root]) {
            let base_rank = basis.offsets[root];
            let total = basis.offsets[end] - base_rank;
            return BasisBuf {
                data: vec![T::zero(); total * cols],
                layout: SlotLayout::Full {
                    offsets: &basis.offsets,
                    base_rank,
                },
                cols,
            };
        }
        let mut clusters = subtree.to_vec();
        clusters.sort_unstable();
        let mut offsets = Vec::with_capacity(clusters.len() + 1);
        offsets.push(0);
        let mut total = 0usize;
        for &c in &clusters {
            total += basis.rank(c);
            offsets.push(total);
        }
        BasisBuf {
            data: vec![T::zero(); total * cols],
            layout: SlotLayout::Compact { clusters, offsets },
            cols,
        }
    }

    pub(super) fn cols(&self) -> usize {
        self.cols
    }

    pub(super) fn slot(&self, cluster: usize) -> MatRef<'_, T> {
        let (r0, r1) = self.layout.rank_range(cluster);
        let rows = r1 - r0;
        MatRef::from_col_major(&self.data[r0 * self.cols..r1 * self.cols], rows, self.cols)
    }

    pub(super) fn slot_mut(&mut self, cluster: usize) -> MatMut<'_, T> {
        let (r0, r1) = self.layout.rank_range(cluster);
        let rows = r1 - r0;
        let cols = self.cols;
        MatMut::from_col_major(&mut self.data[r0 * cols..r1 * cols], rows, cols)
    }

    pub(super) fn slot_slice(&self, cluster: usize) -> &[T] {
        let (r0, r1) = self.layout.rank_range(cluster);
        &self.data[r0 * self.cols..r1 * self.cols]
    }

    pub(super) fn slot_slice_mut(&mut self, cluster: usize) -> &mut [T] {
        let (r0, r1) = self.layout.rank_range(cluster);
        &mut self.data[r0 * self.cols..r1 * self.cols]
    }

    pub(super) fn split_parent_children(
        &mut self,
        parent: usize,
        c0: usize,
        c1: usize,
    ) -> (MatMut<'_, T>, MatMut<'_, T>, MatMut<'_, T>) {
        let cols = self.cols;
        let (p0, p1) = self.layout.rank_range(parent);
        let (a0, a1) = self.layout.rank_range(c0);
        let (b0, b1) = self.layout.rank_range(c1);
        let swapped = c0 > c1;
        let ((l0, l1), (h0, h1)) = if swapped {
            ((b0, b1), (a0, a1))
        } else {
            ((a0, a1), (b0, b1))
        };
        let (_, rest) = self.data.split_at_mut(p0 * cols);
        let (p_slice, after_p) = rest.split_at_mut((p1 - p0) * cols);
        let (_, from_l) = after_p.split_at_mut((l0 - p1) * cols);
        let (l_slice, after_l) = from_l.split_at_mut((l1 - l0) * cols);
        let (_, from_h) = after_l.split_at_mut((h0 - l1) * cols);
        let (h_slice, _) = from_h.split_at_mut((h1 - h0) * cols);
        let p_mat = MatMut::from_col_major(p_slice, p1 - p0, cols);
        let l_mat = MatMut::from_col_major(l_slice, l1 - l0, cols);
        let h_mat = MatMut::from_col_major(h_slice, h1 - h0, cols);
        if swapped {
            (p_mat, h_mat, l_mat)
        } else {
            (p_mat, l_mat, h_mat)
        }
    }

    pub(super) fn split_sorted_clusters(&mut self, clusters: &[usize]) -> Vec<MatMut<'_, T>> {
        let cols = self.cols;
        let mut out = Vec::with_capacity(clusters.len());
        let mut rest = self.data.as_mut_slice();
        let mut cursor = 0usize;
        for &c in clusters {
            let (r0, r1) = self.layout.rank_range(c);
            let (_, from_r0) = rest.split_at_mut((r0 - cursor) * cols);
            let (slot, after) = from_r0.split_at_mut((r1 - r0) * cols);
            out.push(MatMut::from_col_major(slot, r1 - r0, cols));
            rest = after;
            cursor = r1;
        }
        out
    }

    pub(super) fn split_all(&mut self) -> Vec<MatMut<'_, T>> {
        let SlotLayout::Full { offsets, base_rank } = self.layout else {
            panic!("split_all requires a full cluster buffer");
        };
        let cols = self.cols;
        let mut out = Vec::with_capacity(offsets.len().saturating_sub(1));
        let mut rest = self.data.as_mut_slice();
        for ends in offsets.windows(2) {
            let rows = (ends[1] - base_rank) - (ends[0] - base_rank);
            let (slot, after) = rest.split_at_mut(rows * cols);
            out.push(MatMut::from_col_major(slot, rows, cols));
            rest = after;
        }
        out
    }
}

#[derive(Clone, Copy)]
struct SliceRef<'a, T> {
    matrix: &'a Mat<T>,
    row_offset: usize,
    row_len: usize,
}

impl<'a, T: Scalar> SliceRef<'a, T> {
    fn as_ref(self) -> MatRef<'a, T> {
        self.matrix
            .as_ref()
            .sub(self.row_offset, self.row_len, 0, self.matrix.cols())
    }

    fn split(self, first_len: usize) -> (Self, Self) {
        (
            SliceRef {
                matrix: self.matrix,
                row_offset: self.row_offset,
                row_len: first_len,
            },
            SliceRef {
                matrix: self.matrix,
                row_offset: self.row_offset + first_len,
                row_len: self.row_len - first_len,
            },
        )
    }
}

fn tree_levels(tree: &ClusterTree) -> Vec<Vec<usize>> {
    let clusters = tree.clusters();
    if clusters.is_empty() {
        return Vec::new();
    }
    let mut levels: Vec<Vec<usize>> = Vec::new();
    let mut current = vec![0usize];
    while !current.is_empty() {
        let mut next = Vec::new();
        for &c in &current {
            if let Some((c0, c1)) = clusters[c].children {
                next.push(c0);
                next.push(c1);
            }
        }
        levels.push(current);
        current = next;
    }
    levels
}

fn compute_preorder_ends(tree: &ClusterTree) -> Option<Vec<usize>> {
    let clusters = tree.clusters();
    if clusters.is_empty() {
        return Some(Vec::new());
    }
    let mut ends = vec![0usize; clusters.len()];
    fn visit(tree: &ClusterTree, c: usize, cursor: &mut usize, ends: &mut [usize]) -> bool {
        if c != *cursor {
            return false;
        }
        *cursor += 1;
        if let Some((c0, c1)) = tree.clusters()[c].children {
            if !visit(tree, c0, cursor, ends) || !visit(tree, c1, cursor, ends) {
                return false;
            }
        }
        ends[c] = *cursor;
        true
    }
    let mut cursor = 0usize;
    if visit(tree, 0, &mut cursor, &mut ends) && cursor == clusters.len() {
        Some(ends)
    } else {
        None
    }
}

fn compute_leaf_order(tree: &ClusterTree) -> Vec<usize> {
    let clusters = tree.clusters();
    let mut leaves: Vec<usize> = clusters
        .iter()
        .enumerate()
        .filter_map(|(c, info)| info.children.is_none().then_some(c))
        .collect();
    leaves.sort_unstable_by_key(|&c| clusters[c].start);
    leaves
}

fn compute_offsets<T: Scalar>(nodes: &[BasisNode<T>]) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(nodes.len() + 1);
    offsets.push(0);
    let mut total = 0usize;
    for node in nodes {
        total += node.rank();
        offsets.push(total);
    }
    offsets
}

fn orthonormal_basis<T: Scalar>(
    rows: usize,
    blocks: &[MatRef<'_, T>],
    bound: Bound,
) -> Result<Mat<T>, RslabError> {
    let total_cols: usize = blocks.iter().map(|b| b.cols()).sum();
    if rows == 0 || total_cols == 0 {
        return Ok(Mat::zeros(rows, 0));
    }

    let mut acc_r = Mat::<T>::zeros(0, rows);
    let mut idx = 0;
    while idx < blocks.len() {
        let mut batch_cols = 0usize;
        let start = idx;
        while idx < blocks.len() && (batch_cols == 0 || batch_cols + blocks[idx].cols() <= rows) {
            batch_cols += blocks[idx].cols();
            idx += 1;
        }
        if batch_cols == 0 {
            continue;
        }
        let r_rows = acc_r.rows();
        let stack_rows = r_rows + batch_cols;
        let mut stacked = Mat::<T>::zeros(stack_rows, rows);
        for j in 0..rows {
            let dst = stacked.col_mut(j);
            if r_rows > 0 {
                dst[..r_rows].copy_from_slice(acc_r.col(j));
            }
            let mut row_at = r_rows;
            for block in &blocks[start..idx] {
                let cols = block.cols();
                for c in 0..cols {
                    dst[row_at + c] = block.get(j, c).conj();
                }
                row_at += cols;
            }
        }
        let qr = Qr::of(stacked);
        acc_r = qr.r();
    }

    let r_rows = acc_r.rows();
    if r_rows == 0 {
        return Ok(Mat::zeros(rows, 0));
    }
    let r_adj = Mat::from_fn(rows, r_rows, |i, j| acc_r[(j, i)].conj());
    let svd = svd_left(r_adj.as_ref())?;
    let total = svd.s.iter().fold(0.0_f64, |acc, &s| acc.hypot(s));
    if total == 0.0 {
        return Ok(Mat::zeros(rows, 0));
    }
    let limit = bound.at(total);
    let mut keep = svd.s.len();
    let mut tail = 0.0_f64;
    while keep > 0 {
        let s = svd.s[keep - 1];
        let next = tail.hypot(s);
        if s > 0.0 && next > limit {
            break;
        }
        tail = next;
        keep -= 1;
    }
    Ok(Mat::from_fn(rows, keep, |i, j| svd.u[(i, j)]))
}

pub(super) fn interaction_sample<T: Scalar>(
    left: MatRef<'_, T>,
    right: MatRef<'_, T>,
    weight: BasisWeight,
) -> Option<Mat<T>> {
    if left.rows() == 0 || right.rows() == 0 || left.cols() == 0 {
        return None;
    }
    let qr_right = Qr::of(right.to_mat());
    let r = qr_right.r();
    if r.rows() == 0 {
        return None;
    }
    let mut sample = Mat::zeros(left.rows(), r.rows());
    gemm(sample.as_mut(), false, left, r.as_ref().t(), T::one());
    let scale = norm(sample.col_major());
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }
    if weight == BasisWeight::PerBlock {
        let inv = T::from_real(1.0 / scale);
        for entry in sample.col_major_mut() {
            *entry = *entry * inv;
        }
    }
    Some(sample)
}

fn stack_vertical<T: Scalar>(top: &Mat<T>, bottom: &Mat<T>) -> Mat<T> {
    let cols = top.cols();
    let (r0, r1) = (top.rows(), bottom.rows());
    let mut out = Mat::zeros(r0 + r1, cols);
    for c in 0..cols {
        let dst = out.col_mut(c);
        if r0 > 0 {
            dst[..r0].copy_from_slice(top.col(c));
        }
        if r1 > 0 {
            dst[r0..].copy_from_slice(bottom.col(c));
        }
    }
    out
}

fn project_inherited<'a, T: Scalar>(
    basis: MatRef<'_, T>,
    items: impl Iterator<Item = MatRef<'a, T>>,
) -> Vec<Mat<T>> {
    let rank = basis.cols();
    items
        .map(|src| {
            let mut p = Mat::zeros(rank, src.cols());
            if rank > 0 && src.cols() > 0 {
                gemm_conj(p.as_mut(), false, basis.t(), src, T::one());
            }
            p
        })
        .collect()
}

pub(super) struct RawFar<T> {
    pub(super) row: usize,
    pub(super) col: usize,
    pub(super) block: LowRank<T>,
    pub(super) low_precision: bool,
}

struct SampleSource<'a, T> {
    raw: &'a [RawFar<T>],
    by_cluster: &'a [Vec<(usize, bool)>],
    weight: BasisWeight,
}

impl<T: Scalar> SampleSource<'_, T> {
    fn materialize(&self, cluster: usize) -> Vec<Mat<T>> {
        let mut out = Vec::with_capacity(self.by_cluster[cluster].len());
        for &(idx, use_v) in &self.by_cluster[cluster] {
            let (u, v) = self.raw[idx].block.factors();
            let sample = if use_v {
                interaction_sample(v, u, self.weight)
            } else {
                interaction_sample(u, v, self.weight)
            };
            if let Some(m) = sample {
                out.push(m);
            }
        }
        out
    }
}

type ProjectedPair<T> = (Vec<Mat<T>>, Vec<Mat<T>>);

fn build_children<T: Scalar>(
    tree: &ClusterTree,
    source: &SampleSource<'_, T>,
    bound: Bound,
    pair: [(usize, &[SliceRef<'_, T>]); 2],
    out: &[OnceLock<BasisNode<T>>],
    parallel_depth: usize,
) -> Result<ProjectedPair<T>, RslabError> {
    if parallel_depth > 0 && threads() > 1 {
        let mut results: [Result<Vec<Mat<T>>, RslabError>; 2] = [Ok(Vec::new()), Ok(Vec::new())];
        chunks_mut(&mut results, 1, Work::ns(f64::INFINITY), |first, part| {
            for (offset, dst) in part.iter_mut().enumerate() {
                let (child, views) = pair[first + offset];
                *dst = build_subtree(
                    tree,
                    source,
                    bound,
                    child,
                    views,
                    out,
                    parallel_depth.saturating_sub(1),
                );
            }
        });
        let [res0, res1] = results;
        Ok((res0?, res1?))
    } else {
        Ok((
            build_subtree(tree, source, bound, pair[0].0, pair[0].1, out, 0)?,
            build_subtree(tree, source, bound, pair[1].0, pair[1].1, out, 0)?,
        ))
    }
}

fn build_subtree<T: Scalar>(
    tree: &ClusterTree,
    source: &SampleSource<'_, T>,
    bound: Bound,
    cluster: usize,
    inherited: &[SliceRef<'_, T>],
    out: &[OnceLock<BasisNode<T>>],
    parallel_depth: usize,
) -> Result<Vec<Mat<T>>, RslabError> {
    let info = tree.clusters()[cluster];
    let local = source.materialize(cluster);
    let n_local = local.len();
    let n_all = n_local + inherited.len();

    let Some((c0, c1)) = info.children else {
        if n_all == 0 {
            let _ = out[cluster].set(BasisNode::Leaf(Mat::zeros(info.len, 0)));
            return Ok(Vec::new());
        }
        let mut refs: Vec<MatRef<'_, T>> = Vec::with_capacity(n_all);
        for m in &local {
            refs.push(m.as_ref());
        }
        for s in inherited {
            refs.push(s.as_ref());
        }
        let basis = orthonormal_basis(info.len, &refs, bound)?;
        let projected = project_inherited(basis.as_ref(), inherited.iter().map(|s| s.as_ref()));
        let _ = out[cluster].set(BasisNode::Leaf(basis));
        return Ok(projected);
    };

    if n_all == 0 {
        let _ = build_children(
            tree,
            source,
            bound,
            [(c0, &[]), (c1, &[])],
            out,
            parallel_depth,
        )?;
        let left_rank = out[c0].get().map_or(0, BasisNode::rank);
        let right_rank = out[c1].get().map_or(0, BasisNode::rank);
        let _ = out[cluster].set(BasisNode::Transfer {
            matrix: Mat::zeros(left_rank + right_rank, 0),
            left_rank,
            right_rank,
        });
        return Ok(Vec::new());
    }

    let len0 = tree.clusters()[c0].len;
    let mut left_views = Vec::with_capacity(n_all);
    let mut right_views = Vec::with_capacity(n_all);
    for m in &local {
        let full = SliceRef {
            matrix: m,
            row_offset: 0,
            row_len: m.rows(),
        };
        let (a, b) = full.split(len0);
        left_views.push(a);
        right_views.push(b);
    }
    for &s in inherited {
        let (a, b) = s.split(len0);
        left_views.push(a);
        right_views.push(b);
    }

    let (proj0, proj1) = build_children(
        tree,
        source,
        bound,
        [(c0, &left_views), (c1, &right_views)],
        out,
        parallel_depth,
    )?;

    let left_rank = out[c0].get().map_or(0, BasisNode::rank);
    let right_rank = out[c1].get().map_or(0, BasisNode::rank);
    let stacked: Vec<Mat<T>> = proj0
        .iter()
        .zip(&proj1)
        .map(|(a, b)| stack_vertical(a, b))
        .collect();
    let refs: Vec<MatRef<'_, T>> = stacked.iter().map(Mat::as_ref).collect();
    let transfer = orthonormal_basis(left_rank + right_rank, &refs, bound)?;
    let projected = project_inherited(
        transfer.as_ref(),
        stacked[n_local..].iter().map(Mat::as_ref),
    );

    let _ = out[cluster].set(BasisNode::Transfer {
        matrix: transfer,
        left_rank,
        right_rank,
    });
    Ok(projected)
}

impl<T: Scalar> ClusterBasis<T> {
    pub(super) fn build_from_blocks(
        tree: ClusterTree,
        raw: &[RawFar<T>],
        by_cluster: &[Vec<(usize, bool)>],
        opts: &H2Options,
    ) -> Result<Self, RslabError> {
        let n_clusters = tree.clusters().len();
        if by_cluster.len() != n_clusters {
            return Err(RslabError::DimensionMismatch {
                expected: n_clusters,
                got: by_cluster.len(),
            });
        }
        if n_clusters == 0 {
            return Ok(ClusterBasis {
                id: next_basis_id(),
                tree,
                nodes: Vec::new(),
                levels: Vec::new(),
                offsets: vec![0],
                leaf_order: Vec::new(),
                subtree_end: Some(Vec::new()),
                max_rank: 0,
            });
        }
        let levels = tree_levels(&tree);
        let height = levels.len().max(1);
        let scale = (2.0 * height as f64).sqrt();
        let level_bound = match opts.basis_bound {
            Bound::Relative(tol) => Bound::Relative(tol / scale),
            Bound::Absolute(eps) => Bound::Absolute(eps / scale),
        };
        let source = SampleSource {
            raw,
            by_cluster,
            weight: opts.weight,
        };
        let slots: Vec<OnceLock<BasisNode<T>>> = (0..n_clusters).map(|_| OnceLock::new()).collect();
        let depth = (threads().next_power_of_two().trailing_zeros() as usize) + 1;
        let _ = build_subtree(&tree, &source, level_bound, 0, &[], &slots, depth)?;
        let mut nodes = Vec::with_capacity(n_clusters);
        for slot in slots {
            let node = slot.into_inner().ok_or_else(|| {
                RslabError::InvalidInput("cluster basis did not visit every cluster".to_string())
            })?;
            nodes.push(node);
        }
        let offsets = compute_offsets(&nodes);
        let leaf_order = compute_leaf_order(&tree);
        let subtree_end = compute_preorder_ends(&tree);
        let max_rank = nodes.iter().map(BasisNode::rank).max().unwrap_or(0);
        Ok(ClusterBasis {
            id: next_basis_id(),
            tree,
            nodes,
            levels,
            offsets,
            leaf_order,
            subtree_end,
            max_rank,
        })
    }

    pub(super) fn id(&self) -> u64 {
        self.id
    }

    pub(super) fn total_rank(&self) -> usize {
        self.offsets.last().copied().unwrap_or(0)
    }

    /// The underlying [`ClusterTree`].
    pub fn tree(&self) -> &ClusterTree {
        &self.tree
    }

    /// The basis rank `k_t` of `cluster`.
    pub fn rank(&self, cluster: usize) -> usize {
        self.nodes[cluster].rank()
    }

    /// The largest basis rank across all clusters.
    pub fn max_rank(&self) -> usize {
        self.max_rank
    }

    /// Total number of scalars stored across all leaf bases and transfer
    /// matrices.
    pub fn stored(&self) -> usize {
        self.nodes.iter().map(BasisNode::stored).sum()
    }

    /// Total bytes occupied by all leaf bases and transfer matrices.
    pub fn bytes(&self) -> usize {
        self.stored() * std::mem::size_of::<T>()
    }

    /// Returns the column-major leaf basis matrix `V_t` (`rows x cols`) if
    /// `cluster` is a leaf.
    pub fn leaf(&self, cluster: usize) -> Option<(&[T], usize, usize)> {
        match self.nodes.get(cluster)? {
            BasisNode::Leaf(v) => Some((v.col_major(), v.rows(), v.cols())),
            BasisNode::Transfer { .. } => None,
        }
    }

    /// Returns the column-major transfer matrix `E_t` (`rows x cols`) if
    /// `cluster` is an internal node.
    pub fn transfer(&self, cluster: usize) -> Option<(&[T], usize, usize)> {
        match self.nodes.get(cluster)? {
            BasisNode::Leaf(_) => None,
            BasisNode::Transfer { matrix, .. } => {
                Some((matrix.col_major(), matrix.rows(), matrix.cols()))
            }
        }
    }

    /// Demotes every leaf basis and transfer matrix to the lower-precision
    /// scalar type `T::Low`.
    pub fn demoted(&self) -> ClusterBasis<T::Low> {
        ClusterBasis {
            id: next_basis_id(),
            tree: self.tree.clone(),
            nodes: self.nodes.iter().map(BasisNode::demoted).collect(),
            levels: self.levels.clone(),
            offsets: self.offsets.clone(),
            leaf_order: self.leaf_order.clone(),
            subtree_end: self.subtree_end.clone(),
            max_rank: self.max_rank,
        }
    }

    pub(super) fn node(&self, cluster: usize) -> &BasisNode<T> {
        &self.nodes[cluster]
    }

    pub(super) fn project(&self, cluster: usize, a: MatRef<'_, T>) -> Mat<T> {
        match &self.nodes[cluster] {
            BasisNode::Leaf(v) => {
                let rank = v.cols();
                let mut out = Mat::zeros(rank, a.cols());
                if rank > 0 && a.cols() > 0 {
                    gemm_conj(out.as_mut(), false, v.as_ref().t(), a, T::one());
                }
                out
            }
            BasisNode::Transfer {
                matrix,
                left_rank,
                right_rank,
            } => {
                let rank = matrix.cols();
                if rank == 0 || a.cols() == 0 {
                    return Mat::zeros(rank, a.cols());
                }
                let Some((c0, c1)) = self.tree.clusters()[cluster].children else {
                    return Mat::zeros(rank, a.cols());
                };
                let len0 = self.tree.clusters()[c0].len;
                let (a0, a1) = a.split_rows(len0);
                let p0 = self.project(c0, a0);
                let p1 = self.project(c1, a1);
                let mut out = Mat::zeros(rank, a.cols());
                let (e0, e1) = matrix.as_ref().split_rows(*left_rank);
                debug_assert_eq!(e1.rows(), *right_rank);
                if *left_rank > 0 {
                    gemm_conj(out.as_mut(), false, e0.t(), p0.as_ref(), T::one());
                }
                if *right_rank > 0 {
                    gemm_conj(out.as_mut(), *left_rank > 0, e1.t(), p1.as_ref(), T::one());
                }
                out
            }
        }
    }

    #[cfg(test)]
    pub(super) fn expand(&self, cluster: usize) -> Mat<T> {
        match &self.nodes[cluster] {
            BasisNode::Leaf(v) => v.clone(),
            BasisNode::Transfer {
                matrix,
                left_rank,
                right_rank,
            } => {
                let rank = matrix.cols();
                let info = self.tree.clusters()[cluster];
                let Some((c0, c1)) = info.children else {
                    return Mat::zeros(info.len, rank);
                };
                let v0 = self.expand(c0);
                let v1 = self.expand(c1);
                let (e0, e1) = matrix.as_ref().split_rows(*left_rank);
                debug_assert_eq!(e1.rows(), *right_rank);
                let mut out = Mat::zeros(info.len, rank);
                let (top, bot) = out.as_mut().split_rows(v0.rows());
                if *left_rank > 0 && rank > 0 {
                    gemm(top, false, v0.as_ref(), e0, T::one());
                }
                if *right_rank > 0 && rank > 0 {
                    gemm(bot, false, v1.as_ref(), e1, T::one());
                }
                out
            }
        }
    }

    pub(super) fn eval_rows(&self, cluster: usize, hits: &[super::access::At]) -> Mat<T> {
        let rank = self.rank(cluster);
        let mut out = Mat::zeros(hits.len(), rank);
        if hits.is_empty() || rank == 0 {
            return out;
        }
        match &self.nodes[cluster] {
            BasisNode::Leaf(v) => {
                let start = self.tree.clusters()[cluster].start;
                for (i, &(pos, _)) in hits.iter().enumerate() {
                    let local = pos - start;
                    for k in 0..rank {
                        out[(i, k)] = v[(local, k)];
                    }
                }
            }
            BasisNode::Transfer {
                matrix,
                left_rank,
                right_rank,
            } => {
                let Some((c0, c1)) = self.tree.clusters()[cluster].children else {
                    return out;
                };
                let mid = self.tree.clusters()[c1].start;
                let split = hits.partition_point(|&(pos, _)| pos < mid);
                let (h0, h1) = hits.split_at(split);
                let (e0, e1) = matrix.as_ref().split_rows(*left_rank);
                let (top, bot) = out.as_mut().split_rows(split);
                if !h0.is_empty() && *left_rank > 0 {
                    let v0 = self.eval_rows(c0, h0);
                    gemm(top, false, v0.as_ref(), e0, T::one());
                }
                if !h1.is_empty() && *right_rank > 0 {
                    let v1 = self.eval_rows(c1, h1);
                    gemm(bot, false, v1.as_ref(), e1, T::one());
                }
            }
        }
        out
    }

    pub(super) fn eval_row(
        &self,
        target: usize,
        pos: usize,
        leaf: usize,
        parents: &[usize],
        buf_a: &mut [T],
        buf_b: &mut [T],
    ) -> usize {
        let info = self.tree.clusters()[leaf];
        let mut cur_len = 0usize;
        let mut cur_in_a = true;
        if let BasisNode::Leaf(v) = &self.nodes[leaf] {
            let local_row = pos - info.start;
            cur_len = v.cols();
            for (j, slot) in buf_a.iter_mut().take(cur_len).enumerate() {
                *slot = v[(local_row, j)];
            }
        }
        let mut node = leaf;
        while node != target {
            let parent = parents[node];
            let Some((c0, _)) = self.tree.clusters()[parent].children else {
                break;
            };
            let is_left = node == c0;
            let (src, dst): (&[T], &mut [T]) = if cur_in_a {
                (&buf_a[..cur_len], buf_b)
            } else {
                (&buf_b[..cur_len], buf_a)
            };
            let mut next_len = 0usize;
            if let BasisNode::Transfer {
                matrix,
                left_rank,
                right_rank,
            } = &self.nodes[parent]
            {
                let (row_off, len) = if is_left {
                    (0, *left_rank)
                } else {
                    (*left_rank, *right_rank)
                };
                next_len = matrix.cols();
                for (j, slot) in dst.iter_mut().take(next_len).enumerate() {
                    let col = &matrix.col(j)[row_off..row_off + len];
                    let mut sum = T::zero();
                    for (&val, &entry) in src.iter().zip(col) {
                        sum = sum + val * entry;
                    }
                    *slot = sum;
                }
            }
            cur_len = next_len;
            cur_in_a = !cur_in_a;
            node = parent;
        }
        if !cur_in_a {
            buf_a[..cur_len].copy_from_slice(&buf_b[..cur_len]);
        }
        cur_len
    }

    pub(super) fn forward_leaf_into(&self, cluster: usize, x_c: MatRef<'_, T>, out: MatMut<'_, T>) {
        if let BasisNode::Leaf(v) = &self.nodes[cluster] {
            if v.cols() > 0 && x_c.cols() > 0 {
                gemm(out, false, v.as_ref().t(), x_c, T::one());
            }
        }
    }

    pub(super) fn forward_transfer_into(
        &self,
        cluster: usize,
        x0: MatRef<'_, T>,
        x1: MatRef<'_, T>,
        mut out: MatMut<'_, T>,
    ) {
        if let BasisNode::Transfer {
            matrix,
            left_rank,
            right_rank,
        } = &self.nodes[cluster]
        {
            if matrix.cols() == 0 || x0.cols() == 0 {
                return;
            }
            let (e0, e1) = matrix.as_ref().split_rows(*left_rank);
            if *left_rank > 0 {
                gemm(out.rb_mut(), false, e0.t(), x0, T::one());
            }
            if *right_rank > 0 {
                gemm(out, *left_rank > 0, e1.t(), x1, T::one());
            }
        }
    }

    pub(super) fn forward<'a>(&'a self, x_ordered: MatRef<'_, T>) -> BasisBuf<'a, T> {
        let cols = x_ordered.cols();
        let mut x_hat = BasisBuf::zeros(self, cols);
        let clusters = self.tree.clusters();

        for level in self.levels.iter().rev() {
            let level_flops: f64 = level
                .iter()
                .map(|&c| (self.nodes[c].stored() * cols) as f64)
                .sum();
            let mut results: Vec<Mat<T>> = level
                .iter()
                .map(|&c| Mat::zeros(self.nodes[c].rank(), cols))
                .collect();
            let work = Work::of(level_flops, APPLY_RATE.of::<T>());
            chunks_mut(&mut results, 1, work, |first, part| {
                for (offset, dst) in part.iter_mut().enumerate() {
                    let c = level[first + offset];
                    let info = clusters[c];
                    match info.children {
                        None => self.forward_leaf_into(
                            c,
                            x_ordered.sub(info.start, info.len, 0, cols),
                            dst.as_mut(),
                        ),
                        Some((c0, c1)) => self.forward_transfer_into(
                            c,
                            x_hat.slot(c0),
                            x_hat.slot(c1),
                            dst.as_mut(),
                        ),
                    }
                }
            });
            for (&c, mat) in level.iter().zip(&results) {
                x_hat.slot_slice_mut(c).copy_from_slice(mat.col_major());
            }
        }
        x_hat
    }

    pub(super) fn backward_transfer_add(
        &self,
        cluster: usize,
        parent: MatRef<'_, T>,
        mut left: MatMut<'_, T>,
        mut right: MatMut<'_, T>,
    ) {
        let cols = parent.cols();
        if cols == 0 {
            return;
        }
        if let BasisNode::Transfer {
            matrix,
            left_rank,
            right_rank,
        } = &self.nodes[cluster]
        {
            if matrix.cols() == 0 {
                return;
            }
            let (e0, e1) = matrix.as_ref().split_rows(*left_rank);
            if *left_rank > 0 {
                gemm(left.rb_mut(), true, e0, parent, T::one());
            }
            if *right_rank > 0 {
                gemm(right.rb_mut(), true, e1, parent, T::one());
            }
        }
    }

    pub(super) fn backward_leaf_add(
        &self,
        cluster: usize,
        y_hat_c: MatRef<'_, T>,
        y_c: MatMut<'_, T>,
    ) {
        if y_hat_c.cols() == 0 {
            return;
        }
        if let BasisNode::Leaf(v) = &self.nodes[cluster] {
            if v.cols() > 0 {
                gemm(y_c, true, v.as_ref(), y_hat_c, T::one());
            }
        }
    }

    pub(super) fn backward_add(&self, y_hat: &mut BasisBuf<'_, T>, mut y_ordered: MatMut<'_, T>) {
        let cols = y_ordered.cols();
        let clusters = self.tree.clusters();

        for level in &self.levels {
            for &c in level {
                let Some((c0, c1)) = clusters[c].children else {
                    continue;
                };
                if self.nodes[c].rank() == 0 || cols == 0 {
                    continue;
                }
                let (parent, mut y0, mut y1) = y_hat.split_parent_children(c, c0, c1);
                self.backward_transfer_add(c, parent.rb(), y0.rb_mut(), y1.rb_mut());
            }
        }

        let mut slices: Vec<(usize, MatMut<'_, T>)> = Vec::with_capacity(self.leaf_order.len());
        let mut rest = y_ordered.rb_mut();
        let mut cursor = 0usize;
        for &c in &self.leaf_order {
            let info = clusters[c];
            if info.start > cursor {
                let (_, after) = rest.split_rows(info.start - cursor);
                rest = after;
                cursor = info.start;
            }
            let (slice, after) = rest.split_rows(info.len);
            slices.push((c, slice));
            rest = after;
            cursor += info.len;
        }
        let leaf_flops: f64 = slices
            .iter()
            .map(|(c, _)| (self.nodes[*c].stored() * cols) as f64)
            .sum();
        let work = Work::of(leaf_flops, APPLY_RATE.of::<T>());
        chunks_mut(&mut slices, 1, work, |_, part| {
            for (c, slice) in part {
                self.backward_leaf_add(*c, y_hat.slot(*c), slice.rb_mut());
            }
        });
    }
}
