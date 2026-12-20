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

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

static NEXT_BASIS_ID: AtomicU64 = AtomicU64::new(1);

fn next_basis_id() -> u64 {
    NEXT_BASIS_ID.fetch_add(1, Ordering::Relaxed)
}

use crate::constants::COUPLING_SCHEDULE_MIN_SCALARS;
use crate::dense::mat::{gemm, gemm_conj, norm, Mat, MatMut, MatRef};
use crate::dense::qr::{Bound, Qr};
use crate::dense::svd::svd_left;
use crate::error::RslabError;
use crate::scalar::Scalar;
use rspool::{chunks_mut, map, threads, Work};

use super::coupling::{coupling_gram_weight, FarBlock};
use super::low_rank::{with_scalar_scratch, LowRank};
use super::matrix::{APPLY_RATE, COPY_RATE};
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
    core: SubtreeBasis<T>,
    subtree_end: Option<Vec<usize>>,
    max_rank: usize,
    forward_scratch_ranks: usize,
}

#[derive(Clone)]
enum SlotLayout<'a> {
    Full {
        offsets: &'a [usize],
        base_rank: usize,
    },
    Indexed {
        index: &'a SubtreeIndex,
        offsets: &'a [usize],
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
            SlotLayout::Indexed { index, offsets } => {
                let Some(local) = index.get(cluster) else {
                    return (0, 0);
                };
                (offsets[local], offsets[local + 1])
            }
            SlotLayout::Compact { clusters, offsets } => {
                let Ok(idx) = clusters.binary_search(&cluster) else {
                    unreachable!("cluster present in subtree buffer");
                };
                (offsets[idx], offsets[idx + 1])
            }
        }
    }
}

fn zero_slice<T: Scalar>(data: &mut [T]) {
    if data.len() >= COUPLING_SCHEDULE_MIN_SCALARS {
        let work = Work::of(data.len() as f64, COPY_RATE.of::<T>());
        chunks_mut(data, 1, work, |_, part| part.fill(T::zero()));
    } else {
        data.fill(T::zero());
    }
}

enum BufData<'a, T> {
    Owned(Vec<T>),
    Borrowed(&'a mut [T]),
}

impl<T> BufData<'_, T> {
    fn as_slice(&self) -> &[T] {
        match self {
            BufData::Owned(v) => v,
            BufData::Borrowed(s) => s,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            BufData::Owned(v) => v,
            BufData::Borrowed(s) => s,
        }
    }
}

pub(super) struct BasisBuf<'a, T> {
    data: BufData<'a, T>,
    layout: SlotLayout<'a>,
    cols: usize,
}

impl<'a, T: Scalar> BasisBuf<'a, T> {
    pub(super) fn zeros(basis: &'a ClusterBasis<T>, cols: usize) -> Self {
        let total = basis.total_rank();
        BasisBuf {
            data: BufData::Owned(vec![T::zero(); total * cols]),
            layout: SlotLayout::Full {
                offsets: &basis.core.offsets,
                base_rank: 0,
            },
            cols,
        }
    }

    pub(super) fn from_slice_for_core(
        core: &'a SubtreeBasis<T>,
        cols: usize,
        buf: &'a mut [T],
        zero_fill: bool,
    ) -> Self {
        let need = core.total_rank() * cols;
        let data = &mut buf[..need];
        if zero_fill {
            zero_slice(data);
        }
        let layout = match core.index {
            SubtreeIndex::Contiguous { base: 0, .. } => SlotLayout::Full {
                offsets: &core.offsets,
                base_rank: 0,
            },
            _ => SlotLayout::Indexed {
                index: &core.index,
                offsets: &core.offsets,
            },
        };
        BasisBuf {
            data: BufData::Borrowed(data),
            layout,
            cols,
        }
    }

    pub(super) fn reuse_for<'b>(
        self,
        basis: &'b ClusterBasis<T>,
        cols: usize,
        zero_fill: bool,
    ) -> BasisBuf<'b, T> {
        let mut data = match self.data {
            BufData::Owned(v) => v,
            BufData::Borrowed(_) => Vec::new(),
        };
        let need = basis.total_rank() * cols;
        if data.len() >= need {
            data.truncate(need);
            if zero_fill {
                zero_slice(&mut data);
            }
        } else {
            if zero_fill {
                zero_slice(&mut data);
            }
            data.resize(need, T::zero());
        }
        BasisBuf {
            data: BufData::Owned(data),
            layout: SlotLayout::Full {
                offsets: &basis.core.offsets,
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
            let base_rank = basis.core.offsets[root];
            let total = basis.core.offsets[end] - base_rank;
            return BasisBuf {
                data: BufData::Owned(vec![T::zero(); total * cols]),
                layout: SlotLayout::Full {
                    offsets: &basis.core.offsets,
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
            data: BufData::Owned(vec![T::zero(); total * cols]),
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
        let data = self.data.as_slice();
        MatRef::from_col_major(&data[r0 * self.cols..r1 * self.cols], rows, self.cols)
    }

    pub(super) fn slot_mut(&mut self, cluster: usize) -> MatMut<'_, T> {
        let (r0, r1) = self.layout.rank_range(cluster);
        let rows = r1 - r0;
        let cols = self.cols;
        let data = self.data.as_mut_slice();
        MatMut::from_col_major(&mut data[r0 * cols..r1 * cols], rows, cols)
    }

    pub(super) fn slot_slice(&self, cluster: usize) -> &[T] {
        let (r0, r1) = self.layout.rank_range(cluster);
        &self.data.as_slice()[r0 * self.cols..r1 * self.cols]
    }

    pub(super) fn slot_slice_mut(&mut self, cluster: usize) -> &mut [T] {
        let (r0, r1) = self.layout.rank_range(cluster);
        let cols = self.cols;
        &mut self.data.as_mut_slice()[r0 * cols..r1 * cols]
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
        let swapped = a0 > b0;
        let ((l0, l1), (h0, h1)) = if swapped {
            ((b0, b1), (a0, a1))
        } else {
            ((a0, a1), (b0, b1))
        };
        let (_, rest) = self.data.as_mut_slice().split_at_mut(p0 * cols);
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

pub(super) fn gram_factor<T: Scalar>(rows: usize, blocks: &[MatRef<'_, T>]) -> Mat<T> {
    let total_cols: usize = blocks.iter().map(|b| b.cols()).sum();
    if rows == 0 || total_cols == 0 {
        return Mat::zeros(rows, 0);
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
        return Mat::zeros(rows, 0);
    }
    Mat::from_fn(rows, r_rows, |i, j| acc_r[(j, i)].conj())
}

pub(super) fn orthonormal_basis<T: Scalar>(
    rows: usize,
    blocks: &[MatRef<'_, T>],
    bound: Bound,
) -> Result<Mat<T>, RslabError> {
    let r_adj = gram_factor(rows, blocks);
    if r_adj.cols() == 0 {
        return Ok(Mat::zeros(rows, 0));
    }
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
        let inv = 1.0 / scale;
        if !inv.is_finite() {
            return None;
        }
        let inv_t = T::from_real(inv);
        for entry in sample.col_major_mut() {
            *entry = *entry * inv_t;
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

#[derive(Clone, Debug)]
pub(super) enum SubtreeIndex {
    Contiguous { base: usize, len: usize },
    Map(HashMap<usize, usize>),
}

type SubtreeLayout = (
    SubtreeIndex,
    Vec<Vec<(usize, usize)>>,
    Vec<(usize, usize, usize)>,
);
type MergedBases<T> = (ClusterBasis<T>, Vec<Vec<Mat<T>>>);
type ClusterMerge<T> = (usize, BasisNode<T>, Vec<(usize, usize, Mat<T>)>);

impl SubtreeIndex {
    fn of_subtree(tree: &ClusterTree, root: usize) -> SubtreeLayout {
        let clusters = tree.clusters();
        if clusters.is_empty() {
            return (
                SubtreeIndex::Contiguous { base: 0, len: 0 },
                Vec::new(),
                Vec::new(),
            );
        }
        let root_start = clusters[root].start;
        let index = if root == 0 {
            SubtreeIndex::Contiguous {
                base: 0,
                len: clusters.len(),
            }
        } else {
            let mut order = Vec::new();
            let mut stack = vec![root];
            while let Some(c) = stack.pop() {
                order.push(c);
                if let Some((c0, c1)) = clusters[c].children {
                    stack.push(c1);
                    stack.push(c0);
                }
            }
            let contiguous = order.iter().enumerate().all(|(i, &c)| c == root + i);
            if contiguous {
                SubtreeIndex::Contiguous {
                    base: root,
                    len: order.len(),
                }
            } else {
                let mut map = HashMap::with_capacity(order.len());
                for (i, &c) in order.iter().enumerate() {
                    map.insert(c, i);
                }
                SubtreeIndex::Map(map)
            }
        };
        let mut levels: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut leaves: Vec<(usize, usize, usize)> = Vec::new();
        let mut current = vec![(root, index.get(root).unwrap_or(0))];
        while !current.is_empty() {
            let mut next = Vec::new();
            for &(c, local) in &current {
                let info = clusters[c];
                if let Some((c0, c1)) = info.children {
                    next.push((c0, index.get(c0).unwrap_or(0)));
                    next.push((c1, index.get(c1).unwrap_or(0)));
                } else {
                    leaves.push((c, local, info.start - root_start));
                }
            }
            levels.push(current);
            current = next;
        }
        leaves.sort_unstable_by_key(|&(_, _, off)| off);
        (index, levels, leaves)
    }

    pub(super) fn len(&self) -> usize {
        match self {
            SubtreeIndex::Contiguous { len, .. } => *len,
            SubtreeIndex::Map(map) => map.len(),
        }
    }

    pub(super) fn get(&self, global_c: usize) -> Option<usize> {
        match self {
            SubtreeIndex::Contiguous { base, len } => {
                (global_c >= *base && global_c < *base + *len).then(|| global_c - *base)
            }
            SubtreeIndex::Map(map) => map.get(&global_c).copied(),
        }
    }
}

struct SampleSource<'a, T> {
    raw: &'a [RawFar<T>],
    by_local: &'a [Vec<(usize, bool)>],
    index: &'a SubtreeIndex,
    weight: BasisWeight,
}

impl<T: Scalar> SampleSource<'_, T> {
    fn materialize(&self, local: usize) -> Vec<Mat<T>> {
        let mut out = Vec::with_capacity(self.by_local[local].len());
        for &(idx, use_v) in &self.by_local[local] {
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
    let local_id = source.index.get(cluster).ok_or_else(|| {
        RslabError::InvalidInput("cluster outside subtree basis index".to_string())
    })?;
    let local = source.materialize(local_id);
    let n_local = local.len();
    let n_all = n_local + inherited.len();

    let Some((c0, c1)) = info.children else {
        if n_all == 0 {
            let _ = out[local_id].set(BasisNode::Leaf(Mat::zeros(info.len, 0)));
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
        let _ = out[local_id].set(BasisNode::Leaf(basis));
        return Ok(projected);
    };

    let l0 = source.index.get(c0).ok_or_else(|| {
        RslabError::InvalidInput("left child outside subtree basis index".to_string())
    })?;
    let l1 = source.index.get(c1).ok_or_else(|| {
        RslabError::InvalidInput("right child outside subtree basis index".to_string())
    })?;

    if n_all == 0 {
        let _ = build_children(
            tree,
            source,
            bound,
            [(c0, &[]), (c1, &[])],
            out,
            parallel_depth,
        )?;
        let left_rank = out[l0].get().map_or(0, BasisNode::rank);
        let right_rank = out[l1].get().map_or(0, BasisNode::rank);
        let _ = out[local_id].set(BasisNode::Transfer {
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

    let left_rank = out[l0].get().map_or(0, BasisNode::rank);
    let right_rank = out[l1].get().map_or(0, BasisNode::rank);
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

    let _ = out[local_id].set(BasisNode::Transfer {
        matrix: transfer,
        left_rank,
        right_rank,
    });
    Ok(projected)
}

pub(super) fn scale_bound(bound: Bound, height: usize) -> Bound {
    let scale = (2.0 * height.max(1) as f64).sqrt();
    match bound {
        Bound::Relative(tol) => Bound::Relative(tol / scale),
        Bound::Absolute(eps) => Bound::Absolute(eps / scale),
    }
}

fn collect_basis_nodes<T: Scalar>(
    slots: Vec<OnceLock<BasisNode<T>>>,
) -> Result<Vec<BasisNode<T>>, RslabError> {
    let mut nodes = Vec::with_capacity(slots.len());
    for slot in slots {
        let node = slot.into_inner().ok_or_else(|| {
            RslabError::InvalidInput("cluster basis did not visit every cluster".to_string())
        })?;
        nodes.push(node);
    }
    Ok(nodes)
}

fn accumulate_transfer_inner<T: Scalar>(
    e_l: MatRef<'_, T>,
    g_child: MatRef<'_, T>,
    e_r: MatRef<'_, T>,
    accumulate: bool,
    out: MatMut<'_, T>,
) {
    super::coupling::gemm_chain_3(e_l.t(), g_child, e_r, T::one(), accumulate, out);
}

fn forward_leaf_node<T: Scalar>(node: &BasisNode<T>, x_c: MatRef<'_, T>, out: MatMut<'_, T>) {
    if let BasisNode::Leaf(v) = node {
        if v.cols() > 0 && x_c.cols() > 0 {
            gemm(out, false, v.as_ref().t(), x_c, T::one());
        }
    }
}

fn forward_transfer_node<T: Scalar>(
    node: &BasisNode<T>,
    x0: MatRef<'_, T>,
    x1: MatRef<'_, T>,
    mut out: MatMut<'_, T>,
) {
    if let BasisNode::Transfer {
        matrix,
        left_rank,
        right_rank,
    } = node
    {
        if matrix.cols() == 0 || x0.cols() == 0 {
            return;
        }
        if *left_rank == 0 && *right_rank == 0 {
            out.fill(T::zero());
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

fn backward_transfer_node<T: Scalar>(
    node: &BasisNode<T>,
    parent: MatRef<'_, T>,
    mut left: MatMut<'_, T>,
    mut right: MatMut<'_, T>,
) {
    if parent.cols() == 0 {
        return;
    }
    if let BasisNode::Transfer {
        matrix,
        left_rank,
        right_rank,
    } = node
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

fn backward_leaf_node<T: Scalar>(node: &BasisNode<T>, y_hat_c: MatRef<'_, T>, y_c: MatMut<'_, T>) {
    if y_hat_c.cols() == 0 {
        return;
    }
    if let BasisNode::Leaf(v) = node {
        if v.cols() > 0 {
            gemm(y_c, true, v.as_ref(), y_hat_c, T::one());
        }
    }
}

impl<T: Scalar> ClusterBasis<T> {
    pub(super) fn from_core(tree: ClusterTree, core: SubtreeBasis<T>) -> Self {
        let subtree_end = compute_preorder_ends(&tree);
        let max_rank = core.nodes.iter().map(BasisNode::rank).max().unwrap_or(0);
        let clusters = tree.clusters();
        let forward_scratch_ranks = core
            .levels
            .iter()
            .map(|level| {
                level
                    .iter()
                    .filter(|&&(c, _)| clusters[c].children.is_some())
                    .map(|&(_, local)| core.nodes[local].rank())
                    .sum::<usize>()
            })
            .max()
            .unwrap_or(0);
        ClusterBasis {
            id: next_basis_id(),
            tree,
            core,
            subtree_end,
            max_rank,
            forward_scratch_ranks,
        }
    }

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
            return Ok(Self::from_core(
                tree.clone(),
                SubtreeBasis::from_full_nodes(&tree, Vec::new()),
            ));
        }
        let depth = (threads().next_power_of_two().trailing_zeros() as usize) + 1;
        let layout = SubtreeIndex::of_subtree(&tree, 0);
        let core =
            SubtreeBasis::build_from_grouped(&tree, 0, layout, raw, by_cluster, opts, None, depth)?;
        Ok(Self::from_core(tree, core))
    }

    pub(super) fn id(&self) -> u64 {
        self.id
    }

    pub(super) fn total_rank(&self) -> usize {
        self.core.total_rank()
    }

    pub(super) fn forward_scratch_ranks(&self) -> usize {
        self.forward_scratch_ranks
    }

    /// The underlying [`ClusterTree`].
    pub fn tree(&self) -> &ClusterTree {
        &self.tree
    }

    /// The basis rank `k_t` of `cluster`.
    pub fn rank(&self, cluster: usize) -> usize {
        self.core.nodes[cluster].rank()
    }

    /// The largest basis rank across all clusters.
    pub fn max_rank(&self) -> usize {
        self.max_rank
    }

    /// Total number of scalars stored across all leaf bases and transfer
    /// matrices.
    pub fn stored(&self) -> usize {
        self.core.nodes.iter().map(BasisNode::stored).sum()
    }

    /// Total bytes occupied by all leaf bases and transfer matrices.
    pub fn bytes(&self) -> usize {
        self.stored() * std::mem::size_of::<T>()
    }

    /// Returns the column-major leaf basis matrix `V_t` (`rows x cols`) if
    /// `cluster` is a leaf.
    pub fn leaf(&self, cluster: usize) -> Option<(&[T], usize, usize)> {
        match self.core.nodes.get(cluster)? {
            BasisNode::Leaf(v) => Some((v.col_major(), v.rows(), v.cols())),
            BasisNode::Transfer { .. } => None,
        }
    }

    /// Returns the column-major transfer matrix `E_t` (`rows x cols`) if
    /// `cluster` is an internal node.
    pub fn transfer(&self, cluster: usize) -> Option<(&[T], usize, usize)> {
        match self.core.nodes.get(cluster)? {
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
            core: self.core.demoted(),
            subtree_end: self.subtree_end.clone(),
            max_rank: self.max_rank,
            forward_scratch_ranks: self.forward_scratch_ranks,
        }
    }

    pub(super) fn project(&self, cluster: usize, a: MatRef<'_, T>) -> Mat<T> {
        self.core.project(&self.tree, cluster, a)
    }

    pub(super) fn expand(&self, cluster: usize) -> Mat<T> {
        self.core.expand(&self.tree, cluster)
    }

    pub(super) fn apply_cluster(&self, cluster: usize, x: MatRef<'_, T>) -> Mat<T> {
        self.core.apply_cluster(&self.tree, cluster, x)
    }

    pub(super) fn eval_rows(&self, cluster: usize, hits: &[super::access::At]) -> Mat<T> {
        let rank = self.rank(cluster);
        let mut out = Mat::zeros(hits.len(), rank);
        if hits.is_empty() || rank == 0 {
            return out;
        }
        match &self.core.nodes[cluster] {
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
        if let BasisNode::Leaf(v) = &self.core.nodes[leaf] {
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
            } = &self.core.nodes[parent]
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
        forward_leaf_node(&self.core.nodes[cluster], x_c, out);
    }

    pub(super) fn forward_transfer_into(
        &self,
        cluster: usize,
        x0: MatRef<'_, T>,
        x1: MatRef<'_, T>,
        out: MatMut<'_, T>,
    ) {
        forward_transfer_node(&self.core.nodes[cluster], x0, x1, out);
    }

    pub(super) fn forward<'a>(&'a self, x_ordered: MatRef<'_, T>) -> BasisBuf<'a, T> {
        let cols = x_ordered.cols();
        let mut x_hat = BasisBuf::zeros(self, cols);
        if self.total_rank() == 0 || cols == 0 {
            return x_hat;
        }
        let clusters = self.tree.clusters();

        if !self.core.leaves.is_empty() {
            let mut leaf_ids: Vec<usize> = self.core.leaves.iter().map(|&(c, _, _)| c).collect();
            leaf_ids.sort_unstable();
            let leaf_flops: f64 = leaf_ids
                .iter()
                .map(|&c| (self.core.nodes[c].stored() * cols) as f64)
                .sum();
            let mut leaf_slots = x_hat.split_sorted_clusters(&leaf_ids);
            let work = Work::of(leaf_flops, APPLY_RATE.of::<T>());
            chunks_mut(&mut leaf_slots, 1, work, |first, part| {
                for (offset, dst) in part.iter_mut().enumerate() {
                    let c = leaf_ids[first + offset];
                    let info = clusters[c];
                    self.forward_leaf_into(
                        c,
                        x_ordered.sub(info.start, info.len, 0, cols),
                        dst.rb_mut(),
                    );
                }
            });
        }

        if self.forward_scratch_ranks > 0 {
            let mut scratch = vec![T::zero(); self.forward_scratch_ranks * cols];
            let mut internal: Vec<(usize, usize, usize)> = Vec::new();
            for level in self.core.levels.iter().rev() {
                internal.clear();
                let mut level_flops = 0.0_f64;
                for &(c, _) in level {
                    if let Some((c0, c1)) = clusters[c].children {
                        internal.push((c, c0, c1));
                        level_flops += (self.core.nodes[c].stored() * cols) as f64;
                    }
                }
                if internal.is_empty() {
                    continue;
                }
                {
                    let mut slots: Vec<MatMut<'_, T>> = Vec::with_capacity(internal.len());
                    let mut rest = scratch.as_mut_slice();
                    for &(c, _, _) in &internal {
                        let rank = self.core.nodes[c].rank();
                        let (part, after) = rest.split_at_mut(rank * cols);
                        slots.push(MatMut::from_col_major(part, rank, cols));
                        rest = after;
                    }
                    let work = Work::of(level_flops, APPLY_RATE.of::<T>());
                    chunks_mut(&mut slots, 1, work, |first, part| {
                        for (offset, dst) in part.iter_mut().enumerate() {
                            let (c, c0, c1) = internal[first + offset];
                            self.forward_transfer_into(
                                c,
                                x_hat.slot(c0),
                                x_hat.slot(c1),
                                dst.rb_mut(),
                            );
                        }
                    });
                }
                let mut cursor = 0usize;
                for &(c, _, _) in &internal {
                    let len = self.core.nodes[c].rank() * cols;
                    x_hat
                        .slot_slice_mut(c)
                        .copy_from_slice(&scratch[cursor..cursor + len]);
                    cursor += len;
                }
            }
        }
        x_hat
    }

    pub(super) fn backward_transfer_add(
        &self,
        cluster: usize,
        parent: MatRef<'_, T>,
        left: MatMut<'_, T>,
        right: MatMut<'_, T>,
    ) {
        backward_transfer_node(&self.core.nodes[cluster], parent, left, right);
    }

    pub(super) fn backward_leaf_add(
        &self,
        cluster: usize,
        y_hat_c: MatRef<'_, T>,
        y_c: MatMut<'_, T>,
    ) {
        backward_leaf_node(&self.core.nodes[cluster], y_hat_c, y_c);
    }

    pub(super) fn backward_add(&self, y_hat: &mut BasisBuf<'_, T>, mut y_ordered: MatMut<'_, T>) {
        let cols = y_ordered.cols();
        let clusters = self.tree.clusters();

        for level in &self.core.levels {
            for &(c, _) in level {
                let Some((c0, c1)) = clusters[c].children else {
                    continue;
                };
                if self.core.nodes[c].rank() == 0 || cols == 0 {
                    continue;
                }
                let (parent, mut y0, mut y1) = y_hat.split_parent_children(c, c0, c1);
                self.backward_transfer_add(c, parent.rb(), y0.rb_mut(), y1.rb_mut());
            }
        }

        let mut slices: Vec<(usize, MatMut<'_, T>)> = Vec::with_capacity(self.core.leaves.len());
        let mut rest = y_ordered.rb_mut();
        let mut cursor = 0usize;
        for &(c, _, _) in &self.core.leaves {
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
            .map(|(c, _)| (self.core.nodes[*c].stored() * cols) as f64)
            .sum();
        let work = Work::of(leaf_flops, APPLY_RATE.of::<T>());
        chunks_mut(&mut slices, 1, work, |_, part| {
            for (c, slice) in part {
                self.backward_leaf_add(*c, y_hat.slot(*c), slice.rb_mut());
            }
        });
    }

    pub(super) fn subtree_stored(&self, cluster: usize) -> usize {
        if let Some(end) = self.subtree_end.as_ref().map(|ends| ends[cluster]) {
            self.core.nodes[cluster..end]
                .iter()
                .map(BasisNode::stored)
                .sum()
        } else {
            let mut sum = 0usize;
            let mut stack = vec![cluster];
            let clusters = self.tree.clusters();
            while let Some(c) = stack.pop() {
                sum += self.core.nodes[c].stored();
                if let Some((c0, c1)) = clusters[c].children {
                    stack.push(c0);
                    stack.push(c1);
                }
            }
            sum
        }
    }
}

fn compute_cluster_scratch_ranks<T: Scalar>(
    tree: &ClusterTree,
    index: &SubtreeIndex,
    nodes: &[BasisNode<T>],
    levels: &[Vec<(usize, usize)>],
) -> Vec<usize> {
    let clusters = tree.clusters();
    let mut scratch = vec![0usize; nodes.len()];
    for level in levels.iter().rev() {
        for &(c, local) in level {
            if let (
                Some((c0, c1)),
                BasisNode::Transfer {
                    left_rank,
                    right_rank,
                    ..
                },
            ) = (clusters[c].children, &nodes[local])
            {
                let child_max = index
                    .get(c0)
                    .map_or(0, |l0| scratch[l0])
                    .max(index.get(c1).map_or(0, |l1| scratch[l1]));
                scratch[local] = left_rank + right_rank + child_max;
            }
        }
    }
    scratch
}

#[derive(Clone, Debug)]
pub(super) struct SubtreeBasis<T: Scalar> {
    index: SubtreeIndex,
    nodes: Vec<BasisNode<T>>,
    offsets: Vec<usize>,
    levels: Vec<Vec<(usize, usize)>>,
    leaves: Vec<(usize, usize, usize)>,
    cluster_scratch_ranks: Vec<usize>,
}

impl<T: Scalar> SubtreeBasis<T> {
    pub(super) fn empty(tree: &ClusterTree) -> Self {
        let nodes = tree
            .clusters()
            .iter()
            .map(|c| BasisNode::Leaf(Mat::zeros(c.len, 0)))
            .collect();
        Self::from_full_nodes(tree, nodes)
    }

    pub(super) fn from_full_nodes(tree: &ClusterTree, nodes: Vec<BasisNode<T>>) -> Self {
        let (index, levels, leaves) = SubtreeIndex::of_subtree(tree, 0);
        let offsets = compute_offsets(&nodes);
        let cluster_scratch_ranks = compute_cluster_scratch_ranks(tree, &index, &nodes, &levels);
        SubtreeBasis {
            index,
            nodes,
            offsets,
            levels,
            leaves,
            cluster_scratch_ranks,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_from_grouped(
        tree: &ClusterTree,
        root: usize,
        (index, levels, leaves): SubtreeLayout,
        raw: &[RawFar<T>],
        by_local: &[Vec<(usize, bool)>],
        opts: &H2Options,
        height_hint: Option<usize>,
        parallel_depth: usize,
    ) -> Result<Self, RslabError> {
        let m_sub = index.len();
        let height = height_hint.unwrap_or(levels.len());
        let level_bound = scale_bound(opts.basis_bound, height);
        let source = SampleSource {
            raw,
            by_local,
            index: &index,
            weight: opts.weight,
        };
        let slots: Vec<OnceLock<BasisNode<T>>> = (0..m_sub).map(|_| OnceLock::new()).collect();
        let _ = build_subtree(
            tree,
            &source,
            level_bound,
            root,
            &[],
            &slots,
            parallel_depth,
        )?;
        let nodes = collect_basis_nodes(slots)?;
        let offsets = compute_offsets(&nodes);
        let cluster_scratch_ranks = compute_cluster_scratch_ranks(tree, &index, &nodes, &levels);
        Ok(SubtreeBasis {
            index,
            nodes,
            offsets,
            levels,
            leaves,
            cluster_scratch_ranks,
        })
    }

    pub(super) fn build_from_blocks(
        tree: &ClusterTree,
        root: usize,
        raw: &[RawFar<T>],
        use_col: bool,
        opts: &H2Options,
        height_hint: Option<usize>,
        parallel_depth: usize,
    ) -> Result<Self, RslabError> {
        let layout = SubtreeIndex::of_subtree(tree, root);
        let m_sub = layout.0.len();
        let mut by_local: Vec<Vec<(usize, bool)>> = (0..m_sub).map(|_| Vec::new()).collect();
        for (idx, item) in raw.iter().enumerate() {
            let c = if use_col { item.col } else { item.row };
            if let Some(local) = layout.0.get(c) {
                by_local[local].push((idx, use_col));
            }
        }
        Self::build_from_grouped(
            tree,
            root,
            layout,
            raw,
            &by_local,
            opts,
            height_hint,
            parallel_depth,
        )
    }

    fn demoted(&self) -> SubtreeBasis<T::Low> {
        SubtreeBasis {
            index: self.index.clone(),
            nodes: self.nodes.iter().map(BasisNode::demoted).collect(),
            offsets: self.offsets.clone(),
            levels: self.levels.clone(),
            leaves: self.leaves.clone(),
            cluster_scratch_ranks: self.cluster_scratch_ranks.clone(),
        }
    }

    pub(super) fn cluster_scratch_ranks(&self, global_c: usize) -> usize {
        self.index
            .get(global_c)
            .map_or(0, |local| self.cluster_scratch_ranks[local])
    }

    pub(super) fn is_full_tree(&self, n_clusters: usize) -> bool {
        matches!(self.index, SubtreeIndex::Contiguous { base: 0, len } if len == n_clusters)
    }

    pub(super) fn local_of(&self, global_c: usize) -> Option<usize> {
        self.index.get(global_c)
    }

    pub(super) fn rank(&self, global_c: usize) -> usize {
        self.index
            .get(global_c)
            .map_or(0, |local| self.nodes[local].rank())
    }

    pub(super) fn stored(&self) -> usize {
        self.nodes.iter().map(BasisNode::stored).sum()
    }

    pub(super) fn total_rank(&self) -> usize {
        self.offsets.last().copied().unwrap_or(0)
    }

    pub(super) fn project(&self, tree: &ClusterTree, global_c: usize, a: MatRef<'_, T>) -> Mat<T> {
        let Some(local) = self.index.get(global_c) else {
            return Mat::zeros(0, a.cols());
        };
        match &self.nodes[local] {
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
                let Some((c0, c1)) = tree.clusters()[global_c].children else {
                    return Mat::zeros(rank, a.cols());
                };
                let len0 = tree.clusters()[c0].len;
                let (a0, a1) = a.split_rows(len0);
                let p0 = self.project(tree, c0, a0);
                let p1 = self.project(tree, c1, a1);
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

    pub(super) fn expand(&self, tree: &ClusterTree, global_c: usize) -> Mat<T> {
        let info = tree.clusters()[global_c];
        let Some(local) = self.index.get(global_c) else {
            return Mat::zeros(info.len, 0);
        };
        match &self.nodes[local] {
            BasisNode::Leaf(v) => v.clone(),
            BasisNode::Transfer {
                matrix,
                left_rank,
                right_rank,
            } => {
                let rank = matrix.cols();
                let Some((c0, c1)) = info.children else {
                    return Mat::zeros(info.len, rank);
                };
                let v0 = self.expand(tree, c0);
                let v1 = self.expand(tree, c1);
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

    pub(super) fn apply_cluster(
        &self,
        tree: &ClusterTree,
        global_c: usize,
        x: MatRef<'_, T>,
    ) -> Mat<T> {
        let len = tree.clusters()[global_c].len;
        let mut out = Mat::zeros(len, x.cols());
        self.backward_cluster_add(tree, global_c, x, out.as_mut());
        out
    }

    fn with_transfer_scratch<'s, 'd>(
        &self,
        tree: &ClusterTree,
        global_c: usize,
        dst: MatMut<'d, T>,
        scratch: &'s mut [T],
        on_leaf: impl FnOnce(&BasisNode<T>, MatMut<'d, T>),
        on_transfer: impl FnOnce(
            &BasisNode<T>,
            (usize, usize),
            (usize, usize),
            MatMut<'d, T>,
            MatMut<'s, T>,
            MatMut<'s, T>,
            &'s mut [T],
        ),
    ) {
        let Some(local) = self.index.get(global_c) else {
            return;
        };
        let node = &self.nodes[local];
        let cols = dst.cols();
        if node.rank() == 0 || cols == 0 {
            return;
        }
        match node {
            BasisNode::Leaf(_) => on_leaf(node, dst),
            BasisNode::Transfer {
                left_rank,
                right_rank,
                ..
            } => {
                if let Some((c0, c1)) = tree.clusters()[global_c].children {
                    let (s0, rest) = scratch.split_at_mut(left_rank * cols);
                    let (s1, sub) = rest.split_at_mut(right_rank * cols);
                    on_transfer(
                        node,
                        (c0, c1),
                        (*left_rank, *right_rank),
                        dst,
                        MatMut::from_col_major(s0, *left_rank, cols),
                        MatMut::from_col_major(s1, *right_rank, cols),
                        sub,
                    );
                }
            }
        }
    }

    pub(super) fn forward_cluster_into(
        &self,
        tree: &ClusterTree,
        global_c: usize,
        x: MatRef<'_, T>,
        out: MatMut<'_, T>,
        scratch: &mut [T],
    ) {
        self.with_transfer_scratch(
            tree,
            global_c,
            out,
            scratch,
            |node, dst| forward_leaf_node(node, x, dst),
            |node, (c0, c1), (lr, rr), dst, mut f0, mut f1, sub| {
                let (x0, x1) = x.split_rows(tree.clusters()[c0].len);
                if lr > 0 {
                    self.forward_cluster_into(tree, c0, x0, f0.rb_mut(), sub);
                }
                if rr > 0 {
                    self.forward_cluster_into(tree, c1, x1, f1.rb_mut(), sub);
                }
                forward_transfer_node(node, f0.rb(), f1.rb(), dst);
            },
        );
    }

    pub(super) fn forward_cluster(
        &self,
        tree: &ClusterTree,
        global_c: usize,
        x: MatRef<'_, T>,
    ) -> Mat<T> {
        let rank = self.rank(global_c);
        let cols = x.cols();
        let mut out = Mat::zeros(rank, cols);
        if rank > 0 && cols > 0 {
            let need = self.cluster_scratch_ranks(global_c) * cols;
            with_scalar_scratch(need, |scratch| {
                self.forward_cluster_into(tree, global_c, x, out.as_mut(), scratch);
            });
        }
        out
    }

    pub(super) fn backward_cluster_add_into(
        &self,
        tree: &ClusterTree,
        global_c: usize,
        y_hat: MatRef<'_, T>,
        y: MatMut<'_, T>,
        scratch: &mut [T],
    ) {
        if y_hat.rows() == 0 {
            return;
        }
        self.with_transfer_scratch(
            tree,
            global_c,
            y,
            scratch,
            |node, dst| backward_leaf_node(node, y_hat, dst),
            |node, (c0, c1), (lr, rr), dst, mut y0, mut y1, sub| {
                y0.fill(T::zero());
                y1.fill(T::zero());
                backward_transfer_node(node, y_hat, y0.rb_mut(), y1.rb_mut());
                let (top, bot) = dst.split_rows(tree.clusters()[c0].len);
                if lr > 0 {
                    self.backward_cluster_add_into(tree, c0, y0.rb(), top, sub);
                }
                if rr > 0 {
                    self.backward_cluster_add_into(tree, c1, y1.rb(), bot, sub);
                }
            },
        );
    }

    pub(super) fn backward_cluster_add(
        &self,
        tree: &ClusterTree,
        global_c: usize,
        y_hat: MatRef<'_, T>,
        y: MatMut<'_, T>,
    ) {
        let cols = y_hat.cols();
        if y_hat.rows() == 0 || cols == 0 {
            return;
        }
        let need = self.cluster_scratch_ranks(global_c) * cols;
        with_scalar_scratch(need, |scratch| {
            self.backward_cluster_add_into(tree, global_c, y_hat, y, scratch);
        });
    }

    pub(super) fn forward_into_buf(
        &self,
        tree: &ClusterTree,
        x: MatRef<'_, T>,
        buf: &mut BasisBuf<'_, T>,
    ) {
        let cols = x.cols();
        if self.total_rank() == 0 || cols == 0 {
            return;
        }
        let clusters = tree.clusters();
        for &(c, local, start_off) in &self.leaves {
            if let BasisNode::Leaf(v) = &self.nodes[local] {
                if v.cols() > 0 {
                    forward_leaf_node(
                        &self.nodes[local],
                        x.sub(start_off, v.rows(), 0, cols),
                        buf.slot_mut(c),
                    );
                }
            }
        }
        for level in self.levels.iter().rev() {
            for &(c, local) in level {
                let Some((c0, c1)) = clusters[c].children else {
                    continue;
                };
                if self.nodes[local].rank() == 0 {
                    continue;
                }
                let (parent, child0, child1) = buf.split_parent_children(c, c0, c1);
                forward_transfer_node(&self.nodes[local], child0.rb(), child1.rb(), parent);
            }
        }
    }

    pub(super) fn inner_product(
        &self,
        tree: &ClusterTree,
        other: &SubtreeBasis<T>,
        global_c: usize,
    ) -> Mat<T> {
        let (Some(l_loc), Some(r_loc)) = (self.index.get(global_c), other.index.get(global_c))
        else {
            return Mat::zeros(self.rank(global_c), other.rank(global_c));
        };
        let (k_l, k_r) = (self.nodes[l_loc].rank(), other.nodes[r_loc].rank());
        let mut out = Mat::zeros(k_l, k_r);
        if k_l == 0 || k_r == 0 {
            return out;
        }
        match (&self.nodes[l_loc], &other.nodes[r_loc]) {
            (BasisNode::Leaf(v_l), BasisNode::Leaf(u_r)) => {
                gemm(
                    out.as_mut(),
                    false,
                    v_l.as_ref().t(),
                    u_r.as_ref(),
                    T::one(),
                );
            }
            (
                BasisNode::Transfer {
                    matrix: m_l,
                    left_rank: lr_l,
                    right_rank: rr_l,
                },
                BasisNode::Transfer {
                    matrix: m_r,
                    left_rank: lr_r,
                    right_rank: rr_r,
                },
            ) => {
                let Some((c0, c1)) = tree.clusters()[global_c].children else {
                    return out;
                };
                let (e0_l, e1_l) = m_l.as_ref().split_rows(*lr_l);
                let (e0_r, e1_r) = m_r.as_ref().split_rows(*lr_r);
                let mut wrote = false;
                if *lr_l > 0 && *lr_r > 0 {
                    let g0 = self.inner_product(tree, other, c0);
                    accumulate_transfer_inner(e0_l, g0.as_ref(), e0_r, false, out.as_mut());
                    wrote = true;
                }
                if *rr_l > 0 && *rr_r > 0 {
                    let g1 = self.inner_product(tree, other, c1);
                    accumulate_transfer_inner(e1_l, g1.as_ref(), e1_r, wrote, out.as_mut());
                }
            }
            _ => {
                let v_l = self.expand(tree, global_c);
                let u_r = other.expand(tree, global_c);
                gemm(
                    out.as_mut(),
                    false,
                    v_l.as_ref().t(),
                    u_r.as_ref(),
                    T::one(),
                );
            }
        }
        out
    }

    pub(super) fn backward_add(
        &self,
        tree: &ClusterTree,
        y_hat: &mut BasisBuf<'_, T>,
        mut y: MatMut<'_, T>,
    ) {
        let cols = y.cols();
        if self.total_rank() == 0 || cols == 0 {
            return;
        }
        let clusters = tree.clusters();
        for level in &self.levels {
            for &(c, local) in level {
                let Some((c0, c1)) = clusters[c].children else {
                    continue;
                };
                if self.nodes[local].rank() == 0 {
                    continue;
                }
                let (parent, left, right) = y_hat.split_parent_children(c, c0, c1);
                backward_transfer_node(&self.nodes[local], parent.rb(), left, right);
            }
        }
        for &(c, local, start_off) in &self.leaves {
            if let BasisNode::Leaf(v) = &self.nodes[local] {
                if v.cols() > 0 {
                    backward_leaf_node(
                        &self.nodes[local],
                        y_hat.slot(c),
                        y.rb_mut().sub(start_off, v.rows(), 0, cols),
                    );
                }
            }
        }
    }

    pub(super) fn compute_coupling_weights(
        &self,
        tree: &ClusterTree,
        far: &[FarBlock<T>],
        use_col: bool,
        weight: BasisWeight,
    ) -> Vec<Mat<T>> {
        let m_sub = self.nodes.len();
        let mut buckets: Vec<Vec<Mat<T>>> = (0..m_sub).map(|_| Vec::new()).collect();
        for fb in far {
            let c = if use_col { fb.col } else { fb.row };
            let Some(local) = self.index.get(c) else {
                continue;
            };
            if let Some(w) = coupling_gram_weight(&fb.coupling, use_col, weight) {
                buckets[local].push(w);
            }
        }
        let mut weights: Vec<Mat<T>> = (0..m_sub).map(|_| Mat::zeros(0, 0)).collect();
        let clusters = tree.clusters();
        for level in &self.levels {
            for &(c, local) in level {
                let rank = self.nodes[local].rank();
                if rank == 0 {
                    continue;
                }
                let refs: Vec<MatRef<'_, T>> = buckets[local].iter().map(Mat::as_ref).collect();
                let r_mat = gram_factor(rank, &refs);
                if r_mat.cols() > 0 {
                    if let (
                        Some((c0, c1)),
                        BasisNode::Transfer {
                            matrix,
                            left_rank,
                            right_rank,
                        },
                    ) = (clusters[c].children, &self.nodes[local])
                    {
                        let (e0, e1) = matrix.as_ref().split_rows(*left_rank);
                        if *left_rank > 0 {
                            if let Some(l0) = self.index.get(c0) {
                                let mut w0 = Mat::zeros(*left_rank, r_mat.cols());
                                gemm(w0.as_mut(), false, e0, r_mat.as_ref(), T::one());
                                buckets[l0].push(w0);
                            }
                        }
                        if *right_rank > 0 {
                            if let Some(l1) = self.index.get(c1) {
                                let mut w1 = Mat::zeros(*right_rank, r_mat.cols());
                                gemm(w1.as_mut(), false, e1, r_mat.as_ref(), T::one());
                                buckets[l1].push(w1);
                            }
                        }
                    }
                }
                buckets[local].clear();
                weights[local] = r_mat;
            }
        }
        weights
    }
}

fn project_panel_basis<T: Scalar>(merged: MatRef<'_, T>, panel: MatRef<'_, T>) -> Mat<T> {
    let (km, kp) = (merged.cols(), panel.cols());
    let mut t_mat = Mat::zeros(km, kp);
    if km > 0 && kp > 0 {
        gemm_conj(t_mat.as_mut(), false, merged.t(), panel, T::one());
    }
    t_mat
}

pub(super) fn merge_subtree_bases<T: Scalar>(
    tree: ClusterTree,
    panels: &[&SubtreeBasis<T>],
    weights: &[Vec<Mat<T>>],
    bound: Bound,
) -> Result<MergedBases<T>, RslabError> {
    let n_clusters = tree.clusters().len();
    if n_clusters == 0 {
        let core = SubtreeBasis::from_full_nodes(&tree, Vec::new());
        return Ok((ClusterBasis::from_core(tree, core), Vec::new()));
    }
    let (_, levels, _) = SubtreeIndex::of_subtree(&tree, 0);
    let level_bound = scale_bound(bound, levels.len());
    let mut panels_at: Vec<Vec<(usize, usize)>> = (0..n_clusters).map(|_| Vec::new()).collect();
    for (p_idx, panel) in panels.iter().enumerate() {
        for level in &panel.levels {
            for &(c, local) in level {
                panels_at[c].push((p_idx, local));
            }
        }
    }
    let mut transforms: Vec<Vec<Mat<T>>> = panels
        .iter()
        .map(|p| (0..p.nodes.len()).map(|_| Mat::zeros(0, 0)).collect())
        .collect();
    let mut nodes: Vec<BasisNode<T>> = (0..n_clusters)
        .map(|c| BasisNode::Leaf(Mat::zeros(tree.clusters()[c].len, 0)))
        .collect();
    let clusters = tree.clusters();

    for level in levels.iter().rev() {
        let level_flops: usize = level
            .iter()
            .map(|&(c, _)| {
                let len = clusters[c].len;
                let cols: usize = panels_at[c]
                    .iter()
                    .map(|&(p_idx, local)| weights[p_idx][local].cols())
                    .sum();
                len.saturating_mul(cols).saturating_mul(cols.max(1))
            })
            .sum();
        let level_work = Work::of(level_flops.max(1) as f64, APPLY_RATE.of::<T>());
        let level_out: Vec<Result<ClusterMerge<T>, RslabError>> =
            map(level.len(), level_work, |idx| {
                let (c, _) = level[idx];
                let info = clusters[c];
                let touching = &panels_at[c];
                match info.children {
                    None => {
                        let mut samples: Vec<Mat<T>> = Vec::with_capacity(touching.len());
                        for &(p_idx, local) in touching {
                            let BasisNode::Leaf(v_p) = &panels[p_idx].nodes[local] else {
                                continue;
                            };
                            let r_p = &weights[p_idx][local];
                            if v_p.cols() > 0 && r_p.cols() > 0 {
                                let mut s = Mat::zeros(info.len, r_p.cols());
                                gemm(s.as_mut(), false, v_p.as_ref(), r_p.as_ref(), T::one());
                                samples.push(s);
                            }
                        }
                        let refs: Vec<MatRef<'_, T>> = samples.iter().map(Mat::as_ref).collect();
                        let v_m = orthonormal_basis(info.len, &refs, level_bound)?;
                        let mut out_t = Vec::with_capacity(touching.len());
                        for &(p_idx, local) in touching {
                            let BasisNode::Leaf(v_p) = &panels[p_idx].nodes[local] else {
                                continue;
                            };
                            out_t.push((
                                p_idx,
                                local,
                                project_panel_basis(v_m.as_ref(), v_p.as_ref()),
                            ));
                        }
                        Ok((c, BasisNode::Leaf(v_m), out_t))
                    }
                    Some((c0, c1)) => {
                        let k0 = nodes[c0].rank();
                        let k1 = nodes[c1].rank();
                        let mut lifted: Vec<(usize, usize, Mat<T>)> =
                            Vec::with_capacity(touching.len());
                        let mut samples: Vec<Mat<T>> = Vec::with_capacity(touching.len());
                        for &(p_idx, local) in touching {
                            let BasisNode::Transfer {
                                matrix: e_p,
                                left_rank,
                                right_rank,
                            } = &panels[p_idx].nodes[local]
                            else {
                                continue;
                            };
                            let kp = e_p.cols();
                            let mut e_lifted = Mat::zeros(k0 + k1, kp);
                            if kp > 0 {
                                let (e0, e1) = e_p.as_ref().split_rows(*left_rank);
                                if *left_rank > 0 && k0 > 0 {
                                    if let Some(l0) = panels[p_idx].local_of(c0) {
                                        gemm(
                                            e_lifted.as_mut().sub(0, k0, 0, kp),
                                            false,
                                            transforms[p_idx][l0].as_ref(),
                                            e0,
                                            T::one(),
                                        );
                                    }
                                }
                                if *right_rank > 0 && k1 > 0 {
                                    if let Some(l1) = panels[p_idx].local_of(c1) {
                                        gemm(
                                            e_lifted.as_mut().sub(k0, k1, 0, kp),
                                            false,
                                            transforms[p_idx][l1].as_ref(),
                                            e1,
                                            T::one(),
                                        );
                                    }
                                }
                            }
                            let r_p = &weights[p_idx][local];
                            if kp > 0 && r_p.cols() > 0 {
                                let mut s = Mat::zeros(k0 + k1, r_p.cols());
                                gemm(s.as_mut(), false, e_lifted.as_ref(), r_p.as_ref(), T::one());
                                samples.push(s);
                            }
                            lifted.push((p_idx, local, e_lifted));
                        }
                        let refs: Vec<MatRef<'_, T>> = samples.iter().map(Mat::as_ref).collect();
                        let e_m = orthonormal_basis(k0 + k1, &refs, level_bound)?;
                        let mut out_t = Vec::with_capacity(lifted.len());
                        for (p_idx, local, e_lifted) in lifted {
                            out_t.push((
                                p_idx,
                                local,
                                project_panel_basis(e_m.as_ref(), e_lifted.as_ref()),
                            ));
                        }
                        Ok((
                            c,
                            BasisNode::Transfer {
                                matrix: e_m,
                                left_rank: k0,
                                right_rank: k1,
                            },
                            out_t,
                        ))
                    }
                }
            });
        for item in level_out {
            let (c, node, out_t) = item?;
            nodes[c] = node;
            for (p_idx, local, t_mat) in out_t {
                transforms[p_idx][local] = t_mat;
            }
        }
    }

    let core = SubtreeBasis::from_full_nodes(&tree, nodes);
    Ok((ClusterBasis::from_core(tree, core), transforms))
}
