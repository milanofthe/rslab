//! Direct algebraic composition of [`H2Matrix`] operators through rectangular
//! sparse maps without re-sampling entries or running ACA.

use std::collections::HashMap;

use crate::constants::BOOKKEEPING;
use crate::dense::mat::{gemm, Mat, MatRef};
use crate::dense::qr::Bound;
use crate::error::RslabError;
use crate::ordering::inverse;
use crate::scalar::Scalar;
use crate::{GeneralCsc, MemoryPlan};
use rspool::{map, threads, Work};

use super::access::{held_entry, At};
use super::basis::{ClusterBasis, H2Options, RawFar};
use super::coupling::{
    compress_far_blocks, coupling_eval_subblock, coupling_rank, promote_mat, promote_pair,
};
use super::h2_matrix::H2Matrix;
use super::low_rank::LowRank;
use super::matrix::{shape, Held, Kind, Leaf, Node, APPLY_RATE};
use super::product::Place;
use super::sum::Sum;
use super::tree::ClusterTree;

/// A borrowed `rows x cols` sparse linear map in compressed-sparse-column form
/// (`col_ptr.len() == cols + 1`, `row_idx.len() == values.len()`) in caller
/// unknown numbering.
#[derive(Clone, Copy, Debug)]
pub struct SparseMap<'a, T> {
    pub rows: usize,
    pub cols: usize,
    pub col_ptr: &'a [usize],
    pub row_idx: &'a [usize],
    pub values: &'a [T],
}

impl<'a, T> SparseMap<'a, T> {
    /// Borrows a square [`GeneralCsc`] as a [`SparseMap`].
    pub fn from_general(matrix: &'a GeneralCsc<T>) -> Self {
        SparseMap {
            rows: matrix.n,
            cols: matrix.n,
            col_ptr: &matrix.col_ptr,
            row_idx: &matrix.row_idx,
            values: &matrix.values,
        }
    }

    fn validate(&self, expected_rows: usize, expected_cols: usize) -> Result<(), RslabError> {
        if self.rows != expected_rows {
            return Err(RslabError::DimensionMismatch {
                expected: expected_rows,
                got: self.rows,
            });
        }
        if self.cols != expected_cols {
            return Err(RslabError::DimensionMismatch {
                expected: expected_cols,
                got: self.cols,
            });
        }
        validate_csc_slices(
            self.rows,
            self.cols,
            self.col_ptr,
            self.row_idx,
            self.values,
        )
    }

    fn bytes(&self) -> usize {
        std::mem::size_of_val(self.col_ptr)
            + std::mem::size_of_val(self.row_idx)
            + std::mem::size_of_val(self.values)
    }
}

/// One summand `scale * left * matrix * right^T` (plain transpose, no
/// conjugation) for [`H2Matrix::compose`].
#[derive(Clone, Copy, Debug)]
pub struct H2Term<'a, T: Scalar> {
    pub scale: T,
    pub matrix: &'a H2Matrix<T>,
    pub left: SparseMap<'a, T>,
    pub right: SparseMap<'a, T>,
}

fn validate_csc_slices<T>(
    rows: usize,
    cols: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[T],
) -> Result<(), RslabError> {
    if col_ptr.len() != cols + 1 {
        return Err(RslabError::InvalidInput(format!(
            "sparse map col_ptr length {} does not match cols + 1 = {}",
            col_ptr.len(),
            cols + 1
        )));
    }
    if col_ptr[0] != 0 {
        return Err(RslabError::InvalidInput(format!(
            "sparse map col_ptr[0] must be 0, got {}",
            col_ptr[0]
        )));
    }
    for j in 0..cols {
        if col_ptr[j] > col_ptr[j + 1] {
            return Err(RslabError::InvalidInput(format!(
                "sparse map col_ptr decreases at column {j}: {} > {}",
                col_ptr[j],
                col_ptr[j + 1]
            )));
        }
    }
    let nnz = col_ptr[cols];
    if row_idx.len() != nnz || values.len() != nnz {
        return Err(RslabError::InvalidInput(format!(
            "sparse map nnz {nnz} does not match row_idx ({}) and values ({})",
            row_idx.len(),
            values.len()
        )));
    }
    if let Some(&bad) = row_idx.iter().find(|&&r| r >= rows) {
        return Err(RslabError::InvalidInput(format!(
            "sparse map row index {bad} out of bounds for rows = {rows}"
        )));
    }
    Ok(())
}

type Span = (usize, usize);

struct OrderedMap<T> {
    col_ptr: Vec<usize>,
    tgt_pos: Vec<usize>,
    values: Vec<T>,
    cluster_spans: Vec<Vec<Span>>,
}

impl<T: Scalar> OrderedMap<T> {
    fn build(
        map: SparseMap<'_, T>,
        src_tree: &ClusterTree,
        tgt_tree: &ClusterTree,
        tgt_pos_of: &[usize],
        tgt_leaf_of: &[usize],
    ) -> Self {
        let src_order = src_tree.order();
        let n_src = src_order.len();
        let mut col_ptr = Vec::with_capacity(n_src + 1);
        let mut tgt_pos = Vec::with_capacity(map.values.len());
        let mut values = Vec::with_capacity(map.values.len());
        let mut col_buf: Vec<(usize, T)> = Vec::new();
        col_ptr.push(0);
        for &src_u in src_order {
            col_buf.clear();
            let start = map.col_ptr[src_u];
            let end = map.col_ptr[src_u + 1];
            for k in start..end {
                let v = map.values[k];
                if v != T::zero() {
                    col_buf.push((tgt_pos_of[map.row_idx[k]], v));
                }
            }
            col_buf.sort_unstable_by_key(|&(p, _)| p);
            for (p, v) in col_buf.drain(..) {
                if tgt_pos.len() > col_ptr[col_ptr.len() - 1]
                    && *tgt_pos.last().unwrap_or(&usize::MAX) == p
                {
                    if let Some(last) = values.last_mut() {
                        *last = *last + v;
                    }
                } else {
                    tgt_pos.push(p);
                    values.push(v);
                }
            }
            col_ptr.push(tgt_pos.len());
        }

        let src_clusters = src_tree.clusters();
        let tgt_clusters = tgt_tree.clusters();
        let mut cluster_spans: Vec<Vec<Span>> = vec![Vec::new(); src_clusters.len()];
        for c in (0..src_clusters.len()).rev() {
            let info = src_clusters[c];
            match info.children {
                None => {
                    let mut spans: Vec<Span> = Vec::new();
                    for sp in info.start..info.start + info.len {
                        for &tp in &tgt_pos[col_ptr[sp]..col_ptr[sp + 1]] {
                            let lc = tgt_clusters[tgt_leaf_of[tp]];
                            spans.push((lc.start, lc.start + lc.len));
                        }
                    }
                    merge_spans(&mut spans);
                    cluster_spans[c] = spans;
                }
                Some((c0, c1)) => {
                    cluster_spans[c] = union_spans(&cluster_spans[c0], &cluster_spans[c1]);
                }
            }
        }

        OrderedMap {
            col_ptr,
            tgt_pos,
            values,
            cluster_spans,
        }
    }

    fn spans_of_range(
        &self,
        start: usize,
        len: usize,
        tgt_tree: &ClusterTree,
        tgt_leaf_of: &[usize],
    ) -> Vec<Span> {
        let tgt_clusters = tgt_tree.clusters();
        let mut spans = Vec::new();
        for sp in start..start + len {
            for &tp in &self.tgt_pos[self.col_ptr[sp]..self.col_ptr[sp + 1]] {
                let lc = tgt_clusters[tgt_leaf_of[tp]];
                spans.push((lc.start, lc.start + lc.len));
            }
        }
        merge_spans(&mut spans);
        spans
    }

    fn entries_in_target(
        &self,
        src_pos: usize,
        tgt_start: usize,
        tgt_end: usize,
    ) -> (&[usize], &[T]) {
        let a = self.col_ptr[src_pos];
        let b = self.col_ptr[src_pos + 1];
        let rows = &self.tgt_pos[a..b];
        let lo = rows.partition_point(|&p| p < tgt_start);
        let hi = lo + rows[lo..].partition_point(|&p| p < tgt_end);
        (&rows[lo..hi], &self.values[a + lo..a + hi])
    }
}

fn merge_spans(spans: &mut Vec<Span>) {
    if spans.len() <= 1 {
        return;
    }
    spans.sort_unstable();
    let mut out = 0usize;
    for i in 1..spans.len() {
        let (a, b) = spans[i];
        if a <= spans[out].1 {
            if b > spans[out].1 {
                spans[out].1 = b;
            }
        } else {
            out += 1;
            spans[out] = (a, b);
        }
    }
    spans.truncate(out + 1);
}

fn union_spans(a: &[Span], b: &[Span]) -> Vec<Span> {
    if a.is_empty() {
        return b.to_vec();
    }
    if b.is_empty() {
        return a.to_vec();
    }
    let mut out: Vec<Span> = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    let mut push = |span: Span| {
        if let Some(last) = out.last_mut() {
            if span.0 <= last.1 {
                if span.1 > last.1 {
                    last.1 = span.1;
                }
                return;
            }
        }
        out.push(span);
    };
    while i < a.len() && j < b.len() {
        if a[i].0 <= b[j].0 {
            push(a[i]);
            i += 1;
        } else {
            push(b[j]);
            j += 1;
        }
    }
    for &s in &a[i..] {
        push(s);
    }
    for &s in &b[j..] {
        push(s);
    }
    out
}

fn spans_intersect(spans: &[Span], start: usize, end: usize) -> bool {
    if spans.is_empty() || start >= end {
        return false;
    }
    let idx = spans.partition_point(|&(_, hi)| hi <= start);
    idx < spans.len() && spans[idx].0 < end
}

struct TargetGrid {
    nodes: Vec<Node>,
    node_clusters: Vec<(usize, usize)>,
    far_specs: Vec<(usize, usize)>,
    near_specs: Vec<(usize, usize)>,
    leaf_to_far: Vec<Option<usize>>,
    leaf_to_near: Vec<Option<usize>>,
}

impl TargetGrid {
    fn build(tree: &ClusterTree, admissible: &(impl Fn(usize, usize) -> bool + Sync)) -> Self {
        let (mut nodes, mut places) = (Vec::new(), Vec::new());
        shape(tree, admissible, (0, 0), &mut nodes, &mut places);
        let mut node_clusters = vec![(0usize, 0usize); nodes.len()];
        fn fill_clusters(
            tree: &ClusterTree,
            nodes: &[Node],
            at: usize,
            (r, c): (usize, usize),
            out: &mut [(usize, usize)],
        ) {
            out[at] = (r, c);
            if let Kind::Split(kids) = nodes[at].kind {
                if let (Some((r0, r1)), Some((c0, c1))) =
                    (tree.clusters()[r].children, tree.clusters()[c].children)
                {
                    let pairs = [(r0, c0), (r0, c1), (r1, c0), (r1, c1)];
                    for (kid, pair) in kids.into_iter().zip(pairs) {
                        fill_clusters(tree, nodes, kid, pair, out);
                    }
                }
            }
        }
        fill_clusters(tree, &nodes, 0, (0, 0), &mut node_clusters);

        let mut far_specs = Vec::new();
        let mut near_specs = Vec::new();
        let mut leaf_to_far = vec![None; places.len()];
        let mut leaf_to_near = vec![None; places.len()];
        for (idx, &(r, c, is_far)) in places.iter().enumerate() {
            if is_far {
                leaf_to_far[idx] = Some(far_specs.len());
                far_specs.push((r, c));
            } else {
                leaf_to_near[idx] = Some(near_specs.len());
                near_specs.push((r, c));
            }
        }
        TargetGrid {
            nodes,
            node_clusters,
            far_specs,
            near_specs,
            leaf_to_far,
            leaf_to_near,
        }
    }

    fn route_spans(
        &self,
        tree: &ClusterTree,
        row_spans: &[Span],
        col_spans: &[Span],
        out_leaves: &mut Vec<usize>,
    ) {
        if row_spans.is_empty() || col_spans.is_empty() || self.nodes.is_empty() {
            return;
        }
        let clusters = tree.clusters();
        let mut stack = vec![0usize];
        while let Some(at) = stack.pop() {
            let (rc, cc) = self.node_clusters[at];
            let r_info = clusters[rc];
            let c_info = clusters[cc];
            if !spans_intersect(row_spans, r_info.start, r_info.start + r_info.len)
                || !spans_intersect(col_spans, c_info.start, c_info.start + c_info.len)
            {
                continue;
            }
            match self.nodes[at].kind {
                Kind::Leaf(leaf) => out_leaves.push(leaf),
                Kind::Split(kids) => {
                    for kid in kids.into_iter().rev() {
                        stack.push(kid);
                    }
                }
            }
        }
    }

    fn locate_point(&self, tree: &ClusterTree, row_pos: usize, col_pos: usize) -> Option<usize> {
        if self.nodes.is_empty() {
            return None;
        }
        let clusters = tree.clusters();
        let mut at = 0usize;
        loop {
            match self.nodes[at].kind {
                Kind::Leaf(leaf) => return Some(leaf),
                Kind::Split(kids) => {
                    let (rc, cc) = self.node_clusters[at];
                    let (Some((_, r1)), Some((_, c1))) =
                        (clusters[rc].children, clusters[cc].children)
                    else {
                        return None;
                    };
                    let ri = usize::from(row_pos >= clusters[r1].start);
                    let ci = usize::from(col_pos >= clusters[c1].start);
                    at = kids[ri * 2 + ci];
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct RoutedFar {
    term: usize,
    far_idx: usize,
    transposed: bool,
}

#[derive(Clone, Copy)]
struct RoutedNear {
    term: usize,
    near_idx: usize,
    transposed: bool,
}

#[derive(Clone, Copy)]
struct RoutedSparse<T> {
    local_row: usize,
    local_col: usize,
    value: T,
}

struct PreparedTerm<'a, T: Scalar> {
    scale: T,
    matrix: &'a H2Matrix<T>,
    left: OrderedMap<T>,
    right: OrderedMap<T>,
}

struct CompositionPlan<'a, T: Scalar> {
    grid: TargetGrid,
    terms: Vec<PreparedTerm<'a, T>>,
    far_from_far: Vec<Vec<RoutedFar>>,
    far_from_near: Vec<Vec<RoutedNear>>,
    far_sparse: Vec<Vec<RoutedSparse<T>>>,
    near_from_near: Vec<Vec<RoutedNear>>,
    near_from_far: Vec<Vec<RoutedFar>>,
    near_sparse: Vec<Vec<RoutedSparse<T>>>,
    input_bytes: usize,
}

fn leaf_of_positions(tree: &ClusterTree) -> Vec<usize> {
    let mut leaf_of = vec![0usize; tree.n()];
    for (c, info) in tree.clusters().iter().enumerate() {
        if info.children.is_none() {
            leaf_of[info.start..info.start + info.len].fill(c);
        }
    }
    leaf_of
}

fn prepare_plan<'a, T: Scalar>(
    tree: &ClusterTree,
    admissible: &(impl Fn(usize, usize) -> bool + Sync),
    terms: &[H2Term<'a, T>],
    sparse: Option<&GeneralCsc<T>>,
) -> Result<CompositionPlan<'a, T>, RslabError> {
    let n = tree.n();
    let mut input_bytes = 0usize;
    if let Some(sp) = sparse {
        if sp.n != n {
            return Err(RslabError::DimensionMismatch {
                expected: n,
                got: sp.n,
            });
        }
        validate_csc_slices(n, n, &sp.col_ptr, &sp.row_idx, &sp.values)?;
        input_bytes += sp.col_ptr.len() * std::mem::size_of::<usize>()
            + sp.row_idx.len() * std::mem::size_of::<usize>()
            + sp.values.len() * std::mem::size_of::<T>();
    }

    for term in terms {
        let src_rows = term.matrix.row_basis().tree().n();
        let src_cols = term.matrix.col_basis().tree().n();
        term.left.validate(n, src_rows)?;
        term.right.validate(n, src_cols)?;
        input_bytes += term.matrix.bytes() + term.left.bytes() + term.right.bytes();
    }

    let grid = TargetGrid::build(tree, admissible);
    let (n_far, n_near) = (grid.far_specs.len(), grid.near_specs.len());
    let mut far_from_far: Vec<Vec<RoutedFar>> = vec![Vec::new(); n_far];
    let mut far_from_near: Vec<Vec<RoutedNear>> = vec![Vec::new(); n_far];
    let mut far_sparse: Vec<Vec<RoutedSparse<T>>> = vec![Vec::new(); n_far];
    let mut near_from_near: Vec<Vec<RoutedNear>> = vec![Vec::new(); n_near];
    let mut near_from_far: Vec<Vec<RoutedFar>> = vec![Vec::new(); n_near];
    let mut near_sparse: Vec<Vec<RoutedSparse<T>>> = vec![Vec::new(); n_near];

    if n == 0 {
        return Ok(CompositionPlan {
            grid,
            terms: Vec::new(),
            far_from_far,
            far_from_near,
            far_sparse,
            near_from_near,
            near_from_far,
            near_sparse,
            input_bytes,
        });
    }

    let tgt_pos_of = inverse(tree.order());
    let tgt_leaf_of = leaf_of_positions(tree);
    let clusters = tree.clusters();

    if let Some(sp) = sparse {
        for (col_u, cols) in sp.col_ptr.windows(2).enumerate() {
            let cp = tgt_pos_of[col_u];
            for k in cols[0]..cols[1] {
                let val = sp.values[k];
                if val == T::zero() {
                    continue;
                }
                let rp = tgt_pos_of[sp.row_idx[k]];
                if let Some(leaf) = grid.locate_point(tree, rp, cp) {
                    if let Some(fi) = grid.leaf_to_far[leaf] {
                        let (rc, cc) = grid.far_specs[fi];
                        far_sparse[fi].push(RoutedSparse {
                            local_row: rp - clusters[rc].start,
                            local_col: cp - clusters[cc].start,
                            value: val,
                        });
                    } else if let Some(ni) = grid.leaf_to_near[leaf] {
                        let (rc, cc) = grid.near_specs[ni];
                        near_sparse[ni].push(RoutedSparse {
                            local_row: rp - clusters[rc].start,
                            local_col: cp - clusters[cc].start,
                            value: val,
                        });
                    }
                }
            }
        }
    }

    let mut prepared = Vec::new();
    for term in terms {
        let src_rows = term.matrix.row_basis().tree().n();
        let src_cols = term.matrix.col_basis().tree().n();
        if term.scale == T::zero()
            || src_rows == 0
            || src_cols == 0
            || term.left.values.is_empty()
            || term.right.values.is_empty()
        {
            continue;
        }
        let left = OrderedMap::build(
            term.left,
            term.matrix.row_basis().tree(),
            tree,
            &tgt_pos_of,
            &tgt_leaf_of,
        );
        let right = OrderedMap::build(
            term.right,
            term.matrix.col_basis().tree(),
            tree,
            &tgt_pos_of,
            &tgt_leaf_of,
        );
        prepared.push(PreparedTerm {
            scale: term.scale,
            matrix: term.matrix,
            left,
            right,
        });
    }

    let mut hits = Vec::new();
    for (term_idx, pt) in prepared.iter().enumerate() {
        let mirrored = pt.matrix.is_symmetric();
        let (near_places, near_leaves) = pt.matrix.near_blocks();
        for (near_idx, (&place, held)) in near_places.iter().zip(near_leaves).enumerate() {
            for transposed in [false, true] {
                if transposed && (!mirrored || place.row == place.col) {
                    continue;
                }
                let (sr_start, sr_len, sc_start, sc_len) = near_src_ranges(place, held, transposed);
                let r_spans = pt.left.spans_of_range(sr_start, sr_len, tree, &tgt_leaf_of);
                let c_spans = pt
                    .right
                    .spans_of_range(sc_start, sc_len, tree, &tgt_leaf_of);
                route_entry(
                    &grid,
                    tree,
                    (&r_spans, &c_spans),
                    RoutedNear {
                        term: term_idx,
                        near_idx,
                        transposed,
                    },
                    &mut hits,
                    (&mut far_from_near, &mut near_from_near),
                );
            }
        }

        for (far_idx, fb) in pt.matrix.far_blocks().iter().enumerate() {
            if coupling_rank(&fb.coupling) == 0 {
                continue;
            }
            for transposed in [false, true] {
                if transposed && (!mirrored || fb.row == fb.col) {
                    continue;
                }
                let (r_src, c_src) = far_src_clusters(fb.row, fb.col, transposed);
                route_entry(
                    &grid,
                    tree,
                    (
                        &pt.left.cluster_spans[r_src],
                        &pt.right.cluster_spans[c_src],
                    ),
                    RoutedFar {
                        term: term_idx,
                        far_idx,
                        transposed,
                    },
                    &mut hits,
                    (&mut far_from_far, &mut near_from_far),
                );
            }
        }
    }

    Ok(CompositionPlan {
        grid,
        terms: prepared,
        far_from_far,
        far_from_near,
        far_sparse,
        near_from_near,
        near_from_far,
        near_sparse,
        input_bytes,
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct BasisMapKey {
    term: usize,
    is_col: bool,
    tgt_cluster: usize,
    src_cluster: usize,
}

struct MappedBasis<T> {
    rows: Vec<usize>,
    mat: Mat<T>,
}

fn compute_mapped_basis<T: Scalar>(
    map: &OrderedMap<T>,
    src_basis: &ClusterBasis<T>,
    src_cluster: usize,
    tgt_start: usize,
    tgt_len: usize,
) -> MappedBasis<T> {
    let rank = src_basis.rank(src_cluster);
    if rank == 0 || tgt_len == 0 {
        return MappedBasis {
            rows: Vec::new(),
            mat: Mat::zeros(0, 0),
        };
    }
    let src_info = src_basis.tree().clusters()[src_cluster];
    let tgt_end = tgt_start + tgt_len;

    let mut hits: Vec<At> = Vec::new();
    let mut triplets: Vec<(usize, usize, T)> = Vec::new();
    let mut row_list: Vec<usize> = Vec::new();
    for sp in src_info.start..src_info.start + src_info.len {
        let (rows, vals) = map.entries_in_target(sp, tgt_start, tgt_end);
        if rows.is_empty() {
            continue;
        }
        let hit_idx = hits.len();
        hits.push((sp, hit_idx));
        for (&tp, &val) in rows.iter().zip(vals) {
            let local_r = tp - tgt_start;
            triplets.push((local_r, hit_idx, val));
            row_list.push(local_r);
        }
    }
    if triplets.is_empty() {
        return MappedBasis {
            rows: Vec::new(),
            mat: Mat::zeros(0, 0),
        };
    }
    row_list.sort_unstable();
    row_list.dedup();
    let v_sub = src_basis.eval_rows(src_cluster, &hits);
    let n_rows = row_list.len();
    let contiguous = row_list[n_rows - 1] - row_list[0] + 1 == n_rows;
    let mut out = Mat::zeros(n_rows, rank);
    let row_base = row_list[0];
    for &(local_r, hit_idx, val) in &triplets {
        let compact_r = if contiguous {
            local_r - row_base
        } else {
            row_list.binary_search(&local_r).unwrap_or(0)
        };
        for k in 0..rank {
            out[(compact_r, k)] = out[(compact_r, k)] + val * v_sub[(hit_idx, k)];
        }
    }
    MappedBasis {
        rows: row_list,
        mat: out,
    }
}

fn expand_rows_span<T: Scalar>(rows: &[usize], mat: MatRef<'_, T>) -> (usize, Option<Mat<T>>) {
    let base = rows[0];
    let last = rows[rows.len() - 1];
    let span = last - base + 1;
    if span == rows.len() {
        return (base, None);
    }
    let cols = mat.cols();
    let mut out = Mat::zeros(span, cols);
    for (i, &r) in rows.iter().enumerate() {
        let dst_r = r - base;
        for c in 0..cols {
            out[(dst_r, c)] = mat.get(i, c);
        }
    }
    (base, Some(out))
}

fn add_mapped_pair<T: Scalar>(
    acc: &mut Sum<T>,
    scale: T,
    row_idx: &[usize],
    u_compact: MatRef<'_, T>,
    col_idx: &[usize],
    v_compact: MatRef<'_, T>,
    bound: Bound,
) -> Result<(), RslabError> {
    if row_idx.is_empty() || col_idx.is_empty() || u_compact.cols() == 0 {
        return Ok(());
    }
    let (r0, u_owned) = expand_rows_span(row_idx, u_compact);
    let (c0, v_owned) = expand_rows_span(col_idx, v_compact);
    let u_ref = u_owned.as_ref().map_or(u_compact, Mat::as_ref);
    let v_ref = v_owned.as_ref().map_or(v_compact, Mat::as_ref);
    acc.add(scale, (r0, c0), u_ref, v_ref, bound)
}

type OptFactorPair<T> = Option<(Option<Mat<T>>, Option<Mat<T>>)>;

fn coupling_mapped_factors<T: Scalar>(
    row_mat: MatRef<'_, T>,
    col_mat: MatRef<'_, T>,
    coupling: &Held<T>,
    transposed: bool,
    wide: &mut Vec<T>,
) -> OptFactorPair<T> {
    let apply_dense = |s: MatRef<'_, T>| -> OptFactorPair<T> {
        let (kr, kc) = if transposed {
            (s.cols(), s.rows())
        } else {
            (s.rows(), s.cols())
        };
        if kr == 0 || kc == 0 {
            return None;
        }
        if kr <= kc {
            let mut v = Mat::zeros(col_mat.rows(), kr);
            let s_op = if transposed { s } else { s.t() };
            gemm(v.as_mut(), false, col_mat, s_op, T::one());
            Some((None, Some(v)))
        } else {
            let mut u = Mat::zeros(row_mat.rows(), kc);
            let s_op = if transposed { s.t() } else { s };
            gemm(u.as_mut(), false, row_mat, s_op, T::one());
            Some((Some(u), None))
        }
    };
    let apply_lr = |a: MatRef<'_, T>, b: MatRef<'_, T>| -> OptFactorPair<T> {
        let r = a.cols();
        if r == 0 {
            return None;
        }
        let (left, right) = if transposed { (b, a) } else { (a, b) };
        let mut u = Mat::zeros(row_mat.rows(), r);
        gemm(u.as_mut(), false, row_mat, left, T::one());
        let mut v = Mat::zeros(col_mat.rows(), r);
        gemm(v.as_mut(), false, col_mat, right, T::one());
        Some((Some(u), Some(v)))
    };

    match coupling {
        Held::Full(Leaf::Dense(s)) => apply_dense(s.as_ref()),
        Held::Low(Leaf::Dense(s)) => apply_dense(promote_mat(s.as_ref(), wide)),
        Held::Full(Leaf::LowRank(lr)) => {
            let (a, b) = lr.factors();
            apply_lr(a, b)
        }
        Held::Low(Leaf::LowRank(lr)) => {
            let (a, b) = lr.factors();
            let (aw, bw) = promote_pair(a, b, wide);
            apply_lr(aw, bw)
        }
    }
}

fn collect_local_map<T: Scalar>(
    map: &OrderedMap<T>,
    src_start: usize,
    src_len: usize,
    tgt_start: usize,
    tgt_len: usize,
) -> (Vec<usize>, Vec<(usize, usize, T)>) {
    let tgt_end = tgt_start + tgt_len;
    let mut rows = Vec::new();
    let mut entries = Vec::new();
    for local_src in 0..src_len {
        let (tps, vals) = map.entries_in_target(src_start + local_src, tgt_start, tgt_end);
        for (&tp, &val) in tps.iter().zip(vals) {
            let lr = tp - tgt_start;
            rows.push(lr);
            entries.push((lr, local_src, val));
        }
    }
    rows.sort_unstable();
    rows.dedup();
    (rows, entries)
}

fn route_entry<E: Copy>(
    grid: &TargetGrid,
    tree: &ClusterTree,
    spans: (&[Span], &[Span]),
    entry: E,
    hits: &mut Vec<usize>,
    buckets: (&mut [Vec<E>], &mut [Vec<E>]),
) {
    hits.clear();
    grid.route_spans(tree, spans.0, spans.1, hits);
    for &leaf in hits.iter() {
        if let Some(fi) = grid.leaf_to_far[leaf] {
            buckets.0[fi].push(entry);
        } else if let Some(ni) = grid.leaf_to_near[leaf] {
            buckets.1[ni].push(entry);
        }
    }
}

fn far_src_clusters(row: usize, col: usize, transposed: bool) -> (usize, usize) {
    if transposed {
        (col, row)
    } else {
        (row, col)
    }
}

fn near_src_ranges<T: Scalar>(
    place: Place,
    held: &Held<T>,
    transposed: bool,
) -> (usize, usize, usize, usize) {
    if transposed {
        (place.col, held.cols(), place.row, held.rows())
    } else {
        (place.row, held.rows(), place.col, held.cols())
    }
}

fn far_basis_keys(
    term: usize,
    tgt_pair: (usize, usize),
    src_pair: (usize, usize),
) -> [BasisMapKey; 2] {
    [
        BasisMapKey {
            term,
            is_col: false,
            tgt_cluster: tgt_pair.0,
            src_cluster: src_pair.0,
        },
        BasisMapKey {
            term,
            is_col: true,
            tgt_cluster: tgt_pair.1,
            src_cluster: src_pair.1,
        },
    ]
}

type LocalEntries<T> = (Vec<usize>, Vec<(usize, usize, T)>);

fn collect_near_maps<T: Scalar>(
    pt: &PreparedTerm<'_, T>,
    rn: RoutedNear,
    r_info: (usize, usize),
    c_info: (usize, usize),
) -> (LocalEntries<T>, LocalEntries<T>) {
    let (places, leaves) = pt.matrix.near_blocks();
    let (sr_start, sr_len, sc_start, sc_len) =
        near_src_ranges(places[rn.near_idx], &leaves[rn.near_idx], rn.transposed);
    (
        collect_local_map(&pt.left, sr_start, sr_len, r_info.0, r_info.1),
        collect_local_map(&pt.right, sc_start, sc_len, c_info.0, c_info.1),
    )
}

fn eval_left_times_near<T: Scalar>(
    held: &Held<T>,
    transposed: bool,
    row_entries: &[(usize, usize, T)],
    row_ids: &[usize],
) -> Mat<T> {
    let src_cols = if transposed { held.rows() } else { held.cols() };
    let mut tmp = Mat::zeros(row_ids.len(), src_cols);
    for &(lr, ls, bv) in row_entries {
        let ri = row_ids.binary_search(&lr).unwrap_or(0);
        for cs in 0..src_cols {
            let a = if transposed {
                held_entry(held, cs, ls)
            } else {
                held_entry(held, ls, cs)
            };
            tmp[(ri, cs)] = tmp[(ri, cs)] + bv * a;
        }
    }
    tmp
}

fn eval_mapped_near_compact<T: Scalar>(
    held: &Held<T>,
    transposed: bool,
    scale: T,
    row_entries: &[(usize, usize, T)],
    row_ids: &[usize],
    col_entries: &[(usize, usize, T)],
    col_ids: &[usize],
) -> Mat<T> {
    let (nr, nc) = (row_ids.len(), col_ids.len());
    let mut out = Mat::zeros(nr, nc);
    if nr == 0 || nc == 0 {
        return out;
    }
    let tmp = eval_left_times_near(held, transposed, row_entries, row_ids);
    for &(lc, cs, cv) in col_entries {
        let ci = col_ids.binary_search(&lc).unwrap_or(0);
        let factor = scale * cv;
        for ri in 0..nr {
            out[(ri, ci)] = out[(ri, ci)] + factor * tmp[(ri, cs)];
        }
    }
    out
}

fn add_mapped_near_into_dense<T: Scalar>(
    held: &Held<T>,
    transposed: bool,
    scale: T,
    row_entries: &[(usize, usize, T)],
    row_ids: &[usize],
    col_entries: &[(usize, usize, T)],
    out: &mut Mat<T>,
) {
    if row_ids.is_empty() || col_entries.is_empty() {
        return;
    }
    let tmp = eval_left_times_near(held, transposed, row_entries, row_ids);
    for &(lc, cs, cv) in col_entries {
        let factor = scale * cv;
        let dst_col = out.col_mut(lc);
        for (ri, &lr) in row_ids.iter().enumerate() {
            dst_col[lr] = dst_col[lr] + factor * tmp[(ri, cs)];
        }
    }
}

fn add_sparse_to_sum<T: Scalar>(
    acc: &mut Sum<T>,
    entries: &[RoutedSparse<T>],
    bound: Bound,
) -> Result<(), RslabError> {
    if entries.is_empty() {
        return Ok(());
    }
    let mut rows: Vec<usize> = entries.iter().map(|e| e.local_row).collect();
    rows.sort_unstable();
    rows.dedup();
    let mut cols: Vec<usize> = entries.iter().map(|e| e.local_col).collect();
    cols.sort_unstable();
    cols.dedup();
    let by_rows = rows.len() <= cols.len();
    let rank = rows.len().min(cols.len());
    let eye = Mat::<T>::identity(rank);
    let mut coeff = Mat::zeros(rows.len().max(cols.len()), rank);
    for e in entries {
        let ri = rows.binary_search(&e.local_row).unwrap_or(0);
        let ci = cols.binary_search(&e.local_col).unwrap_or(0);
        let (a, b) = if by_rows { (ci, ri) } else { (ri, ci) };
        coeff[(a, b)] = coeff[(a, b)] + e.value;
    }
    let (u, v) = if by_rows {
        (eye.as_ref(), coeff.as_ref())
    } else {
        (coeff.as_ref(), eye.as_ref())
    };
    add_mapped_pair(acc, T::one(), &rows, u, &cols, v, bound)
}

fn estimate_compose_memory<T: Scalar>(
    tree: &ClusterTree,
    plan: &CompositionPlan<'_, T>,
) -> MemoryPlan {
    let clusters = tree.clusters();
    let sb = std::mem::size_of::<T>() as u64;
    let active_threads = threads().max(1);

    let near_scalars: u64 = plan
        .grid
        .near_specs
        .iter()
        .map(|&(rc, cc)| (clusters[rc].len * clusters[cc].len) as u64)
        .sum();

    let mut unique_basis_scalars = 0u64;
    let mut seen_keys: HashMap<BasisMapKey, usize> = HashMap::new();
    let mut raw_far_scalars = 0u64;
    let mut est_far_coupling_scalars = 0u64;
    let mut est_row_rank = vec![0usize; clusters.len()];
    let mut est_col_rank = vec![0usize; clusters.len()];

    for (fi, &(rc, cc)) in plan.grid.far_specs.iter().enumerate() {
        let (m_t, n_s) = (clusters[rc].len, clusters[cc].len);
        let mut block_rank = 0usize;
        for rf in &plan.far_from_far[fi] {
            let pt = &plan.terms[rf.term];
            let fb = &pt.matrix.far_blocks()[rf.far_idx];
            let src_pair = far_src_clusters(fb.row, fb.col, rf.transposed);
            block_rank = block_rank.saturating_add(coupling_rank(&fb.coupling));
            for key in far_basis_keys(rf.term, (rc, cc), src_pair) {
                let basis = if key.is_col {
                    pt.matrix.col_basis()
                } else {
                    pt.matrix.row_basis()
                };
                let rank = basis.rank(key.src_cluster);
                if seen_keys.insert(key, rank).is_none() {
                    let src_len = basis.tree().clusters()[key.src_cluster].len;
                    let tgt_len = if key.is_col { n_s } else { m_t };
                    unique_basis_scalars += (src_len.min(tgt_len) * rank) as u64;
                }
            }
        }
        for rn in &plan.far_from_near[fi] {
            let (_, near_leaves) = plan.terms[rn.term].matrix.near_blocks();
            let h = &near_leaves[rn.near_idx];
            block_rank = block_rank.saturating_add(h.rows().min(h.cols()));
        }
        if !plan.far_sparse[fi].is_empty() {
            block_rank = block_rank.saturating_add(plan.far_sparse[fi].len().min(m_t).min(n_s));
        }
        let capped = block_rank.min(m_t).min(n_s);
        if capped > 0 {
            let dense_sc = m_t.saturating_mul(n_s);
            let lr_sc = (m_t + n_s).saturating_mul(capped);
            raw_far_scalars += lr_sc.min(dense_sc) as u64;
            est_far_coupling_scalars += (capped * capped) as u64;
            est_row_rank[rc] = est_row_rank[rc].max(capped);
            est_col_rank[cc] = est_col_rank[cc].max(capped);
        }
    }

    for c in (0..clusters.len()).rev() {
        if let Some((c0, c1)) = clusters[c].children {
            let r = est_row_rank[c];
            let k = est_col_rank[c];
            est_row_rank[c0] = est_row_rank[c0].max(r.min(clusters[c0].len));
            est_row_rank[c1] = est_row_rank[c1].max(r.min(clusters[c1].len));
            est_col_rank[c0] = est_col_rank[c0].max(k.min(clusters[c0].len));
            est_col_rank[c1] = est_col_rank[c1].max(k.min(clusters[c1].len));
        }
    }
    let mut basis_scalars = 0u64;
    for (c, info) in clusters.iter().enumerate() {
        match info.children {
            None => {
                basis_scalars += (info.len * (est_row_rank[c] + est_col_rank[c])) as u64;
            }
            Some((c0, c1)) => {
                basis_scalars += ((est_row_rank[c0] + est_row_rank[c1]) * est_row_rank[c]
                    + (est_col_rank[c0] + est_col_rank[c1]) * est_col_rank[c])
                    as u64;
            }
        }
    }

    let factor_bytes = (near_scalars + basis_scalars + est_far_coupling_scalars) * sb;
    let far_phase_peak =
        (unique_basis_scalars + raw_far_scalars + basis_scalars + est_far_coupling_scalars) * sb;
    let max_near_leaf: u64 = plan
        .grid
        .near_specs
        .iter()
        .map(|&(rc, cc)| (clusters[rc].len * clusters[cc].len) as u64)
        .max()
        .unwrap_or(0);
    let near_phase_peak = factor_bytes + max_near_leaf * active_threads as u64 * sb;

    MemoryPlan {
        threads: active_threads,
        nrhs: 0,
        analysis_bytes: plan.input_bytes as u64,
        analysis_growth_bytes: 0,
        factor_bytes,
        factor_peak_bytes: far_phase_peak.max(near_phase_peak) + BOOKKEEPING,
        solve_bytes: 0,
        kept_bytes: 0,
    }
}

impl<T: Scalar> H2Matrix<T> {
    /// Estimates the memory footprint of [`H2Matrix::compose`] symbolically
    /// without materializing dense blocks or running factorizations.
    pub fn compose_memory_plan(
        tree: &ClusterTree,
        admissible: impl Fn(usize, usize) -> bool + Sync,
        terms: &[H2Term<'_, T>],
        sparse: Option<&GeneralCsc<T>>,
        _opts: &H2Options,
    ) -> Result<MemoryPlan, RslabError> {
        let plan = prepare_plan(tree, &admissible, terms, sparse)?;
        Ok(estimate_compose_memory(tree, &plan))
    }

    /// Composes an unsymmetric [`H2Matrix`] on `tree` as
    /// `sum_i term_i.scale * term_i.left * term_i.matrix * term_i.right^T + sparse`
    /// using direct basis transforms and coupling-space recompression without
    /// re-sampling entries or running ACA.
    pub fn compose(
        tree: &ClusterTree,
        admissible: impl Fn(usize, usize) -> bool + Sync,
        terms: &[H2Term<'_, T>],
        sparse: Option<&GeneralCsc<T>>,
        opts: &H2Options,
    ) -> Result<Self, RslabError> {
        let plan = prepare_plan(tree, &admissible, terms, sparse)?;
        let clusters = tree.clusters();
        let n_far = plan.grid.far_specs.len();
        let n_near = plan.grid.near_specs.len();

        let mut key_index: HashMap<BasisMapKey, usize> = HashMap::new();
        let mut keys: Vec<BasisMapKey> = Vec::new();
        for (fi, &(rc, cc)) in plan.grid.far_specs.iter().enumerate() {
            for rf in &plan.far_from_far[fi] {
                let fb = &plan.terms[rf.term].matrix.far_blocks()[rf.far_idx];
                let src_pair = far_src_clusters(fb.row, fb.col, rf.transposed);
                for key in far_basis_keys(rf.term, (rc, cc), src_pair) {
                    if let std::collections::hash_map::Entry::Vacant(entry) = key_index.entry(key) {
                        entry.insert(keys.len());
                        keys.push(key);
                    }
                }
            }
        }

        let basis_flops: f64 = keys
            .iter()
            .map(|k| {
                let pt = &plan.terms[k.term];
                let basis = if k.is_col {
                    pt.matrix.col_basis()
                } else {
                    pt.matrix.row_basis()
                };
                (basis.tree().clusters()[k.src_cluster].len * basis.rank(k.src_cluster).max(1))
                    as f64
            })
            .sum();
        let mapped_bases: Vec<MappedBasis<T>> = map(
            keys.len(),
            Work::of(basis_flops.max(1.0), APPLY_RATE.of::<T>()),
            |i| {
                let key = keys[i];
                let pt = &plan.terms[key.term];
                let (omap, src_basis) = if key.is_col {
                    (&pt.right, pt.matrix.col_basis())
                } else {
                    (&pt.left, pt.matrix.row_basis())
                };
                let tgt_info = clusters[key.tgt_cluster];
                compute_mapped_basis(
                    omap,
                    src_basis,
                    key.src_cluster,
                    tgt_info.start,
                    tgt_info.len,
                )
            },
        );

        let far_flops: f64 = (0..n_far)
            .map(|fi| {
                let (rc, cc) = plan.grid.far_specs[fi];
                let size = (clusters[rc].len + clusters[cc].len) as f64;
                let count = (plan.far_from_far[fi].len()
                    + plan.far_from_near[fi].len()
                    + usize::from(!plan.far_sparse[fi].is_empty()))
                    as f64;
                size * count.max(1.0)
            })
            .sum();
        let bound = opts.basis_bound;
        let far_results: Vec<Result<Leaf<T>, RslabError>> = map(
            n_far,
            Work::of(far_flops.max(1.0), APPLY_RATE.of::<T>()),
            |fi| {
                let (rc, cc) = plan.grid.far_specs[fi];
                let (r_info, c_info) = (clusters[rc], clusters[cc]);
                if plan.far_from_far[fi].is_empty()
                    && plan.far_from_near[fi].is_empty()
                    && plan.far_sparse[fi].is_empty()
                {
                    return Ok(Leaf::LowRank(LowRank::zero(r_info.len, c_info.len)));
                }
                let mut acc = Sum::zero(r_info.len, c_info.len);
                let mut wide = Vec::new();

                for rf in &plan.far_from_far[fi] {
                    let pt = &plan.terms[rf.term];
                    let fb = &pt.matrix.far_blocks()[rf.far_idx];
                    let src_pair = far_src_clusters(fb.row, fb.col, rf.transposed);
                    let [r_key, c_key] = far_basis_keys(rf.term, (rc, cc), src_pair);
                    let row_mb = &mapped_bases[key_index[&r_key]];
                    let col_mb = &mapped_bases[key_index[&c_key]];
                    if row_mb.rows.is_empty() || col_mb.rows.is_empty() {
                        continue;
                    }
                    let Some((u_opt, v_opt)) = coupling_mapped_factors(
                        row_mb.mat.as_ref(),
                        col_mb.mat.as_ref(),
                        &fb.coupling,
                        rf.transposed,
                        &mut wide,
                    ) else {
                        continue;
                    };
                    let u_ref = u_opt.as_ref().map_or(row_mb.mat.as_ref(), Mat::as_ref);
                    let v_ref = v_opt.as_ref().map_or(col_mb.mat.as_ref(), Mat::as_ref);
                    add_mapped_pair(
                        &mut acc,
                        pt.scale,
                        &row_mb.rows,
                        u_ref,
                        &col_mb.rows,
                        v_ref,
                        bound,
                    )?;
                }

                for rn in &plan.far_from_near[fi] {
                    let pt = &plan.terms[rn.term];
                    let (_, leaves) = pt.matrix.near_blocks();
                    let held = &leaves[rn.near_idx];
                    let ((row_ids, row_entries), (col_ids, col_entries)) = collect_near_maps(
                        pt,
                        *rn,
                        (r_info.start, r_info.len),
                        (c_info.start, c_info.len),
                    );
                    if row_ids.is_empty() || col_ids.is_empty() {
                        continue;
                    }
                    let compact = eval_mapped_near_compact(
                        held,
                        rn.transposed,
                        pt.scale,
                        &row_entries,
                        &row_ids,
                        &col_entries,
                        &col_ids,
                    );
                    let lr = LowRank::from_dense_truncated(compact, bound)?;
                    if lr.rank() > 0 {
                        let (u, v) = lr.factors();
                        add_mapped_pair(&mut acc, T::one(), &row_ids, u, &col_ids, v, bound)?;
                    }
                }

                add_sparse_to_sum(&mut acc, &plan.far_sparse[fi], bound)?;

                acc.into_h2_leaf(bound)
            },
        );

        drop(mapped_bases);
        drop(key_index);
        drop(keys);

        let mut raw_far = Vec::with_capacity(n_far);
        let mut promoted_near_places = Vec::new();
        let mut promoted_near_leaves = Vec::new();
        for (fi, res) in far_results.into_iter().enumerate() {
            let leaf = res?;
            let (rc, cc) = plan.grid.far_specs[fi];
            match leaf {
                Leaf::LowRank(block) => raw_far.push(RawFar {
                    row: rc,
                    col: cc,
                    block,
                    low_precision: false,
                }),
                dense @ Leaf::Dense(_) => {
                    promoted_near_places.push(Place {
                        row: clusters[rc].start,
                        col: clusters[cc].start,
                    });
                    promoted_near_leaves.push(Held::Full(dense));
                }
            }
        }

        let compressed = compress_far_blocks(tree, tree, false, raw_far, opts)?;

        let near_flops: f64 = (0..n_near)
            .map(|ni| {
                let (rc, cc) = plan.grid.near_specs[ni];
                (clusters[rc].len * clusters[cc].len) as f64
            })
            .sum();
        let near_built: Vec<(Place, Held<T>)> = map(
            n_near,
            Work::of(near_flops.max(1.0), APPLY_RATE.of::<T>()),
            |ni| {
                let (rc, cc) = plan.grid.near_specs[ni];
                let (r_info, c_info) = (clusters[rc], clusters[cc]);
                let mut out = Mat::zeros(r_info.len, c_info.len);
                let mut wide = Vec::new();

                for rn in &plan.near_from_near[ni] {
                    let pt = &plan.terms[rn.term];
                    let (_, leaves) = pt.matrix.near_blocks();
                    let ((row_ids, row_entries), (_, col_entries)) = collect_near_maps(
                        pt,
                        *rn,
                        (r_info.start, r_info.len),
                        (c_info.start, c_info.len),
                    );
                    add_mapped_near_into_dense(
                        &leaves[rn.near_idx],
                        rn.transposed,
                        pt.scale,
                        &row_entries,
                        &row_ids,
                        &col_entries,
                        &mut out,
                    );
                }

                for rf in &plan.near_from_far[ni] {
                    let pt = &plan.terms[rf.term];
                    let fb = &pt.matrix.far_blocks()[rf.far_idx];
                    let (r_src, c_src) = far_src_clusters(fb.row, fb.col, rf.transposed);
                    let row_mb = compute_mapped_basis(
                        &pt.left,
                        pt.matrix.row_basis(),
                        r_src,
                        r_info.start,
                        r_info.len,
                    );
                    let col_mb = compute_mapped_basis(
                        &pt.right,
                        pt.matrix.col_basis(),
                        c_src,
                        c_info.start,
                        c_info.len,
                    );
                    if row_mb.rows.is_empty() || col_mb.rows.is_empty() {
                        continue;
                    }
                    let (u_sub, v_sub) = if rf.transposed {
                        (col_mb.mat.as_ref(), row_mb.mat.as_ref())
                    } else {
                        (row_mb.mat.as_ref(), col_mb.mat.as_ref())
                    };
                    let sub = coupling_eval_subblock(&fb.coupling, u_sub, v_sub, &mut wide);
                    for (ci, &lc) in col_mb.rows.iter().enumerate() {
                        for (ri, &lr) in row_mb.rows.iter().enumerate() {
                            let val = if rf.transposed {
                                sub[(ci, ri)]
                            } else {
                                sub[(ri, ci)]
                            };
                            out[(lr, lc)] = out[(lr, lc)] + pt.scale * val;
                        }
                    }
                }

                for e in &plan.near_sparse[ni] {
                    out[(e.local_row, e.local_col)] = out[(e.local_row, e.local_col)] + e.value;
                }

                (
                    Place {
                        row: r_info.start,
                        col: c_info.start,
                    },
                    Held::Full(Leaf::Dense(out)),
                )
            },
        );

        let mut near_places = Vec::with_capacity(near_built.len() + promoted_near_places.len());
        let mut near_leaves = Vec::with_capacity(near_built.len() + promoted_near_leaves.len());
        for (place, held) in near_built {
            near_places.push(place);
            near_leaves.push(held);
        }
        near_places.extend(promoted_near_places);
        near_leaves.extend(promoted_near_leaves);

        let col_basis = compressed
            .col_basis
            .unwrap_or_else(|| compressed.row_basis.clone());
        Ok(H2Matrix::from_unsymmetric(
            compressed.row_basis,
            col_basis,
            near_places,
            near_leaves,
            compressed.far,
        ))
    }
}
