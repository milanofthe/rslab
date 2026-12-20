//! Direct algebraic composition of [`H2Matrix`] operators through rectangular
//! sparse maps without re-sampling entries or running ACA.

use std::collections::{BTreeMap, HashMap};

use crate::constants::BOOKKEEPING;
use crate::dense::mat::{gemm, gemm_conj, norm, Mat, MatMut, MatRef};
use crate::dense::qr::{Bound, Qr};
use crate::error::RslabError;
use crate::memory::{nested_bytes, vec_bytes};
use crate::ordering::inverse;
use crate::scalar::Scalar;
use crate::{GeneralCsc, MemoryPlan};
use rspool::{join, map, map_init, map_owned, threads, Work};

use super::access::{held_entry, At};
use super::basis::{
    gram_factor, orthonormal_basis, scale_bound, BasisNode, BasisWeight, ClusterBasis, H2Options,
    SubtreeBasis,
};
use super::coupling::{
    coupling_eval_subblock, coupling_gram_weight, coupling_rank, promote_mat, promote_pair,
    FarBlock,
};
use super::h2_matrix::H2Matrix;
use super::low_rank::LowRank;
use super::matrix::{shape, Held, Kind, Leaf, Node, APPLY_RATE, COPY_RATE};
use super::product::Place;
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
}

/// One summand `scale * left * matrix * right^T` (plain transpose, no
/// conjugation) for [`H2Matrix::compose`] and [`H2ComposePlan`].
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

    fn heap_bytes(&self) -> u64 {
        vec_bytes(&self.col_ptr)
            + vec_bytes(&self.tgt_pos)
            + vec_bytes(&self.values)
            + nested_bytes(&self.cluster_spans)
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

    fn heap_bytes(&self) -> u64 {
        vec_bytes(&self.nodes)
            + vec_bytes(&self.node_clusters)
            + vec_bytes(&self.far_specs)
            + vec_bytes(&self.near_specs)
            + vec_bytes(&self.leaf_to_far)
            + vec_bytes(&self.leaf_to_near)
    }

    fn route_spans(
        &self,
        tree: &ClusterTree,
        row_spans: &[Span],
        col_spans: &[Span],
        stack: &mut Vec<usize>,
        out_leaves: &mut Vec<usize>,
    ) {
        if row_spans.is_empty() || col_spans.is_empty() || self.nodes.is_empty() {
            return;
        }
        let clusters = tree.clusters();
        stack.clear();
        stack.push(0usize);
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

/// Reusable symbolic composition plan that routes source blocks onto a target
/// [`ClusterTree`], estimates memory via [`memory_plan`](Self::memory_plan),
/// and assembles the composed [`H2Matrix`] via [`compose`](Self::compose).
pub struct H2ComposePlan<'a, T: Scalar> {
    tree: &'a ClusterTree,
    grid: TargetGrid,
    terms: Vec<PreparedTerm<'a, T>>,
    far_from_far: Vec<Vec<RoutedFar>>,
    far_from_near: Vec<Vec<RoutedNear>>,
    far_sparse: Vec<Vec<RoutedSparse<T>>>,
    near_from_near: Vec<Vec<RoutedNear>>,
    near_from_far: Vec<Vec<RoutedFar>>,
    near_sparse: Vec<Vec<RoutedSparse<T>>>,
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

fn tree_levels(tree: &ClusterTree) -> Vec<Vec<usize>> {
    let clusters = tree.clusters();
    if clusters.is_empty() {
        return Vec::new();
    }
    let mut levels = Vec::new();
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

fn schur_norm_bound<T: Scalar>(
    omap: &OrderedMap<T>,
    src_start: usize,
    src_len: usize,
    tgt_start: usize,
    tgt_len: usize,
    row_buf: &mut Vec<(usize, f64)>,
) -> f64 {
    if src_len == 0 || tgt_len == 0 {
        return 0.0;
    }
    let tgt_end = tgt_start + tgt_len;
    row_buf.clear();
    let mut norm_1 = 0.0_f64;
    for sp in src_start..src_start + src_len {
        let (rows, vals) = omap.entries_in_target(sp, tgt_start, tgt_end);
        if rows.is_empty() {
            continue;
        }
        let mut col_sum = 0.0_f64;
        for (&tp, &v) in rows.iter().zip(vals) {
            let a = v.magnitude();
            col_sum += a;
            row_buf.push((tp - tgt_start, a));
        }
        if col_sum > norm_1 {
            norm_1 = col_sum;
        }
    }
    if row_buf.is_empty() {
        return 0.0;
    }
    row_buf.sort_unstable_by_key(|&(r, _)| r);
    let mut norm_inf = 0.0_f64;
    let mut i = 0usize;
    while i < row_buf.len() {
        let r = row_buf[i].0;
        let mut row_sum = 0.0_f64;
        while i < row_buf.len() && row_buf[i].0 == r {
            row_sum += row_buf[i].1;
            i += 1;
        }
        if row_sum > norm_inf {
            norm_inf = row_sum;
        }
    }
    norm_1.sqrt() * norm_inf.sqrt()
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

struct CompactSpill<T> {
    far_idx: usize,
    row_cluster: usize,
    col_cluster: usize,
    row_ids: Vec<usize>,
    u: Mat<T>,
    col_ids: Vec<usize>,
    v: Mat<T>,
    w_row: Mat<T>,
    w_col: Mat<T>,
    frobenius: f64,
}

fn make_compact_spill<T: Scalar>(
    far_idx: usize,
    (row_cluster, col_cluster): (usize, usize),
    (row_ids, u): (Vec<usize>, Mat<T>),
    (col_ids, v): (Vec<usize>, Mat<T>),
) -> Option<CompactSpill<T>> {
    let r = u.cols();
    if r == 0 || row_ids.is_empty() || col_ids.is_empty() {
        return None;
    }
    let r_v = Qr::of(v.clone()).r();
    let r_u = Qr::of(u.clone()).r();
    if r_v.rows() == 0 || r_u.rows() == 0 {
        return None;
    }
    let w_row = Mat::from_fn(r, r_v.rows(), |i, j| r_v[(j, i)]);
    let w_col = Mat::from_fn(r, r_u.rows(), |i, j| r_u[(j, i)]);
    let mut prod = Mat::zeros(r_u.rows(), w_row.cols());
    gemm(prod.as_mut(), false, r_u.as_ref(), w_row.as_ref(), T::one());
    let frobenius = norm(prod.col_major());
    if frobenius == 0.0 || !frobenius.is_finite() {
        return None;
    }
    Some(CompactSpill {
        far_idx,
        row_cluster,
        col_cluster,
        row_ids,
        u,
        col_ids,
        v,
        w_row,
        w_col,
        frobenius,
    })
}

fn sparse_spill<T: Scalar>(
    far_idx: usize,
    clusters_pair: (usize, usize),
    entries: &[RoutedSparse<T>],
) -> Option<CompactSpill<T>> {
    if entries.is_empty() {
        return None;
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
    let (u, v) = if by_rows { (eye, coeff) } else { (coeff, eye) };
    make_compact_spill(far_idx, clusters_pair, (rows, u), (cols, v))
}

fn side_basis<'a, T: Scalar>(pt: &'a PreparedTerm<'_, T>, is_col: bool) -> &'a ClusterBasis<T> {
    if is_col {
        pt.matrix.col_basis()
    } else {
        pt.matrix.row_basis()
    }
}

fn side_map<'a, T: Scalar>(pt: &'a PreparedTerm<'_, T>, is_col: bool) -> &'a OrderedMap<T> {
    if is_col {
        &pt.right
    } else {
        &pt.left
    }
}

fn reduce_weights<T: Scalar>(k_src: usize, mut mats: Vec<Mat<T>>) -> Mat<T> {
    if mats.is_empty() || k_src == 0 {
        return Mat::zeros(k_src, 0);
    }
    if mats.len() == 1 && mats[0].cols() <= k_src {
        return mats.pop().unwrap_or_else(|| Mat::zeros(k_src, 0));
    }
    let refs: Vec<MatRef<'_, T>> = mats.iter().map(Mat::as_ref).collect();
    gram_factor(k_src, &refs)
}

fn merge_sorted_weights<T: Scalar>(
    terms: &[PreparedTerm<'_, T>],
    is_col: bool,
    a: Vec<((usize, usize), Mat<T>)>,
    b: Vec<((usize, usize), Mat<T>)>,
) -> Vec<((usize, usize), Mat<T>)> {
    if a.is_empty() {
        return b;
    }
    if b.is_empty() {
        return a;
    }
    let mut out = Vec::with_capacity(a.len() + b.len());
    let mut ia = a.into_iter().peekable();
    let mut ib = b.into_iter().peekable();
    loop {
        match (ia.peek(), ib.peek()) {
            (Some(&(ka, _)), Some(&(kb, _))) => {
                if ka < kb {
                    if let Some(item) = ia.next() {
                        out.push(item);
                    }
                } else if kb < ka {
                    if let Some(item) = ib.next() {
                        out.push(item);
                    }
                } else if let (Some((k, wa)), Some((_, wb))) = (ia.next(), ib.next()) {
                    let k_src = side_basis(&terms[k.0], is_col).rank(k.1);
                    let w = gram_factor(k_src, &[wa.as_ref(), wb.as_ref()]);
                    if w.cols() > 0 {
                        out.push((k, w));
                    }
                }
            }
            (Some(_), None) => {
                out.extend(ia);
                break;
            }
            (None, Some(_)) => {
                out.extend(ib);
                break;
            }
            (None, None) => break,
        }
    }
    out
}

fn lookup_sorted<'a, K: Ord, V>(items: &'a [(K, V)], key: &K) -> Option<&'a V> {
    items
        .binary_search_by(|(k, _)| k.cmp(key))
        .ok()
        .map(|i| &items[i].1)
}

fn scatter_compact_sample<T: Scalar>(
    full_rows: usize,
    rows: &[usize],
    compact: MatRef<'_, T>,
) -> Mat<T> {
    let cols = compact.cols();
    if rows.len() == full_rows {
        return compact.to_mat();
    }
    let mut full = Mat::zeros(full_rows, cols);
    for col in 0..cols {
        let dst = full.col_mut(col);
        for (i, &r) in rows.iter().enumerate() {
            dst[r] = compact.get(i, col);
        }
    }
    full
}

fn project_compact_rows<T: Scalar>(
    basis: MatRef<'_, T>,
    rows: &[usize],
    mat: MatRef<'_, T>,
) -> Mat<T> {
    let k = basis.cols();
    let cols = mat.cols();
    let mut out = Mat::zeros(k, cols);
    if k == 0 || cols == 0 || rows.is_empty() {
        return out;
    }
    if rows.len() == basis.rows() {
        gemm_conj(out.as_mut(), false, basis.t(), mat, T::one());
        return out;
    }
    let mut sub = Mat::zeros(rows.len(), k);
    for j in 0..k {
        let dst = sub.col_mut(j);
        if let Some(src) = basis.col(j) {
            for (i, &r) in rows.iter().enumerate() {
                dst[i] = src[r];
            }
        } else {
            for (i, &r) in rows.iter().enumerate() {
                dst[i] = basis.get(r, j);
            }
        }
    }
    gemm_conj(out.as_mut(), false, sub.as_ref().t(), mat, T::one());
    out
}

fn project_dense<T: Scalar>(basis: MatRef<'_, T>, mat: MatRef<'_, T>) -> Mat<T> {
    let k = basis.cols();
    let cols = mat.cols();
    let mut out = Mat::zeros(k, cols);
    if k > 0 && cols > 0 && basis.rows() > 0 {
        gemm_conj(out.as_mut(), false, basis.t(), mat, T::one());
    }
    out
}

fn stack_optional<T: Scalar>(
    k0: usize,
    k1: usize,
    cols: usize,
    top: Option<&Mat<T>>,
    bot: Option<&Mat<T>>,
) -> Mat<T> {
    let mut out = Mat::zeros(k0 + k1, cols);
    if let Some(m0) = top {
        if k0 > 0 && m0.rows() == k0 {
            for c in 0..cols {
                out.col_mut(c)[..k0].copy_from_slice(m0.col(c));
            }
        }
    }
    if let Some(m1) = bot {
        if k1 > 0 && m1.rows() == k1 {
            for c in 0..cols {
                out.col_mut(c)[k0..k0 + k1].copy_from_slice(m1.col(c));
            }
        }
    }
    out
}

fn collect_spill_clusters(
    tree: &ClusterTree,
    c: usize,
    tgt_start: usize,
    ids: &[usize],
    spill_idx: usize,
    spill_at: &mut [Vec<usize>],
) {
    let info = tree.clusters()[c];
    let rel_start = info.start - tgt_start;
    let rel_end = rel_start + info.len;
    let lo = ids.partition_point(|&id| id < rel_start);
    if lo >= ids.len() || ids[lo] >= rel_end {
        return;
    }
    spill_at[c].push(spill_idx);
    if let Some((c0, c1)) = info.children {
        collect_spill_clusters(tree, c0, tgt_start, ids, spill_idx, spill_at);
        collect_spill_clusters(tree, c1, tgt_start, ids, spill_idx, spill_at);
    }
}

fn spill_weight_scale<T: Scalar>(
    spill: &CompactSpill<T>,
    opts: &H2Options,
    block_est: Option<&[f64]>,
) -> Option<f64> {
    match opts.weight {
        BasisWeight::Global => Some(1.0),
        BasisWeight::PerBlock => {
            let est = block_est.map_or(spill.frobenius, |b| b[spill.far_idx]);
            let inv = 1.0 / est;
            (est > 0.0 && inv.is_finite()).then_some(inv)
        }
    }
}

type TermMats<T> = Vec<((usize, usize), Mat<T>)>;

struct SideBuildResult<T: Scalar> {
    basis: ClusterBasis<T>,
    transforms: Vec<TermMats<T>>,
    spill_proj: Vec<Mat<T>>,
}

type ClusterBuildOut<T> = (
    usize,
    BasisNode<T>,
    TermMats<T>,
    Vec<(usize, Mat<T>)>,
    Vec<(usize, Mat<T>)>,
);

#[allow(clippy::too_many_arguments)]
fn build_side_basis<T: Scalar>(
    plan: &H2ComposePlan<'_, T>,
    is_col: bool,
    levels: &[Vec<usize>],
    norm_map: &HashMap<BasisMapKey, f64>,
    block_est: Option<&[f64]>,
    spills: &[CompactSpill<T>],
    opts: &H2Options,
) -> Result<SideBuildResult<T>, RslabError> {
    let clusters = plan.tree.clusters();
    let n_clusters = clusters.len();
    if n_clusters == 0 {
        let core = SubtreeBasis::from_full_nodes(plan.tree, Vec::new());
        return Ok(SideBuildResult {
            basis: ClusterBasis::from_core(plan.tree.clone(), core),
            transforms: Vec::new(),
            spill_proj: Vec::new(),
        });
    }

    let mut far_by_side: Vec<Vec<usize>> = (0..n_clusters).map(|_| Vec::new()).collect();
    for (fi, &(rc, cc)) in plan.grid.far_specs.iter().enumerate() {
        if !plan.far_from_far[fi].is_empty() {
            far_by_side[if is_col { cc } else { rc }].push(fi);
        }
    }

    let direct_work_items: usize = far_by_side
        .iter()
        .map(|fs| {
            fs.iter()
                .map(|&fi| plan.far_from_far[fi].len())
                .sum::<usize>()
        })
        .sum();
    let mut direct_weights: Vec<TermMats<T>> = map(
        n_clusters,
        Work::of(direct_work_items.max(1) as f64, APPLY_RATE.of::<T>()),
        |c| {
            if far_by_side[c].is_empty() {
                return Vec::new();
            }
            let mut grouped: BTreeMap<(usize, usize), Vec<Mat<T>>> = BTreeMap::new();
            for &fi in &far_by_side[c] {
                let (rc, cc) = plan.grid.far_specs[fi];
                let other_tgt_c = if is_col { rc } else { cc };
                for rf in &plan.far_from_far[fi] {
                    let pt = &plan.terms[rf.term];
                    let fb = &pt.matrix.far_blocks()[rf.far_idx];
                    let (r_src, c_src) = far_src_clusters(fb.row, fb.col, rf.transposed);
                    let (src_c, other_src_c) = if is_col {
                        (c_src, r_src)
                    } else {
                        (r_src, c_src)
                    };
                    let this_norm = norm_map
                        .get(&BasisMapKey {
                            term: rf.term,
                            is_col,
                            tgt_cluster: c,
                            src_cluster: src_c,
                        })
                        .copied()
                        .unwrap_or(0.0);
                    let other_norm = norm_map
                        .get(&BasisMapKey {
                            term: rf.term,
                            is_col: !is_col,
                            tgt_cluster: other_tgt_c,
                            src_cluster: other_src_c,
                        })
                        .copied()
                        .unwrap_or(0.0);
                    if this_norm == 0.0 || other_norm == 0.0 {
                        continue;
                    }
                    let scale_factor = match opts.weight {
                        BasisWeight::Global => pt.scale.magnitude() * other_norm,
                        BasisWeight::PerBlock => {
                            let est = block_est.map_or(0.0, |b| b[fi]);
                            if est == 0.0 || !est.is_finite() {
                                continue;
                            }
                            (pt.scale.magnitude() * other_norm) / est
                        }
                    };
                    if scale_factor == 0.0 || !scale_factor.is_finite() {
                        continue;
                    }
                    let weight_is_col = is_col ^ rf.transposed;
                    let Some(mut w) =
                        coupling_gram_weight(&fb.coupling, weight_is_col, BasisWeight::Global)
                    else {
                        continue;
                    };
                    let scale_t = T::from_real(scale_factor);
                    for entry in w.col_major_mut() {
                        *entry = *entry * scale_t;
                    }
                    grouped.entry((rf.term, src_c)).or_default().push(w);
                }
            }
            let mut out = Vec::with_capacity(grouped.len());
            for (key, mats) in grouped {
                let k_src = side_basis(&plan.terms[key.0], is_col).rank(key.1);
                let w = reduce_weights(k_src, mats);
                if w.cols() > 0 {
                    out.push((key, w));
                }
            }
            out
        },
    );

    let direct_keys: Vec<Vec<(usize, usize)>> = direct_weights
        .iter()
        .map(|ws| ws.iter().map(|&(k, _)| k).collect())
        .collect();

    let mut inherited_weights: Vec<TermMats<T>> = (0..n_clusters).map(|_| Vec::new()).collect();
    let mut total_weights: Vec<TermMats<T>> = (0..n_clusters).map(|_| Vec::new()).collect();

    for level in levels {
        let mut level_inputs: Vec<(usize, TermMats<T>, TermMats<T>)> =
            Vec::with_capacity(level.len());
        let mut merge_flops = 0usize;
        for &c in level {
            let dw = std::mem::take(&mut direct_weights[c]);
            let iw = std::mem::take(&mut inherited_weights[c]);
            if !dw.is_empty() && !iw.is_empty() {
                for (_, w) in &dw {
                    merge_flops =
                        merge_flops.saturating_add(w.rows().saturating_mul(w.rows()).max(1));
                }
            }
            level_inputs.push((c, dw, iw));
        }
        let merged: Vec<(usize, TermMats<T>)> = map_owned(
            level_inputs,
            Work::of(merge_flops.max(1) as f64, APPLY_RATE.of::<T>()),
            |(c, dw, iw)| (c, merge_sorted_weights(&plan.terms, is_col, dw, iw)),
        );
        for (c, ws) in merged {
            if let Some((c0, c1)) = clusters[c].children {
                let (i0, i1) = (clusters[c0], clusters[c1]);
                for (key, w) in &ws {
                    let spans = &side_map(&plan.terms[key.0], is_col).cluster_spans[key.1];
                    if spans_intersect(spans, i0.start, i0.start + i0.len) {
                        inherited_weights[c0].push((*key, w.clone()));
                    }
                    if spans_intersect(spans, i1.start, i1.start + i1.len) {
                        inherited_weights[c1].push((*key, w.clone()));
                    }
                }
            }
            total_weights[c] = ws;
        }
    }

    let mut spill_at: Vec<Vec<usize>> = (0..n_clusters).map(|_| Vec::new()).collect();
    for (si, spill) in spills.iter().enumerate() {
        let (tgt_c, ids) = if is_col {
            (spill.col_cluster, &spill.col_ids)
        } else {
            (spill.row_cluster, &spill.row_ids)
        };
        collect_spill_clusters(
            plan.tree,
            tgt_c,
            clusters[tgt_c].start,
            ids,
            si,
            &mut spill_at,
        );
    }

    let level_bound = scale_bound(opts.basis_bound, levels.len());
    let mut nodes: Vec<BasisNode<T>> = (0..n_clusters)
        .map(|c| BasisNode::Leaf(Mat::zeros(clusters[c].len, 0)))
        .collect();
    let mut transforms: Vec<TermMats<T>> = (0..n_clusters).map(|_| Vec::new()).collect();
    let mut spill_carry: Vec<Vec<(usize, Mat<T>)>> = (0..n_clusters).map(|_| Vec::new()).collect();
    let mut final_spill_proj: Vec<Mat<T>> = (0..spills.len()).map(|_| Mat::zeros(0, 0)).collect();

    for level in levels.iter().rev() {
        let level_flops: usize = level
            .iter()
            .map(|&c| {
                let rows = match clusters[c].children {
                    None => clusters[c].len,
                    Some((c0, c1)) => nodes[c0].rank() + nodes[c1].rank(),
                };
                let cols: usize = total_weights[c]
                    .iter()
                    .map(|(_, w)| w.cols())
                    .sum::<usize>()
                    + spill_at[c]
                        .iter()
                        .map(|&si| {
                            if is_col {
                                spills[si].w_col.cols()
                            } else {
                                spills[si].w_row.cols()
                            }
                        })
                        .sum::<usize>();
                rows.saturating_mul(cols).saturating_mul(rows.max(1))
            })
            .sum();

        let level_out: Vec<Result<ClusterBuildOut<T>, RslabError>> = map(
            level.len(),
            Work::of(level_flops.max(1) as f64, APPLY_RATE.of::<T>()),
            |idx| {
                let c = level[idx];
                let info = clusters[c];
                let tw = &total_weights[c];
                let sp_list = &spill_at[c];

                match info.children {
                    None => {
                        let mut samples: Vec<Mat<T>> = Vec::with_capacity(tw.len() + sp_list.len());
                        let mut leaf_mbs: Vec<((usize, usize), MappedBasis<T>)> =
                            Vec::with_capacity(tw.len());
                        for (key, w) in tw {
                            let pt = &plan.terms[key.0];
                            let mb = compute_mapped_basis(
                                side_map(pt, is_col),
                                side_basis(pt, is_col),
                                key.1,
                                info.start,
                                info.len,
                            );
                            if mb.rows.is_empty() {
                                continue;
                            }
                            let mut ws_compact = Mat::zeros(mb.rows.len(), w.cols());
                            gemm(
                                ws_compact.as_mut(),
                                false,
                                mb.mat.as_ref(),
                                w.as_ref(),
                                T::one(),
                            );
                            samples.push(scatter_compact_sample(
                                info.len,
                                &mb.rows,
                                ws_compact.as_ref(),
                            ));
                            leaf_mbs.push((*key, mb));
                        }

                        let mut leaf_spills: Vec<(usize, Vec<usize>, usize, usize)> =
                            Vec::with_capacity(sp_list.len());
                        for &si in sp_list {
                            let spill = &spills[si];
                            let (tgt_c, ids, factor, w_spill) = if is_col {
                                (spill.col_cluster, &spill.col_ids, &spill.v, &spill.w_col)
                            } else {
                                (spill.row_cluster, &spill.row_ids, &spill.u, &spill.w_row)
                            };
                            let rel_start = info.start - clusters[tgt_c].start;
                            let rel_end = rel_start + info.len;
                            let lo = ids.partition_point(|&id| id < rel_start);
                            let hi = lo + ids[lo..].partition_point(|&id| id < rel_end);
                            if lo == hi {
                                continue;
                            }
                            let local_rows: Vec<usize> =
                                ids[lo..hi].iter().map(|&id| id - rel_start).collect();
                            let factor_sub = factor.as_ref().sub(lo, hi - lo, 0, factor.cols());
                            if let Some(scale) = spill_weight_scale(spill, opts, block_est) {
                                let mut ws_compact = Mat::zeros(hi - lo, w_spill.cols());
                                gemm(
                                    ws_compact.as_mut(),
                                    false,
                                    factor_sub,
                                    w_spill.as_ref(),
                                    T::from_real(scale),
                                );
                                samples.push(scatter_compact_sample(
                                    info.len,
                                    &local_rows,
                                    ws_compact.as_ref(),
                                ));
                            }
                            leaf_spills.push((si, local_rows, lo, hi));
                        }

                        let refs: Vec<MatRef<'_, T>> = samples.iter().map(Mat::as_ref).collect();
                        let u_l = orthonormal_basis(info.len, &refs, level_bound)?;
                        drop(samples);

                        let mut out_t = Vec::with_capacity(leaf_mbs.len());
                        if u_l.cols() > 0 {
                            for (key, mb) in leaf_mbs {
                                let t_mat =
                                    project_compact_rows(u_l.as_ref(), &mb.rows, mb.mat.as_ref());
                                out_t.push((key, t_mat));
                            }
                        }

                        let mut carried_sp = Vec::new();
                        let mut finished_sp = Vec::new();
                        for (si, local_rows, lo, hi) in leaf_spills {
                            let spill = &spills[si];
                            let (tgt_c, factor) = if is_col {
                                (spill.col_cluster, &spill.v)
                            } else {
                                (spill.row_cluster, &spill.u)
                            };
                            let factor_sub = factor.as_ref().sub(lo, hi - lo, 0, factor.cols());
                            let proj = project_compact_rows(u_l.as_ref(), &local_rows, factor_sub);
                            if c == tgt_c {
                                finished_sp.push((si, proj));
                            } else if u_l.cols() > 0 {
                                carried_sp.push((si, proj));
                            }
                        }

                        Ok((c, BasisNode::Leaf(u_l), out_t, carried_sp, finished_sp))
                    }
                    Some((c0, c1)) => {
                        let k0 = nodes[c0].rank();
                        let k1 = nodes[c1].rank();
                        let rows = k0 + k1;

                        let mut samples: Vec<Mat<T>> = Vec::with_capacity(tw.len() + sp_list.len());
                        let mut lifted_keys: Vec<((usize, usize), Mat<T>)> =
                            Vec::with_capacity(tw.len());
                        for (key, w) in tw {
                            let t0 = lookup_sorted(&transforms[c0], key);
                            let t1 = lookup_sorted(&transforms[c1], key);
                            if t0.is_none() && t1.is_none() {
                                continue;
                            }
                            let k_src = side_basis(&plan.terms[key.0], is_col).rank(key.1);
                            let m_hat = stack_optional(k0, k1, k_src, t0, t1);
                            if rows > 0 && w.cols() > 0 {
                                let mut ws = Mat::zeros(rows, w.cols());
                                gemm(ws.as_mut(), false, m_hat.as_ref(), w.as_ref(), T::one());
                                samples.push(ws);
                            }
                            lifted_keys.push((*key, m_hat));
                        }

                        let mut lifted_spills: Vec<(usize, Mat<T>)> =
                            Vec::with_capacity(sp_list.len());
                        for &si in sp_list {
                            let p0 = lookup_sorted(&spill_carry[c0], &si);
                            let p1 = lookup_sorted(&spill_carry[c1], &si);
                            if p0.is_none() && p1.is_none() {
                                continue;
                            }
                            let spill = &spills[si];
                            let r_s = spill.u.cols();
                            let w_spill = if is_col { &spill.w_col } else { &spill.w_row };
                            let s_hat = stack_optional(k0, k1, r_s, p0, p1);
                            if rows > 0 && w_spill.cols() > 0 {
                                if let Some(scale) = spill_weight_scale(spill, opts, block_est) {
                                    let mut ws = Mat::zeros(rows, w_spill.cols());
                                    gemm(
                                        ws.as_mut(),
                                        false,
                                        s_hat.as_ref(),
                                        w_spill.as_ref(),
                                        T::from_real(scale),
                                    );
                                    samples.push(ws);
                                }
                            }
                            lifted_spills.push((si, s_hat));
                        }

                        let refs: Vec<MatRef<'_, T>> = samples.iter().map(Mat::as_ref).collect();
                        let e_c = orthonormal_basis(rows, &refs, level_bound)?;
                        drop(samples);

                        let mut out_t = Vec::with_capacity(lifted_keys.len());
                        if e_c.cols() > 0 {
                            for (key, m_hat) in lifted_keys {
                                let t_mat = project_dense(e_c.as_ref(), m_hat.as_ref());
                                out_t.push((key, t_mat));
                            }
                        }

                        let mut carried_sp = Vec::new();
                        let mut finished_sp = Vec::new();
                        for (si, s_hat) in lifted_spills {
                            let spill = &spills[si];
                            let tgt_c = if is_col {
                                spill.col_cluster
                            } else {
                                spill.row_cluster
                            };
                            let proj = project_dense(e_c.as_ref(), s_hat.as_ref());
                            if c == tgt_c {
                                finished_sp.push((si, proj));
                            } else if e_c.cols() > 0 {
                                carried_sp.push((si, proj));
                            }
                        }

                        Ok((
                            c,
                            BasisNode::Transfer {
                                matrix: e_c,
                                left_rank: k0,
                                right_rank: k1,
                            },
                            out_t,
                            carried_sp,
                            finished_sp,
                        ))
                    }
                }
            },
        );

        for item in level_out {
            let (c, node, out_t, carried_sp, finished_sp) = item?;
            nodes[c] = node;
            transforms[c] = out_t;
            spill_carry[c] = carried_sp;
            for (si, proj) in finished_sp {
                final_spill_proj[si] = proj;
            }
            let _ = std::mem::take(&mut total_weights[c]);
        }

        for &c in level {
            if let Some((c0, c1)) = clusters[c].children {
                for ch in [c0, c1] {
                    let keep = &direct_keys[ch];
                    if keep.is_empty() {
                        let _ = std::mem::take(&mut transforms[ch]);
                    } else {
                        transforms[ch].retain(|(k, _)| keep.binary_search(k).is_ok());
                    }
                    let _ = std::mem::take(&mut spill_carry[ch]);
                }
            }
        }
    }

    let core = SubtreeBasis::from_full_nodes(plan.tree, nodes);
    Ok(SideBuildResult {
        basis: ClusterBasis::from_core(plan.tree.clone(), core),
        transforms,
        spill_proj: final_spill_proj,
    })
}

fn add_projected_coupling<T: Scalar>(
    s: MatMut<'_, T>,
    scale: T,
    t_r: MatRef<'_, T>,
    t_c: MatRef<'_, T>,
    coupling: &Held<T>,
    transposed: bool,
    wide: &mut Vec<T>,
) {
    let apply_dense = |s_src: MatRef<'_, T>, out: MatMut<'_, T>| {
        let s_eff = if transposed { s_src.t() } else { s_src };
        super::coupling::gemm_chain_3(t_r, s_eff, t_c.t(), scale, true, out);
    };
    let apply_lr = |a: MatRef<'_, T>, b: MatRef<'_, T>, out: MatMut<'_, T>| {
        let (left, right) = if transposed { (b, a) } else { (a, b) };
        let r = left.cols();
        if r == 0 || t_r.rows() == 0 || t_c.rows() == 0 {
            return;
        }
        let mut ua = Mat::zeros(t_r.rows(), r);
        gemm(ua.as_mut(), false, t_r, left, T::one());
        let mut vb = Mat::zeros(t_c.rows(), r);
        gemm(vb.as_mut(), false, t_c, right, T::one());
        gemm(out, true, ua.as_ref(), vb.as_ref().t(), scale);
    };

    match coupling {
        Held::Full(Leaf::Dense(src)) => apply_dense(src.as_ref(), s),
        Held::Low(Leaf::Dense(src)) => apply_dense(promote_mat(src.as_ref(), wide), s),
        Held::Full(Leaf::LowRank(lr)) => {
            let (a, b) = lr.factors();
            apply_lr(a, b, s);
        }
        Held::Low(Leaf::LowRank(lr)) => {
            let (a, b) = lr.factors();
            let (aw, bw) = promote_pair(a, b, wide);
            apply_lr(aw, bw, s);
        }
    }
}

fn compress_coupling<T: Scalar>(s: Mat<T>, bound: Bound) -> Result<Held<T>, RslabError> {
    let (kr, kc) = (s.rows(), s.cols());
    if kr == 0 || kc == 0 {
        return Ok(Held::Full(Leaf::LowRank(LowRank::zero(kr, kc))));
    }
    let f = norm(s.col_major());
    if f == 0.0 {
        return Ok(Held::Full(Leaf::LowRank(LowRank::zero(kr, kc))));
    }
    if kr <= 1 || kc <= 1 {
        return Ok(Held::Full(if f <= bound.at(f) {
            Leaf::LowRank(LowRank::zero(kr, kc))
        } else {
            Leaf::Dense(s)
        }));
    }
    let lr = LowRank::from_dense_truncated(s.clone(), bound)?;
    if lr.rank() == 0 {
        Ok(Held::Full(Leaf::LowRank(LowRank::zero(kr, kc))))
    } else if (kr + kc).saturating_mul(lr.rank()) < kr.saturating_mul(kc) {
        Ok(Held::Full(Leaf::LowRank(lr)))
    } else {
        Ok(Held::Full(Leaf::Dense(s)))
    }
}

struct SideMemoryEstimate {
    rank_bound: Vec<usize>,
    basis_scalars: u64,
    weight_scalars: u64,
    direct_transform_scalars: u64,
    peak_transform_scalars: u64,
    spill_proj_scalars: u64,
    worker_basis_scratch: u64,
    max_src_rank: usize,
}

fn count_mapped_targets<T: Scalar>(
    omap: &OrderedMap<T>,
    src_start: usize,
    src_len: usize,
    tgt_start: usize,
    tgt_end: usize,
    buf: &mut Vec<usize>,
) -> usize {
    buf.clear();
    for sp in src_start..src_start + src_len {
        let (rows, _) = omap.entries_in_target(sp, tgt_start, tgt_end);
        buf.extend_from_slice(rows);
    }
    buf.sort_unstable();
    buf.dedup();
    buf.len()
}

fn estimate_side_memory<T: Scalar>(
    plan: &H2ComposePlan<'_, T>,
    levels: &[Vec<usize>],
    block_spill_rank: &[usize],
    active_threads: usize,
    is_col: bool,
) -> SideMemoryEstimate {
    let clusters = plan.tree.clusters();
    let n_clusters = clusters.len();
    let mut direct_keys: Vec<Vec<(usize, usize)>> = (0..n_clusters).map(|_| Vec::new()).collect();
    let mut direct_spill_rank = vec![0usize; n_clusters];

    for (fi, &(rc, cc)) in plan.grid.far_specs.iter().enumerate() {
        let tgt_c = if is_col { cc } else { rc };
        direct_spill_rank[tgt_c] = direct_spill_rank[tgt_c].saturating_add(block_spill_rank[fi]);
        for rf in &plan.far_from_far[fi] {
            let fb = &plan.terms[rf.term].matrix.far_blocks()[rf.far_idx];
            let (r_src, c_src) = far_src_clusters(fb.row, fb.col, rf.transposed);
            let src_c = if is_col { c_src } else { r_src };
            direct_keys[tgt_c].push((rf.term, src_c));
        }
    }
    for keys in &mut direct_keys {
        keys.sort_unstable();
        keys.dedup();
    }

    let mut active_keys: Vec<Vec<(usize, usize)>> = (0..n_clusters).map(|_| Vec::new()).collect();
    let mut total_spill_rank = vec![0usize; n_clusters];
    let mut active_rank_sum = vec![0usize; n_clusters];
    let mut rank_bound = vec![0usize; n_clusters];

    for level in levels {
        for &c in level {
            active_keys[c].extend_from_slice(&direct_keys[c]);
            active_keys[c].sort_unstable();
            active_keys[c].dedup();
            total_spill_rank[c] = total_spill_rank[c].saturating_add(direct_spill_rank[c]);
            let mut sum_src = 0usize;
            for &(term, src_c) in &active_keys[c] {
                sum_src = sum_src.saturating_add(side_basis(&plan.terms[term], is_col).rank(src_c));
            }
            let total_r = sum_src.saturating_add(total_spill_rank[c]);
            active_rank_sum[c] = total_r;
            rank_bound[c] = clusters[c].len.min(total_r);
            if let Some((c0, c1)) = clusters[c].children {
                let (i0, i1) = (clusters[c0], clusters[c1]);
                for idx in 0..active_keys[c].len() {
                    let (term, src_c) = active_keys[c][idx];
                    let spans = &side_map(&plan.terms[term], is_col).cluster_spans[src_c];
                    if spans_intersect(spans, i0.start, i0.start + i0.len) {
                        active_keys[c0].push((term, src_c));
                    }
                    if spans_intersect(spans, i1.start, i1.start + i1.len) {
                        active_keys[c1].push((term, src_c));
                    }
                }
                let sp_r = total_spill_rank[c];
                total_spill_rank[c0] = total_spill_rank[c0].saturating_add(sp_r);
                total_spill_rank[c1] = total_spill_rank[c1].saturating_add(sp_r);
            }
        }
    }

    for level in levels.iter().rev() {
        for &c in level {
            if let Some((c0, c1)) = clusters[c].children {
                rank_bound[c] = rank_bound[c].min(rank_bound[c0].saturating_add(rank_bound[c1]));
            }
        }
    }

    let mut basis_scalars = 0u64;
    let mut weight_scalars = 0u64;
    let mut direct_transform_scalars = 0u64;
    let mut spill_proj_scalars = 0u64;
    let mut cluster_scratch = vec![0u64; n_clusters];
    let mut max_src_rank = 0usize;

    for (c, info) in clusters.iter().enumerate() {
        let rc = rank_bound[c];
        let rows = match info.children {
            None => {
                basis_scalars = basis_scalars.saturating_add((info.len * rc) as u64);
                info.len
            }
            Some((c0, c1)) => {
                let child_sum = rank_bound[c0] + rank_bound[c1];
                basis_scalars = basis_scalars.saturating_add((child_sum * rc) as u64);
                child_sum
            }
        };
        for &(term, src_c) in &active_keys[c] {
            let k_src = side_basis(&plan.terms[term], is_col).rank(src_c);
            max_src_rank = max_src_rank.max(k_src);
            weight_scalars = weight_scalars.saturating_add((k_src * k_src) as u64);
        }
        for &(term, src_c) in &direct_keys[c] {
            let k_src = side_basis(&plan.terms[term], is_col).rank(src_c);
            direct_transform_scalars = direct_transform_scalars.saturating_add((rc * k_src) as u64);
        }
        spill_proj_scalars = spill_proj_scalars.saturating_add((rc * direct_spill_rank[c]) as u64);

        let cols = active_rank_sum[c] as u64;
        let r64 = rows as u64;
        cluster_scratch[c] = r64
            .saturating_mul(cols)
            .saturating_add(r64.saturating_mul(r64).saturating_mul(2));
    }

    let mut worker_basis_scratch = 0u64;
    let mut level_buf = Vec::new();
    for level in levels {
        level_buf.clear();
        level_buf.extend(level.iter().map(|&c| cluster_scratch[c]));
        level_buf.sort_unstable_by(|a, b| b.cmp(a));
        let concurrent = active_threads.min(level_buf.len());
        let level_sum: u64 = level_buf.iter().take(concurrent).copied().sum();
        worker_basis_scratch = worker_basis_scratch.max(level_sum);
    }

    let mut level_inherited = Vec::with_capacity(levels.len());
    for level in levels {
        let mut inh = 0u64;
        for &c in level {
            let rc = rank_bound[c];
            for &(term, src_c) in &active_keys[c] {
                if direct_keys[c].binary_search(&(term, src_c)).is_err() {
                    let k_src = side_basis(&plan.terms[term], is_col).rank(src_c);
                    inh = inh.saturating_add((rc * k_src) as u64);
                }
            }
        }
        level_inherited.push(inh);
    }
    let mut peak_transform_scalars = direct_transform_scalars;
    for d in 0..level_inherited.len() {
        let next_inh = level_inherited.get(d + 1).copied().unwrap_or(0);
        let live = direct_transform_scalars
            .saturating_add(level_inherited[d])
            .saturating_add(next_inh);
        peak_transform_scalars = peak_transform_scalars.max(live);
    }

    SideMemoryEstimate {
        rank_bound,
        basis_scalars,
        weight_scalars,
        direct_transform_scalars,
        peak_transform_scalars,
        spill_proj_scalars,
        worker_basis_scratch,
        max_src_rank,
    }
}

fn route_and_scatter<T: Scalar, R: Copy + Sync>(
    grid: &TargetGrid,
    jobs: Vec<R>,
    to_far: &mut [Vec<R>],
    to_near: &mut [Vec<R>],
    route_one: impl Fn(R, &mut Vec<usize>, &mut Vec<usize>) + Sync,
) {
    let hits: Vec<Vec<usize>> = map_init(
        jobs.len(),
        Work::of(jobs.len().max(1) as f64, COPY_RATE.of::<T>()),
        Vec::new,
        |stack, idx| {
            let mut leaf_hits = Vec::new();
            route_one(jobs[idx], stack, &mut leaf_hits);
            leaf_hits
        },
    );
    for (job, leaf_hits) in jobs.into_iter().zip(hits) {
        for leaf in leaf_hits {
            if let Some(fi) = grid.leaf_to_far[leaf] {
                to_far[fi].push(job);
            } else if let Some(ni) = grid.leaf_to_near[leaf] {
                to_near[ni].push(job);
            }
        }
    }
}

fn collect_near_basis_keys<T: Scalar>(
    terms: &[PreparedTerm<'_, T>],
    near_specs: &[(usize, usize)],
    near_from_far: &[Vec<RoutedFar>],
) -> (HashMap<BasisMapKey, usize>, Vec<BasisMapKey>) {
    let mut index: HashMap<BasisMapKey, usize> = HashMap::new();
    let mut keys: Vec<BasisMapKey> = Vec::new();
    for (ni, &(rc, cc)) in near_specs.iter().enumerate() {
        for rf in &near_from_far[ni] {
            let fb = &terms[rf.term].matrix.far_blocks()[rf.far_idx];
            let src_pair = far_src_clusters(fb.row, fb.col, rf.transposed);
            for key in far_basis_keys(rf.term, (rc, cc), src_pair) {
                if let std::collections::hash_map::Entry::Vacant(entry) = index.entry(key) {
                    entry.insert(keys.len());
                    keys.push(key);
                }
            }
        }
    }
    (index, keys)
}

impl<'a, T: Scalar> H2ComposePlan<'a, T> {
    /// Builds a reusable symbolic composition plan for
    /// `sum_i term_i.scale * term_i.left * term_i.matrix * term_i.right^T + sparse`
    /// on `tree`.
    pub fn prepare(
        tree: &'a ClusterTree,
        admissible: impl Fn(usize, usize) -> bool + Sync,
        terms: &[H2Term<'a, T>],
        sparse: Option<&'a GeneralCsc<T>>,
    ) -> Result<Self, RslabError> {
        let _s = rsprobe::scope!(DEBUG, "compose_prepare_plan");
        let n = tree.n();
        if let Some(sp) = sparse {
            if sp.n != n {
                return Err(RslabError::DimensionMismatch {
                    expected: n,
                    got: sp.n,
                });
            }
            validate_csc_slices(n, n, &sp.col_ptr, &sp.row_idx, &sp.values)?;
        }

        for term in terms {
            let src_rows = term.matrix.row_basis().tree().n();
            let src_cols = term.matrix.col_basis().tree().n();
            term.left.validate(n, src_rows)?;
            term.right.validate(n, src_cols)?;
        }

        let grid = TargetGrid::build(tree, &admissible);
        let (n_far, n_near) = (grid.far_specs.len(), grid.near_specs.len());
        let mut far_from_far: Vec<Vec<RoutedFar>> = vec![Vec::new(); n_far];
        let mut far_from_near: Vec<Vec<RoutedNear>> = vec![Vec::new(); n_far];
        let mut far_sparse: Vec<Vec<RoutedSparse<T>>> = vec![Vec::new(); n_far];
        let mut near_from_near: Vec<Vec<RoutedNear>> = vec![Vec::new(); n_near];
        let mut near_from_far: Vec<Vec<RoutedFar>> = vec![Vec::new(); n_near];
        let mut near_sparse: Vec<Vec<RoutedSparse<T>>> = vec![Vec::new(); n_near];

        if n == 0 {
            return Ok(H2ComposePlan {
                tree,
                grid,
                terms: Vec::new(),
                far_from_far,
                far_from_near,
                far_sparse,
                near_from_near,
                near_from_far,
                near_sparse,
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

        let active_terms: Vec<H2Term<'a, T>> = terms
            .iter()
            .copied()
            .filter(|term| {
                let src_rows = term.matrix.row_basis().tree().n();
                let src_cols = term.matrix.col_basis().tree().n();
                term.scale != T::zero()
                    && src_rows > 0
                    && src_cols > 0
                    && !term.left.values.is_empty()
                    && !term.right.values.is_empty()
            })
            .collect();

        let total_map_nnz: usize = active_terms
            .iter()
            .map(|t| t.left.values.len() + t.right.values.len())
            .sum();
        let built_maps: Vec<OrderedMap<T>> = map(
            active_terms.len() * 2,
            Work::of(total_map_nnz.max(1) as f64, COPY_RATE.of::<T>()),
            |idx| {
                let term = &active_terms[idx / 2];
                if idx % 2 == 0 {
                    OrderedMap::build(
                        term.left,
                        term.matrix.row_basis().tree(),
                        tree,
                        &tgt_pos_of,
                        &tgt_leaf_of,
                    )
                } else {
                    OrderedMap::build(
                        term.right,
                        term.matrix.col_basis().tree(),
                        tree,
                        &tgt_pos_of,
                        &tgt_leaf_of,
                    )
                }
            },
        );
        let mut prepared = Vec::with_capacity(active_terms.len());
        let mut map_iter = built_maps.into_iter();
        for term in active_terms {
            if let (Some(left), Some(right)) = (map_iter.next(), map_iter.next()) {
                prepared.push(PreparedTerm {
                    scale: term.scale,
                    matrix: term.matrix,
                    left,
                    right,
                });
            }
        }

        let mut near_jobs: Vec<RoutedNear> = Vec::new();
        let mut far_jobs: Vec<RoutedFar> = Vec::new();
        for (term_idx, pt) in prepared.iter().enumerate() {
            let mirrored = pt.matrix.is_symmetric();
            let (near_places, _) = pt.matrix.near_blocks();
            for (near_idx, &place) in near_places.iter().enumerate() {
                near_jobs.push(RoutedNear {
                    term: term_idx,
                    near_idx,
                    transposed: false,
                });
                if mirrored && place.row != place.col {
                    near_jobs.push(RoutedNear {
                        term: term_idx,
                        near_idx,
                        transposed: true,
                    });
                }
            }
            for (far_idx, fb) in pt.matrix.far_blocks().iter().enumerate() {
                if coupling_rank(&fb.coupling) == 0 {
                    continue;
                }
                far_jobs.push(RoutedFar {
                    term: term_idx,
                    far_idx,
                    transposed: false,
                });
                if mirrored && fb.row != fb.col {
                    far_jobs.push(RoutedFar {
                        term: term_idx,
                        far_idx,
                        transposed: true,
                    });
                }
            }
        }

        route_and_scatter::<T, _>(
            &grid,
            near_jobs,
            &mut far_from_near,
            &mut near_from_near,
            |rn, stack, hits| {
                let pt = &prepared[rn.term];
                let (near_places, near_leaves) = pt.matrix.near_blocks();
                let (sr_start, sr_len, sc_start, sc_len) = near_src_ranges(
                    near_places[rn.near_idx],
                    &near_leaves[rn.near_idx],
                    rn.transposed,
                );
                let r_spans = pt.left.spans_of_range(sr_start, sr_len, tree, &tgt_leaf_of);
                let c_spans = pt
                    .right
                    .spans_of_range(sc_start, sc_len, tree, &tgt_leaf_of);
                grid.route_spans(tree, &r_spans, &c_spans, stack, hits);
            },
        );
        route_and_scatter::<T, _>(
            &grid,
            far_jobs,
            &mut far_from_far,
            &mut near_from_far,
            |rf, stack, hits| {
                let pt = &prepared[rf.term];
                let fb = &pt.matrix.far_blocks()[rf.far_idx];
                let (r_src, c_src) = far_src_clusters(fb.row, fb.col, rf.transposed);
                grid.route_spans(
                    tree,
                    &pt.left.cluster_spans[r_src],
                    &pt.right.cluster_spans[c_src],
                    stack,
                    hits,
                );
            },
        );

        Ok(H2ComposePlan {
            tree,
            grid,
            terms: prepared,
            far_from_far,
            far_from_near,
            far_sparse,
            near_from_near,
            near_from_far,
            near_sparse,
        })
    }

    fn heap_bytes(&self) -> u64 {
        let terms_bytes: u64 = vec_bytes(&self.terms)
            + self
                .terms
                .iter()
                .map(|t| t.left.heap_bytes() + t.right.heap_bytes())
                .sum::<u64>();
        self.grid.heap_bytes()
            + terms_bytes
            + nested_bytes(&self.far_from_far)
            + nested_bytes(&self.far_from_near)
            + nested_bytes(&self.far_sparse)
            + nested_bytes(&self.near_from_near)
            + nested_bytes(&self.near_from_far)
            + nested_bytes(&self.near_sparse)
    }

    /// Estimates the memory footprint of [`compose`](Self::compose) from this
    /// prepared plan without materializing blocks or running factorizations.
    ///
    /// `analysis_bytes` reports the exact heap bytes held inside `self`,
    /// `factor_bytes` upper-bounds the final [`H2Matrix::bytes`], and
    /// `factor_peak_bytes` upper-bounds the additional heap required on top of
    /// `analysis_bytes` during [`compose`](Self::compose).
    pub fn memory_plan(&self, _opts: &H2Options) -> MemoryPlan {
        let _s = rsprobe::scope!(DEBUG, "h2_compose_memory_plan");
        let clusters = self.tree.clusters();
        let sb = std::mem::size_of::<T>() as u64;
        let active_threads = threads().max(1);
        let levels = tree_levels(self.tree);
        let analysis_bytes = self.heap_bytes();

        let near_scalars: u64 = self
            .grid
            .near_specs
            .iter()
            .map(|&(rc, cc)| (clusters[rc].len * clusters[cc].len) as u64)
            .sum();

        let mut block_spill_rank = vec![0usize; self.grid.far_specs.len()];
        let mut spill_scalars = 0u64;
        let mut target_buf = Vec::new();
        for (fi, &(rc, cc)) in self.grid.far_specs.iter().enumerate() {
            let (r_info, c_info) = (clusters[rc], clusters[cc]);
            let (m_t, n_s) = (r_info.len, c_info.len);
            let mut r_sum = 0usize;
            for rn in &self.far_from_near[fi] {
                let pt = &self.terms[rn.term];
                let (near_places, near_leaves) = pt.matrix.near_blocks();
                let (sr_start, sr_len, sc_start, sc_len) = near_src_ranges(
                    near_places[rn.near_idx],
                    &near_leaves[rn.near_idx],
                    rn.transposed,
                );
                let nr = count_mapped_targets(
                    &pt.left,
                    sr_start,
                    sr_len,
                    r_info.start,
                    r_info.start + m_t,
                    &mut target_buf,
                );
                let nc = count_mapped_targets(
                    &pt.right,
                    sc_start,
                    sc_len,
                    c_info.start,
                    c_info.start + n_s,
                    &mut target_buf,
                );
                let r = nr.min(nc);
                if r == 0 {
                    continue;
                }
                r_sum = r_sum.saturating_add(r);
                let sc_spill = ((nr + nc).saturating_mul(r) as u64)
                    .saturating_add((r.saturating_mul(r) as u64).saturating_mul(2));
                spill_scalars = spill_scalars.saturating_add(sc_spill);
            }
            if !self.far_sparse[fi].is_empty() {
                let nnz = self.far_sparse[fi].len();
                let nr = nnz.min(m_t);
                let nc = nnz.min(n_s);
                let r = nr.min(nc);
                r_sum = r_sum.saturating_add(r);
                let sc_spill = ((nr + nc).saturating_mul(r) as u64)
                    .saturating_add((r.saturating_mul(r) as u64).saturating_mul(2));
                spill_scalars = spill_scalars.saturating_add(sc_spill);
            }
            block_spill_rank[fi] = r_sum.min(m_t).min(n_s);
        }

        let row_est = estimate_side_memory(self, &levels, &block_spill_rank, active_threads, false);
        let col_est = estimate_side_memory(self, &levels, &block_spill_rank, active_threads, true);

        let mut far_coupling_scalars = 0u64;
        let mut max_kr_kc = 0u64;
        let mut max_rk = 0usize;
        for (fi, &(rc, cc)) in self.grid.far_specs.iter().enumerate() {
            if self.far_from_far[fi].is_empty()
                && self.far_from_near[fi].is_empty()
                && self.far_sparse[fi].is_empty()
            {
                continue;
            }
            let kr = row_est.rank_bound[rc];
            let kc = col_est.rank_bound[cc];
            let prod = (kr as u64).saturating_mul(kc as u64);
            far_coupling_scalars = far_coupling_scalars.saturating_add(prod);
            max_kr_kc = max_kr_kc.max(prod);
            max_rk = max_rk.max(kr).max(kc);
        }

        let basis_scalars = row_est.basis_scalars.saturating_add(col_est.basis_scalars);
        let factor_bytes = near_scalars
            .saturating_add(basis_scalars)
            .saturating_add(far_coupling_scalars)
            .saturating_mul(sb);

        let worker_basis_scratch = row_est
            .worker_basis_scratch
            .saturating_add(col_est.worker_basis_scratch);
        let basis_phase_peak = spill_scalars
            .saturating_add(row_est.weight_scalars)
            .saturating_add(col_est.weight_scalars)
            .saturating_add(basis_scalars)
            .saturating_add(row_est.peak_transform_scalars)
            .saturating_add(col_est.peak_transform_scalars)
            .saturating_add(row_est.spill_proj_scalars)
            .saturating_add(col_est.spill_proj_scalars)
            .saturating_add(worker_basis_scratch)
            .saturating_mul(sb);

        let max_src_rank = row_est.max_src_rank.max(col_est.max_src_rank);
        let per_worker_coupling = max_kr_kc.saturating_mul(2).saturating_add(
            max_kr_kc
                .max((max_rk as u64).saturating_mul(max_src_rank as u64))
                .saturating_mul(2),
        );
        let worker_coupling_scratch = per_worker_coupling
            .saturating_mul(active_threads.min(self.grid.far_specs.len().max(1)) as u64);
        let coupling_phase_peak = basis_scalars
            .saturating_add(row_est.direct_transform_scalars)
            .saturating_add(col_est.direct_transform_scalars)
            .saturating_add(row_est.spill_proj_scalars)
            .saturating_add(col_est.spill_proj_scalars)
            .saturating_add(far_coupling_scalars)
            .saturating_add(worker_coupling_scratch)
            .saturating_mul(sb);

        let (_, near_mb_keys) =
            collect_near_basis_keys(&self.terms, &self.grid.near_specs, &self.near_from_far);
        let near_mb_scalars: u64 = near_mb_keys
            .iter()
            .map(|key| {
                let rank = side_basis(&self.terms[key.term], key.is_col).rank(key.src_cluster);
                (clusters[key.tgt_cluster].len * rank) as u64
            })
            .sum();
        let max_near_leaf: u64 = self
            .grid
            .near_specs
            .iter()
            .map(|&(rc, cc)| (clusters[rc].len * clusters[cc].len) as u64)
            .max()
            .unwrap_or(0);
        let near_phase_peak = basis_scalars
            .saturating_add(far_coupling_scalars)
            .saturating_add(near_scalars)
            .saturating_add(near_mb_scalars)
            .saturating_add(
                max_near_leaf
                    .saturating_mul(active_threads.min(self.grid.near_specs.len().max(1)) as u64),
            )
            .saturating_mul(sb);

        let factor_peak_bytes = basis_phase_peak
            .max(coupling_phase_peak)
            .max(near_phase_peak)
            .max(factor_bytes)
            .saturating_add(BOOKKEEPING);

        MemoryPlan {
            threads: active_threads,
            nrhs: 0,
            analysis_bytes,
            analysis_growth_bytes: 0,
            factor_bytes,
            factor_peak_bytes,
            solve_bytes: 0,
            kept_bytes: 0,
        }
    }

    /// Executes the prepared plan in basis space and returns the composed
    /// unsymmetric [`H2Matrix`].
    pub fn compose(self, opts: &H2Options) -> Result<H2Matrix<T>, RslabError> {
        let _s = rsprobe::scope!(DEBUG, "h2_compose");
        let clusters = self.tree.clusters();
        let n_far = self.grid.far_specs.len();
        let n_near = self.grid.near_specs.len();
        let levels = tree_levels(self.tree);
        let spill_bound = opts.basis_bound.halved();

        let (spills, spills_of_far) = {
            let _s = rsprobe::scope!(DEBUG, "compose_spills");
            let spill_far_ids: Vec<usize> = (0..n_far)
                .filter(|&fi| !self.far_from_near[fi].is_empty() || !self.far_sparse[fi].is_empty())
                .collect();
            let mut spills = Vec::new();
            let mut spills_of_far: Vec<Vec<usize>> = (0..n_far).map(|_| Vec::new()).collect();
            if !spill_far_ids.is_empty() {
                let spill_work: f64 = spill_far_ids
                    .iter()
                    .map(|&fi| {
                        let (rc, cc) = self.grid.far_specs[fi];
                        ((clusters[rc].len + clusters[cc].len)
                            * (self.far_from_near[fi].len()
                                + usize::from(!self.far_sparse[fi].is_empty())))
                        .max(1) as f64
                    })
                    .sum();
                let per_fi: Vec<Result<Vec<CompactSpill<T>>, RslabError>> = map(
                    spill_far_ids.len(),
                    Work::of(spill_work.max(1.0), APPLY_RATE.of::<T>()),
                    |idx| {
                        let fi = spill_far_ids[idx];
                        let (rc, cc) = self.grid.far_specs[fi];
                        let (r_info, c_info) = (clusters[rc], clusters[cc]);
                        let mut local = Vec::new();
                        for rn in &self.far_from_near[fi] {
                            let pt = &self.terms[rn.term];
                            let (_, leaves) = pt.matrix.near_blocks();
                            let held = &leaves[rn.near_idx];
                            let ((row_ids, row_entries), (col_ids, col_entries)) =
                                collect_near_maps(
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
                            let lr = LowRank::from_dense_truncated(compact, spill_bound)?;
                            if lr.rank() > 0 {
                                let (u, v) = lr.into_factors();
                                if let Some(sp) =
                                    make_compact_spill(fi, (rc, cc), (row_ids, u), (col_ids, v))
                                {
                                    local.push(sp);
                                }
                            }
                        }
                        if let Some(sp) = sparse_spill(fi, (rc, cc), &self.far_sparse[fi]) {
                            local.push(sp);
                        }
                        Ok(local)
                    },
                );
                for res in per_fi {
                    for sp in res? {
                        let fi = sp.far_idx;
                        let si = spills.len();
                        spills.push(sp);
                        spills_of_far[fi].push(si);
                    }
                }
            }
            rsprobe::add!(DEBUG, "spills", spills.len());
            (spills, spills_of_far)
        };

        let (row_side, col_side) = {
            let _s = rsprobe::scope!(DEBUG, "compose_build_bases");
            let mut norm_keys: Vec<BasisMapKey> = Vec::new();
            let mut norm_seen: HashMap<BasisMapKey, ()> = HashMap::new();
            for (fi, &(rc, cc)) in self.grid.far_specs.iter().enumerate() {
                for rf in &self.far_from_far[fi] {
                    let fb = &self.terms[rf.term].matrix.far_blocks()[rf.far_idx];
                    let src_pair = far_src_clusters(fb.row, fb.col, rf.transposed);
                    for key in far_basis_keys(rf.term, (rc, cc), src_pair) {
                        if norm_seen.insert(key, ()).is_none() {
                            norm_keys.push(key);
                        }
                    }
                }
            }
            drop(norm_seen);

            let norm_work: f64 = norm_keys
                .iter()
                .map(|k| {
                    side_basis(&self.terms[k.term], k.is_col).tree().clusters()[k.src_cluster]
                        .len
                        .max(1) as f64
                })
                .sum();
            let norm_vals: Vec<f64> = map_init(
                norm_keys.len(),
                Work::of(norm_work.max(1.0), COPY_RATE.of::<T>()),
                Vec::new,
                |row_buf, idx| {
                    let key = norm_keys[idx];
                    let pt = &self.terms[key.term];
                    let src_info = side_basis(pt, key.is_col).tree().clusters()[key.src_cluster];
                    let tgt_info = clusters[key.tgt_cluster];
                    schur_norm_bound(
                        side_map(pt, key.is_col),
                        src_info.start,
                        src_info.len,
                        tgt_info.start,
                        tgt_info.len,
                        row_buf,
                    )
                },
            );
            let norm_map: HashMap<BasisMapKey, f64> =
                norm_keys.into_iter().zip(norm_vals).collect();

            let block_est: Option<Vec<f64>> = (opts.weight == BasisWeight::PerBlock).then(|| {
                let est_work: f64 = self
                    .far_from_far
                    .iter()
                    .map(|v| v.len().max(1) as f64)
                    .sum();
                map(
                    n_far,
                    Work::of(est_work.max(1.0), APPLY_RATE.of::<T>()),
                    |fi| {
                        let (rc, cc) = self.grid.far_specs[fi];
                        let mut est = 0.0_f64;
                        for rf in &self.far_from_far[fi] {
                            let pt = &self.terms[rf.term];
                            let fb = &pt.matrix.far_blocks()[rf.far_idx];
                            let src_pair = far_src_clusters(fb.row, fb.col, rf.transposed);
                            let [rk, ck] = far_basis_keys(rf.term, (rc, cc), src_pair);
                            let rn = norm_map.get(&rk).copied().unwrap_or(0.0);
                            let cn = norm_map.get(&ck).copied().unwrap_or(0.0);
                            if rn == 0.0 || cn == 0.0 {
                                continue;
                            }
                            let cf = fb.coupling.frobenius();
                            if cf > 0.0 {
                                est = est.hypot(pt.scale.magnitude() * rn * cn * cf);
                            }
                        }
                        for &si in &spills_of_far[fi] {
                            est = est.hypot(spills[si].frobenius);
                        }
                        est
                    },
                )
            });

            let join_work = Work::of(
                (norm_work.max(1.0) + (spills.len() as f64)).max(1.0),
                APPLY_RATE.of::<T>(),
            );
            let (row_res, col_res) = join(
                join_work,
                || {
                    build_side_basis(
                        &self,
                        false,
                        &levels,
                        &norm_map,
                        block_est.as_deref(),
                        &spills,
                        opts,
                    )
                },
                || {
                    build_side_basis(
                        &self,
                        true,
                        &levels,
                        &norm_map,
                        block_est.as_deref(),
                        &spills,
                        opts,
                    )
                },
            );
            let row_side = row_res?;
            let col_side = col_res?;
            rsprobe::add!(DEBUG, "row_basis_scalars", row_side.basis.stored());
            rsprobe::add!(DEBUG, "col_basis_scalars", col_side.basis.stored());
            (row_side, col_side)
        };
        drop(spills);

        let far: Vec<FarBlock<T>> = {
            let _s = rsprobe::scope!(DEBUG, "compose_couplings");
            let far_from_far_cnt: usize = self.far_from_far.iter().map(Vec::len).sum();
            rsprobe::add!(DEBUG, "far_blocks", n_far);
            rsprobe::add!(DEBUG, "far_from_far", far_from_far_cnt);

            let coupling_bound = opts.basis_bound.halved();
            let coupling_flops: f64 = (0..n_far)
                .map(|fi| {
                    let (rc, cc) = self.grid.far_specs[fi];
                    let kr = row_side.basis.rank(rc);
                    let kc = col_side.basis.rank(cc);
                    let count = self.far_from_far[fi].len() + spills_of_far[fi].len();
                    (kr * kc * count.max(1)).max(1) as f64
                })
                .sum();

            let built: Vec<Result<FarBlock<T>, RslabError>> = map_init(
                n_far,
                Work::of(coupling_flops.max(1.0), APPLY_RATE.of::<T>()),
                Vec::new,
                |wide, fi| {
                    let (rc, cc) = self.grid.far_specs[fi];
                    let kr = row_side.basis.rank(rc);
                    let kc = col_side.basis.rank(cc);
                    if kr == 0
                        || kc == 0
                        || (self.far_from_far[fi].is_empty() && spills_of_far[fi].is_empty())
                    {
                        return Ok(FarBlock {
                            row: rc,
                            col: cc,
                            coupling: Held::Full(Leaf::LowRank(LowRank::zero(kr, kc))),
                        });
                    }
                    let mut s = Mat::zeros(kr, kc);
                    for rf in &self.far_from_far[fi] {
                        let pt = &self.terms[rf.term];
                        let fb = &pt.matrix.far_blocks()[rf.far_idx];
                        let (r_src, c_src) = far_src_clusters(fb.row, fb.col, rf.transposed);
                        let Some(t_r) = lookup_sorted(&row_side.transforms[rc], &(rf.term, r_src))
                        else {
                            continue;
                        };
                        let Some(t_c) = lookup_sorted(&col_side.transforms[cc], &(rf.term, c_src))
                        else {
                            continue;
                        };
                        add_projected_coupling(
                            s.as_mut(),
                            pt.scale,
                            t_r.as_ref(),
                            t_c.as_ref(),
                            &fb.coupling,
                            rf.transposed,
                            wide,
                        );
                    }
                    for &si in &spills_of_far[fi] {
                        let u_hat = &row_side.spill_proj[si];
                        let v_hat = &col_side.spill_proj[si];
                        if u_hat.rows() == kr && v_hat.rows() == kc && u_hat.cols() > 0 {
                            gemm(
                                s.as_mut(),
                                true,
                                u_hat.as_ref(),
                                v_hat.as_ref().t(),
                                T::one(),
                            );
                        }
                    }
                    let coupling = compress_coupling(s, coupling_bound)?;
                    Ok(FarBlock {
                        row: rc,
                        col: cc,
                        coupling,
                    })
                },
            );

            let mut far = Vec::with_capacity(n_far);
            let mut far_coupling_scalars = 0usize;
            for res in built {
                let fb = res?;
                far_coupling_scalars += fb.coupling.stored();
                far.push(fb);
            }
            rsprobe::add!(DEBUG, "far_coupling_scalars", far_coupling_scalars);
            far
        };

        let row_basis = row_side.basis;
        let col_basis = col_side.basis;
        drop(row_side.transforms);
        drop(row_side.spill_proj);
        drop(col_side.transforms);
        drop(col_side.spill_proj);
        drop(spills_of_far);

        let near_built: Vec<(Place, Held<T>)> = {
            let _s = rsprobe::scope!(DEBUG, "compose_near_assemble");
            let near_from_near_cnt: usize = self.near_from_near.iter().map(Vec::len).sum();
            let near_from_far_cnt: usize = self.near_from_far.iter().map(Vec::len).sum();
            rsprobe::add!(DEBUG, "near_blocks", n_near);
            rsprobe::add!(DEBUG, "near_from_near", near_from_near_cnt);
            rsprobe::add!(DEBUG, "near_from_far", near_from_far_cnt);

            let (near_mb_index, near_mb_keys) =
                collect_near_basis_keys(&self.terms, &self.grid.near_specs, &self.near_from_far);
            rsprobe::add!(DEBUG, "near_mapped_basis_keys", near_mb_keys.len());

            let near_mb_flops: f64 = near_mb_keys
                .iter()
                .map(|k| {
                    let basis = side_basis(&self.terms[k.term], k.is_col);
                    (basis.tree().clusters()[k.src_cluster].len * basis.rank(k.src_cluster).max(1))
                        as f64
                })
                .sum();
            let near_mapped_bases: Vec<MappedBasis<T>> = map(
                near_mb_keys.len(),
                Work::of(near_mb_flops.max(1.0), APPLY_RATE.of::<T>()),
                |idx| {
                    let key = near_mb_keys[idx];
                    let pt = &self.terms[key.term];
                    let tgt_info = clusters[key.tgt_cluster];
                    compute_mapped_basis(
                        side_map(pt, key.is_col),
                        side_basis(pt, key.is_col),
                        key.src_cluster,
                        tgt_info.start,
                        tgt_info.len,
                    )
                },
            );

            let near_flops: f64 = (0..n_near)
                .map(|ni| {
                    let (rc, cc) = self.grid.near_specs[ni];
                    (clusters[rc].len * clusters[cc].len) as f64
                })
                .sum();
            map_init(
                n_near,
                Work::of(near_flops.max(1.0), APPLY_RATE.of::<T>()),
                Vec::new,
                |wide, ni| {
                    let (rc, cc) = self.grid.near_specs[ni];
                    let (r_info, c_info) = (clusters[rc], clusters[cc]);
                    let mut out = Mat::zeros(r_info.len, c_info.len);

                    for rn in &self.near_from_near[ni] {
                        let pt = &self.terms[rn.term];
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

                    for rf in &self.near_from_far[ni] {
                        let pt = &self.terms[rf.term];
                        let fb = &pt.matrix.far_blocks()[rf.far_idx];
                        let src_pair = far_src_clusters(fb.row, fb.col, rf.transposed);
                        let [r_key, c_key] = far_basis_keys(rf.term, (rc, cc), src_pair);
                        let row_mb = &near_mapped_bases[near_mb_index[&r_key]];
                        let col_mb = &near_mapped_bases[near_mb_index[&c_key]];
                        if row_mb.rows.is_empty() || col_mb.rows.is_empty() {
                            continue;
                        }
                        let (u_sub, v_sub) = if rf.transposed {
                            (col_mb.mat.as_ref(), row_mb.mat.as_ref())
                        } else {
                            (row_mb.mat.as_ref(), col_mb.mat.as_ref())
                        };
                        let sub = coupling_eval_subblock(&fb.coupling, u_sub, v_sub, wide);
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

                    for e in &self.near_sparse[ni] {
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
            )
        };

        let mut near_places = Vec::with_capacity(near_built.len());
        let mut near_leaves = Vec::with_capacity(near_built.len());
        for (place, held) in near_built {
            near_places.push(place);
            near_leaves.push(held);
        }

        Ok(H2Matrix::from_unsymmetric(
            row_basis,
            col_basis,
            near_places,
            near_leaves,
            far,
        ))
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
        opts: &H2Options,
    ) -> Result<MemoryPlan, RslabError> {
        Ok(H2ComposePlan::prepare(tree, admissible, terms, sparse)?.memory_plan(opts))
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
        H2ComposePlan::prepare(tree, admissible, terms, sparse)?.compose(opts)
    }
}
