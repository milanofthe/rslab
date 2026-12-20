//! Direct native H2-LU factorization ([`H2Matrix::lu`], [`H2Matrix::into_lu`],
//! [`H2Matrix::lu_memory_plan`]) producing an [`H2Lu`] without constructing an
//! intermediate [`HMatrix`](super::HMatrix) or [`HLu`](super::HLu).
//!
//! Unprocessed far-field blocks remain compressed as H2 couplings until
//! `Op::Solve` truncates them in coupling space and projects only the kept
//! columns through the nested transfers. Completed multi-leaf off-diagonal
//! sub-panels compress into immutable subtree H2 panels at their `Op::Done`
//! barriers, bounding live unshared low-rank factors across parallel workers.
//! Once the left-looking [`Plan`] finishes, the panel bases are merged in
//! coupling space into the four nested [`ClusterBasis`] trees of [`H2Lu`].

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::constants::{BOOKKEEPING, H2_PANEL_MAX_SCALARS, H2_PANEL_MIN_SCALARS};
use crate::dense::lu::Lu;
use crate::dense::mat::{gemm, Mat, MatMut, MatRef};
use crate::dense::qr::{Bound, Qr};
use crate::error::RslabError;
use crate::parallel::Ordered;
use crate::scalar::Scalar;
use crate::MemoryPlan;
use rspool::{join, map, map_owned, threads, Work};

use super::basis::{merge_subtree_bases, BasisBuf, ClusterBasis, H2Options, RawFar, SubtreeBasis};
use super::coupling::{
    cluster_map, coupling_apply_add_buf, coupling_from_projected, coupling_multiply_side,
    coupling_product_truncated, coupling_rank, coupling_to_low_rank_with, transform_coupling,
    truncate_coupling, validate_tree_order, FarBlock,
};
use super::h2_lu::{h2_lu_apply_bytes, H2Lu, H2LuParts};
use super::h2_matrix::{H2Matrix, H2Parts};
use super::low_rank::{with_scalar_scratch, LowRank};
use super::lu::{
    collect_leaves, run_elimination, BlockKind, FactorStore, LowRankRef, ProductResult,
};
use super::matrix::{split_apply_add, split_to_dense, Held, Kind, Leaf, Node, APPLY_RATE};
use super::plan::{Op, Plan};
use super::product::Place;
use super::tree::ClusterTree;

enum BlockLeaf<T: Scalar> {
    Empty,
    InputNear(Held<T>),
    InputFar {
        row: usize,
        col: usize,
        coupling: Held<T>,
        transposed: bool,
    },
    Solved(Leaf<T>),
    PanelFar {
        panel: usize,
        far_idx: usize,
    },
}

#[derive(Clone, Copy)]
enum LeafSource {
    Near { idx: usize, transposed: bool },
    Far { idx: usize, transposed: bool },
    Unbalanced,
}

struct PanelSpec {
    row_root: usize,
    col_root: usize,
    is_lower: bool,
    leaves: Vec<usize>,
    h1_scalars: usize,
}

struct PanelH2<T: Scalar> {
    is_lower: bool,
    row_basis: SubtreeBasis<T>,
    col_basis: SubtreeBasis<T>,
    far: Vec<FarBlock<T>>,
    far_orig_leaves: Vec<usize>,
    near_leaves: Vec<(usize, usize, usize)>,
    max_far_rank: usize,
}

struct FarSides<'a, T: Scalar> {
    src_basis: &'a SubtreeBasis<T>,
    dst_basis: &'a SubtreeBasis<T>,
    src_c: usize,
    dst_c: usize,
    c_rank: usize,
    coupling: &'a Held<T>,
}

impl<T: Scalar> PanelH2<T> {
    fn far_rank(&self, far_idx: usize) -> usize {
        coupling_rank(&self.far[far_idx].coupling)
    }

    fn far_low_rank(&self, tree: &ClusterTree, far_idx: usize) -> LowRank<T> {
        let _s = rsprobe::scope!(DEBUG, "panel_far_expand");
        let fb = &self.far[far_idx];
        let lr = coupling_to_low_rank_with(
            &fb.coupling,
            false,
            |a| self.row_basis.apply_cluster(tree, fb.row, a),
            |b| self.col_basis.apply_cluster(tree, fb.col, b),
            || self.row_basis.expand(tree, fb.row),
            || self.col_basis.expand(tree, fb.col),
        );
        rsprobe::add!(DEBUG, "expand_scalars", (lr.rows() + lr.cols()) * lr.rank());
        lr
    }

    fn far_sides(&self, far_idx: usize, transposed: bool) -> Option<FarSides<'_, T>> {
        let fb = &self.far[far_idx];
        let c_rank = coupling_rank(&fb.coupling);
        if c_rank == 0 {
            return None;
        }
        let (src_basis, dst_basis, src_c, dst_c) = if transposed {
            (&self.row_basis, &self.col_basis, fb.row, fb.col)
        } else {
            (&self.col_basis, &self.row_basis, fb.col, fb.row)
        };
        if dst_basis.rank(dst_c) == 0 || src_basis.rank(src_c) == 0 {
            return None;
        }
        Some(FarSides {
            src_basis,
            dst_basis,
            src_c,
            dst_c,
            c_rank,
            coupling: &fb.coupling,
        })
    }

    fn apply_single_far(
        &self,
        tree: &ClusterTree,
        far_idx: usize,
        transposed: bool,
        alpha: T,
        x: MatRef<'_, T>,
        y: MatMut<'_, T>,
    ) {
        let _s = rsprobe::scope!(DEBUG, "panel_single_far");
        let cols = x.cols();
        if cols == 0 {
            return;
        }
        let Some(sides) = self.far_sides(far_idx, transposed) else {
            return;
        };
        let src_rank = sides.src_basis.rank(sides.src_c);
        let dst_rank = sides.dst_basis.rank(sides.dst_c);
        let x_need = src_rank * cols;
        let y_need = dst_rank * cols;
        let inner_need = sides.c_rank * cols;
        let tree_need = sides
            .src_basis
            .cluster_scratch_ranks(sides.src_c)
            .max(sides.dst_basis.cluster_scratch_ranks(sides.dst_c))
            * cols;
        with_scalar_scratch(x_need + y_need + inner_need.max(tree_need), |buf| {
            let (x_slice, rest) = buf.split_at_mut(x_need);
            let (y_slice, work_slice) = rest.split_at_mut(y_need);
            let mut x_hat = MatMut::from_col_major(x_slice, src_rank, cols);
            sides
                .src_basis
                .forward_cluster_into(tree, sides.src_c, x, x_hat.rb_mut(), work_slice);
            y_slice.fill(T::zero());
            let mut y_hat = MatMut::from_col_major(y_slice, dst_rank, cols);
            coupling_apply_add_buf(
                sides.coupling,
                transposed,
                alpha,
                x_hat.rb(),
                y_hat.rb_mut(),
                &mut work_slice[..inner_need],
            );
            sides
                .dst_basis
                .backward_cluster_add_into(tree, sides.dst_c, y_hat.rb(), y, work_slice);
        });
    }

    fn apply_add(
        &self,
        tree: &ClusterTree,
        leaves: &Ordered<BlockLeaf<T>>,
        transposed: bool,
        alpha: T,
        x: MatRef<'_, T>,
        mut y: MatMut<'_, T>,
    ) {
        let _s = rsprobe::scope!(DEBUG, "panel_apply");
        let cols = x.cols();
        if cols == 0 {
            return;
        }
        let (src_basis, dst_basis) = if transposed {
            (&self.row_basis, &self.col_basis)
        } else {
            (&self.col_basis, &self.row_basis)
        };
        if !self.far.is_empty()
            && self.max_far_rank > 0
            && src_basis.total_rank() > 0
            && dst_basis.total_rank() > 0
        {
            let x_need = src_basis.total_rank() * cols;
            let y_need = dst_basis.total_rank() * cols;
            let inner_need = self.max_far_rank * cols;
            with_scalar_scratch(x_need + y_need + inner_need, |buf| {
                let (x_slice, rest) = buf.split_at_mut(x_need);
                let (y_slice, inner_slice) = rest.split_at_mut(y_need);
                let mut x_hat = BasisBuf::from_slice_for_core(src_basis, cols, x_slice, false);
                src_basis.forward_into_buf(tree, x, &mut x_hat);
                let mut y_hat = BasisBuf::from_slice_for_core(dst_basis, cols, y_slice, true);
                for fb in &self.far {
                    let (src_c, dst_c) = if transposed {
                        (fb.row, fb.col)
                    } else {
                        (fb.col, fb.row)
                    };
                    let x_slot = x_hat.slot(src_c);
                    let y_slot = y_hat.slot_mut(dst_c);
                    if x_slot.rows() == 0 || y_slot.rows() == 0 {
                        continue;
                    }
                    coupling_apply_add_buf(
                        &fb.coupling,
                        transposed,
                        alpha,
                        x_slot,
                        y_slot,
                        inner_slice,
                    );
                }
                dst_basis.backward_add(tree, &mut y_hat, y.rb_mut());
            });
        }
        for &(leaf_idx, row_off, col_off) in &self.near_leaves {
            if let BlockLeaf::Solved(leaf) = leaves.read(leaf_idx) {
                let (xr, yr, x_len, y_len) = if transposed {
                    (row_off, col_off, leaf.rows(), leaf.cols())
                } else {
                    (col_off, row_off, leaf.cols(), leaf.rows())
                };
                leaf.apply_add(
                    transposed,
                    alpha,
                    x.sub(xr, x_len, 0, cols),
                    y.rb_mut().sub(yr, y_len, 0, cols),
                );
            }
        }
    }
}

fn lookup_mirrored(
    map: &HashMap<(usize, usize), usize>,
    mirrored: bool,
    r_cl: usize,
    c_cl: usize,
) -> Option<(usize, bool)> {
    if let Some(&idx) = map.get(&(r_cl, c_cl)) {
        Some((idx, false))
    } else if mirrored && r_cl != c_cl {
        map.get(&(c_cl, r_cl)).map(|&idx| (idx, true))
    } else {
        None
    }
}

fn validate_square<T: Scalar>(matrix: &H2Matrix<T>) -> Result<(), RslabError> {
    let row_tree = matrix.row_basis().tree();
    if row_tree.n() == 0 || row_tree.clusters().is_empty() {
        return Err(RslabError::InvalidInput(
            "H2 LU requires a non-empty square matrix".to_string(),
        ));
    }
    if matrix.has_distinct_col_basis() {
        let col_tree = matrix.col_basis().tree();
        if col_tree.clusters().len() != row_tree.clusters().len() {
            return Err(RslabError::InvalidInput(
                "H2 LU requires a square matrix on one cluster tree".to_string(),
            ));
        }
        validate_tree_order(row_tree, col_tree.order())?;
    }
    Ok(())
}

struct BlockMaps {
    near: HashMap<(usize, usize), usize>,
    far: HashMap<(usize, usize), usize>,
    mirrored: bool,
}

impl BlockMaps {
    fn from_matrix<T: Scalar>(matrix: &H2Matrix<T>) -> Self {
        let tree = matrix.row_basis().tree();
        let cmap = cluster_map(tree);
        let (near_places, near_leaves) = matrix.near_blocks();
        let far = matrix.far_blocks();

        let mut near_map = HashMap::with_capacity(near_leaves.len());
        for (idx, (p, l)) in near_places.iter().zip(near_leaves).enumerate() {
            near_map.insert((cmap[&(p.row, l.rows())], cmap[&(p.col, l.cols())]), idx);
        }
        let mut far_map = HashMap::with_capacity(far.len());
        for (idx, fb) in far.iter().enumerate() {
            far_map.insert((fb.row, fb.col), idx);
        }
        BlockMaps {
            near: near_map,
            far: far_map,
            mirrored: matrix.is_symmetric(),
        }
    }

    fn visit_tree<T: Scalar>(
        &self,
        tree: &ClusterTree,
        row_basis: &ClusterBasis<T>,
        col_basis: &ClusterBasis<T>,
        far: &[FarBlock<T>],
        (r_cl, c_cl): (usize, usize),
        out: &mut StructuralTree,
    ) -> usize {
        let clusters = tree.clusters();
        let at = out.nodes.len();
        let (rc, cc) = (clusters[r_cl], clusters[c_cl]);
        out.nodes.push(Node {
            rows: rc.len,
            cols: cc.len,
            kind: Kind::Leaf(0),
            stored: 0,
        });
        out.node_clusters.push((r_cl, c_cl));

        let near_hit = lookup_mirrored(&self.near, self.mirrored, r_cl, c_cl);
        let far_hit = lookup_mirrored(&self.far, self.mirrored, r_cl, c_cl);

        if near_hit.is_none() && far_hit.is_none() {
            if let (Some((r0, r1)), Some((c0, c1))) = (rc.children, cc.children) {
                let kids = [(r0, c0), (r0, c1), (r1, c0), (r1, c1)]
                    .map(|pair| self.visit_tree(tree, row_basis, col_basis, far, pair, out));
                out.nodes[at].kind = Kind::Split(kids);
                return at;
            }
        }

        let leaf_idx = out.places.len();
        out.nodes[at].kind = Kind::Leaf(leaf_idx);
        out.places.push(Place {
            row: rc.start,
            col: cc.start,
        });
        out.leaf_clusters.push((r_cl, c_cl));
        if let Some((idx, transposed)) = near_hit {
            out.leaf_sources.push(LeafSource::Near { idx, transposed });
            out.leaf_h1_scalars.push(0);
        } else if let Some((idx, transposed)) = far_hit {
            let rank = coupling_rank(&far[idx].coupling)
                .min(row_basis.rank(r_cl))
                .min(col_basis.rank(c_cl));
            out.leaf_sources.push(LeafSource::Far { idx, transposed });
            out.leaf_h1_scalars.push((rc.len + cc.len) * rank);
        } else {
            out.leaf_sources.push(LeafSource::Unbalanced);
            out.leaf_h1_scalars.push(0);
        }
        at
    }

    fn assemble_unbalanced<T: Scalar>(
        &self,
        tree: &ClusterTree,
        row_basis: &ClusterBasis<T>,
        col_basis: &ClusterBasis<T>,
        near_slots: &[Option<Held<T>>],
        far_slots: &[Option<FarBlock<T>>],
        (r_cl, c_cl): (usize, usize),
    ) -> Leaf<T> {
        let clusters = tree.clusters();
        let (rc, cc) = (clusters[r_cl], clusters[c_cl]);
        let mut out = Mat::zeros(rc.len, cc.len);
        let mut stack = vec![(r_cl, c_cl, 0usize, 0usize)];
        while let Some((r, c, ro, co)) = stack.pop() {
            let (ri, ci) = (clusters[r], clusters[c]);
            if let Some((idx, transposed)) = lookup_mirrored(&self.near, self.mirrored, r, c) {
                if let Some(held) = &near_slots[idx] {
                    held.write_to_dense(transposed, out.as_mut().sub(ro, ri.len, co, ci.len));
                    continue;
                }
            }
            if let Some((idx, transposed)) = lookup_mirrored(&self.far, self.mirrored, r, c) {
                if let Some(fb) = &far_slots[idx] {
                    let lr = coupling_to_low_rank_with(
                        &fb.coupling,
                        transposed,
                        |a| row_basis.apply_cluster(r, a),
                        |b| col_basis.apply_cluster(c, b),
                        || row_basis.expand(r),
                        || col_basis.expand(c),
                    );
                    Leaf::LowRank(lr)
                        .write_to_dense(false, out.as_mut().sub(ro, ri.len, co, ci.len));
                    continue;
                }
            }
            match (ri.children, ci.children) {
                (Some((r0, r1)), None) => {
                    let len0 = clusters[r0].len;
                    stack.push((r0, c, ro, co));
                    stack.push((r1, c, ro + len0, co));
                }
                (None, Some((c0, c1))) => {
                    let len0 = clusters[c0].len;
                    stack.push((r, c0, ro, co));
                    stack.push((r, c1, ro, co + len0));
                }
                (Some((r0, r1)), Some((c0, c1))) => {
                    let (rl0, cl0) = (clusters[r0].len, clusters[c0].len);
                    stack.push((r0, c0, ro, co));
                    stack.push((r0, c1, ro, co + cl0));
                    stack.push((r1, c0, ro + rl0, co));
                    stack.push((r1, c1, ro + rl0, co + cl0));
                }
                (None, None) => {}
            }
        }
        Leaf::Dense(out)
    }
}

struct StructuralTree {
    nodes: Vec<Node>,
    node_clusters: Vec<(usize, usize)>,
    places: Vec<Place>,
    leaf_clusters: Vec<(usize, usize)>,
    leaf_sources: Vec<LeafSource>,
    leaf_h1_scalars: Vec<usize>,
}

fn build_structural_tree<T: Scalar>(matrix: &H2Matrix<T>) -> (StructuralTree, BlockMaps) {
    let maps = BlockMaps::from_matrix(matrix);
    let row_basis = matrix.row_basis();
    let col_basis = matrix.col_basis();
    let mut out = StructuralTree {
        nodes: Vec::new(),
        node_clusters: Vec::new(),
        places: Vec::new(),
        leaf_clusters: Vec::new(),
        leaf_sources: Vec::new(),
        leaf_h1_scalars: Vec::new(),
    };
    maps.visit_tree(
        row_basis.tree(),
        row_basis,
        col_basis,
        matrix.far_blocks(),
        (0, 0),
        &mut out,
    );
    (out, maps)
}

fn tree_height(tree: &ClusterTree) -> usize {
    let clusters = tree.clusters();
    if clusters.is_empty() {
        return 0;
    }
    let mut depth = 0usize;
    let mut current = vec![0usize];
    while !current.is_empty() {
        depth += 1;
        let mut next = Vec::new();
        for &c in &current {
            if let Some((c0, c1)) = clusters[c].children {
                next.push(c0);
                next.push(c1);
            }
        }
        current = next;
    }
    depth
}

fn plan_panels(st: &StructuralTree) -> (Vec<PanelSpec>, Vec<Option<usize>>, Vec<bool>) {
    let n_nodes = st.nodes.len();
    let mut summary = vec![(0usize, 0usize); n_nodes];
    for at in (0..n_nodes).rev() {
        summary[at] = match st.nodes[at].kind {
            Kind::Leaf(leaf) => (
                usize::from(matches!(st.leaf_sources[leaf], LeafSource::Far { .. })),
                st.leaf_h1_scalars[leaf],
            ),
            Kind::Split(kids) => {
                let mut count = 0usize;
                let mut sc = 0usize;
                for kid in kids {
                    count += summary[kid].0;
                    sc += summary[kid].1;
                }
                (count, sc)
            }
        };
    }

    let mut specs = Vec::new();
    let mut panel_of_node = vec![None; n_nodes];
    let mut barriers = vec![false; n_nodes];

    fn mark(
        st: &StructuralTree,
        summary: &[(usize, usize)],
        at: usize,
        is_lower: bool,
        specs: &mut Vec<PanelSpec>,
        panel_of_node: &mut [Option<usize>],
        barriers: &mut [bool],
    ) {
        let (far_count, h1_sc) = summary[at];
        if far_count <= 1 {
            return;
        }
        let Kind::Split(kids) = st.nodes[at].kind else {
            return;
        };
        if h1_sc > H2_PANEL_MAX_SCALARS && kids.iter().any(|&kid| summary[kid].0 > 1) {
            for kid in kids {
                mark(st, summary, kid, is_lower, specs, panel_of_node, barriers);
            }
            return;
        }
        if h1_sc < H2_PANEL_MIN_SCALARS {
            return;
        }
        barriers[at] = true;
        let id = specs.len();
        let (row_root, col_root) = st.node_clusters[at];
        let mut leaves = Vec::new();
        collect_leaves(&st.nodes, at, &mut leaves);
        panel_of_node[at] = Some(id);
        specs.push(PanelSpec {
            row_root,
            col_root,
            is_lower,
            leaves,
            h1_scalars: h1_sc,
        });
    }

    let mut stack = vec![0usize];
    while let Some(at) = stack.pop() {
        let Kind::Split(kids) = st.nodes[at].kind else {
            continue;
        };
        mark(
            st,
            &summary,
            kids[1],
            false,
            &mut specs,
            &mut panel_of_node,
            &mut barriers,
        );
        mark(
            st,
            &summary,
            kids[2],
            true,
            &mut specs,
            &mut panel_of_node,
            &mut barriers,
        );
        stack.push(kids[0]);
        stack.push(kids[3]);
    }
    (specs, panel_of_node, barriers)
}

struct BuiltLeaves<T: Scalar> {
    row_basis: ClusterBasis<T>,
    col_basis: Option<ClusterBasis<T>>,
    leaves: Vec<BlockLeaf<T>>,
    diag_sq: f64,
}

fn build_block_leaves<T: Scalar>(
    parts: H2Parts<T>,
    st: &StructuralTree,
    maps: &BlockMaps,
) -> Result<BuiltLeaves<T>, RslabError> {
    let H2Parts {
        row_basis,
        col_basis,
        mirrored,
        near_leaves,
        far,
    } = parts;
    let tree = row_basis.tree();
    let mut near_slots: Vec<Option<Held<T>>> = near_leaves.into_iter().map(Some).collect();
    let mut far_slots: Vec<Option<FarBlock<T>>> = far.into_iter().map(Some).collect();

    let missing = || RslabError::InvalidInput("duplicate or missing H2 block leaf".to_string());
    let mut leaves: Vec<BlockLeaf<T>> = Vec::with_capacity(st.leaf_clusters.len());
    let mut diag_sq = 0.0_f64;

    for (&(r_cl, c_cl), &src) in st.leaf_clusters.iter().zip(&st.leaf_sources) {
        match src {
            LeafSource::Near { idx, transposed } => {
                let held = if transposed {
                    let orig = near_slots[idx].as_ref().ok_or_else(missing)?.clone().full();
                    Held::Full(orig.transposed())
                } else if mirrored && r_cl != c_cl {
                    near_slots[idx].as_ref().ok_or_else(missing)?.clone()
                } else {
                    near_slots[idx].take().ok_or_else(missing)?
                };
                if r_cl == c_cl {
                    let f = held.frobenius();
                    diag_sq += f * f;
                }
                leaves.push(BlockLeaf::InputNear(held));
            }
            LeafSource::Far { idx, transposed } => {
                let coupling = if transposed || (mirrored && r_cl != c_cl) {
                    far_slots[idx]
                        .as_ref()
                        .ok_or_else(missing)?
                        .coupling
                        .clone()
                } else {
                    far_slots[idx].take().ok_or_else(missing)?.coupling
                };
                leaves.push(BlockLeaf::InputFar {
                    row: r_cl,
                    col: c_cl,
                    coupling,
                    transposed,
                });
            }
            LeafSource::Unbalanced => {
                let dense = maps.assemble_unbalanced(
                    tree,
                    &row_basis,
                    col_basis.as_ref().unwrap_or(&row_basis),
                    &near_slots,
                    &far_slots,
                    (r_cl, c_cl),
                );
                if r_cl == c_cl {
                    let f = dense.frobenius();
                    diag_sq += f * f;
                }
                leaves.push(BlockLeaf::InputNear(Held::Full(dense)));
            }
        }
    }

    Ok(BuiltLeaves {
        row_basis,
        col_basis,
        leaves,
        diag_sq,
    })
}

fn project_raw_item<T: Scalar>(
    tree: &ClusterTree,
    row_basis: &SubtreeBasis<T>,
    col_basis: &SubtreeBasis<T>,
    item: RawFar<T>,
) -> FarBlock<T> {
    let (u, v) = item.block.factors();
    let u_hat = row_basis.project(tree, item.row, u);
    let v_hat = col_basis.project(tree, item.col, v);
    drop(item.block);
    let r = u_hat.cols();
    let coupling = if r > 0 && r < u_hat.rows().min(v_hat.rows()) {
        Held::Full(Leaf::LowRank(LowRank::from_mats(u_hat, v_hat)))
    } else {
        coupling_from_projected(u_hat, v_hat, false)
    };
    FarBlock {
        row: item.row,
        col: item.col,
        coupling,
    }
}

fn compress_raw_into_panel<T: Scalar>(
    tree: &ClusterTree,
    (row_root, col_root): (usize, usize),
    is_lower: bool,
    raw: Vec<RawFar<T>>,
    far_orig_leaves: Vec<usize>,
    near_leaves: Vec<(usize, usize, usize)>,
    (opts, height_hint, parallel_depth): (&H2Options, usize, usize),
) -> Result<PanelH2<T>, RslabError> {
    let (row_basis, col_basis) = if parallel_depth > 0 && threads() > 1 {
        let child_depth = parallel_depth.saturating_sub(1);
        let (row_res, col_res) = join(
            Work::ns(f64::INFINITY),
            || {
                SubtreeBasis::build_from_blocks(
                    tree,
                    row_root,
                    &raw,
                    false,
                    opts,
                    Some(height_hint),
                    child_depth,
                )
            },
            || {
                SubtreeBasis::build_from_blocks(
                    tree,
                    col_root,
                    &raw,
                    true,
                    opts,
                    Some(height_hint),
                    child_depth,
                )
            },
        );
        (row_res?, col_res?)
    } else {
        let row_basis = SubtreeBasis::build_from_blocks(
            tree,
            row_root,
            &raw,
            false,
            opts,
            Some(height_hint),
            0,
        )?;
        let col_basis = SubtreeBasis::build_from_blocks(
            tree,
            col_root,
            &raw,
            true,
            opts,
            Some(height_hint),
            0,
        )?;
        (row_basis, col_basis)
    };

    let far: Vec<FarBlock<T>> = if parallel_depth > 0 && threads() > 1 {
        let total_scalars: usize = raw
            .iter()
            .map(|b| b.block.rank() * (b.block.rows() + b.block.cols()))
            .sum();
        let proj_work = Work::of(total_scalars as f64, APPLY_RATE.of::<T>());
        map_owned(raw, proj_work, |item| {
            project_raw_item(tree, &row_basis, &col_basis, item)
        })
    } else {
        raw.into_iter()
            .map(|item| project_raw_item(tree, &row_basis, &col_basis, item))
            .collect()
    };
    let max_far_rank = far
        .iter()
        .map(|fb| coupling_rank(&fb.coupling))
        .max()
        .unwrap_or(0);

    Ok(PanelH2 {
        is_lower,
        row_basis,
        col_basis,
        far,
        far_orig_leaves,
        near_leaves,
        max_far_rank,
    })
}

struct H2Store<'a, T: Scalar> {
    nodes: &'a [Node],
    tree: &'a ClusterTree,
    places: &'a [Place],
    leaf_clusters: &'a [(usize, usize)],
    input_row_basis: &'a ClusterBasis<T>,
    input_col_basis: &'a ClusterBasis<T>,
    panel_specs: &'a [PanelSpec],
    panel_of_node: &'a [Option<usize>],
    panels: Vec<OnceLock<PanelH2<T>>>,
    leaves: Ordered<BlockLeaf<T>>,
    basis_opts: H2Options,
    full_height: usize,
}

enum Operand<'a, T: Scalar> {
    PanelFar {
        panel: &'a PanelH2<T>,
        far_idx: usize,
    },
    SolvedLowRank(&'a LowRank<T>),
    Other,
}

impl<T: Scalar> H2Store<'_, T> {
    fn classify(&self, at: usize) -> Operand<'_, T> {
        let Some(node) = self.nodes.get(at) else {
            return Operand::Other;
        };
        let Kind::Leaf(leaf) = node.kind else {
            return Operand::Other;
        };
        match self.leaves.read(leaf) {
            BlockLeaf::PanelFar { panel, far_idx } => {
                if let Some(p) = self.panels[*panel].get() {
                    Operand::PanelFar {
                        panel: p,
                        far_idx: *far_idx,
                    }
                } else {
                    Operand::Other
                }
            }
            BlockLeaf::Solved(Leaf::LowRank(lr)) => Operand::SolvedLowRank(lr),
            _ => Operand::Other,
        }
    }

    fn multiply_panel_and_low_rank(
        &self,
        panel: &PanelH2<T>,
        far_idx: usize,
        transposed: bool,
        lr: &LowRank<T>,
        bound: Bound,
    ) -> Result<ProductResult<T>, RslabError> {
        let _s = rsprobe::scope!(DEBUG, "panel_coupling_product");
        if lr.rank() == 0 {
            return Ok(ProductResult::Zero);
        }
        let Some(sides) = panel.far_sides(far_idx, transposed) else {
            return Ok(ProductResult::Zero);
        };
        let (inner_basis, outer_basis, inner_c, outer_c) =
            (sides.src_basis, sides.dst_basis, sides.src_c, sides.dst_c);
        let outer_rank = outer_basis.rank(outer_c);
        let (u_lr, v_lr) = lr.factors();
        let (inner_src, outer_src) = if transposed {
            (v_lr, u_lr)
        } else {
            (u_lr, v_lr)
        };
        debug_assert_eq!(self.tree.clusters()[inner_c].len, inner_src.rows());
        let x_hat = inner_basis.forward_cluster(self.tree, inner_c, inner_src);
        let cols = x_hat.cols();
        let mut w = Mat::zeros(outer_rank, cols);
        with_scalar_scratch(sides.c_rank * cols, |inner_buf| {
            coupling_apply_add_buf(
                sides.coupling,
                transposed,
                T::one(),
                x_hat.as_ref(),
                w.as_mut(),
                inner_buf,
            );
        });
        drop(x_hat);
        if w.col_major().iter().all(|&v| v == T::zero()) {
            return Ok(ProductResult::Zero);
        }
        let qr_o = Qr::of(outer_src.to_mat());
        let r_o = qr_o.r();
        if r_o.rows() == 0 {
            return Ok(ProductResult::Zero);
        }
        let mut m_mat = Mat::zeros(outer_rank, r_o.rows());
        gemm(
            m_mat.as_mut(),
            false,
            w.as_ref(),
            r_o.as_ref().t(),
            T::one(),
        );
        drop(w);
        let prod = LowRank::from_dense_truncated(m_mat, bound)?;
        if prod.rank() == 0 {
            return Ok(ProductResult::Zero);
        }
        let (a_t, b_t) = prod.into_factors();
        let outer_vec = outer_basis.apply_cluster(self.tree, outer_c, a_t.as_ref());
        let other_vec = qr_o.q_times(b_t.as_ref());
        if transposed {
            Ok(ProductResult::Factors(other_vec, outer_vec))
        } else {
            Ok(ProductResult::Factors(outer_vec, other_vec))
        }
    }

    fn multiply_panel_and_other(
        &self,
        panel: &PanelH2<T>,
        far_idx: usize,
        transposed: bool,
        other: usize,
        bound: Bound,
    ) -> Result<ProductResult<T>, RslabError> {
        let _s = rsprobe::scope!(DEBUG, "panel_coupling_product");
        let Some(sides) = panel.far_sides(far_idx, transposed) else {
            return Ok(ProductResult::Zero);
        };
        let other_rows = if transposed {
            self.nodes[other].rows
        } else {
            self.nodes[other].cols
        };
        let Some((outer_vec, other_vec)) = coupling_multiply_side(
            sides.coupling,
            transposed,
            bound,
            |inner| sides.src_basis.apply_cluster(self.tree, sides.src_c, inner),
            || sides.src_basis.expand(self.tree, sides.src_c),
            |x| {
                let mut w = Mat::zeros(other_rows, x.cols());
                self.apply_add(other, !transposed, T::one(), x, w.as_mut());
                w
            },
            |outer| sides.dst_basis.apply_cluster(self.tree, sides.dst_c, outer),
        )?
        else {
            return Ok(ProductResult::Zero);
        };
        if transposed {
            Ok(ProductResult::Factors(other_vec, outer_vec))
        } else {
            Ok(ProductResult::Factors(outer_vec, other_vec))
        }
    }

    fn compress_panel(&self, panel_id: usize) -> Result<(), RslabError> {
        let _s = rsprobe::scope!(DEBUG, "compress_panel");
        let spec = &self.panel_specs[panel_id];
        let clusters = self.tree.clusters();
        let row_origin = clusters[spec.row_root].start;
        let col_origin = clusters[spec.col_root].start;

        let mut raw = Vec::new();
        let mut far_orig_leaves = Vec::new();
        let mut near_leaves = Vec::new();

        for &leaf_idx in &spec.leaves {
            // SAFETY: the panel barrier in Plan::graph_with_barriers guarantees
            // all solves inside this panel finished before compress_panel runs
            // and no external op reads any leaf of this panel until it returns.
            let slot = unsafe { self.leaves.write(leaf_idx) };
            match slot {
                BlockLeaf::Solved(Leaf::LowRank(_)) => {
                    if let BlockLeaf::Solved(Leaf::LowRank(block)) =
                        std::mem::replace(slot, BlockLeaf::Empty)
                    {
                        let (row, col) = self.leaf_clusters[leaf_idx];
                        far_orig_leaves.push(leaf_idx);
                        raw.push(RawFar {
                            row,
                            col,
                            block,
                            low_precision: false,
                        });
                    }
                }
                BlockLeaf::Solved(Leaf::Dense(_)) => {
                    let place = self.places[leaf_idx];
                    near_leaves.push((leaf_idx, place.row - row_origin, place.col - col_origin));
                }
                _ => {}
            }
        }

        rsprobe::add!(DEBUG, "panel_far_blocks", raw.len());
        let panel = compress_raw_into_panel(
            self.tree,
            (spec.row_root, spec.col_root),
            spec.is_lower,
            raw,
            far_orig_leaves.clone(),
            near_leaves,
            (&self.basis_opts, self.full_height, 0),
        )?;

        for (far_idx, &orig_leaf) in far_orig_leaves.iter().enumerate() {
            // SAFETY: same barrier exclusivity as above.
            let slot = unsafe { self.leaves.write(orig_leaf) };
            *slot = BlockLeaf::PanelFar {
                panel: panel_id,
                far_idx,
            };
        }

        let _ = self.panels[panel_id].set(panel);
        Ok(())
    }

    fn take_input_leaf(
        &self,
        leaf: usize,
        unexpected: &str,
        expand_far: impl FnOnce(usize, usize, Held<T>, bool) -> Result<Leaf<T>, RslabError>,
    ) -> Result<Leaf<T>, RslabError> {
        // SAFETY: Plan::graph_with_barriers grants exclusive access to leaf
        // during Factor and Solve before any downstream read of leaf.
        let slot = unsafe { self.leaves.write(leaf) };
        match std::mem::replace(slot, BlockLeaf::Empty) {
            BlockLeaf::InputNear(held) => Ok(held.full()),
            BlockLeaf::InputFar {
                row,
                col,
                coupling,
                transposed,
            } => expand_far(row, col, coupling, transposed),
            _ => Err(RslabError::InvalidInput(unexpected.to_string())),
        }
    }
}

impl<T: Scalar> FactorStore<T> for H2Store<'_, T> {
    fn leaf_count(&self) -> usize {
        self.places.len()
    }

    fn apply_add(&self, at: usize, transposed: bool, alpha: T, x: MatRef<'_, T>, y: MatMut<'_, T>) {
        if let Some(panel_id) = self.panel_of_node[at] {
            if let Some(panel) = self.panels[panel_id].get() {
                panel.apply_add(self.tree, &self.leaves, transposed, alpha, x, y);
                return;
            }
        }
        match self.nodes[at].kind {
            Kind::Leaf(leaf) => match self.leaves.read(leaf) {
                BlockLeaf::Solved(l) => l.apply_add(transposed, alpha, x, y),
                BlockLeaf::PanelFar { panel, far_idx } => {
                    if let Some(p) = self.panels[*panel].get() {
                        p.apply_single_far(self.tree, *far_idx, transposed, alpha, x, y);
                    }
                }
                BlockLeaf::Empty | BlockLeaf::InputNear(_) | BlockLeaf::InputFar { .. } => {}
            },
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
        }
    }

    fn to_dense(&self, at: usize, transposed: bool, out: MatMut<'_, T>) {
        match self.nodes[at].kind {
            Kind::Leaf(leaf) => match self.leaves.read(leaf) {
                BlockLeaf::Solved(l) => l.write_to_dense(transposed, out),
                BlockLeaf::PanelFar { panel, far_idx } => {
                    if let Some(p) = self.panels[*panel].get() {
                        Leaf::LowRank(p.far_low_rank(self.tree, *far_idx))
                            .write_to_dense(transposed, out);
                    }
                }
                BlockLeaf::Empty | BlockLeaf::InputNear(_) | BlockLeaf::InputFar { .. } => {}
            },
            Kind::Split(kids) => {
                split_to_dense(self.nodes, kids, transposed, out, &|c, t, o| {
                    self.to_dense(c, t, o);
                });
            }
        }
    }

    fn block_kind(&self, at: usize) -> BlockKind {
        let Some(node) = self.nodes.get(at) else {
            return BlockKind::Split;
        };
        let Kind::Leaf(leaf) = node.kind else {
            return BlockKind::Split;
        };
        match self.leaves.read(leaf) {
            BlockLeaf::Solved(Leaf::Dense(_)) => BlockKind::Dense,
            BlockLeaf::Solved(Leaf::LowRank(lr)) => BlockKind::LowRank(lr.rank()),
            BlockLeaf::PanelFar { panel, far_idx } => {
                self.panels[*panel].get().map_or(BlockKind::Split, |p| {
                    BlockKind::LowRank(p.far_rank(*far_idx))
                })
            }
            BlockLeaf::Empty | BlockLeaf::InputNear(_) | BlockLeaf::InputFar { .. } => {
                BlockKind::Split
            }
        }
    }

    fn dense_leaf(&self, at: usize) -> Option<&Mat<T>> {
        let Kind::Leaf(leaf) = self.nodes.get(at)?.kind else {
            return None;
        };
        match self.leaves.read(leaf) {
            BlockLeaf::Solved(Leaf::Dense(m)) => Some(m),
            _ => None,
        }
    }

    fn low_rank_leaf(&self, at: usize) -> Option<LowRankRef<'_, T>> {
        let Kind::Leaf(leaf) = self.nodes.get(at)?.kind else {
            return None;
        };
        match self.leaves.read(leaf) {
            BlockLeaf::Solved(Leaf::LowRank(lr)) => Some(LowRankRef::Borrowed(lr)),
            BlockLeaf::PanelFar { panel, far_idx } => {
                let p = self.panels[*panel].get()?;
                Some(LowRankRef::Owned(p.far_low_rank(self.tree, *far_idx)))
            }
            _ => None,
        }
    }

    fn multiply_pair(
        &self,
        left: usize,
        right: usize,
        bound: Bound,
    ) -> Result<ProductResult<T>, RslabError> {
        match (self.classify(left), self.classify(right)) {
            (
                Operand::PanelFar {
                    panel: pl,
                    far_idx: fl,
                },
                Operand::PanelFar {
                    panel: pr,
                    far_idx: fr,
                },
            ) => {
                let _s = rsprobe::scope!(DEBUG, "panel_coupling_product");
                let fb_l = &pl.far[fl];
                let fb_r = &pr.far[fr];
                if fb_l.col != fb_r.row {
                    return Ok(ProductResult::Unhandled);
                }
                if coupling_rank(&fb_l.coupling) == 0
                    || coupling_rank(&fb_r.coupling) == 0
                    || pl.row_basis.rank(fb_l.row) == 0
                    || pl.col_basis.rank(fb_l.col) == 0
                    || pr.row_basis.rank(fb_r.row) == 0
                    || pr.col_basis.rank(fb_r.col) == 0
                {
                    return Ok(ProductResult::Zero);
                }
                let g = pl
                    .col_basis
                    .inner_product(self.tree, &pr.row_basis, fb_l.col);
                let Some((a, b)) =
                    coupling_product_truncated(&fb_l.coupling, g.as_ref(), &fb_r.coupling, bound)?
                else {
                    return Ok(ProductResult::Zero);
                };
                let u = pl.row_basis.apply_cluster(self.tree, fb_l.row, a.as_ref());
                let v = pr.col_basis.apply_cluster(self.tree, fb_r.col, b.as_ref());
                Ok(ProductResult::Factors(u, v))
            }
            (Operand::PanelFar { panel, far_idx }, Operand::SolvedLowRank(lr)) => {
                self.multiply_panel_and_low_rank(panel, far_idx, false, lr, bound)
            }
            (Operand::SolvedLowRank(lr), Operand::PanelFar { panel, far_idx }) => {
                self.multiply_panel_and_low_rank(panel, far_idx, true, lr, bound)
            }
            (Operand::PanelFar { panel, far_idx }, Operand::Other) => {
                self.multiply_panel_and_other(panel, far_idx, false, right, bound)
            }
            (Operand::Other, Operand::PanelFar { panel, far_idx }) => {
                self.multiply_panel_and_other(panel, far_idx, true, left, bound)
            }
            _ => Ok(ProductResult::Unhandled),
        }
    }

    fn take_for_factor(&self, leaf: usize) -> Result<Leaf<T>, RslabError> {
        self.take_input_leaf(
            leaf,
            "a block of a cluster with itself is admissible",
            |row, col, coupling, transposed| {
                let clusters = self.tree.clusters();
                let mut out = Mat::zeros(clusters[row].len, clusters[col].len);
                let lr = coupling_to_low_rank_with(
                    &coupling,
                    transposed,
                    |a| self.input_row_basis.apply_cluster(row, a),
                    |b| self.input_col_basis.apply_cluster(col, b),
                    || self.input_row_basis.expand(row),
                    || self.input_col_basis.expand(col),
                );
                Leaf::LowRank(lr).write_to_dense(false, out.as_mut());
                Ok(Leaf::Dense(out))
            },
        )
    }

    fn take_for_solve(&self, leaf: usize, bound: Bound) -> Result<Leaf<T>, RslabError> {
        self.take_input_leaf(
            leaf,
            "unexpected leaf state during H2 LU solve",
            |row, col, coupling, transposed| {
                let _s = rsprobe::scope!(DEBUG, "input_far_expand");
                let clusters = self.tree.clusters();
                let (m, n) = (clusters[row].len, clusters[col].len);
                let Some((u_c, v_c)) = truncate_coupling(coupling, transposed, bound)? else {
                    return Ok(Leaf::LowRank(LowRank::zero(m, n)));
                };
                rsprobe::add!(DEBUG, "input_expand_scalars", (m + n) * u_c.cols());
                let u = self.input_row_basis.apply_cluster(row, u_c.as_ref());
                let v = self.input_col_basis.apply_cluster(col, v_c.as_ref());
                Ok(Leaf::LowRank(LowRank::from_mats(u, v)))
            },
        )
    }

    fn finish_solve(&self, _block: usize, leaf: usize, solved: Leaf<T>) -> Result<(), RslabError> {
        // SAFETY: exclusive ownership of leaf during Solve.
        let slot = unsafe { self.leaves.write(leaf) };
        *slot = BlockLeaf::Solved(solved);
        Ok(())
    }

    fn finish_done(&self, at: usize) -> Result<(), RslabError> {
        if let Some(panel_id) = self.panel_of_node[at] {
            self.compress_panel(panel_id)?;
        }
        Ok(())
    }
}

type MergedSide<T> = (ClusterBasis<T>, ClusterBasis<T>, Vec<(usize, FarBlock<T>)>);

fn merge_side_panels<T: Scalar>(
    tree: &ClusterTree,
    mut panels: Vec<PanelH2<T>>,
    opts: &H2Options,
) -> Result<MergedSide<T>, RslabError> {
    let n_clusters = tree.clusters().len();
    if panels.is_empty() {
        let empty = ClusterBasis::from_core(tree.clone(), SubtreeBasis::empty(tree));
        return Ok((empty.clone(), empty, Vec::new()));
    }
    if panels.len() == 1
        && panels[0].row_basis.is_full_tree(n_clusters)
        && panels[0].col_basis.is_full_tree(n_clusters)
    {
        let panel = panels.remove(0);
        let row_basis = ClusterBasis::from_core(tree.clone(), panel.row_basis);
        let col_basis = ClusterBasis::from_core(tree.clone(), panel.col_basis);
        let far = panel.far_orig_leaves.into_iter().zip(panel.far).collect();
        return Ok((row_basis, col_basis, far));
    }

    let weight_flops = |use_col: bool| -> Work {
        let flops: usize = panels
            .iter()
            .map(|p| {
                let b = if use_col { &p.col_basis } else { &p.row_basis };
                let c_sc: usize = p.far.iter().map(|fb| fb.coupling.stored()).sum();
                let max_r = p
                    .far
                    .iter()
                    .map(|fb| coupling_rank(&fb.coupling))
                    .max()
                    .unwrap_or(1)
                    .max(1);
                b.stored().saturating_add(c_sc).saturating_mul(max_r)
            })
            .sum();
        Work::of(flops.max(1) as f64, APPLY_RATE.of::<T>())
    };

    let (row_res, col_res) = join(
        Work::ns(f64::INFINITY),
        || {
            let row_weights: Vec<Vec<Mat<T>>> = map(panels.len(), weight_flops(false), |i| {
                panels[i].row_basis.compute_coupling_weights(
                    tree,
                    &panels[i].far,
                    false,
                    opts.weight,
                )
            });
            let row_refs: Vec<&SubtreeBasis<T>> = panels.iter().map(|p| &p.row_basis).collect();
            merge_subtree_bases(tree.clone(), &row_refs, &row_weights, opts.basis_bound)
        },
        || {
            let col_weights: Vec<Vec<Mat<T>>> = map(panels.len(), weight_flops(true), |i| {
                panels[i].col_basis.compute_coupling_weights(
                    tree,
                    &panels[i].far,
                    true,
                    opts.weight,
                )
            });
            let col_refs: Vec<&SubtreeBasis<T>> = panels.iter().map(|p| &p.col_basis).collect();
            merge_subtree_bases(tree.clone(), &col_refs, &col_weights, opts.basis_bound)
        },
    );
    let (row_basis, row_transforms) = row_res?;
    let (col_basis, col_transforms) = col_res?;

    let total_far: usize = panels.iter().map(|p| p.far.len()).sum();
    let mut tasks: Vec<(usize, usize, usize, usize, FarBlock<T>)> = Vec::with_capacity(total_far);
    let mut xform_flops = 0usize;
    for (p_idx, panel) in panels.into_iter().enumerate() {
        for (fb, orig_leaf) in panel.far.into_iter().zip(panel.far_orig_leaves) {
            let rl = panel.row_basis.local_of(fb.row).unwrap_or(0);
            let cl = panel.col_basis.local_of(fb.col).unwrap_or(0);
            let kr = row_transforms[p_idx][rl].rows();
            let kc = col_transforms[p_idx][cl].rows();
            xform_flops =
                xform_flops.saturating_add(fb.coupling.stored().saturating_mul(kr.max(kc).max(1)));
            tasks.push((orig_leaf, p_idx, rl, cl, fb));
        }
    }
    let xform_work = Work::of(xform_flops.max(1) as f64, APPLY_RATE.of::<T>());
    let merged_far: Vec<(usize, FarBlock<T>)> =
        map_owned(tasks, xform_work, |(orig_leaf, p_idx, rl, cl, fb)| {
            let t_r = row_transforms[p_idx][rl].as_ref();
            let t_c = col_transforms[p_idx][cl].as_ref();
            let coupling = transform_coupling(&fb.coupling, t_r, t_c);
            (
                orig_leaf,
                FarBlock {
                    row: fb.row,
                    col: fb.col,
                    coupling,
                },
            )
        });
    Ok((row_basis, col_basis, merged_far))
}

fn estimate_sum_peak(plan: &Plan<'_>, avg_rank: u64) -> u64 {
    let mut spot_est = vec![0u64; plan.spots.len()];
    let mut live = 0u64;
    let mut peak = 0u64;

    let mark = |spot_est: &mut [u64], live: &mut u64, peak: &mut u64, idx: usize| {
        if spot_est[idx] == 0 {
            let s = plan.spots[idx];
            let (r, c) = (s.rows as u64, s.cols as u64);
            let est = ((r + c) * avg_rank).min(r * c);
            spot_est[idx] = est;
            *live += est;
            *peak = (*peak).max(*live);
        }
    };
    let clear = |spot_est: &mut [u64], live: &mut u64, idx: usize| {
        *live = live.saturating_sub(spot_est[idx]);
        spot_est[idx] = 0;
    };

    for &op in &plan.ops {
        match op {
            Op::Product { into, .. } => mark(&mut spot_est, &mut live, &mut peak, into as usize),
            Op::Push(at) => {
                let idx = at as usize;
                clear(&mut spot_est, &mut live, idx);
                for kid in plan.spots[idx].kids.into_iter().flatten() {
                    mark(&mut spot_est, &mut live, &mut peak, kid as usize);
                }
            }
            Op::Merge(at) => {
                let idx = at as usize;
                for kid in plan.spots[idx].kids.into_iter().flatten() {
                    clear(&mut spot_est, &mut live, kid as usize);
                }
                mark(&mut spot_est, &mut live, &mut peak, idx);
            }
            Op::Factor { at, .. } | Op::Solve { block: at, .. } => {
                clear(&mut spot_est, &mut live, at as usize);
            }
            Op::Done(_) => {}
        }
    }
    peak
}

impl<T: Scalar> H2Matrix<T> {
    /// Estimates the memory needed to factor this [`H2Matrix`] natively into an
    /// [`H2Lu`] with truncation tolerance `tol` and to apply it to `nrhs`
    /// right-hand sides.
    ///
    /// The estimate uses the fixed block-cluster tree, the panel schedule, and
    /// the current input cluster ranks without running numerical elimination,
    /// so it finishes in milliseconds even on large problems. Because
    /// post-fill singular value ranks depend on the numerical Schur
    /// complements, actual factor storage and peak memory can exceed this
    /// input-rank estimate on matrices with significant rank growth.
    pub fn lu_memory_plan(&self, tol: f64, nrhs: usize) -> Result<MemoryPlan, RslabError> {
        validate_square(self)?;
        let (st, _) = build_structural_tree(self);
        let plan = Plan::new(&st.nodes)?;
        let (panel_specs, _, _) = plan_panels(&st);

        let scalar_bytes = std::mem::size_of::<T>() as u64;
        let n = self.row_basis().tree().n();
        let active_threads = threads().max(1);

        let mut pivot_scalars = 0u64;
        let mut near_scalars = 0u64;
        let mut far_coupling_scalars = 0u64;
        for (&(r_cl, c_cl), &src) in st.leaf_clusters.iter().zip(&st.leaf_sources) {
            let rc = self.row_basis().tree().clusters()[r_cl];
            let cc = self.row_basis().tree().clusters()[c_cl];
            if r_cl == c_cl {
                pivot_scalars += (rc.len as u64) * (cc.len as u64);
            } else if matches!(src, LeafSource::Far { .. }) {
                let kr = self.row_basis().rank(r_cl) as u64;
                let kc = self.col_basis().rank(c_cl) as u64;
                let max_c = (rc.len as u64) * (cc.len as u64);
                let est = if tol == 0.0 {
                    max_c
                } else {
                    (kr * kc).min(max_c)
                };
                far_coupling_scalars += est;
            } else {
                near_scalars += (rc.len as u64) * (cc.len as u64);
            }
        }

        let in_basis_scalars = (self.row_basis().stored() + self.col_basis().stored()) as u64;
        let factor_basis_scalars = 2 * in_basis_scalars;
        let factor_scalars =
            pivot_scalars + near_scalars + far_coupling_scalars + factor_basis_scalars;

        let mut paneled_leaf = vec![false; st.leaf_sources.len()];
        let mut panel_h1: Vec<u64> = Vec::with_capacity(panel_specs.len());
        for p in &panel_specs {
            panel_h1.push(p.h1_scalars as u64);
            for &leaf_idx in &p.leaves {
                paneled_leaf[leaf_idx] = true;
            }
        }
        panel_h1.sort_unstable_by(|a, b| b.cmp(a));
        let concurrent_panels = active_threads.min(panel_h1.len());
        let active_panel_h1_scalars: u64 = panel_h1.iter().take(concurrent_panels).sum();
        let unpaneled_h1_scalars: u64 = st
            .leaf_h1_scalars
            .iter()
            .enumerate()
            .filter(|&(i, _)| !paneled_leaf[i])
            .map(|(_, &sc)| sc as u64)
            .sum();

        let avg_rank = (self
            .row_basis()
            .max_rank()
            .max(self.col_basis().max_rank())
            .max(1)) as u64;
        let peak_sum_scalars = estimate_sum_peak(&plan, avg_rank);

        let merge_scratch_scalars = 2 * factor_basis_scalars + far_coupling_scalars;
        let elim_peak_scalars = factor_scalars
            + in_basis_scalars
            + active_panel_h1_scalars
            + unpaneled_h1_scalars
            + peak_sum_scalars;
        let merge_peak_scalars = factor_scalars + merge_scratch_scalars;
        let peak_scalars = elim_peak_scalars.max(merge_peak_scalars);

        let est_total_rank = self.row_basis().total_rank() + self.col_basis().total_rank();
        let solve_bytes = h2_lu_apply_bytes::<T>(n, est_total_rank, nrhs) as u64;

        Ok(MemoryPlan {
            threads: active_threads,
            nrhs,
            analysis_bytes: self.bytes() as u64,
            analysis_growth_bytes: 0,
            factor_bytes: factor_scalars * scalar_bytes,
            factor_peak_bytes: peak_scalars * scalar_bytes + BOOKKEEPING,
            solve_bytes,
            kept_bytes: 0,
        })
    }

    /// Consumes this square or symmetric [`H2Matrix`] and factors it natively
    /// into an [`H2Lu`] without materializing an intermediate
    /// [`HMatrix`](super::HMatrix) or [`HLu`](super::HLu).
    ///
    /// Schur sums and off-diagonal leaves truncate at `tol` times the
    /// root-mean-square singular value scale of the diagonal leaves, matching
    /// [`HMatrix::lu`](super::HMatrix::lu). Nested `L` and `U` cluster bases
    /// compress with per-block relative tolerance `tol`, matching
    /// [`HLu::into_h2`](super::HLu::into_h2) and preserving invariance under
    /// scalar rescaling. A diagonal pivot whose magnitude is at most `floor` is
    /// raised to `floor` in its own direction.
    pub fn into_lu(self, tol: f64, floor: f64) -> Result<H2Lu<T>, RslabError> {
        let _s = rsprobe::scope!(DEBUG, "h2_lu");
        validate_square(&self)?;
        let (st, panel_specs, panel_of_node, barriers, built) = {
            let _s = rsprobe::scope!(DEBUG, "h2_setup");
            let (st, maps) = build_structural_tree(&self);
            let (panel_specs, panel_of_node, barriers) = plan_panels(&st);
            let parts = self.into_parts();
            let built = build_block_leaves(parts, &st, &maps)?;
            (st, panel_specs, panel_of_node, barriers, built)
        };
        let plan = {
            let _s = rsprobe::scope!(DEBUG, "h2_plan");
            Plan::new(&st.nodes)?
        };
        let BuiltLeaves {
            row_basis: input_row_basis,
            col_basis: input_col_basis_opt,
            leaves,
            diag_sq,
        } = built;
        let input_col_basis = input_col_basis_opt.as_ref().unwrap_or(&input_row_basis);
        let tree = input_row_basis.tree().clone();
        let full_height = tree_height(&tree);
        let n = tree.n();
        let elim_bound = Bound::Absolute(tol * (diag_sq / n.max(1) as f64).sqrt());
        let basis_opts = H2Options::new(tol);

        let (leaves, pivots, panels, raised) = {
            let _s = rsprobe::scope!(DEBUG, "h2_elim");
            let store = H2Store {
                nodes: &st.nodes,
                tree: &tree,
                places: &st.places,
                leaf_clusters: &st.leaf_clusters,
                input_row_basis: &input_row_basis,
                input_col_basis,
                panel_specs: &panel_specs,
                panel_of_node: &panel_of_node,
                panels: (0..panel_specs.len()).map(|_| OnceLock::new()).collect(),
                leaves: Ordered::new(leaves),
                basis_opts,
                full_height,
            };
            let (pivots, raised) = run_elimination(&plan, &store, &barriers, elim_bound, floor)?;
            let panels: Vec<PanelH2<T>> = store
                .panels
                .into_iter()
                .filter_map(OnceLock::into_inner)
                .collect();
            (store.leaves.into_inner(), pivots, panels, raised)
        };
        drop(plan);
        drop(input_col_basis_opt);
        drop(input_row_basis);

        let mut l_panels = Vec::new();
        let mut u_panels = Vec::new();
        for panel in panels {
            if panel.is_lower {
                l_panels.push(panel);
            } else {
                u_panels.push(panel);
            }
        }

        let n_orig = st.places.len();
        let mut orig_to_near: Vec<Option<usize>> = vec![None; n_orig];
        let mut orig_to_far: Vec<Option<usize>> = vec![None; n_orig];
        let mut near_places = Vec::new();
        let mut near_leaves = Vec::new();
        let mut final_pivots: Vec<Option<Lu<T>>> = Vec::with_capacity(n_orig);
        let mut l_raw = Vec::new();
        let mut l_raw_orig = Vec::new();
        let mut u_raw = Vec::new();
        let mut u_raw_orig = Vec::new();

        for (orig_idx, (((place, leaf), pivot_cell), &(row, col))) in st
            .places
            .into_iter()
            .zip(leaves)
            .zip(pivots)
            .zip(&st.leaf_clusters)
            .enumerate()
        {
            if let Some(lu) = pivot_cell.into_inner() {
                final_pivots.push(Some(lu));
                continue;
            }
            final_pivots.push(None);
            match leaf {
                BlockLeaf::Solved(Leaf::Dense(entries)) => {
                    orig_to_near[orig_idx] = Some(near_leaves.len());
                    near_places.push(place);
                    near_leaves.push(Held::Full(Leaf::Dense(entries)));
                }
                BlockLeaf::Solved(Leaf::LowRank(block)) => {
                    let item = RawFar {
                        row,
                        col,
                        block,
                        low_precision: false,
                    };
                    if place.row > place.col {
                        l_raw_orig.push(orig_idx);
                        l_raw.push(item);
                    } else {
                        u_raw_orig.push(orig_idx);
                        u_raw.push(item);
                    }
                }
                _ => {}
            }
        }

        let par_depth = (threads().next_power_of_two().trailing_zeros() as usize) + 1;
        {
            let _s = rsprobe::scope!(DEBUG, "h2_post_compress");
            let side_depth = if !l_raw.is_empty() && !u_raw.is_empty() {
                par_depth.saturating_sub(1)
            } else {
                par_depth
            };
            let (l_post, u_post) = join(
                Work::ns(f64::INFINITY),
                || {
                    if l_raw.is_empty() {
                        Ok(None)
                    } else {
                        compress_raw_into_panel(
                            &tree,
                            (0, 0),
                            true,
                            l_raw,
                            l_raw_orig,
                            Vec::new(),
                            (&basis_opts, full_height, side_depth),
                        )
                        .map(Some)
                    }
                },
                || {
                    if u_raw.is_empty() {
                        Ok(None)
                    } else {
                        compress_raw_into_panel(
                            &tree,
                            (0, 0),
                            false,
                            u_raw,
                            u_raw_orig,
                            Vec::new(),
                            (&basis_opts, full_height, side_depth),
                        )
                        .map(Some)
                    }
                },
            );
            if let Some(panel) = l_post? {
                l_panels.push(panel);
            }
            if let Some(panel) = u_post? {
                u_panels.push(panel);
            }
        }

        let (l_row_basis, l_col_basis, l_far, u_row_basis, u_col_basis, u_far) = {
            let _s = rsprobe::scope!(DEBUG, "h2_merge_panels");
            let (l_res, u_res) = join(
                Work::ns(f64::INFINITY),
                || merge_side_panels(&tree, l_panels, &basis_opts),
                || merge_side_panels(&tree, u_panels, &basis_opts),
            );
            let (lr, lc, lf) = l_res?;
            let (ur, uc, uf) = u_res?;
            (lr, lc, lf, ur, uc, uf)
        };

        let mut far_couplings = Vec::with_capacity(l_far.len() + u_far.len());
        for (orig_idx, fb) in l_far.into_iter().chain(u_far) {
            orig_to_far[orig_idx] = Some(far_couplings.len());
            far_couplings.push(fb);
        }

        let _s = rsprobe::scope!(DEBUG, "h2_from_parts");
        Ok(H2Lu::from_parts(H2LuParts {
            order: tree.order().to_vec(),
            bases: [l_row_basis, l_col_basis, u_row_basis, u_col_basis],
            nodes: st.nodes,
            pivots: final_pivots,
            near_places,
            near_leaves,
            far_couplings,
            orig_to_near: &orig_to_near,
            orig_to_far: &orig_to_far,
            raised,
        }))
    }

    /// Factors this square or symmetric [`H2Matrix`] natively into an [`H2Lu`]
    /// while keeping `self` intact; [`into_lu`](Self::into_lu) consumes `self`
    /// to avoid holding the input leaves beside the factors.
    pub fn lu(&self, tol: f64, floor: f64) -> Result<H2Lu<T>, RslabError> {
        self.clone().into_lu(tol, floor)
    }
}
