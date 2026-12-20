//! Direct native H2-LU factorization ([`H2Matrix::lu`], [`H2Matrix::into_lu`],
//! [`H2Matrix::lu_memory_plan`]) producing an [`H2Lu`] without constructing an
//! intermediate [`HMatrix`](super::HMatrix) or [`HLu`](super::HLu).
//!
//! Unprocessed far-field blocks remain compressed as H2 couplings until
//! `Op::Solve` consumes them. Completed off-diagonal sub-panels are compressed
//! immediately into immutable subtree H2 panels at their `Op::Done` barriers,
//! bounding live unshared low-rank factors across parallel workers. Once the
//! left-looking [`Plan`] finishes, the panel bases are merged purely in
//! coupling space into the four nested [`ClusterBasis`] trees of [`H2Lu`].

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::constants::{BOOKKEEPING, COUPLING_SCHEDULE_MIN_SCALARS};
use crate::dense::lu::Lu;
use crate::dense::mat::{gemm, Mat, MatMut, MatRef};
use crate::dense::qr::Bound;
use crate::error::RslabError;
use crate::parallel::Ordered;
use crate::scalar::Scalar;
use crate::MemoryPlan;
use rspool::{map, map_owned, threads, Work};

use super::basis::{
    merge_subtree_bases, BasisWeight, ClusterBasis, H2Options, RawFar, SubtreeBasis,
};
use super::coupling::{
    cluster_map, coupling_apply_add, coupling_from_projected, transform_coupling,
    validate_tree_order, FarBlock,
};
use super::h2_lu::{h2_lu_apply_bytes, H2Lu};
use super::h2_matrix::{H2Matrix, H2Parts};
use super::low_rank::LowRank;
use super::lu::{run_elimination, FactorStore, LeafRef};
use super::matrix::{split_apply_add, split_to_dense, Held, Kind, Leaf, Node, APPLY_RATE};
use super::plan::{Op, Plan};
use super::product::Place;
use super::tree::ClusterTree;

enum BlockLeaf<T: Scalar> {
    Empty,
    Dense(Held<T>),
    InputFar {
        row: usize,
        col: usize,
        coupling: Held<T>,
        transposed: bool,
    },
    SolvedLowRank(Leaf<T>),
    PanelFar {
        panel: usize,
        far_idx: usize,
    },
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
}

impl<T: Scalar> PanelH2<T> {
    fn far_low_rank(&self, tree: &ClusterTree, far_idx: usize) -> LowRank<T> {
        let fb = &self.far[far_idx];
        let u_basis = self.row_basis.expand(tree, fb.row);
        let v_basis = self.col_basis.expand(tree, fb.col);
        coupling_to_low_rank(u_basis, v_basis, &fb.coupling, false)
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
        if x.cols() == 0 {
            return;
        }
        let fb = &self.far[far_idx];
        let (src_basis, dst_basis, src_c, dst_c) = if transposed {
            (&self.row_basis, &self.col_basis, fb.row, fb.col)
        } else {
            (&self.col_basis, &self.row_basis, fb.col, fb.row)
        };
        let x_hat = src_basis.forward_cluster(tree, src_c, x);
        let dst_rank = dst_basis
            .local_of(dst_c)
            .map(|l| {
                let (a, b) = dst_basis.slot_range(l);
                b - a
            })
            .unwrap_or(0);
        if x_hat.rows() == 0 || dst_rank == 0 {
            return;
        }
        let mut y_hat = Mat::zeros(dst_rank, x.cols());
        let mut scratch = (Vec::new(), Vec::new());
        coupling_apply_add(
            &fb.coupling,
            transposed,
            alpha,
            x_hat.as_ref(),
            y_hat.as_mut(),
            &mut scratch,
        );
        dst_basis.backward_cluster_add(tree, dst_c, y_hat.as_ref(), y);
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
        let cols = x.cols();
        if cols == 0 {
            return;
        }
        let (src_basis, dst_basis) = if transposed {
            (&self.row_basis, &self.col_basis)
        } else {
            (&self.col_basis, &self.row_basis)
        };
        if !self.far.is_empty() && src_basis.total_rank() > 0 && dst_basis.total_rank() > 0 {
            let x_hat = src_basis.forward_into(tree, x);
            let mut y_hat = vec![T::zero(); dst_basis.total_rank() * cols];
            let mut scratch = (Vec::new(), Vec::new());
            for fb in &self.far {
                let (src_c, dst_c) = if transposed {
                    (fb.row, fb.col)
                } else {
                    (fb.col, fb.row)
                };
                let (Some(sl), Some(dl)) = (src_basis.local_of(src_c), dst_basis.local_of(dst_c))
                else {
                    continue;
                };
                let (s0, s1) = src_basis.slot_range(sl);
                let (d0, d1) = dst_basis.slot_range(dl);
                if s1 == s0 || d1 == d0 {
                    continue;
                }
                let x_slot = MatRef::from_col_major(&x_hat[s0 * cols..s1 * cols], s1 - s0, cols);
                let y_slot =
                    MatMut::from_col_major(&mut y_hat[d0 * cols..d1 * cols], d1 - d0, cols);
                coupling_apply_add(
                    &fb.coupling,
                    transposed,
                    alpha,
                    x_slot,
                    y_slot,
                    &mut scratch,
                );
            }
            dst_basis.backward_add(tree, &mut y_hat, y.rb_mut());
        }
        for &(leaf_idx, row_off, col_off) in &self.near_leaves {
            if let BlockLeaf::Dense(held) = leaves.read(leaf_idx) {
                let (xr, yr, x_len, y_len) = if transposed {
                    (row_off, col_off, held.rows(), held.cols())
                } else {
                    (col_off, row_off, held.cols(), held.rows())
                };
                held_apply_add(
                    held,
                    transposed,
                    alpha,
                    x.sub(xr, x_len, 0, cols),
                    y.rb_mut().sub(yr, y_len, 0, cols),
                );
            }
        }
    }
}

fn held_apply_add<T: Scalar>(
    held: &Held<T>,
    transposed: bool,
    alpha: T,
    x: MatRef<'_, T>,
    y: MatMut<'_, T>,
) {
    match held {
        Held::Full(leaf) => leaf.apply_add(transposed, alpha, x, y),
        Held::Low(_) => held.clone().full().apply_add(transposed, alpha, x, y),
    }
}

fn held_write_to_dense<T: Scalar>(held: &Held<T>, transposed: bool, out: MatMut<'_, T>) {
    match held {
        Held::Full(leaf) => leaf.write_to_dense(transposed, out),
        Held::Low(_) => held.clone().full().write_to_dense(transposed, out),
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

fn coupling_to_low_rank<T: Scalar>(
    u_basis: Mat<T>,
    v_basis: Mat<T>,
    coupling: &Held<T>,
    transposed: bool,
) -> LowRank<T> {
    let (m, n) = (u_basis.rows(), v_basis.rows());
    let (kr, kc) = (u_basis.cols(), v_basis.cols());
    if m == 0 || n == 0 || kr == 0 || kc == 0 {
        return LowRank::zero(m, n);
    }
    match coupling.clone().full() {
        Leaf::Dense(s) => {
            let s_mat = if transposed {
                Mat::from_fn(s.cols(), s.rows(), |i, j| s[(j, i)])
            } else {
                s
            };
            if s_mat.rows() == 0 || s_mat.cols() == 0 {
                return LowRank::zero(m, n);
            }
            if s_mat.cols() <= s_mat.rows() {
                let mut u = Mat::zeros(m, s_mat.cols());
                gemm(
                    u.as_mut(),
                    false,
                    u_basis.as_ref(),
                    s_mat.as_ref(),
                    T::one(),
                );
                LowRank::from_mats(u, v_basis)
            } else {
                let mut v = Mat::zeros(n, s_mat.rows());
                gemm(
                    v.as_mut(),
                    false,
                    v_basis.as_ref(),
                    s_mat.as_ref().t(),
                    T::one(),
                );
                LowRank::from_mats(u_basis, v)
            }
        }
        Leaf::LowRank(lr) => {
            let (a, b) = lr.factors();
            let (left, right) = if transposed { (b, a) } else { (a, b) };
            let r = lr.rank();
            if r == 0 {
                return LowRank::zero(m, n);
            }
            let mut u = Mat::zeros(m, r);
            gemm(u.as_mut(), false, u_basis.as_ref(), left, T::one());
            let mut v = Mat::zeros(n, r);
            gemm(v.as_mut(), false, v_basis.as_ref(), right, T::one());
            LowRank::from_mats(u, v)
        }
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

struct StructuralTree {
    nodes: Vec<Node>,
    node_clusters: Vec<(usize, usize)>,
    places: Vec<Place>,
    leaf_clusters: Vec<(usize, usize)>,
    leaf_is_far: Vec<bool>,
    leaf_h1_scalars: Vec<usize>,
}

fn build_structural_tree<T: Scalar>(matrix: &H2Matrix<T>) -> Result<StructuralTree, RslabError> {
    let row_basis = matrix.row_basis();
    let col_basis = matrix.col_basis();
    let tree = row_basis.tree();
    let clusters = tree.clusters();
    let cmap = cluster_map(tree);
    let mirrored = matrix.is_symmetric();
    let (near_places, near_leaves) = matrix.near_blocks();
    let far = matrix.far_blocks();

    let mut near_map: HashMap<(usize, usize), usize> = HashMap::with_capacity(near_leaves.len());
    for (idx, (p, l)) in near_places.iter().zip(near_leaves).enumerate() {
        let r_cl = cmap[&(p.row, l.rows())];
        let c_cl = cmap[&(p.col, l.cols())];
        near_map.insert((r_cl, c_cl), idx);
    }
    let mut far_map: HashMap<(usize, usize), usize> = HashMap::with_capacity(far.len());
    for (idx, fb) in far.iter().enumerate() {
        far_map.insert((fb.row, fb.col), idx);
    }

    let mut out = StructuralTree {
        nodes: Vec::new(),
        node_clusters: Vec::new(),
        places: Vec::new(),
        leaf_clusters: Vec::new(),
        leaf_is_far: Vec::new(),
        leaf_h1_scalars: Vec::new(),
    };

    #[allow(clippy::too_many_arguments)]
    fn visit<T: Scalar>(
        clusters: &[super::Cluster],
        row_basis: &ClusterBasis<T>,
        col_basis: &ClusterBasis<T>,
        mirrored: bool,
        near_map: &HashMap<(usize, usize), usize>,
        far_map: &HashMap<(usize, usize), usize>,
        (r_cl, c_cl): (usize, usize),
        out: &mut StructuralTree,
    ) -> usize {
        let at = out.nodes.len();
        let (rc, cc) = (clusters[r_cl], clusters[c_cl]);
        out.nodes.push(Node {
            rows: rc.len,
            cols: cc.len,
            kind: Kind::Leaf(0),
            stored: 0,
        });
        out.node_clusters.push((r_cl, c_cl));

        let near_hit = lookup_mirrored(near_map, mirrored, r_cl, c_cl).is_some();
        let far_hit = lookup_mirrored(far_map, mirrored, r_cl, c_cl).is_some();

        if !near_hit && !far_hit {
            if let (Some((r0, r1)), Some((c0, c1))) = (rc.children, cc.children) {
                let kids = [(r0, c0), (r0, c1), (r1, c0), (r1, c1)].map(|pair| {
                    visit(
                        clusters, row_basis, col_basis, mirrored, near_map, far_map, pair, out,
                    )
                });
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
        if far_hit {
            let rank = row_basis.rank(r_cl).min(col_basis.rank(c_cl));
            out.leaf_is_far.push(true);
            out.leaf_h1_scalars.push((rc.len + cc.len) * rank);
        } else {
            out.leaf_is_far.push(false);
            out.leaf_h1_scalars.push(0);
        }
        at
    }

    visit(
        clusters,
        row_basis,
        col_basis,
        mirrored,
        &near_map,
        &far_map,
        (0, 0),
        &mut out,
    );
    Ok(out)
}

fn collect_far_summary(
    nodes: &[Node],
    leaf_is_far: &[bool],
    leaf_h1_scalars: &[usize],
    at: usize,
) -> (usize, usize) {
    match nodes[at].kind {
        Kind::Leaf(leaf) => (usize::from(leaf_is_far[leaf]), leaf_h1_scalars[leaf]),
        Kind::Split(kids) => {
            let mut count = 0usize;
            let mut sc = 0usize;
            for kid in kids {
                let (c, s) = collect_far_summary(nodes, leaf_is_far, leaf_h1_scalars, kid);
                count += c;
                sc += s;
            }
            (count, sc)
        }
    }
}

fn collect_all_leaves(nodes: &[Node], at: usize, out: &mut Vec<usize>) {
    match nodes[at].kind {
        Kind::Leaf(leaf) => out.push(leaf),
        Kind::Split(kids) => {
            for kid in kids {
                collect_all_leaves(nodes, kid, out);
            }
        }
    }
}

fn plan_panels(st: &StructuralTree) -> (Vec<PanelSpec>, Vec<Option<usize>>, Vec<bool>) {
    let mut specs = Vec::new();
    let mut panel_of_node = vec![None; st.nodes.len()];
    let mut barriers = vec![false; st.nodes.len()];

    fn mark(
        st: &StructuralTree,
        at: usize,
        is_lower: bool,
        specs: &mut Vec<PanelSpec>,
        panel_of_node: &mut [Option<usize>],
        barriers: &mut [bool],
    ) {
        let (far_count, h1_sc) =
            collect_far_summary(&st.nodes, &st.leaf_is_far, &st.leaf_h1_scalars, at);
        if far_count == 0 {
            return;
        }
        if let Kind::Split(kids) = st.nodes[at].kind {
            if far_count > 1 && h1_sc > COUPLING_SCHEDULE_MIN_SCALARS {
                for kid in kids {
                    mark(st, kid, is_lower, specs, panel_of_node, barriers);
                }
                return;
            }
            barriers[at] = true;
        }
        let id = specs.len();
        let (row_root, col_root) = st.node_clusters[at];
        let mut leaves = Vec::new();
        collect_all_leaves(&st.nodes, at, &mut leaves);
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
            kids[1],
            false,
            &mut specs,
            &mut panel_of_node,
            &mut barriers,
        );
        mark(
            st,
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

fn transpose_leaf<T: Scalar>(leaf: Leaf<T>) -> Leaf<T> {
    match leaf {
        Leaf::Dense(m) => Leaf::Dense(Mat::from_fn(m.cols(), m.rows(), |i, j| m[(j, i)])),
        Leaf::LowRank(lr) => {
            let (u, v) = lr.factors();
            Leaf::LowRank(LowRank::from_mats(v.to_mat(), u.to_mat()))
        }
    }
}

struct BuiltLeaves<T: Scalar> {
    row_basis: ClusterBasis<T>,
    col_basis: Option<ClusterBasis<T>>,
    leaves: Vec<BlockLeaf<T>>,
    diag_sq: f64,
}

type BlockLookup<'a, V> = (&'a HashMap<(usize, usize), usize>, &'a [Option<V>]);
type MergedSide<T> = (ClusterBasis<T>, ClusterBasis<T>, Vec<(usize, FarBlock<T>)>);

fn build_block_leaves<T: Scalar>(
    parts: H2Parts<T>,
    st: &StructuralTree,
) -> Result<BuiltLeaves<T>, RslabError> {
    let H2Parts {
        row_basis,
        col_basis,
        mirrored,
        near_places,
        near_leaves,
        far,
    } = parts;
    let tree = row_basis.tree();
    let cmap = cluster_map(tree);

    let mut near_slots: Vec<Option<Held<T>>> = near_leaves.into_iter().map(Some).collect();
    let mut near_map: HashMap<(usize, usize), usize> = HashMap::with_capacity(near_slots.len());
    for (idx, (p, slot)) in near_places.iter().zip(&near_slots).enumerate() {
        if let Some(l) = slot {
            near_map.insert((cmap[&(p.row, l.rows())], cmap[&(p.col, l.cols())]), idx);
        }
    }

    let mut far_slots: Vec<Option<FarBlock<T>>> = far.into_iter().map(Some).collect();
    let mut far_map: HashMap<(usize, usize), usize> = HashMap::with_capacity(far_slots.len());
    for (idx, slot) in far_slots.iter().enumerate() {
        if let Some(fb) = slot {
            far_map.insert((fb.row, fb.col), idx);
        }
    }

    let missing = || RslabError::InvalidInput("duplicate or missing H2 block leaf".to_string());
    let mut leaves: Vec<BlockLeaf<T>> = Vec::with_capacity(st.leaf_clusters.len());
    let mut diag_sq = 0.0_f64;

    for &(r_cl, c_cl) in &st.leaf_clusters {
        if let Some((idx, transposed)) = lookup_mirrored(&near_map, mirrored, r_cl, c_cl) {
            let held = if transposed {
                let orig = near_slots[idx].as_ref().ok_or_else(missing)?.clone().full();
                Held::Full(transpose_leaf(orig))
            } else if mirrored && r_cl != c_cl {
                near_slots[idx].as_ref().ok_or_else(missing)?.clone()
            } else {
                near_slots[idx].take().ok_or_else(missing)?
            };
            if r_cl == c_cl {
                let f = held.frobenius();
                diag_sq += f * f;
            }
            leaves.push(BlockLeaf::Dense(held));
        } else if let Some((idx, transposed)) = lookup_mirrored(&far_map, mirrored, r_cl, c_cl) {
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
        } else {
            let dense = assemble_unbalanced_leaf(
                tree,
                &row_basis,
                col_basis.as_ref().unwrap_or(&row_basis),
                mirrored,
                (&near_map, &near_slots),
                (&far_map, &far_slots),
                (r_cl, c_cl),
            );
            if r_cl == c_cl {
                let f = dense.frobenius();
                diag_sq += f * f;
            }
            leaves.push(BlockLeaf::Dense(Held::Full(dense)));
        }
    }

    Ok(BuiltLeaves {
        row_basis,
        col_basis,
        leaves,
        diag_sq,
    })
}

#[allow(clippy::too_many_arguments)]
fn assemble_unbalanced_leaf<T: Scalar>(
    tree: &ClusterTree,
    row_basis: &ClusterBasis<T>,
    col_basis: &ClusterBasis<T>,
    mirrored: bool,
    (near_map, near_slots): BlockLookup<'_, Held<T>>,
    (far_map, far_slots): BlockLookup<'_, FarBlock<T>>,
    (r_cl, c_cl): (usize, usize),
) -> Leaf<T> {
    let clusters = tree.clusters();
    let (rc, cc) = (clusters[r_cl], clusters[c_cl]);
    let mut out = Mat::zeros(rc.len, cc.len);
    let mut stack = vec![(r_cl, c_cl, 0usize, 0usize)];
    while let Some((r, c, ro, co)) = stack.pop() {
        let (ri, ci) = (clusters[r], clusters[c]);
        if let Some((idx, transposed)) = lookup_mirrored(near_map, mirrored, r, c) {
            if let Some(held) = &near_slots[idx] {
                held_write_to_dense(held, transposed, out.as_mut().sub(ro, ri.len, co, ci.len));
                continue;
            }
        }
        if let Some((idx, transposed)) = lookup_mirrored(far_map, mirrored, r, c) {
            if let Some(fb) = &far_slots[idx] {
                let lr = coupling_to_low_rank(
                    row_basis.expand(r),
                    col_basis.expand(c),
                    &fb.coupling,
                    transposed,
                );
                Leaf::LowRank(lr).write_to_dense(false, out.as_mut().sub(ro, ri.len, co, ci.len));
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

struct H2Store<'a, T: Scalar> {
    nodes: &'a [Node],
    tree: &'a ClusterTree,
    places: &'a [Place],
    leaf_clusters: &'a [(usize, usize)],
    leaf_is_far: &'a [bool],
    input_row_basis: &'a ClusterBasis<T>,
    input_col_basis: &'a ClusterBasis<T>,
    panel_specs: &'a [PanelSpec],
    panel_of_node: &'a [Option<usize>],
    panels: Vec<OnceLock<PanelH2<T>>>,
    leaves: Ordered<BlockLeaf<T>>,
    l_bound: Bound,
    u_bound: Bound,
}

impl<T: Scalar> H2Store<'_, T> {
    fn compress_panel(&self, panel_id: usize) -> Result<(), RslabError> {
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
                BlockLeaf::SolvedLowRank(_) => {
                    let prev = std::mem::replace(slot, BlockLeaf::Empty);
                    if let BlockLeaf::SolvedLowRank(Leaf::LowRank(block)) = prev {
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
                BlockLeaf::Dense(_) => {
                    let place = self.places[leaf_idx];
                    near_leaves.push((leaf_idx, place.row - row_origin, place.col - col_origin));
                }
                _ => {}
            }
        }

        let panel_bound = if spec.is_lower {
            self.l_bound
        } else {
            self.u_bound
        };
        let opts = H2Options::with_bound(panel_bound).with_weight(BasisWeight::Global);
        let row_basis =
            SubtreeBasis::build_from_blocks(self.tree, spec.row_root, &raw, false, &opts)?;
        let col_basis =
            SubtreeBasis::build_from_blocks(self.tree, spec.col_root, &raw, true, &opts)?;

        let mut far = Vec::with_capacity(raw.len());
        for (far_idx, (item, &orig_leaf)) in raw.into_iter().zip(&far_orig_leaves).enumerate() {
            let (u, v) = item.block.factors();
            let u_hat = row_basis.project(self.tree, item.row, u);
            let v_hat = col_basis.project(self.tree, item.col, v);
            drop(item.block);
            let r = u_hat.cols();
            let coupling = if r > 0 && r < u_hat.rows().min(v_hat.rows()) {
                Held::Full(Leaf::LowRank(LowRank::from_mats(u_hat, v_hat)))
            } else {
                coupling_from_projected(u_hat, v_hat, false)
            };
            far.push(FarBlock {
                row: item.row,
                col: item.col,
                coupling,
            });
            // SAFETY: same barrier exclusivity as above.
            let slot = unsafe { self.leaves.write(orig_leaf) };
            *slot = BlockLeaf::PanelFar {
                panel: panel_id,
                far_idx,
            };
        }

        let _ = self.panels[panel_id].set(PanelH2 {
            is_lower: spec.is_lower,
            row_basis,
            col_basis,
            far,
            far_orig_leaves,
            near_leaves,
        });
        Ok(())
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
                BlockLeaf::Dense(held) => held_apply_add(held, transposed, alpha, x, y),
                BlockLeaf::SolvedLowRank(l) => l.apply_add(transposed, alpha, x, y),
                BlockLeaf::PanelFar { panel, far_idx } => {
                    if let Some(p) = self.panels[*panel].get() {
                        p.apply_single_far(self.tree, *far_idx, transposed, alpha, x, y);
                    }
                }
                BlockLeaf::Empty | BlockLeaf::InputFar { .. } => {}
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
                BlockLeaf::Dense(held) => held_write_to_dense(held, transposed, out),
                BlockLeaf::SolvedLowRank(l) => l.write_to_dense(transposed, out),
                BlockLeaf::PanelFar { panel, far_idx } => {
                    if let Some(p) = self.panels[*panel].get() {
                        Leaf::LowRank(p.far_low_rank(self.tree, *far_idx))
                            .write_to_dense(transposed, out);
                    }
                }
                BlockLeaf::Empty | BlockLeaf::InputFar { .. } => {}
            },
            Kind::Split(kids) => {
                split_to_dense(self.nodes, kids, transposed, out, &|c, t, o| {
                    self.to_dense(c, t, o);
                });
            }
        }
    }

    fn leaf_view(&self, at: usize) -> Option<LeafRef<'_, T>> {
        let Kind::Leaf(leaf) = self.nodes.get(at)?.kind else {
            return None;
        };
        match self.leaves.read(leaf) {
            BlockLeaf::Dense(Held::Full(l)) | BlockLeaf::SolvedLowRank(l) => {
                Some(LeafRef::Borrowed(l))
            }
            BlockLeaf::Dense(held) => Some(LeafRef::Owned(held.clone().full())),
            BlockLeaf::PanelFar { panel, far_idx } => {
                let p = self.panels[*panel].get()?;
                Some(LeafRef::Owned(Leaf::LowRank(
                    p.far_low_rank(self.tree, *far_idx),
                )))
            }
            BlockLeaf::Empty | BlockLeaf::InputFar { .. } => None,
        }
    }

    fn take_for_factor(&self, leaf: usize) -> Result<Leaf<T>, RslabError> {
        // SAFETY: Plan::graph schedules Factor after all updates to leaf
        // and before all downstream reads of leaf.
        let slot = unsafe { self.leaves.write(leaf) };
        match std::mem::replace(slot, BlockLeaf::Empty) {
            BlockLeaf::Dense(held) => Ok(held.full()),
            _ => Err(RslabError::InvalidInput(
                "a block of a cluster with itself is admissible".to_string(),
            )),
        }
    }

    fn take_for_solve(&self, leaf: usize, bound: Bound) -> Result<Leaf<T>, RslabError> {
        // SAFETY: Plan::graph schedules Solve after all updates to leaf
        // and before all reads of leaf.
        let slot = unsafe { self.leaves.write(leaf) };
        match std::mem::replace(slot, BlockLeaf::Empty) {
            BlockLeaf::Dense(held) => Ok(held.full()),
            BlockLeaf::InputFar {
                row,
                col,
                coupling,
                transposed,
            } => {
                let u_basis = self.input_row_basis.expand(row);
                let v_basis = self.input_col_basis.expand(col);
                let mut lr = coupling_to_low_rank(u_basis, v_basis, &coupling, transposed);
                drop(coupling);
                lr.truncate_to(bound)?;
                Ok(Leaf::LowRank(lr))
            }
            _ => Err(RslabError::InvalidInput(
                "unexpected leaf state during H2 LU solve".to_string(),
            )),
        }
    }

    fn finish_solve(&self, block: usize, leaf: usize, solved: Leaf<T>) -> Result<(), RslabError> {
        // SAFETY: exclusive ownership of leaf during Solve.
        let slot = unsafe { self.leaves.write(leaf) };
        *slot = match solved {
            Leaf::LowRank(_) if self.leaf_is_far[leaf] => BlockLeaf::SolvedLowRank(solved),
            other => BlockLeaf::Dense(Held::Full(other)),
        };
        if let Some(panel_id) = self.panel_of_node[block] {
            self.compress_panel(panel_id)?;
        }
        Ok(())
    }

    fn finish_done(&self, at: usize) -> Result<(), RslabError> {
        if let Some(panel_id) = self.panel_of_node[at] {
            self.compress_panel(panel_id)?;
        }
        Ok(())
    }
}

fn merge_side_panels<T: Scalar>(
    tree: &ClusterTree,
    panels: Vec<PanelH2<T>>,
    bound: Bound,
) -> Result<MergedSide<T>, RslabError> {
    let total_far: usize = panels.iter().map(|p| p.far.len()).sum();
    let work = Work::of(total_far.max(1) as f64, APPLY_RATE.of::<T>());

    let (row_basis, row_transforms) = {
        let row_weights: Vec<Vec<Mat<T>>> = map(panels.len(), work, |i| {
            panels[i]
                .row_basis
                .compute_coupling_weights(tree, &panels[i].far, false)
        });
        let row_refs: Vec<&SubtreeBasis<T>> = panels.iter().map(|p| &p.row_basis).collect();
        merge_subtree_bases(tree.clone(), &row_refs, &row_weights, bound)?
    };
    let (col_basis, col_transforms) = {
        let col_weights: Vec<Vec<Mat<T>>> = map(panels.len(), work, |i| {
            panels[i]
                .col_basis
                .compute_coupling_weights(tree, &panels[i].far, true)
        });
        let col_refs: Vec<&SubtreeBasis<T>> = panels.iter().map(|p| &p.col_basis).collect();
        merge_subtree_bases(tree.clone(), &col_refs, &col_weights, bound)?
    };

    let mut tasks: Vec<(usize, usize, usize, usize, FarBlock<T>)> = Vec::with_capacity(total_far);
    for (p_idx, panel) in panels.into_iter().enumerate() {
        for (fb, orig_leaf) in panel.far.into_iter().zip(panel.far_orig_leaves) {
            let rl = panel.row_basis.local_of(fb.row).unwrap_or(0);
            let cl = panel.col_basis.local_of(fb.col).unwrap_or(0);
            tasks.push((orig_leaf, p_idx, rl, cl, fb));
        }
    }
    let merged_far: Vec<(usize, FarBlock<T>)> =
        map_owned(tasks, work, |(orig_leaf, p_idx, rl, cl, fb)| {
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
        let st = build_structural_tree(self)?;
        let plan = Plan::new(&st.nodes)?;
        let (panel_specs, _, _) = plan_panels(&st);

        let scalar_bytes = std::mem::size_of::<T>() as u64;
        let n = self.row_basis().tree().n();
        let active_threads = threads().max(1);

        let mut pivot_scalars = 0u64;
        let mut near_scalars = 0u64;
        let mut far_coupling_scalars = 0u64;
        for (leaf_idx, &(r_cl, c_cl)) in st.leaf_clusters.iter().enumerate() {
            let rc = self.row_basis().tree().clusters()[r_cl];
            let cc = self.row_basis().tree().clusters()[c_cl];
            if st.leaf_is_far[leaf_idx] {
                let kr = self.row_basis().rank(r_cl) as u64;
                let kc = self.col_basis().rank(c_cl) as u64;
                let max_c = (rc.len as u64) * (cc.len as u64);
                let est = if tol == 0.0 {
                    max_c
                } else {
                    (kr * kc).min(max_c)
                };
                far_coupling_scalars += est;
            } else if r_cl == c_cl {
                pivot_scalars += (rc.len as u64) * (cc.len as u64);
            } else {
                near_scalars += (rc.len as u64) * (cc.len as u64);
            }
        }

        let in_basis_scalars = (self.row_basis().stored() + self.col_basis().stored()) as u64;
        let factor_basis_scalars = 2 * in_basis_scalars;
        let factor_scalars =
            pivot_scalars + near_scalars + far_coupling_scalars + factor_basis_scalars;

        let mut panel_h1: Vec<u64> = panel_specs.iter().map(|p| p.h1_scalars as u64).collect();
        panel_h1.sort_unstable_by(|a, b| b.cmp(a));
        let concurrent_panels = active_threads.min(panel_h1.len());
        let active_panel_h1_scalars: u64 = panel_h1.iter().take(concurrent_panels).sum();

        let avg_rank = (self
            .row_basis()
            .max_rank()
            .max(self.col_basis().max_rank())
            .max(1)) as u64;
        let peak_sum_scalars = estimate_sum_peak(&plan, avg_rank);

        let merge_scratch_scalars = 2 * factor_basis_scalars + far_coupling_scalars;
        let elim_peak_scalars =
            factor_scalars + in_basis_scalars + active_panel_h1_scalars + peak_sum_scalars;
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
    /// Schur sums and upper (`U`) factor panels truncate at `tol` times the
    /// root-mean-square singular value scale of the diagonal leaves, matching
    /// [`HMatrix::lu`](super::HMatrix::lu). Unit-lower (`L`) factor panels
    /// truncate at `tol`, which keeps the factorization invariant under scalar
    /// rescaling of the matrix. A diagonal pivot whose magnitude is at most
    /// `floor` is raised to `floor` in its own direction.
    pub fn into_lu(self, tol: f64, floor: f64) -> Result<H2Lu<T>, RslabError> {
        validate_square(&self)?;
        let st = build_structural_tree(&self)?;
        let (panel_specs, panel_of_node, barriers) = plan_panels(&st);
        let parts = self.into_parts();
        let BuiltLeaves {
            row_basis: input_row_basis,
            col_basis: input_col_basis_opt,
            leaves,
            diag_sq,
        } = build_block_leaves(parts, &st)?;
        let input_col_basis = input_col_basis_opt.as_ref().unwrap_or(&input_row_basis);
        let tree = input_row_basis.tree().clone();
        let n = tree.n();
        let l_bound = Bound::Absolute(tol);
        let u_bound = Bound::Absolute(tol * (diag_sq / n.max(1) as f64).sqrt());

        let plan = Plan::new(&st.nodes)?;
        let (leaves, pivots, panels, raised) = {
            let store = H2Store {
                nodes: &st.nodes,
                tree: &tree,
                places: &st.places,
                leaf_clusters: &st.leaf_clusters,
                leaf_is_far: &st.leaf_is_far,
                input_row_basis: &input_row_basis,
                input_col_basis,
                panel_specs: &panel_specs,
                panel_of_node: &panel_of_node,
                panels: (0..panel_specs.len()).map(|_| OnceLock::new()).collect(),
                leaves: Ordered::new(leaves),
                l_bound,
                u_bound,
            };
            let (pivots, raised) = run_elimination(&plan, &store, &barriers, u_bound, floor)?;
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

        let (l_row_basis, l_col_basis, l_far) = merge_side_panels(&tree, l_panels, l_bound)?;
        let (u_row_basis, u_col_basis, u_far) = merge_side_panels(&tree, u_panels, u_bound)?;

        let n_orig = st.places.len();
        let mut orig_to_near: Vec<Option<usize>> = vec![None; n_orig];
        let mut orig_to_far: Vec<Option<usize>> = vec![None; n_orig];
        let mut near_places = Vec::new();
        let mut near_leaves = Vec::new();
        let mut final_pivots: Vec<Option<Lu<T>>> = Vec::with_capacity(n_orig);

        for (orig_idx, ((place, leaf), pivot_cell)) in
            st.places.into_iter().zip(leaves).zip(pivots).enumerate()
        {
            if let Some(lu) = pivot_cell.into_inner() {
                final_pivots.push(Some(lu));
                continue;
            }
            final_pivots.push(None);
            if let BlockLeaf::Dense(held) = leaf {
                orig_to_near[orig_idx] = Some(near_leaves.len());
                near_places.push(place);
                near_leaves.push(held);
            }
        }

        let mut far_couplings = Vec::with_capacity(l_far.len() + u_far.len());
        for (orig_idx, fb) in l_far.into_iter().chain(u_far) {
            orig_to_far[orig_idx] = Some(far_couplings.len());
            far_couplings.push(fb);
        }

        Ok(H2Lu::from_parts(
            tree.order().to_vec(),
            [l_row_basis, l_col_basis, u_row_basis, u_col_basis],
            st.nodes,
            final_pivots,
            (near_places, near_leaves),
            far_couplings,
            (&orig_to_near, &orig_to_far),
            raised,
        ))
    }

    /// Factors this square or symmetric [`H2Matrix`] natively into an [`H2Lu`]
    /// while keeping `self` intact; [`into_lu`](Self::into_lu) consumes `self`
    /// to avoid holding the input leaves beside the factors.
    pub fn lu(&self, tol: f64, floor: f64) -> Result<H2Lu<T>, RslabError> {
        self.clone().into_lu(tol, floor)
    }
}
