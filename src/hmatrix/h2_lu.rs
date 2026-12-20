//! Compressed H-LU preconditioners ([`H2Lu`]) whose lower (`L`) and upper
//! (`U`) off-diagonal low-rank blocks live on separate nested orthonormal
//! cluster bases with hybrid dense or factored couplings and optional
//! per-block lower-precision storage.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use crate::constants::{COUPLING_SCHEDULE_MIN_SCALARS, SWEEP_GROUP_COLS, SWEEP_GROUP_SCALARS};
use crate::dense::lu::Lu;
use crate::dense::mat::{gemm, MatMut, MatRef};
use crate::error::RslabError;
use crate::numeric::krylov::Preconditioner;
use crate::scalar::Scalar;
use rspool::{chunks_mut, Work};

use super::basis::{BasisBuf, ClusterBasis, H2Options, RawFar};
use super::coupling::{
    cluster_map, compress_far_blocks, coupling_apply_add, far_coupling_bytes, held_leaf_bytes,
    lookup_cluster, promote_mat, round_far_blocks, round_held_leaves, rounding_threshold,
    validate_tree_order, FarBlock,
};
use super::low_rank::LowRank;
use super::lu::{collect_leaves, for_each_off_diag_coupling, HLu};
use super::matrix::{apply_precond_block, Held, Kind, Leaf, Node, APPLY_RATE};
use super::product::{Place, Schedule};
use super::tree::ClusterTree;

#[derive(Clone)]
struct OffDiagBlock {
    near_indices: Vec<usize>,
    near_schedule: Option<Box<Schedule>>,
    near_stored: usize,
    far_rows: Vec<usize>,
    far_by_row: Vec<Vec<usize>>,
    far_stored: usize,
}

/// An H-LU factorization whose lower (`L`) and upper (`U`) off-diagonal
/// low-rank blocks are compressed onto separate nested orthonormal cluster
/// bases with hybrid dense or factored couplings and optional per-block
/// lower-precision storage.
///
/// Diagonal leaves keep their dense LU pivots and off-diagonal near-field
/// blocks stay dense. [`Preconditioner::apply`] and
/// [`Preconditioner::apply_block`] execute the forward and backward block
/// triangular sweeps with a single bottom-up forward transform and a single
/// top-down backward transform per cluster.
pub struct H2Lu<T: Scalar> {
    order: Vec<usize>,
    l_row_basis: ClusterBasis<T>,
    l_col_basis: ClusterBasis<T>,
    u_row_basis: ClusterBasis<T>,
    u_col_basis: ClusterBasis<T>,
    nodes: Vec<Node>,
    pivots: Vec<Option<Lu<T>>>,
    near_places: Vec<Place>,
    near_leaves: Vec<Held<T>>,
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
    /// Lower (`L`) and upper (`U`) far-field blocks receive separate row and
    /// column cluster bases so their ranks do not inflate each other.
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
        let mut near_leaves: Vec<Held<T>> = Vec::new();
        let mut raw_l: Vec<RawFar<T>> = Vec::new();
        let mut raw_u: Vec<RawFar<T>> = Vec::new();
        let mut orig_to_near: Vec<Option<usize>> = vec![None; n_orig_leaves];
        let mut orig_to_l_far: Vec<Option<usize>> = vec![None; n_orig_leaves];
        let mut orig_to_u_far: Vec<Option<usize>> = vec![None; n_orig_leaves];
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
                    near_leaves.push(Held::Full(Leaf::Dense(entries)));
                    orig_to_near[orig_idx] = Some(near_idx);
                }
                Leaf::LowRank(lr) => {
                    let r = lookup_cluster(&cmap, place.row, lr.rows())?;
                    let c = lookup_cluster(&cmap, place.col, lr.cols())?;
                    let item = RawFar {
                        row: r,
                        col: c,
                        block: lr,
                        low_precision: false,
                    };
                    if place.row > place.col {
                        orig_to_l_far[orig_idx] = Some(raw_l.len());
                        raw_l.push(item);
                    } else {
                        orig_to_u_far[orig_idx] = Some(raw_u.len());
                        raw_u.push(item);
                    }
                }
            }
        }

        let comp_l = compress_far_blocks(tree, tree, false, raw_l, opts)?;
        let comp_u = compress_far_blocks(tree, tree, false, raw_u, opts)?;
        let l_row_basis = comp_l.row_basis;
        let l_col_basis = comp_l.col_basis.unwrap_or_else(|| l_row_basis.clone());
        let u_row_basis = comp_u.row_basis;
        let u_col_basis = comp_u.col_basis.unwrap_or_else(|| u_row_basis.clone());

        let l_far_count = comp_l.far.len();
        let mut far_couplings = comp_l.far;
        far_couplings.extend(comp_u.far);

        let mut orig_to_far: Vec<Option<usize>> = vec![None; n_orig_leaves];
        for i in 0..n_orig_leaves {
            if let Some(idx) = orig_to_l_far[i] {
                orig_to_far[i] = Some(idx);
            } else if let Some(idx) = orig_to_u_far[i] {
                orig_to_far[i] = Some(l_far_count + idx);
            }
        }

        Ok(H2Lu::from_parts(
            self.order,
            [l_row_basis, l_col_basis, u_row_basis, u_col_basis],
            self.nodes,
            pivots,
            (near_places, near_leaves),
            far_couplings,
            (&orig_to_near, &orig_to_far),
            self.raised,
        ))
    }
}

pub(super) fn h2_lu_apply_bytes<T: Scalar>(n: usize, peak_ranks: usize, s: usize) -> usize {
    if s == 0 {
        return 0;
    }
    let group_factor = if s > SWEEP_GROUP_COLS { 2 } else { 1 };
    (n + group_factor * peak_ranks) * s * std::mem::size_of::<T>()
}

struct SweepWork<'a, T> {
    x_hat: BasisBuf<'a, T>,
    y_hat: BasisBuf<'a, T>,
    scratch: (Vec<T>, Vec<T>),
}

impl<T: Scalar> H2Lu<T> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_parts(
        order: Vec<usize>,
        bases: [ClusterBasis<T>; 4],
        mut nodes: Vec<Node>,
        pivots: Vec<Option<Lu<T>>>,
        (near_places, near_leaves): (Vec<Place>, Vec<Held<T>>),
        far_couplings: Vec<FarBlock<T>>,
        (orig_to_near, orig_to_far): (&[Option<usize>], &[Option<usize>]),
        raised: usize,
    ) -> Self {
        let [l_row_basis, l_col_basis, u_row_basis, u_col_basis] = bases;
        let mut off_diag: Vec<Option<OffDiagBlock>> = (0..nodes.len()).map(|_| None).collect();
        let mut leaf_subset = Vec::new();
        for_each_off_diag_coupling(&nodes, |coupling_node, origin| {
            leaf_subset.clear();
            collect_leaves(&nodes, coupling_node, &mut leaf_subset);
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
                    nodes[coupling_node].rows,
                    origin,
                    &near_places,
                    &near_leaves,
                    &near_indices,
                );
                (sched.slabs_len() > 1).then(|| Box::new(sched))
            } else {
                None
            };
            let mut pairs: Vec<(usize, Vec<usize>)> = far_map.into_iter().collect();
            pairs.sort_unstable_by_key(|(row_cluster, _)| *row_cluster);
            let mut far_rows = Vec::with_capacity(pairs.len());
            let mut far_by_row = Vec::with_capacity(pairs.len());
            for (row_cluster, mut ids) in pairs {
                ids.sort_unstable();
                far_rows.push(row_cluster);
                far_by_row.push(ids);
            }
            off_diag[coupling_node] = Some(OffDiagBlock {
                near_indices,
                near_schedule,
                near_stored,
                far_rows,
                far_by_row,
                far_stored,
            });
        });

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

        H2Lu {
            order,
            l_row_basis,
            l_col_basis,
            u_row_basis,
            u_col_basis,
            nodes,
            pivots,
            near_places,
            near_leaves,
            far_couplings,
            off_diag,
            raised,
        }
    }

    /// The nested row cluster basis of the lower factor `L`.
    pub fn l_row_basis(&self) -> &ClusterBasis<T> {
        &self.l_row_basis
    }

    /// The nested column cluster basis of the lower factor `L`.
    pub fn l_col_basis(&self) -> &ClusterBasis<T> {
        &self.l_col_basis
    }

    /// The nested row cluster basis of the upper factor `U`.
    pub fn u_row_basis(&self) -> &ClusterBasis<T> {
        &self.u_row_basis
    }

    /// The nested column cluster basis of the upper factor `U`.
    pub fn u_col_basis(&self) -> &ClusterBasis<T> {
        &self.u_col_basis
    }

    /// Number of diagonal pivots raised to the floor during factorization.
    pub fn raised(&self) -> usize {
        self.raised
    }

    /// Largest basis rank across all `L` and `U` row and column cluster bases.
    pub fn max_rank(&self) -> usize {
        self.l_row_basis
            .max_rank()
            .max(self.l_col_basis.max_rank())
            .max(self.u_row_basis.max_rank())
            .max(self.u_col_basis.max_rank())
    }

    /// Number of far-field couplings stored dense.
    pub fn dense_coupling_count(&self) -> usize {
        self.far_couplings
            .iter()
            .filter(|b| !b.coupling.factored())
            .count()
    }

    /// Number of far-field couplings stored factored.
    pub fn factored_coupling_count(&self) -> usize {
        self.far_couplings
            .iter()
            .filter(|b| b.coupling.factored())
            .count()
    }

    /// Scalars stored in all bases, transfers, couplings, near-field dense
    /// leaves, and diagonal dense LU pivots.
    pub fn stored(&self) -> usize {
        let basis = self.l_row_basis.stored()
            + self.l_col_basis.stored()
            + self.u_row_basis.stored()
            + self.u_col_basis.stored();
        let near: usize = self.near_leaves.iter().map(Held::stored).sum();
        let far: usize = self.far_couplings.iter().map(|b| b.coupling.stored()).sum();
        let pivots: usize = self.pivots.iter().flatten().map(|lu| lu.n() * lu.n()).sum();
        basis + near + far + pivots
    }

    /// Bytes occupied by all `L` and `U` leaf bases and transfer matrices.
    pub fn basis_bytes(&self) -> usize {
        self.l_row_basis.bytes()
            + self.l_col_basis.bytes()
            + self.u_row_basis.bytes()
            + self.u_col_basis.bytes()
    }

    /// Bytes occupied by all off-diagonal near-field dense leaves, counting
    /// each leaf in its stored precision.
    pub fn near_bytes(&self) -> usize {
        held_leaf_bytes(&self.near_leaves)
    }

    /// Bytes occupied by all hybrid far-field couplings, counting each
    /// coupling in its stored precision.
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

    /// Bytes that [`Preconditioner::apply_block`] allocates transiently for
    /// `s` right-hand sides beside the factorization.
    pub fn apply_bytes(&self, s: usize) -> usize {
        let l_ranks = self.l_row_basis.total_rank() + self.l_col_basis.total_rank();
        let u_ranks = self.u_row_basis.total_rank() + self.u_col_basis.total_rank();
        h2_lu_apply_bytes::<T>(self.order.len(), l_ranks.max(u_ranks), s)
    }

    /// Rounds weak off-diagonal near-field leaves and far-field couplings to
    /// `T::Low` while keeping diagonal pivots and cluster bases in `T`.
    pub fn rounded(mut self, tol: f64) -> Self {
        let Some(threshold) = rounding_threshold(&self.near_leaves, &self.far_couplings, tol)
        else {
            return self;
        };
        self.near_leaves = round_held_leaves(self.near_leaves, threshold);
        self.far_couplings = round_far_blocks(self.far_couplings, threshold);
        self
    }

    /// Demotes the entire compressed factorization (bases, couplings,
    /// near-field leaves, and diagonal pivots) to `T::Low`, suitable for
    /// [`MixedPrecision`](crate::MixedPrecision).
    pub fn demoted(&self) -> H2Lu<T::Low> {
        let pivots = self
            .pivots
            .iter()
            .map(|p| p.as_ref().map(Lu::demoted))
            .collect();
        let near_leaves = self
            .near_leaves
            .iter()
            .map(|h| Held::Full(h.low()))
            .collect();
        let far_couplings = self.far_couplings.iter().map(FarBlock::demoted).collect();
        H2Lu {
            order: self.order.clone(),
            l_row_basis: self.l_row_basis.demoted(),
            l_col_basis: self.l_col_basis.demoted(),
            u_row_basis: self.u_row_basis.demoted(),
            u_col_basis: self.u_col_basis.demoted(),
            nodes: self.nodes.clone(),
            pivots,
            near_places: self.near_places.clone(),
            near_leaves,
            far_couplings,
            off_diag: self.off_diag.clone(),
            raised: self.raised,
        }
    }

    fn sweep_bases(&self, forward: bool) -> (&ClusterBasis<T>, &ClusterBasis<T>) {
        if forward {
            (&self.l_row_basis, &self.l_col_basis)
        } else {
            (&self.u_row_basis, &self.u_col_basis)
        }
    }

    fn apply_off_diag(
        &self,
        coupling_node: usize,
        origin: (usize, usize),
        parallel: bool,
        src_x: MatRef<'_, T>,
        mut dst_x: MatMut<'_, T>,
        work: &mut SweepWork<'_, T>,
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
                    self.apply_near_serial(
                        &off.near_indices,
                        origin,
                        src_x,
                        dst_x.rb_mut(),
                        &mut work.scratch.0,
                    );
                }
            } else {
                self.apply_near_serial(
                    &off.near_indices,
                    origin,
                    src_x,
                    dst_x.rb_mut(),
                    &mut work.scratch.0,
                );
            }
        }

        if off.far_rows.is_empty() {
            return;
        }
        let use_parallel_far = parallel
            && off.far_rows.len() > 1
            && off.far_stored.saturating_mul(cols) >= COUPLING_SCHEDULE_MIN_SCALARS;
        if !use_parallel_far {
            for (&row_cluster, ids) in off.far_rows.iter().zip(&off.far_by_row) {
                let mut dst = work.y_hat.slot_mut(row_cluster);
                if dst.rows() == 0 {
                    continue;
                }
                for &far_idx in ids {
                    let block = &self.far_couplings[far_idx];
                    coupling_apply_add(
                        &block.coupling,
                        false,
                        minus_one,
                        work.x_hat.slot(block.col),
                        dst.rb_mut(),
                        &mut work.scratch,
                    );
                }
            }
            return;
        }

        let x_hat = &work.x_hat;
        let mut y_slots = work.y_hat.split_sorted_clusters(&off.far_rows);
        let mut targets: Vec<(&[usize], MatMut<'_, T>)> = off
            .far_by_row
            .iter()
            .map(Vec::as_slice)
            .zip(y_slots.drain(..))
            .collect();
        let flops = (off.far_stored * cols) as f64;
        let dispatch = Work::of(flops, APPLY_RATE.of::<T>());
        chunks_mut(&mut targets, 1, dispatch, |_, part| {
            let mut local_scratch = (Vec::new(), Vec::new());
            for (ids, dst) in part {
                if dst.rows() == 0 {
                    continue;
                }
                for &far_idx in *ids {
                    let block = &self.far_couplings[far_idx];
                    coupling_apply_add(
                        &block.coupling,
                        false,
                        minus_one,
                        x_hat.slot(block.col),
                        dst.rb_mut(),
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
        wide: &mut Vec<T>,
    ) {
        let cols = src_x.cols();
        let minus_one = -T::one();
        for &near_idx in indices {
            let place = self.near_places[near_idx];
            let held = &self.near_leaves[near_idx];
            let r_off = place.row - row_origin;
            let c_off = place.col - col_origin;
            let x_sub = src_x.sub(c_off, held.cols(), 0, cols);
            let y_sub = dst_x.rb_mut().sub(r_off, held.rows(), 0, cols);
            match held {
                Held::Full(leaf) => leaf.apply_add(false, minus_one, x_sub, y_sub),
                Held::Low(Leaf::Dense(entries)) => {
                    let mat = promote_mat(entries.as_ref(), wide);
                    gemm(y_sub, true, mat, x_sub, minus_one);
                }
                Held::Low(Leaf::LowRank(block)) => {
                    LowRank::promoted(block).apply_add_to(false, minus_one, x_sub, y_sub);
                }
            }
        }
    }

    fn transfer_cluster(
        basis: &ClusterBasis<T>,
        cluster: usize,
        c0: usize,
        c1: usize,
        buf: &mut BasisBuf<'_, T>,
        forward_up: bool,
    ) {
        if basis.rank(cluster) == 0 || buf.cols() == 0 {
            return;
        }
        let (mut parent, mut child0, mut child1) = buf.split_parent_children(cluster, c0, c1);
        if forward_up {
            basis.forward_transfer_into(cluster, child0.rb(), child1.rb(), parent.rb_mut());
        } else {
            basis.backward_transfer_add(cluster, parent.rb(), child0.rb_mut(), child1.rb_mut());
        }
    }

    fn collect_subtree_clusters(&self, cluster: usize, out: &mut Vec<usize>) {
        out.push(cluster);
        if let Some((c0, c1)) = self.l_row_basis.tree().clusters()[cluster].children {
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
        work: &mut SweepWork<'_, T>,
    ) -> Result<(), RslabError> {
        let (row_basis, col_basis) = self.sweep_bases(forward);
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

        let mut work_items: Vec<(MatMut<'_, T>, SweepWork<'_, T>)> = groups
            .into_iter()
            .zip(&col_ranges)
            .map(|(x_part, &(start, width))| {
                let gx = BasisBuf::zeros_for_subtree(col_basis, cluster, &subtree, width);
                let mut gy = BasisBuf::zeros_for_subtree(row_basis, cluster, &subtree, width);
                for &c in &subtree {
                    let kr = row_basis.rank(c);
                    if kr > 0 {
                        let src = work.y_hat.slot_slice(c);
                        let dst = gy.slot_slice_mut(c);
                        dst.copy_from_slice(&src[start * kr..(start + width) * kr]);
                    }
                }
                (
                    x_part,
                    SweepWork {
                        x_hat: gx,
                        y_hat: gy,
                        scratch: (Vec::new(), Vec::new()),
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
                let kc = col_basis.rank(c);
                if kc > 0 {
                    let src = gw.x_hat.slot_slice(c);
                    let dst = work.x_hat.slot_slice_mut(c);
                    dst[start * kc..(start + width) * kc].copy_from_slice(src);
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
        work: &mut SweepWork<'_, T>,
    ) -> Result<(), RslabError> {
        let small = self.nodes[at].stored <= SWEEP_GROUP_SCALARS;
        if grouped && small && x.cols() > SWEEP_GROUP_COLS {
            return self.sweep_side_by_side(at, cluster, forward, x, work);
        }
        let (row_basis, col_basis) = self.sweep_bases(forward);
        let info = row_basis.tree().clusters()[cluster];
        match (self.nodes[at].kind, info.children) {
            (Kind::Leaf(leaf), None) => {
                row_basis.backward_leaf_add(cluster, work.y_hat.slot(cluster), x.rb_mut());
                let lu = self.pivots[leaf].as_ref().ok_or_else(|| {
                    RslabError::InvalidInput("a solve with a leaf that is not factored".to_string())
                })?;
                if forward {
                    lu.forward(x.rb_mut());
                } else {
                    lu.backward(x.rb_mut());
                }
                col_basis.forward_leaf_into(cluster, x.rb(), work.x_hat.slot_mut(cluster));
                Ok(())
            }
            (Kind::Split(kids), Some((c0, c1))) => {
                Self::transfer_cluster(row_basis, cluster, c0, c1, &mut work.y_hat, false);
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
                Self::transfer_cluster(col_basis, cluster, c0, c1, &mut work.x_hat, true);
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
        apply_precond_block(&self.order, r, z, s, n, |x| {
            let mut l_work = SweepWork {
                x_hat: BasisBuf::zeros(&self.l_col_basis, s),
                y_hat: BasisBuf::zeros(&self.l_row_basis, s),
                scratch: (Vec::new(), Vec::new()),
            };
            self.sweep_node(0, 0, true, true, x.as_mut(), &mut l_work)?;
            let mut u_work = SweepWork {
                x_hat: BasisBuf::zeros(&self.u_col_basis, s),
                y_hat: BasisBuf::zeros(&self.u_row_basis, s),
                scratch: l_work.scratch,
            };
            drop(l_work.x_hat);
            drop(l_work.y_hat);
            self.sweep_node(0, 0, false, true, x.as_mut(), &mut u_work)
        })
    }
}
