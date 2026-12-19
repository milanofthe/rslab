//! H2 matrices and compressed H-LU preconditioners with nested orthonormal
//! cluster bases, hybrid dense or factored couplings, and per-block mixed
//! precision.
//!
//! Each far-field block `(t, s)` is represented as `U_t S_{t,s} V_s^T` over
//! nested orthonormal cluster bases `U` and `V` (`U_t^H U_t = I`,
//! `V_s^H V_s = I`), matching [`LowRank`] (`U V^T`) and complex-symmetric
//! storage (`A = A^T`, where one shared [`ClusterBasis`] serves both rows and
//! columns). Each coupling `S_{t,s}` is stored dense (`k_t x k_s`) or factored
//! (`A B^T`, `(k_t + k_s) * r`), whichever holds fewer scalars, and in either
//! full precision `T` or lower precision `T::Low`. Near-field blocks remain
//! dense leaves (`Held<T>`), preserving mixed-precision rounding across
//! conversion from [`HMatrix`].

use std::any::TypeId;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

static NEXT_H2_INDEX_ID: AtomicU64 = AtomicU64::new(1);

use crate::constants::{
    COUPLING_SCHEDULE_MIN_SCALARS, SINGLE_MARGIN, SWEEP_GROUP_COLS, SWEEP_GROUP_SCALARS,
};
use crate::dense::lu::Lu;
use crate::dense::mat::{gemm, norm, Mat, MatMut, MatRef};
use crate::error::RslabError;
use crate::numeric::krylov::{LinearOperator, Preconditioner};
use crate::ordering::inverse;
use crate::parallel::gather_columns;
use crate::scalar::Scalar;
use rspool::{chunks_mut, map, map_owned, Work};

use super::access::{band_map, held_entry};
use super::basis::{BasisBuf, ClusterBasis, H2Options, RawFar};
use super::low_rank::LowRank;
use super::lu::{collect_leaves, HLu};
use super::matrix::{
    apply_precond_block, between, fill_blocks, shape, BlockSource, Clusters, HMatrix, Held, Kind,
    Leaf, Node, APPLY_RATE, COPY_RATE,
};
use super::product::{Place, Schedule};
use super::tree::ClusterTree;

fn push_promoted<T: Scalar>(src: MatRef<'_, T::Low>, wide: &mut Vec<T>) {
    wide.extend(
        (0..src.cols()).flat_map(|c| (0..src.rows()).map(move |r| T::promote(src.get(r, c)))),
    );
}

fn promote_mat<'a, T: Scalar>(src: MatRef<'_, T::Low>, wide: &'a mut Vec<T>) -> MatRef<'a, T> {
    wide.clear();
    push_promoted(src, wide);
    MatRef::from_col_major(wide, src.rows(), src.cols())
}

fn apply_factored_pair<T: Scalar>(
    left: MatRef<'_, T>,
    right: MatRef<'_, T>,
    alpha: T,
    x: MatRef<'_, T>,
    y: MatMut<'_, T>,
    inner_scratch: &mut Vec<T>,
) {
    let rank = left.cols();
    if rank == 0 {
        return;
    }
    let cols = x.cols();
    let need = rank * cols;
    inner_scratch.clear();
    inner_scratch.resize(need, T::zero());
    let mut inner = MatMut::from_col_major(&mut inner_scratch[..need], rank, cols);
    gemm(inner.rb_mut(), false, right.t(), x, T::one());
    gemm(y, true, left, inner.rb(), alpha);
}

#[derive(Clone, Debug)]
pub(super) enum Coupling<T> {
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

    fn frobenius(&self) -> f64 {
        match self {
            Coupling::Dense(s) => norm(s.col_major()),
            Coupling::Factored(lr) => lr.frobenius(),
        }
    }

    fn apply_add(
        &self,
        transposed: bool,
        alpha: T,
        x: MatRef<'_, T>,
        y: MatMut<'_, T>,
        inner_scratch: &mut Vec<T>,
    ) {
        if x.rows() == 0 || x.cols() == 0 || y.rows() == 0 {
            return;
        }
        match self {
            Coupling::Dense(s) if transposed => gemm(y, true, s.as_ref().t(), x, alpha),
            Coupling::Dense(s) => gemm(y, true, s.as_ref(), x, alpha),
            Coupling::Factored(lr) => {
                let (u, v) = lr.factors();
                let (left, right) = if transposed { (v, u) } else { (u, v) };
                apply_factored_pair(left, right, alpha, x, y, inner_scratch);
            }
        }
    }

    fn to_dense(&self) -> Mat<T> {
        match self {
            Coupling::Dense(s) => s.clone(),
            Coupling::Factored(lr) => {
                let (u, v) = lr.factors();
                let mut out = Mat::zeros(lr.rows(), lr.cols());
                if lr.rank() > 0 {
                    gemm(out.as_mut(), false, u, v.t(), T::one());
                }
                out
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
pub(super) enum HeldCoupling<T: Scalar> {
    Full(Coupling<T>),
    Low(Coupling<T::Low>),
}

fn dot_unconjugated<T: Scalar>(a: &[T], b: &[T]) -> T {
    a.iter().zip(b).fold(T::zero(), |sum, (&x, &y)| sum + x * y)
}

fn coupling_vec_product<S: Scalar, T: Scalar>(
    coupling: &Coupling<S>,
    vec: &[T],
    out: &mut [T],
    from_left: bool,
    wide: impl Fn(S) -> T,
) {
    out.fill(T::zero());
    match coupling {
        Coupling::Dense(s) => {
            if from_left {
                for (j, slot) in out.iter_mut().take(s.cols()).enumerate() {
                    let col = s.col(j);
                    let mut acc = T::zero();
                    for (&u_i, &entry) in vec.iter().zip(col) {
                        acc = acc + u_i * wide(entry);
                    }
                    *slot = acc;
                }
            } else {
                for (j, &v_j) in vec.iter().take(s.cols()).enumerate() {
                    let col = s.col(j);
                    for (slot, &entry) in out.iter_mut().zip(col) {
                        *slot = *slot + wide(entry) * v_j;
                    }
                }
            }
        }
        Coupling::Factored(lr) => {
            let (a, b) = lr.factors();
            let (src_f, dst_f) = if from_left { (a, b) } else { (b, a) };
            for r in 0..lr.rank() {
                let mut coeff = T::zero();
                for (i, &x_i) in vec.iter().enumerate() {
                    coeff = coeff + x_i * wide(src_f.get(i, r));
                }
                for (j, slot) in out.iter_mut().enumerate() {
                    *slot = *slot + coeff * wide(dst_f.get(j, r));
                }
            }
        }
    }
}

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
        // patterns, alignment <= 8) and `words` was populated by `write_mut::<T>`.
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

impl<T: Scalar> HeldCoupling<T> {
    fn from_projected(u_hat: Mat<T>, v_hat: Mat<T>, low_precision: bool) -> Self {
        let coupling = Coupling::from_projected(u_hat, v_hat);
        if low_precision && std::mem::size_of::<T::Low>() < std::mem::size_of::<T>() {
            HeldCoupling::Low(coupling.demoted())
        } else {
            HeldCoupling::Full(coupling)
        }
    }

    fn stored(&self) -> usize {
        match self {
            HeldCoupling::Full(c) => c.stored(),
            HeldCoupling::Low(c) => c.stored(),
        }
    }

    fn bytes(&self) -> usize {
        match self {
            HeldCoupling::Full(c) => c.stored() * std::mem::size_of::<T>(),
            HeldCoupling::Low(c) => c.stored() * std::mem::size_of::<T::Low>(),
        }
    }

    fn is_dense(&self) -> bool {
        match self {
            HeldCoupling::Full(c) => c.is_dense(),
            HeldCoupling::Low(c) => c.is_dense(),
        }
    }

    fn frobenius(&self) -> f64 {
        match self {
            HeldCoupling::Full(c) => c.frobenius(),
            HeldCoupling::Low(c) => c.frobenius(),
        }
    }

    fn mul_vec(&self, vec: &[T], out: &mut [T], from_left: bool) {
        match self {
            HeldCoupling::Full(c) => coupling_vec_product(c, vec, out, from_left, |x| x),
            HeldCoupling::Low(c) => coupling_vec_product(c, vec, out, from_left, T::promote),
        }
    }

    pub(super) fn to_dense(&self) -> Mat<T> {
        match self {
            HeldCoupling::Full(c) => c.to_dense(),
            HeldCoupling::Low(c) => {
                let low = c.to_dense();
                Mat::from_fn(low.rows(), low.cols(), |i, j| T::promote(low[(i, j)]))
            }
        }
    }

    fn demoted(&self) -> HeldCoupling<T::Low> {
        match self {
            HeldCoupling::Full(c) => HeldCoupling::Full(c.demoted()),
            HeldCoupling::Low(c) => HeldCoupling::Full(c.clone()),
        }
    }

    fn round_low(self) -> Self {
        match self {
            HeldCoupling::Full(c) => HeldCoupling::Low(c.demoted()),
            low @ HeldCoupling::Low(_) => low,
        }
    }

    fn apply_add(
        &self,
        transposed: bool,
        alpha: T,
        x: MatRef<'_, T>,
        y: MatMut<'_, T>,
        (wide, inner_scratch): &mut (Vec<T>, Vec<T>),
    ) {
        if x.rows() == 0 || x.cols() == 0 || y.rows() == 0 {
            return;
        }
        match self {
            HeldCoupling::Full(c) => c.apply_add(transposed, alpha, x, y, inner_scratch),
            HeldCoupling::Low(Coupling::Dense(s)) => {
                let mat = promote_mat(s.as_ref(), wide);
                if transposed {
                    gemm(y, true, mat.t(), x, alpha);
                } else {
                    gemm(y, true, mat, x, alpha);
                }
            }
            HeldCoupling::Low(Coupling::Factored(lr)) => {
                let (u, v) = lr.factors();
                let (left, right) = if transposed { (v, u) } else { (u, v) };
                let left_len = left.rows() * left.cols();
                wide.clear();
                wide.reserve(left_len + right.rows() * right.cols());
                push_promoted(left, wide);
                push_promoted(right, wide);
                let (left_buf, right_buf) = wide.split_at(left_len);
                let left_w = MatRef::from_col_major(left_buf, left.rows(), left.cols());
                let right_w = MatRef::from_col_major(right_buf, right.rows(), right.cols());
                apply_factored_pair(left_w, right_w, alpha, x, y, inner_scratch);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct FarBlock<T: Scalar> {
    pub(super) row: usize,
    pub(super) col: usize,
    pub(super) coupling: HeldCoupling<T>,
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

fn held_leaf_bytes<T: Scalar>(leaves: &[Held<T>]) -> usize {
    leaves.iter().map(Held::bytes).sum()
}

fn far_coupling_bytes<T: Scalar>(far: &[FarBlock<T>]) -> usize {
    far.iter().map(|b| b.coupling.bytes()).sum()
}

fn map_by_copy_work<T: Scalar, X: Send>(
    items: Vec<X>,
    stored: impl Fn(&X) -> usize,
    f: impl Fn(X) -> X + Sync,
) -> Vec<X> {
    let entries = Work::of(
        items.iter().map(stored).sum::<usize>() as f64,
        COPY_RATE.of::<T>(),
    );
    map_owned(items, entries, f)
}

fn round_held_leaves<T: Scalar>(leaves: Vec<Held<T>>, threshold: f64) -> Vec<Held<T>> {
    map_by_copy_work::<T, _>(leaves, Held::stored, |held| match held {
        Held::Full(leaf) if leaf.frobenius() <= threshold => Held::Low(leaf.demoted()),
        held => held,
    })
}

fn round_far_blocks<T: Scalar>(far: Vec<FarBlock<T>>, threshold: f64) -> Vec<FarBlock<T>> {
    map_by_copy_work::<T, _>(
        far,
        |b| b.coupling.stored(),
        |mut block| {
            if block.coupling.frobenius() <= threshold {
                block.coupling = block.coupling.round_low();
            }
            block
        },
    )
}

fn group_by_cluster(
    cluster_count: usize,
    pairs: impl Iterator<Item = (usize, usize)>,
    mirrored: bool,
) -> Vec<Vec<(usize, bool)>> {
    let mut by_cluster: Vec<Vec<(usize, bool)>> = (0..cluster_count).map(|_| Vec::new()).collect();
    for (idx, (row, col)) in pairs.enumerate() {
        by_cluster[row].push((idx, false));
        if mirrored && row != col {
            by_cluster[col].push((idx, true));
        }
    }
    by_cluster
}

fn rounding_threshold<T: Scalar>(
    near_leaves: &[Held<T>],
    far: &[FarBlock<T>],
    tol: f64,
) -> Option<f64> {
    if std::mem::size_of::<T::Low>() == std::mem::size_of::<T>() {
        return None;
    }
    let total = near_leaves.len() + far.len();
    if total == 0 {
        return None;
    }
    let near_work = Work::of(
        near_leaves.iter().map(Held::stored).sum::<usize>() as f64,
        COPY_RATE.of::<T>(),
    );
    let near_sq: f64 = map(near_leaves.len(), near_work, |i| {
        let n = near_leaves[i].frobenius();
        n * n
    })
    .into_iter()
    .sum();
    let far_work = Work::of(
        far.iter().map(|b| b.coupling.stored()).sum::<usize>() as f64,
        COPY_RATE.of::<T>(),
    );
    let far_sq: f64 = map(far.len(), far_work, |i| {
        let n = far[i].coupling.frobenius();
        n * n
    })
    .into_iter()
    .sum();
    let rms = ((near_sq + far_sq) / total as f64).sqrt();
    let rounding = SINGLE_MARGIN * <T::Low as Scalar>::EPSILON / 2.0;
    Some(tol * rms / rounding)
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
    raw: Vec<RawFar<T>>,
    opts: &H2Options,
) -> Result<CompressedFar<T>, RslabError> {
    let total_scalars: usize = raw
        .iter()
        .map(|b| b.block.rank() * (b.block.rows() + b.block.cols()))
        .sum();
    let sample_work = Work::of(total_scalars as f64, APPLY_RATE.of::<T>());

    let (row_basis, col_basis) = if mirrored {
        let by_cluster = group_by_cluster(
            row_tree.clusters().len(),
            raw.iter().map(|b| (b.row, b.col)),
            true,
        );
        let basis = ClusterBasis::build_from_blocks(row_tree.clone(), &raw, &by_cluster, opts)?;
        (basis, None)
    } else {
        let by_row = group_by_cluster(
            row_tree.clusters().len(),
            raw.iter().map(|b| (b.row, b.col)),
            false,
        );
        let mut by_col: Vec<Vec<(usize, bool)>> =
            (0..col_tree.clusters().len()).map(|_| Vec::new()).collect();
        for (idx, item) in raw.iter().enumerate() {
            by_col[item.col].push((idx, true));
        }
        let row_basis = ClusterBasis::build_from_blocks(row_tree.clone(), &raw, &by_row, opts)?;
        let col_basis = ClusterBasis::build_from_blocks(col_tree.clone(), &raw, &by_col, opts)?;
        (row_basis, Some(col_basis))
    };

    let col_ref = col_basis.as_ref().unwrap_or(&row_basis);
    let far: Vec<FarBlock<T>> = map_owned(raw, sample_work, |item| {
        let (u, v) = item.block.factors();
        let u_hat = row_basis.project(item.row, u);
        let v_hat = col_ref.project(item.col, v);
        drop(item.block);
        FarBlock {
            row: item.row,
            col: item.col,
            coupling: HeldCoupling::from_projected(u_hat, v_hat, item.low_precision),
        }
    });

    Ok(CompressedFar {
        row_basis,
        col_basis,
        far,
    })
}

#[derive(Clone, Copy, Debug)]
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
                            far.coupling.mul_vec(&v[..kv], out, false);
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
                            far.coupling.mul_vec(&u[..ku], out, true);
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
                        block.coupling.apply_add(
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
            raised: self.raised,
        })
    }
}

struct SweepWork<'a, T> {
    x_hat: BasisBuf<'a, T>,
    y_hat: BasisBuf<'a, T>,
    scratch: (Vec<T>, Vec<T>),
}

impl<T: Scalar> H2Lu<T> {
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
                    block.coupling.apply_add(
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
                    block.coupling.apply_add(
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
