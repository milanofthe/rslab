//! Hybrid dense or factored H2 couplings with per-block precision and shared
//! compression, rounding, and lookup helpers for [`H2Matrix`](super::H2Matrix)
//! and [`H2Lu`](super::H2Lu).

use std::collections::HashMap;

use crate::constants::SINGLE_MARGIN;
use crate::dense::mat::{gemm, norm, Mat, MatMut, MatRef};
use crate::error::RslabError;
use crate::scalar::Scalar;
use rspool::{map, map_owned, Work};

use super::basis::{ClusterBasis, H2Options, RawFar};
use super::low_rank::LowRank;
use super::matrix::{Held, APPLY_RATE, COPY_RATE};
use super::tree::ClusterTree;

fn push_promoted<T: Scalar>(src: MatRef<'_, T::Low>, wide: &mut Vec<T>) {
    wide.extend(
        (0..src.cols()).flat_map(|c| (0..src.rows()).map(move |r| T::promote(src.get(r, c)))),
    );
}

pub(super) fn promote_mat<'a, T: Scalar>(
    src: MatRef<'_, T::Low>,
    wide: &'a mut Vec<T>,
) -> MatRef<'a, T> {
    wide.clear();
    push_promoted(src, wide);
    MatRef::from_col_major(wide, src.rows(), src.cols())
}

fn promote_pair<'a, T: Scalar>(
    left: MatRef<'_, T::Low>,
    right: MatRef<'_, T::Low>,
    wide: &'a mut Vec<T>,
) -> (MatRef<'a, T>, MatRef<'a, T>) {
    let left_len = left.rows() * left.cols();
    wide.clear();
    wide.reserve(left_len + right.rows() * right.cols());
    push_promoted(left, wide);
    push_promoted(right, wide);
    let (left_buf, right_buf) = wide.split_at(left_len);
    (
        MatRef::from_col_major(left_buf, left.rows(), left.cols()),
        MatRef::from_col_major(right_buf, right.rows(), right.cols()),
    )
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

fn eval_dense_coupling_subblock<T: Scalar>(
    u_sub: MatRef<'_, T>,
    s: MatRef<'_, T>,
    v_sub: MatRef<'_, T>,
    out: MatMut<'_, T>,
) {
    let (nr, kt) = (u_sub.rows(), u_sub.cols());
    let (nc, ks) = (v_sub.rows(), v_sub.cols());
    if nr.saturating_mul(ks).saturating_mul(kt + nc)
        <= nc.saturating_mul(kt).saturating_mul(ks + nr)
    {
        let mut tmp = Mat::zeros(nr, ks);
        gemm(tmp.as_mut(), false, u_sub, s, T::one());
        gemm(out, false, tmp.as_ref(), v_sub.t(), T::one());
    } else {
        let mut tmp = Mat::zeros(nc, kt);
        gemm(tmp.as_mut(), false, v_sub, s.t(), T::one());
        gemm(out, false, u_sub, tmp.as_ref().t(), T::one());
    }
}

fn eval_factored_coupling_subblock<T: Scalar>(
    u_sub: MatRef<'_, T>,
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    v_sub: MatRef<'_, T>,
    out: MatMut<'_, T>,
) {
    let rank = a.cols();
    if rank == 0 {
        return;
    }
    let mut ua = Mat::zeros(u_sub.rows(), rank);
    gemm(ua.as_mut(), false, u_sub, a, T::one());
    let mut vb = Mat::zeros(v_sub.rows(), rank);
    gemm(vb.as_mut(), false, v_sub, b, T::one());
    gemm(out, false, ua.as_ref(), vb.as_ref().t(), T::one());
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

pub(super) fn dot_unconjugated<T: Scalar>(a: &[T], b: &[T]) -> T {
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

impl<T: Scalar> HeldCoupling<T> {
    fn from_projected(u_hat: Mat<T>, v_hat: Mat<T>, low_precision: bool) -> Self {
        let coupling = Coupling::from_projected(u_hat, v_hat);
        if low_precision && std::mem::size_of::<T::Low>() < std::mem::size_of::<T>() {
            HeldCoupling::Low(coupling.demoted())
        } else {
            HeldCoupling::Full(coupling)
        }
    }

    pub(super) fn stored(&self) -> usize {
        match self {
            HeldCoupling::Full(c) => c.stored(),
            HeldCoupling::Low(c) => c.stored(),
        }
    }

    pub(super) fn bytes(&self) -> usize {
        match self {
            HeldCoupling::Full(c) => c.stored() * std::mem::size_of::<T>(),
            HeldCoupling::Low(c) => c.stored() * std::mem::size_of::<T::Low>(),
        }
    }

    pub(super) fn is_dense(&self) -> bool {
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

    pub(super) fn mul_vec(&self, vec: &[T], out: &mut [T], from_left: bool) {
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

    pub(super) fn eval_subblock(
        &self,
        u_sub: MatRef<'_, T>,
        v_sub: MatRef<'_, T>,
        wide: &mut Vec<T>,
    ) -> Mat<T> {
        let (nr, nc) = (u_sub.rows(), v_sub.rows());
        let mut out = Mat::zeros(nr, nc);
        if nr == 0 || nc == 0 || u_sub.cols() == 0 || v_sub.cols() == 0 {
            return out;
        }
        match self {
            HeldCoupling::Full(Coupling::Dense(s)) => {
                eval_dense_coupling_subblock(u_sub, s.as_ref(), v_sub, out.as_mut());
            }
            HeldCoupling::Low(Coupling::Dense(s)) => {
                let mat = promote_mat(s.as_ref(), wide);
                eval_dense_coupling_subblock(u_sub, mat, v_sub, out.as_mut());
            }
            HeldCoupling::Full(Coupling::Factored(lr)) => {
                let (a, b) = lr.factors();
                eval_factored_coupling_subblock(u_sub, a, b, v_sub, out.as_mut());
            }
            HeldCoupling::Low(Coupling::Factored(lr)) => {
                let (a, b) = lr.factors();
                let (a_w, b_w) = promote_pair(a, b, wide);
                eval_factored_coupling_subblock(u_sub, a_w, b_w, v_sub, out.as_mut());
            }
        }
        out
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

    pub(super) fn apply_add(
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
                let (left_w, right_w) = promote_pair(left, right, wide);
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
    pub(super) fn demoted(&self) -> FarBlock<T::Low> {
        FarBlock {
            row: self.row,
            col: self.col,
            coupling: self.coupling.demoted(),
        }
    }
}

pub(super) fn cluster_map(tree: &ClusterTree) -> HashMap<(usize, usize), usize> {
    tree.clusters()
        .iter()
        .enumerate()
        .map(|(id, c)| ((c.start, c.len), id))
        .collect()
}

pub(super) fn validate_tree_order(tree: &ClusterTree, order: &[usize]) -> Result<(), RslabError> {
    if tree.order() != order {
        return Err(RslabError::InvalidInput(
            "the cluster tree order does not match the matrix order".to_string(),
        ));
    }
    Ok(())
}

pub(super) fn lookup_cluster(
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

pub(super) fn held_leaf_bytes<T: Scalar>(leaves: &[Held<T>]) -> usize {
    leaves.iter().map(Held::bytes).sum()
}

pub(super) fn far_coupling_bytes<T: Scalar>(far: &[FarBlock<T>]) -> usize {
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

pub(super) fn round_held_leaves<T: Scalar>(leaves: Vec<Held<T>>, threshold: f64) -> Vec<Held<T>> {
    map_by_copy_work::<T, _>(leaves, Held::stored, |held| match held {
        Held::Full(leaf) if leaf.frobenius() <= threshold => Held::Low(leaf.demoted()),
        held => held,
    })
}

pub(super) fn round_far_blocks<T: Scalar>(
    far: Vec<FarBlock<T>>,
    threshold: f64,
) -> Vec<FarBlock<T>> {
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

pub(super) fn group_by_cluster(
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

pub(super) fn rounding_threshold<T: Scalar>(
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

pub(super) struct CompressedFar<T: Scalar> {
    pub(super) row_basis: ClusterBasis<T>,
    pub(super) col_basis: Option<ClusterBasis<T>>,
    pub(super) far: Vec<FarBlock<T>>,
}

pub(super) fn compress_far_blocks<T: Scalar>(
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
