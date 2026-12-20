//! Hybrid dense or factored H2 couplings built on [`Held`] blocks, together
//! with shared compression, rounding, and cluster lookup helpers for
//! [`H2Matrix`](super::H2Matrix) and [`H2Lu`](super::H2Lu).

use std::collections::HashMap;

use crate::constants::SINGLE_MARGIN;
use crate::dense::mat::{gemm, norm, Mat, MatMut, MatRef};
use crate::dense::qr::Bound;
use crate::error::RslabError;
use crate::scalar::Scalar;
use rspool::{map, map_owned, Work};

use super::basis::{interaction_sample, BasisWeight, ClusterBasis, H2Options, RawFar};
use super::low_rank::LowRank;
use super::matrix::{Held, Leaf, APPLY_RATE, COPY_RATE};
use super::tree::ClusterTree;

fn push_promoted<T: Scalar>(src: MatRef<'_, T::Low>, wide: &mut Vec<T>) {
    wide.reserve(src.rows() * src.cols());
    for c in 0..src.cols() {
        if let Some(col) = src.col(c) {
            wide.extend(col.iter().map(|&v| T::promote(v)));
        } else {
            wide.extend((0..src.rows()).map(|r| T::promote(src.get(r, c))));
        }
    }
}

pub(super) fn promote_mat<'a, T: Scalar>(
    src: MatRef<'_, T::Low>,
    wide: &'a mut Vec<T>,
) -> MatRef<'a, T> {
    wide.clear();
    push_promoted(src, wide);
    MatRef::from_col_major(wide, src.rows(), src.cols())
}

pub(super) fn promote_pair<'a, T: Scalar>(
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
    if inner_scratch.len() < need {
        inner_scratch.resize(need, T::zero());
    }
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

pub(super) fn coupling_from_projected<T: Scalar>(
    u_hat: Mat<T>,
    v_hat: Mat<T>,
    low_precision: bool,
) -> Held<T> {
    let (kt, ks, r) = (u_hat.rows(), v_hat.rows(), u_hat.cols());
    let leaf = if kt == 0 || ks == 0 || r == 0 {
        Leaf::Dense(Mat::zeros(kt, ks))
    } else if r.saturating_mul(kt + ks) < kt.saturating_mul(ks) {
        Leaf::LowRank(LowRank::from_mats(u_hat, v_hat))
    } else {
        let mut s = Mat::zeros(kt, ks);
        gemm(
            s.as_mut(),
            false,
            u_hat.as_ref(),
            v_hat.as_ref().t(),
            T::one(),
        );
        Leaf::Dense(s)
    };
    if low_precision && std::mem::size_of::<T::Low>() < std::mem::size_of::<T>() {
        Held::Low(leaf.demoted())
    } else {
        Held::Full(leaf)
    }
}

pub(super) fn dot_unconjugated<T: Scalar>(a: &[T], b: &[T]) -> T {
    a.iter().zip(b).fold(T::zero(), |sum, (&x, &y)| sum + x * y)
}

fn leaf_vec_product<S: Scalar, T: Scalar>(
    leaf: &Leaf<S>,
    vec: &[T],
    out: &mut [T],
    from_left: bool,
    wide: impl Fn(S) -> T,
) {
    out.fill(T::zero());
    match leaf {
        Leaf::Dense(s) => {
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
        Leaf::LowRank(lr) => {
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

pub(super) fn coupling_mul_vec<T: Scalar>(
    coupling: &Held<T>,
    vec: &[T],
    out: &mut [T],
    from_left: bool,
) {
    match coupling {
        Held::Full(c) => leaf_vec_product(c, vec, out, from_left, |x| x),
        Held::Low(c) => leaf_vec_product(c, vec, out, from_left, T::promote),
    }
}

pub(super) fn coupling_eval_subblock<T: Scalar>(
    coupling: &Held<T>,
    u_sub: MatRef<'_, T>,
    v_sub: MatRef<'_, T>,
    wide: &mut Vec<T>,
) -> Mat<T> {
    let (nr, nc) = (u_sub.rows(), v_sub.rows());
    let mut out = Mat::zeros(nr, nc);
    if nr == 0 || nc == 0 || u_sub.cols() == 0 || v_sub.cols() == 0 {
        return out;
    }
    match coupling {
        Held::Full(Leaf::Dense(s)) => {
            eval_dense_coupling_subblock(u_sub, s.as_ref(), v_sub, out.as_mut());
        }
        Held::Low(Leaf::Dense(s)) => {
            let mat = promote_mat(s.as_ref(), wide);
            eval_dense_coupling_subblock(u_sub, mat, v_sub, out.as_mut());
        }
        Held::Full(Leaf::LowRank(lr)) => {
            let (a, b) = lr.factors();
            eval_factored_coupling_subblock(u_sub, a, b, v_sub, out.as_mut());
        }
        Held::Low(Leaf::LowRank(lr)) => {
            let (a, b) = lr.factors();
            let (a_w, b_w) = promote_pair(a, b, wide);
            eval_factored_coupling_subblock(u_sub, a_w, b_w, v_sub, out.as_mut());
        }
    }
    out
}

pub(super) fn coupling_apply_add<T: Scalar>(
    coupling: &Held<T>,
    transposed: bool,
    alpha: T,
    x: MatRef<'_, T>,
    y: MatMut<'_, T>,
    (wide, inner_scratch): &mut (Vec<T>, Vec<T>),
) {
    if x.rows() == 0 || x.cols() == 0 || y.rows() == 0 {
        return;
    }
    match coupling {
        Held::Full(Leaf::Dense(s)) if transposed => gemm(y, true, s.as_ref().t(), x, alpha),
        Held::Full(Leaf::Dense(s)) => gemm(y, true, s.as_ref(), x, alpha),
        Held::Full(Leaf::LowRank(lr)) => {
            let (u, v) = lr.factors();
            let (left, right) = if transposed { (v, u) } else { (u, v) };
            apply_factored_pair(left, right, alpha, x, y, inner_scratch);
        }
        Held::Low(Leaf::Dense(s)) => {
            let mat = promote_mat(s.as_ref(), wide);
            if transposed {
                gemm(y, true, mat.t(), x, alpha);
            } else {
                gemm(y, true, mat, x, alpha);
            }
        }
        Held::Low(Leaf::LowRank(lr)) => {
            let (u, v) = lr.factors();
            let (left, right) = if transposed { (v, u) } else { (u, v) };
            let (left_w, right_w) = promote_pair(left, right, wide);
            apply_factored_pair(left_w, right_w, alpha, x, y, inner_scratch);
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct FarBlock<T: Scalar> {
    pub(super) row: usize,
    pub(super) col: usize,
    pub(super) coupling: Held<T>,
}

impl<T: Scalar> FarBlock<T> {
    pub(super) fn demoted(&self) -> FarBlock<T::Low> {
        FarBlock {
            row: self.row,
            col: self.col,
            coupling: Held::Full(self.coupling.low()),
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

fn round_held<T: Scalar>(held: Held<T>, threshold: f64) -> Held<T> {
    match held {
        Held::Full(leaf) if leaf.frobenius() <= threshold => Held::Low(leaf.demoted()),
        held => held,
    }
}

pub(super) fn round_held_leaves<T: Scalar>(leaves: Vec<Held<T>>, threshold: f64) -> Vec<Held<T>> {
    map_by_copy_work::<T, _>(leaves, Held::stored, |held| round_held(held, threshold))
}

pub(super) fn round_far_blocks<T: Scalar>(
    far: Vec<FarBlock<T>>,
    threshold: f64,
) -> Vec<FarBlock<T>> {
    map_by_copy_work::<T, _>(
        far,
        |b| b.coupling.stored(),
        |mut block| {
            block.coupling = round_held(block.coupling, threshold);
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

pub(super) fn coupling_rank<T: Scalar>(coupling: &Held<T>) -> usize {
    match coupling {
        Held::Full(Leaf::Dense(s)) => s.rows().min(s.cols()),
        Held::Low(Leaf::Dense(s)) => s.rows().min(s.cols()),
        Held::Full(Leaf::LowRank(lr)) => lr.rank(),
        Held::Low(Leaf::LowRank(lr)) => lr.rank(),
    }
}

pub(super) type MatPair<T> = (Mat<T>, Mat<T>);

pub(super) fn truncate_coupling<T: Scalar>(
    coupling: Held<T>,
    transposed: bool,
    bound: Bound,
) -> Result<Option<MatPair<T>>, RslabError> {
    let lr = match coupling.full() {
        Leaf::Dense(s) => {
            let s_mat = if transposed {
                Mat::from_fn(s.cols(), s.rows(), |i, j| s[(j, i)])
            } else {
                s
            };
            LowRank::from_dense_truncated(s_mat, bound)?
        }
        Leaf::LowRank(mut lr) => {
            lr.truncate_to(bound)?;
            if transposed {
                let (u, v) = lr.into_factors();
                LowRank::from_mats(v, u)
            } else {
                lr
            }
        }
    };
    if lr.rank() == 0 {
        return Ok(None);
    }
    Ok(Some(lr.into_factors()))
}

fn with_full_leaf<T: Scalar, R>(held: &Held<T>, f: impl FnOnce(&Leaf<T>, bool) -> R) -> R {
    match held {
        Held::Full(leaf) => f(leaf, false),
        Held::Low(_) => f(&held.clone().full(), true),
    }
}

pub(super) fn coupling_to_low_rank_with<T: Scalar>(
    coupling: &Held<T>,
    transposed: bool,
    apply_row: impl FnOnce(MatRef<'_, T>) -> Mat<T>,
    apply_col: impl FnOnce(MatRef<'_, T>) -> Mat<T>,
    expand_row: impl FnOnce() -> Mat<T>,
    expand_col: impl FnOnce() -> Mat<T>,
) -> LowRank<T> {
    with_full_leaf(coupling, |leaf, _| match leaf {
        Leaf::Dense(s) => {
            let s_ref = if transposed {
                s.as_ref().t()
            } else {
                s.as_ref()
            };
            if s_ref.rows() == 0 || s_ref.cols() == 0 {
                return LowRank::from_mats(
                    apply_row(Mat::zeros(0, 0).as_ref()),
                    apply_col(Mat::zeros(0, 0).as_ref()),
                );
            }
            if s_ref.cols() <= s_ref.rows() {
                LowRank::from_mats(apply_row(s_ref), expand_col())
            } else {
                LowRank::from_mats(expand_row(), apply_col(s_ref.t()))
            }
        }
        Leaf::LowRank(lr) => {
            let (a, b) = lr.factors();
            let (left, right) = if transposed { (b, a) } else { (a, b) };
            LowRank::from_mats(apply_row(left), apply_col(right))
        }
    })
}

pub(super) fn transform_coupling<T: Scalar>(
    coupling: &Held<T>,
    t_row: MatRef<'_, T>,
    t_col: MatRef<'_, T>,
) -> Held<T> {
    with_full_leaf(coupling, |leaf, low_precision| {
        let (kr, kc) = (t_row.rows(), t_col.rows());
        if kr == 0 || kc == 0 {
            return Held::Full(Leaf::Dense(Mat::zeros(kr, kc)));
        }
        match leaf {
            Leaf::Dense(s) => {
                if s.rows() == 0 || s.cols() == 0 {
                    return Held::Full(Leaf::Dense(Mat::zeros(kr, kc)));
                }
                if s.cols() <= s.rows() {
                    let mut u_hat = Mat::zeros(kr, s.cols());
                    gemm(u_hat.as_mut(), false, t_row, s.as_ref(), T::one());
                    coupling_from_projected(u_hat, t_col.to_mat(), low_precision)
                } else {
                    let mut v_hat = Mat::zeros(kc, s.rows());
                    gemm(v_hat.as_mut(), false, t_col, s.as_ref().t(), T::one());
                    coupling_from_projected(t_row.to_mat(), v_hat, low_precision)
                }
            }
            Leaf::LowRank(lr) => {
                let (a, b) = lr.factors();
                let r = lr.rank();
                if r == 0 {
                    return Held::Full(Leaf::Dense(Mat::zeros(kr, kc)));
                }
                let mut u_hat = Mat::zeros(kr, r);
                gemm(u_hat.as_mut(), false, t_row, a, T::one());
                let mut v_hat = Mat::zeros(kc, r);
                gemm(v_hat.as_mut(), false, t_col, b, T::one());
                coupling_from_projected(u_hat, v_hat, low_precision)
            }
        }
    })
}

pub(super) fn coupling_gram_weight<T: Scalar>(
    coupling: &Held<T>,
    use_col: bool,
    weight: BasisWeight,
) -> Option<Mat<T>> {
    with_full_leaf(coupling, |leaf, _| match leaf {
        Leaf::Dense(s) => {
            if s.rows() == 0 || s.cols() == 0 {
                return None;
            }
            let scale = match weight {
                BasisWeight::Global => 1.0,
                BasisWeight::PerBlock => {
                    let f = norm(s.col_major());
                    let inv = 1.0 / f;
                    if f == 0.0 || !inv.is_finite() {
                        return None;
                    }
                    inv
                }
            };
            let scale_t = T::from_real(scale);
            let out = if use_col {
                Mat::from_fn(s.cols(), s.rows(), |i, j| s[(j, i)] * scale_t)
            } else {
                Mat::from_fn(s.rows(), s.cols(), |i, j| s[(i, j)] * scale_t)
            };
            Some(out)
        }
        Leaf::LowRank(lr) => {
            let (a, b) = lr.factors();
            let (left, right) = if use_col { (b, a) } else { (a, b) };
            interaction_sample(left, right, weight)
        }
    })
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
            coupling: coupling_from_projected(u_hat, v_hat, item.low_precision),
        }
    });

    Ok(CompressedFar {
        row_basis,
        col_basis,
        far,
    })
}
