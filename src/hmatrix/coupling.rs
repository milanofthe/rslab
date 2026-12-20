//! Hybrid dense or factored H2 couplings built on [`Held`] blocks, together
//! with shared compression, rounding, and cluster lookup helpers for
//! [`H2Matrix`](super::H2Matrix) and [`H2Lu`](super::H2Lu).

use std::collections::HashMap;

use crate::constants::SINGLE_MARGIN;
use crate::dense::mat::{gemm, norm, Mat, MatMut, MatRef};
use crate::dense::qr::{Bound, Qr};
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

fn apply_factored_pair_slice<T: Scalar>(
    left: MatRef<'_, T>,
    right: MatRef<'_, T>,
    alpha: T,
    x: MatRef<'_, T>,
    y: MatMut<'_, T>,
    inner_buf: &mut [T],
) {
    let rank = left.cols();
    let cols = x.cols();
    if rank == 0 || cols == 0 {
        return;
    }
    let need = rank * cols;
    let mut inner = MatMut::from_col_major(&mut inner_buf[..need], rank, cols);
    gemm(inner.rb_mut(), false, right.t(), x, T::one());
    gemm(y, true, left, inner.rb(), alpha);
}

pub(super) fn gemm_chain_3<T: Scalar>(
    a: MatRef<'_, T>,
    b: MatRef<'_, T>,
    c: MatRef<'_, T>,
    alpha: T,
    accumulate: bool,
    out: MatMut<'_, T>,
) {
    let (m, p, q, n) = (a.rows(), a.cols(), b.cols(), c.cols());
    if m == 0 || p == 0 || q == 0 || n == 0 {
        return;
    }
    if m.saturating_mul(q).saturating_mul(p + n) <= p.saturating_mul(n).saturating_mul(q + m) {
        let mut tmp = Mat::zeros(m, q);
        gemm(tmp.as_mut(), false, a, b, T::one());
        gemm(out, accumulate, tmp.as_ref(), c, alpha);
    } else {
        let mut tmp = Mat::zeros(p, n);
        gemm(tmp.as_mut(), false, b, c, T::one());
        gemm(out, accumulate, a, tmp.as_ref(), alpha);
    }
}

fn eval_dense_coupling_subblock<T: Scalar>(
    u_sub: MatRef<'_, T>,
    s: MatRef<'_, T>,
    v_sub: MatRef<'_, T>,
    out: MatMut<'_, T>,
) {
    gemm_chain_3(u_sub, s, v_sub.t(), T::one(), false, out);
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
        Leaf::LowRank(LowRank::zero(kt, ks))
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

fn coupling_apply_add_with<T: Scalar>(
    coupling: &Held<T>,
    transposed: bool,
    alpha: T,
    x: MatRef<'_, T>,
    y: MatMut<'_, T>,
    wide: &mut Vec<T>,
    inner_buf: &mut [T],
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
            apply_factored_pair_slice(left, right, alpha, x, y, inner_buf);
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
            apply_factored_pair_slice(left_w, right_w, alpha, x, y, inner_buf);
        }
    }
}

pub(super) fn coupling_apply_add_buf<T: Scalar>(
    coupling: &Held<T>,
    transposed: bool,
    alpha: T,
    x: MatRef<'_, T>,
    y: MatMut<'_, T>,
    inner_buf: &mut [T],
) {
    let mut wide = Vec::new();
    coupling_apply_add_with(coupling, transposed, alpha, x, y, &mut wide, inner_buf);
}

pub(super) fn coupling_apply_add<T: Scalar>(
    coupling: &Held<T>,
    transposed: bool,
    alpha: T,
    x: MatRef<'_, T>,
    y: MatMut<'_, T>,
    (wide, inner_scratch): &mut (Vec<T>, Vec<T>),
) {
    let need = coupling.rank() * x.cols();
    if inner_scratch.len() < need {
        inner_scratch.resize(need, T::zero());
    }
    coupling_apply_add_with(coupling, transposed, alpha, x, y, wide, inner_scratch);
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

fn mul_chain_3<T: Scalar>(a: MatRef<'_, T>, b: MatRef<'_, T>, c: MatRef<'_, T>) -> Mat<T> {
    let mut out = Mat::zeros(a.rows(), c.cols());
    gemm_chain_3(a, b, c, T::one(), false, out.as_mut());
    out
}

pub(super) fn coupling_product_truncated<T: Scalar>(
    left: &Held<T>,
    inner: MatRef<'_, T>,
    right: &Held<T>,
    bound: Bound,
) -> Result<Option<MatPair<T>>, RslabError> {
    with_full_leaf(left, |l_leaf, _| {
        with_full_leaf(right, |r_leaf, _| {
            let lr = match (l_leaf, r_leaf) {
                (Leaf::Dense(sl), Leaf::Dense(sr)) => {
                    if sl.rows() == 0 || sl.cols() == 0 || sr.rows() == 0 || sr.cols() == 0 {
                        return Ok(None);
                    }
                    let c = mul_chain_3(sl.as_ref(), inner, sr.as_ref());
                    LowRank::from_dense_truncated(c, bound)?
                }
                (Leaf::LowRank(l_lr), Leaf::LowRank(r_lr)) => {
                    if l_lr.rank() == 0 || r_lr.rank() == 0 {
                        return Ok(None);
                    }
                    let (al, bl) = l_lr.factors();
                    let (ar, br) = r_lr.factors();
                    let mid = mul_chain_3(bl.t(), inner, ar);
                    let (k_rl, k_cr) = (al.rows(), br.rows());
                    let r_min = l_lr.rank().min(r_lr.rank());
                    if r_min.saturating_mul(k_rl + k_cr) < k_rl.saturating_mul(k_cr) {
                        let mut lr = if r_lr.rank() <= l_lr.rank() {
                            let mut u = Mat::zeros(k_rl, r_lr.rank());
                            gemm(u.as_mut(), false, al, mid.as_ref(), T::one());
                            LowRank::from_mats(u, br.to_mat())
                        } else {
                            let mut v = Mat::zeros(k_cr, l_lr.rank());
                            gemm(v.as_mut(), false, br, mid.as_ref().t(), T::one());
                            LowRank::from_mats(al.to_mat(), v)
                        };
                        lr.truncate_to(bound)?;
                        lr
                    } else {
                        let c = mul_chain_3(al, mid.as_ref(), br.t());
                        LowRank::from_dense_truncated(c, bound)?
                    }
                }
                (Leaf::LowRank(l_lr), Leaf::Dense(sr)) => {
                    if l_lr.rank() == 0 || sr.rows() == 0 || sr.cols() == 0 {
                        return Ok(None);
                    }
                    let (al, bl) = l_lr.factors();
                    let w_t = mul_chain_3(bl.t(), inner, sr.as_ref());
                    if l_lr.rank().saturating_mul(al.rows() + sr.cols())
                        < al.rows().saturating_mul(sr.cols())
                    {
                        let w = Mat::from_fn(sr.cols(), l_lr.rank(), |i, j| w_t[(j, i)]);
                        let mut lr = LowRank::from_mats(al.to_mat(), w);
                        lr.truncate_to(bound)?;
                        lr
                    } else {
                        let mut c = Mat::zeros(al.rows(), sr.cols());
                        gemm(c.as_mut(), false, al, w_t.as_ref(), T::one());
                        LowRank::from_dense_truncated(c, bound)?
                    }
                }
                (Leaf::Dense(sl), Leaf::LowRank(r_lr)) => {
                    if r_lr.rank() == 0 || sl.rows() == 0 || sl.cols() == 0 {
                        return Ok(None);
                    }
                    let (ar, br) = r_lr.factors();
                    let w = mul_chain_3(sl.as_ref(), inner, ar);
                    if r_lr.rank().saturating_mul(sl.rows() + br.rows())
                        < sl.rows().saturating_mul(br.rows())
                    {
                        let mut lr = LowRank::from_mats(w, br.to_mat());
                        lr.truncate_to(bound)?;
                        lr
                    } else {
                        let mut c = Mat::zeros(sl.rows(), br.rows());
                        gemm(c.as_mut(), false, w.as_ref(), br.t(), T::one());
                        LowRank::from_dense_truncated(c, bound)?
                    }
                }
            };
            if lr.rank() == 0 {
                Ok(None)
            } else {
                Ok(Some(lr.into_factors()))
            }
        })
    })
}

pub(super) fn coupling_multiply_side<T: Scalar>(
    coupling: &Held<T>,
    transposed: bool,
    bound: Bound,
    apply_inner: impl FnOnce(MatRef<'_, T>) -> Mat<T>,
    expand_inner: impl FnOnce() -> Mat<T>,
    other_apply: impl FnOnce(MatRef<'_, T>) -> Mat<T>,
    apply_outer: impl FnOnce(MatRef<'_, T>) -> Mat<T>,
) -> Result<Option<MatPair<T>>, RslabError> {
    with_full_leaf(coupling, |leaf, _| {
        let (x_in, outer_opt) = match leaf {
            Leaf::Dense(s) => {
                let s_eff = if transposed {
                    s.as_ref().t()
                } else {
                    s.as_ref()
                };
                if s_eff.rows() == 0 || s_eff.cols() == 0 {
                    return Ok(None);
                }
                if s_eff.cols() <= s_eff.rows() {
                    (expand_inner(), Some(s_eff))
                } else {
                    (apply_inner(s_eff.t()), None)
                }
            }
            Leaf::LowRank(lr) => {
                if lr.rank() == 0 {
                    return Ok(None);
                }
                let (a, b) = lr.factors();
                let (outer, inner) = if transposed { (b, a) } else { (a, b) };
                (apply_inner(inner), Some(outer))
            }
        };
        let w = other_apply(x_in.as_ref());
        drop(x_in);
        if w.col_major().iter().all(|&v| v == T::zero()) {
            return Ok(None);
        }
        let qr_w = Qr::of(w);
        let r_w = qr_w.r();
        if r_w.rows() == 0 {
            return Ok(None);
        }
        let m_mat = match outer_opt {
            Some(outer) => {
                let mut m = Mat::zeros(outer.rows(), r_w.rows());
                gemm(m.as_mut(), false, outer, r_w.as_ref().t(), T::one());
                m
            }
            None => Mat::from_fn(r_w.cols(), r_w.rows(), |i, j| r_w[(j, i)]),
        };
        let lr = LowRank::from_dense_truncated(m_mat, bound)?;
        if lr.rank() == 0 {
            return Ok(None);
        }
        let (a_t, b_t) = lr.into_factors();
        let outer_vec = apply_outer(a_t.as_ref());
        let other_vec = qr_w.q_times(b_t.as_ref());
        Ok(Some((outer_vec, other_vec)))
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
            return Held::Full(Leaf::LowRank(LowRank::zero(kr, kc)));
        }
        match leaf {
            Leaf::Dense(s) => {
                if s.rows() == 0 || s.cols() == 0 {
                    return Held::Full(Leaf::LowRank(LowRank::zero(kr, kc)));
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
                    return Held::Full(Leaf::LowRank(LowRank::zero(kr, kc)));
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
