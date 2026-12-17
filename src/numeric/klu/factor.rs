//! The numeric factorization: per-block Gilbert-Peierls LU with threshold
//! pivoting, and the replay plan of the refactorization.

use super::supernode::{LayoutScratch, SupernodeLayout};
use super::*;
use crate::constants::{
    COL_WORK, KLU_FACTOR_NS_PER_ENTRY, KLU_F_RESERVE_DIV, KLU_L_RESERVE, KLU_U_RESERVE,
    SCAN_NS_PER_ENTRY,
};
use crate::parallel::ScalarRates;
use rspool::{Rate, Work};

pub(super) static FACTOR_RATE: ScalarRates = ScalarRates::new(KLU_FACTOR_NS_PER_ENTRY);

static SPLICE_RATE: Rate = Rate::new(SCAN_NS_PER_ENTRY);

pub(super) fn planned(bn: usize, nlev: usize) -> bool {
    bn >= 2 && nlev >= 2
}

impl BlockPlan {
    fn new(b: usize, items: &[(Ki, Ki, u64)], work: u64, has_wide: bool, nlev: usize) -> Self {
        let mut level_ptr = vec![0u32; nlev + 1];
        let mut level_work = vec![0u64; nlev];
        for &(_, l, w) in items {
            level_ptr[l as usize + 1] += 1;
            level_work[l as usize] += w;
        }
        for l in 0..nlev {
            level_ptr[l + 1] += level_ptr[l];
        }
        let mut fill = level_ptr.clone();
        let mut level_cols = vec![0 as Ki; items.len()];
        for &(col, l, _) in items {
            level_cols[fill[l as usize] as usize] = col;
            fill[l as usize] += 1;
        }
        BlockPlan {
            block: b,
            work,
            has_wide,
            level_ptr,
            level_cols,
            level_work,
        }
    }
}

fn compute_replay_plan(
    block_ptr: &[usize],
    l_colptr: &[usize],
    u_colptr: &[usize],
    u_rowidx: &[Ki],
    sn_last: &[Ki],
) -> ReplayPlan {
    let mut plan = ReplayPlan::default();
    let (mut level, mut items): (Vec<Ki>, Vec<(Ki, Ki, u64)>) = Default::default();
    for b in 0..block_ptr.len() - 1 {
        let (bs, be) = (block_ptr[b], block_ptr[b + 1]);
        let bn = be - bs;
        level.clear();
        level.resize(bn, 0);
        items.clear();
        let mut nlev = 1usize;
        let mut w_b = 0u64;
        let mut has_wide = false;
        let mut j = bs;
        while j < be {
            let q = sn_last[j] as usize;
            let wide = q + 1 - j >= crate::constants::DENSE_LU_BLOCK
                && (j == bs || sn_last[j - 1] != sn_last[j]);
            if wide {
                has_wide = true;
                let (mut l, mut w): (Ki, u64) = (0, 0);
                for c in j..=q {
                    w += COL_WORK;
                    for &pk in &u_rowidx[u_colptr[c]..u_colptr[c + 1]] {
                        let p = pk as usize;
                        w += (l_colptr[p + 1] - l_colptr[p]) as u64;
                        if p < j {
                            l = l.max(level[p - bs] + 1);
                        }
                    }
                }
                for c in j..=q {
                    level[c - bs] = l;
                }
                items.push((j as Ki, l, w));
                w_b += w;
                nlev = nlev.max(l as usize + 1);
                j = q + 1;
            } else {
                let (mut l, mut w): (Ki, u64) = (0, COL_WORK);
                for &pk in &u_rowidx[u_colptr[j]..u_colptr[j + 1]] {
                    let p = pk as usize;
                    w += (l_colptr[p + 1] - l_colptr[p]) as u64;
                    l = l.max(level[p - bs] + 1);
                }
                level[j - bs] = l;
                items.push((j as Ki, l, w));
                w_b += w;
                nlev = nlev.max(l as usize + 1);
                j += 1;
            }
        }
        plan.total += w_b;
        plan.largest = plan.largest.max(w_b);
        if planned(bn, nlev) || has_wide {
            plan.blocks
                .push(BlockPlan::new(b, &items, w_b, has_wide, nlev));
        }
    }
    plan
}

pub(super) fn factor_csc<T: Scalar>(
    n: usize,
    colptr: &[usize],
    rowidx: &[Ki],
    val: &[T],
    diag: impl Fn(usize) -> Option<T>,
) -> GeneralCsc<T> {
    let mut col_ptr = Vec::with_capacity(n + 1);
    col_ptr.push(0);
    let mut row_idx = Vec::with_capacity(val.len() + n);
    let mut values = Vec::with_capacity(val.len() + n);
    let mut col: Vec<(usize, T)> = Vec::new();
    for j in 0..n {
        col.clear();
        col.extend((colptr[j]..colptr[j + 1]).map(|k| (rowidx[k] as usize, val[k])));
        col.extend(diag(j).map(|d| (j, d)));
        col.sort_unstable_by_key(|e| e.0);
        for &(r, v) in &col {
            row_idx.push(r);
            values.push(v);
        }
        col_ptr.push(row_idx.len());
    }
    GeneralCsc {
        n,
        col_ptr,
        row_idx,
        values,
    }
}

pub(super) trait RowIndex: Copy {
    fn as_usize(self) -> usize;
}

impl RowIndex for usize {
    #[inline(always)]
    fn as_usize(self) -> usize {
        self
    }
}

impl RowIndex for Ki {
    #[inline(always)]
    fn as_usize(self) -> usize {
        self as usize
    }
}

pub(super) fn row_scale_inv<T: Scalar>(a: &GeneralCsc<T>, enabled: bool) -> Vec<f64> {
    let mut rs = Vec::new();
    row_scale_inv_raw(a.n, &a.row_idx, &a.values, enabled, &mut rs);
    rs
}

pub(super) fn row_scale_inv_raw<T: Scalar, R: RowIndex>(
    n: usize,
    row_idx: &[R],
    values: &[T],
    enabled: bool,
    rs: &mut Vec<f64>,
) {
    rs.clear();
    rs.resize(n, 0.0);
    if enabled {
        let mut fallback = !T::COMPLEX;
        if T::COMPLEX {
            for (k, &ri) in row_idx.iter().enumerate() {
                let i = ri.as_usize();
                let m = values[k].magnitude_sq();
                if !m.is_finite() {
                    fallback = true;
                    break;
                }
                if m > rs[i] {
                    rs[i] = m;
                }
            }
            if fallback {
                rs.fill(0.0);
            } else {
                rs.iter_mut().for_each(|m| *m = m.sqrt());
            }
        }
        if fallback {
            for (k, &ri) in row_idx.iter().enumerate() {
                let i = ri.as_usize();
                let m = values[k].magnitude();
                if m > rs[i] {
                    rs[i] = m;
                }
            }
        }
    }
    for m in rs.iter_mut() {
        *m = if *m > 0.0 && m.is_finite() {
            1.0 / *m
        } else {
            1.0
        };
    }
}

pub(super) struct BlockOut<T> {
    fin_abs: Vec<Ki>,
    l_colptr: Vec<usize>,
    l_rowidx: Vec<Ki>,
    l_val: Vec<T>,
    u_colptr: Vec<usize>,
    u_rowidx: Vec<Ki>,
    u_val: Vec<T>,
    udiag: Vec<T>,
    f_colptr: Vec<usize>,
    f_row: Vec<Ki>,
    f_val: Vec<T>,
    f_k: Vec<Ki>,
    prog_in: Vec<(Ki, Ki)>,
}

impl<T> Default for BlockOut<T> {
    fn default() -> Self {
        Self {
            fin_abs: Vec::new(),
            l_colptr: Vec::new(),
            l_rowidx: Vec::new(),
            l_val: Vec::new(),
            u_colptr: Vec::new(),
            u_rowidx: Vec::new(),
            u_val: Vec::new(),
            udiag: Vec::new(),
            f_colptr: Vec::new(),
            f_row: Vec::new(),
            f_val: Vec::new(),
            f_k: Vec::new(),
            prog_in: Vec::new(),
        }
    }
}

impl<T: Scalar> BlockOut<T> {
    // https://github.com/milanofthe/rslab/issues/290
    fn reset(&mut self, bn: usize, annz: usize) {
        self.fin_abs.clear();
        self.fin_abs.resize(bn, KI_UNSET);
        self.l_colptr.clear();
        self.l_colptr.push(0);
        self.l_rowidx.clear();
        self.l_rowidx.reserve(annz * KLU_L_RESERVE);
        self.l_val.clear();
        self.l_val.reserve(annz * KLU_L_RESERVE);
        self.u_colptr.clear();
        self.u_colptr.push(0);
        self.u_rowidx.clear();
        self.u_rowidx.reserve(annz * KLU_U_RESERVE);
        self.u_val.clear();
        self.u_val.reserve(annz * KLU_U_RESERVE);
        self.udiag.clear();
        self.udiag.reserve(bn);
        self.f_colptr.clear();
        self.f_colptr.push(0);
        self.f_row.clear();
        self.f_val.clear();
        self.f_k.clear();
        self.prog_in.clear();
        self.prog_in.reserve(annz);
    }
}

pub(super) struct BlockFactor<T> {
    out: BlockOut<T>,
    supernodes: SupernodeLayout,
}

impl<T> Default for BlockFactor<T> {
    fn default() -> Self {
        BlockFactor {
            out: BlockOut::default(),
            supernodes: SupernodeLayout::default(),
        }
    }
}

impl<T: Scalar> BlockFactor<T> {
    fn layout(&mut self, bs: usize, scratch: &mut LayoutScratch<T>) {
        let out = &mut self.out;
        super::supernode::layout(
            bs,
            (&out.l_colptr, &mut out.l_rowidx, &mut out.l_val),
            (&out.u_colptr, &mut out.u_rowidx, &mut out.u_val),
            scratch,
            &mut self.supernodes,
        );
    }

    fn accesses(&self, bs: usize) -> u64 {
        super::supernode::accesses(
            bs,
            &self.out.l_colptr,
            (&self.out.u_colptr, &self.out.u_rowidx),
            (&self.supernodes.sn_last, &self.supernodes.u_dense),
        )
    }
}

// https://github.com/milanofthe/rslab/issues/290
pub(super) struct KluScratch<T> {
    mark: Vec<[Ki; 2]>,
    prune_end: Vec<Ki>,
    x: Vec<T>,
    node_stack: Vec<Ki>,
    cur_stack: Vec<usize>,
    topo: Vec<Ki>,
    nonpiv: Vec<Ki>,
    layout: LayoutScratch<T>,
}

impl<T: Scalar> KluScratch<T> {
    pub(super) const fn bytes_per_col() -> u64 {
        (std::mem::size_of::<[Ki; 2]>()
            + std::mem::size_of::<[Ki; 5]>()
            + std::mem::size_of::<[usize; 2]>()
            + std::mem::size_of::<bool>()
            + std::mem::size_of::<T>()
            + std::mem::size_of::<(Ki, T)>()) as u64
    }

    fn new(max_bn: usize) -> Self {
        Self {
            mark: vec![[0, KI_UNSET]; max_bn],
            prune_end: vec![KI_UNSET; max_bn],
            x: vec![T::zero(); max_bn],
            node_stack: vec![0 as Ki; max_bn],
            cur_stack: vec![0usize; max_bn],
            topo: Vec::with_capacity(max_bn),
            nonpiv: Vec::with_capacity(max_bn),
            layout: LayoutScratch::new(max_bn),
        }
    }

    fn reset(&mut self, bn: usize) {
        self.mark[..bn].fill([0, KI_UNSET]);
        self.prune_end[..bn].fill(KI_UNSET);
    }

    fn zero_work_after_failure(&mut self, bn: usize) {
        self.x[..bn].fill(T::zero());
    }
}

// https://github.com/milanofthe/rslab/issues/372
struct Update<'a, T> {
    topo: &'a [Ki],
    mark: &'a [[Ki; 2]],
    x: &'a mut [T],
    out: &'a mut BlockOut<T>,
}

impl<T: Scalar> pulp::WithSimd for Update<'_, T> {
    type Output = ();
    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, _: S) {
        let Update { topo, mark, x, out } = self;
        for &u in topo.iter().rev() {
            let u = u as usize;
            let p = mark[u][1];
            let xu = x[u];
            x[u] = T::zero();
            out.u_rowidx.push(p);
            out.u_val.push(xu);
            let (lo, hi) = (out.l_colptr[p as usize], out.l_colptr[p as usize + 1]);
            // https://github.com/milanofthe/rslab/issues/290
            // SAFETY: `L(:, p)` holds the block-local rows `lo..hi` of
            // `out.l_rowidx` and their values, and every row is below `bn`,
            // the length of `x`.
            unsafe {
                axpy(
                    x,
                    0,
                    &out.l_rowidx[lo..hi],
                    out.l_val[lo..hi].as_ptr(),
                    T::zero() - xu,
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn factor_block<T: Scalar>(
    order: Order<'_>,
    a: &GeneralCsc<T>,
    settings: &Settings,
    rs_inv: &[f64],
    bs: usize,
    be: usize,
    scratch: &mut KluScratch<T>,
    out: &mut BlockOut<T>,
) -> Result<(), RslabError> {
    let bn = be - bs;

    let pinv_pre = order.pinv;
    if bn == 1 {
        let c = order.cols[bs];
        out.reset(1, 0);
        out.fin_abs[0] = bs as Ki;
        out.l_colptr.push(0);
        out.u_colptr.push(0);
        let mut diag: Option<T> = None;
        for k in a.col_ptr[c]..a.col_ptr[c + 1] {
            let pre = pinv_pre[a.row_idx[k]] as usize;
            let sv = a.values[k] * T::from_real(rs_inv[a.row_idx[k]]);
            if pre == bs {
                diag = Some(sv);
                out.prog_in.push((k as Ki, bs as Ki));
            } else if pre < bs {
                out.f_row.push(a.row_idx[k] as Ki);
                out.f_val.push(sv);
                out.f_k.push(k as Ki);
            } else {
                return Err(pattern_mismatch());
            }
        }
        let d = diag.ok_or(RslabError::SingularBasis { column: c })?;
        if d.magnitude() == 0.0 || !d.is_finite() {
            return Err(RslabError::SingularBasis { column: c });
        }
        out.udiag.push(d);
        out.f_colptr.push(out.f_row.len());
        return Ok(());
    }

    scratch.reset(bn);
    let arch = pulp::Arch::new();
    let mark = scratch.mark.as_mut_slice();
    // https://doi.org/10.1137/0613017
    let prune_end = scratch.prune_end.as_mut_slice();
    let x = scratch.x.as_mut_slice();
    let node_stack = scratch.node_stack.as_mut_slice();
    let cur_stack = scratch.cur_stack.as_mut_slice();
    let topo = &mut scratch.topo;
    let nonpiv = &mut scratch.nonpiv;
    // https://doi.org/10.1145/1824801.1824814
    // https://github.com/milanofthe/rslab/issues/290
    let mut diag_row: Vec<Ki> = Vec::new();
    let mut diag_col: Vec<Ki> = Vec::new();

    let annz: usize = (bs..be)
        .map(|j| {
            let c = order.cols[j];
            a.col_ptr[c + 1] - a.col_ptr[c]
        })
        .sum();
    out.reset(bn, annz);

    for lj in 0..bn {
        let j = bs + lj;
        let c = order.cols[j];
        let stamp = (lj + 1) as Ki;
        topo.clear();
        nonpiv.clear();

        let col_end = |p: usize, prune_end: &[Ki], l_colptr: &[usize]| -> usize {
            let lp = prune_end[p];
            if lp == KI_UNSET {
                l_colptr[p + 1]
            } else {
                lp as usize
            }
        };
        for k in a.col_ptr[c]..a.col_ptr[c + 1] {
            let pre = pinv_pre[a.row_idx[k]] as usize;
            if pre < bs {
                continue;
            }
            if pre >= be {
                return Err(pattern_mismatch());
            }
            let lb = pre - bs;
            let m = mark[lb];
            if m[0] == stamp {
                continue;
            }
            mark[lb][0] = stamp;
            if m[1] == KI_UNSET {
                nonpiv.push(lb as Ki);
                continue;
            }
            let mut d = 0usize;
            node_stack[0] = lb as Ki;
            cur_stack[0] = out.l_colptr[m[1] as usize];
            let mut end = col_end(m[1] as usize, prune_end, &out.l_colptr);
            loop {
                let mut descended = false;
                while cur_stack[d] < end {
                    debug_assert!(cur_stack[d] < out.l_rowidx.len());
                    let ch = unsafe { *out.l_rowidx.get_unchecked(cur_stack[d]) } as usize;
                    cur_stack[d] += 1;
                    debug_assert!(ch < bn);
                    let mch = unsafe { *mark.get_unchecked(ch) };
                    if mch[0] == stamp {
                        continue;
                    }
                    unsafe { mark.get_unchecked_mut(ch)[0] = stamp };
                    if mch[1] == KI_UNSET {
                        nonpiv.push(ch as Ki);
                        continue;
                    }
                    d += 1;
                    node_stack[d] = ch as Ki;
                    let p = mch[1] as usize;
                    cur_stack[d] = out.l_colptr[p];
                    end = col_end(p, prune_end, &out.l_colptr);
                    descended = true;
                    break;
                }
                if descended {
                    continue;
                }
                topo.push(node_stack[d]);
                if d == 0 {
                    break;
                }
                d -= 1;
                let up = mark[node_stack[d] as usize][1] as usize;
                end = col_end(up, prune_end, &out.l_colptr);
            }
        }

        for k in a.col_ptr[c]..a.col_ptr[c + 1] {
            let r = a.row_idx[k];
            let pre = pinv_pre[r] as usize;
            let sv = a.values[k] * T::from_real(rs_inv[r]);
            if pre < bs {
                out.f_row.push(r as Ki);
                out.f_val.push(sv);
                out.f_k.push(k as Ki);
            } else {
                x[pre - bs] = sv;
                out.prog_in.push((k as Ki, (pre - bs) as Ki));
            }
        }

        let u_start = out.u_rowidx.len();

        arch.dispatch(Update {
            topo: &topo[..],
            mark: &*mark,
            x: &mut x[..bn],
            out: &mut *out,
        });

        let mut piv = UNSET;
        let mut maxmag = 0.0f64;
        for &np in nonpiv.iter() {
            let m = x[np as usize].magnitude();
            if m > maxmag {
                maxmag = m;
                piv = np as usize;
            }
        }
        if piv == UNSET || maxmag == 0.0 || !maxmag.is_finite() {
            return Err(RslabError::SingularBasis { column: c });
        }
        let d = if diag_row.is_empty() {
            lj
        } else {
            diag_row[lj] as usize
        };
        if mark[d][0] == stamp && mark[d][1] == KI_UNSET {
            let dm = x[d].magnitude();
            if dm > 0.0 && dm >= settings.threshold(FactorPath::Klu) * maxmag {
                piv = d;
            }
        }
        if piv != d {
            if diag_row.is_empty() {
                diag_row = (0..bn as Ki).collect();
                diag_col = (0..bn as Ki).collect();
            }
            debug_assert!(mark[d][1] == KI_UNSET);
            let k2 = diag_col[piv];
            debug_assert!(k2 == KI_UNSET || k2 as usize > lj);
            if k2 != KI_UNSET {
                diag_row[k2 as usize] = d as Ki;
                diag_col[d] = k2;
            }
            diag_col[piv] = KI_UNSET;
        }

        let dval = x[piv];
        x[piv] = T::zero();
        mark[piv][1] = lj as Ki;
        out.udiag.push(dval);
        // https://github.com/milanofthe/rslab/issues/290
        for &np in nonpiv.iter() {
            let np = np as usize;
            if np == piv {
                continue;
            }
            out.l_rowidx.push(np as Ki);
            out.l_val.push(x[np] / dval);
            x[np] = T::zero();
        }
        out.l_colptr.push(out.l_rowidx.len());
        out.u_colptr.push(out.u_rowidx.len());
        out.f_colptr.push(out.f_row.len());

        let pivk = piv as Ki;
        for ui in u_start..out.u_rowidx.len() {
            let s = out.u_rowidx[ui] as usize;
            if prune_end[s] != KI_UNSET {
                continue;
            }
            let (cs, ce) = (out.l_colptr[s], out.l_colptr[s + 1]);
            if !out.l_rowidx[cs..ce].contains(&pivk) {
                continue;
            }
            let mut head = cs;
            for k in cs..ce {
                let r = out.l_rowidx[k] as usize;
                if mark[r][1] != KI_UNSET {
                    out.l_rowidx.swap(head, k);
                    out.l_val.swap(head, k);
                    head += 1;
                }
            }
            prune_end[s] = head as Ki;
        }
    }

    for m in mark[..bn].iter() {
        debug_assert_ne!(m[1], KI_UNSET);
    }
    for (lb, m) in mark[..bn].iter().enumerate() {
        out.fin_abs[lb] = (bs as Ki) + m[1];
    }
    for ri in out.l_rowidx.iter_mut() {
        *ri = out.fin_abs[*ri as usize];
    }
    for ri in out.u_rowidx.iter_mut() {
        *ri += bs as Ki;
    }
    // https://github.com/milanofthe/rslab/issues/290
    for e in out.prog_in.iter_mut() {
        e.1 = out.fin_abs[e.1 as usize];
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) struct Order<'a> {
    rows: &'a [usize],
    cols: &'a [usize],
    pinv: &'a [Ki],
}

#[derive(Clone, Copy)]
struct Orders<'a> {
    first: Order<'a>,
    second_and_contested: Option<(Order<'a>, &'a [bool])>,
}

impl<'a> Orders<'a> {
    fn kept(&self, second: bool) -> Order<'a> {
        match self.second_and_contested {
            Some((order, _)) if second => order,
            _ => self.first,
        }
    }
}

// https://github.com/milanofthe/rslab/issues/372
fn factor_kept<T: Scalar>(
    orders: Orders<'_>,
    a: &GeneralCsc<T>,
    settings: &Settings,
    rs_inv: &[f64],
    (b, bs, be): (usize, usize, usize),
    scratch: &mut KluScratch<T>,
    outs: &mut [BlockFactor<T>; 2],
) -> Result<bool, RslabError> {
    let [first, second] = outs;
    factor_block(
        orders.first,
        a,
        settings,
        rs_inv,
        bs,
        be,
        scratch,
        &mut first.out,
    )?;
    first.layout(bs, &mut scratch.layout);
    let contested = orders.second_and_contested;
    let Some((order, _)) = contested.filter(|(_, contested)| contested[b]) else {
        return Ok(false);
    };
    if factor_block(order, a, settings, rs_inv, bs, be, scratch, &mut second.out).is_err() {
        scratch.zero_work_after_failure(be - bs);
        return Ok(false);
    }
    second.layout(bs, &mut scratch.layout);
    Ok(second.accesses(bs) < first.accesses(bs))
}

pub(super) fn factor_impl<T: Scalar>(
    sym: &KluSymbolic,
    a: &GeneralCsc<T>,
    settings: &Settings,
) -> Result<(KluFactors<T>, usize), RslabError> {
    a.validate()?;
    let n = sym.n;
    if a.n != n {
        return Err(RslabError::DimensionMismatch {
            expected: n,
            got: a.n,
        });
    }
    if a.nnz() != sym.nnz {
        return Err(pattern_mismatch());
    }
    check_index_range(n, sym.nnz)?;

    let rs_inv = row_scale_inv(a, settings.row_scaled());
    let positions = |perm: &[usize]| crate::ordering::inverse_as(perm, |k| k as Ki);
    let pinv_first = positions(&sym.pre_row_perm);
    for (j, &c) in sym.col_perm.iter().enumerate() {
        let expected = &sym.pat_row_idx[sym.pat_col_ptr[j]..sym.pat_col_ptr[j + 1]];
        let rows = &a.row_idx[a.col_ptr[c]..a.col_ptr[c + 1]];
        if rows.len() != expected.len()
            || rows
                .iter()
                .zip(expected)
                .any(|(&r, &i)| pinv_first[r] as usize != i)
        {
            return Err(pattern_mismatch());
        }
    }
    let pinv_second = sym.second.as_ref().map(|s| positions(&s.pre_row_perm));
    let orders = Orders {
        first: Order {
            rows: &sym.pre_row_perm,
            cols: &sym.col_perm,
            pinv: &pinv_first,
        },
        second_and_contested: (sym.second.as_ref().zip(pinv_second.as_deref())).map(|(s, pinv)| {
            let order = Order {
                rows: &s.pre_row_perm,
                cols: &s.col_perm,
                pinv,
            };
            (order, &s.contested[..])
        }),
    };

    let nblocks = sym.block_ptr.len() - 1;
    let parallel = !settings.serial && sym.parallel_blocks::<T>();
    let max_bn = sym.max_block_size();
    let rate = FACTOR_RATE.of::<T>();
    let entries = sym.nnz as f64;
    let side = parallel;

    let spliced_columns = if !side && nblocks == 1 { 0 } else { n };
    let mut l_colptr: Vec<usize> = Vec::with_capacity(spliced_columns + 1);
    l_colptr.push(0);
    let mut u_colptr: Vec<usize> = Vec::with_capacity(spliced_columns + 1);
    u_colptr.push(0);
    let mut f_colptr: Vec<usize> = Vec::with_capacity(n + 1);
    f_colptr.push(0);
    let mut udiag: Vec<T> = Vec::with_capacity(spliced_columns);
    let mut l_rowidx: Vec<Ki> = Vec::new();
    let mut l_val: Vec<T> = Vec::new();
    let mut u_rowidx: Vec<Ki> = Vec::new();
    let mut u_val: Vec<T> = Vec::new();
    let mut f_rowidx: Vec<Ki> = Vec::new();
    let mut f_val: Vec<T> = Vec::new();
    let mut sn_last: Vec<Ki> = Vec::with_capacity(n);
    let mut u_sn_first: Vec<Ki> = Vec::with_capacity(n);
    let mut u_dense: Vec<bool> = Vec::with_capacity(n);
    let mut scatter_target = vec![0 as Ki; sym.nnz];
    let mut fin_of_row = vec![0 as Ki; n];
    let mut second_kept: Vec<usize> = Vec::new();
    let mut keep = |b: usize, second: bool, out: &BlockOut<T>, fin_of_row: &mut [Ki]| {
        let bs = sym.block_ptr[b];
        let order = orders.kept(second);
        for (lb, &fin) in out.fin_abs.iter().enumerate() {
            fin_of_row[order.rows[bs + lb]] = fin;
        }
        if second {
            second_kept.push(b);
        }
    };

    // https://github.com/milanofthe/rslab/issues/290
    if !side {
        if nblocks > 1 {
            l_rowidx.reserve(sym.nnz * KLU_L_RESERVE);
            l_val.reserve(sym.nnz * KLU_L_RESERVE);
            u_rowidx.reserve(sym.nnz * KLU_U_RESERVE);
            u_val.reserve(sym.nnz * KLU_U_RESERVE);
            f_rowidx.reserve(sym.nnz / KLU_F_RESERVE_DIV);
            f_val.reserve(sym.nnz / KLU_F_RESERVE_DIV);
        }
        let mut scratch = KluScratch::<T>::new(max_bn);
        let mut outs = [BlockFactor::<T>::default(), BlockFactor::<T>::default()];
        for b in 0..nblocks {
            settings.interrupted()?;
            let bs = sym.block_ptr[b];
            let be = sym.block_ptr[b + 1];
            let second = factor_kept(
                orders,
                a,
                settings,
                &rs_inv,
                (b, bs, be),
                &mut scratch,
                &mut outs,
            )?;
            let BlockFactor { out, supernodes } = &mut outs[second as usize];
            keep(b, second, out, &mut fin_of_row);
            let (lo, uo, fo) = (l_rowidx.len(), u_rowidx.len(), f_rowidx.len());
            if nblocks == 1 {
                l_rowidx = std::mem::take(&mut out.l_rowidx);
                l_val = std::mem::take(&mut out.l_val);
                u_rowidx = std::mem::take(&mut out.u_rowidx);
                u_val = std::mem::take(&mut out.u_val);
                l_colptr = std::mem::take(&mut out.l_colptr);
                u_colptr = std::mem::take(&mut out.u_colptr);
                udiag = std::mem::take(&mut out.udiag);
            } else {
                l_rowidx.extend_from_slice(&out.l_rowidx);
                l_val.extend_from_slice(&out.l_val);
                u_rowidx.extend_from_slice(&out.u_rowidx);
                u_val.extend_from_slice(&out.u_val);
                l_colptr.extend(out.l_colptr[1..].iter().map(|&p| lo + p));
                u_colptr.extend(out.u_colptr[1..].iter().map(|&p| uo + p));
                udiag.extend_from_slice(&out.udiag);
            }
            sn_last.extend_from_slice(&supernodes.sn_last);
            u_sn_first.extend_from_slice(&supernodes.u_sn_first);
            u_dense.extend_from_slice(&supernodes.u_dense);
            f_rowidx.extend(out.f_row.iter().map(|&r| fin_of_row[r as usize]));
            f_val.extend_from_slice(&out.f_val);
            f_colptr.extend(out.f_colptr[1..].iter().map(|&p| fo + p));
            for (i, &k) in out.f_k.iter().enumerate() {
                scatter_target[k as usize] = KI_FBIT | (fo + i) as Ki;
            }
            for &(k, fin) in &out.prog_in {
                scatter_target[k as usize] = fin;
            }
        }
    } else {
        // https://github.com/milanofthe/rslab/issues/290
        let blocks: Vec<Result<(bool, BlockFactor<T>), RslabError>> = rspool::map_init(
            nblocks,
            Work::of(entries, rate),
            || KluScratch::<T>::new(max_bn),
            |scratch, b| {
                settings.interrupted()?;
                let mut outs = [BlockFactor::<T>::default(), BlockFactor::<T>::default()];
                let range = (b, sym.block_ptr[b], sym.block_ptr[b + 1]);
                let second = factor_kept(orders, a, settings, &rs_inv, range, scratch, &mut outs)?;
                let [first, other] = outs;
                Ok((second, if second { other } else { first }))
            },
        );

        let (outs, layouts): (Vec<BlockOut<T>>, Vec<SupernodeLayout>) = {
            let (mut v, mut w) = (Vec::with_capacity(nblocks), Vec::with_capacity(nblocks));
            for (b, o) in blocks.into_iter().enumerate() {
                let (second, BlockFactor { out, supernodes }) = o?;
                keep(b, second, &out, &mut fin_of_row);
                v.push(out);
                w.push(supernodes);
            }
            (v, w)
        };
        let mut l_off = vec![0usize; nblocks + 1];
        let mut u_off = vec![0usize; nblocks + 1];
        let mut f_off = vec![0usize; nblocks + 1];
        for (b, out) in outs.iter().enumerate() {
            l_off[b + 1] = l_off[b] + out.l_rowidx.len();
            u_off[b + 1] = u_off[b] + out.u_rowidx.len();
            f_off[b + 1] = f_off[b] + out.f_row.len();
        }

        l_rowidx = vec![0; l_off[nblocks]];
        l_val = vec![T::zero(); l_off[nblocks]];
        u_rowidx = vec![0; u_off[nblocks]];
        u_val = vec![T::zero(); u_off[nblocks]];
        f_rowidx = vec![0; f_off[nblocks]];
        f_val = vec![T::zero(); f_off[nblocks]];
        {
            struct Chunks<'s, T> {
                l_ri: &'s mut [Ki],
                l_v: &'s mut [T],
                u_ri: &'s mut [Ki],
                u_v: &'s mut [T],
                f_ri: &'s mut [Ki],
                f_v: &'s mut [T],
            }
            let mut jobs: Vec<(Chunks<'_, T>, &BlockOut<T>)> = Vec::with_capacity(nblocks);
            let (mut lri, mut lv) = (l_rowidx.as_mut_slice(), l_val.as_mut_slice());
            let (mut uri, mut uv) = (u_rowidx.as_mut_slice(), u_val.as_mut_slice());
            let (mut fri, mut fv) = (f_rowidx.as_mut_slice(), f_val.as_mut_slice());
            for out in &outs {
                jobs.push((
                    Chunks {
                        l_ri: take_prefix(&mut lri, out.l_rowidx.len()),
                        l_v: take_prefix(&mut lv, out.l_val.len()),
                        u_ri: take_prefix(&mut uri, out.u_rowidx.len()),
                        u_v: take_prefix(&mut uv, out.u_val.len()),
                        f_ri: take_prefix(&mut fri, out.f_row.len()),
                        f_v: take_prefix(&mut fv, out.f_val.len()),
                    },
                    out,
                ));
            }
            let fin = &fin_of_row;
            let copy_one = |(c, out): (Chunks<'_, T>, &BlockOut<T>)| {
                c.l_ri.copy_from_slice(&out.l_rowidx);
                c.l_v.copy_from_slice(&out.l_val);
                c.u_ri.copy_from_slice(&out.u_rowidx);
                c.u_v.copy_from_slice(&out.u_val);
                for (dst, &r) in c.f_ri.iter_mut().zip(&out.f_row) {
                    *dst = fin[r as usize];
                }
                c.f_v.copy_from_slice(&out.f_val);
            };
            let copied = (l_off[nblocks] + u_off[nblocks] + f_off[nblocks]) as f64;
            crate::parallel::for_each_owned(jobs, Work::of(copied, &SPLICE_RATE), copy_one);
        }

        for (b, (out, supernodes)) in outs.iter().zip(&layouts).enumerate() {
            l_colptr.extend(out.l_colptr[1..].iter().map(|&p| l_off[b] + p));
            u_colptr.extend(out.u_colptr[1..].iter().map(|&p| u_off[b] + p));
            f_colptr.extend(out.f_colptr[1..].iter().map(|&p| f_off[b] + p));
            udiag.extend_from_slice(&out.udiag);
            sn_last.extend_from_slice(&supernodes.sn_last);
            u_sn_first.extend_from_slice(&supernodes.u_sn_first);
            u_dense.extend_from_slice(&supernodes.u_dense);
            for (i, &k) in out.f_k.iter().enumerate() {
                let k = k as usize;
                scatter_target[k] = KI_FBIT | (f_off[b] + i) as Ki;
            }
            for &(k, fin) in &out.prog_in {
                scatter_target[k as usize] = fin;
            }
        }
    }
    rsprobe::add!("second kept", second_kept.len());
    let mut col_perm = sym.col_perm.clone();
    for &b in &second_kept {
        let (bs, be) = (sym.block_ptr[b], sym.block_ptr[b + 1]);
        col_perm[bs..be].copy_from_slice(&orders.kept(true).cols[bs..be]);
    }

    let mut row_perm = vec![0usize; n];
    for (orig, &fin) in fin_of_row.iter().enumerate() {
        row_perm[fin as usize] = orig;
    }

    let l_widest = (0..n)
        .map(|j| l_colptr[j + 1] - l_colptr[j])
        .max()
        .unwrap_or(0);
    let u_widest = (0..n)
        .map(|j| u_colptr[j + 1] - u_colptr[j])
        .max()
        .unwrap_or(0);

    let plan = compute_replay_plan(&sym.block_ptr, &l_colptr, &u_colptr, &u_rowidx, &sn_last);
    let btf_solve =
        solve_plan::BtfSolvePlan::build(&sym.block_ptr, &l_colptr, &u_colptr, &f_colptr, &f_rowidx);
    let solve_trees = solve_plan::SolveTree::build_all(
        &sym.block_ptr,
        &l_colptr,
        &l_rowidx,
        &u_colptr,
        &u_rowidx,
        &sn_last,
        &u_sn_first,
    );

    let factors = KluFactors {
        interrupt: settings.interrupt.clone(),
        serial: settings.serial,
        n,
        block_ptr: sym.block_ptr.clone(),
        row_perm,
        input_col_ptr: a.col_ptr.clone(),
        col_perm,
        rs_inv,
        scaled: settings.row_scaled(),
        l_colptr,
        l_rowidx,
        l_val,
        u_colptr,
        u_rowidx,
        u_val,
        udiag,
        sn_last,
        u_sn_first,
        u_dense,
        l_widest,
        u_widest,
        f_colptr,
        f_rowidx,
        f_val,
        input_rows: a.row_idx.iter().map(|&r| r as Ki).collect(),
        scatter_target,
        plan,
        btf_solve,
        solve_trees,
        rs_next: Vec::new(),
        scratch: ReplayScratch::default(),
        modes: Vec::new(),
        tuned: Tuned::default(),
    };
    Ok((factors, second_kept.len()))
}
