//! The supernodes of `L` and `U`, the dense kernels the refactorization and the
//! solve apply them with, and the memory accesses of the refactorization's
//! elimination: a run of `w` columns of a supernode over `s` shared rows
//! costs `KLU_SN_COLUMN_ACCESSES (t + w s)` column by column and the counts
//! of `apply` with the dense kernel, `t = w (w - 1) / 2`; a column outside
//! a run costs the first with `w = 1`. The factorization keeps, of the two
//! orders of a contested block, the one with fewer accesses.
//!
//! Columns `c` and `c + 1` of one block are in one supernode when the rows
//! of `L(:, c)` are `c + 1` and the rows of `L(:, c + 1)`; a supernode
//! `[p, q]` shares the rows `S` of `L(:, q)` below it. Each of its columns
//! is stored as its rows inside the supernode, ascending (`c + 1 ..= q`),
//! then `S` in the order of `L(:, q)`, so the columns `r ..= e` of a
//! supernode read the same rows `e + 1 ..= q`, `S` from their tails: one
//! gather of the work vector, a dense update over the tails, one scatter.
//!
//! A column `j` that reads column `r` of a supernode reads every column of
//! it from `r` up to `j - 1` or `q` (`L(c + 1, c)` is nonzero, so the reach
//! of `j` through `c` holds `c + 1`): with the `U` rows of the column
//! ascending, a valid elimination order since `L` is lower triangular in
//! the final positions, those columns are consecutive entries of `U(:, j)`.

use super::{Ki, KI_UNSET};
use crate::constants::{
    DENSE_LU_BLOCK, KLU_SN_COLUMN_ACCESSES, KLU_SN_GATHER_SCATTER_ACCESSES, KLU_SN_PASS,
    KLU_SN_PASS_ACCESSES, KLU_SN_TRIANGLE_ACCESSES,
};
use crate::scalar::{fmadd, Scalar};

fn run_accesses_by_column_and_dense(w: usize, s: usize) -> (usize, usize) {
    let (t, p) = (w * (w - 1) / 2, KLU_SN_PASS);
    let column = KLU_SN_COLUMN_ACCESSES * (t + w * s);
    let dense = KLU_SN_TRIANGLE_ACCESSES * t
        + w * s
        + KLU_SN_PASS_ACCESSES * s * (w / p + w % p)
        + KLU_SN_GATHER_SCATTER_ACCESSES * s;
    (column, dense)
}

fn dense_pays(w: usize, s: usize) -> bool {
    let (column, dense) = run_accesses_by_column_and_dense(w, s);
    dense < column
}

// https://github.com/milanofthe/rslab/issues/372
pub(super) fn accesses(
    bs: usize,
    l_colptr: &[usize],
    (u_colptr, u_rowidx): (&[usize], &[Ki]),
    (sn_last, u_dense): (&[Ki], &[bool]),
) -> u64 {
    let mut total = 0u64;
    for j in 0..u_colptr.len() - 1 {
        let mut k = u_colptr[j];
        while k < u_colptr[j + 1] {
            let p = u_rowidx[k] as usize - bs;
            let e = if u_dense[j] {
                (sn_last[p] as usize - bs).min(j - 1)
            } else {
                p
            };
            let (column, dense) =
                run_accesses_by_column_and_dense(e - p + 1, l_colptr[e + 1] - l_colptr[e]);
            total += if e > p { dense } else { column } as u64;
            k += e - p + 1;
        }
    }
    total
}

#[derive(Debug, Clone, Default)]
pub(super) struct SupernodeLayout {
    pub(super) sn_last: Vec<Ki>,
    pub(super) u_sn_first: Vec<Ki>,
    pub(super) u_dense: Vec<bool>,
}

#[derive(Debug, Clone)]
pub(super) struct LayoutScratch<T> {
    mark: Vec<bool>,
    shared_rank: Vec<Ki>,
    pairs: Vec<(Ki, T)>,
}

impl<T> LayoutScratch<T> {
    pub(super) fn new(max_bn: usize) -> Self {
        LayoutScratch {
            mark: vec![false; max_bn],
            shared_rank: vec![0; max_bn],
            pairs: Vec::new(),
        }
    }
}

fn sort_col<T: Copy, K: Ord>(
    rowidx: &mut [Ki],
    val: &mut [T],
    lo: usize,
    hi: usize,
    pairs: &mut Vec<(Ki, T)>,
    key: impl Fn(Ki) -> K,
) {
    pairs.clear();
    pairs.extend((lo..hi).map(|k| (rowidx[k], val[k])));
    pairs.sort_unstable_by_key(|&(r, _)| key(r));
    for (k, &(r, v)) in (lo..hi).zip(pairs.iter()) {
        rowidx[k] = r;
        val[k] = v;
    }
}

fn col_extends_shared(
    longer: &[Ki],
    shorter: &[Ki],
    extra: usize,
    bs: usize,
    mark: &mut [bool],
) -> bool {
    if longer.len() != shorter.len() + 1 {
        return false;
    }
    for &r in shorter {
        mark[r as usize - bs] = true;
    }
    let inside = longer.iter().all(|&r| {
        let loc = r as usize - bs;
        loc == extra || mark[loc]
    });
    for &r in shorter {
        mark[r as usize - bs] = false;
    }
    inside
}

// https://github.com/milanofthe/rslab/issues/290
pub(super) fn layout<T: Scalar>(
    bs: usize,
    (l_colptr, l_rowidx, l_val): (&[usize], &mut [Ki], &mut [T]),
    (u_colptr, u_rowidx, u_val): (&[usize], &mut [Ki], &mut [T]),
    scratch: &mut LayoutScratch<T>,
    SupernodeLayout {
        sn_last,
        u_sn_first,
        u_dense,
    }: &mut SupernodeLayout,
) {
    let bn = l_colptr.len() - 1;
    let loc = |r: Ki| r as usize - bs;
    let LayoutScratch {
        mark,
        shared_rank,
        pairs,
    } = scratch;
    sn_last.clear();
    sn_last.extend((bs..bs + bn).map(|k| k as Ki));
    let mut c = bn;
    while c > 0 {
        c -= 1;
        if c + 1 < bn
            && col_extends_shared(
                &l_rowidx[l_colptr[c]..l_colptr[c + 1]],
                &l_rowidx[l_colptr[c + 1]..l_colptr[c + 2]],
                c + 1,
                bs,
                mark,
            )
        {
            sn_last[c] = sn_last[c + 1];
        }
    }
    let mut c = 0;
    while c < bn {
        let q = loc(sn_last[c]);
        if !dense_pays(q + 1 - c, l_colptr[q + 1] - l_colptr[q]) {
            for (l, k) in sn_last[c..=q].iter_mut().zip(bs + c..) {
                *l = k as Ki;
            }
        } else {
            for (i, &r) in l_rowidx[l_colptr[q]..l_colptr[q + 1]].iter().enumerate() {
                shared_rank[loc(r)] = (q - c + 1 + i) as Ki;
            }
            for p in c..q {
                sort_col(l_rowidx, l_val, l_colptr[p], l_colptr[p + 1], pairs, |r| {
                    let r = loc(r);
                    if r <= q {
                        r - c
                    } else {
                        shared_rank[r] as usize
                    }
                });
            }
        }
        c = q + 1;
    }
    u_sn_first.clear();
    u_sn_first.extend((bs..bs + bn).map(|k| k as Ki));
    for c in 1..bn {
        if col_extends_shared(
            &u_rowidx[u_colptr[c]..u_colptr[c + 1]],
            &u_rowidx[u_colptr[c - 1]..u_colptr[c]],
            c - 1,
            bs,
            mark,
        ) {
            u_sn_first[c] = u_sn_first[c - 1];
        }
    }
    let mut q = bn;
    while q > 0 {
        q -= 1;
        let p = loc(u_sn_first[q]);
        if p < q {
            if !dense_pays(q + 1 - p, u_colptr[p + 1] - u_colptr[p]) {
                for (u, k) in u_sn_first[p..=q].iter_mut().zip(bs + p..) {
                    *u = k as Ki;
                }
            } else {
                mark[p..=q].fill(true);
            }
            q = p;
        }
    }
    u_dense.clear();
    u_dense.extend((0..bn).map(|j| {
        (u_rowidx[u_colptr[j]..u_colptr[j + 1]].iter())
            .any(|&p| loc(sn_last[loc(p)]).min(j - 1) > loc(p))
    }));
    let mut c = 0;
    while c < bn {
        let q = loc(sn_last[c]);
        if q + 1 - c >= DENSE_LU_BLOCK {
            mark[c..=q].fill(true);
        }
        c = q + 1;
    }
    for j in 0..bn {
        if u_dense[j] || mark[j] {
            mark[j] = false;
            sort_col(u_rowidx, u_val, u_colptr[j], u_colptr[j + 1], pairs, |r| r);
        }
    }
}

#[inline(always)]
unsafe fn apply_passes_1<T: Scalar>(
    x: *const T,
    off: usize,
    tmp: &mut [T],
    cols: usize,
    col_at: impl Fn(usize) -> usize,
    tail_at: impl Fn(usize) -> *const T,
) {
    let mut k = 0;
    while k + KLU_SN_PASS <= cols {
        let a: [T; KLU_SN_PASS] = std::array::from_fn(|p| T::zero() - *x.add(col_at(k + p) - off));
        let l: [*const T; KLU_SN_PASS] = std::array::from_fn(|p| tail_at(k + p));
        for (i, t) in tmp.iter_mut().enumerate() {
            let mut v = *t;
            for (&ak, lk) in a.iter().zip(&l) {
                v = fmadd(ak, *lk.add(i), v);
            }
            *t = v;
        }
        k += KLU_SN_PASS;
    }
    while k < cols {
        let a = T::zero() - *x.add(col_at(k) - off);
        let l = tail_at(k);
        for (i, t) in tmp.iter_mut().enumerate() {
            *t = fmadd(a, *l.add(i), *t);
        }
        k += 1;
    }
}

#[inline(always)]
unsafe fn apply_l_tri_1<T: Scalar>(
    x: *mut T,
    off: usize,
    l_colptr: &[usize],
    (lv, lbase): (*const T, usize),
    (r, e): (usize, usize),
) {
    for (c, &start) in (r..e).zip(&l_colptr[r..e]) {
        let xc = T::zero() - *x.add(c - off);
        if xc == T::zero() {
            continue;
        }
        let base = start - lbase;
        for i in 0..e - c {
            let t = &mut *x.add(c + 1 + i - off);
            *t = fmadd(xc, *lv.add(base + i), *t);
        }
    }
}

#[inline(always)]
pub(super) unsafe fn apply_l_1<T: Scalar>(
    x: *mut T,
    off: usize,
    tmp: &mut [T],
    l_colptr: &[usize],
    l_rowidx: &[Ki],
    (lv, lbase): (*const T, usize),
    (r, e): (usize, usize),
) {
    apply_l_tri_1(x, off, l_colptr, (lv, lbase), (r, e));
    let rows = &l_rowidx[l_colptr[e]..l_colptr[e + 1]];
    let m = rows.len();
    if m == 0 {
        return;
    }
    let tmp = &mut tmp[..m];
    for (t, &i) in tmp.iter_mut().zip(rows) {
        *t = *x.add(i as usize - off);
    }
    apply_passes_1(
        x as *const T,
        off,
        tmp,
        e + 1 - r,
        |k| r + k,
        |k| {
            let c = r + k;
            lv.add(l_colptr[c] - lbase + (e - c))
        },
    );
    for (t, &i) in tmp.iter_mut().zip(rows) {
        *x.add(i as usize - off) = *t;
        *t = T::zero();
    }
}

#[inline(always)]
unsafe fn apply_passes_block<T: Scalar, const W: usize>(
    (wp, nrhs, c0): (*const T, usize, usize),
    tp: *mut T,
    m: usize,
    cols: usize,
    col_at: impl Fn(usize) -> usize,
    tail_at: impl Fn(usize) -> *const T,
) {
    let mut k = 0;
    while k + KLU_SN_PASS <= cols {
        let mut a = [[T::zero(); W]; KLU_SN_PASS];
        for (p, ap) in a.iter_mut().enumerate() {
            let src = wp.add(col_at(k + p) * nrhs + c0);
            for (u, au) in ap.iter_mut().enumerate() {
                *au = T::zero() - *src.add(u);
            }
        }
        let l: [*const T; KLU_SN_PASS] = std::array::from_fn(|p| tail_at(k + p));
        for i in 0..m {
            let dst = tp.add(i * W);
            let mut v = [T::zero(); W];
            for (u, vu) in v.iter_mut().enumerate() {
                *vu = *dst.add(u);
            }
            for (ap, &lk) in a.iter().zip(&l) {
                let lv = *lk.add(i);
                for (vu, &au) in v.iter_mut().zip(ap) {
                    *vu = fmadd(au, lv, *vu);
                }
            }
            for (u, &vu) in v.iter().enumerate() {
                *dst.add(u) = vu;
            }
        }
        k += KLU_SN_PASS;
    }
    while k < cols {
        let src = wp.add(col_at(k) * nrhs + c0);
        let mut a = [T::zero(); W];
        for (u, au) in a.iter_mut().enumerate() {
            *au = T::zero() - *src.add(u);
        }
        let l = tail_at(k);
        for i in 0..m {
            let dst = tp.add(i * W);
            let lv = *l.add(i);
            for (u, &au) in a.iter().enumerate() {
                let t = &mut *dst.add(u);
                *t = fmadd(au, lv, *t);
            }
        }
        k += 1;
    }
}

#[inline(always)]
unsafe fn apply_tail_block<T: Scalar, const W: usize>(
    (wp, nrhs, c0): (*mut T, usize, usize),
    split: Option<(usize, &[Ki], *mut T)>,
    tmp: &mut [T],
    rows: &[Ki],
    cols: usize,
    col_at: impl Fn(usize) -> usize,
    tail_at: impl Fn(usize) -> *const T,
) {
    let m = rows.len();
    if m == 0 {
        return;
    }
    debug_assert!(tmp.len() >= m * W);
    let tp = tmp.as_mut_ptr();
    let row_ptr = |row: Ki| -> *mut T {
        if let Some((bs, anc_slot, ap)) = split {
            let slot = *anc_slot.get_unchecked(row as usize - bs);
            if slot != KI_UNSET {
                return ap.add(slot as usize * W);
            }
        }
        wp.add(row as usize * nrhs + c0)
    };
    for (i, &row) in rows.iter().enumerate() {
        std::ptr::copy_nonoverlapping(row_ptr(row), tp.add(i * W), W);
    }
    apply_passes_block::<T, W>((wp as *const T, nrhs, c0), tp, m, cols, col_at, tail_at);
    for (i, &row) in rows.iter().enumerate() {
        let src = tp.add(i * W);
        std::ptr::copy_nonoverlapping(src, row_ptr(row), W);
        for u in 0..W {
            *src.add(u) = T::zero();
        }
    }
}

#[inline(always)]
unsafe fn axpy_tri_block<T: Scalar, const W: usize>(
    (wp, nrhs, c0): (*mut T, usize, usize),
    (row0, len): (usize, usize),
    vals: *const T,
    nxc: &[T; W],
) {
    if W == 1 && nxc[0] == T::zero() {
        return;
    }
    for i in 0..len {
        let v = *vals.add(i);
        let dst = wp.add((row0 + i) * nrhs + c0);
        for (u, &nx) in nxc.iter().enumerate() {
            let t = &mut *dst.add(u);
            *t = fmadd(nx, v, *t);
        }
    }
}

#[inline(always)]
pub(super) unsafe fn apply_l_block<T: Scalar, const W: usize>(
    (wp, nrhs, c0): (*mut T, usize, usize),
    split: Option<(usize, &[Ki], *mut T)>,
    tmp: &mut [T],
    (l_colptr, l_rowidx, lv): (&[usize], &[Ki], *const T),
    (r, e): (usize, usize),
) {
    for (c, &start) in (r..e).zip(&l_colptr[r..e]) {
        let src = wp.add(c * nrhs + c0);
        let mut xc = [T::zero(); W];
        for (u, xu) in xc.iter_mut().enumerate() {
            *xu = T::zero() - *src.add(u);
        }
        axpy_tri_block::<T, W>((wp, nrhs, c0), (c + 1, e - c), lv.add(start), &xc);
    }
    let rows = &l_rowidx[l_colptr[e]..l_colptr[e + 1]];
    apply_tail_block::<T, W>(
        (wp, nrhs, c0),
        split,
        tmp,
        rows,
        e + 1 - r,
        |k| r + k,
        |k| {
            let c = r + k;
            lv.add(l_colptr[c] + (e - c))
        },
    );
}

#[inline(always)]
pub(super) unsafe fn apply_u_block<T: Scalar, const W: usize>(
    (wp, nrhs, c0): (*mut T, usize, usize),
    tmp: &mut [T],
    udiag: &[T],
    (u_colptr, u_rowidx, uv): (&[usize], &[Ki], *const T),
    (p, q): (usize, usize),
) {
    let s = u_colptr[p + 1] - u_colptr[p];
    for c in (p..=q).rev() {
        let d = *udiag.get_unchecked(c);
        let row = wp.add(c * nrhs + c0);
        let mut nxc = [T::zero(); W];
        for (u, nx) in nxc.iter_mut().enumerate() {
            let val = *row.add(u) / d;
            *row.add(u) = val;
            *nx = T::zero() - val;
        }
        axpy_tri_block::<T, W>((wp, nrhs, c0), (p, c - p), uv.add(u_colptr[c] + s), &nxc);
    }
    let rows = &u_rowidx[u_colptr[p]..u_colptr[p + 1]];
    apply_tail_block::<T, W>(
        (wp, nrhs, c0),
        None,
        tmp,
        rows,
        q + 1 - p,
        |k| q - k,
        |k| uv.add(u_colptr[q - k]),
    );
}

#[inline(always)]
pub(super) unsafe fn eliminate<T: Scalar>(
    (x, tmp): (&mut [T], &mut [T]),
    (j, bs, dense): (usize, usize, bool),
    (u_rowidx, ks, sn_last): (&[Ki], std::ops::Range<usize>, &[Ki]),
    (l_colptr, l_rowidx): (&[usize], &[Ki]),
    (lv, lbase): (*const T, usize),
    (uv, ubase): (*mut T, usize),
    wait: impl Fn(usize, usize),
) {
    debug_assert!(!dense || u_rowidx[ks.clone()].windows(2).all(|w| w[0] < w[1]));
    let mut k = ks.start;
    while k < ks.end {
        let pr = u_rowidx[k] as usize;
        let e = if dense {
            (sn_last[pr] as usize).min(j - 1)
        } else {
            pr
        };
        wait(pr, e);
        if e > pr {
            debug_assert_eq!(u_rowidx[k + e - pr] as usize, e);
            apply_l_1(
                x.as_mut_ptr(),
                bs,
                tmp,
                l_colptr,
                l_rowidx,
                (lv, lbase),
                (pr, e),
            );
        } else {
            let (lo, hi) = (l_colptr[pr], l_colptr[pr + 1]);
            let nxu = T::zero() - x[pr - bs];
            super::axpy(x, bs, &l_rowidx[lo..hi], lv.add(lo - lbase), nxu);
        }
        for c in pr..=e {
            *uv.add(k + c - pr - ubase) = x[c - bs];
            x[c - bs] = T::zero();
        }
        k += e - pr + 1;
    }
}
