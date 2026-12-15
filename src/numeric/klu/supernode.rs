//! The supernodes of `L`, the dense kernel the refactorization and the
//! solve apply them with, and the memory accesses of the refactorization's
//! elimination, by which the factorization chooses between two orders.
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

use super::Ki;
use crate::constants::{
    KLU_SN_COLUMN_ACCESSES, KLU_SN_GATHER_SCATTER_ACCESSES, KLU_SN_PASS, KLU_SN_PASS_ACCESSES,
    KLU_SN_TRIANGLE_ACCESSES,
};
use crate::scalar::{fmadd, Scalar};

// The memory accesses with which the elimination applies a run of `w`
// columns of one supernode over `s` shared rows: column by column, and with
// the dense kernel.
fn run_accesses(w: usize, s: usize) -> (usize, usize) {
    let (t, p) = (w * (w - 1) / 2, KLU_SN_PASS);
    let column = KLU_SN_COLUMN_ACCESSES * (t + w * s);
    let dense = KLU_SN_TRIANGLE_ACCESSES * t
        + w * s
        + KLU_SN_PASS_ACCESSES * s * (w / p + w % p)
        + KLU_SN_GATHER_SCATTER_ACCESSES * s;
    (column, dense)
}

fn dense_pays(w: usize, s: usize) -> bool {
    let (column, dense) = run_accesses(w, s);
    dense < column
}

/// The memory accesses with which the refactorization's elimination reads
/// the `L` of one block that starts at `bs`: its runs as [`eliminate`]
/// takes them, each counted as [`dense_pays`] counts it. `l_colptr` and
/// `u_colptr` hold the block's columns, `sn_last` and `u_dense` the layout
/// of its columns.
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
            let (column, dense) = run_accesses(e - p + 1, l_colptr[e + 1] - l_colptr[e]);
            total += if e > p { dense } else { column } as u64;
            k += e - p + 1;
        }
    }
    total
}

/// The scratch of [`layout`], for blocks up to the size it was made for.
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

/// The supernodes of the block that starts at `bs` (its `L` and `U`
/// columns, rows in final positions): `sn_last` receives the last column of
/// each column's supernode and `u_dense` whether a column reads a run of
/// one, and the rows of `L` and of the dense `U` columns are laid out as
/// the kernels read them.
// https://github.com/milanofthe/rslab/issues/290
pub(super) fn layout<T: Scalar>(
    bs: usize,
    (l_colptr, l_rowidx, l_val): (&[usize], &mut [Ki], &mut [T]),
    (u_colptr, u_rowidx, u_val): (&[usize], &mut [Ki], &mut [T]),
    scratch: &mut LayoutScratch<T>,
    (sn_last, u_dense): (&mut Vec<Ki>, &mut Vec<bool>),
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
        if c + 1 < bn {
            let (lo, hi) = (l_colptr[c], l_colptr[c + 1]);
            let (lo1, hi1) = (l_colptr[c + 1], l_colptr[c + 2]);
            let joins = hi - lo == hi1 - lo1 + 1 && {
                for &r in &l_rowidx[lo1..hi1] {
                    mark[loc(r)] = true;
                }
                let inside = (l_rowidx[lo..hi].iter()).all(|&r| loc(r) == c + 1 || mark[loc(r)]);
                for &r in &l_rowidx[lo1..hi1] {
                    mark[loc(r)] = false;
                }
                inside
            };
            if joins {
                sn_last[c] = sn_last[c + 1];
            }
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
                let (lo, hi) = (l_colptr[p], l_colptr[p + 1]);
                pairs.clear();
                pairs.extend((lo..hi).map(|k| (l_rowidx[k], l_val[k])));
                pairs.sort_unstable_by_key(|&(r, _)| {
                    let r = loc(r);
                    if r <= q {
                        r - c
                    } else {
                        shared_rank[r] as usize
                    }
                });
                for (k, &(r, v)) in (lo..hi).zip(pairs.iter()) {
                    l_rowidx[k] = r;
                    l_val[k] = v;
                }
            }
        }
        c = q + 1;
    }
    u_dense.clear();
    u_dense.extend((0..bn).map(|j| {
        (u_rowidx[u_colptr[j]..u_colptr[j + 1]].iter())
            .any(|&p| loc(sn_last[loc(p)]).min(j - 1) > loc(p))
    }));
    for j in (0..bn).filter(|&j| u_dense[j]) {
        let (lo, hi) = (u_colptr[j], u_colptr[j + 1]);
        pairs.clear();
        pairs.extend((lo..hi).map(|k| (u_rowidx[k], u_val[k])));
        pairs.sort_unstable_by_key(|&(r, _)| r);
        for (k, &(r, v)) in (lo..hi).zip(pairs.iter()) {
            u_rowidx[k] = r;
            u_val[k] = v;
        }
    }
}

#[inline(never)]
pub(super) unsafe fn apply<T: Scalar>(
    x: &mut [T],
    off: usize,
    tmp: &mut [T],
    l_colptr: &[usize],
    l_rowidx: &[Ki],
    lv: (*const T, usize),
    re: (usize, usize),
) {
    apply_inlined(x, off, tmp, l_colptr, l_rowidx, lv, re);
}

#[inline(always)]
unsafe fn apply_inlined<T: Scalar>(
    x: &mut [T],
    off: usize,
    tmp: &mut [T],
    l_colptr: &[usize],
    l_rowidx: &[Ki],
    (lv, lbase): (*const T, usize),
    (r, e): (usize, usize),
) {
    debug_assert!(off <= r && r <= e && e - off < x.len());
    debug_assert!(tmp.len() >= l_colptr[e + 1] - l_colptr[e]);
    debug_assert!((l_rowidx[l_colptr[e]..l_colptr[e + 1]].iter())
        .all(|&i| i as usize >= off && i as usize - off < x.len()));
    for (c, &start) in (r..e).zip(&l_colptr[r..e]) {
        let xc = T::zero() - *x.get_unchecked(c - off);
        if xc == T::zero() {
            continue;
        }
        let base = start - lbase;
        for i in 0..e - c {
            let t = x.get_unchecked_mut(c + 1 + i - off);
            *t = fmadd(xc, *lv.add(base + i), *t);
        }
    }
    let rows = &l_rowidx[l_colptr[e]..l_colptr[e + 1]];
    let m = rows.len();
    let tmp = &mut tmp[..m];
    for (t, &i) in tmp.iter_mut().zip(rows) {
        *t = *x.get_unchecked(i as usize - off);
    }
    let tail = |c: usize| lv.add(l_colptr[c] - lbase + (e - c));
    let mut c = r;
    while c + KLU_SN_PASS <= e + 1 {
        let a: [T; KLU_SN_PASS] =
            std::array::from_fn(|k| T::zero() - *x.get_unchecked(c + k - off));
        let l: [*const T; KLU_SN_PASS] = std::array::from_fn(|k| tail(c + k));
        for (i, t) in tmp.iter_mut().enumerate() {
            let mut v = *t;
            for (&ak, lk) in a.iter().zip(&l) {
                v = fmadd(ak, *lk.add(i), v);
            }
            *t = v;
        }
        c += KLU_SN_PASS;
    }
    while c <= e {
        let a = T::zero() - *x.get_unchecked(c - off);
        let l = tail(c);
        for (i, t) in tmp.iter_mut().enumerate() {
            *t = fmadd(a, *l.add(i), *t);
        }
        c += 1;
    }
    for (t, &i) in tmp.iter_mut().zip(rows) {
        *x.get_unchecked_mut(i as usize - off) = *t;
        *t = T::zero();
    }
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
            apply_inlined(x, bs, tmp, l_colptr, l_rowidx, (lv, lbase), (pr, e));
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
