//! This module provides the triangular, dense-panel, row-transfer, and
//! diagonal sweep kernels.

use super::{Shared, FIRST_WRITE, NONE};
use crate::constants::{SCAN_NS_PER_ENTRY, SOLVE_GEMV_ROWS, SOLVE_RHS_TILE, TILE_ROWS};
use crate::error::RslabError;
use crate::numeric::ldlt::LdltPivots;
use crate::numeric::supernodal::panel::Layout;
use crate::scalar::Scalar;

static DIAG_RATE: crate::parallel::ScalarRates =
    crate::parallel::ScalarRates::new(SCAN_NS_PER_ENTRY);

#[derive(Clone, Copy)]
pub(super) struct NodeView<'a, T> {
    pub c0: usize,
    pub w: usize,
    pub r0: usize,
    pub m: usize,
    pub lay: Layout,
    pub panel: &'a [T],
    pub diag_inv: &'a [T],
}

impl<'a, T: Scalar> NodeView<'a, T> {
    #[inline]
    pub(super) fn block(&self, b: usize) -> (usize, usize, usize, usize) {
        self.lay.blocks().nth(b).unwrap_or((0, 0, 0, 0))
    }

    #[inline(always)]
    pub(super) fn tri_block<const UPPER: bool>(
        &self,
        v: &mut [T],
        (jb, je, off, ld): (usize, usize, usize, usize),
        nr: usize,
    ) {
        let diag = self.diag_inv.get(jb..je).unwrap_or(&[]);
        tri_block::<T, UPPER>(v, &self.panel[off..], diag, ld, nr, je - jb);
    }

    #[inline(always)]
    pub(super) unsafe fn fwd_own(
        &self,
        y: *mut T,
        (jb, je, off, ld): (usize, usize, usize, usize),
        rows: std::ops::Range<usize>,
        nr: usize,
    ) {
        debug_assert!(rows.start >= je);
        rhs_gemm::<T, false, true>(
            rows.len(),
            nr,
            je - jb,
            y.add(rows.start * nr),
            true,
            self.panel.as_ptr().add(off + rows.start - jb),
            ld,
            y.add(jb * nr),
        );
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(super) unsafe fn fwd_below(
        &self,
        t: *mut T,
        y: *const T,
        jb: usize,
        je: usize,
        rows: std::ops::Range<usize>,
        nr: usize,
        add: bool,
    ) {
        rhs_gemm::<T, false, false>(
            rows.len(),
            nr,
            je - jb,
            t.add(rows.start * nr),
            add,
            self.panel
                .as_ptr()
                .add(self.lay.rect() + jb * self.m + rows.start),
            self.m,
            y.add(jb * nr),
        );
    }

    #[inline(always)]
    pub(super) unsafe fn bwd_off(
        &self,
        x: *mut T,
        g: *const T,
        rows: std::ops::Range<usize>,
        nr: usize,
    ) {
        rhs_gemm::<T, true, true>(
            rows.len(),
            nr,
            self.m,
            x.add(rows.start * nr),
            true,
            self.panel
                .as_ptr()
                .add(self.lay.rect() + rows.start * self.m),
            self.m,
            g,
        );
    }

    #[inline(always)]
    pub(super) unsafe fn bwd_in(
        &self,
        x: *mut T,
        (jb, je, off, ld): (usize, usize, usize, usize),
        rows: std::ops::Range<usize>,
        nr: usize,
    ) {
        debug_assert!(jb <= rows.start && rows.end <= je);
        rhs_gemm::<T, true, true>(
            rows.len(),
            nr,
            self.w - je,
            x.add(rows.start * nr),
            true,
            self.panel
                .as_ptr()
                .add(off + je - jb + (rows.start - jb) * ld),
            ld,
            x.add(je * nr),
        );
    }
}

#[inline(always)]
pub(super) fn sub_assign<T: Scalar>(y: &mut [T], x: &[T]) {
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi = *yi - xi;
    }
}

#[inline(always)]
fn add_assign<T: Scalar>(y: &mut [T], x: &[T]) {
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi = *yi + xi;
    }
}

#[inline(always)]
fn gather_fixed<T: Scalar, const W: usize>(dst: &mut [T], src: &[T], rows: &[u32]) {
    for (d, &r) in dst.as_chunks_mut::<W>().0.iter_mut().zip(rows) {
        let base = r as usize * W;
        d.copy_from_slice(&src[base..base + W]);
    }
}

#[inline(always)]
pub(super) fn gather_rows<T: Scalar>(dst: &mut [T], src: &[T], rows: &[u32], nr: usize) {
    match nr {
        1 => {
            for (d, &r) in dst.iter_mut().zip(rows) {
                *d = src[r as usize];
            }
        }
        2 => gather_fixed::<T, 2>(dst, src, rows),
        4 => gather_fixed::<T, 4>(dst, src, rows),
        8 => gather_fixed::<T, 8>(dst, src, rows),
        _ => {
            for (d, &r) in dst.chunks_exact_mut(nr).zip(rows) {
                let base = r as usize * nr;
                d.copy_from_slice(&src[base..base + nr]);
            }
        }
    }
}

#[inline(always)]
fn sub_indexed_fixed<T: Scalar, const W: usize>(y: &mut [T], src: &[T], rows: &[u32], base_r: u32) {
    for (s, &r) in src.as_chunks::<W>().0.iter().zip(rows) {
        let i = (r - base_r) as usize * W;
        sub_assign(&mut y[i..i + W], s);
    }
}

#[inline(always)]
pub(super) fn sub_indexed<T: Scalar>(y: &mut [T], src: &[T], rows: &[u32], base_r: u32, nr: usize) {
    match nr {
        1 => {
            for (&s, &r) in src.iter().zip(rows) {
                let i = (r - base_r) as usize;
                y[i] = y[i] - s;
            }
        }
        2 => sub_indexed_fixed::<T, 2>(y, src, rows, base_r),
        4 => sub_indexed_fixed::<T, 4>(y, src, rows, base_r),
        8 => sub_indexed_fixed::<T, 8>(y, src, rows, base_r),
        _ => {
            for (s, &r) in src.chunks_exact(nr).zip(rows) {
                let i = (r - base_r) as usize * nr;
                sub_assign(&mut y[i..i + nr], s);
            }
        }
    }
}

#[inline(always)]
fn scatter_fixed<T: Scalar, const W: usize>(
    y: &mut [T],
    acc: &mut [T],
    t: &[T],
    rows: &[u32],
    slots: &[u32],
) {
    for ((ti, &row), &sl) in t.as_chunks::<W>().0.iter().zip(rows).zip(slots) {
        if sl == NONE {
            let r = row as usize * W;
            sub_assign(&mut y[r..r + W], ti);
        } else {
            let a = (sl & !FIRST_WRITE) as usize * W;
            let to = &mut acc[a..a + W];
            if sl & FIRST_WRITE != 0 {
                to.copy_from_slice(ti);
            } else {
                add_assign(to, ti);
            }
        }
    }
}

#[inline(always)]
pub(super) fn scatter_rows<T: Scalar>(
    y: &mut [T],
    acc: &mut [T],
    t: &[T],
    rows: &[u32],
    slots: &[u32],
    nr: usize,
) {
    match nr {
        1 => scatter_fixed::<T, 1>(y, acc, t, rows, slots),
        2 => scatter_fixed::<T, 2>(y, acc, t, rows, slots),
        4 => scatter_fixed::<T, 4>(y, acc, t, rows, slots),
        8 => scatter_fixed::<T, 8>(y, acc, t, rows, slots),
        _ => {
            for ((ti, &row), &sl) in t.chunks_exact(nr).zip(rows).zip(slots) {
                if sl == NONE {
                    let r = row as usize * nr;
                    sub_assign(&mut y[r..r + nr], ti);
                } else {
                    let a = (sl & !FIRST_WRITE) as usize * nr;
                    let to = &mut acc[a..a + nr];
                    if sl & FIRST_WRITE != 0 {
                        to.copy_from_slice(ti);
                    } else {
                        add_assign(to, ti);
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn tri_step<T: Scalar, const UPPER: bool, const W: usize>(
    v: &mut [T],
    panel: &[T],
    diag_inv: &[T],
    ld: usize,
    nr: usize,
    c0: usize,
    k: usize,
) {
    if UPPER {
        tri_up_tile::<T, W>(v, panel, diag_inv, ld, nr, c0, k);
    } else {
        tri_tile::<T, W>(v, panel, diag_inv, ld, nr, c0, k);
    }
}

#[inline(always)]
fn tile_cols<T>(
    panel: &[T],
    ld: usize,
    k: usize,
    rows: std::ops::Range<usize>,
) -> [&[T]; TILE_ROWS] {
    std::array::from_fn(|r| &panel[(k + r) * ld + rows.start..(k + r) * ld + rows.end])
}

#[inline(always)]
fn load_tile<T: Scalar, const W: usize>(
    v: &[T],
    row: usize,
    nr: usize,
    c0: usize,
) -> [[T; W]; TILE_ROWS] {
    let mut x = [[T::zero(); W]; TILE_ROWS];
    for (r, xr) in x.iter_mut().enumerate() {
        xr.copy_from_slice(&v[(row + r) * nr + c0..(row + r) * nr + c0 + W]);
    }
    x
}

#[inline(always)]
fn store_tile<T: Scalar, const W: usize>(
    v: &mut [T],
    row: usize,
    nr: usize,
    c0: usize,
    x: &[[T; W]; TILE_ROWS],
) {
    for (r, xr) in x.iter().enumerate() {
        v[(row + r) * nr + c0..(row + r) * nr + c0 + W].copy_from_slice(xr);
    }
}

// https://github.com/milanofthe/rslab/issues/289
#[inline(always)]
fn tri_block<T: Scalar, const UPPER: bool>(
    v: &mut [T],
    panel: &[T],
    diag_inv: &[T],
    ld: usize,
    nr: usize,
    k: usize,
) {
    let _s = rsprobe::scope!(TRACE, "triangle");
    let wide = 2 * SOLVE_RHS_TILE;
    let mut c0 = 0;
    while c0 < nr {
        let rem = nr - c0;
        let w = if !T::COMPLEX && rem >= wide {
            wide
        } else {
            rem.min(SOLVE_RHS_TILE)
        };
        match w {
            8 => tri_step::<T, UPPER, 8>(v, panel, diag_inv, ld, nr, c0, k),
            4 => tri_step::<T, UPPER, 4>(v, panel, diag_inv, ld, nr, c0, k),
            3 => tri_step::<T, UPPER, 3>(v, panel, diag_inv, ld, nr, c0, k),
            2 => tri_step::<T, UPPER, 2>(v, panel, diag_inv, ld, nr, c0, k),
            _ => tri_step::<T, UPPER, 1>(v, panel, diag_inv, ld, nr, c0, k),
        }
        c0 += w;
    }
}

#[inline(always)]
fn tri_tile<T: Scalar, const W: usize>(
    v: &mut [T],
    panel: &[T],
    diag_inv: &[T],
    ld: usize,
    nr: usize,
    c0: usize,
    n: usize,
) {
    let has_diag = !diag_inv.is_empty();
    let mut k = 0;
    while k + TILE_ROWS <= n {
        let mut x = load_tile::<T, W>(v, k, nr, c0);
        for r in 0..TILE_ROWS {
            let Some((xr, below)) = x[r..].split_first_mut() else {
                break;
            };
            if has_diag {
                let d = diag_inv[k + r];
                xr.iter_mut().for_each(|a| *a = *a * d);
            }
            let col = &panel[(k + r) * ld..];
            let xr = *xr;
            for (d, xj) in below.iter_mut().enumerate() {
                let l = col[k + r + 1 + d];
                for (a, &b) in xj.iter_mut().zip(&xr) {
                    *a = *a - l * b;
                }
            }
        }
        store_tile(v, k, nr, c0, &x);
        let start = k + TILE_ROWS;
        let [c0p, c1p, c2p, c3p] = tile_cols(panel, ld, k, start..n);
        let [x0, x1, x2, x3] = x;
        if W == 1 && nr == 1 {
            let (s0, s1, s2, s3) = (x0[0], x1[0], x2[0], x3[0]);
            for (q, dst) in v[start..n].iter_mut().enumerate() {
                *dst = *dst - c0p[q] * s0 - c1p[q] * s1 - c2p[q] * s2 - c3p[q] * s3;
            }
        } else {
            for (q, row) in v[start * nr..n * nr].chunks_exact_mut(nr).enumerate() {
                let (l0, l1, l2, l3) = (c0p[q], c1p[q], c2p[q], c3p[q]);
                for (c, vi) in row[c0..c0 + W].iter_mut().enumerate() {
                    *vi = *vi - l0 * x0[c] - l1 * x1[c] - l2 * x2[c] - l3 * x3[c];
                }
            }
        }
        k = start;
    }
    while k < n {
        let mut xk = [T::zero(); W];
        xk.copy_from_slice(&v[k * nr + c0..k * nr + c0 + W]);
        if has_diag {
            let d = diag_inv[k];
            xk.iter_mut().for_each(|a| *a = *a * d);
        }
        v[k * nr + c0..k * nr + c0 + W].copy_from_slice(&xk);
        let col = &panel[k * ld..];
        for (row, &l) in v[(k + 1) * nr..n * nr]
            .chunks_exact_mut(nr)
            .zip(&col[k + 1..n])
        {
            for (a, &b) in row[c0..c0 + W].iter_mut().zip(&xk) {
                *a = *a - l * b;
            }
        }
        k += 1;
    }
}

#[inline(always)]
fn tri_up_tile<T: Scalar, const W: usize>(
    v: &mut [T],
    block: &[T],
    diag_inv: &[T],
    ld: usize,
    nr: usize,
    c0: usize,
    n: usize,
) {
    let has_diag = !diag_inv.is_empty();
    let mut end = n;
    while end >= TILE_ROWS {
        let k0 = end - TILE_ROWS;
        let [mut a0, mut a1, mut a2, mut a3] = load_tile::<T, W>(v, k0, nr, c0);
        let [c0p, c1p, c2p, c3p] = tile_cols(block, ld, k0, end..n);
        for (q, row) in v[end * nr..n * nr].chunks_exact(nr).enumerate() {
            let vi = &row[c0..c0 + W];
            let (l0, l1, l2, l3) = (c0p[q], c1p[q], c2p[q], c3p[q]);
            for (c, &x) in vi.iter().enumerate() {
                a0[c] = a0[c] - l0 * x;
                a1[c] = a1[c] - l1 * x;
                a2[c] = a2[c] - l2 * x;
                a3[c] = a3[c] - l3 * x;
            }
        }
        let mut acc = [a0, a1, a2, a3];
        for r in (0..TILE_ROWS).rev() {
            let Some((ar, below)) = acc[r..].split_first_mut() else {
                continue;
            };
            let col = &block[(k0 + r) * ld..];
            for (d, xi) in below.iter().enumerate() {
                let l = col[k0 + r + 1 + d];
                for (a, &b) in ar.iter_mut().zip(xi) {
                    *a = *a - l * b;
                }
            }
            if has_diag {
                let d = diag_inv[k0 + r];
                ar.iter_mut().for_each(|a| *a = *a * d);
            }
        }
        store_tile(v, k0, nr, c0, &acc);
        end = k0;
    }
    while end > 0 {
        end -= 1;
        let k = end;
        let mut acc = [T::zero(); W];
        acc.copy_from_slice(&v[k * nr + c0..k * nr + c0 + W]);
        let col = &block[k * ld..];
        for (row, &l) in v[(k + 1) * nr..n * nr].chunks_exact(nr).zip(&col[k + 1..n]) {
            for (a, &x) in acc.iter_mut().zip(&row[c0..c0 + W]) {
                *a = *a - l * x;
            }
        }
        if has_diag {
            let d = diag_inv[k];
            acc.iter_mut().for_each(|a| *a = *a * d);
        }
        v[k * nr + c0..k * nr + c0 + W].copy_from_slice(&acc);
    }
}

pub(super) fn chunk_align(nr: usize) -> usize {
    if nr == 1 {
        SOLVE_GEMV_ROWS
    } else {
        2
    }
}

pub(super) fn chunk_rows(i: usize, count: usize, rows: usize, nr: usize) -> std::ops::Range<usize> {
    let align = chunk_align(nr);
    let units = rows / align;
    let at = |c: usize| {
        if c >= count {
            rows
        } else {
            c * units / count * align
        }
    };
    at(i)..at(i + 1)
}

#[inline]
pub(super) fn tile_chunk_rows(
    q: usize,
    count: usize,
    jb: usize,
    je: usize,
    nr: usize,
) -> std::ops::Range<usize> {
    let r = chunk_rows(q, count, je - jb, nr);
    jb + r.start..jb + r.end
}

pub(super) fn run_chunks(count: usize, f: impl Fn(usize) + Sync + Send) {
    let _s = rsprobe::scope!(TRACE, "product");
    rsprobe::add!(TRACE, "chunks", count);
    if count > 1 {
        rspool::Work::ns(f64::INFINITY).run(count, &f);
    } else {
        (0..count).for_each(f);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn rhs_gemm<T: Scalar, const TRANS_A: bool, const SUB: bool>(
    m: usize,
    nr: usize,
    k: usize,
    dst: *mut T,
    read_dst: bool,
    lhs: *const T,
    ld: usize,
    rhs: *const T,
) {
    let (lhs_cs, lhs_rs) = if TRANS_A {
        (1, ld as isize)
    } else {
        (ld as isize, 1)
    };
    let beta = if SUB { T::from_real(-1.0) } else { T::one() };
    crate::dense::gemm_backend::gemm(
        m,
        nr,
        k,
        dst,
        1,
        nr as isize,
        read_dst,
        lhs,
        lhs_cs,
        lhs_rs,
        rhs,
        1,
        nr as isize,
        T::one(),
        beta,
        false,
        false,
        false,
        gemm::Parallelism::None,
    );
}

pub(super) fn solve_diagonal_par<T: Scalar>(
    f: &LdltPivots<T>,
    y: &mut [T],
    nr: usize,
    par: bool,
) -> Result<(), RslabError> {
    if f.singular {
        return Err(RslabError::NumericallyRankDeficient);
    }
    if !par || f.n == 0 {
        return solve_diagonal(f, y, nr, 0..f.n);
    }
    let pieces = rspool::threads().max(1);
    let step = f.n.div_ceil(pieces).max(1);
    let snap = |k: usize| {
        let k = k.min(f.n);
        if k > 0 && k < f.n && f.two_by_two[k - 1] {
            k + 1
        } else {
            k
        }
    };
    let work = rspool::Work::of((f.n * nr) as f64, DIAG_RATE.of::<T>());
    let shared = Shared(y.as_mut_ptr(), y.len());
    rspool::ranges(pieces, work, |r| {
        let lo = snap(r.start * step);
        let hi = snap(r.end * step);
        if lo < hi {
            // SAFETY: snapped ranges are disjoint and never split a 2x2 pivot.
            let slice = unsafe {
                std::slice::from_raw_parts_mut(shared.ptr().add(lo * nr), (hi - lo) * nr)
            };
            let _ = solve_diagonal(f, slice, nr, lo..hi);
        }
    });
    Ok(())
}

pub(super) fn solve_diagonal<T: Scalar>(
    f: &LdltPivots<T>,
    y: &mut [T],
    nr: usize,
    cols: std::ops::Range<usize>,
) -> Result<(), RslabError> {
    if f.singular {
        return Err(RslabError::NumericallyRankDeficient);
    }
    if nr == 1 {
        let mut k = cols.start;
        while k < cols.end {
            let row = k - cols.start;
            if f.two_by_two[k] {
                debug_assert!(
                    k + 1 < cols.end,
                    "2x2 pivot at column {k} crosses the range end"
                );
                let (i11, i21, i22) = (f.d_inv_diag[k], f.d_inv_subdiag[k], f.d_inv_diag[k + 1]);
                let (z0, z1) = (y[row], y[row + 1]);
                y[row] = i11 * z0 + i21 * z1;
                y[row + 1] = i21 * z0 + i22 * z1;
                k += 2;
            } else {
                y[row] = y[row] * f.d_inv_diag[k];
                k += 1;
            }
        }
        return Ok(());
    }
    let mut k = cols.start;
    while k < cols.end {
        let row = (k - cols.start) * nr;
        if f.two_by_two[k] {
            debug_assert!(
                k + 1 < cols.end,
                "2x2 pivot at column {k} crosses the range end"
            );
            let (i11, i21, i22) = (f.d_inv_diag[k], f.d_inv_subdiag[k], f.d_inv_diag[k + 1]);
            let (r0, r1) = y[row..row + 2 * nr].split_at_mut(nr);
            for (a, b) in r0.iter_mut().zip(r1.iter_mut()) {
                let (z0, z1) = (*a, *b);
                *a = i11 * z0 + i21 * z1;
                *b = i21 * z0 + i22 * z1;
            }
            k += 2;
        } else {
            let dinv = f.d_inv_diag[k];
            for v in &mut y[row..row + nr] {
                *v = *v * dinv;
            }
            k += 1;
        }
    }
    Ok(())
}
