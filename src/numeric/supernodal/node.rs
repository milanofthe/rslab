//! Per-node machinery shared by the LDL^T and LU kernels: the cmod plan and
//! the global-to-local row map.

use super::Li;
use crate::numeric::supernodal::panel::Layout;
use crate::scalar::Scalar;

// https://github.com/milanofthe/rslab/issues/289
pub(crate) struct CmodPlan {
    /// The updaters with work for this node, in updater order.
    pub spans: Vec<Span>,
    /// The node's update work is large enough to fork (see
    /// [`CMOD_FORK_MIN_FLOPS`], raised to the parallel-GEMM threshold): it
    /// runs in the column blocks of the node's layout, on the pool as wide
    /// as their work is worth. Not bit-identical to the sequential mode
    /// (that one routes small updates through the scalar kernel and cuts no
    /// update at the blocks), which is why the pick is a pure function of
    /// the node.
    pub forks: bool,
}

pub(crate) fn row_block(loc: usize, ncol: usize, ncb: usize) -> usize {
    let nb = crate::constants::PANEL_BLOCK;
    if loc < ncol {
        loc / nb
    } else {
        ncb + (loc - ncol) / nb
    }
}

pub(crate) fn block_rows(rb: usize, ncol: usize, ncb: usize, nrow: usize) -> (usize, usize) {
    let nb = crate::constants::PANEL_BLOCK;
    if rb < ncb {
        (rb * nb, ((rb + 1) * nb).min(ncol))
    } else {
        let r = ncol + (rb - ncb) * nb;
        (r, (r + nb).min(nrow))
    }
}

pub(crate) fn index_landing(landing: &mut [(usize, u32, u32, u32)], nblocks: usize) -> Vec<usize> {
    landing.sort_by_key(|e| e.0);
    let mut by = vec![0usize; nblocks + 1];
    for e in landing.iter() {
        by[e.0 + 1] += 1;
    }
    for b in 0..nblocks {
        by[b + 1] += by[b];
    }
    by
}

pub(crate) fn cut_2d(
    weight: &[f64],
    ncb: usize,
    nrb: usize,
    share: f64,
    widest: usize,
    lower_tri: bool,
) -> Vec<(usize, usize, usize, usize)> {
    let col_w: Vec<f64> = (0..ncb)
        .map(|cb| weight[cb * nrb..(cb + 1) * nrb].iter().sum())
        .collect();
    let mut units = Vec::new();
    for (ca, ce) in cut(&col_w, share, widest, 0) {
        let base = if lower_tri { ca } else { 0 };
        let first_end = if lower_tri { ce - ca } else { 0 };
        let row_w: Vec<f64> = (base..nrb)
            .map(|rb| (ca..ce).map(|cb| weight[cb * nrb + rb]).sum())
            .collect();
        for (r0, r1) in cut(&row_w, share, usize::MAX, first_end) {
            units.push((ca, ce, base + r0, base + r1));
        }
    }
    units
}

pub(crate) fn merge_updaters(slice: &[(usize, u32, u32, u32)]) -> Vec<(u32, u32, u32)> {
    let mut ups: Vec<(u32, u32, u32)> = slice.iter().map(|e| (e.1, e.2, e.3)).collect();
    ups.sort_by_key(|e| e.0);
    ups.dedup_by(|b, a| {
        let same = a.0 == b.0;
        if same {
            (a.1, a.2) = (a.1.min(b.1), a.2.max(b.2));
        }
        same
    });
    ups
}

// https://github.com/milanofthe/rslab/issues/289
pub(crate) fn unit_share(total: f64, workers: usize) -> f64 {
    total / (workers.max(1) * crate::constants::UPDATE_UNITS_PER_WORKER) as f64
}

pub(crate) fn cut(w: &[f64], share: f64, max: usize, first_end: usize) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let (mut start, mut acc) = (0usize, 0.0f64);
    for (b, &x) in w.iter().enumerate() {
        let len = b - start;
        if len > 0 && b >= first_end.min(w.len()) && (len >= max || acc + x > share) {
            ranges.push((start, b));
            (start, acc) = (b, 0.0);
        }
        acc += x;
    }
    if start < w.len() {
        ranges.push((start, w.len()));
    }
    debug_assert!(ranges.iter().all(|&(a, b)| a < b));
    debug_assert!(ranges.iter().skip(1).all(|&(a, b)| b - a <= max.max(1)));
    debug_assert!(ranges
        .first()
        .map_or(w.is_empty(), |&(_, end)| end >= first_end.min(w.len())));
    ranges
}

#[derive(Clone, Copy)]
pub(crate) struct Span {
    pub k: usize,
    pub l: (usize, usize),
    pub u: (usize, usize),
}

impl CmodPlan {
    /// The plan of supernode `s` over its `updaters`; `lists(k)` gives an
    /// updater's pivot count and its off-block `L` row and `U` column lists
    /// (the rows and columns of its panel past its pivots). With `count_u`
    /// the `U12` updates count as work too (the LU kernel).
    pub fn new<'a, T: Scalar>(
        sym: &crate::symbolic::SymbolicFactorization,
        s: usize,
        updaters: &[Li],
        lists: impl Fn(usize) -> (usize, &'a [Li], &'a [Li]),
        count_u: bool,
        k: &crate::Kernels,
    ) -> Self {
        let (first, ncol) = (sym.supernodes[s].first_col, sym.supernodes[s].ncol);
        let landing = |v: &[Li]| {
            let p0 = v.partition_point(|&g| (g as usize) < first);
            (
                p0,
                p0 + v[p0..].partition_point(|&g| (g as usize) < first + ncol),
            )
        };
        let mut spans = SPANS
            .try_with(|v| v.borrow_mut().pop())
            .ok()
            .flatten()
            .unwrap_or_default();
        spans.clear();
        let mut flops: usize = 0;
        for &k in updaters {
            let k = k as usize;
            let (nck, ol, ou) = lists(k);
            let (l, u) = (landing(ol), landing(ou));
            let lwork = (ol.len() - l.0) * (u.1 - u.0) * nck;
            let uwork = if count_u {
                (l.1 - l.0) * (ou.len() - u.1) * nck
            } else {
                0
            };
            if lwork + uwork == 0 {
                continue;
            }
            flops += lwork + uwork;
            spans.push(Span { k, l, u });
        }
        let forks = if k.fork_min_flops == usize::MAX || k.par_gemm == usize::MAX {
            false
        } else if k.fork_min_flops == 0 && k.par_gemm == 0 {
            true
        } else {
            let units = (ncol.div_ceil(crate::constants::PANEL_BLOCK)
                * crate::constants::UPDATE_UNITS_PER_WORKER)
                .max(2);
            crate::dense::gemm_backend::gemm_work::<T>(flops as f64).width(units) > 1
        };
        CmodPlan { spans, forks }
    }
}

impl Drop for CmodPlan {
    fn drop(&mut self) {
        let spans = std::mem::take(&mut self.spans);
        let _ = SPANS.try_with(|v| v.borrow_mut().push(spans));
    }
}

thread_local! {
    // https://github.com/milanofthe/rslab/issues/289
    static SPANS: std::cell::RefCell<Vec<Vec<Span>>> = const { std::cell::RefCell::new(Vec::new()) };
}

thread_local! {
    static GLOC_SCRATCH: [std::cell::RefCell<Vec<Li>>; 2] =
        const { [std::cell::RefCell::new(Vec::new()), std::cell::RefCell::new(Vec::new())] };
}

pub(crate) struct Gloc<'a> {
    map: Vec<Li>,
    rows: &'a [Li],
    slot: usize,
}

impl<'a> Gloc<'a> {
    pub fn new(n: usize, rows: &'a [Li]) -> Self {
        Self::in_slot(0, n, rows)
    }

    /// A second map alongside [`new`](Self::new)'s, on its own scratch.
    pub fn second(n: usize, rows: &'a [Li]) -> Self {
        Self::in_slot(1, n, rows)
    }

    fn in_slot(slot: usize, n: usize, rows: &'a [Li]) -> Self {
        let mut map = GLOC_SCRATCH.with(|c| std::mem::take(&mut *c[slot].borrow_mut()));
        if map.len() < n {
            map.resize(n, Li::MAX);
        }
        for (li, &g) in rows.iter().enumerate() {
            debug_assert_eq!(map[g as usize], Li::MAX);
            map[g as usize] = li as Li;
        }
        Gloc { map, rows, slot }
    }
}

impl std::ops::Deref for Gloc<'_> {
    type Target = [Li];
    fn deref(&self) -> &[Li] {
        &self.map
    }
}

// https://github.com/milanofthe/rslab/issues/289
impl Drop for Gloc<'_> {
    fn drop(&mut self) {
        for &g in self.rows {
            self.map[g as usize] = Li::MAX;
        }
        let map = std::mem::take(&mut self.map);
        GLOC_SCRATCH.with(|c| *c[self.slot].borrow_mut() = map);
    }
}

#[inline]
pub(crate) fn perturb_pivot<T: Scalar>(d: T, abs_floor: f64) -> T {
    let mag = d.magnitude();
    if mag >= abs_floor {
        d
    } else if mag == 0.0 {
        T::from_real(abs_floor)
    } else {
        d * T::from_real(abs_floor / mag)
    }
}

pub(crate) fn schur_tile_dims<T: Scalar>(
    mt: usize,
    pw: usize,
    c0: usize,
    c1: usize,
    allow_par: bool,
) -> (bool, usize, usize) {
    use crate::constants::{PANEL_BLOCK, SCHUR_TILE};
    let est_flops =
        (c1.saturating_sub(c0) as f64) * (mt.saturating_sub((c0 + c1) / 2) as f64) * (pw as f64);
    let work = crate::dense::gemm_backend::gemm_work::<T>(est_flops);
    let est_pieces =
        (c1.saturating_sub(c0).div_ceil(PANEL_BLOCK) * mt.div_ceil(PANEL_BLOCK)).max(1);
    let par = allow_par && work.width(est_pieces) > 1;
    let (tw, rb) = if par {
        (PANEL_BLOCK, PANEL_BLOCK)
    } else {
        (SCHUR_TILE, mt)
    };
    (par, tw.max(1), rb.max(1))
}

#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn schur_tiles<T: Scalar>(
    base: *mut T,
    lay: Layout,
    k0: usize,
    mt: usize,
    pw: usize,
    g: &[T],
    (r, r_ld): (&[T], usize),
    (c0, c1): (usize, usize),
    allow_par: bool,
    pool: &crate::numeric::supernodal::ScratchPool<Vec<T>>,
) {
    use crate::constants::PANEL_BLOCK;
    use crate::dense::gemm_backend::{gemm, gemm_work};
    debug_assert!(g.len() >= mt * pw && c1 <= mt);
    debug_assert!(pw == 0 || c1 <= c0 || r.len() >= (pw - 1) * r_ld + c1);
    let (par, tw, rb) = schur_tile_dims::<T>(mt, pw, c0, c1, allow_par);
    let est_flops =
        (c1.saturating_sub(c0) as f64) * (mt.saturating_sub((c0 + c1) / 2) as f64) * (pw as f64);
    let work = gemm_work::<T>(est_flops);
    let diag_end = lay.w.saturating_sub(k0).min(mt);
    let mut pieces = Vec::new();
    let mut a = c0;
    while a < c1 {
        let block_end = ((k0 + a) / PANEL_BLOCK + 1) * PANEL_BLOCK - k0;
        let b = (a + tw).min(c1).min(block_end);
        pieces.push((a, b, a, b));
        let mut r0 = b;
        while r0 < mt {
            let cut = if r0 < diag_end { diag_end } else { mt };
            let r1 = (r0 + rb).min(cut);
            pieces.push((a, b, r0, r1));
            r0 = r1;
        }
        a = b;
    }
    let base = crate::numeric::supernodal::PanelPtr(base);
    let mode = gemm::Parallelism::None;
    let piece = |q: usize| {
        let (a, b, r0, r1) = pieces[q];
        let w = b - a;
        let is_diagonal_block = r0 == a;
        // SAFETY: entries of the caller's columns on or below the diagonal;
        // the operands are the caller's blocks, disjoint from the panel.
        unsafe {
            if is_diagonal_block {
                let mut diag = pool.take();
                crate::memory::grow(&mut diag, w * w);
                gemm(
                    w,
                    w,
                    pw,
                    diag.as_mut_ptr(),
                    w as isize,
                    1,
                    false,
                    g.as_ptr().add(a),
                    mt as isize,
                    1,
                    r.as_ptr().add(a),
                    1,
                    r_ld as isize,
                    T::zero(),
                    T::one(),
                    false,
                    false,
                    false,
                    mode,
                );
                for j in 0..w {
                    let col = base.get().add(lay.at(k0 + a + j, k0 + a + j));
                    for i in j..w {
                        let p = col.add(i - j);
                        *p = *p - diag[i + j * w];
                    }
                }
            } else {
                let ld = if k0 + r0 < lay.w {
                    lay.w - (k0 + a) / PANEL_BLOCK * PANEL_BLOCK
                } else {
                    lay.m
                };
                gemm(
                    r1 - r0,
                    w,
                    pw,
                    base.get().add(lay.at(k0 + r0, k0 + a)),
                    ld as isize,
                    1,
                    true,
                    g.as_ptr().add(r0),
                    mt as isize,
                    1,
                    r.as_ptr().add(a),
                    1,
                    r_ld as isize,
                    T::one(),
                    T::zero() - T::one(),
                    false,
                    false,
                    false,
                    mode,
                );
            }
        }
    };
    let total = pieces.len();
    if par && total > 1 {
        rspool::ranges(total, work, |r| r.for_each(&piece));
    } else {
        (0..total).for_each(piece);
    }
}
