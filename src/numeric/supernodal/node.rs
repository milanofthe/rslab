//! Per-node machinery shared by the LDL^T and LU kernels: the cmod plan and
//! the global-to-local row map.

use super::Li;
use crate::error::RslabError;
use crate::numeric::gemm_tuning::KernelTuning;
use crate::numeric::settings::{Settings, ZeroPivotAction};
use crate::numeric::supernodal::panel::Layout;
use crate::scalar::Scalar;

#[derive(Clone, Copy)]
pub(crate) struct FactorCtx<'a, T> {
    pub sym: &'a crate::symbolic::SymbolicFactorization,
    pub inp: super::Input<'a, T>,
    pub sched: &'a super::LlSchedule,
    pub perturb_floor: Option<f64>,
    pub kt: KernelTuning<'a>,
}

impl<'a, T> FactorCtx<'a, T> {
    #[inline]
    pub(crate) fn start_node(
        &self,
        s: usize,
    ) -> Result<(&'a crate::symbolic::Supernode, usize, usize), RslabError> {
        self.kt.interrupted()?;
        let snode = &self.sym.supernodes[s];
        Ok((snode, snode.first_col, snode.ncol))
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(crate) unsafe fn gemm_sub_runs(
        base: *mut T,
        lay: Layout,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
        k: usize,
        (lhs, lhs_cs): (*const T, usize),
        rhs_for: impl Fn(usize) -> *const T,
        rhs_rs: usize,
    ) where
        T: Scalar,
    {
        let m = rows.len();
        for run in lay.runs(rows, cols) {
            crate::dense::gemm_backend::gemm(
                m,
                run.cols.len(),
                k,
                base.add(run.off),
                run.ld as isize,
                1,
                true,
                lhs,
                lhs_cs as isize,
                1,
                rhs_for(run.cols.start),
                1,
                rhs_rs as isize,
                T::one(),
                T::zero() - T::one(),
                false,
                false,
                false,
                gemm::Parallelism::None,
            );
        }
    }
}

pub(crate) fn static_pivot_floor<T: Scalar>(
    values: impl Iterator<Item = T>,
    opts: &Settings,
) -> Option<f64> {
    match opts.pivoting.on_zero_pivot {
        ZeroPivotAction::Fail => None,
        ZeroPivotAction::PerturbToEps { abs_floor } => Some(abs_floor.max(0.0)),
        ZeroPivotAction::ForceAccept => {
            let anorm = values.map(|v| v.magnitude()).fold(0.0, f64::max);
            Some(anorm.max(1.0) * f64::EPSILON)
        }
    }
}

#[inline]
pub(crate) fn accept_pivot<T: Scalar>(
    piv: T,
    k: usize,
    perturb_floor: Option<f64>,
    floors: &mut Vec<(usize, T)>,
) -> Result<T, RslabError> {
    match perturb_floor {
        Some(floor) if piv.magnitude() < floor => {
            let lifted = perturb_pivot(piv, floor);
            floors.push((k, lifted - piv));
            Ok(lifted)
        }
        None if piv == T::zero() => Err(RslabError::NumericallyRankDeficient),
        _ => Ok(piv),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(crate) unsafe fn gemm_outer<T: Scalar, const ROW_MAJOR: bool>(
    m: usize,
    n: usize,
    k: usize,
    dst: &mut Vec<T>,
    lhs: *const T,
    lhs_cs: usize,
    rhs: *const T,
    rhs_rs: usize,
) {
    crate::memory::grow(dst, m * n);
    let (dst_cs, dst_rs) = if ROW_MAJOR {
        (1, n as isize)
    } else {
        (m as isize, 1)
    };
    crate::dense::gemm_backend::gemm(
        m,
        n,
        k,
        dst.as_mut_ptr(),
        dst_cs,
        dst_rs,
        false,
        lhs,
        lhs_cs as isize,
        1,
        rhs,
        1,
        rhs_rs as isize,
        T::zero(),
        T::one(),
        false,
        false,
        false,
        gemm::Parallelism::None,
    );
}

pub(crate) fn gather_panel_cols<T: Scalar>(
    dst: &mut Vec<T>,
    buf: &[T],
    lay: Layout,
    kb: usize,
    ke: usize,
    mt: usize,
) {
    let pw = ke - kb;
    crate::memory::grow(dst, mt * pw);
    for q in 0..pw {
        for r in lay.runs(ke..ke + mt, kb + q..kb + q + 1) {
            let (r0, len) = (r.rows.start - ke, r.rows.len());
            dst[r0 + q * mt..r0 + len + q * mt].copy_from_slice(&buf[r.off..r.off + len]);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_row_weights(
    rows: &[Li],
    mut r: usize,
    (gloc, gloc_base): (&[Li], usize),
    ncol: usize,
    ncb: usize,
    nrb: usize,
    cb: usize,
    col_flops: usize,
    weight: &mut [f64],
) {
    while r < rows.len() {
        let rb = row_block(gloc[rows[r] as usize - gloc_base] as usize, ncol, ncb);
        let re = r + rows[r..].partition_point(|&g| {
            row_block(gloc[g as usize - gloc_base] as usize, ncol, ncb) == rb
        });
        weight[cb * nrb + rb] += ((re - r) * col_flops) as f64;
        r = re;
    }
}

pub(crate) fn unit_row_range(
    rb0: usize,
    rb1: usize,
    ncol: usize,
    ncb: usize,
    nrow: usize,
) -> (usize, usize) {
    (
        block_rows(rb0, ncol, ncb, nrow).0,
        block_rows(rb1 - 1, ncol, ncb, nrow).1,
    )
}

pub(crate) fn run_part_chunks(
    parts: [(usize, usize); 2],
    chunk_size: usize,
    par: bool,
    work: rspool::Work<'_>,
    f: impl Fn(usize, usize) + Sync + Send,
) {
    if par {
        let step = chunk_size.max(1);
        let chunks: Vec<(usize, usize)> = parts
            .iter()
            .flat_map(|&(p0, p1)| (p0..p1).step_by(step).map(move |t| (t, (t + step).min(p1))))
            .collect();
        rspool::ranges(chunks.len(), work, |r| {
            r.for_each(|q| f(chunks[q].0, chunks[q].1))
        });
    } else {
        for (p0, p1) in parts {
            if p1 > p0 {
                f(p0, p1);
            }
        }
    }
}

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

type LandingEntry = (usize, u32, u32, u32);
type UnitBounds = (usize, usize, usize, usize);
type UnitOp = (u32, u32, u32, u32, u32);

impl CmodPlan {
    pub(crate) fn symmetric<T: Scalar>(
        sym: &crate::symbolic::SymbolicFactorization,
        s: usize,
        sched: &super::LlSchedule,
        k: &crate::Kernels,
    ) -> Self {
        Self::new::<T>(
            sym,
            s,
            sched.updaters(s),
            |kk| {
                let nck = sym.supernodes[kk].ncol;
                let ok = &sched.rows(kk)[nck..];
                (nck, ok, ok)
            },
            false,
            k,
        )
    }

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

    pub(crate) fn compact_gloc(n: usize, first: usize, rows: &[Li]) -> Vec<Li> {
        let mut gloc = vec![Li::MAX; n - first];
        for (li, &g) in rows.iter().enumerate() {
            gloc[g as usize - first] = li as Li;
        }
        gloc
    }

    pub(crate) fn early_slots<D>(
        ns: usize,
        early_targets: &[usize],
    ) -> (
        Vec<u32>,
        Vec<(std::sync::atomic::AtomicBool, std::sync::OnceLock<D>)>,
    ) {
        let mut map = if early_targets.is_empty() {
            Vec::new()
        } else {
            vec![u32::MAX; ns]
        };
        for (ei, &s) in early_targets.iter().enumerate() {
            map[s] = ei as u32;
        }
        let slots = (0..early_targets.len())
            .map(|_| {
                (
                    std::sync::atomic::AtomicBool::new(false),
                    std::sync::OnceLock::new(),
                )
            })
            .collect();
        (map, slots)
    }

    pub(crate) fn get_or_try_init_early<D>(
        slot: &(std::sync::atomic::AtomicBool, std::sync::OnceLock<D>),
        init: impl FnOnce() -> D,
    ) -> Option<&D> {
        if let Some(front) = slot.1.get() {
            return Some(front);
        }
        if slot.0.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return None;
        }
        let _ = slot.1.set(init());
        slot.1.get()
    }

    pub(crate) fn build_unit_ops<'a>(
        spans: &[Span],
        rows_s: &[Li],
        row_list: impl Fn(usize) -> &'a [Li],
        (landing, by_cb, units): (&[LandingEntry], &[usize], &[UnitBounds]),
        (ncol, ncb, nrow): (usize, usize, usize),
        lower_tri: bool,
    ) -> Vec<Vec<UnitOp>> {
        let mut prev_strip = (usize::MAX, usize::MAX);
        let mut strip_ups: Vec<(u32, u32, u32)> = Vec::new();
        let mut out = Vec::with_capacity(units.len());
        for &(ca, ce, rb0, rb1) in units {
            if (ca, ce) != prev_strip {
                strip_ups = merge_updaters(&landing[by_cb[ca]..by_cb[ce]]);
                prev_strip = (ca, ce);
            }
            let (r0, r1) = super::unit_row_range(rb0, rb1, ncol, ncb, nrow);
            let diag = lower_tri && rb0 == ca;
            let mut ops = Vec::with_capacity(strip_ups.len());
            for &(si, q0, q1) in &strip_ups {
                let sp = spans[si as usize];
                let ok = row_list(sp.k);
                let start = if lower_tri { q0 as usize } else { sp.l.0 };
                let below = |r: usize| start + ok[start..].partition_point(|&g| g < rows_s[r]);
                let a = if diag || (!lower_tri && r0 == 0) {
                    start
                } else {
                    below(r0)
                };
                let b = if r1 == nrow { ok.len() } else { below(r1) };
                if b > a {
                    ops.push((si, q0, q1, a as u32, b as u32));
                }
            }
            out.push(ops);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_early_units<T: Scalar>(
        n_units: usize,
        cursors: &[std::sync::atomic::AtomicUsize],
        live: Option<(
            &[std::sync::atomic::AtomicBool],
            &[std::sync::atomic::AtomicBool],
            &std::sync::atomic::AtomicUsize,
        )>,
        unit_len: impl Fn(usize) -> usize + Sync,
        op_info: impl Fn(usize, usize) -> (usize, f64) + Sync,
        run_range: impl Fn(usize, usize, &dyn Fn(usize) -> bool) + Sync,
    ) {
        use std::sync::atomic::Ordering;
        if let Some((_, _, gate)) = live {
            if gate.load(Ordering::Relaxed) & 1 != 0 {
                return;
            }
        }
        let mut ready: Vec<(usize, usize)> = Vec::new();
        let mut ready_flops = 0.0f64;
        for (u, cur) in cursors.iter().enumerate().take(n_units) {
            if let Some((busy, _, _)) = live {
                if busy[u].load(Ordering::Relaxed) {
                    continue;
                }
            }
            let p = cur.load(if live.is_some() {
                Ordering::Acquire
            } else {
                Ordering::Relaxed
            });
            let len = unit_len(u);
            let mut q = p;
            while q < len {
                let (kk, fl) = op_info(u, q);
                if let Some((_, done, _)) = live {
                    if !done[kk].load(Ordering::Acquire) {
                        break;
                    }
                }
                ready_flops += fl;
                q += 1;
            }
            if q > p {
                ready.push((u, p));
            }
        }
        if ready.is_empty() {
            return;
        }
        let work = crate::dense::gemm_backend::gemm_work::<T>(ready_flops);
        work.run(ready.len(), &|idx: usize| {
            let (u, p0) = ready[idx];
            if let Some((busy, done, gate)) = live {
                if gate.load(Ordering::Relaxed) & 1 != 0 {
                    return;
                }
                if busy[u]
                    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                    .is_err()
                {
                    return;
                }
                struct BusyGuard<'a>(&'a std::sync::atomic::AtomicBool);
                impl Drop for BusyGuard<'_> {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let _bg = BusyGuard(&busy[u]);
                let p = cursors[u].load(Ordering::Acquire);
                let can_run = |q: usize| {
                    gate.load(Ordering::Relaxed) & 1 == 0
                        && done[op_info(u, q).0].load(Ordering::Acquire)
                };
                run_range(u, p, &can_run);
            } else {
                run_range(u, p0, &|_| true);
            }
        });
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
    use crate::constants::{PANEL_BLOCK, SCHUR_TILE, UPDATE_UNITS_PER_WORKER};
    let cw = c1.saturating_sub(c0);
    let est_flops = (cw as f64) * (mt.saturating_sub((c0 + c1) / 2) as f64) * (pw as f64);
    let work = crate::dense::gemm_backend::gemm_work::<T>(est_flops);
    let col_blocks = cw.div_ceil(PANEL_BLOCK).max(1);
    let est_pieces = (col_blocks * mt.div_ceil(PANEL_BLOCK)).max(1);
    let width = work.width(est_pieces);
    let par = allow_par && width > 1;
    let (tw, rb) = if par {
        let target_pieces = width * UPDATE_UNITS_PER_WORKER;
        let row_cuts = target_pieces.div_ceil(col_blocks).max(1);
        let rb = (mt.div_ceil(row_cuts).div_ceil(PANEL_BLOCK).max(1) * PANEL_BLOCK).min(SCHUR_TILE);
        (PANEL_BLOCK, rb)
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
                gemm_outer::<T, false>(
                    w,
                    w,
                    pw,
                    &mut diag,
                    g.as_ptr().add(a),
                    mt,
                    r.as_ptr().add(a),
                    r_ld,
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
