//! One supernode of the left-looking LU factorization: assembly, the updates
//! of its factored descendants (`cmod`, into both `L` and `U12`), the
//! delayed pivots its children pass, then the blocked panel LU with
//! threshold partial pivoting, which may delay pivots in turn (`delay`).

use super::delay::NodePivots;
use super::factor::LlEmit;
use super::structure::LuStructure;

use crate::constants::{LU_PANEL_NB, PANEL_BLOCK, SCHUR_TILE, TRSM_ROWS};
use crate::dense::gemm_backend::gemm_work;
use crate::error::RslabError;
use crate::numeric::gemm_tuning::panel_width;
use crate::numeric::supernodal::panel::{Layout, PanelScratch};
use crate::numeric::supernodal::{
    accept_pivot, accumulate_row_weights, gather_panel_cols, gemm_outer, run_part_chunks,
    schur_tiles, unit_row_range, Cells, FactorCtx, Gloc, Li, LlSchedule, PanelPtr, ScratchPool,
    Span,
};
use crate::scalar::Scalar;
use crate::symbolic::SymbolicFactorization;
use std::sync::atomic::Ordering;

pub(super) struct LuScratch<T> {
    rows: Vec<Li>,
    cols: Vec<Li>,
    xl: Vec<Li>,
    xu: Vec<Li>,
    col: Vec<T>,
    lupd: Vec<T>,
    uupd: Vec<T>,
    lb: Vec<usize>,
    ub: Vec<usize>,
    row_map: Vec<u32>,
}

impl<T> crate::memory::HeapBytes for LuScratch<T> {
    fn heap_bytes(&self) -> u64 {
        use crate::memory::vec_bytes as b;
        b(&self.rows)
            + b(&self.cols)
            + b(&self.xl)
            + b(&self.xu)
            + b(&self.col)
            + b(&self.lupd)
            + b(&self.uupd)
            + b(&self.lb)
            + b(&self.ub)
            + b(&self.row_map)
    }
}

impl<T> Default for LuScratch<T> {
    fn default() -> Self {
        LuScratch {
            rows: Vec::new(),
            cols: Vec::new(),
            xl: Vec::new(),
            xu: Vec::new(),
            col: Vec::new(),
            lupd: Vec::new(),
            uupd: Vec::new(),
            lb: Vec::new(),
            ub: Vec::new(),
            row_map: Vec::new(),
        }
    }
}

pub(super) struct LuPools<T> {
    pub(super) node: ScratchPool<LuScratch<T>>,
    pub(super) slab: ScratchPool<Vec<T>>,
    pub(super) finish: ScratchPool<PanelScratch<T>>,
    pub(super) pivots: std::sync::Mutex<Cells<NodePivots<T>>>,
}

/// A copy of a factor starts with scratch of its own, grown by its first
/// refactorization.
impl<T> Clone for LuPools<T> {
    fn clone(&self) -> Self {
        Self::new()
    }
}

impl<T> LuPools<T> {
    pub(super) fn new() -> Self {
        LuPools {
            node: ScratchPool::new(),
            slab: ScratchPool::new(),
            finish: ScratchPool::new(),
            pivots: Default::default(),
        }
    }
}

static ROW_PASS_RATE: crate::parallel::ScalarRates =
    crate::parallel::ScalarRates::new(crate::constants::SCAN_NS_PER_ENTRY);

fn row_pass<T: Scalar>(ops: usize) -> rspool::Work<'static> {
    rspool::Work::of(ops as f64, ROW_PASS_RATE.of::<T>())
}

pub(super) fn deep_update<T: Scalar>(
    lrect: &[T],
    ld: usize,
    kb: usize,
    u: &[T],
    x: &mut [T],
    want: bool,
    par: bool,
) -> f64 {
    use std::sync::atomic::AtomicU64;
    let run = crate::constants::LU_DEEP_ROWS;
    let apply = |r0: usize, xs: &mut [T]| -> f64 {
        let mut top = 0.0f64;
        for (q, chunk) in xs.chunks_mut(run).enumerate() {
            let at = r0 + q * run;
            for (jj, &uj) in u.iter().enumerate() {
                if uj != T::zero() {
                    let lj = &lrect[(kb + jj) * ld + at..(kb + jj) * ld + at + chunk.len()];
                    for (v, &l) in chunk.iter_mut().zip(lj) {
                        *v = *v - l * uj;
                    }
                }
            }
            if want {
                top = chunk.iter().map(|v| v.magnitude_sq()).fold(top, f64::max);
            }
        }
        top
    };
    if par {
        let top = AtomicU64::new(0);
        let work = row_pass::<T>(x.len() * u.len().max(1));
        rspool::chunks_mut(x, run, work, |i, xs| {
            let top_of_run = apply(i * run, xs);
            debug_assert!(top_of_run.is_sign_positive());
            top.fetch_max(top_of_run.to_bits(), Ordering::Relaxed);
        });
        f64::from_bits(top.into_inner())
    } else {
        apply(0, x)
    }
}

pub(super) fn deep_scale<T: Scalar>(x: &mut [T], pinv: T, par: bool) {
    if par {
        let work = row_pass::<T>(x.len());
        rspool::chunks_mut(x, 1, work, |_, xs| {
            xs.iter_mut().for_each(|v| *v = *v * pinv)
        });
    } else {
        x.iter_mut().for_each(|v| *v = *v * pinv);
    }
}

struct UpdaterBlock<'a, T> {
    nck: usize,
    ol: &'a [Li],
    ou: &'a [Li],
    lk: &'a [T],
    uk: &'a [T],
}

#[inline(always)]
unsafe fn run_cmod_gemm<T: Scalar, const ROW_MAJOR: bool>(
    u: &UpdaterBlock<'_, T>,
    (r0, r1): (usize, usize),
    (c0, c1): (usize, usize),
    buf: &mut Vec<T>,
) -> Option<(usize, usize)> {
    let (m, n) = (r1 - r0, c1 - c0);
    if m == 0 || n == 0 {
        return None;
    }
    gemm_outer::<T, ROW_MAJOR>(
        m,
        n,
        u.nck,
        buf,
        u.lk.as_ptr().add(r0),
        u.ol.len(),
        u.uk.as_ptr().add(c0),
        u.ou.len(),
    );
    Some((m, n))
}

struct LuFront<'a, T> {
    front: Front<'a>,
    lp: PanelPtr<T>,
    up: PanelPtr<T>,
    urect: usize,
    cn_u: usize,
    nfs: usize,
    first: usize,
    gloc: &'a Gloc<'a>,
    gloc_u: &'a Gloc<'a>,
}

impl<T: Scalar> LuFront<'_, T> {
    #[inline]
    unsafe fn update_l(
        &self,
        u: &UpdaterBlock<'_, T>,
        rows: (usize, usize),
        cols: (usize, usize),
        lupd: &mut Vec<T>,
        row_map: &mut Vec<u32>,
    ) {
        if let Some((mrows, npk)) = run_cmod_gemm::<T, false>(u, rows, cols, lupd) {
            scatter(
                &self.front,
                (self.lp.get(), self.up.get()),
                &lupd[..mrows * npk],
                (mrows, npk),
                |i| self.gloc[u.ol[rows.0 + i] as usize] as usize,
                |jj| u.ou[cols.0 + jj] as usize - self.first,
                row_map,
            );
        }
    }

    #[inline]
    unsafe fn update_u(
        &self,
        u: &UpdaterBlock<'_, T>,
        rows: (usize, usize),
        cols: (usize, usize),
        uupd: &mut Vec<T>,
    ) {
        if let Some((npk, ntr)) = run_cmod_gemm::<T, true>(u, rows, cols, uupd) {
            for i in 0..npk {
                let row_off = self.urect + (u.ol[rows.0 + i] as usize - self.first) * self.cn_u;
                let urow = &uupd[i * ntr..(i + 1) * ntr];
                for (jj, &val) in urow.iter().enumerate() {
                    let lt = self.gloc_u[u.ou[cols.0 + jj] as usize] as usize;
                    let d = self.up.get().add(row_off + lt - self.nfs);
                    *d = *d - val;
                }
            }
        }
    }
}

#[inline]
fn span_dims(sp: Span, ml: usize, mu: usize) -> (usize, usize, usize, usize) {
    (ml - sp.l.0, sp.u.1 - sp.u.0, sp.l.1 - sp.l.0, mu - sp.u.1)
}

#[inline]
fn is_scalar_update(dims: (usize, usize, usize, usize), nck: usize, gate: usize) -> bool {
    (dims.0 * dims.1 + dims.2 * dims.3) * nck < gate
}

#[inline(always)]
unsafe fn scalar_cmod_block<T: Scalar>(
    u: &UpdaterBlock<'_, T>,
    (r0, r1): (usize, usize),
    (c0, c1): (usize, usize),
    row_of: impl Fn(usize) -> usize,
    col_of: impl Fn(usize) -> usize,
    at: impl Fn(usize, usize) -> *mut T,
) {
    let (ml, mu) = (u.ol.len(), u.ou.len());
    for jj in 0..c1 - c0 {
        let tc = col_of(u.ou[c0 + jj] as usize);
        for i in 0..r1 - r0 {
            let mut acc = T::zero();
            for ck in 0..u.nck {
                acc = acc + u.lk[r0 + i + ck * ml] * u.uk[ck * mu + c0 + jj];
            }
            let d = at(row_of(u.ol[r0 + i] as usize), tc);
            *d = *d - acc;
        }
    }
}

pub(super) fn lu_ll_factor_node<T: Scalar>(
    ctx: FactorCtx<'_, T>,
    s: usize,
    st: &LuStructure,
    pools: &LuPools<T>,
    emit: &LlEmit<T>,
) -> Result<(), RslabError> {
    let (snode, first, ncol) = ctx.start_node(s)?;
    let (sym, sched, kt) = (ctx.sym, ctx.sched, ctx.kt);
    let last = first + ncol;
    let n = sym.n;
    // SAFETY: a factored supernode's record is written once, before its
    // consumers (the ancestors, this node among them) start.
    let done = |k: usize| unsafe { emit.pivots.get(k) };
    let view = |k: usize| done(k).off(st, k, sym.supernodes[k].ncol);
    let d_in: usize = snode.children.iter().map(|&c| done(c).passed()).sum();
    let nfs = ncol + d_in;
    let mut lent = pools.node.take();
    let LuScratch {
        rows,
        cols,
        xl,
        xu,
        col,
        lupd,
        uupd,
        lb,
        ub,
        row_map,
    } = &mut *lent;
    xl.clear();
    xu.clear();
    fn past(v: &[Li], last: usize) -> impl Iterator<Item = Li> + '_ {
        v.iter().copied().filter(move |&g| g as usize >= last)
    }
    for &c in &snode.children {
        if done(c).passed() > 0 {
            let (_, olc, ouc) = view(c);
            xl.extend(past(olc, last));
            xu.extend(past(ouc, last));
        }
    }
    for &k in sched.updaters(s) {
        let k = k as usize;
        if done(k).extras {
            let (_, olk, ouk) = view(k);
            if LuStructure::hits(ouk, first, last) {
                xl.extend(past(olk, last));
            }
            if LuStructure::hits(olk, first, last) {
                xu.extend(past(ouk, last));
            }
        }
    }
    let (st_l, st_u) = (&st.rows_l(s)[ncol..], &st.cols_u(s)[ncol..]);
    let mut extras = false;
    for (x, own) in [(&mut *xl, st_l), (&mut *xu, st_u)] {
        if !x.is_empty() {
            x.extend_from_slice(own);
            x.sort_unstable();
            x.dedup();
            extras |= x.len() > own.len();
        }
    }
    let off_l: &[Li] = if xl.len() > st_l.len() { xl } else { st_l };
    let off_u: &[Li] = if xu.len() > st_u.len() { xu } else { st_u };
    let (cn_l, cn_u) = (off_l.len(), off_u.len());
    let (nrow_l, nrow_u) = (nfs + cn_l, nfs + cn_u);
    rows.clear();
    cols.clear();
    rows.extend((first..last).map(|g| g as Li));
    cols.extend((first..last).map(|g| g as Li));
    for &c in &snode.children {
        let pc = done(c);
        rows.extend_from_slice(&pc.rows[pc.npiv..]);
        cols.extend_from_slice(&pc.cols[pc.npiv..]);
    }
    rows.extend_from_slice(off_l);
    cols.extend_from_slice(off_u);
    let front = Front::new(Layout::new(nfs, cn_l), Layout::new(nfs, cn_u), lb, ub);
    // SAFETY: this task owns supernode `s`; nobody reads its slots before the
    // node is done (its ancestors start after it).
    let (lbuf, ut): (&mut [T], &mut [T]) = unsafe {
        let rows_past_pivots = |nrow: usize| if emit.delays { nrow } else { nrow - nfs };
        match (
            emit.l_arena
                .claim(s, front.l.len(), rows_past_pivots(nrow_l)),
            emit.u_arena
                .claim(s, front.u.len(), rows_past_pivots(nrow_u)),
        ) {
            (Some(l), Some(u)) => (l, u),
            _ => {
                emit.overflowed.store(true, Ordering::Release);
                return Err(RslabError::InvalidInput(
                    "delayed pivots exceed their allowance".to_string(),
                ));
            }
        }
    };
    debug_assert!(lbuf.len() == front.l.len() && ut.len() == front.u.len());
    let (lp, up) = (PanelPtr(lbuf.as_mut_ptr()), PanelPtr(ut.as_mut_ptr()));
    // SAFETY: `(i, j)` is an entry of this node's slots, which this task
    // alone writes, the pieces of a section at disjoint entries.
    let at = |i: usize, j: usize| -> *mut T { unsafe { front.ptr(lp.get(), up.get(), i, j) } };
    let urect = front.u.rect();

    let updater = |k: usize| {
        let (nck, ol, ou) = done(k).off(st, k, sym.supernodes[k].ncol);
        // SAFETY: `k` is a factored descendant of `s`; its slots are published
        // and never written again.
        let (lk, uk): (&[T], &[T]) = unsafe { (emit.l_arena.slot(k), emit.u_arena.slot(k)) };
        let (rl, ru) = (
            Layout::new(nck, ol.len()).rect(),
            Layout::new(nck, ou.len()).rect(),
        );
        UpdaterBlock {
            nck,
            ol,
            ou,
            lk: &lk[rl..],
            uk: &uk[ru..],
        }
    };
    {
        let gloc = Gloc::new(n, rows);
        let gloc_u = Gloc::second(n, cols);
        let lf = LuFront {
            front,
            lp,
            up,
            urect,
            cn_u,
            nfs,
            first,
            gloc: &gloc,
            gloc_u: &gloc_u,
        };
        for p in 0..ncol {
            let c = first + p;
            for (g, v) in ctx.inp.col(c) {
                debug_assert!(gloc[g] != Li::MAX, "entry outside the L structure");
                // SAFETY: an entry of the front.
                unsafe {
                    let e = at(gloc[g] as usize, p);
                    *e = *e + v;
                }
            }
            for (g, v) in ctx.inp.row(c) {
                debug_assert!(gloc_u[g] != Li::MAX, "entry outside the U structure");
                // SAFETY: an entry of the front.
                unsafe {
                    let e = at(p, gloc_u[g] as usize);
                    *e = *e + v;
                }
            }
        }
        // https://github.com/milanofthe/rslab/issues/288
        let plan = crate::numeric::supernodal::CmodPlan::new::<T>(
            sym,
            s,
            sched.updaters(s),
            |k| done(k).off(st, k, sym.supernodes[k].ncol),
            true,
            &kt.k,
        );
        let _cmod = rsprobe::scope!(TRACE, "cmod");
        let (spans, tiled) = (&plan.spans, plan.forks);

        if tiled {
            let rows_ref = &rows[..];
            let nb = PANEL_BLOCK;
            let (ncb, nub) = (ncol.div_ceil(nb), cn_u.div_ceil(nb));
            let nrb = ncb + (nrow_l - ncol).div_ceil(nb);
            let sorted_rows = d_in == 0 && spans.iter().all(|sp| done(sp.k).passed() == 0);
            let mut wl_2d = vec![0.0f64; if sorted_rows { ncb * nrb } else { ncb }];
            let mut wu = vec![0.0f64; nub];
            let mut landing_l: Vec<(usize, u32, u32, u32)> = Vec::new();
            let mut landing_u: Vec<(usize, u32, u32, u32)> = Vec::new();
            for (si, sp) in spans.iter().enumerate() {
                let ub = updater(sp.k);
                let (nck, ol, ou) = (ub.nck, ub.ol, ub.ou);
                let ((p0l, p1l), (p0u, p1u)) = (sp.l, sp.u);
                let mut c = p0u;
                while c < p1u {
                    let cb = (ou[c] as usize - first) / nb;
                    let ce = c + ou[c..p1u].partition_point(|&g| (g as usize - first) / nb == cb);
                    landing_l.push((cb, si as u32, c as u32, ce as u32));
                    if sorted_rows {
                        accumulate_row_weights(
                            ol,
                            p0l,
                            &gloc,
                            ncol,
                            ncb,
                            nrb,
                            cb,
                            (ce - c) * nck,
                            &mut wl_2d,
                        );
                    } else {
                        wl_2d[cb] += ((ce - c) * (ol.len() - p0l) * nck) as f64;
                    }
                    c = ce;
                }
                if p1l > p0l && cn_u > 0 {
                    let mut u = p1u;
                    while u < ou.len() {
                        let ub_i = (gloc_u[ou[u] as usize] as usize - nfs) / nb;
                        let ue = u + ou[u..]
                            .partition_point(|&g| (gloc_u[g as usize] as usize - nfs) / nb == ub_i);
                        landing_u.push((ub_i, si as u32, u as u32, ue as u32));
                        wu[ub_i] += ((p1l - p0l) * (ue - u) * nck) as f64;
                        u = ue;
                    }
                }
            }
            let by_cb = crate::numeric::supernodal::index_landing(&mut landing_l, ncb);
            let by_ub = crate::numeric::supernodal::index_landing(&mut landing_u, nub);
            let widest = (SCHUR_TILE / nb).max(1);
            let lflops: f64 = wl_2d.iter().sum();
            let uflops: f64 = wu.iter().sum();
            let total_work = gemm_work::<T>(lflops + uflops);
            let width = total_work
                .width((ncb * nrb + nub).max(1))
                .min(kt.workers.max(1));
            let lshare = crate::numeric::supernodal::unit_share(lflops, width);
            let lunits = if sorted_rows {
                crate::numeric::supernodal::cut_2d(&wl_2d, ncb, nrb, lshare, widest, false)
            } else {
                crate::numeric::supernodal::cut(&wl_2d, lshare, widest, 0)
                    .into_iter()
                    .map(|(ca, ce)| (ca, ce, 0, nrb))
                    .collect()
            };
            let uunits = if cn_u > 0 {
                let ushare = crate::numeric::supernodal::unit_share(uflops, width);
                crate::numeric::supernodal::cut(&wu, ushare, widest, 0)
            } else {
                Vec::new()
            };
            let nl = lunits.len();
            let block = |idx: usize| {
                if idx < nl {
                    let (ca, ce, rb0, rb1) = lunits[idx];
                    let ups = crate::numeric::supernodal::merge_updaters(
                        &landing_l[by_cb[ca]..by_cb[ce]],
                    );
                    let (r0, r1) = if sorted_rows {
                        unit_row_range(rb0, rb1, ncol, ncb, nrow_l)
                    } else {
                        (0, nrow_l)
                    };
                    let mut lupd = pools.slab.take();
                    let mut rmap = Vec::new();
                    for &(si, q0, q1) in &ups {
                        let sp = spans[si as usize];
                        let (q0, q1) = (q0 as usize, q1 as usize);
                        let u = updater(sp.k);
                        let p0l = sp.l.0;
                        let (a, b) = if sorted_rows {
                            let a = if r0 == 0 {
                                p0l
                            } else {
                                p0l + u.ol[p0l..].partition_point(|&g| g < rows_ref[r0])
                            };
                            let b = if r1 == nrow_l {
                                u.ol.len()
                            } else {
                                p0l + u.ol[p0l..].partition_point(|&g| g < rows_ref[r1])
                            };
                            (a, b)
                        } else {
                            (p0l, u.ol.len())
                        };
                        // SAFETY: lhs/rhs/dst pairwise disjoint; target entries belong to this block.
                        unsafe { lf.update_l(&u, (a, b), (q0, q1), &mut lupd, &mut rmap) };
                    }
                } else {
                    let u = idx - nl;
                    let (ua, ue) = uunits[u];
                    let ups = crate::numeric::supernodal::merge_updaters(
                        &landing_u[by_ub[ua]..by_ub[ue]],
                    );
                    let mut uupd = pools.slab.take();
                    for &(si, t0, t1) in &ups {
                        let sp = spans[si as usize];
                        let ub = updater(sp.k);
                        // SAFETY: lhs/rhs/dst pairwise disjoint; target columns lie in this run.
                        unsafe { lf.update_u(&ub, sp.l, (t0 as usize, t1 as usize), &mut uupd) };
                    }
                }
            };
            total_work.run(nl + uunits.len(), &block);
        }

        for sp in spans.iter().filter(|_| !tiled) {
            let ub = updater(sp.k);
            let ((p0l, p1l), (p0u, p1u)) = (sp.l, sp.u);
            let dims = span_dims(*sp, ub.ol.len(), ub.ou.len());
            if is_scalar_update(dims, ub.nck, kt.k.scalar_gate) {
                // SAFETY: entries of the front.
                unsafe {
                    scalar_cmod_block(
                        &ub,
                        (p0l, ub.ol.len()),
                        (p0u, p1u),
                        |g| gloc[g] as usize,
                        |g| g - first,
                        at,
                    );
                    scalar_cmod_block(
                        &ub,
                        (p0l, p1l),
                        (p1u, ub.ou.len()),
                        |g| g - first,
                        |g| gloc_u[g] as usize,
                        at,
                    );
                }
                continue;
            }
            // SAFETY: lhs/rhs/dst pairwise disjoint; target entries belong to this front.
            unsafe {
                lf.update_l(&ub, (p0l, ub.ol.len()), (p0u, p1u), lupd, row_map);
                lf.update_u(&ub, (p0l, p1l), (p1u, ub.ou.len()), uupd);
            }
        }

        let add_passed = |outer: &[Li],
                          inner: &[Li],
                          vals: &[T],
                          outer_map: &Gloc<'_>,
                          inner_map: &Gloc<'_>,
                          transpose: bool| {
            let stride = inner.len();
            for (k, &go) in outer.iter().enumerate() {
                let ko = outer_map[go as usize] as usize;
                for (&gi, &v) in inner.iter().zip(&vals[k * stride..(k + 1) * stride]) {
                    debug_assert!(
                        inner_map[gi as usize] != Li::MAX,
                        "delayed index outside the front"
                    );
                    let ki = inner_map[gi as usize] as usize;
                    // SAFETY: an entry of the front.
                    unsafe {
                        let d = if transpose { at(ko, ki) } else { at(ki, ko) };
                        *d = *d + v;
                    }
                }
            }
        };
        for &c in &snode.children {
            let pc = done(c);
            let passed = pc.passed();
            if passed == 0 {
                continue;
            }
            let (npc, olc, ouc) = pc.off(st, c, sym.supernodes[c].ncol);
            add_passed(&pc.cols[npc..], olc, &pc.passed_cols, &gloc_u, &gloc, false);
            add_passed(
                &pc.rows[npc..],
                &ouc[passed..],
                &pc.passed_rows,
                &gloc,
                &gloc_u,
                true,
            );
        }
    }

    let _pivot = rsprobe::scope!(TRACE, "pivot");
    let nb_cdiv = panel_width(LU_PANEL_NB, nfs);
    let allow_par = kt.k.par_cdiv != usize::MAX && kt.k.fork_min_flops != usize::MAX;
    let deep_par = allow_par
        && row_pass::<T>(cn_l * nb_cdiv)
            .width(cn_l.div_ceil(crate::constants::LU_DEEP_ROWS).max(1))
            > 1;
    let thresh_sq = kt.pivot_threshold * kt.pivot_threshold;
    let may_delay = emit.delays && sched.parent[s] != usize::MAX;
    let (mut forced, mut floors) = (0usize, Vec::<(usize, T)>::new());
    let lrect = front.l.rect();
    let (mut npiv, mut live) = (0usize, nfs);
    while npiv < live {
        debug_assert!(live <= nfs);
        kt.interrupted()?;
        let kb = npiv;
        {
            let _panel = rsprobe::scope!(TRACE, "panel");
            // https://github.com/milanofthe/rslab/issues/288
            while npiv < live && npiv - kb < nb_cdiv {
                let k = npiv;
                col.clear();
                // SAFETY: entries of the front.
                col.extend((kb..k).map(|i| unsafe { *at(i, k) }));
                let dk = front.l.at(k, k);
                col.extend_from_slice(&lbuf[dk..dk + nfs - k]);
                if may_delay {
                    col.extend_from_slice(&lbuf[lrect + k * cn_l..lrect + (k + 1) * cn_l]);
                }
                let (stable, p, best, deep) = {
                    let (ldiag, lrect_s) = lbuf.split_at_mut(lrect);
                    let (before, rest) = lrect_s.split_at_mut(k * cn_l);
                    let (fs, offb) = col.split_at_mut(nfs - kb);
                    let offb = if may_delay { offb } else { &mut rest[..cn_l] };
                    for j in kb..k {
                        let u = fs[j - kb];
                        if u != T::zero() {
                            let l0 = front.l.at(j + 1, j);
                            let lj = &ldiag[l0..l0 + nfs - j - 1];
                            for (v, &l) in fs[j + 1 - kb..].iter_mut().zip(lj) {
                                *v = *v - l * u;
                            }
                        }
                    }
                    // https://github.com/milanofthe/rslab/issues/288
                    let want = thresh_sq > 0.0;
                    let deep = deep_update(before, cn_l, kb, &fs[..k - kb], offb, want, deep_par);
                    let cand = &fs[k - kb..];
                    let (mut p, mut best) = (0, cand[0].magnitude_sq());
                    if want {
                        for (i, v) in cand.iter().enumerate().skip(1) {
                            let m = v.magnitude_sq();
                            if m > best {
                                best = m;
                                p = i;
                            }
                        }
                    }
                    (best >= thresh_sq * deep, p, best, deep)
                };
                let mut piv_row = k;
                if thresh_sq > 0.0 {
                    if !stable {
                        if may_delay {
                            live -= 1;
                            for i in 0..nrow_l {
                                // SAFETY: entries of the front.
                                unsafe { std::ptr::swap(at(i, k), at(i, live)) };
                            }
                            cols.swap(k, live);
                            continue;
                        }
                        forced += 1;
                    }
                    let reference = if stable { best.max(deep) } else { best };
                    if p != 0 && col[k - kb].magnitude_sq() < thresh_sq * reference {
                        piv_row = k + p;
                    }
                }
                for (i, &v) in (kb..k).zip(col.iter()) {
                    // SAFETY: an entry of the front.
                    unsafe { *at(i, k) = v };
                }
                let dk = front.l.at(k, k);
                lbuf[dk..dk + nfs - k].copy_from_slice(&col[k - kb..nfs - kb]);
                if may_delay {
                    lbuf[lrect + k * cn_l..lrect + (k + 1) * cn_l]
                        .copy_from_slice(&col[nfs - kb..]);
                }
                if piv_row != k {
                    for c in 0..nrow_u {
                        // SAFETY: entries of the front.
                        unsafe { std::ptr::swap(at(k, c), at(piv_row, c)) };
                    }
                    rows.swap(k, piv_row);
                }
                let piv = accept_pivot(lbuf[dk], k, ctx.perturb_floor, &mut floors)?;
                lbuf[dk] = piv;
                let pinv = piv.recip();
                lbuf[dk + 1..dk + nfs - k]
                    .iter_mut()
                    .for_each(|v| *v = *v * pinv);
                deep_scale(
                    &mut lbuf[lrect + k * cn_l..lrect + (k + 1) * cn_l],
                    pinv,
                    deep_par,
                );
                npiv += 1;
            }
        }
        let ke = npiv;
        let pw = ke - kb;
        if pw == 0 {
            continue;
        }
        let _update = rsprobe::scope!(TRACE, "schur");
        let arch = pulp::Arch::new();
        let trsm = |t0: usize, t1: usize| {
            struct TrsmChunk<'a, T> {
                lbuf: &'a [T],
                l_lay: Layout,
                u_base: PanelPtr<T>,
                u_lay: Layout,
                kb: usize,
                ke: usize,
                t0: usize,
                t1: usize,
            }
            impl<T: Scalar> pulp::WithSimd for TrsmChunk<'_, T> {
                type Output = ();
                #[inline(always)]
                fn with_simd<S: pulp::Simd>(self, _: S) {
                    let Self {
                        lbuf,
                        l_lay,
                        u_base,
                        u_lay,
                        kb,
                        ke,
                        t0,
                        t1,
                    } = self;
                    let len = t1 - t0;
                    for r in (kb + 1)..ke {
                        let xr = unsafe {
                            std::slice::from_raw_parts_mut(u_base.get().add(u_lay.at(t0, r)), len)
                        };
                        for i in kb..r {
                            let l = lbuf[l_lay.at(r, i)];
                            // SAFETY: rows `r != i` of `U`, the caller's columns
                            // `[t0, t1)`, all in one part of `ut`.
                            let xi = unsafe {
                                std::slice::from_raw_parts(u_base.get().add(u_lay.at(t0, i)), len)
                            };
                            for (d, &s) in xr.iter_mut().zip(xi) {
                                *d = *d - l * s;
                            }
                        }
                    }
                }
            }
            arch.dispatch(TrsmChunk {
                lbuf,
                l_lay: front.l,
                u_base: up,
                u_lay: front.u,
                kb,
                ke,
                t0,
                t1,
            });
        };
        let parts = [(ke, nfs), (nfs.max(ke), nrow_u)];
        let trsm_work = row_pass::<T>((nrow_u - ke) * pw * pw / 2);
        let trsm_runs = parts
            .iter()
            .map(|&(p0, p1)| p1.saturating_sub(p0).div_ceil(TRSM_ROWS))
            .sum::<usize>();
        let trsm_par = allow_par && trsm_runs > 1 && trsm_work.width(trsm_runs) > 1;
        run_part_chunks(parts, TRSM_ROWS, trsm_par, trsm_work, trsm);
        let (mt_l, mt_u, cw) = (nrow_l - ke, nrow_u - ke, nfs - ke);
        if cw > 0 {
            gather_panel_cols(lupd, lbuf, front.l, kb, ke, mt_l);
            gather_panel_cols(uupd, ut, front.u, kb, ke, mt_u);
            let schur_l = || unsafe {
                schur_tiles(
                    lp.get(),
                    front.l,
                    ke,
                    mt_l,
                    pw,
                    &lupd[..],
                    (&uupd[..], mt_u),
                    (0, cw),
                    allow_par,
                    &pools.slab,
                );
            };
            let schur_u = || unsafe {
                schur_tiles(
                    up.get(),
                    front.u,
                    ke,
                    mt_u,
                    pw,
                    &uupd[..],
                    (&lupd[..], mt_l),
                    (0, cw),
                    allow_par,
                    &pools.slab,
                );
            };
            let schur_work = gemm_work::<T>(((mt_l + mt_u) as f64) * (cw as f64) * (pw as f64));
            if allow_par && schur_work.width(2) > 1 {
                rspool::join(schur_work, schur_l, schur_u);
            } else {
                schur_l();
                schur_u();
            }
        }
    }
    if !floors.is_empty() {
        let mut all = emit.floors.lock().unwrap_or_else(|e| e.into_inner());
        all.extend(floors.into_iter().map(|(k, delta)| (s, k, delta)));
    }
    let own_lists = npiv < nfs || extras;
    // SAFETY: each supernode's record is written by its own task, once,
    // before any reader.
    let pv: &mut NodePivots<T> = unsafe { emit.pivots.get_mut(s) };
    let fill = |v: &mut Vec<Li>, from: &[Li]| {
        v.clear();
        v.extend_from_slice(from);
    };
    pv.npiv = npiv;
    fill(&mut pv.rows, &rows[..nfs]);
    fill(&mut pv.cols, &cols[..nfs]);
    fill(&mut pv.off_l, if own_lists { &rows[npiv..] } else { &[] });
    fill(&mut pv.off_u, if own_lists { &cols[npiv..] } else { &[] });
    pv.extras = extras;
    pv.forced = forced;
    pv.passed_cols.clear();
    pv.passed_rows.clear();
    if npiv < nfs {
        for j in npiv..nfs {
            // SAFETY: entries of the front.
            pv.passed_cols
                .extend((npiv..nrow_l).map(|i| unsafe { *at(i, j) }));
        }
        for i in npiv..nfs {
            // SAFETY: entries of the front.
            pv.passed_rows
                .extend((nfs..nrow_u).map(|t| unsafe { *at(i, t) }));
        }
        let mut tmp = pools.slab.take();
        for (buf, from, m) in [(&mut *lbuf, front.l, nrow_l), (&mut *ut, front.u, nrow_u)] {
            tmp.clear();
            tmp.extend_from_slice(buf);
            relayout(&tmp, from, buf, Layout::new(npiv, m - npiv));
        }
    }
    if !emit.delays {
        // SAFETY: this node's own indices.
        unsafe { emit.place(s, emit.e_offset[s]) };
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Front<'a> {
    l: Layout,
    u: Layout,
    lb: &'a [usize],
    ub: &'a [usize],
}

impl<'a> Front<'a> {
    fn new(l: Layout, u: Layout, lb: &'a mut Vec<usize>, ub: &'a mut Vec<usize>) -> Self {
        lb.clear();
        lb.extend((0..l.w).map(|j| l.at(j, j) - j));
        ub.clear();
        ub.extend((0..u.w).map(|j| u.at(j, j) - j));
        Front { l, u, lb, ub }
    }

    #[inline]
    unsafe fn ptr<T>(&self, lp: *mut T, up: *mut T, i: usize, j: usize) -> *mut T {
        let nfs = self.l.w;
        if i >= j {
            if i < nfs {
                debug_assert_eq!(self.lb[j] + i, self.l.at(i, j));
                lp.add(self.lb[j] + i)
            } else {
                lp.add(self.l.rect() + j * self.l.m + i - nfs)
            }
        } else if j < nfs {
            debug_assert_eq!(self.ub[i] + j, self.u.at(j, i));
            up.add(self.ub[i] + j)
        } else {
            up.add(self.u.rect() + i * self.u.m + j - nfs)
        }
    }
}

unsafe fn scatter<T: Scalar>(
    front: &Front<'_>,
    (lp, up): (*mut T, *mut T),
    upd: &[T],
    (m, n): (usize, usize),
    row: impl Fn(usize) -> usize,
    col: impl Fn(usize) -> usize,
    row_map: &mut Vec<u32>,
) {
    let nfs = front.l.w;
    row_map.clear();
    row_map.extend((0..m).map(|i| row(i) as u32));
    for j in 0..n {
        let c = col(j);
        debug_assert!(c < nfs);
        let (ld, lr) = (front.lb[c], front.l.rect() + c * front.l.m - nfs);
        let u = &upd[j * m..(j + 1) * m];
        for (i, &v) in u.iter().enumerate() {
            let r = row_map[i] as usize;
            let d = if r >= nfs {
                lp.add(lr + r)
            } else if r >= c {
                lp.add(ld + r)
            } else {
                up.add(front.ub[r] + c)
            };
            *d = *d - v;
        }
    }
}

fn relayout<T: Copy>(src: &[T], from: Layout, dst: &mut [T], to: Layout) {
    debug_assert!(to.w <= from.w && to.w + to.m == from.w + from.m);
    for j in 0..to.w {
        let jb = j / crate::constants::PANEL_BLOCK * crate::constants::PANEL_BLOCK;
        for i in jb..to.w + to.m {
            dst[to.at(i, j)] = src[from.at(i, j)];
        }
    }
}

pub(super) fn lu_node_scratch<T: Scalar>(
    s: usize,
    sym: &SymbolicFactorization,
    sched: &LlSchedule,
    st: &LuStructure,
    k: &crate::Kernels,
    workers: usize,
) -> u64 {
    use crate::memory::grown;
    let vb = std::mem::size_of::<T>();
    let (first, ncol) = (sym.supernodes[s].first_col, sym.supernodes[s].ncol);
    let cols_u = st.cols_u(s);
    let (nrow_l, cn_u) = (st.rows_l(s).len(), cols_u.len() - ncol);
    let nb = panel_width(LU_PANEL_NB, ncol);
    let lists = (nrow_l + cols_u.len()) * std::mem::size_of::<Li>();
    let tile = PANEL_BLOCK.max(SCHUR_TILE).min(ncol);
    let cdiv = (nrow_l + (nrow_l + cols_u.len()) * nb + tile * tile * workers.max(1)) * vb + lists;
    let updater = |kk: usize| {
        let nck = sym.supernodes[kk].ncol;
        (nck, &st.rows_l(kk)[nck..], &st.cols_u(kk)[nck..])
    };
    let plan = crate::numeric::supernodal::CmodPlan::new::<T>(
        sym,
        s,
        sched.updaters(s),
        updater,
        true,
        k,
    );
    let workers = workers.max(1);
    if plan.forks {
        let tw = (SCHUR_TILE / PANEL_BLOCK).max(1) * PANEL_BLOCK;
        let slabs = ncol.div_ceil(tw);
        let mut worst_l = 0;
        for ti in 0..slabs {
            let (c0, c1) = (ti * tw, (ti * tw + tw).min(ncol));
            let mut lupd = 0;
            for sp in &plan.spans {
                let (_, ol, ou) = updater(sp.k);
                let (p0l, (p0u, p1u)) = (sp.l.0, sp.u);
                let q0 = p0u + ou[p0u..p1u].partition_point(|&g| (g as usize) < first + c0);
                let q1 = p0u + ou[p0u..p1u].partition_point(|&g| (g as usize) < first + c1);
                lupd = grown(lupd, (ol.len() - p0l) * (q1 - q0));
            }
            worst_l = worst_l.max(lupd);
        }
        let tile_u = tw;
        let runs = cn_u.div_ceil(tile_u);
        let mut worst_u = 0;
        for ti in 0..runs {
            let (u0, u1) = (ti * tile_u, (ti * tile_u + tile_u).min(cn_u));
            let g0 = cols_u[ncol + u0];
            let g1 = cols_u.get(ncol + u1).copied().unwrap_or(Li::MAX);
            let mut uupd = 0;
            for sp in &plan.spans {
                let (_, _, ou) = updater(sp.k);
                let ((p0l, p1l), p1u) = (sp.l, sp.u.1);
                let t0 = p1u + ou[p1u..].partition_point(|&g| g < g0);
                let t1 = p1u + ou[p1u..].partition_point(|&g| g < g1);
                uupd = grown(uupd, (p1l - p0l) * (t1 - t0));
            }
            worst_u = worst_u.max(uupd);
        }
        let slabs = (worst_l * slabs.min(workers)).max(worst_u * runs.min(workers));
        (slabs * vb + cdiv) as u64
    } else {
        let (mut lupd, mut uupd) = (0, 0);
        for &sp in &plan.spans {
            let (nck, ol, ou) = updater(sp.k);
            let dims = span_dims(sp, ol.len(), ou.len());
            if is_scalar_update(dims, nck, k.scalar_gate) {
                continue;
            }
            if dims.0 > 0 && dims.1 > 0 {
                lupd = grown(lupd, dims.0 * dims.1);
            }
            if dims.2 > 0 && dims.3 > 0 {
                uupd = grown(uupd, dims.2 * dims.3);
            }
        }
        ((lupd + uupd) * vb + cdiv) as u64
    }
}
