//! One supernode of the left-looking LU factorization: assembly, the updates
//! of its factored descendants (`cmod`, into both `L` and `U12`), the
//! delayed pivots its children pass, then the blocked panel LU with
//! threshold partial pivoting, which may delay pivots in turn (`delay`).

use super::delay::NodePivots;
use super::factor::LlEmit;
use super::structure::LuStructure;
use crate::numeric::supernodal::Input;

use crate::constants::{LU_PANEL_NB, PANEL_BLOCK, SCHUR_TILE, TRSM_ROWS};
use crate::dense::gemm_backend::gemm_work;
use crate::error::RslabError;
use crate::numeric::gemm_tuning::panel_width;
use crate::numeric::gemm_tuning::KernelTuning;
use crate::numeric::supernodal::panel::Layout;
use crate::numeric::supernodal::panel::PanelScratch;
use crate::numeric::supernodal::perturb_pivot;
use crate::numeric::supernodal::schur_tiles;
use crate::numeric::supernodal::{Cells, ScratchPool};
use crate::numeric::supernodal::{Gloc, Li, LlSchedule, PanelPtr};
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

#[allow(clippy::too_many_arguments)]
pub(super) fn lu_ll_factor_node<T: Scalar>(
    s: usize,
    sym: &SymbolicFactorization,
    inp: Input<T>,
    sched: &LlSchedule,
    st: &LuStructure,
    pools: &LuPools<T>,
    emit: &LlEmit<T>,
    perturb_floor: Option<f64>,
    kt: KernelTuning,
) -> Result<(), RslabError> {
    kt.interrupted()?;
    let ll_gemm_gate = kt.k.scalar_gate;
    let snode = &sym.supernodes[s];
    let (first, ncol) = (snode.first_col, snode.ncol);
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
        (nck, ol, ou, &lk[rl..], &uk[ru..])
    };
    {
        let gloc = Gloc::new(n, rows);
        let gloc_u = Gloc::second(n, cols);
        for p in 0..ncol {
            let c = first + p;
            for (g, v) in inp.col(c) {
                debug_assert!(gloc[g] != Li::MAX, "entry outside the L structure");
                // SAFETY: an entry of the front.
                unsafe {
                    let e = at(gloc[g] as usize, p);
                    *e = *e + v;
                }
            }
            for (g, v) in inp.row(c) {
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
            let (gloc_ref, gloc_u_ref) = (&gloc, &gloc_u);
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
                let (nck, ol, ou, _, _) = updater(sp.k);
                let ((p0l, p1l), (p0u, p1u)) = (sp.l, sp.u);
                let mut c = p0u;
                while c < p1u {
                    let cb = (ou[c] as usize - first) / nb;
                    let ce =
                        c + ou[c..p1u].partition_point(|&g| (g as usize - first) / nb == cb);
                    landing_l.push((cb, si as u32, c as u32, ce as u32));
                    if sorted_rows {
                        let mut r = p0l;
                        while r < ol.len() {
                            let rb = crate::numeric::supernodal::row_block(
                                gloc[ol[r] as usize] as usize,
                                ncol,
                                ncb,
                            );
                            let re = r
                                + ol[r..].partition_point(|&g| {
                                    crate::numeric::supernodal::row_block(
                                        gloc[g as usize] as usize,
                                        ncol,
                                        ncb,
                                    ) == rb
                                });
                            wl_2d[cb * nrb + rb] += ((ce - c) * (re - r) * nck) as f64;
                            r = re;
                        }
                    } else {
                        wl_2d[cb] += ((ce - c) * (ol.len() - p0l) * nck) as f64;
                    }
                    c = ce;
                }
                if p1l > p0l && cn_u > 0 {
                    let mut u = p1u;
                    while u < ou.len() {
                        let ub_i = (gloc_u[ou[u] as usize] as usize - nfs) / nb;
                        let ue = u
                            + ou[u..].partition_point(|&g| {
                                (gloc_u[g as usize] as usize - nfs) / nb == ub_i
                            });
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
            let mut lunits: Vec<(usize, usize, usize, usize)> = Vec::new();
            if sorted_rows {
                let col_w: Vec<f64> = (0..ncb)
                    .map(|cb| wl_2d[cb * nrb..(cb + 1) * nrb].iter().sum())
                    .collect();
                for (ca, ce) in crate::numeric::supernodal::cut(&col_w, lshare, widest, 0) {
                    let row_w: Vec<f64> = (0..nrb)
                        .map(|rb| (ca..ce).map(|cb| wl_2d[cb * nrb + rb]).sum())
                        .collect();
                    for (r0, r1) in crate::numeric::supernodal::cut(&row_w, lshare, usize::MAX, 0) {
                        lunits.push((ca, ce, r0, r1));
                    }
                }
            } else {
                for (ca, ce) in crate::numeric::supernodal::cut(&wl_2d, lshare, widest, 0) {
                    lunits.push((ca, ce, 0, nrb));
                }
            }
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
                    let ups =
                        crate::numeric::supernodal::merge_updaters(&landing_l[by_cb[ca]..by_cb[ce]]);
                    let (r0, r1) = if sorted_rows {
                        (
                            crate::numeric::supernodal::block_rows(rb0, ncol, ncb, nrow_l).0,
                            crate::numeric::supernodal::block_rows(rb1 - 1, ncol, ncb, nrow_l).1,
                        )
                    } else {
                        (0, nrow_l)
                    };
                    let mut lupd = pools.slab.take();
                    let mut rmap = Vec::new();
                    for &(si, q0, q1) in &ups {
                        let sp = spans[si as usize];
                        let (q0, q1) = (q0 as usize, q1 as usize);
                        let (nck, ol, ou, lk, uk) = updater(sp.k);
                        let p0l = sp.l.0;
                        let (a, b) = if sorted_rows {
                            let a = if r0 == 0 {
                                p0l
                            } else {
                                p0l + ol[p0l..].partition_point(|&g| g < rows_ref[r0])
                            };
                            let b = if r1 == nrow_l {
                                ol.len()
                            } else {
                                p0l + ol[p0l..].partition_point(|&g| g < rows_ref[r1])
                            };
                            (a, b)
                        } else {
                            (p0l, ol.len())
                        };
                        let npk = q1 - q0;
                        let mrows = b - a;
                        if npk == 0 || mrows == 0 {
                            continue;
                        }
                        crate::memory::grow(&mut lupd, mrows * npk);
                        // SAFETY: lhs/rhs/dst pairwise disjoint; strides in bounds.
                        unsafe {
                            crate::dense::gemm_backend::gemm(
                                mrows,
                                npk,
                                nck,
                                lupd.as_mut_ptr(),
                                mrows as isize,
                                1,
                                false,
                                lk.as_ptr().add(a),
                                ol.len() as isize,
                                1,
                                uk.as_ptr().add(q0),
                                1,
                                ou.len() as isize,
                                T::zero(),
                                T::one(),
                                false,
                                false,
                                false,
                                gemm::Parallelism::None,
                            );
                        }
                        // SAFETY: the entries of the front in this block.
                        unsafe {
                            scatter(
                                &front,
                                (lp.get(), up.get()),
                                &lupd[..mrows * npk],
                                (mrows, npk),
                                |i| gloc_ref[ol[a + i] as usize] as usize,
                                |jj| ou[q0 + jj] as usize - first,
                                &mut rmap,
                            )
                        };
                    }
                } else {
                    let u = idx - nl;
                    let (ua, ue) = uunits[u];
                    let ups =
                        crate::numeric::supernodal::merge_updaters(&landing_u[by_ub[ua]..by_ub[ue]]);
                    let mut uupd = pools.slab.take();
                    for &(si, t0, t1) in &ups {
                        let sp = spans[si as usize];
                        let (t0, t1) = (t0 as usize, t1 as usize);
                        let (nck, ol, ou, lk, uk) = updater(sp.k);
                        let (p0l, p1l) = sp.l;
                        let (ntr, npk) = (t1 - t0, p1l - p0l);
                        if ntr == 0 || npk == 0 {
                            continue;
                        }
                        crate::memory::grow(&mut uupd, npk * ntr);
                        // SAFETY: lhs/rhs/dst pairwise disjoint; strides in bounds.
                        unsafe {
                            crate::dense::gemm_backend::gemm(
                                npk,
                                ntr,
                                nck,
                                uupd.as_mut_ptr(),
                                1,
                                ntr as isize,
                                false,
                                lk.as_ptr().add(p0l),
                                ol.len() as isize,
                                1,
                                uk.as_ptr().add(t0),
                                1,
                                ou.len() as isize,
                                T::zero(),
                                T::one(),
                                false,
                                false,
                                false,
                                gemm::Parallelism::None,
                            );
                        }
                        for i in 0..npk {
                            let row_off = urect + (ol[p0l + i] as usize - first) * cn_u;
                            let urow = &uupd[i * ntr..(i + 1) * ntr];
                            for jj in 0..ntr {
                                let lt = gloc_u_ref[ou[t0 + jj] as usize] as usize;
                                // SAFETY: column `lt` lies in this run.
                                unsafe {
                                    let d = up.get().add(row_off + lt - nfs);
                                    *d = *d - urow[jj];
                                }
                            }
                        }
                    }
                }
            };
            total_work.run(nl + uunits.len(), &block);
        }

        for sp in spans.iter().filter(|_| !tiled) {
            let (nck, ol, ou, lk, uk) = updater(sp.k);
            let (ml, mu) = (ol.len(), ou.len());
            let ((p0l, p1l), (p0u, p1u)) = (sp.l, sp.u);
            let (mrows, npk_u) = (ol.len() - p0l, p1u - p0u);
            let (npk_l, ntrail) = (p1l - p0l, ou.len() - p1u);
            if (mrows * npk_u + npk_l * ntrail) * nck < ll_gemm_gate {
                for jj in 0..npk_u {
                    let tcol = ou[p0u + jj] as usize - first;
                    for i in 0..mrows {
                        let mut acc = T::zero();
                        for ck in 0..nck {
                            acc = acc + lk[p0l + i + ck * ml] * uk[ck * mu + p0u + jj];
                        }
                        // SAFETY: an entry of the front.
                        unsafe {
                            let d = at(gloc[ol[p0l + i] as usize] as usize, tcol);
                            *d = *d - acc;
                        }
                    }
                }
                for jj in 0..ntrail {
                    let tu = gloc_u[ou[p1u + jj] as usize] as usize;
                    for i in 0..npk_l {
                        let mut acc = T::zero();
                        for ck in 0..nck {
                            acc = acc + lk[p0l + i + ck * ml] * uk[ck * mu + p1u + jj];
                        }
                        // SAFETY: an entry of the front.
                        unsafe {
                            let d = at(ol[p0l + i] as usize - first, tu);
                            *d = *d - acc;
                        }
                    }
                }
                continue;
            }
            if mrows > 0 && npk_u > 0 {
                crate::memory::grow(lupd, mrows * npk_u);
                // SAFETY: lhs (lk off-diag rows), rhs (uk landing columns), dst
                // (lupd) are disjoint; strides in bounds.
                unsafe {
                    crate::dense::gemm_backend::gemm(
                        mrows,
                        npk_u,
                        nck,
                        lupd.as_mut_ptr(),
                        mrows as isize,
                        1,
                        false,
                        lk.as_ptr().add(p0l),
                        ml as isize,
                        1,
                        uk.as_ptr().add(p0u),
                        1,
                        mu as isize,
                        T::zero(),
                        T::one(),
                        false,
                        false,
                        false,
                        gemm::Parallelism::None,
                    );
                }
                // SAFETY: entries of the front.
                unsafe {
                    scatter(
                        &front,
                        (lp.get(), up.get()),
                        &lupd[..mrows * npk_u],
                        (mrows, npk_u),
                        |i| gloc[ol[p0l + i] as usize] as usize,
                        |jj| ou[p0u + jj] as usize - first,
                        row_map,
                    )
                };
            }
            if npk_l > 0 && ntrail > 0 {
                crate::memory::grow(uupd, npk_l * ntrail);
                // SAFETY: as above; rhs is the trailing U columns of `uk`.
                unsafe {
                    crate::dense::gemm_backend::gemm(
                        npk_l,
                        ntrail,
                        nck,
                        uupd.as_mut_ptr(),
                        1,
                        ntrail as isize,
                        false,
                        lk.as_ptr().add(p0l),
                        ml as isize,
                        1,
                        uk.as_ptr().add(p1u),
                        1,
                        mu as isize,
                        T::zero(),
                        T::one(),
                        false,
                        false,
                        false,
                        gemm::Parallelism::None,
                    );
                }
                for i in 0..npk_l {
                    let row_off = urect + (ol[p0l + i] as usize - first) * cn_u;
                    let urow = &uupd[i * ntrail..(i + 1) * ntrail];
                    for jj in 0..ntrail {
                        let lt = gloc_u[ou[p1u + jj] as usize] as usize;
                        // SAFETY: an entry of the front.
                        unsafe {
                            let d = up.get().add(row_off + lt - nfs);
                            *d = *d - urow[jj];
                        }
                    }
                }
            }
        }

        for &c in &snode.children {
            let pc = done(c);
            let passed = pc.passed();
            if passed == 0 {
                continue;
            }
            let (npc, olc, ouc) = pc.off(st, c, sym.supernodes[c].ncol);
            let (ml, mu) = (olc.len(), ouc.len() - passed);
            for (j, &gc) in pc.cols[npc..].iter().enumerate() {
                let col = gloc_u[gc as usize] as usize;
                let src = &pc.passed_cols[j * ml..(j + 1) * ml];
                for (&g, &v) in olc.iter().zip(src) {
                    debug_assert!(gloc[g as usize] != Li::MAX, "delayed row outside the front");
                    // SAFETY: an entry of the front.
                    unsafe {
                        let d = at(gloc[g as usize] as usize, col);
                        *d = *d + v;
                    }
                }
            }
            for (i, &gr) in pc.rows[npc..].iter().enumerate() {
                let r = gloc[gr as usize] as usize;
                let src = &pc.passed_rows[i * mu..(i + 1) * mu];
                for (&g, &v) in ouc[passed..].iter().zip(src) {
                    debug_assert!(
                        gloc_u[g as usize] != Li::MAX,
                        "delayed column outside the front"
                    );
                    // SAFETY: an entry of the front.
                    unsafe {
                        let d = at(r, gloc_u[g as usize] as usize);
                        *d = *d + v;
                    }
                }
            }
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
                let mut piv = lbuf[dk];
                match perturb_floor {
                    Some(floor) if piv.magnitude() < floor => {
                        let lifted = perturb_pivot(piv, floor);
                        floors.push((k, lifted - piv));
                        piv = lifted;
                    }
                    None if piv == T::zero() => {
                        return Err(RslabError::NumericallyRankDeficient);
                    }
                    _ => {}
                }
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
        if allow_par && trsm_runs > 1 && trsm_work.width(trsm_runs) > 1 {
            let run = TRSM_ROWS;
            let runs: Vec<(usize, usize)> = (parts.iter())
                .flat_map(|&(p0, p1)| (p0..p1).step_by(run).map(move |t| (t, (t + run).min(p1))))
                .collect();
            rspool::ranges(runs.len(), trsm_work, |r| {
                r.for_each(|q| trsm(runs[q].0, runs[q].1))
            });
        } else {
            for &(p0, p1) in &parts {
                if p1 > p0 {
                    trsm(p0, p1);
                }
            }
        }
        let (mt_l, mt_u, cw) = (nrow_l - ke, nrow_u - ke, nfs - ke);
        if cw > 0 {
            let gather = |g: &mut Vec<T>, buf: &[T], lay: Layout, mt: usize| {
                crate::memory::grow(g, mt * pw);
                for q in 0..pw {
                    for r in lay.runs(ke..ke + mt, kb + q..kb + q + 1) {
                        let (r0, len) = (r.rows.start - ke, r.rows.len());
                        g[r0 + q * mt..r0 + len + q * mt].copy_from_slice(&buf[r.off..r.off + len]);
                    }
                }
            };
            gather(lupd, lbuf, front.l, mt_l);
            gather(uupd, ut, front.u, mt_u);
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
    let lists = (nrow_l + cols_u.len()) * crate::constants::IDX32_BYTES;
    let tile = PANEL_BLOCK.max(SCHUR_TILE).min(ncol);
    let cdiv = (nrow_l + (nrow_l + cols_u.len()) * nb + tile * tile * workers.max(1)) * vb + lists;
    let plan = crate::numeric::supernodal::CmodPlan::new::<T>(
        sym,
        s,
        sched.updaters(s),
        |k| {
            let nck = sym.supernodes[k].ncol;
            (nck, &st.rows_l(k)[nck..], &st.cols_u(k)[nck..])
        },
        true,
        k,
    );
    let updater = |kk: usize| {
        let nck = sym.supernodes[kk].ncol;
        (nck, &st.rows_l(kk)[nck..], &st.cols_u(kk)[nck..])
    };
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
        for sp in &plan.spans {
            let (nck, ol, ou) = updater(sp.k);
            let ((p0l, p1l), (p0u, p1u)) = (sp.l, sp.u);
            let (mrows, npk_u) = (ol.len() - p0l, p1u - p0u);
            let (npk_l, ntrail) = (p1l - p0l, ou.len() - p1u);
            if (mrows * npk_u + npk_l * ntrail) * nck < k.scalar_gate {
                continue;
            }
            if mrows > 0 && npk_u > 0 {
                lupd = grown(lupd, mrows * npk_u);
            }
            if npk_l > 0 && ntrail > 0 {
                uupd = grown(uupd, npk_l * ntrail);
            }
        }
        ((lupd + uupd) * vb + cdiv) as u64
    }
}
