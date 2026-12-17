//! One supernode of the left-looking LDL^T factorization: assembly of `A`,
//! the updates of its factored descendants (`cmod`), then the panel
//! factorization.

use super::bunch_kaufman::ll_cdiv_emit;
use super::bunch_kaufman::BkPools;
use super::factor::LlEmitLdlt;
use super::gemm::lower_tile_gemm;
use crate::constants::{PANEL_BLOCK, SCHUR_TILE};
use crate::numeric::supernodal::panel::Layout;
use crate::numeric::supernodal::{
    accumulate_row_weights, gemm_outer, unit_row_range, CmodPlan, FactorCtx, Gloc, Li, LlSchedule,
    Span,
};

use crate::dense::gemm_backend::gemm_work;
use crate::error::RslabError;
use crate::scalar::Scalar;
use crate::symbolic::SymbolicFactorization;

#[inline]
fn local_of(gloc: &Gloc<'_>, g: Li) -> usize {
    gloc[g as usize] as usize
}

type DiagSlices<'a, T> = (&'a [T], &'a [T], &'a [bool]);

pub(super) fn times_d<T: Scalar>(
    vd: &mut [T],
    pk: &[T],
    off: usize,
    nok: usize,
    npk: usize,
    (dk, dsub, two): DiagSlices<'_, T>,
) {
    let col = |ck: usize| &pk[off + ck * nok..][..npk];
    let mut ck = 0;
    while ck < dk.len() {
        if two[ck] {
            let (d11, d21, d22) = (dk[ck], dsub[ck], dk[ck + 1]);
            let (v1, v2) = vd[ck * npk..(ck + 2) * npk].split_at_mut(npk);
            let pairs = v1.iter_mut().zip(v2.iter_mut());
            for ((v1, v2), (&x, &y)) in pairs.zip(col(ck).iter().zip(col(ck + 1))) {
                *v1 = d11 * x + d21 * y;
                *v2 = d21 * x + d22 * y;
            }
            ck += 2;
        } else {
            let d = dk[ck];
            for (v, &x) in vd[ck * npk..(ck + 1) * npk].iter_mut().zip(col(ck)) {
                *v = x * d;
            }
            ck += 1;
        }
    }
}

unsafe fn scatter_lower<T: Scalar>(
    (base, lay): (*mut T, Layout),
    (u_buf, mrows): (&[T], usize),
    (ok, gloc, first): (
        &[crate::numeric::supernodal::Li],
        &crate::numeric::supernodal::Gloc<'_>,
        usize,
    ),
    (q0, q1): (usize, usize),
    (a, b): (usize, usize),
    row_map: &mut Vec<u32>,
) {
    row_map.clear();
    row_map.extend(ok[a..b].iter().map(|&g| gloc[g as usize]));
    let split = row_map.partition_point(|&loc| (loc as usize) < lay.w);
    let npk = q1 - q0;
    for c in 0..npk {
        let tcol = ok[q0 + c] as usize - first;
        let col = lay.col(tcol);
        let ucol = &u_buf[c * mrows..c * mrows + mrows];
        let start = (q0 + c).saturating_sub(a);
        let diag_end = split.max(start);
        for idx in start..diag_end {
            let dst = base.add(col.diag + row_map[idx] as usize);
            *dst = *dst - ucol[idx];
        }
        for idx in diag_end..mrows {
            let dst = base.add(col.rect + row_map[idx] as usize);
            *dst = *dst - ucol[idx];
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn cmod_gemm_scatter<T: Scalar>(
    (base, lay): (*mut T, Layout),
    (pk, rk, nok, nck, d): (&[T], usize, usize, usize, DiagSlices<'_, T>),
    (ok, gloc, first): (&[Li], &Gloc<'_>, usize),
    (q0, q1): (usize, usize),
    (a, b): (usize, usize),
    diag: bool,
    (vd_buf, u_buf, row_map): (&mut Vec<T>, &mut Vec<T>, &mut Vec<u32>),
) {
    let (npk, mrows) = (q1 - q0, b - a);
    crate::memory::grow(vd_buf, npk * nck);
    times_d(&mut vd_buf[..npk * nck], pk, rk + q0, nok, npk, d);
    if diag {
        crate::memory::grow(u_buf, mrows * npk);
        lower_tile_gemm(
            &mut *u_buf,
            mrows,
            npk,
            nck,
            pk.as_ptr().add(rk + a),
            nok as isize,
            vd_buf.as_ptr(),
            npk as isize,
            usize::MAX,
        );
    } else {
        gemm_outer::<T, false>(
            mrows,
            npk,
            nck,
            u_buf,
            pk.as_ptr().add(rk + a),
            nok,
            vd_buf.as_ptr(),
            npk,
        );
    }
    scatter_lower(
        (base, lay),
        (u_buf, mrows),
        (ok, gloc, first),
        (q0, q1),
        (a, b),
        row_map,
    );
}

impl<T: Scalar> LlEmitLdlt<T> {
    pub(super) fn factor_node(
        &self,
        s: usize,
        ctx: FactorCtx<'_, T>,
        pools: &BkPools<T>,
    ) -> Result<(), RslabError> {
        let (_, first, ncol) = ctx.start_node(s)?;
        let (sym, sched, kt) = (ctx.sym, ctx.sched, ctx.kt);
        let nrow = sched.rows(s).len();
        let lay = Layout::new(ncol, nrow - ncol);
        // SAFETY: this task owns supernode `s`; nobody reads its slot before the
        // node is done (its ancestors start after it).
        let panel: &mut [T] = unsafe { self.arena.claim_fixed(s) };
        debug_assert_eq!(panel.len(), lay.len());

        // https://github.com/milanofthe/rslab/issues/288
        let gloc = Gloc::new(sym.n, sched.rows(s));
        let mut input_sq = 0.0f64;
        for p in 0..ncol {
            for (g, v) in ctx.inp.col(first + p) {
                let at = lay.at(gloc[g] as usize, p);
                panel[at] = panel[at] + v;
                input_sq = input_sq.max(v.magnitude_sq());
            }
        }
        self.input_max.fetch_max(
            input_sq.sqrt().to_bits(),
            std::sync::atomic::Ordering::Relaxed,
        );
        let plan = CmodPlan::symmetric::<T>(sym, s, sched, &kt.k);
        {
            let _cmod = rsprobe::scope!(TRACE, "cmod");
            let (spans, tiled) = (&plan.spans, plan.forks);
            if tiled {
                let nb = PANEL_BLOCK;
                let ncb = ncol.div_ceil(nb);
                let nrb = ncb + (nrow - ncol).div_ceil(nb);
                let rows_s = sched.rows(s);
                let mut weight = vec![0.0f64; ncb * nrb];
                let mut landing: Vec<(usize, u32, u32, u32)> = Vec::new();
                for (
                    si,
                    &Span {
                        k: kk, l: (p0, p1), ..
                    },
                ) in spans.iter().enumerate()
                {
                    let nck = sym.supernodes[kk].ncol;
                    let ok = &sched.rows(kk)[nck..];
                    let mut c = p0;
                    while c < p1 {
                        let cb = local_of(&gloc, ok[c]) / nb;
                        let ce = c + ok[c..p1].partition_point(|&g| local_of(&gloc, g) / nb == cb);
                        landing.push((cb, si as u32, c as u32, ce as u32));
                        accumulate_row_weights(
                            ok,
                            c,
                            &gloc,
                            ncol,
                            ncb,
                            nrb,
                            cb,
                            (ce - c) * nck,
                            &mut weight,
                        );
                        c = ce;
                    }
                }
                let by_cb = crate::numeric::supernodal::index_landing(&mut landing, ncb);
                debug_assert!(landing
                    .windows(2)
                    .all(|w| w[0].0 < w[1].0 || w[0].1 <= w[1].1));
                let flops: f64 = weight.iter().sum();
                let work = gemm_work::<T>(flops);
                let width = work.width((ncb * nrb).max(1)).min(kt.workers.max(1));
                let share = crate::numeric::supernodal::unit_share(flops, width);
                let widest = (SCHUR_TILE / nb).max(1);
                let units =
                    crate::numeric::supernodal::cut_2d(&weight, ncb, nrb, share, widest, true);
                let gloc_ref = &gloc;
                let base = crate::numeric::supernodal::PanelPtr(panel.as_mut_ptr());
                let unit = |u: usize| {
                    let (ca, ce, rb0, rb1) = units[u];
                    let mut bufs = pools.cmod.take();
                    let crate::numeric::ldlt::bunch_kaufman::CmodBufs {
                        vd: vd_buf,
                        u: u_buf,
                        row_map,
                        ..
                    } = &mut *bufs;
                    let ups =
                        crate::numeric::supernodal::merge_updaters(&landing[by_cb[ca]..by_cb[ce]]);
                    let (r0, r1) = unit_row_range(rb0, rb1, ncol, ncb, nrow);
                    let diag = rb0 == ca;
                    for &(si, q0, q1) in &ups {
                        let kk = spans[si as usize].k;
                        let (q0, q1) = (q0 as usize, q1 as usize);
                        let nck = sym.supernodes[kk].ncol;
                        let ok = &sched.rows(kk)[nck..];
                        let nok = ok.len();
                        let rk = Layout::new(nck, nok).rect();
                        let below = |r: usize| q0 + ok[q0..].partition_point(|&g| g < rows_s[r]);
                        let a = if diag { q0 } else { below(r0) };
                        let b = if r1 == nrow { nok } else { below(r1) };
                        if b <= a {
                            continue;
                        }
                        // SAFETY: `kk` is a factored descendant of `s`, its cells
                        // are written and never mutated again; target entries belong
                        // to this unit's columns and rows on or below the diagonal.
                        unsafe {
                            let pk: &[T] = self.arena.slot(kk);
                            let d = self.d_of(kk, nck);
                            cmod_gemm_scatter(
                                (base.get(), lay),
                                (pk, rk, nok, nck, d),
                                (ok, gloc_ref, first),
                                (q0, q1),
                                (a, b),
                                diag,
                                (vd_buf, u_buf, row_map),
                            );
                        }
                    }
                };
                work.run(units.len(), &unit);
            }

            let mut bufs = pools.cmod.take();
            let crate::numeric::ldlt::bunch_kaufman::CmodBufs {
                vc,
                vd: vd_buf,
                u: u_buf,
                row_map,
            } = &mut *bufs;
            for &Span {
                k: kk, l: (p0, p1), ..
            } in spans.iter().filter(|_| !tiled)
            {
                let nck = sym.supernodes[kk].ncol;
                let ok = &sched.rows(kk)[nck..];
                let nok = ok.len();
                let rk = Layout::new(nck, nok).rect();
                // SAFETY: `kk` is a factored descendant of `s` (its update reaches `s`),
                // so its panel/dval cells are written and never mutated again.
                let pk: &[T] = unsafe { self.arena.slot(kk) };
                let (dk, dsub_k, two_k) = unsafe { self.d_of(kk, nck) };
                let npk = p1 - p0;
                if (nok - p0) * npk * nck < kt.k.scalar_gate {
                    crate::memory::grow(vc, nck);
                    for c_idx in p0..p1 {
                        let tcol = ok[c_idx] as usize - first;
                        let mut ck = 0;
                        while ck < nck {
                            let a = pk[rk + c_idx + ck * nok];
                            if two_k[ck] {
                                let (d11, d21, d22) = (dk[ck], dsub_k[ck], dk[ck + 1]);
                                let b = pk[rk + c_idx + (ck + 1) * nok];
                                vc[ck] = d11 * a + d21 * b;
                                vc[ck + 1] = d21 * a + d22 * b;
                                ck += 2;
                            } else {
                                vc[ck] = dk[ck] * a;
                                ck += 1;
                            }
                        }
                        for r_idx in c_idx..nok {
                            let trow = gloc[ok[r_idx] as usize] as usize;
                            let mut acc = T::zero();
                            for ck in 0..nck {
                                acc = acc + pk[rk + r_idx + ck * nok] * vc[ck];
                            }
                            let at = lay.at(trow, tcol);
                            panel[at] = panel[at] - acc;
                        }
                    }
                } else {
                    // SAFETY: `panel` is uniquely owned by this supernode task.
                    unsafe {
                        cmod_gemm_scatter(
                            (panel.as_mut_ptr(), lay),
                            (pk, rk, nok, nck, (dk, dsub_k, two_k)),
                            (ok, &gloc, first),
                            (p0, p1),
                            (p0, nok),
                            true,
                            (vd_buf, u_buf, row_map),
                        );
                    }
                }
            }
        }
        let _pivot = rsprobe::scope!(TRACE, "pivot");
        ll_cdiv_emit(s, sym, sched, pools, self, ctx.perturb_floor, kt, panel)
    }
}

pub(super) fn ll_node_scratch<T: Scalar>(
    s: usize,
    sym: &SymbolicFactorization,
    sched: &LlSchedule,
    k: &crate::Kernels,
    workers: usize,
) -> u64 {
    use crate::memory::grown;
    let vb = std::mem::size_of::<T>();
    let ncol = sym.supernodes[s].ncol;
    let cdiv = super::bunch_kaufman::ll_cdiv_scratch::<T>(ncol, sched.rows(s).len(), k, workers);
    let plan = CmodPlan::symmetric::<T>(sym, s, sched, k);
    let updater = |kk: usize| {
        let nck = sym.supernodes[kk].ncol;
        (nck, &sched.rows(kk)[nck..])
    };
    if plan.forks {
        let nb = ((SCHUR_TILE / PANEL_BLOCK).max(1) * PANEL_BLOCK).min(ncol.max(1));
        let (mut vd, mut u) = (0, 0);
        for sp in &plan.spans {
            let (nck, ok) = updater(sp.k);
            let rows = ok.len() - sp.l.0;
            vd = grown(vd, nb * nck);
            u = grown(u, rows * nb);
        }
        let at_once = workers.max(1);
        (((vd + u) * at_once * vb) as u64).max(cdiv)
    } else {
        let (mut vc, mut vd, mut u) = (0, 0, 0);
        for sp in &plan.spans {
            let (nck, ok) = updater(sp.k);
            let (p0, p1) = sp.l;
            let npk = p1 - p0;
            if (ok.len() - p0) * npk * nck < k.scalar_gate {
                vc = grown(vc, nck);
            } else {
                vd = grown(vd, npk * nck);
                u = grown(u, (ok.len() - p0) * npk);
            }
        }
        ((vc + vd + u) * vb) as u64 + cdiv
    }
}
