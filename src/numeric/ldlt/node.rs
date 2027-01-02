//! One supernode of the left-looking LDL^T factorization: assembly of `A`,
//! the updates of its factored descendants (`cmod`), then the panel
//! factorization.

use super::bunch_kaufman::{ll_cdiv_delayed_emit, ll_cdiv_emit, BkPools};
use super::factor::LlEmitLdlt;
use super::gemm::lower_tile_gemm;
use crate::constants::{PANEL_BLOCK, SCHUR_TILE};
use crate::numeric::supernodal::panel::Layout;
use crate::numeric::supernodal::{
    accumulate_row_weights, gemm_outer, CmodPlan, FactorCtx, Gloc, Li, LlSchedule, Span,
};

use crate::dense::gemm_backend::gemm_work;
use crate::error::RslabError;
use crate::scalar::Scalar;
use crate::symbolic::SymbolicFactorization;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

type TileBounds = (usize, usize, usize, usize);
type LdltUnitOp = (u32, u32, u32, u32, u32);
type LdltTiledPlan = (Vec<TileBounds>, Vec<Vec<LdltUnitOp>>, f64);

pub(super) struct EarlyLdltFront<T> {
    first: usize,
    lay: Layout,
    gloc: Vec<Li>,
    plan: CmodPlan,
    units: Vec<TileBounds>,
    ops: Vec<Vec<LdltUnitOp>>,
    cursors: Vec<AtomicUsize>,
    busy: Vec<AtomicBool>,
    base: crate::numeric::supernodal::PanelPtr<T>,
}

pub(super) fn early_targets_ldlt<T: Scalar>(
    sym: &SymbolicFactorization,
    sched: &LlSchedule,
    k: &crate::Kernels,
    delays: bool,
) -> Vec<usize> {
    if delays || rspool::threads() <= 1 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (s, sn) in sym.supernodes.iter().enumerate() {
        if sn.children.len() >= 2
            && sn.ncol >= PANEL_BLOCK
            && CmodPlan::symmetric::<T>(sym, s, sched, k).forks
        {
            out.push(s);
        }
    }
    out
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
    (ok, gloc, gloc_base, first): (&[Li], &[Li], usize, usize),
    (q0, q1): (usize, usize),
    (a, b): (usize, usize),
    row_map: &mut Vec<u32>,
) {
    row_map.clear();
    row_map.extend(ok[a..b].iter().map(|&g| gloc[g as usize - gloc_base]));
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
    (ok, gloc, gloc_base, first): (&[Li], &[Li], usize, usize),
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
        (ok, gloc, gloc_base, first),
        (q0, q1),
        (a, b),
        row_map,
    );
}

fn build_ldlt_tiled<T: Scalar>(
    sym: &SymbolicFactorization,
    sched: &LlSchedule,
    s: usize,
    spans: &[Span],
    (gloc, gloc_base): (&[Li], usize),
    workers: usize,
) -> LdltTiledPlan {
    let ncol = sym.supernodes[s].ncol;
    let rows_s = sched.rows(s);
    let nrow = rows_s.len();
    let nb = PANEL_BLOCK;
    let ncb = ncol.div_ceil(nb);
    let nrb = ncb + (nrow - ncol).div_ceil(nb);
    let mut weight = vec![0.0f64; ncb * nrb];
    let mut landing: Vec<(usize, u32, u32, u32)> = Vec::new();
    let loc = |g: Li| gloc[g as usize - gloc_base] as usize;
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
            let cb = loc(ok[c]) / nb;
            let ce = c + ok[c..p1].partition_point(|&g| loc(g) / nb == cb);
            landing.push((cb, si as u32, c as u32, ce as u32));
            accumulate_row_weights(
                ok,
                c,
                (gloc, gloc_base),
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
    let width = work.width((ncb * nrb).max(1)).min(workers.max(1));
    let share = crate::numeric::supernodal::unit_share(flops, width);
    let widest = (SCHUR_TILE / nb).max(1);
    let units = crate::numeric::supernodal::cut_2d(&weight, ncb, nrb, share, widest, true);
    let ops = CmodPlan::build_unit_ops(
        spans,
        rows_s,
        |kk| &sched.rows(kk)[sym.supernodes[kk].ncol..],
        (&landing, &by_cb, &units),
        (ncol, ncb, nrow),
        true,
    );
    (units, ops, flops)
}

impl<T: Scalar> LlEmitLdlt<T> {
    fn assemble_input(
        &self,
        panel: &mut [T],
        lay: Layout,
        inp: crate::numeric::supernodal::Input<'_, T>,
        (first, ncol): (usize, usize),
        (gloc, gloc_base): (&[Li], usize),
    ) {
        let mut input_sq = 0.0f64;
        for p in 0..ncol {
            for (g, v) in inp.col(first + p) {
                let at = lay.at(gloc[g - gloc_base] as usize, p);
                panel[at] = panel[at] + v;
                input_sq = input_sq.max(v.magnitude_sq());
            }
        }
        self.input_max
            .fetch_max(input_sq.sqrt().to_bits(), Ordering::Relaxed);
    }

    fn init_early_front(&self, s: usize, ctx: FactorCtx<'_, T>) -> EarlyLdltFront<T> {
        let (sym, sched, kt) = (ctx.sym, ctx.sched, ctx.kt);
        let snode = &sym.supernodes[s];
        let (first, ncol) = (snode.first_col, snode.ncol);
        let rows_s = sched.rows(s);
        let nrow = rows_s.len();
        let lay = Layout::new(ncol, nrow - ncol);
        // SAFETY: `OnceLock` runs this once per early node, before any tile or `factor_node(s)`.
        let panel: &mut [T] = unsafe { self.arena.claim_fixed(s) };
        let gloc_compact = CmodPlan::compact_gloc(sym.n, first, rows_s);
        self.assemble_input(panel, lay, ctx.inp, (first, ncol), (&gloc_compact, first));
        let plan = CmodPlan::symmetric::<T>(sym, s, sched, &kt.k);
        let (units, ops, _) = build_ldlt_tiled::<T>(
            sym,
            sched,
            s,
            &plan.spans,
            (&gloc_compact, first),
            kt.workers,
        );
        let n_units = units.len();
        EarlyLdltFront {
            first,
            lay,
            gloc: gloc_compact,
            plan,
            units,
            ops,
            cursors: (0..n_units).map(|_| AtomicUsize::new(0)).collect(),
            busy: (0..n_units).map(|_| AtomicBool::new(false)).collect(),
            base: crate::numeric::supernodal::PanelPtr(panel.as_mut_ptr()),
        }
    }

    #[inline]
    unsafe fn apply_unit_op(
        &self,
        (base, lay): (*mut T, Layout),
        (gloc, gloc_base, first): (&[Li], usize, usize),
        spans: &[Span],
        (sym, sched): (&SymbolicFactorization, &LlSchedule),
        (diag, (si, q0, q1, a, b)): (bool, LdltUnitOp),
        bufs: &mut crate::numeric::ldlt::bunch_kaufman::CmodBufs<T>,
    ) {
        let kk = spans[si as usize].k;
        let nck = sym.supernodes[kk].ncol;
        let ok = &sched.rows(kk)[nck..];
        let nok = ok.len();
        let rk = Layout::new(nck, nok).rect();
        let pk: &[T] = self.arena.slot(kk);
        let d = self.d_of(kk, nck);
        cmod_gemm_scatter(
            (base, lay),
            (pk, rk, nok, nck, d),
            (ok, gloc, gloc_base, first),
            (q0 as usize, q1 as usize),
            (a as usize, b as usize),
            diag,
            (&mut bufs.vd, &mut bufs.u, &mut bufs.row_map),
        );
    }

    fn run_early(
        &self,
        front: &EarlyLdltFront<T>,
        (sym, sched): (&SymbolicFactorization, &LlSchedule),
        pools: &BkPools<T>,
        live: Option<(&[AtomicBool], &AtomicUsize)>,
    ) {
        let track = live.is_some();
        CmodPlan::run_early_units::<T>(
            front.units.len(),
            &front.cursors,
            live.map(|(done, gate)| (front.busy.as_slice(), done, gate)),
            |u| front.ops[u].len(),
            |u, q| {
                let (si, q0, q1, a, b) = front.ops[u][q];
                let kk = front.plan.spans[si as usize].k;
                let fl = ((b - a) as f64) * ((q1 - q0) as f64) * (sym.supernodes[kk].ncol as f64);
                (kk, fl)
            },
            |u, mut p, can_run| {
                let (ca, _, rb0, _) = front.units[u];
                let diag = rb0 == ca;
                let ops = &front.ops[u];
                let mut bufs = pools.cmod.take();
                while p < ops.len() && can_run(p) {
                    // SAFETY: updater is published (`can_run` acquired `done`, or all descendants
                    // finished), and tile `u` writes disjoint entries exclusively held by this task.
                    unsafe {
                        self.apply_unit_op(
                            (front.base.get(), front.lay),
                            (&front.gloc, front.first, front.first),
                            &front.plan.spans,
                            (sym, sched),
                            (diag, ops[p]),
                            &mut bufs,
                        );
                    }
                    p += 1;
                    if track {
                        front.cursors[u].store(p, Ordering::Release);
                    }
                }
            },
        );
    }

    pub(super) fn advance_early(
        &self,
        s: usize,
        ctx: FactorCtx<'_, T>,
        pools: &BkPools<T>,
        done: &[AtomicBool],
        gate: &AtomicUsize,
    ) {
        let ei = self.early_map[s] as usize;
        let Some(front) = CmodPlan::get_or_try_init_early(&self.early_slots[ei], || {
            self.init_early_front(s, ctx)
        }) else {
            return;
        };
        self.run_early(front, (ctx.sym, ctx.sched), pools, Some((done, gate)));
    }

    fn factor_node_delayed(
        &self,
        s: usize,
        ctx: FactorCtx<'_, T>,
        pools: &BkPools<T>,
        (first, ncol): (usize, usize),
    ) -> Result<(), RslabError> {
        let (sym, sched, kt) = (ctx.sym, ctx.sched, ctx.kt);
        let snode = &sym.supernodes[s];
        // SAFETY: all children and updaters of `s` have finished before `s` runs.
        let done = |k: usize| unsafe { self.pivots.get(k) };
        let own_off = &sched.rows(s)[ncol..];
        let d_in: usize = snode.children.iter().map(|&c| done(c).passed()).sum();
        let nfs = ncol + d_in;
        let cn = own_off.len();
        let nrow = nfs + cn;
        let mut rows = Vec::with_capacity(nrow);
        rows.extend((first..first + ncol).map(|g| g as Li));
        for &c in &snode.children {
            let pc = done(c);
            rows.extend_from_slice(&pc.rows[pc.npiv..]);
        }
        rows.extend_from_slice(own_off);
        let lay = Layout::new(nfs, cn);
        // SAFETY: this task owns supernode `s`; nobody reads its slot before `s` finishes.
        let panel: &mut [T] = match unsafe { self.arena.claim(s, lay.len(), nrow) } {
            Some(p) => p,
            None => {
                self.overflowed.store(true, Ordering::Release);
                return Err(RslabError::InvalidInput(
                    "delayed pivots exceed their allowance".to_string(),
                ));
            }
        };
        {
            let gloc = Gloc::new(sym.n, &rows);
            self.assemble_input(panel, lay, ctx.inp, (first, ncol), (&gloc, 0));
            let _cmod = rsprobe::scope!(TRACE, "cmod");
            let mut bufs = pools.cmod.take();
            let crate::numeric::ldlt::bunch_kaufman::CmodBufs {
                vc,
                vd: vd_buf,
                u: u_buf,
                row_map,
            } = &mut *bufs;
            let last = first + ncol;
            for &kk in sched.updaters(s) {
                let kk = kk as usize;
                let pvk = done(kk);
                let nck = pvk.npiv;
                if nck == 0 {
                    continue;
                }
                let ok = &sched.rows(kk)[sym.supernodes[kk].ncol..];
                let p0 = ok.partition_point(|&g| (g as usize) < first);
                let p1 = p0 + ok[p0..].partition_point(|&g| (g as usize) < last);
                if p0 == p1 {
                    continue;
                }
                let passed_k = pvk.passed();
                let nok = passed_k + ok.len();
                let rk = Layout::new(nck, nok).rect() + passed_k;
                // SAFETY: `kk` is a factored descendant of `s`; its slot is published.
                let pk: &[T] = unsafe { self.arena.slot(kk) };
                let (dk, dsub_k, two_k) = (
                    pvk.d_diag.as_slice(),
                    pvk.d_subdiag.as_slice(),
                    pvk.two_by_two.as_slice(),
                );
                let npk = p1 - p0;
                if (ok.len() - p0) * npk * nck < kt.k.scalar_gate {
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
                        for r_idx in c_idx..ok.len() {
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
                            (ok, &gloc, 0, first),
                            (p0, p1),
                            (p0, ok.len()),
                            true,
                            (vd_buf, u_buf, row_map),
                        );
                    }
                }
            }
            for &c in &snode.children {
                let pc = done(c);
                let passed = pc.passed();
                if passed == 0 {
                    continue;
                }
                let off_c = &pc.off;
                let mut pos = 0usize;
                for j in 0..passed {
                    let lj = gloc[off_c[j] as usize] as usize;
                    for &gi in &off_c[j..] {
                        let li = gloc[gi as usize] as usize;
                        let (r, col) = if li >= lj { (li, lj) } else { (lj, li) };
                        let at = lay.at(r, col);
                        panel[at] = panel[at] + pc.passed_vals[pos];
                        pos += 1;
                    }
                }
                debug_assert_eq!(pos, pc.passed_vals.len());
            }
        }
        let _pivot = rsprobe::scope!(TRACE, "pivot");
        let may_delay = sched.parent[s] != usize::MAX;
        ll_cdiv_delayed_emit(
            s,
            &mut rows,
            nfs,
            may_delay,
            pools,
            self,
            ctx.perturb_floor,
            kt,
            panel,
        )
    }

    pub(super) fn factor_node(
        &self,
        s: usize,
        ctx: FactorCtx<'_, T>,
        pools: &BkPools<T>,
    ) -> Result<(), RslabError> {
        let (_, first, ncol) = ctx.start_node(s)?;
        if self.delays {
            return self.factor_node_delayed(s, ctx, pools, (first, ncol));
        }
        let (sym, sched, kt) = (ctx.sym, ctx.sched, ctx.kt);
        if let Some(&ei) = self.early_map.get(s) {
            if ei != u32::MAX {
                if let Some(front) = self.early_slots[ei as usize].1.get() {
                    {
                        let _cmod = rsprobe::scope!(TRACE, "cmod");
                        self.run_early(front, (sym, sched), pools, None);
                    }
                    // SAFETY: `s` is exclusively owned by this task and its slot was claimed.
                    let panel: &mut [T] = unsafe { self.arena.slot_mut(s) };
                    let _pivot = rsprobe::scope!(TRACE, "pivot");
                    return ll_cdiv_emit(s, sym, sched, pools, self, ctx.perturb_floor, kt, panel);
                }
            }
        }
        let nrow = sched.rows(s).len();
        let lay = Layout::new(ncol, nrow - ncol);
        // SAFETY: this task owns supernode `s`; nobody reads its slot before the
        // node is done (its ancestors start after it).
        let panel: &mut [T] = unsafe { self.arena.claim_fixed(s) };
        debug_assert_eq!(panel.len(), lay.len());

        // https://github.com/milanofthe/rslab/issues/288
        let gloc = Gloc::new(sym.n, sched.rows(s));
        self.assemble_input(panel, lay, ctx.inp, (first, ncol), (&gloc, 0));
        let plan = CmodPlan::symmetric::<T>(sym, s, sched, &kt.k);
        {
            let _cmod = rsprobe::scope!(TRACE, "cmod");
            let (spans, tiled) = (&plan.spans, plan.forks);
            if tiled {
                let (units, ops, flops) =
                    build_ldlt_tiled::<T>(sym, sched, s, spans, (&gloc, 0), kt.workers);
                let work = gemm_work::<T>(flops);
                let gloc_ref: &[Li] = &gloc;
                let base = crate::numeric::supernodal::PanelPtr(panel.as_mut_ptr());
                let unit = |u: usize| {
                    let (ca, _, rb0, _) = units[u];
                    let diag = rb0 == ca;
                    let mut bufs = pools.cmod.take();
                    for &op in &ops[u] {
                        // SAFETY: `kk` is a factored descendant of `s`, its cells
                        // are written and never mutated again; target entries belong
                        // to this unit's columns and rows on or below the diagonal.
                        unsafe {
                            self.apply_unit_op(
                                (base.get(), lay),
                                (gloc_ref, 0, first),
                                spans,
                                (sym, sched),
                                (diag, op),
                                &mut bufs,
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
                            (ok, &gloc, 0, first),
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
