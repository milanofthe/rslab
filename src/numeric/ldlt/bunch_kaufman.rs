//! The dense panel factorization of the LDL^T kernel (`cdiv`): blocked
//! Bunch-Kaufman with 1x1 and 2x2 pivots bounded to a supernode's
//! fully-summed block, the row-parallel replay of each panel's transform on
//! the deep rows, and the deferred trailing update with panel lookahead.

use super::delay::LdltNodePivots;
use super::factor::LlEmitLdlt;
use super::node::times_d;
use crate::constants::{GROWTH_EPS, PANEL_BLOCK, TRAILING_BLOCK};
use crate::numeric::gemm_tuning::panel_width;
use crate::numeric::supernodal::panel::{relayout, Layout};
use crate::numeric::supernodal::{
    accept_pivot, gather_panel_cols, run_part_chunks, schur_tiles, Cells, Li, LlSchedule,
    PanelPtr as LdltPanelPtr, ScratchPool,
};

use crate::error::RslabError;
use crate::numeric::gemm_tuning::KernelTuning;
use crate::scalar::Scalar;
use crate::symbolic::SymbolicFactorization;
use std::sync::atomic::Ordering;

struct PanelBufs<T> {
    l1: Vec<T>,
    l2: Vec<T>,
    deep_swaps: Vec<usize>,
    mult_snap: Vec<T>,
}

impl<T> PanelBufs<T> {
    fn heap_bytes(&self) -> u64 {
        use crate::memory::vec_bytes as b;
        b(&self.l1) + b(&self.l2) + b(&self.deep_swaps) + b(&self.mult_snap)
    }

    fn reset(&mut self, nrow: usize, nb: usize)
    where
        T: Scalar,
    {
        reset(&mut self.l1, nrow, T::zero());
        reset(&mut self.l2, nrow, T::zero());
        reset(&mut self.mult_snap, nb * nb, T::zero());
        reset(&mut self.deep_swaps, nb, usize::MAX);
    }
}

pub(super) struct BkScratch<T> {
    d: Vec<T>,
    d_subdiag: Vec<T>,
    two_by_two: Vec<bool>,
    lperm: Vec<usize>,
    l21buf: Vec<T>,
    gbuf: Vec<T>,
    panels: [PanelBufs<T>; 2],
}

impl<T> crate::memory::HeapBytes for BkScratch<T> {
    fn heap_bytes(&self) -> u64 {
        use crate::memory::vec_bytes as b;
        b(&self.d)
            + b(&self.d_subdiag)
            + b(&self.two_by_two)
            + b(&self.lperm)
            + b(&self.l21buf)
            + b(&self.gbuf)
            + self.panels.iter().map(PanelBufs::heap_bytes).sum::<u64>()
    }
}

impl<T> Default for BkScratch<T> {
    fn default() -> Self {
        BkScratch {
            d: Vec::new(),
            d_subdiag: Vec::new(),
            two_by_two: Vec::new(),
            lperm: Vec::new(),
            l21buf: Vec::new(),
            gbuf: Vec::new(),
            panels: std::array::from_fn(|_| PanelBufs {
                l1: Vec::new(),
                l2: Vec::new(),
                deep_swaps: Vec::new(),
                mult_snap: Vec::new(),
            }),
        }
    }
}

pub(super) struct CmodBufs<T> {
    pub(super) vc: Vec<T>,
    pub(super) vd: Vec<T>,
    pub(super) u: Vec<T>,
    pub(super) row_map: Vec<u32>,
}

impl<T> Default for CmodBufs<T> {
    fn default() -> Self {
        Self {
            vc: Vec::new(),
            vd: Vec::new(),
            u: Vec::new(),
            row_map: Vec::new(),
        }
    }
}

impl<T> crate::memory::HeapBytes for CmodBufs<T> {
    fn heap_bytes(&self) -> u64 {
        use crate::memory::vec_bytes as b;
        b(&self.vc) + b(&self.vd) + b(&self.u) + b(&self.row_map)
    }
}

pub(super) struct BkPools<T> {
    pub(super) node: ScratchPool<BkScratch<T>>,
    pub(super) w: ScratchPool<Vec<T>>,
    pub(super) cmod: ScratchPool<CmodBufs<T>>,
    pub(super) finish: ScratchPool<crate::numeric::supernodal::panel::PanelScratch<T>>,
    pub(super) pivots: std::sync::Mutex<Cells<LdltNodePivots<T>>>,
}

/// A copy of a factor starts with scratch of its own, grown by its first
/// refactorization.
impl<T> Clone for BkPools<T> {
    fn clone(&self) -> Self {
        Self::new()
    }
}

impl<T> BkPools<T> {
    pub(super) fn new() -> Self {
        BkPools {
            node: ScratchPool::new(),
            w: ScratchPool::new(),
            cmod: ScratchPool::new(),
            finish: ScratchPool::new(),
            pivots: Default::default(),
        }
    }
}

fn reset<V: Clone>(v: &mut Vec<V>, len: usize, x: V) {
    v.clear();
    v.resize(len, x);
}

// https://github.com/milanofthe/rslab/issues/288
#[allow(clippy::too_many_arguments)]
unsafe fn apply_bk_panel_trailing<T: Scalar>(
    base: *mut T,
    lay: Layout,
    kb: usize,
    ke: usize,
    d_diag: &[T],
    d_subdiag: &[T],
    two_by_two: &[bool],
    deep_swaps: &[usize],
    mult_snap: &[T],
    nb: usize,
    r0: usize,
    r1: usize,
    sb: usize,
    w: &mut Vec<T>,
) {
    let deep = r1.saturating_sub(r0);
    if deep == 0 || ke <= kb {
        return;
    }
    debug_assert!(r1 <= lay.w || r0 >= lay.w, "rows in one part of the panel");
    debug_assert!(r0 >= ke, "deep rows only");
    let col = |j: usize| base.add(lay.at(r0, j));
    let sb = sb.max(1);
    crate::memory::grow(w, deep * (sb + 1));
    let mut kb2 = kb;
    while kb2 < ke {
        let mut ke2 = (kb2 + sb).min(ke);
        if ke2 < ke && two_by_two[ke2 - 1] {
            ke2 += 1;
        }
        debug_assert!(ke2 - kb2 <= sb + 1);
        let mut first_pending = kb2;
        let mut k = kb2;
        while k < ke2 {
            let kp = deep_swaps[k - kb];
            if kp != usize::MAX {
                if kp >= ke2 {
                    flush_trailing(
                        base,
                        lay,
                        kb,
                        ke,
                        kb2,
                        ke2,
                        first_pending,
                        k,
                        w,
                        deep,
                        mult_snap,
                        nb,
                        r0,
                    );
                    first_pending = k;
                }
                let src = if two_by_two[k] { k + 1 } else { k };
                let (ca, cb) = (col(src), col(kp));
                for i in 0..deep {
                    core::ptr::swap(ca.add(i), cb.add(i));
                }
            }
            if two_by_two[k] {
                let (d11, d21, d22) = (d_diag[k], d_subdiag[k], d_diag[k + 1]);
                let det = d11 * d22 - d21 * d21;
                let detinv = det.recip();
                let colk = col(k);
                let colk1 = col(k + 1);
                for j in (k + 2)..ke2 {
                    let l1j = mult_snap[(k - kb) * nb + (j - kb)];
                    let l2j = mult_snap[(k + 1 - kb) * nb + (j - kb)];
                    let colj = col(j);
                    for i in 0..deep {
                        *colj.add(i) = *colj.add(i) - *colk.add(i) * l1j - *colk1.add(i) * l2j;
                    }
                }
                let (head, tail) = w.split_at_mut((k + 1 - kb2) * deep);
                let wk = &mut head[(k - kb2) * deep..];
                let wk1 = &mut tail[..deep];
                for i in 0..deep {
                    let wik = *colk.add(i);
                    let wik1 = *colk1.add(i);
                    wk[i] = wik;
                    wk1[i] = wik1;
                    *colk.add(i) = (d22 * wik - d21 * wik1) * detinv;
                    *colk1.add(i) = (d11 * wik1 - d21 * wik) * detinv;
                }
                k += 2;
            } else {
                let dinv = d_diag[k].recip();
                let colk = col(k);
                for j in (k + 1)..ke2 {
                    let wj_dinv = mult_snap[(k - kb) * nb + (j - kb)];
                    if wj_dinv != T::zero() {
                        let colj = col(j);
                        for i in 0..deep {
                            *colj.add(i) = *colj.add(i) - *colk.add(i) * wj_dinv;
                        }
                    }
                }
                let wk = &mut w[(k - kb2) * deep..(k - kb2 + 1) * deep];
                for (i, wi) in wk.iter_mut().enumerate() {
                    let v = *colk.add(i);
                    *wi = v;
                    *colk.add(i) = v * dinv;
                }
                k += 1;
            }
        }
        flush_trailing(
            base,
            lay,
            kb,
            ke,
            kb2,
            ke2,
            first_pending,
            ke2,
            w,
            deep,
            mult_snap,
            nb,
            r0,
        );
        kb2 = ke2;
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn flush_trailing<T: Scalar>(
    base: *mut T,
    lay: Layout,
    kb: usize,
    ke: usize,
    kb2: usize,
    ke2: usize,
    p0: usize,
    p1: usize,
    w: &[T],
    deep: usize,
    mult_snap: &[T],
    nb: usize,
    r0: usize,
) {
    let npend = p1 - p0;
    let ncols = ke - ke2;
    if npend == 0 || ncols == 0 {
        return;
    }
    let lhs = w.as_ptr().add((p0 - kb2) * deep);
    // https://github.com/milanofthe/rslab/issues/288
    crate::numeric::supernodal::FactorCtx::gemm_sub_runs(
        base,
        lay,
        r0..r0 + deep,
        ke2..ke,
        npend,
        (lhs, deep),
        |c| mult_snap.as_ptr().add((p0 - kb) * nb + (c - kb)),
        nb,
    );
}

// https://github.com/milanofthe/rslab/issues/288
#[allow(clippy::too_many_arguments)]
unsafe fn ll_bk_panel_step<T: Scalar>(
    base: *mut T,
    lay: Layout,
    nrow: usize,
    (kb, ke, nb): (usize, usize, usize),
    alpha: f64,
    perturb_floor: Option<f64>,
    allow_par: bool,
    trailing_block: usize,
    (d, d_subdiag, two_by_two, lperm): (&mut [T], &mut [T], &mut [bool], &mut [usize]),
    bufs: &mut PanelBufs<T>,
    wpool: &ScratchPool<Vec<T>>,
    floors: &mut Vec<(usize, T)>,
) -> Result<(), RslabError> {
    let PanelBufs {
        l1,
        l2,
        deep_swaps,
        mult_snap,
    } = bufs;
    for ds in deep_swaps.iter_mut() {
        *ds = usize::MAX;
    }
    let a = |i: usize, j: usize| base.add(lay.at(i, j));
    let mut k = kb;
    while k < ke {
        let absakk = (*a(k, k)).magnitude();
        let mut colmax_sq = 0.0;
        let mut imax = k;
        for i in (k + 1)..ke {
            let m = (*a(i, k)).magnitude_sq();
            if m > colmax_sq {
                colmax_sq = m;
                imax = i;
            }
        }
        let colmax = colmax_sq.sqrt();

        let kstep;
        let kp;
        if absakk.max(colmax) == 0.0 {
            if perturb_floor.is_none() {
                return Err(RslabError::NumericallyRankDeficient);
            }
            kstep = 1;
            kp = k;
        } else if absakk >= alpha * colmax {
            kstep = 1;
            kp = k;
        } else {
            let mut rowmax_sq = 0.0;
            for j in k..imax {
                let m = (*a(imax, j)).magnitude_sq();
                if m > rowmax_sq {
                    rowmax_sq = m;
                }
            }
            for i in (imax + 1)..ke {
                let m = (*a(i, imax)).magnitude_sq();
                if m > rowmax_sq {
                    rowmax_sq = m;
                }
            }
            let rowmax = rowmax_sq.sqrt();
            if absakk >= alpha * colmax * (colmax / rowmax) {
                kstep = 1;
                kp = k;
            } else if (*a(imax, imax)).magnitude() >= alpha * rowmax {
                kstep = 1;
                kp = imax;
            } else {
                kstep = 2;
                kp = imax;
            }
        }

        if kstep == 1 {
            if kp != k {
                swap_sym_lower_bounded(base, lay, k, kp, ke);
                lperm.swap(k, kp);
                deep_swaps[k - kb] = kp;
            }
            let dk = accept_pivot(*a(k, k), k, perturb_floor, floors)?;
            *a(k, k) = dk;
            d[k] = dk;
            let dinv = dk.recip();
            let ck = a(k, k);
            for j in (k + 1)..ke {
                let wj_dinv = *ck.add(j - k) * dinv;
                mult_snap[(k - kb) * nb + (j - kb)] = wj_dinv;
                if wj_dinv != T::zero() {
                    let cj = a(j, j);
                    for i in 0..ke - j {
                        *cj.add(i) = *cj.add(i) - *ck.add(j - k + i) * wj_dinv;
                    }
                }
            }
            for i in 1..ke - k {
                *ck.add(i) = *ck.add(i) * dinv;
            }
            k += 1;
        } else {
            if kp != k + 1 {
                swap_sym_lower_bounded(base, lay, k + 1, kp, ke);
                lperm.swap(k + 1, kp);
                deep_swaps[k - kb] = kp;
            }
            let mut d11 = *a(k, k);
            let d21 = *a(k + 1, k);
            let mut d22 = *a(k + 1, k + 1);
            let mut det = d11 * d22 - d21 * d21;
            let scale = d11.magnitude().max(d22.magnitude()).max(d21.magnitude());
            let growth_floor = GROWTH_EPS * scale * scale;
            match perturb_floor {
                Some(floor) => {
                    let fl = (floor * floor).max(growth_floor);
                    if det.magnitude() < fl {
                        let step = floor.max(scale * GROWTH_EPS.sqrt());
                        let mut lift = step;
                        // https://github.com/milanofthe/rslab/issues/288
                        while ((d11 + T::from_real(lift)) * (d22 + T::from_real(lift)) - d21 * d21)
                            .magnitude()
                            < fl
                        {
                            lift += step;
                        }
                        d11 = d11 + T::from_real(lift);
                        d22 = d22 + T::from_real(lift);
                        det = d11 * d22 - d21 * d21;
                        floors.push((k, T::from_real(lift)));
                        floors.push((k + 1, T::from_real(lift)));
                    }
                }
                None if det.magnitude() <= growth_floor => {
                    return Err(RslabError::NumericallyRankDeficient);
                }
                _ => {}
            }
            let detinv = det.recip();
            d[k] = d11;
            d_subdiag[k] = d21;
            d[k + 1] = d22;
            two_by_two[k] = true;
            for i in (k + 2)..ke {
                let wik = *a(i, k);
                let wik1 = *a(i, k + 1);
                l1[i] = (d22 * wik - d21 * wik1) * detinv;
                l2[i] = (d11 * wik1 - d21 * wik) * detinv;
                mult_snap[(k - kb) * nb + (i - kb)] = l1[i];
                mult_snap[(k + 1 - kb) * nb + (i - kb)] = l2[i];
            }
            let (ck, ck1) = (a(k, k), a(k + 1, k + 1));
            for j in (k + 2)..ke {
                let l1j = l1[j];
                let l2j = l2[j];
                let cj = a(j, j);
                for i in 0..ke - j {
                    *cj.add(i) =
                        *cj.add(i) - *ck.add(j - k + i) * l1j - *ck1.add(j - k - 1 + i) * l2j;
                }
            }
            for i in (k + 2)..ke {
                *a(i, k) = l1[i];
                *a(i, k + 1) = l2[i];
            }
            k += 2;
        }
    }
    if nrow > ke {
        let deep = nrow - ke;
        let pw = ke - kb;
        let parts = [(ke, lay.w.max(ke)), (lay.w.max(ke), nrow)];
        let pp = LdltPanelPtr(base);
        let (d, d_subdiag, two_by_two) = (&*d, &*d_subdiag, &*two_by_two);
        let (deep_swaps, mult_snap) = (&*deep_swaps, &*mult_snap);
        let replay = |r0: usize, r1: usize, w: &mut Vec<T>| {
            // SAFETY: disjoint row chunk; see `apply_bk_panel_trailing`.
            unsafe {
                apply_bk_panel_trailing(
                    pp.get(),
                    lay,
                    kb,
                    ke,
                    d,
                    d_subdiag,
                    two_by_two,
                    deep_swaps,
                    mult_snap,
                    nb,
                    r0,
                    r1,
                    trailing_block,
                    w,
                )
            }
        };
        let work = crate::dense::gemm_backend::gemm_work::<T>((deep * pw * pw) as f64);
        let max_chunks = deep.div_ceil(PANEL_BLOCK).max(1);
        let width = work.width(max_chunks);
        let par = allow_par && width > 1;
        let chunk = deep.div_ceil(width).max(PANEL_BLOCK);
        run_part_chunks(parts, chunk, par, work, |r0, r1| {
            let mut w = wpool.take();
            replay(r0, r1, &mut w);
        });
    }

    Ok(())
}

pub(super) fn ll_cdiv_scratch<T: Scalar>(
    ncol: usize,
    nrow: usize,
    k: &crate::Kernels,
    workers: usize,
) -> u64 {
    use crate::memory::grown;
    use crate::numeric::supernodal::schur_tile_dims;
    let nb = panel_width(k.panel_nb, ncol).min(ncol.max(1));
    let (mut l21, mut diag) = (0, 0);
    let mut kb = 0;
    while kb < ncol {
        let ke = (kb + nb).min(ncol);
        let (pw, cw, mt) = (ke - kb, ncol - ke, nrow - ke);
        if pw > 0 && cw > 0 && mt > 0 {
            l21 = grown(l21, mt * pw);
            let cw_n = (ke + nb).min(ncol) - ke;
            for (c0, c1) in [(0, cw_n), (cw_n, cw)] {
                if c1 > c0 {
                    let (par, tw, rb) = schur_tile_dims::<T>(mt, pw, c0, c1, workers > 1);
                    let mut pieces = 0;
                    let mut a = c0;
                    while a < c1 {
                        let block_end = ((ke + a) / PANEL_BLOCK + 1) * PANEL_BLOCK - ke;
                        let b = (a + tw).min(c1).min(block_end);
                        pieces += 1 + (mt - b).div_ceil(rb);
                        a = b;
                    }
                    let at_once = if par { pieces.min(workers.max(1)) } else { 1 };
                    let dw = tw.min(PANEL_BLOCK).min(cw);
                    diag = diag.max(dw * dw * at_once);
                }
            }
        }
        kb = ke;
    }
    let entries = crate::constants::BK_ROW_BUFFERS * nrow
        + 2 * nb * nb
        + 2 * l21
        + nrow * (TRAILING_BLOCK + 1)
        + diag;
    let bytes = entries * std::mem::size_of::<T>() + 2 * nb * std::mem::size_of::<usize>();
    bytes as u64
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ll_cdiv_emit<T: Scalar>(
    s: usize,
    sym: &SymbolicFactorization,
    sched: &LlSchedule,
    pools: &BkPools<T>,
    emit: &LlEmitLdlt<T>,
    perturb_floor: Option<f64>,
    kt: KernelTuning,
    panel: &mut [T],
) -> Result<(), RslabError> {
    let snode = &sym.supernodes[s];
    let ncol = snode.ncol;
    let nrow = sched.rows(s).len();
    let nb = panel_width(kt.k.panel_nb, ncol);
    let nb = nb.min(ncol.max(1));
    let allow_par =
        kt.workers > 1 && kt.k.par_cdiv != usize::MAX && kt.k.fork_min_flops != usize::MAX;
    let alpha = bk_alpha();
    let lay = Layout::new(ncol, nrow - ncol);
    debug_assert!(panel.len() >= lay.len());
    let base = LdltPanelPtr(panel.as_mut_ptr());
    let mut lent = pools.node.take();
    let BkScratch {
        d,
        d_subdiag,
        two_by_two,
        lperm,
        l21buf,
        gbuf,
        panels: [panel_a, panel_b],
    } = &mut *lent;
    reset(d, ncol, T::zero());
    reset(d_subdiag, ncol, T::zero());
    reset(two_by_two, ncol, false);
    lperm.clear();
    lperm.extend(0..nrow);
    panel_a.reset(nrow, nb);
    panel_b.reset(nrow, nb);
    l21buf.clear();
    gbuf.clear();
    let mut floors: Vec<(usize, T)> = Vec::new();
    let mut done_through = 0usize;
    let mut kb = 0;
    while kb < ncol {
        let ke = (kb + nb).min(ncol);
        if kb >= done_through {
            let _p = rsprobe::scope!(TRACE, "panel");
            // SAFETY: the node's own slot, no other task touches it.
            unsafe {
                ll_bk_panel_step(
                    base.get(),
                    lay,
                    nrow,
                    (kb, ke, nb),
                    alpha,
                    perturb_floor,
                    allow_par,
                    TRAILING_BLOCK,
                    (d, d_subdiag, two_by_two, lperm),
                    panel_a,
                    &pools.w,
                    &mut floors,
                )
            }?;
        }
        let pw = ke - kb;
        let cw = ncol - ke;
        let mt = nrow - ke;
        if pw > 0 && cw > 0 && mt > 0 {
            gather_panel_cols(l21buf, panel, lay, kb, ke, mt);
            crate::memory::grow(gbuf, mt * pw);
            times_d(
                &mut gbuf[..mt * pw],
                l21buf,
                0,
                mt,
                mt,
                (&d[kb..ke], &d_subdiag[kb..ke], &two_by_two[kb..ke]),
            );
            let schur = |range: (usize, usize)| {
                let _s = rsprobe::scope!(TRACE, "schur");
                // SAFETY: the trailing rows of the columns in `range`, the
                // caller's own; `gbuf` and `l21buf` hold `mt * pw`.
                unsafe {
                    // https://github.com/milanofthe/rslab/issues/288
                    schur_tiles(
                        base.get(),
                        lay,
                        ke,
                        mt,
                        pw,
                        &gbuf[..],
                        (&l21buf[..], mt),
                        range,
                        allow_par,
                        &pools.w,
                    )
                }
            };
            let ke2 = (ke + nb).min(ncol);
            let cw_n = ke2 - ke;
            let wide = cw - cw_n;
            let look_work = crate::dense::gemm_backend::gemm_work::<T>((mt * wide * pw) as f64);
            let look = allow_par && wide > 0 && look_work.width(2) > 1;
            if look {
                schur((0, cw_n));
                let mut step_res: Result<(), RslabError> = Ok(());
                let step_slot = &mut step_res;
                let floors_ref = &mut floors;
                let panel_b_ref = &mut *panel_b;
                let (d_s, d_sub_s, two_s, lperm_s) = (
                    &mut d[..],
                    &mut d_subdiag[..],
                    &mut two_by_two[..],
                    &mut lperm[..],
                );
                rspool::scope(look_work, |sc| {
                    sc.spawn(Box::new(move |_sc: &dyn rspool::Spawn<'_>| {
                        let _p = rsprobe::scope!(TRACE, "panel");
                        // SAFETY: the columns `[ke, ke2)`, which the update
                        // beside it does not touch.
                        *step_slot = unsafe {
                            ll_bk_panel_step(
                                base.get(),
                                lay,
                                nrow,
                                (ke, ke2, nb),
                                alpha,
                                perturb_floor,
                                allow_par,
                                TRAILING_BLOCK,
                                (d_s, d_sub_s, two_s, lperm_s),
                                panel_b_ref,
                                &pools.w,
                                floors_ref,
                            )
                        };
                    }));
                    schur((cw_n, cw));
                });
                step_res?;
                done_through = ke2;
            } else {
                schur((0, cw));
            }
        }
        kb = ke;
    }
    let eoff = emit.e_offset[s];
    if !floors.is_empty() {
        let mut all = emit.floors.lock().unwrap_or_else(|e| e.into_inner());
        all.extend(floors.into_iter().map(|(k, delta)| (s, k, delta)));
    }
    let (mut ipos, mut ineg, mut izero) = (0usize, 0usize, 0usize);
    let mut pp = 0;
    while pp < ncol {
        let g = sched.rows(s)[lperm[pp]] as usize;
        let e = eoff + pp;
        // SAFETY: each global index / position is written by exactly one supernode.
        unsafe {
            emit.e_of_g.set(g, e);
            emit.perm.set(e, sym.perm[g]);
            emit.d_diag.set(e, d[pp]);
        }
        if two_by_two[pp] {
            let g2 = sched.rows(s)[lperm[pp + 1]] as usize;
            unsafe {
                emit.e_of_g.set(g2, e + 1);
                emit.perm.set(e + 1, sym.perm[g2]);
                emit.d_diag.set(e + 1, d[pp + 1]);
                emit.d_subdiag.set(e, d_subdiag[pp]);
                emit.two_by_two.set(e, true);
            }
            let (p, n, z) = classify_2x2_inertia(d[pp], d_subdiag[pp], d[pp + 1]);
            ipos += p;
            ineg += n;
            izero += z;
            pp += 2;
        } else {
            let r = d[pp].real();
            if r > 0.0 {
                ipos += 1;
            } else if r < 0.0 {
                ineg += 1;
            } else {
                izero += 1;
            }
            pp += 1;
        }
    }
    emit.inertia_pos.fetch_add(ipos, Ordering::Relaxed);
    emit.inertia_neg.fetch_add(ineg, Ordering::Relaxed);
    emit.inertia_zero.fetch_add(izero, Ordering::Relaxed);
    debug_assert!(
        lperm[ncol..]
            .iter()
            .enumerate()
            .all(|(i, &p)| p == ncol + i),
        "the off-diagonal rows keep their order"
    );
    Ok(())
}

pub(super) fn scale_2x2<T: Scalar>(a: T, b: T, c: T) -> (f64, [(f64, f64); 3]) {
    let raw = [
        (a.real(), a.imag()),
        (b.real(), b.imag()),
        (c.real(), c.imag()),
    ];
    let s = raw
        .iter()
        .fold(0.0_f64, |acc, &(re, im)| acc.max(re.abs()).max(im.abs()));
    if s == 0.0 || !s.is_finite() {
        return (s, raw);
    }
    (s, raw.map(|(re, im)| (re / s, im / s)))
}

pub(super) fn classify_2x2_inertia<T: Scalar>(d11: T, d21: T, d22: T) -> (usize, usize, usize) {
    let (s, [(ar, ai), (br, bi), (cr, ci)]) = scale_2x2(d11, d21, d22);
    if s == 0.0 {
        return (0, 0, 2);
    }
    let (det_r, tr_r) = if s.is_finite() {
        let det_r = (ar * cr - ai * ci) - (br * br - bi * bi);
        let tr_r = ar + cr;
        (det_r, tr_r)
    } else {
        ((d11 * d22 - d21 * d21).real(), ar + cr)
    };
    if det_r < 0.0 {
        (1, 1, 0)
    } else if det_r > 0.0 {
        if tr_r >= 0.0 {
            (2, 0, 0)
        } else {
            (0, 2, 0)
        }
    } else if tr_r > 0.0 {
        (1, 0, 1)
    } else if tr_r < 0.0 {
        (0, 1, 1)
    } else {
        (0, 0, 2)
    }
}

// https://doi.org/10.1090/S0025-5718-1977-0428694-0
#[inline]
pub(crate) fn bk_alpha() -> f64 {
    (1.0 + 17.0_f64.sqrt()) / 8.0
}

pub(crate) unsafe fn swap_sym_lower_bounded<T: Scalar>(
    base: *mut T,
    lay: Layout,
    p: usize,
    q: usize,
    row_limit: usize,
) {
    debug_assert!(p < q && q < lay.w && q < row_limit && row_limit <= lay.w);
    let a = |i: usize, j: usize| base.add(lay.at(i, j));
    for i in (q + 1)..row_limit {
        std::ptr::swap(a(i, p), a(i, q));
    }
    for i in (p + 1)..q {
        std::ptr::swap(a(i, p), a(q, i));
    }
    std::ptr::swap(a(p, p), a(q, q));
    for j in 0..p {
        std::ptr::swap(a(p, j), a(q, j));
    }
}

unsafe fn swap_sym_lower_full<T: Scalar>(
    base: *mut T,
    lay: Layout,
    p: usize,
    q: usize,
    nrow: usize,
) {
    debug_assert!(p < q && q < lay.w && nrow == lay.w + lay.m);
    let a = |i: usize, j: usize| base.add(lay.at(i, j));
    for i in (q + 1)..nrow {
        std::ptr::swap(a(i, p), a(i, q));
    }
    for i in (p + 1)..q {
        std::ptr::swap(a(i, p), a(q, i));
    }
    std::ptr::swap(a(p, p), a(q, q));
    for j in 0..p {
        std::ptr::swap(a(p, j), a(q, j));
    }
}

/// Copies column `c` (`k <= c < lay.w`) over rows `k..nrow` from the symmetric
/// lower-triangular panel and subtracts the rank-`(k - kb)` update from the
/// current panel's already-eliminated columns `kb..k`.
unsafe fn update_delayed_col<T: Scalar>(
    base: *const T,
    lay: Layout,
    nrow: usize,
    (kb, k, c): (usize, usize, usize),
    (d, d_subdiag, two_by_two): (&[T], &[T], &[bool]),
    out: &mut [T],
) {
    let a = |i: usize, j: usize| *base.add(lay.at(i, j));
    for (i, slot) in out.iter_mut().enumerate().take(c).skip(k) {
        *slot = a(c, i);
    }
    for (i, slot) in out.iter_mut().enumerate().take(nrow).skip(c) {
        *slot = a(i, c);
    }
    let mut j = kb;
    while j < k {
        if two_by_two[j] {
            let l1 = a(c, j);
            let l2 = a(c, j + 1);
            let u1 = d[j] * l1 + d_subdiag[j] * l2;
            let u2 = d_subdiag[j] * l1 + d[j + 1] * l2;
            if u1 != T::zero() || u2 != T::zero() {
                for (i, slot) in out.iter_mut().enumerate().take(nrow).skip(k) {
                    *slot = *slot - a(i, j) * u1 - a(i, j + 1) * u2;
                }
            }
            j += 2;
        } else {
            let u1 = d[j] * a(c, j);
            if u1 != T::zero() {
                for (i, slot) in out.iter_mut().enumerate().take(nrow).skip(k) {
                    *slot = *slot - a(i, j) * u1;
                }
            }
            j += 1;
        }
    }
}

fn accept_2x2_block<T: Scalar>(
    k: usize,
    (mut d11, d21, mut d22): (T, T, T),
    perturb_floor: Option<f64>,
    floors: &mut Vec<(usize, T)>,
) -> Result<(T, T, T, T), RslabError> {
    let mut det = d11 * d22 - d21 * d21;
    let scale = d11.magnitude().max(d22.magnitude()).max(d21.magnitude());
    let growth_floor = GROWTH_EPS * scale * scale;
    match perturb_floor {
        Some(floor) => {
            let fl = (floor * floor).max(growth_floor);
            if det.magnitude() < fl {
                let step = floor.max(scale * GROWTH_EPS.sqrt());
                let mut lift = step;
                while ((d11 + T::from_real(lift)) * (d22 + T::from_real(lift)) - d21 * d21)
                    .magnitude()
                    < fl
                {
                    lift += step;
                }
                d11 = d11 + T::from_real(lift);
                d22 = d22 + T::from_real(lift);
                det = d11 * d22 - d21 * d21;
                floors.push((k, T::from_real(lift)));
                floors.push((k + 1, T::from_real(lift)));
            }
        }
        None if det.magnitude() <= growth_floor => {
            return Err(RslabError::NumericallyRankDeficient);
        }
        _ => {}
    }
    Ok((d11, d21, d22, det))
}

#[allow(clippy::too_many_arguments)]
unsafe fn write_1x1_col<T: Scalar>(
    base: *mut T,
    lay: Layout,
    nrow: usize,
    k: usize,
    col: &[T],
    perturb_floor: Option<f64>,
    d: &mut [T],
    floors: &mut Vec<(usize, T)>,
) -> Result<(), RslabError> {
    let dk = accept_pivot(col[k], k, perturb_floor, floors)?;
    *base.add(lay.at(k, k)) = dk;
    d[k] = dk;
    let dinv = dk.recip();
    for (i, &v) in col.iter().enumerate().take(nrow).skip(k + 1) {
        *base.add(lay.at(i, k)) = v * dinv;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
unsafe fn write_2x2_cols<T: Scalar>(
    base: *mut T,
    lay: Layout,
    nrow: usize,
    k: usize,
    (w1, w2): (&[T], &[T]),
    perturb_floor: Option<f64>,
    (d, d_subdiag, two_by_two): (&mut [T], &mut [T], &mut [bool]),
    floors: &mut Vec<(usize, T)>,
) -> Result<(), RslabError> {
    let (d11, d21, d22, det) =
        accept_2x2_block(k, (w1[k], w1[k + 1], w2[k + 1]), perturb_floor, floors)?;
    let detinv = det.recip();
    *base.add(lay.at(k, k)) = d11;
    *base.add(lay.at(k + 1, k)) = d21;
    *base.add(lay.at(k + 1, k + 1)) = d22;
    d[k] = d11;
    d_subdiag[k] = d21;
    d[k + 1] = d22;
    two_by_two[k] = true;
    for i in (k + 2)..nrow {
        let wik = w1[i];
        let wik1 = w2[i];
        *base.add(lay.at(i, k)) = (d22 * wik - d21 * wik1) * detinv;
        *base.add(lay.at(i, k + 1)) = (d11 * wik1 - d21 * wik) * detinv;
    }
    Ok(())
}

fn passes_2x2_threshold<T: Scalar>(
    u: f64,
    (d11, d21, d22): (T, T, T),
    (w1, w2): (&[T], &[T]),
    (k, imax, nrow): (usize, usize, usize),
) -> bool {
    let det_mag = (d11 * d22 - d21 * d21).magnitude();
    let scale = d11.magnitude().max(d22.magnitude()).max(d21.magnitude());
    if det_mag <= GROWTH_EPS * scale * scale {
        return false;
    }
    let (mut ck_sq, mut cr_sq) = (0.0f64, 0.0f64);
    for i in k..nrow {
        if i == k || i == imax {
            continue;
        }
        ck_sq = ck_sq.max(w1[i].magnitude_sq());
        cr_sq = cr_sq.max(w2[i].magnitude_sq());
    }
    let (ck, cr) = (ck_sq.sqrt(), cr_sq.sqrt());
    let (m11, m21, m22) = (d11.magnitude(), d21.magnitude(), d22.magnitude());
    u * (m22 * ck + m21 * cr) <= det_mag && u * (m11 * cr + m21 * ck) <= det_mag
}

#[allow(clippy::too_many_arguments)]
pub(super) fn ll_cdiv_delayed_emit<T: Scalar>(
    s: usize,
    rows: &mut [Li],
    nfs: usize,
    may_delay: bool,
    pools: &BkPools<T>,
    emit: &LlEmitLdlt<T>,
    perturb_floor: Option<f64>,
    kt: KernelTuning,
    panel: &mut [T],
) -> Result<(), RslabError> {
    let nrow = rows.len();
    let cn = nrow - nfs;
    let nb = panel_width(kt.k.panel_nb, nfs).min(nfs.max(1));
    let allow_par =
        kt.workers > 1 && kt.k.par_cdiv != usize::MAX && kt.k.fork_min_flops != usize::MAX;
    let u = kt.pivot_threshold;
    let alpha = bk_alpha();
    let lay = Layout::new(nfs, cn);
    debug_assert!(panel.len() >= lay.len());
    let base = LdltPanelPtr(panel.as_mut_ptr());
    let mut lent = pools.node.take();
    let BkScratch {
        d,
        d_subdiag,
        two_by_two,
        l21buf,
        gbuf,
        panels: [panel_a, ..],
        ..
    } = &mut *lent;
    reset(d, nfs, T::zero());
    reset(d_subdiag, nfs, T::zero());
    reset(two_by_two, nfs, false);
    reset(&mut panel_a.l1, nrow, T::zero());
    reset(&mut panel_a.l2, nrow, T::zero());
    l21buf.clear();
    gbuf.clear();
    let mut floors: Vec<(usize, T)> = Vec::new();
    let mut forced = 0usize;
    let (mut npiv, mut live) = (0usize, nfs);
    while npiv < live {
        kt.interrupted()?;
        let kb = npiv;
        while npiv < live && npiv - kb < nb {
            let k = npiv;
            // SAFETY: this task owns `panel`; columns `kb..k` are finished `L`.
            unsafe {
                update_delayed_col(
                    base.get(),
                    lay,
                    nrow,
                    (kb, k, k),
                    (d, d_subdiag, two_by_two),
                    &mut panel_a.l1,
                );
            }
            let a_kk = panel_a.l1[k].magnitude();
            let (mut fs_max_sq, mut imax) = (0.0f64, k);
            for (i, v) in panel_a.l1.iter().enumerate().take(live).skip(k + 1) {
                let m = v.magnitude_sq();
                if m > fs_max_sq {
                    fs_max_sq = m;
                    imax = i;
                }
            }
            let mut ext_max_sq = 0.0f64;
            for v in panel_a.l1.iter().take(nrow).skip(live) {
                ext_max_sq = ext_max_sq.max(v.magnitude_sq());
            }
            let col_fs_max = fs_max_sq.sqrt();
            let col_all_max = fs_max_sq.max(ext_max_sq).sqrt();

            if a_kk == 0.0 && col_all_max == 0.0 {
                if perturb_floor.is_none() {
                    return Err(RslabError::NumericallyRankDeficient);
                }
                // SAFETY: column `k` of `panel` is exclusively owned by this task.
                unsafe {
                    write_1x1_col(
                        base.get(),
                        lay,
                        nrow,
                        k,
                        &panel_a.l1,
                        perturb_floor,
                        d,
                        &mut floors,
                    )?;
                }
                npiv += 1;
                continue;
            }
            if a_kk > 0.0 && a_kk >= u * col_all_max {
                // SAFETY: column `k` of `panel` is exclusively owned by this task.
                unsafe {
                    write_1x1_col(
                        base.get(),
                        lay,
                        nrow,
                        k,
                        &panel_a.l1,
                        perturb_floor,
                        d,
                        &mut floors,
                    )?;
                }
                npiv += 1;
                continue;
            }
            let mut have_w2 = false;
            if col_fs_max > 0.0 {
                // SAFETY: `imax in (k + 1)..live`; `panel` is exclusively owned.
                unsafe {
                    update_delayed_col(
                        base.get(),
                        lay,
                        nrow,
                        (kb, k, imax),
                        (d, d_subdiag, two_by_two),
                        &mut panel_a.l2,
                    );
                }
                have_w2 = true;
                let a_rr = panel_a.l2[imax].magnitude();
                let mut row_all_sq = 0.0f64;
                for (i, v) in panel_a.l2.iter().enumerate().take(nrow).skip(k) {
                    if i != imax {
                        row_all_sq = row_all_sq.max(v.magnitude_sq());
                    }
                }
                let row_all_max = row_all_sq.sqrt();
                if a_rr > 0.0 && a_rr >= u * row_all_max {
                    // SAFETY: `k < imax < lay.w`, full front swap preserves symmetry.
                    unsafe {
                        swap_sym_lower_full(base.get(), lay, k, imax, nrow);
                        rows.swap(k, imax);
                        panel_a.l2.swap(k, imax);
                        write_1x1_col(
                            base.get(),
                            lay,
                            nrow,
                            k,
                            &panel_a.l2,
                            perturb_floor,
                            d,
                            &mut floors,
                        )?;
                    }
                    npiv += 1;
                    continue;
                }
                let (d11, d21, d22) = (panel_a.l1[k], panel_a.l1[imax], panel_a.l2[imax]);
                if passes_2x2_threshold(
                    u,
                    (d11, d21, d22),
                    (&panel_a.l1, &panel_a.l2),
                    (k, imax, nrow),
                ) {
                    // SAFETY: `k + 1 <= imax < lay.w`; swap aligns `(k, k + 1)`.
                    unsafe {
                        if imax != k + 1 {
                            swap_sym_lower_full(base.get(), lay, k + 1, imax, nrow);
                            rows.swap(k + 1, imax);
                            panel_a.l1.swap(k + 1, imax);
                            panel_a.l2.swap(k + 1, imax);
                        }
                        write_2x2_cols(
                            base.get(),
                            lay,
                            nrow,
                            k,
                            (&panel_a.l1, &panel_a.l2),
                            perturb_floor,
                            (d, d_subdiag, two_by_two),
                            &mut floors,
                        )?;
                    }
                    npiv += 2;
                    continue;
                }
            }
            if may_delay {
                live -= 1;
                if k != live {
                    // SAFETY: `k < live < lay.w`, moving delayed column to `live`.
                    unsafe {
                        swap_sym_lower_full(base.get(), lay, k, live, nrow);
                    }
                    rows.swap(k, live);
                }
                continue;
            }
            // Root supernode: cannot delay further; fall back to Bunch-Kaufman.
            forced += 1;
            if !have_w2 || a_kk >= alpha * col_fs_max {
                // SAFETY: exclusive ownership of `panel`.
                unsafe {
                    write_1x1_col(
                        base.get(),
                        lay,
                        nrow,
                        k,
                        &panel_a.l1,
                        perturb_floor,
                        d,
                        &mut floors,
                    )?;
                }
                npiv += 1;
            } else {
                let mut row_fs_sq = 0.0f64;
                for (i, v) in panel_a.l2.iter().enumerate().take(live).skip(k) {
                    if i != imax {
                        row_fs_sq = row_fs_sq.max(v.magnitude_sq());
                    }
                }
                let row_fs_max = row_fs_sq.sqrt();
                if a_kk >= alpha * col_fs_max * (col_fs_max / row_fs_max) {
                    // SAFETY: exclusive ownership of `panel`.
                    unsafe {
                        write_1x1_col(
                            base.get(),
                            lay,
                            nrow,
                            k,
                            &panel_a.l1,
                            perturb_floor,
                            d,
                            &mut floors,
                        )?;
                    }
                    npiv += 1;
                } else if panel_a.l2[imax].magnitude() >= alpha * row_fs_max {
                    // SAFETY: `k < imax < lay.w`.
                    unsafe {
                        swap_sym_lower_full(base.get(), lay, k, imax, nrow);
                        rows.swap(k, imax);
                        panel_a.l2.swap(k, imax);
                        write_1x1_col(
                            base.get(),
                            lay,
                            nrow,
                            k,
                            &panel_a.l2,
                            perturb_floor,
                            d,
                            &mut floors,
                        )?;
                    }
                    npiv += 1;
                } else {
                    // SAFETY: `k + 1 <= imax < lay.w`.
                    unsafe {
                        if imax != k + 1 {
                            swap_sym_lower_full(base.get(), lay, k + 1, imax, nrow);
                            rows.swap(k + 1, imax);
                            panel_a.l1.swap(k + 1, imax);
                            panel_a.l2.swap(k + 1, imax);
                        }
                        write_2x2_cols(
                            base.get(),
                            lay,
                            nrow,
                            k,
                            (&panel_a.l1, &panel_a.l2),
                            perturb_floor,
                            (d, d_subdiag, two_by_two),
                            &mut floors,
                        )?;
                    }
                    npiv += 2;
                }
            }
        }
        let ke = npiv;
        let pw = ke - kb;
        let cw = nfs - ke;
        let mt = nrow - ke;
        if pw > 0 && cw > 0 && mt > 0 {
            gather_panel_cols(l21buf, panel, lay, kb, ke, mt);
            crate::memory::grow(gbuf, mt * pw);
            times_d(
                &mut gbuf[..mt * pw],
                l21buf,
                0,
                mt,
                mt,
                (&d[kb..ke], &d_subdiag[kb..ke], &two_by_two[kb..ke]),
            );
            // SAFETY: updates trailing columns `ke..nfs` (both active and delayed)
            // over rows `ke..nrow` of this front's exclusively owned panel.
            unsafe {
                schur_tiles(
                    base.get(),
                    lay,
                    ke,
                    mt,
                    pw,
                    &gbuf[..],
                    (&l21buf[..], mt),
                    (0, cw),
                    allow_par,
                    &pools.w,
                );
            }
        }
    }
    if !floors.is_empty() {
        let mut all = emit.floors.lock().unwrap_or_else(|e| e.into_inner());
        all.extend(floors.into_iter().map(|(k, delta)| (s, k, delta)));
    }
    let (mut ipos, mut ineg, mut izero) = (0usize, 0usize, 0usize);
    let mut pp = 0;
    while pp < npiv {
        if two_by_two[pp] {
            let (p, n, z) = classify_2x2_inertia(d[pp], d_subdiag[pp], d[pp + 1]);
            ipos += p;
            ineg += n;
            izero += z;
            pp += 2;
        } else {
            let r = d[pp].real();
            if r > 0.0 {
                ipos += 1;
            } else if r < 0.0 {
                ineg += 1;
            } else {
                izero += 1;
            }
            pp += 1;
        }
    }
    emit.inertia_pos.fetch_add(ipos, Ordering::Relaxed);
    emit.inertia_neg.fetch_add(ineg, Ordering::Relaxed);
    emit.inertia_zero.fetch_add(izero, Ordering::Relaxed);

    // SAFETY: each supernode's pivot record is written once by its own task
    // before any ancestor reads it.
    let pv = unsafe { emit.pivots.get_mut(s) };
    pv.npiv = npiv;
    pv.rows.clear();
    pv.rows.extend_from_slice(&rows[..nfs]);
    pv.off.clear();
    if npiv < nfs {
        pv.off.extend_from_slice(&rows[npiv..]);
    }
    pv.d_diag.clear();
    pv.d_diag.extend_from_slice(&d[..npiv]);
    pv.d_subdiag.clear();
    pv.d_subdiag.extend_from_slice(&d_subdiag[..npiv]);
    pv.two_by_two.clear();
    pv.two_by_two.extend_from_slice(&two_by_two[..npiv]);
    pv.forced = forced;
    pv.passed_vals.clear();
    if npiv < nfs {
        for j in npiv..nfs {
            for i in j..nrow {
                pv.passed_vals.push(panel[lay.at(i, j)]);
            }
        }
        if npiv > 0 {
            let mut tmp = pools.w.take();
            tmp.clear();
            tmp.extend_from_slice(panel);
            relayout(&tmp, lay, panel, Layout::new(npiv, nrow - npiv));
        }
    }
    Ok(())
}
