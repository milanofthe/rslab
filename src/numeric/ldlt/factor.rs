//! The numeric LDL^T factorization: the permuted input, the left-looking
//! driver over the assembly forest, and the emit of each finished panel.

use super::bunch_kaufman::BkPools;
use super::delay::LdltNodePivots;
use super::pivots::LdltPivots;
use crate::numeric::supernodal::analysis::SupernodalAnalysis;

use crate::error::RslabError;
use crate::inertia::Inertia;
use crate::numeric::settings::Settings;
use crate::numeric::supernodal::panel::{PanelArena, PanelFactor, PanelOut, PanelStorage};
use crate::numeric::supernodal::{
    emit_refcount_offsets, static_pivot_floor, Cells, FactorCtx, Input, InputProgram, LlSchedule,
};
use crate::refine::PivotFloor;
use crate::scalar::Scalar;
use crate::sparse::csc::CscMatrix;
use crate::symbolic::SymbolicFactorization;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

pub(crate) struct LdltNumeric<T> {
    /// `L` in panel form, in elimination order.
    pub factor: PanelFactor<T>,
    /// `D`, the permutation and the outcome.
    pub pivots: LdltPivots<T>,
    /// Structural panel slots holding an exact zero (cancellation); the
    /// stored nonzeros are `factor.nnz() - n_zeros`.
    pub n_zeros: usize,
    /// [`NumericReport::growth`](crate::NumericReport::growth).
    pub growth: f64,
    /// Columns passed from a child front to its parent.
    pub delayed: usize,
    /// Pivots that failed the threshold and could not be delayed.
    pub forced: usize,
    /// Delayed pivots exceeded `LDLT_DELAY_ALLOWANCE`; refactored without delays.
    pub delays_dropped: bool,
}

pub(super) type Slot = (usize, usize);

pub(super) fn ldlt_slots(sym: &SymbolicFactorization, sched: &LlSchedule) -> Vec<Slot> {
    use crate::numeric::supernodal::panel::slot_sizes;
    (0..sym.supernodes.len())
        .map(|s| {
            let w = sym.supernodes[s].ncol;
            slot_sizes(w, sched.rows(s).len() - w)
        })
        .collect()
}

pub(super) fn delay_growth(opts: &Settings) -> f64 {
    if opts.pivoting.delayed {
        crate::constants::LDLT_DELAY_ALLOWANCE
    } else {
        0.0
    }
}

pub(super) fn delay_allowance(slots: &[Slot], delay_growth: f64) -> usize {
    let values: usize = slots.iter().map(|&(v, _)| v).sum();
    if delay_growth > 0.0 {
        (delay_growth * values as f64).ceil() as usize
    } else {
        0
    }
}

pub(crate) fn factor_numeric<T: Scalar>(
    symb: &SupernodalAnalysis,
    a: &CscMatrix<T>,
    scale: Option<&[f64]>,
    opts: &Settings,
    storage: Option<PanelStorage<T>>,
    pools: &BkPools<T>,
) -> Result<LdltNumeric<T>, RslabError> {
    factor_numeric_with_growth(symb, a, scale, opts, delay_growth(opts), storage, pools)
}

pub(super) fn factor_numeric_with_growth<T: Scalar>(
    symb: &SupernodalAnalysis,
    a: &CscMatrix<T>,
    scale: Option<&[f64]>,
    opts: &Settings,
    growth: f64,
    storage: Option<PanelStorage<T>>,
    pools: &BkPools<T>,
) -> Result<LdltNumeric<T>, RslabError> {
    crate::numeric::supernodal::analysis::run_serial(opts.serial, || {
        let n = symb.n;
        if a.n != n || a.row_idx.len() != symb.nnz {
            return Err(RslabError::InvalidInput(
                "factor_numeric: matrix does not match the analyzed pattern".to_string(),
            ));
        }
        let inner = match &symb.inner {
            None => {
                return Ok(LdltNumeric {
                    factor: PanelFactor::empty(),
                    pivots: LdltPivots {
                        n: 0,
                        d_diag: Vec::new(),
                        d_subdiag: Vec::new(),
                        d_inv_diag: Vec::new(),
                        d_inv_subdiag: Vec::new(),
                        singular: false,
                        two_by_two: Vec::new(),
                        perm: Vec::new(),
                        supernode_parent: Vec::new(),
                        floors: Vec::new(),
                        inertia: Inertia::new(0, 0, 0),
                    },
                    n_zeros: 0,
                    growth: 0.0,
                    delayed: 0,
                    forced: 0,
                    delays_dropped: false,
                });
            }
            Some(i) => i,
        };
        let sym = &inner.sym;

        let prog = inner.input.get_or_init(|| {
            let _s = rsprobe::scope!(DEBUG, "input program");
            InputProgram::symmetric(&a.col_ptr, &a.row_idx, &sym.perm_inv)
        });
        let scale_elim: Option<Vec<f64>> = scale.map(|s| sym.perm.iter().map(|&i| s[i]).collect());

        let sched = inner.schedule();
        let inp = Input::new(prog, &a.values, scale_elim.as_deref().map(|s| (s, s)));
        match factor_left_looking(sym, sched, inp, scale, opts, growth, storage, pools)? {
            Some(fac) => Ok(fac),
            None => {
                rsprobe::warn!(
                    "delayed pivots exceed their allowance ({growth}); factored without delays"
                );
                let mut fac = factor_left_looking(sym, sched, inp, scale, opts, 0.0, None, pools)?
                    .ok_or_else(|| {
                        RslabError::InvalidInput("internal: no delays, no allowance".to_string())
                    })?;
                fac.delays_dropped = true;
                Ok(fac)
            }
        }
    })
}

pub(super) struct LlEmitLdlt<T> {
    pub(super) refcount: Vec<AtomicUsize>,
    pub(super) e_offset: Vec<usize>,
    pub(super) arena: PanelArena<T>,
    pub(super) panels: Cells<PanelOut>,
    pub(super) pivots: Cells<LdltNodePivots<T>>,
    pub(super) delays: bool,
    pub(super) overflowed: AtomicBool,
    pub(super) e_of_g: Cells<usize>,
    pub(super) perm: Cells<usize>,
    pub(super) d_diag: Cells<T>,
    pub(super) d_subdiag: Cells<T>,
    pub(super) two_by_two: Cells<bool>,
    pub(super) inertia_pos: AtomicUsize,
    pub(super) inertia_neg: AtomicUsize,
    pub(super) inertia_zero: AtomicUsize,
    pub(super) input_max: AtomicU64,
    pub(super) floors: std::sync::Mutex<Vec<(usize, usize, T)>>,
    pub(super) early_map: Vec<u32>,
    pub(super) early_slots:
        crate::numeric::supernodal::analysis::EarlySlots<super::node::EarlyLdltFront<T>>,
}

impl<T: Scalar> LlEmitLdlt<T> {
    pub(super) fn planned_bytes(n: usize, ns: usize, passing: usize) -> usize {
        let per_node = std::mem::size_of::<AtomicUsize>()
            + std::mem::size_of::<usize>()
            + std::mem::size_of::<u32>()
            + std::mem::size_of::<PanelOut>()
            + std::mem::size_of::<LdltNodePivots<T>>()
            + PanelArena::<T>::node_overhead()
            + crate::numeric::supernodal::forest_node_overhead();
        let per_col = std::mem::size_of::<[usize; 2]>()
            + std::mem::size_of::<[T; 2]>()
            + std::mem::size_of::<bool>();
        ns * per_node
            + n * per_col
            + passing * std::mem::size_of::<crate::numeric::supernodal::Li>()
    }

    fn new(
        sym: &SymbolicFactorization,
        sched: &LlSchedule,
        delay_growth: f64,
        storage: Option<PanelStorage<T>>,
        pivots: Cells<LdltNodePivots<T>>,
        early_targets: &[usize],
    ) -> Self {
        let nsuper = sym.supernodes.len();
        let n = sym.n;
        let (refcount, e_offset) = emit_refcount_offsets(sym, sched);
        let delays = delay_growth > 0.0;
        let slots = ldlt_slots(sym, sched);
        let allowance = delay_allowance(&slots, delay_growth);
        let arena = match storage {
            _ if delays => {
                drop(storage);
                let room = slots.iter().map(|&(v, _)| v).sum::<usize>() + allowance;
                PanelArena::lazy(nsuper, room)
            }
            Some(v) => PanelArena::reuse(v, slots.into_iter()),
            None => PanelArena::new(slots.into_iter()),
        };
        let (early_map, early_slots) =
            crate::numeric::supernodal::CmodPlan::early_slots(nsuper, early_targets);
        let early_slots = crate::numeric::supernodal::analysis::EarlySlots::from_slots(early_slots);
        LlEmitLdlt {
            refcount,
            e_offset,
            arena,
            panels: Cells::new_default(nsuper),
            pivots: if delays {
                if pivots.len() == nsuper {
                    pivots
                } else {
                    Cells::new_default(nsuper)
                }
            } else {
                Cells::new_default(0)
            },
            delays,
            overflowed: AtomicBool::new(false),
            e_of_g: Cells::new(n, usize::MAX),
            perm: Cells::new(n, 0),
            d_diag: Cells::new(n, T::zero()),
            d_subdiag: Cells::new(n, T::zero()),
            two_by_two: Cells::new(n, false),
            inertia_pos: AtomicUsize::new(0),
            inertia_neg: AtomicUsize::new(0),
            inertia_zero: AtomicUsize::new(0),
            input_max: AtomicU64::new(0),
            floors: Default::default(),
            early_map,
            early_slots,
        }
    }
    #[inline]
    unsafe fn eg(&self, g: usize) -> usize {
        *self.e_of_g.get(g)
    }

    #[inline]
    pub(super) unsafe fn d_of(&self, k: usize, ncol: usize) -> (&[T], &[T], &[bool]) {
        let r = self.e_offset[k]..self.e_offset[k] + ncol;
        (
            self.d_diag.slice(r.clone()),
            self.d_subdiag.slice(r.clone()),
            self.two_by_two.slice(r),
        )
    }

    unsafe fn place_delayed(&self, s: usize, eoff: usize, sym: &SymbolicFactorization) {
        let pv = self.pivots.get(s);
        for p in 0..pv.npiv {
            let g = pv.rows[p] as usize;
            let e = eoff + p;
            self.e_of_g.set(g, e);
            self.perm.set(e, sym.perm[g]);
            self.d_diag.set(e, pv.d_diag[p]);
            self.d_subdiag.set(e, pv.d_subdiag[p]);
            self.two_by_two.set(e, pv.two_by_two[p]);
        }
    }
}

fn ldlt_emit_and_free<T: Scalar>(
    k: usize,
    emit: &LlEmitLdlt<T>,
    sym: &SymbolicFactorization,
    sched: &LlSchedule,
    pools: &BkPools<T>,
) {
    let (ncol, off_rows, d) = if emit.delays {
        // SAFETY: `k` was factored before post-forest emit.
        let pv = unsafe { emit.pivots.get(k) };
        if pv.npiv == 0 {
            return;
        }
        (
            pv.npiv,
            pv.off_rows(sched, k, sym.supernodes[k].ncol),
            (
                pv.d_diag.as_slice(),
                pv.d_subdiag.as_slice(),
                pv.two_by_two.as_slice(),
            ),
        )
    } else {
        let ncol = sym.supernodes[k].ncol;
        (
            ncol,
            &sched.rows(k)[ncol..],
            // SAFETY: `k` is finished and its `d` entries are published.
            unsafe { emit.d_of(k, ncol) },
        )
    };
    let m = off_rows.len();
    // SAFETY: the owner of supernode `k` emits it exactly once, after its
    // last updater has read the panel (refcount zero) or after the forest is
    // done, and nobody reads it afterwards.
    let rows = unsafe { emit.arena.rows_mut(k) };
    for (r, &g) in rows[..m].iter_mut().zip(off_rows) {
        *r = unsafe { emit.eg(g as usize) } as u32;
    }
    let out = unsafe { emit.arena.finish_slot(k, ncol, m, Some(d), &pools.finish) };
    unsafe { emit.panels.set(k, out) };
}

#[allow(clippy::too_many_arguments)]
fn factor_left_looking<T: Scalar>(
    sym: &SymbolicFactorization,
    sched: &LlSchedule,
    inp: Input<T>,
    scale: Option<&[f64]>,
    opts: &Settings,
    delay_growth: f64,
    storage: Option<PanelStorage<T>>,
    pools: &BkPools<T>,
) -> Result<Option<LdltNumeric<T>>, RslabError> {
    let n = sym.n;
    let ns = sym.supernodes.len();
    let perturb_floor = static_pivot_floor(inp.values(), opts);

    let mut kt = opts.kernel();
    kt.pivot_threshold = opts.threshold(crate::numeric::settings::FactorPath::Ldlt);
    let early_targets = super::node::early_targets_ldlt::<T>(sym, sched, &kt.k, delay_growth > 0.0);
    let mut records = pools.pivots.lock().unwrap_or_else(|e| e.into_inner());
    let emit = LlEmitLdlt::<T>::new(
        sym,
        sched,
        delay_growth,
        storage,
        std::mem::take(&mut *records),
        &early_targets,
    );
    let ctx = FactorCtx {
        sym,
        inp,
        sched,
        perturb_floor,
        kt,
    };
    let advance_early = |s: usize,
                         done: &[std::sync::atomic::AtomicBool],
                         gate: &std::sync::atomic::AtomicUsize| {
        emit.advance_early(s, ctx, pools, done, gate)
    };
    let factor_node = |s: usize| {
        let res = emit.factor_node(s, ctx, pools);
        // SAFETY: `factor_node(s)` finished after its early gate closed; no task accesses slot `s` again.
        unsafe { emit.early_slots.release_node(&emit.early_map, s) };
        res
    };
    let emit_free = |k: usize| {
        if !emit.delays {
            ldlt_emit_and_free(k, &emit, sym, sched, pools);
        }
    };
    // https://github.com/milanofthe/rslab/issues/288
    let forest = crate::numeric::supernodal::ll_forest(
        sym,
        sched,
        &emit.refcount,
        &early_targets,
        crate::dense::gemm_backend::gemm_rate::<T>(),
        crate::parallel::SCAN_RATE.of::<T>(),
        &advance_early,
        &factor_node,
        &emit_free,
    );
    if emit.overflowed.load(Ordering::Acquire) {
        *records = emit.pivots;
        return Ok(None);
    }
    forest?;
    #[cfg(test)]
    debug_assert_eq!(emit.early_slots.populated_count(), 0);
    let (widths, e_offset, delayed, forced) = if emit.delays {
        let npiv = |s: usize| unsafe { emit.pivots.get(s) }.npiv;
        let mut eoff = Vec::with_capacity(ns);
        let mut at = 0usize;
        for s in 0..ns {
            eoff.push(at);
            at += npiv(s);
        }
        debug_assert_eq!(at, n, "every column pivoted once");
        for (s, &off) in eoff.iter().enumerate() {
            // SAFETY: each supernode placed once, after the forest.
            unsafe { emit.place_delayed(s, off, sym) };
        }
        if kt.workers <= 1 || rspool::threads() <= 1 {
            (0..ns).for_each(|k| ldlt_emit_and_free(k, &emit, sym, sched, pools));
        } else {
            rspool::ranges(ns, rspool::Work::ns(f64::INFINITY), |r| {
                r.for_each(|k| ldlt_emit_and_free(k, &emit, sym, sched, pools))
            });
        }
        let delayed: usize = (0..ns)
            .map(|s| unsafe { emit.pivots.get(s) }.passed())
            .sum();
        let forced: usize = (0..ns).map(|s| unsafe { emit.pivots.get(s) }.forced).sum();
        let widths: Vec<usize> = (0..ns).map(npiv).collect();
        (widths, eoff, delayed, forced)
    } else {
        let widths: Vec<usize> = sym.supernodes.iter().map(|sn| sn.ncol).collect();
        (widths, emit.e_offset.clone(), 0, 0)
    };
    let kept: Vec<bool> = widths.iter().map(|&w| w > 0).collect();
    let supernode_parent = crate::symbolic::supernode_parents(&sym.supernodes, &kept);
    let LlEmitLdlt {
        arena,
        panels,
        pivots,
        perm,
        d_diag,
        d_subdiag,
        two_by_two,
        inertia_pos,
        inertia_neg,
        inertia_zero,
        input_max,
        floors,
        ..
    } = emit;
    *records = pivots;
    let mut ld_max = 0.0f64;
    let (factor, n_zeros) = arena.finish(n, widths.iter().copied(), |s| {
        let out = std::mem::take(unsafe { panels.get_mut(s) });
        ld_max = ld_max.max(out.ld_max);
        out
    });
    let perm: Vec<usize> = (0..n).map(|e| unsafe { *perm.get(e) }).collect();
    let d_diag: Vec<T> = (0..n).map(|e| unsafe { *d_diag.get(e) }).collect();
    let d_subdiag: Vec<T> = (0..n).map(|e| unsafe { *d_subdiag.get(e) }).collect();
    let two_by_two: Vec<bool> = (0..n).map(|e| unsafe { *two_by_two.get(e) }).collect();
    let mut floors = floors.into_inner().unwrap_or_else(|e| e.into_inner());
    floors.sort_unstable_by_key(|&(s, k, _)| e_offset[s] + k);
    let floors = floors
        .into_iter()
        .map(|(s, k, delta)| {
            let e = e_offset[s] + k;
            let i = perm[e];
            let s = scale.map_or(1.0, |s| s[i]);
            PivotFloor {
                row: i,
                col: i,
                delta: delta * T::from_real((s * s).recip()),
            }
        })
        .collect();
    let inertia = Inertia::new(
        inertia_pos.load(Ordering::Relaxed),
        inertia_neg.load(Ordering::Relaxed),
        inertia_zero.load(Ordering::Relaxed),
    );

    let (d_inv_diag, d_inv_subdiag, singular) =
        LdltPivots::inv_of(&d_diag, &d_subdiag, &two_by_two);

    Ok(Some(LdltNumeric {
        factor,
        pivots: LdltPivots {
            n,
            d_diag,
            d_subdiag,
            d_inv_diag,
            d_inv_subdiag,
            singular,
            two_by_two,
            perm,
            supernode_parent,
            floors,
            inertia,
        },
        n_zeros,
        growth: ld_max / f64::from_bits(input_max.into_inner()),
        delayed,
        forced,
        delays_dropped: false,
    }))
}
