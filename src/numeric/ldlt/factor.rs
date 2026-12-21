//! The numeric LDL^T factorization: the permuted input, the left-looking
//! driver over the assembly forest, and the emit of each finished panel.

use super::bunch_kaufman::BkPools;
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
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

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
}

pub(crate) fn factor_numeric<T: Scalar>(
    symb: &SupernodalAnalysis,
    a: &CscMatrix<T>,
    scale: Option<&[f64]>,
    opts: &Settings,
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
        factor_left_looking(sym, sched, inp, scale, opts, storage, pools)
    })
}

pub(super) struct LlEmitLdlt<T> {
    pub(super) refcount: Vec<AtomicUsize>,
    pub(super) e_offset: Vec<usize>,
    pub(super) arena: PanelArena<T>,
    pub(super) panels: Cells<PanelOut>,
    pub(super) e_of_g: Cells<usize>,
    pub(super) perm: Cells<usize>,
    pub(super) d_diag: Cells<T>,
    pub(super) d_subdiag: Cells<T>,
    pub(super) two_by_two: Cells<bool>,
    pub(super) inertia_pos: AtomicUsize,
    pub(super) inertia_neg: AtomicUsize,
    pub(super) inertia_zero: AtomicUsize,
    pub(super) input_max: AtomicU64,
    pub(super) floors: std::sync::Mutex<Vec<(usize, T)>>,
    pub(super) early_map: Vec<u32>,
    pub(super) early_slots:
        crate::numeric::supernodal::analysis::EarlySlots<super::node::EarlyLdltFront<T>>,
}

impl<T: Scalar> LlEmitLdlt<T> {
    pub(super) fn planned_bytes(n: usize, ns: usize) -> usize {
        let per_node = std::mem::size_of::<AtomicUsize>()
            + std::mem::size_of::<usize>()
            + std::mem::size_of::<u32>()
            + std::mem::size_of::<PanelOut>()
            + PanelArena::<T>::node_overhead()
            + crate::numeric::supernodal::forest_node_overhead();
        let per_col = std::mem::size_of::<[usize; 2]>()
            + std::mem::size_of::<[T; 2]>()
            + std::mem::size_of::<bool>();
        ns * per_node + n * per_col
    }

    fn new(
        sym: &SymbolicFactorization,
        sched: &LlSchedule,
        storage: Option<PanelStorage<T>>,
        early_targets: &[usize],
    ) -> Self {
        let nsuper = sym.supernodes.len();
        let n = sym.n;
        let (refcount, e_offset) = emit_refcount_offsets(sym, sched);
        let shapes = (0..nsuper).map(|s| {
            let w = sym.supernodes[s].ncol;
            crate::numeric::supernodal::panel::slot_sizes(w, sched.rows(s).len() - w)
        });
        let arena = match storage {
            Some(v) => PanelArena::reuse(v, shapes),
            None => PanelArena::new(shapes),
        };
        let (early_map, early_slots) =
            crate::numeric::supernodal::CmodPlan::early_slots(nsuper, early_targets);
        let early_slots = crate::numeric::supernodal::analysis::EarlySlots::from_slots(early_slots);
        LlEmitLdlt {
            refcount,
            e_offset,
            arena,
            panels: Cells::new_default(nsuper),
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
}

fn ldlt_emit_and_free<T: Scalar>(
    k: usize,
    emit: &LlEmitLdlt<T>,
    sym: &SymbolicFactorization,
    sched: &LlSchedule,
    pools: &BkPools<T>,
) {
    let ncol = sym.supernodes[k].ncol;
    let nrow = sched.rows(k).len();
    debug_assert_eq!(
        emit.arena.slot_len(k),
        crate::numeric::supernodal::panel::Layout::new(ncol, nrow - ncol).len()
    );
    // SAFETY: the owner of supernode `k` emits it exactly once, after its
    // last updater has read the panel (refcount zero), and nobody reads it
    // afterwards.
    let rows = unsafe { emit.arena.rows_mut(k) };
    for (r, &g) in rows.iter_mut().zip(&sched.rows(k)[ncol..nrow]) {
        *r = unsafe { emit.eg(g as usize) } as u32;
    }
    let d = unsafe { emit.d_of(k, ncol) };
    let out = unsafe {
        emit.arena
            .finish_slot(k, ncol, nrow - ncol, Some(d), &pools.finish)
    };
    unsafe { emit.panels.set(k, out) };
}

fn factor_left_looking<T: Scalar>(
    sym: &SymbolicFactorization,
    sched: &LlSchedule,
    inp: Input<T>,
    scale: Option<&[f64]>,
    opts: &Settings,
    storage: Option<PanelStorage<T>>,
    pools: &BkPools<T>,
) -> Result<LdltNumeric<T>, RslabError> {
    let n = sym.n;
    let perturb_floor = static_pivot_floor(inp.values(), opts);

    let kt = opts.kernel();
    let early_targets = super::node::early_targets_ldlt::<T>(sym, sched, &kt.k);
    let emit = LlEmitLdlt::<T>::new(sym, sched, storage, &early_targets);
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
    let emit_free = |k: usize| ldlt_emit_and_free(k, &emit, sym, sched, pools);
    // https://github.com/milanofthe/rslab/issues/288
    crate::numeric::supernodal::ll_forest(
        sym,
        sched,
        &emit.refcount,
        &early_targets,
        crate::dense::gemm_backend::gemm_rate::<T>(),
        crate::parallel::SCAN_RATE.of::<T>(),
        &advance_early,
        &factor_node,
        &emit_free,
    )?;
    #[cfg(test)]
    debug_assert_eq!(emit.early_slots.populated_count(), 0);
    let kept: Vec<bool> = sym.supernodes.iter().map(|sn| sn.ncol > 0).collect();
    let supernode_parent = crate::symbolic::supernode_parents(&sym.supernodes, &kept);
    let LlEmitLdlt {
        arena,
        panels,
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
    let mut ld_max = 0.0f64;
    let (factor, n_zeros) = arena.finish(n, sym.supernodes.iter().map(|sn| sn.ncol), |s| {
        let out = std::mem::take(unsafe { panels.get_mut(s) });
        ld_max = ld_max.max(out.ld_max);
        out
    });
    let perm: Vec<usize> = (0..n).map(|e| unsafe { *perm.get(e) }).collect();
    let d_diag: Vec<T> = (0..n).map(|e| unsafe { *d_diag.get(e) }).collect();
    let d_subdiag: Vec<T> = (0..n).map(|e| unsafe { *d_subdiag.get(e) }).collect();
    let two_by_two: Vec<bool> = (0..n).map(|e| unsafe { *two_by_two.get(e) }).collect();
    let mut floors = floors.into_inner().unwrap_or_else(|e| e.into_inner());
    floors.sort_unstable_by_key(|&(e, _)| e);
    let floors = floors
        .into_iter()
        .map(|(e, delta)| {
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

    Ok(LdltNumeric {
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
    })
}
