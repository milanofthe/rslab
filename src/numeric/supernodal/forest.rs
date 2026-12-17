//! The dependency-count scheduler over the assembly forest.

use super::LlSchedule;
use crate::error::RslabError;

pub(crate) const fn node_overhead() -> usize {
    std::mem::size_of::<[usize; 3]>() + std::mem::size_of::<f64>() + std::mem::size_of::<bool>()
}

pub(crate) fn ll_forest(
    sym: &crate::symbolic::SymbolicFactorization,
    sched: &LlSchedule,
    refcount: &[std::sync::atomic::AtomicUsize],
    factor_node: &(dyn Fn(usize) -> Result<(), RslabError> + Sync),
    emit_free: &(dyn Fn(usize) + Sync),
) -> Result<(), RslabError> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    const NONE: usize = usize::MAX;
    let _s = rsprobe::scope!(DEBUG, "tree");
    // https://github.com/milanofthe/rslab/issues/289
    let panel_entries = |s: usize| (sym.supernodes[s].nrow * sym.supernodes[s].ncol) as u64;
    let active = rsprobe::active!();
    let total: u64 = match active {
        true => (0..sym.supernodes.len()).map(panel_entries).sum(),
        false => 0,
    };
    let steps = crate::progress::Steps::new(active, total);
    let failed = AtomicBool::new(false);
    let error = std::sync::Mutex::new(None);

    let node = |s: usize| -> bool {
        if failed.load(Ordering::Relaxed) {
            return false;
        }
        let _front = rsprobe::scope!(TRACE, "front");
        rsprobe::add!(DEBUG, "fronts", 1);
        if let Err(e) = factor_node(s) {
            failed.store(true, Ordering::Relaxed);
            if let Ok(mut slot) = error.lock() {
                slot.get_or_insert(e);
            }
            return false;
        }
        let free = |k: usize| {
            if refcount[k].fetch_sub(1, Ordering::AcqRel) == 1 {
                emit_free(k);
            }
        };
        let up = sched.updaters(s);
        debug_assert!(up.windows(2).all(|w| w[0] < w[1]));
        if up.len() >= crate::constants::FREE_PAR_MIN_UPDATERS {
            rspool::ranges(up.len(), rspool::Work::ns(f64::INFINITY), |r| {
                r.for_each(|i| free(up[i] as usize))
            });
        } else {
            up.iter().for_each(|&k| free(k as usize));
        }
        if refcount[s].load(Ordering::Relaxed) == 0 {
            emit_free(s);
        }
        if let Some(step) = steps.as_ref().and_then(|st| st.add(panel_entries(s))) {
            rsprobe::progress!(step, crate::constants::PROGRESS_STEPS);
        }
        true
    };
    if rspool::threads() == 1 {
        for (s, supernode) in sym.supernodes.iter().enumerate() {
            debug_assert!(supernode.children.iter().all(|&c| c < s));
            if !node(s) {
                break;
            }
        }
    } else {
        let ns = sym.supernodes.len();
        let mut sub_first = vec![0usize; ns];
        let mut sub_count = vec![0usize; ns];
        let mut sub_work = vec![0.0f64; ns];
        let mut fused = vec![false; ns];
        for (s, sn) in sym.supernodes.iter().enumerate() {
            let mut first = s;
            let mut count = 1usize;
            let mut contig = true;
            let mut work = (sn.nrow as f64) * (sn.ncol as f64) * (sn.ncol as f64);
            for &c in &sn.children {
                first = first.min(sub_first[c]);
                count += sub_count[c];
                contig &= fused[c];
                work += sub_work[c];
            }
            sub_first[s] = first;
            sub_count[s] = count;
            sub_work[s] = work;
            fused[s] = contig
                && s + 1 - first == count
                && rspool::Work::ns(work * crate::constants::GEMM_NS_PER_FLOP as f64).width(2) == 1;
        }
        let pending: Vec<AtomicUsize> = sym
            .supernodes
            .iter()
            .map(|sn| AtomicUsize::new(sn.children.len()))
            .collect();
        let mut roots = Vec::new();
        for s in 0..ns {
            let p = sched.parent[s];
            if fused[s] && (p == NONE || !fused[p]) {
                roots.push((sub_first[s], s));
            } else if !fused[s] && sym.supernodes[s].children.is_empty() {
                roots.push((s, s));
            }
        }
        let node: &(dyn Fn(usize) -> bool + Sync) = &node;
        let (parent, pending) = (&sched.parent[..], &pending[..]);
        rspool::scope(rspool::Work::ns(f64::INFINITY), |sc| {
            for (first, last) in roots {
                sc.spawn(Box::new(move |_sc: &dyn rspool::Spawn<'_>| {
                    for s in first..=last {
                        if !node(s) {
                            return;
                        }
                    }
                    let mut s = last;
                    loop {
                        let p = parent[s];
                        if p == NONE || pending[p].fetch_sub(1, Ordering::AcqRel) != 1 {
                            return;
                        }
                        if !node(p) {
                            return;
                        }
                        s = p;
                    }
                }));
            }
        });
    }
    match error.into_inner() {
        Ok(Some(e)) => Err(e),
        _ => Ok(()),
    }
}
