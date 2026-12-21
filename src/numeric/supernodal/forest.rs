//! The dependency-count scheduler over the assembly forest.

use super::LlSchedule;
use crate::error::RslabError;

pub(crate) const fn node_overhead() -> usize {
    std::mem::size_of::<[usize; 3]>()
        + std::mem::size_of::<f64>()
        + std::mem::size_of::<u32>()
        + std::mem::size_of::<[bool; 2]>()
}

fn build_early_triggers(
    sym: &crate::symbolic::SymbolicFactorization,
    early_targets: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let ns = sym.supernodes.len();
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut ch_buf: Vec<usize> = Vec::new();
    for &s in early_targets {
        let ch = &sym.supernodes[s].children;
        if ch.len() < 2 {
            continue;
        }
        ch_buf.clear();
        ch_buf.extend_from_slice(ch);
        ch_buf.sort_unstable();
        for &c in &ch_buf[..ch_buf.len() - 1] {
            pairs.push((c, s));
        }
        let c_last = ch_buf[ch_buf.len() - 1];
        let gch = &sym.supernodes[c_last].children;
        for &gc in gch {
            pairs.push((gc, s));
        }
        if gch.len() >= 2 {
            let gc_last = *gch.iter().max().unwrap_or(&c_last);
            for &ggc in &sym.supernodes[gc_last].children {
                pairs.push((ggc, s));
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    let mut off = vec![0usize; ns + 1];
    for &(k, _) in &pairs {
        off[k + 1] += 1;
    }
    for k in 0..ns {
        off[k + 1] += off[k];
    }
    let dst: Vec<usize> = pairs.into_iter().map(|(_, s)| s).collect();
    (off, dst)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn ll_forest(
    sym: &crate::symbolic::SymbolicFactorization,
    sched: &LlSchedule,
    refcount: &[std::sync::atomic::AtomicUsize],
    early_targets: &[usize],
    gemm_rate: &rspool::Rate,
    scan_rate: &rspool::Rate,
    advance_early: &(dyn Fn(usize, &[std::sync::atomic::AtomicBool], &std::sync::atomic::AtomicUsize)
          + Sync),
    factor_node: &(dyn Fn(usize) -> Result<(), RslabError> + Sync),
    emit_free: &(dyn Fn(usize) + Sync),
) -> Result<(), RslabError> {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    const NONE: usize = usize::MAX;
    const NONE_U32: u32 = u32::MAX;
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

    let finish_node = |s: usize| {
        let free = |k: usize| {
            if refcount[k].fetch_sub(1, Ordering::AcqRel) == 1 {
                emit_free(k);
            }
        };
        let up = sched.updaters(s);
        debug_assert!(up.windows(2).all(|w| w[0] < w[1]));
        let self_free = refcount[s].load(Ordering::Relaxed) == 0;
        let total = up.len() + usize::from(self_free);
        let work = if total >= 2 && rspool::threads() > 1 {
            let mut entries: u64 = if self_free { panel_entries(s) } else { 0 };
            for &k in up {
                let ku = k as usize;
                entries += if refcount[ku].load(Ordering::Relaxed) == 1 {
                    panel_entries(ku)
                } else {
                    1
                };
            }
            rspool::Work::of(entries as f64, scan_rate)
        } else {
            rspool::Work::ns(0.0)
        };
        if work.width(total) > 1 {
            let n_up = up.len();
            rspool::ranges(total, work, |r| {
                r.for_each(|i| {
                    if self_free {
                        if i == 0 {
                            emit_free(s);
                        } else {
                            free(up[n_up - i] as usize);
                        }
                    } else {
                        free(up[n_up - 1 - i] as usize);
                    }
                })
            });
        } else {
            up.iter().rev().for_each(|&k| free(k as usize));
            if self_free {
                emit_free(s);
            }
        }
        if let Some(step) = steps.as_ref().and_then(|st| st.add(panel_entries(s))) {
            rsprobe::progress!(step, crate::constants::PROGRESS_STEPS);
        }
    };

    let run_serial = || {
        for (s, supernode) in sym.supernodes.iter().enumerate() {
            debug_assert!(supernode.children.iter().all(|&c| c < s));
            if failed.load(Ordering::Relaxed) {
                break;
            }
            let _front = rsprobe::scope!(TRACE, "front");
            rsprobe::add!(DEBUG, "fronts", 1);
            if let Err(e) = factor_node(s) {
                failed.store(true, Ordering::Relaxed);
                if let Ok(mut slot) = error.lock() {
                    slot.get_or_insert(e);
                }
                break;
            }
            finish_node(s);
        }
    };

    let ns = sym.supernodes.len();
    let total_flops: f64 = if rspool::threads() > 1 && ns > 1 {
        sym.supernodes
            .iter()
            .map(|sn| (sn.nrow as f64) * (sn.nrow as f64) * (sn.ncol as f64))
            .sum()
    } else {
        0.0
    };
    let forest_work = rspool::Work::of(total_flops, gemm_rate);
    if rspool::threads() == 1 || ns <= 1 || forest_work.width(usize::MAX) < 2 {
        run_serial();
    } else {
        let has_early = !early_targets.is_empty();
        let mut early_idx = if has_early {
            vec![NONE_U32; ns]
        } else {
            Vec::new()
        };
        for (ei, &s) in early_targets.iter().enumerate() {
            early_idx[s] = ei as u32;
        }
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
                && (!has_early || early_idx[s] == NONE_U32)
                && s + 1 - first == count
                && rspool::Work::of(work, gemm_rate).width(2) == 1;
        }
        let mut roots = Vec::new();
        for s in 0..ns {
            let p = sched.parent[s];
            if fused[s] && (p == NONE || !fused[p]) {
                roots.push((sub_first[s], s));
            } else if !fused[s] && sym.supernodes[s].children.is_empty() {
                roots.push((s, s));
            }
        }
        if roots.len() <= 1 && !has_early {
            run_serial();
        } else {
            let pending: Vec<AtomicUsize> = sym
                .supernodes
                .iter()
                .map(|sn| AtomicUsize::new(sn.children.len()))
                .collect();
            let early_gate: Vec<AtomicUsize> = (0..early_targets.len())
                .map(|_| AtomicUsize::new(0))
                .collect();
            let done: Vec<AtomicBool> = if has_early {
                (0..ns).map(|_| AtomicBool::new(false)).collect()
            } else {
                Vec::new()
            };
            let (trig_off, trig_dst) = if has_early {
                build_early_triggers(sym, early_targets)
            } else {
                (Vec::new(), Vec::new())
            };
            let state = ForestState {
                parent: &sched.parent,
                pending: &pending,
                has_early,
                early_idx: &early_idx,
                early_gate: &early_gate,
                done: &done,
                trig_off: &trig_off,
                trig_dst: &trig_dst,
                failed: &failed,
                error: &error,
                advance_early,
                factor_node,
                finish_node: &finish_node,
            };
            let state_ref = &state;
            rspool::scope(forest_work, |sc| {
                for (first, last) in roots {
                    sc.spawn(Box::new(move |sc: &dyn rspool::Spawn<'_>| {
                        run_forest_chain(state_ref, first, last, sc);
                    }));
                }
            });
        }
    }
    match error.into_inner() {
        Ok(Some(e)) => Err(e),
        _ => Ok(()),
    }
}

struct ForestState<'a> {
    parent: &'a [usize],
    pending: &'a [std::sync::atomic::AtomicUsize],
    has_early: bool,
    early_idx: &'a [u32],
    early_gate: &'a [std::sync::atomic::AtomicUsize],
    done: &'a [std::sync::atomic::AtomicBool],
    trig_off: &'a [usize],
    trig_dst: &'a [usize],
    failed: &'a std::sync::atomic::AtomicBool,
    error: &'a std::sync::Mutex<Option<RslabError>>,
    advance_early: &'a (dyn Fn(usize, &[std::sync::atomic::AtomicBool], &std::sync::atomic::AtomicUsize)
             + Sync),
    factor_node: &'a (dyn Fn(usize) -> Result<(), RslabError> + Sync),
    finish_node: &'a (dyn Fn(usize) + Sync),
}

fn run_early_task<'s>(st: &'s ForestState<'s>, target: usize, sc: &dyn rspool::Spawn<'s>) {
    use std::sync::atomic::Ordering;
    if st.failed.load(Ordering::Relaxed) {
        return;
    }
    let gate = &st.early_gate[st.early_idx[target] as usize];
    let mut cur = gate.load(Ordering::Acquire);
    loop {
        if cur & 1 != 0 {
            return;
        }
        match gate.compare_exchange_weak(cur, cur + 2, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => break,
            Err(now) => cur = now,
        }
    }
    struct UnwindGate<'a>(&'a std::sync::atomic::AtomicUsize, bool);
    impl Drop for UnwindGate<'_> {
        fn drop(&mut self) {
            if self.1 {
                self.0.fetch_sub(2, Ordering::Release);
            }
        }
    }
    let mut guard = UnwindGate(gate, true);
    (st.advance_early)(target, st.done, gate);
    guard.1 = false;
    if gate.fetch_sub(2, Ordering::AcqRel) == 1 + 2 {
        run_forest_from(st, target, sc);
    }
}

fn run_forest_node<'s>(st: &'s ForestState<'s>, s: usize, sc: &dyn rspool::Spawn<'s>) -> bool {
    use std::sync::atomic::Ordering;
    if st.failed.load(Ordering::Relaxed) {
        return false;
    }
    let _front = rsprobe::scope!(TRACE, "front");
    rsprobe::add!(DEBUG, "fronts", 1);
    if let Err(e) = (st.factor_node)(s) {
        st.failed.store(true, Ordering::Relaxed);
        if let Ok(mut slot) = st.error.lock() {
            slot.get_or_insert(e);
        }
        return false;
    }
    if st.has_early {
        st.done[s].store(true, Ordering::Release);
        for &target in &st.trig_dst[st.trig_off[s]..st.trig_off[s + 1]] {
            let tei = st.early_idx[target] as usize;
            if st.early_gate[tei].load(Ordering::Acquire) & 1 == 0 {
                sc.spawn(Box::new(move |sc: &dyn rspool::Spawn<'_>| {
                    run_early_task(st, target, sc);
                }));
            }
        }
    }
    (st.finish_node)(s);
    true
}

fn run_forest_from<'s>(st: &'s ForestState<'s>, mut s: usize, sc: &dyn rspool::Spawn<'s>) {
    use std::sync::atomic::Ordering;
    loop {
        if !run_forest_node(st, s, sc) {
            return;
        }
        let p = st.parent[s];
        if p == usize::MAX || st.pending[p].fetch_sub(1, Ordering::AcqRel) != 1 {
            return;
        }
        if st.has_early {
            let ei = st.early_idx[p];
            if ei != u32::MAX && st.early_gate[ei as usize].fetch_or(1, Ordering::AcqRel) != 0 {
                return;
            }
        }
        s = p;
    }
}

fn run_forest_chain<'s>(
    st: &'s ForestState<'s>,
    first: usize,
    last: usize,
    sc: &dyn rspool::Spawn<'s>,
) {
    for s in first..last {
        if !run_forest_node(st, s, sc) {
            return;
        }
    }
    run_forest_from(st, last, sc);
}
