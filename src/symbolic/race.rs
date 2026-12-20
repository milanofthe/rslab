//! The ordering candidates of an analysis and the race among them.
//!
//! A candidate runs only the *prefix* of the analysis: its ordering, the
//! elimination tree and the column counts, read through the permutation,
//! which give its exact factor size. The race keeps the smallest; the
//! winner alone gets the *finish*: the postorder, the merge-biased
//! renumbering and the supernodes. Both the tree and the counts are
//! invariant under the postorder (a relabelling of the tree), so the
//! candidates skip it.

use super::column_counts::total_factor_nnz;
use super::ordering_graph::{structure, OrderingGraph};
use super::progress::{Parts, Reports};
use super::supernode::{
    find_supernodes, pick_amalgamation_strategy, predict_merges, AmalgamationStrategy,
};
use super::{OrderingMethod, SymbolicFactorization};
use crate::constants::{RACE_ASSUMED_WORKERS, RACE_ENSEMBLE_SIZE};
use crate::error::RslabError;
use crate::numeric::settings::{Amalgamation, Settings};
use crate::ordering::elimination_tree::EliminationTree;
use crate::ordering::postorder::{biased_postorder, postorder};
use crate::sparse::csc::CscPattern;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

pub(super) struct Prefix {
    perm: Vec<usize>,
    etree: EliminationTree,
    col_counts: Vec<usize>,
    factor_nnz: usize,
    method: OrderingMethod,
}

fn prefix_flops(px: &Prefix) -> u64 {
    px.col_counts.iter().map(|&c| (c * c) as u64).sum()
}

// https://github.com/milanofthe/rslab/issues/291
fn prefix_work(px: &Prefix, workers: usize) -> u64 {
    let mut chain = vec![0u64; px.col_counts.len()];
    let mut longest = 0;
    for (j, &c) in px.col_counts.iter().enumerate() {
        let here = chain[j] + (c * c) as u64;
        longest = longest.max(here);
        if let Some(p) = px.etree.parent[j] {
            debug_assert!(p > j, "not an elimination tree");
            chain[p] = chain[p].max(here);
        }
    }
    (prefix_flops(px) / workers.max(1) as u64).max(longest)
}

// https://github.com/milanofthe/rslab/issues/291
pub(crate) fn least<T, K: Ord>(
    candidates: impl IntoIterator<Item = T>,
    size: impl Fn(&T) -> K,
) -> Option<T> {
    (candidates.into_iter()).reduce(|a, b| if size(&b) < size(&a) { b } else { a })
}

pub(super) fn alone(
    graph: &OrderingGraph,
    settings: &Settings,
    method: OrderingMethod,
) -> Result<Prefix, RslabError> {
    let ordered = settings.ordering.permutation.is_none();
    let parts = Parts::new(usize::from(ordered), 1, false, 0);
    let reports = match ordered {
        true => parts.stage(0),
        false => parts.known(),
    };
    let px = prefix(
        graph,
        settings,
        method,
        rslab_metis::constants::SEED,
        None,
        &reports,
    );
    parts.finish();
    px
}

fn prefix(
    graph: &OrderingGraph,
    settings: &Settings,
    method: OrderingMethod,
    nd_seed: u64,
    stop: Option<&Arc<AtomicBool>>,
    reports: &Reports,
) -> Result<Prefix, RslabError> {
    match &settings.ordering.permutation {
        Some(p) => given(graph, p, method, reports),
        None => Ok(from(graph.order(method, nd_seed, stop, reports)?, method)),
    }
}

fn given(
    graph: &OrderingGraph,
    p: &[usize],
    method: OrderingMethod,
    reports: &Reports,
) -> Result<Prefix, RslabError> {
    let perm = checked_permutation(p, graph.pattern.n)?;
    let s = structure(graph.pattern, perm, reports.structure.as_ref());
    Ok(from(s, method))
}

fn from(s: super::ordering_graph::Structure, method: OrderingMethod) -> Prefix {
    Prefix {
        factor_nnz: total_factor_nnz(&s.col_counts),
        perm: s.perm,
        etree: s.etree,
        col_counts: s.col_counts,
        method,
    }
}

pub(super) fn paired(pattern: &CscPattern<i32>, px: Prefix, mate: &[Option<usize>]) -> Prefix {
    let perm = super::pairs::adjacent(&px.perm, mate);
    match perm == px.perm {
        true => px,
        false => from(structure(pattern, perm, None), px.method),
    }
}

fn checked_permutation(p: &[usize], n: usize) -> Result<Vec<usize>, RslabError> {
    let mut seen = vec![false; n];
    if p.len() != n
        || !p
            .iter()
            .all(|&k| k < n && !std::mem::replace(&mut seen[k], true))
    {
        return Err(RslabError::InvalidInput(format!(
            "given ordering is not a permutation of 0..{n}"
        )));
    }
    Ok(p.to_vec())
}

pub(super) fn race(
    graph: &OrderingGraph,
    settings: &Settings,
    amd: Option<&[usize]>,
) -> Result<Prefix, RslabError> {
    use std::sync::atomic::Ordering;
    use std::sync::OnceLock;
    let r = &settings.tuning.race;
    if r.candidates.is_empty() {
        return Err(RslabError::InvalidInput(
            "ordering race without candidates".to_string(),
        ));
    }
    if let Some(bad) = r
        .candidates
        .iter()
        .find(|m| matches!(m, OrderingMethod::Auto | OrderingMethod::MetisND))
    {
        return Err(RslabError::InvalidInput(format!(
            "{bad:?} is not a race candidate (nested dissection joins by its own gates)"
        )));
    }
    let seed = rslab_metis::constants::SEED;
    let n = graph.pattern.n;
    let makes_nd_count =
        |px: &Prefix| n > r.nd_min_n && prefix_work(px, RACE_ASSUMED_WORKERS) >= r.nd_min_work;
    let is_amd = |m: &OrderingMethod| *m == OrderingMethod::Amd;
    let ordering_ns =
        graph.pattern.row_idx.len() as f64 * super::ordering_graph::ORDER_RATE.ns_per_op();
    let amd = amd.filter(|_| r.candidates.iter().any(is_amd));
    let seeded = amd.is_some();
    let k = r.candidates.len() - usize::from(seeded);
    let ensemble = RACE_ENSEMBLE_SIZE;
    let parts = Parts::new(k, k + usize::from(seeded), n > r.nd_min_n, ensemble);
    let known = match amd {
        Some(p) => {
            let work = rspool::Work::ns(ordering_ns);
            let (known, ()) = rspool::join(
                work,
                || given(graph, p, OrderingMethod::Amd, &parts.known()),
                || graph.prepare(),
            );
            Some(known?)
        }
        _ => {
            graph.prepare();
            None
        }
    };
    let todo: Vec<OrderingMethod> = (r.candidates.iter())
        .filter(|m| !(seeded && is_amd(m)))
        .copied()
        .collect();
    let all = rspool::Work::ns(ordering_ns * todo.len() as f64);
    let side_tasks = todo.len() + usize::from(n > r.nd_min_n);
    let side = rspool::Work::ns(ordering_ns * side_tasks as f64).width(side_tasks) > 1;
    let speculate = n > r.nd_min_n && side && known.as_ref().is_none_or(makes_nd_count);
    let stop = Arc::new(AtomicBool::new(false));
    let nd: Vec<OnceLock<Option<Prefix>>> = (0..ensemble).map(|_| OnceLock::new()).collect();
    let started: Vec<AtomicBool> = (0..ensemble).map(|_| AtomicBool::new(false)).collect();
    let scoped = if n > r.nd_min_n {
        rspool::Work::ns(f64::INFINITY)
    } else {
        all
    };
    // https://github.com/milanofthe/rslab/issues/291
    let (best, last_err, seeds) = rspool::scope(scoped, |sc| {
        let start = |i: usize| {
            if !started[i].swap(true, Ordering::Relaxed) {
                let (nd, stop, parts) = (&nd, &stop, &parts);
                sc.spawn(Box::new(move |_: &dyn rspool::Spawn<'_>| {
                    let px = prefix(
                        graph,
                        settings,
                        OrderingMethod::MetisND,
                        seed + i as u64,
                        Some(stop),
                        &parts.seed(i),
                    );
                    let _ = nd[i].set(px.ok());
                }));
            }
        };
        if speculate {
            start(0);
        }
        let ran = match todo.split_first() {
            Some((&first, rest)) => {
                let (head, tail) = rspool::join(
                    all,
                    || prefix(graph, settings, first, seed, None, &parts.stage(0)),
                    || {
                        let work = rspool::Work::ns(ordering_ns * rest.len() as f64);
                        rspool::map(rest.len(), work, |i| {
                            prefix(graph, settings, rest[i], seed, None, &parts.stage(1 + i))
                        })
                    },
                );
                std::iter::once(head).chain(tail).collect()
            }
            None => Vec::new(),
        };
        let (mut known, mut ran) = (known.map(Ok), ran.into_iter());
        let results = (r.candidates.iter()).filter_map(|m| {
            if seeded && is_amd(m) {
                known.take()
            } else {
                ran.next()
            }
        });
        let mut last_err: Option<RslabError> = None;
        let ok = results.filter_map(|r| r.map_err(|e| last_err = Some(e)).ok());
        let best = least(ok, |px| px.factor_nnz);
        let seeds = match &best {
            Some(champ) if makes_nd_count(champ) => {
                if settings.ordering.ensemble && prefix_flops(champ) >= r.ensemble_min_flops {
                    ensemble
                } else {
                    1
                }
            }
            _ => 0,
        };
        if seeds == 0 {
            stop.store(true, Ordering::Relaxed);
        }
        parts.decide(seeds);
        for i in 0..seeds {
            start(i);
        }
        (best, last_err, seeds)
    });
    parts.finish();
    let nd = (nd.into_iter().take(seeds)).filter_map(|slot| slot.into_inner().flatten());
    let nd = least(nd, |px| px.factor_nnz);
    least(best.into_iter().chain(nd), |px| px.factor_nnz).ok_or_else(|| {
        last_err.unwrap_or_else(|| {
            RslabError::InvalidInput("ordering race: no candidate succeeded".to_string())
        })
    })
}

pub(super) fn finish(
    px: Prefix,
    full: CscPattern<i32>,
    params: &Amalgamation,
) -> Result<SymbolicFactorization, RslabError> {
    let n = full.n;
    let (post, post_inv) = postorder(&px.etree);
    let mut perm: Vec<usize> = post.iter().map(|&p| px.perm[p]).collect();
    let mut etree = relabel(&px.etree, &post, &post_inv);
    let mut col_counts: Vec<usize> = post.iter().map(|&old| px.col_counts[old]).collect();

    let strategy = match params.strategy {
        AmalgamationStrategy::Auto => pick_amalgamation_strategy(&etree),
        concrete => concrete,
    };
    let params = Amalgamation {
        strategy,
        ..params.clone()
    };
    if strategy == AmalgamationStrategy::Renumber {
        let bias = predict_merges(&etree, &col_counts, &params);
        if bias.iter().any(|&b| b) {
            let (post2, post2_inv) = biased_postorder(&etree, &bias);
            perm = post2.iter().map(|&p| perm[p]).collect();
            etree = relabel(&etree, &post2, &post2_inv);
            col_counts = post2.iter().map(|&old| col_counts[old]).collect();
        }
    }
    let perm_inv = crate::ordering::inverse(&perm);
    debug_assert!({
        let s = structure(&full, perm.clone(), None);
        s.etree.parent == etree.parent && s.col_counts == col_counts
    });
    let supernodes = find_supernodes(&etree, &col_counts, &params);
    Ok(SymbolicFactorization {
        n,
        perm,
        perm_inv,
        supernodes,
        factor_nnz: px.factor_nnz,
        pattern: full,
        resolved_method: px.method,
        resolved_amalgamation: strategy,
    })
}

fn relabel(etree: &EliminationTree, post: &[usize], post_inv: &[usize]) -> EliminationTree {
    EliminationTree {
        parent: post
            .iter()
            .map(|&old| etree.parent[old].map(|p| post_inv[p]))
            .collect(),
        n: etree.n,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn star_pattern(n: usize) -> CscPattern<i32> {
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::with_capacity(3 * n - 2);
        col_ptr.push(0);
        for r in 0..n {
            row_idx.push(r as i32);
        }
        col_ptr.push(row_idx.len() as i32);
        for j in 1..n {
            row_idx.push(0);
            row_idx.push(j as i32);
            col_ptr.push(row_idx.len() as i32);
        }
        CscPattern {
            n,
            col_ptr,
            row_idx,
        }
    }

    #[test]
    fn race_keeps_amf_and_rcm_candidates_above_nd_min_n() {
        let n = 32;
        let full = star_pattern(n);
        let graph = OrderingGraph::new(&full);
        let hub_first: Vec<usize> = (0..n).collect();
        let mut settings = Settings::default();
        settings.tuning.race.nd_min_n = 0;
        settings.tuning.race.nd_min_work = u64::MAX;

        settings.tuning.race.candidates = vec![OrderingMethod::Amd, OrderingMethod::Amf];
        let amf = race(&graph, &settings, Some(&hub_first)).unwrap();
        assert_eq!(amf.method, OrderingMethod::Amf);
        assert_eq!(amf.factor_nnz, 2 * n - 1);

        settings.tuning.race.candidates = vec![OrderingMethod::Amd, OrderingMethod::Rcm];
        let rcm = race(&graph, &settings, Some(&hub_first)).unwrap();
        assert_eq!(rcm.method, OrderingMethod::Rcm);
        assert_eq!(rcm.factor_nnz, 2 * n - 1);

        settings.tuning.race.candidates = vec![
            OrderingMethod::Amd,
            OrderingMethod::Amf,
            OrderingMethod::Rcm,
        ];
        let all = race(&graph, &settings, Some(&hub_first)).unwrap();
        assert_ne!(all.method, OrderingMethod::Amd);
        assert_eq!(all.factor_nnz, 2 * n - 1);
    }
}
