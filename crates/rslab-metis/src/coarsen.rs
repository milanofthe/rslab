//! Multilevel coarsening.
//!
//! Sorted Heavy-Edge Matching (SHEM): iterate vertices in ascending
//! degree order (ties broken by a seeded random permutation) and, for
//! each unmatched vertex, pair it with its unmatched neighbor of
//! maximum edge weight (ties broken by lower vertex id). Visiting
//! low-degree vertices first - the "sorted" in SHEM - keeps a leaf
//! from being stranded when its sole neighbor is claimed by a
//! higher-degree vertex. If the coarse graph keeps more than the
//! configured share of the vertices (default 0.85 per METIS 5.2.0), a
//! simple 2-hop fallback pairs unmatched vertices that share a common
//! neighbor. This keeps power-law-degree KKT graphs from stalling
//! the coarsening pipeline.
//!
//! Contraction then folds the fine graph into a coarse graph:
//! parallel edges between the same coarse endpoints are **summed**,
//! self-loops (edges inside a merged pair) are **dropped**, vertex
//! weights accumulate.
//!
//! References:
//! - Karypis & Kumar, "A Fast and High Quality Multilevel Scheme",
//!   section 3.1 (matching) and section 3.2 (graph contraction).
//! - METIS 5.2.0 `libmetis/coarsen.c` (`Match_SHEM`, `Match_2Hop`,
//!   `CreateCoarseGraph`).

use crate::graph::Graph;
use crate::rng::SplitMix;
use crate::MetisOptions;
use rslab_ordering_core::OrderingError;

const UNMATCHED: i32 = -1;

/// Output of one coarsening level.
#[derive(Debug)]
pub struct CoarseGraph {
    /// Coarser graph.
    pub graph: Graph,
    /// Map from fine vertex index to coarse vertex index. Length
    /// `fine.nvtxs`.
    pub cmap: Vec<i32>,
}

/// Coarsening-pass diagnostics (accumulated into `MetisStats`).
#[derive(Debug, Default)]
pub struct CoarsenCounters {
    pub n_two_hop_fallbacks: u32,
}

fn sort_by_degree(fine: &Graph, order: &[i32], sorted: &mut Vec<i32>, count: &mut Vec<usize>) {
    let n = fine.nvtxs as usize;
    let mut max_deg = 0usize;
    let mut min_deg = usize::MAX;
    for v in 0..n {
        let d = (fine.xadj[v + 1] - fine.xadj[v]) as usize;
        if d > max_deg {
            max_deg = d;
        }
        if d < min_deg {
            min_deg = d;
        }
    }
    if min_deg == max_deg {
        sorted.clear();
        sorted.extend_from_slice(order);
        return;
    }
    count.clear();
    count.resize(max_deg + 2, 0);
    for v in 0..n {
        let d = (fine.xadj[v + 1] - fine.xadj[v]) as usize;
        count[d + 1] += 1;
    }
    for i in 1..=max_deg {
        count[i] += count[i - 1];
    }
    sorted.resize(n, 0);
    for &v in order {
        let d = (fine.xadj[v as usize + 1] - fine.xadj[v as usize]) as usize;
        sorted[count[d]] = v;
        count[d] += 1;
    }
}

struct CoarsenScratch {
    match_: Vec<i32>,
    order: Vec<i32>,
    sorted: Vec<i32>,
    count: Vec<usize>,
    head: Vec<i32>,
    next: Vec<i32>,
    slot: Vec<[i32; 2]>,
    touched: Vec<i32>,
}

impl CoarsenScratch {
    fn new() -> Self {
        Self {
            match_: Vec::new(),
            order: Vec::new(),
            sorted: Vec::new(),
            count: Vec::new(),
            head: Vec::new(),
            next: Vec::new(),
            slot: Vec::new(),
            touched: Vec::new(),
        }
    }
}

/// Coarsen a single level. Returns the coarse graph plus a fine-to-
/// coarse vertex map. Always produces a valid result; when matching
/// is sparse the coarse graph can be nearly as large as the fine
/// graph (caller is responsible for detecting stalled coarsening).
pub fn coarsen_level(
    fine: &Graph,
    rng: &mut SplitMix,
    two_hop_threshold: f64,
    parallel_min_edges: usize,
    counters: &mut CoarsenCounters,
) -> CoarseGraph {
    let mut scratch = CoarsenScratch::new();
    coarsen_level_with(
        fine,
        rng,
        two_hop_threshold,
        parallel_min_edges,
        counters,
        &mut scratch,
    )
}

fn coarsen_level_with(
    fine: &Graph,
    rng: &mut SplitMix,
    two_hop_threshold: f64,
    parallel_min_edges: usize,
    counters: &mut CoarsenCounters,
    sc: &mut CoarsenScratch,
) -> CoarseGraph {
    let n = fine.nvtxs as usize;
    sc.match_.clear();
    sc.match_.resize(n, UNMATCHED);
    let mut cmap: Vec<i32> = vec![-1; n];

    sc.order.clear();
    sc.order.extend(0..fine.nvtxs);
    rng.shuffle(&mut sc.order);
    sort_by_degree(fine, &sc.order, &mut sc.sorted, &mut sc.count);

    let unit = fine.adjwgt.is_empty();
    let mut cnvtxs: i32 = 0;
    for &v in &sc.sorted {
        let vu = v as usize;
        if sc.match_[vu] != UNMATCHED {
            continue;
        }
        let lo = fine.xadj[vu] as usize;
        let hi = fine.xadj[vu + 1] as usize;
        let mut best: i32 = -1;
        if unit {
            for &u in &fine.adjncy[lo..hi] {
                if sc.match_[u as usize] == UNMATCHED {
                    best = u;
                    break;
                }
            }
        } else {
            let mut best_w: i32 = -1;
            for k in lo..hi {
                let u = fine.adjncy[k];
                if sc.match_[u as usize] != UNMATCHED {
                    continue;
                }
                let w = fine.adjwgt[k];
                if w > best_w || (w == best_w && (best < 0 || u < best)) {
                    best = u;
                    best_w = w;
                }
            }
        }
        if best >= 0 {
            sc.match_[vu] = best;
            sc.match_[best as usize] = v;
            cmap[vu] = cnvtxs;
            cmap[best as usize] = cnvtxs;
        } else {
            sc.match_[vu] = v;
            cmap[vu] = cnvtxs;
        }
        cnvtxs += 1;
    }

    let reduction_ratio = cnvtxs as f64 / fine.nvtxs.max(1) as f64;
    if reduction_ratio > two_hop_threshold && fine.nvtxs >= crate::constants::TWO_HOP_MIN_VERTICES {
        counters.n_two_hop_fallbacks += 1;
        cnvtxs = two_hop_pass(fine, &mut sc.match_, &mut cmap);
    }

    let graph = contract(fine, &cmap, cnvtxs, parallel_min_edges, sc);
    CoarseGraph { graph, cmap }
}

/// Run `coarsen_level` in a loop until the graph is small enough or
/// coarsening stalls (reduction ratio < 5%). Returns the hierarchy
/// of coarse graphs, finest first, or `Stopped` once the caller's stop
/// flag is set.
pub fn coarsen(
    fine: &Graph,
    opts: &MetisOptions,
    rng: &mut SplitMix,
    counters: &mut CoarsenCounters,
) -> Result<Vec<CoarseGraph>, OrderingError> {
    let mut levels: Vec<CoarseGraph> = Vec::new();
    let mut sc = CoarsenScratch::new();
    let mut prev_nvtxs = fine.nvtxs;
    loop {
        let cur = levels.last().map_or(fine, |level| &level.graph);
        crate::node_nd::stopped(opts)?;
        if cur.nvtxs <= opts.coarsen_floor as i32 {
            break;
        }
        let level = coarsen_level_with(
            cur,
            rng,
            opts.two_hop_ratio_threshold,
            opts.parallel_min_edges
                .unwrap_or(crate::constants::PAR_MIN_EDGES),
            counters,
            &mut sc,
        );
        let new_nvtxs = level.graph.nvtxs;
        if new_nvtxs == 0
            || new_nvtxs as f64 > crate::constants::COARSEN_STALL_RATIO * prev_nvtxs as f64
        {
            if new_nvtxs > 0 && new_nvtxs < prev_nvtxs {
                levels.push(level);
            }
            break;
        }
        prev_nvtxs = new_nvtxs;
        levels.push(level);
    }
    Ok(levels)
}

// https://github.com/milanofthe/rslab/issues/372
fn two_hop_pass(fine: &Graph, match_: &mut [i32], cmap: &mut [i32]) -> i32 {
    let mut cursor: Vec<i32> = fine.xadj[..fine.nvtxs as usize].to_vec();
    for v in 0..fine.nvtxs {
        let vu = v as usize;
        if match_[vu] != v {
            continue;
        }
        let lo = fine.xadj[vu] as usize;
        let hi = fine.xadj[vu + 1] as usize;
        let mut partner: i32 = -1;
        for k in lo..hi {
            let mid = fine.adjncy[k] as usize;
            let mhi = fine.xadj[mid + 1] as usize;
            let mut p = cursor[mid] as usize;
            while p < mhi {
                let w = fine.adjncy[p];
                p += 1;
                if w != v && match_[w as usize] == w {
                    partner = w;
                    break;
                }
            }
            cursor[mid] = p as i32;
            if partner >= 0 {
                break;
            }
        }
        if partner >= 0 {
            match_[vu] = partner;
            match_[partner as usize] = v;
        }
    }

    cmap.iter_mut().for_each(|c| *c = -1);
    let mut cnvtxs: i32 = 0;
    for v in 0..fine.nvtxs {
        let vu = v as usize;
        if cmap[vu] >= 0 {
            continue;
        }
        cmap[vu] = cnvtxs;
        let u = match_[vu];
        if u != v {
            cmap[u as usize] = cnvtxs;
        }
        cnvtxs += 1;
    }
    cnvtxs
}

fn merge_coarse_neighbors(
    fine: &Graph,
    cmap: &[i32],
    next: &[i32],
    c: i32,
    mut v: i32,
    slot: &mut [[i32; 2]],
    touched: &mut Vec<i32>,
) {
    touched.clear();
    if fine.adjwgt.is_empty() {
        while v >= 0 {
            let vu = v as usize;
            let lo = fine.xadj[vu] as usize;
            let hi = fine.xadj[vu + 1] as usize;
            for &nbr in &fine.adjncy[lo..hi] {
                let cn2 = cmap[nbr as usize];
                if cn2 == c {
                    continue;
                }
                let sl = &mut slot[cn2 as usize];
                if sl[0] != c {
                    *sl = [c, 1];
                    touched.push(cn2);
                } else {
                    sl[1] = sl[1].saturating_add(1);
                }
            }
            v = next[vu];
        }
    } else {
        while v >= 0 {
            let vu = v as usize;
            let lo = fine.xadj[vu] as usize;
            let hi = fine.xadj[vu + 1] as usize;
            for k in lo..hi {
                let cn2 = cmap[fine.adjncy[k] as usize];
                if cn2 == c {
                    continue;
                }
                let w = fine.adjwgt[k];
                let sl = &mut slot[cn2 as usize];
                if sl[0] != c {
                    *sl = [c, w];
                    touched.push(cn2);
                } else {
                    sl[1] = sl[1].saturating_add(w);
                }
            }
            v = next[vu];
        }
    }
}

// https://github.com/milanofthe/rslab/issues/291
fn contract(
    fine: &Graph,
    cmap: &[i32],
    cnvtxs: i32,
    parallel_min_edges: usize,
    sc: &mut CoarsenScratch,
) -> Graph {
    let cn = cnvtxs as usize;
    let n = fine.nvtxs as usize;
    let mut vwgt: Vec<i32> = vec![0; cn];
    for v in 0..n {
        vwgt[cmap[v] as usize] = vwgt[cmap[v] as usize].saturating_add(fine.vwgt[v]);
    }
    sc.head.clear();
    sc.head.resize(cn, -1);
    sc.next.clear();
    sc.next.resize(n, -1);
    for (v, &c) in cmap.iter().enumerate().take(n) {
        let c = c as usize;
        sc.next[v] = sc.head[c];
        sc.head[c] = v as i32;
    }
    let head = &sc.head;
    let next = &sc.next;
    let blocks = if fine.adjncy.len() >= parallel_min_edges && rspool::threads() > 1 {
        (crate::constants::FINE_PIECES_PER_WORKER * rspool::threads()).min(cn)
    } else {
        1
    };
    if blocks <= 1 {
        sc.slot.clear();
        sc.slot.resize(cn, [-1i32, 0]);
        let mut xadj: Vec<i32> = Vec::with_capacity(cn + 1);
        xadj.push(0);
        let mut adjncy: Vec<i32> = Vec::with_capacity(fine.adjncy.len());
        let mut adjwgt: Vec<i32> = Vec::with_capacity(fine.adjncy.len());
        for (c, &first) in head.iter().enumerate() {
            merge_coarse_neighbors(
                fine,
                cmap,
                next,
                c as i32,
                first,
                &mut sc.slot,
                &mut sc.touched,
            );
            for &tgt in &sc.touched {
                adjncy.push(tgt);
                adjwgt.push(sc.slot[tgt as usize][1]);
            }
            xadj.push(adjncy.len() as i32);
        }
        return Graph {
            nvtxs: cnvtxs,
            xadj,
            adjncy,
            vwgt,
            adjwgt,
        };
    }
    let block = |(slot, touched): &mut (Vec<[i32; 2]>, Vec<i32>),
                 (c0, c1, adj, wgt): &mut (usize, usize, &mut [i32], &mut [i32])| {
        let (c0, c1) = (*c0, *c1);
        let mut ends = Vec::with_capacity(c1 - c0);
        let mut len = 0;
        for (c, &first) in head.iter().enumerate().take(c1).skip(c0) {
            merge_coarse_neighbors(fine, cmap, next, c as i32, first, slot, touched);
            for &tgt in touched.iter() {
                adj[len] = tgt;
                wgt[len] = slot[tgt as usize][1];
                len += 1;
            }
            ends.push(len);
        }
        (ends, len)
    };
    let first = |b: usize| b * cn / blocks;
    let bounds: Vec<usize> = (0..blocks)
        .map(|b| {
            let mut bound = 0usize;
            for &f in &head[first(b)..first(b + 1)] {
                let mut v = f;
                while v >= 0 {
                    let vu = v as usize;
                    bound += (fine.xadj[vu + 1] - fine.xadj[vu]) as usize;
                    v = next[vu];
                }
            }
            bound
        })
        .collect();
    let mut adjncy = vec![0i32; fine.adjncy.len()];
    let mut adjwgt = vec![0i32; fine.adjncy.len()];
    let mut pieces = Vec::with_capacity(blocks);
    let (mut adj_rest, mut wgt_rest) = (&mut adjncy[..], &mut adjwgt[..]);
    for (b, &bound) in bounds.iter().enumerate() {
        let (adj, a_rest) = std::mem::take(&mut adj_rest).split_at_mut(bound);
        let (wgt, w_rest) = std::mem::take(&mut wgt_rest).split_at_mut(bound);
        (adj_rest, wgt_rest) = (a_rest, w_rest);
        pieces.push((first(b), first(b + 1), adj, wgt));
    }
    let init = || (vec![[-1i32, 0]; cn], Vec::new());
    let pieces: Vec<std::sync::Mutex<_>> = pieces.into_iter().map(std::sync::Mutex::new).collect();
    let work = rspool::Work::ns(f64::INFINITY);
    let parts: Vec<(Vec<usize>, usize)> = rspool::map_init(blocks, work, init, |state, b| {
        block(
            state,
            &mut pieces[b].lock().unwrap_or_else(|e| e.into_inner()),
        )
    });
    let mut xadj: Vec<i32> = Vec::with_capacity(cn + 1);
    xadj.push(0);
    let (mut src, mut len) = (0, 0);
    for ((ends, count), bound) in parts.into_iter().zip(bounds) {
        adjncy.copy_within(src..src + count, len);
        adjwgt.copy_within(src..src + count, len);
        xadj.extend(ends.iter().map(|&e| (len + e) as i32));
        len += count;
        src += bound;
    }
    adjncy.truncate(len);
    adjwgt.truncate(len);
    Graph {
        nvtxs: cnvtxs,
        xadj,
        adjncy,
        vwgt,
        adjwgt,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::patterns::csc_from_triples;
    use crate::tests::grid;
    use rslab_ordering_core::CscPattern;

    #[test]
    fn parallel_contract_matches_serial() {
        let g = grid(500, 500);
        assert!(g.adjncy.len() >= 200_000);
        let level = |threads: usize| {
            let run = || {
                let mut rng = SplitMix::new(3);
                coarsen_level(&g, &mut rng, 0.95, 200_000, &mut CoarsenCounters::default())
            };
            let workers = rspool::Workers::new(threads).expect("the workers start");
            rspool::install(std::sync::Arc::new(workers), run)
        };
        let (a, b) = (level(1), level(4));
        assert_eq!(a.cmap, b.cmap);
        assert_eq!(a.graph.nvtxs, b.graph.nvtxs);
        assert_eq!(a.graph.xadj, b.graph.xadj);
        assert_eq!(a.graph.adjncy, b.graph.adjncy);
        assert_eq!(a.graph.adjwgt, b.graph.adjwgt);
        assert_eq!(a.graph.vwgt, b.graph.vwgt);
    }

    fn tridiag(n: usize) -> Graph {
        let mut t = Vec::new();
        for i in 0..n {
            t.push((i, i));
            if i + 1 < n {
                t.push((i, i + 1));
            }
        }
        let (cp, ri) = csc_from_triples(n, &t);
        let pat = CscPattern::new(n, &cp, &ri).unwrap();
        Graph::from_csc_pattern(&pat).unwrap()
    }

    fn assert_valid_coarse(fine: &Graph, cg: &CoarseGraph) {
        assert_eq!(cg.cmap.len(), fine.nvtxs as usize);
        for &c in &cg.cmap {
            assert!(c >= 0 && c < cg.graph.nvtxs, "cmap entry OOB: {}", c);
        }
        let fine_total: i64 = fine.vwgt.iter().map(|&x| x as i64).sum();
        let coarse_total: i64 = cg.graph.vwgt.iter().map(|&x| x as i64).sum();
        assert_eq!(fine_total, coarse_total, "vwgt conservation");
        for v in 0..cg.graph.nvtxs {
            let lo = cg.graph.xadj[v as usize] as usize;
            let hi = cg.graph.xadj[(v + 1) as usize] as usize;
            for &u in &cg.graph.adjncy[lo..hi] {
                assert_ne!(u, v, "self-loop in coarse graph at {}", v);
            }
        }
        for v in 0..cg.graph.nvtxs {
            let lo = cg.graph.xadj[v as usize] as usize;
            let hi = cg.graph.xadj[(v + 1) as usize] as usize;
            for &u in &cg.graph.adjncy[lo..hi] {
                let ulo = cg.graph.xadj[u as usize] as usize;
                let uhi = cg.graph.xadj[(u + 1) as usize] as usize;
                assert!(
                    cg.graph.adjncy[ulo..uhi].contains(&v),
                    "asymmetric coarse edge {} -> {}",
                    v,
                    u
                );
            }
        }
    }

    #[test]
    fn coarsen_grid_8x8_halves_vertices() {
        let g = grid(8, 8);
        let mut rng = SplitMix::new(1);
        let mut ctr = CoarsenCounters::default();
        let cg = coarsen_level(&g, &mut rng, 0.85, 200_000, &mut ctr);
        assert_valid_coarse(&g, &cg);
        assert!(
            cg.graph.nvtxs < g.nvtxs,
            "coarse graph must shrink (was {}, now {})",
            g.nvtxs,
            cg.graph.nvtxs
        );
        assert!(
            cg.graph.nvtxs as f64 <= 0.70 * g.nvtxs as f64,
            "reduction ratio on 8x8 grid should be <= 0.70, got {}/{}",
            cg.graph.nvtxs,
            g.nvtxs
        );
    }

    #[test]
    fn shem_matches_low_degree_before_hub() {
        let t = [
            (0, 0),
            (1, 1),
            (2, 2),
            (3, 3),
            (0, 1),
            (1, 2),
            (2, 3),
            (0, 2),
        ];
        let (cp, ri) = csc_from_triples(4, &t);
        let pat = CscPattern::new(4, &cp, &ri).unwrap();
        let g = Graph::from_csc_pattern(&pat).unwrap();
        let mut rng = SplitMix::new(1);
        let mut ctr = CoarsenCounters::default();
        let cg = coarsen_level(&g, &mut rng, 0.85, 200_000, &mut ctr);
        assert_valid_coarse(&g, &cg);
        assert_eq!(
            cg.graph.nvtxs, 2,
            "SHEM must match the degree-1 leaf with the hub and pair \
             the remaining two vertices for 2 coarse vertices; got {}",
            cg.graph.nvtxs
        );
    }

    #[test]
    fn coarsen_tridiag_10() {
        let g = tridiag(10);
        let mut rng = SplitMix::new(1);
        let mut ctr = CoarsenCounters::default();
        let cg = coarsen_level(&g, &mut rng, 0.85, 200_000, &mut ctr);
        assert_valid_coarse(&g, &cg);
        assert!(cg.graph.nvtxs <= 6);
    }

    #[test]
    fn coarsen_is_deterministic_with_seed() {
        let g = grid(6, 6);
        let mut r1 = SplitMix::new(42);
        let mut r2 = SplitMix::new(42);
        let mut c1 = CoarsenCounters::default();
        let mut c2 = CoarsenCounters::default();
        let a = coarsen_level(&g, &mut r1, 0.85, 200_000, &mut c1);
        let b = coarsen_level(&g, &mut r2, 0.85, 200_000, &mut c2);
        assert_eq!(a.cmap, b.cmap);
        assert_eq!(a.graph.xadj, b.graph.xadj);
        assert_eq!(a.graph.adjncy, b.graph.adjncy);
    }

    #[test]
    fn coarsen_hierarchy_shrinks_monotonically() {
        let g = grid(12, 12);
        let opts = MetisOptions {
            coarsen_floor: 20,
            ..Default::default()
        };
        let mut rng = SplitMix::new(1);
        let mut ctr = CoarsenCounters::default();
        let levels = coarsen(&g, &opts, &mut rng, &mut ctr).unwrap();
        assert!(!levels.is_empty(), "must produce at least one level");
        let mut prev = g.nvtxs;
        for (i, lvl) in levels.iter().enumerate() {
            assert!(
                lvl.graph.nvtxs < prev,
                "level {} did not shrink: {} >= {}",
                i,
                lvl.graph.nvtxs,
                prev
            );
            prev = lvl.graph.nvtxs;
        }
        assert!(
            prev <= opts.coarsen_floor as i32
                || levels.last().expect("non-empty").graph.nvtxs < g.nvtxs
        );
    }

    #[test]
    fn stall_keeps_first_level_that_shrank() {
        let mut t: Vec<(usize, usize)> = vec![(0, 0)];
        for l in 1..=24usize {
            t.push((l, l));
            t.push((0, l));
        }
        let (cp, ri) = csc_from_triples(25, &t);
        let pat = CscPattern::new(25, &cp, &ri).unwrap();
        let g = Graph::from_csc_pattern(&pat).unwrap();
        let opts = MetisOptions {
            coarsen_floor: 4,
            two_hop_ratio_threshold: 10.0,
            ..Default::default()
        };
        let mut rng = SplitMix::new(1);
        let mut ctr = CoarsenCounters::default();
        let levels = coarsen(&g, &opts, &mut rng, &mut ctr).unwrap();
        assert!(
            !levels.is_empty(),
            "a first level that shrank 25->24 must be kept, not discarded"
        );
        assert_eq!(levels.last().expect("non-empty").graph.nvtxs, 24);
    }

    fn two_hop_full_scan(fine: &Graph, match_: &mut [i32]) {
        for v in 0..fine.nvtxs {
            let vu = v as usize;
            if match_[vu] != v {
                continue;
            }
            let (lo, hi) = (fine.xadj[vu] as usize, fine.xadj[vu + 1] as usize);
            let partner = fine.adjncy[lo..hi].iter().find_map(|&mid| {
                let (mlo, mhi) = (
                    fine.xadj[mid as usize] as usize,
                    fine.xadj[mid as usize + 1] as usize,
                );
                (fine.adjncy[mlo..mhi].iter()).find(|&&w| w != v && match_[w as usize] == w)
            });
            if let Some(&w) = partner {
                match_[vu] = w;
                match_[w as usize] = v;
            }
        }
    }

    fn random_hub_graph(rng: &mut SplitMix) -> (Graph, Vec<i32>) {
        let n = 2 + rng.gen_range(400) as usize;
        let mut adj: Vec<Vec<i32>> = vec![Vec::new(); n];
        let edge = |a: usize, b: usize, adj: &mut Vec<Vec<i32>>| {
            if a != b {
                adj[a].push(b as i32);
                adj[b].push(a as i32);
            }
        };
        for _ in 0..1 + rng.gen_range(3) {
            let hub = rng.gen_range(n as u64) as usize;
            let share = 1 + rng.gen_range(10);
            for u in 0..n {
                if rng.gen_range(10) < share {
                    edge(hub, u, &mut adj);
                }
            }
        }
        for _ in 0..rng.gen_range(n as u64) {
            let (a, b) = (rng.gen_range(n as u64), rng.gen_range(n as u64));
            edge(a as usize, b as usize, &mut adj);
        }
        let mut xadj = vec![0i32];
        let mut adjncy = Vec::new();
        for list in adj.iter_mut() {
            list.sort_unstable();
            list.dedup();
            rng.shuffle(list);
            adjncy.extend_from_slice(list);
            xadj.push(adjncy.len() as i32);
        }
        let mut match_: Vec<i32> = (0..n as i32).collect();
        let mut order: Vec<i32> = (0..n as i32).collect();
        rng.shuffle(&mut order);
        let pairs = rng.gen_range(n as u64 / 2 + 1) as usize;
        for pair in order.as_chunks::<2>().0.iter().take(pairs) {
            match_[pair[0] as usize] = pair[1];
            match_[pair[1] as usize] = pair[0];
        }
        let graph = Graph {
            nvtxs: n as i32,
            xadj,
            adjncy,
            vwgt: vec![1; n],
            adjwgt: Vec::new(),
        };
        (graph, match_)
    }

    #[test]
    fn two_hop_cursor_matches_full_scan() {
        let mut rng = SplitMix::new(11);
        let mut paired = 0;
        for _ in 0..500 {
            let (g, start) = random_hub_graph(&mut rng);
            let mut want = start.clone();
            two_hop_full_scan(&g, &mut want);
            let mut got = start.clone();
            let mut cmap = vec![-1; g.nvtxs as usize];
            two_hop_pass(&g, &mut got, &mut cmap);
            assert_eq!(got, want);
            paired += (0..g.nvtxs)
                .filter(|&v| start[v as usize] == v && got[v as usize] != v)
                .count();
        }
        assert!(paired > 0, "the cases exercise the two-hop pairing");
    }

    #[test]
    fn contract_sums_parallel_edges() {
        let n = 4;
        let t = [
            (0, 0),
            (1, 1),
            (2, 2),
            (3, 3),
            (0, 1),
            (0, 2),
            (1, 2),
            (3, 1),
            (3, 2),
        ];
        let (cp, ri) = csc_from_triples(n, &t);
        let pat = CscPattern::new(n, &cp, &ri).unwrap();
        let fine = Graph::from_csc_pattern(&pat).unwrap();
        let cmap: Vec<i32> = vec![0, 1, 2, 0];
        let mut sc = CoarsenScratch::new();
        let coarse = contract(&fine, &cmap, 3, 200_000, &mut sc);
        let mut got: Vec<(i32, i32)> = Vec::new();
        let lo = coarse.xadj[0] as usize;
        let hi = coarse.xadj[1] as usize;
        for k in lo..hi {
            got.push((coarse.adjncy[k], coarse.adjwgt[k]));
        }
        got.sort();
        assert_eq!(got, vec![(1, 2), (2, 2)]);
        for v in 0..coarse.nvtxs {
            let lo = coarse.xadj[v as usize] as usize;
            let hi = coarse.xadj[(v + 1) as usize] as usize;
            for k in lo..hi {
                let u = coarse.adjncy[k];
                let w = coarse.adjwgt[k];
                let ulo = coarse.xadj[u as usize] as usize;
                let uhi = coarse.xadj[(u + 1) as usize] as usize;
                let mut ok = false;
                for kk in ulo..uhi {
                    if coarse.adjncy[kk] == v {
                        assert_eq!(coarse.adjwgt[kk], w, "edge-weight symmetry");
                        ok = true;
                        break;
                    }
                }
                assert!(ok, "edge {}->{} has no reverse", v, u);
            }
        }
    }
}
