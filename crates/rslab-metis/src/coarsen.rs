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

#[derive(Default)]
struct MergeTable {
    ht: Vec<[i32; 2]>,
    used: Vec<usize>,
}

struct EdgeBuf<'a> {
    adj: &'a mut [i32],
    wgt: &'a mut [i32],
    len: usize,
}

impl MergeTable {
    fn merge(
        &mut self,
        fine: &Graph,
        cmap: &[i32],
        head: &[i32],
        next: &[i32],
        c: usize,
        out: &mut EdgeBuf<'_>,
    ) {
        let first = head[c];
        let mut d_c = 0usize;
        let mut v = first;
        while v >= 0 {
            let vu = v as usize;
            d_c += (fine.xadj[vu + 1] - fine.xadj[vu]) as usize;
            v = next[vu];
        }
        if d_c == 0 {
            return;
        }
        let local_cap = d_c
            .min(head.len())
            .saturating_mul(2)
            .max(2)
            .next_power_of_two();
        if self.ht.len() < local_cap {
            self.ht.resize(local_cap, [-1i32, 0]);
        }
        let mask = local_cap - 1;
        let shift = local_cap.trailing_zeros();
        let unit = fine.adjwgt.is_empty();
        let ci = c as i32;
        let mut v = first;
        while v >= 0 {
            let vu = v as usize;
            let lo = fine.xadj[vu] as usize;
            let hi = fine.xadj[vu + 1] as usize;
            for k in lo..hi {
                let cn2 = cmap[fine.adjncy[k] as usize];
                if cn2 == ci {
                    continue;
                }
                let w = if unit { 1 } else { fine.adjwgt[k] };
                let key = cn2 as usize;
                let q = key >> shift;
                let mut h = (key ^ q ^ (q >> shift)) & mask;
                loop {
                    let entry = self.ht[h];
                    if entry[0] == -1 {
                        let pos = out.len;
                        out.adj[pos] = cn2;
                        out.wgt[pos] = w;
                        out.len = pos + 1;
                        self.ht[h] = [cn2, pos as i32];
                        self.used.push(h);
                        break;
                    }
                    if entry[0] == cn2 {
                        let pos = entry[1] as usize;
                        out.wgt[pos] = out.wgt[pos].saturating_add(w);
                        break;
                    }
                    h = (h + 1) & mask;
                }
            }
            v = next[vu];
        }
        for &h in &self.used {
            self.ht[h][0] = -1;
        }
        self.used.clear();
    }
}

struct CoarsenScratch {
    match_: Vec<i32>,
    order: Vec<i32>,
    sorted: Vec<i32>,
    count: Vec<usize>,
    head: Vec<i32>,
    next: Vec<i32>,
    table: MergeTable,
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
            table: MergeTable::default(),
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
        let mut xadj: Vec<i32> = Vec::with_capacity(cn + 1);
        xadj.push(0);
        let mut adjncy = vec![0i32; fine.adjncy.len()];
        let mut adjwgt = vec![0i32; fine.adjncy.len()];
        let mut out = EdgeBuf {
            adj: &mut adjncy,
            wgt: &mut adjwgt,
            len: 0,
        };
        for c in 0..cn {
            sc.table.merge(fine, cmap, head, next, c, &mut out);
            xadj.push(out.len as i32);
        }
        let len = out.len;
        adjncy.truncate(len);
        adjwgt.truncate(len);
        return Graph {
            nvtxs: cnvtxs,
            xadj,
            adjncy,
            vwgt,
            adjwgt,
        };
    }
    let first = |b: usize| b * cn / blocks;
    let mut block_starts: Vec<usize> = Vec::with_capacity(blocks + 1);
    block_starts.push(0);
    for b in 0..blocks {
        let mut bound = 0usize;
        for &f in &head[first(b)..first(b + 1)] {
            let mut v = f;
            while v >= 0 {
                let vu = v as usize;
                bound += (fine.xadj[vu + 1] - fine.xadj[vu]) as usize;
                v = next[vu];
            }
        }
        block_starts.push(block_starts[b] + bound);
    }
    struct ContractJob<'a> {
        c0: usize,
        c1: usize,
        deg: &'a mut [i32],
        adj: &'a mut [i32],
        wgt: &'a mut [i32],
        count: usize,
    }
    let mut xadj: Vec<i32> = vec![0; cn + 1];
    let mut adjncy = vec![0i32; fine.adjncy.len()];
    let mut adjwgt = vec![0i32; fine.adjncy.len()];
    let mut jobs = Vec::with_capacity(blocks);
    let mut x_rest = &mut xadj[1..];
    let mut a_rest = adjncy.as_mut_slice();
    let mut w_rest = adjwgt.as_mut_slice();
    for b in 0..blocks {
        let (c0, c1) = (first(b), first(b + 1));
        let (e0, e1) = (block_starts[b], block_starts[b + 1]);
        let (deg, xr) = x_rest.split_at_mut(c1 - c0);
        let (adj, ar) = a_rest.split_at_mut(e1 - e0);
        let (wgt, wr) = w_rest.split_at_mut(e1 - e0);
        x_rest = xr;
        a_rest = ar;
        w_rest = wr;
        jobs.push(std::sync::Mutex::new(ContractJob {
            c0,
            c1,
            deg,
            adj,
            wgt,
            count: 0,
        }));
    }
    let work = rspool::Work::ns(f64::INFINITY);
    rspool::ranges_init(blocks, work, MergeTable::default, |table, r| {
        for slot in &jobs[r] {
            let mut job = slot.lock().unwrap_or_else(|e| e.into_inner());
            let (c0, c1) = (job.c0, job.c1);
            let ContractJob { deg, adj, wgt, .. } = &mut *job;
            let mut out = EdgeBuf { adj, wgt, len: 0 };
            for c in c0..c1 {
                let before = out.len;
                table.merge(fine, cmap, head, next, c, &mut out);
                deg[c - c0] = (out.len - before) as i32;
            }
            job.count = out.len;
        }
    });
    let counts: Vec<usize> = jobs
        .into_iter()
        .map(|slot| slot.into_inner().unwrap_or_else(|e| e.into_inner()).count)
        .collect();
    let mut len = 0usize;
    for (b, count) in counts.into_iter().enumerate() {
        let src = block_starts[b];
        if src != len {
            adjncy.copy_within(src..src + count, len);
            adjwgt.copy_within(src..src + count, len);
        }
        len += count;
    }
    for c in 0..cn {
        xadj[c + 1] += xadj[c];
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

    #[test]
    fn parallel_contract_weighted_hub_matches_serial() {
        let n = 512usize;
        let mut adj: Vec<Vec<(i32, i32)>> = vec![Vec::new(); n];
        let mut add = |u: usize, v: usize| {
            let w = ((u + v) % 7 + 1) as i32;
            adj[u].push((v as i32, w));
            adj[v].push((u as i32, w));
        };
        for i in 1..n {
            add(0, i);
            let next = if i + 1 < n { i + 1 } else { 1 };
            add(i, next);
            let hop = if i + 2 < n { i + 2 } else { i + 2 - (n - 1) };
            add(i, hop);
        }
        let mut xadj = Vec::with_capacity(n + 1);
        let mut adjncy = Vec::new();
        let mut adjwgt = Vec::new();
        xadj.push(0);
        for list in &mut adj {
            list.sort_unstable_by_key(|&(u, _)| u);
            list.dedup_by_key(|e| e.0);
            for &(u, w) in list.iter() {
                adjncy.push(u);
                adjwgt.push(w);
            }
            xadj.push(adjncy.len() as i32);
        }
        let g = Graph {
            nvtxs: n as i32,
            xadj,
            adjncy,
            vwgt: vec![1; n],
            adjwgt,
        };
        let level = |threads: usize| {
            let run = || {
                let mut rng = SplitMix::new(7);
                coarsen_level(&g, &mut rng, 0.95, 0, &mut CoarsenCounters::default())
            };
            let workers = rspool::Workers::new(threads).expect("the workers start");
            rspool::install(std::sync::Arc::new(workers), run)
        };
        let (a, b) = (level(1), level(4));
        assert_valid_coarse(&g, &b);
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
