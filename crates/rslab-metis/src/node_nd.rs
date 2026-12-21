//! Recursive nested-dissection driver.
//!
//! Top-level algorithm (Karypis & Kumar 1998, section 4, George 1973):
//!
//! 1. Split graph into connected components. Each component is
//!    ordered independently and its numbering is concatenated.
//! 2. On a single component:
//!    - If its size is below `nd_to_amd_switch`, hand off to AMD.
//!      (AMD dominates at small scales where ND overhead would
//!      exceed its quality benefit; METIS 5.2.0 switches at 200.)
//!    - Otherwise, run a multilevel node bisection, number the
//!      separator last, and recurse on the two sides.
//!
//! The numbering convention is "permutation" = new-position -> old-id.
//! Internally we populate `iperm[original_vertex] = new_position` and
//! invert at the end.

use crate::coarsen::{coarsen, CoarsenCounters};
use crate::fm_refine::{refine_bisection_with, FmWorkspace};
use crate::graph::Graph;
use crate::initial_partition::{
    initial_bisect_bfs_into, initial_bisect_ggp_into, InitScratch, PART_A, PART_B,
};
use crate::rng::SplitMix;
use crate::sep_refine::{balance_and_refine_separator, refine_node_separator, Workspace};
use crate::separator::construct_separator;
use crate::{MetisOptions, MetisStats};
use rslab_ordering_core::{Counter, CscPattern, OrderingError, Progress};
use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

struct IpermWriter<'a> {
    pos: Vec<AtomicI32>,
    placed: Counter<'a>,
}

impl<'a> IpermWriter<'a> {
    fn new(n: usize, progress: Option<&'a Progress>) -> Self {
        Self {
            pos: (0..n).map(|_| AtomicI32::new(-1)).collect(),
            placed: Counter::new(progress, n),
        }
    }

    // https://github.com/milanofthe/rslab/issues/291
    #[inline]
    fn set(&self, orig: usize, pos: i32) {
        debug_assert_eq!(self.pos[orig].load(Ordering::Relaxed), -1);
        self.pos[orig].store(pos, Ordering::Relaxed);
    }

    fn into_vec(self) -> Vec<i32> {
        self.placed.finish();
        self.pos.into_iter().map(|a| a.into_inner()).collect()
    }
}

#[derive(Default)]
struct AtomicStats {
    n_levels: AtomicU32,
    n_separator_vertices: AtomicU32,
    n_fm_passes: AtomicU32,
    n_two_hop_fallbacks: AtomicU32,
    n_amd_leaf_calls: AtomicU32,
}

impl AtomicStats {
    fn add(&self, s: &MetisStats) {
        self.n_levels.fetch_add(s.n_levels, Ordering::Relaxed);
        self.n_separator_vertices
            .fetch_add(s.n_separator_vertices, Ordering::Relaxed);
        self.n_fm_passes.fetch_add(s.n_fm_passes, Ordering::Relaxed);
        self.n_two_hop_fallbacks
            .fetch_add(s.n_two_hop_fallbacks, Ordering::Relaxed);
        self.n_amd_leaf_calls
            .fetch_add(s.n_amd_leaf_calls, Ordering::Relaxed);
    }
}

static ND_RATE: rspool::Rate = rspool::Rate::new(crate::constants::ND_NS_PER_VERTEX);

// https://github.com/milanofthe/rslab/issues/291
fn child_seed(seed: u64, which: u64) -> u64 {
    SplitMix::new(seed ^ which.wrapping_mul(crate::rng::GOLDEN_GAMMA)).next_u64()
}

pub(crate) fn nd_order(
    pattern: &CscPattern<'_>,
    vwgt: Option<&[i32]>,
    opts: &MetisOptions,
    stats: &mut MetisStats,
) -> Result<Vec<i32>, OrderingError> {
    let mut graph = Graph::from_csc_pattern(pattern)?;
    if let Some(w) = vwgt {
        if w.len() != graph.nvtxs as usize || w.iter().any(|&x| x < 1) {
            return Err(OrderingError::MalformedInput);
        }
        graph.vwgt = w.to_vec();
    }
    let n = graph.nvtxs as usize;
    let writer = IpermWriter::new(n, opts.progress.as_ref());
    let acc = AtomicStats::default();

    let (cc_label, cc_size) = connected_components(&graph);
    stats.n_components = cc_size.len() as u32;
    let vtx_map: Vec<i32> = (0..graph.nvtxs).collect();
    let work: Vec<(Graph, Vec<i32>, usize, u64)> = if cc_size.len() == 1 {
        vec![(graph, vtx_map, 0, child_seed(opts.seed, 0))]
    } else {
        let mut offset: usize = 0;
        let (members, start) = group(&cc_label, &cc_size);
        let parts = induced_parts(&graph, &vtx_map, &members, &start, false);
        drop(graph);
        (parts.into_iter().enumerate())
            .map(|(c, (sub, map))| {
                let off = offset;
                offset += sub.nvtxs as usize;
                (sub, map, off, child_seed(opts.seed, c as u64))
            })
            .collect()
    };
    let total_vertices: usize = work
        .iter()
        .filter(|(sub, _, _, _)| sub.nvtxs > 1)
        .map(|(sub, _, _, _)| sub.nvtxs as usize)
        .sum();
    let results: Vec<Result<(), OrderingError>> = rspool::map_owned(
        work,
        rspool::Work::of(total_vertices as f64, &ND_RATE),
        |(sub, vtx_map, offset, seed)| {
            nd_subproblem(sub, vtx_map, offset, seed, opts, &writer, &acc)
        },
    );
    for r in results {
        r?;
    }
    stats.n_levels += acc.n_levels.load(Ordering::Relaxed);
    stats.n_separator_vertices += acc.n_separator_vertices.load(Ordering::Relaxed);
    stats.n_fm_passes += acc.n_fm_passes.load(Ordering::Relaxed);
    stats.n_two_hop_fallbacks += acc.n_two_hop_fallbacks.load(Ordering::Relaxed);
    stats.n_amd_leaf_calls += acc.n_amd_leaf_calls.load(Ordering::Relaxed);
    invert_iperm(&writer.into_vec(), n)
}

fn nd_subproblem(
    subgraph: Graph,
    vtx_map: Vec<i32>,
    offset: usize,
    seed: u64,
    opts: &MetisOptions,
    writer: &IpermWriter,
    acc: &AtomicStats,
) -> Result<(), OrderingError> {
    stopped(opts)?;
    let n = subgraph.nvtxs as usize;
    if n == 0 {
        return Ok(());
    }
    if n == 1 {
        writer.set(vtx_map[0] as usize, offset as i32);
        writer.placed.add(1);
        return Ok(());
    }
    let mut local = MetisStats::default();

    let (cc_label, cc_size) = connected_components(&subgraph);
    if cc_size.len() > 1 {
        let (members, start) = group(&cc_label, &cc_size);
        let parts = induced_parts(&subgraph, &vtx_map, &members, &start, false);
        drop(subgraph);
        drop(vtx_map);
        let mut off = offset;
        for (c, (sub, map)) in parts.into_iter().enumerate() {
            let count = sub.nvtxs as usize;
            let seed = child_seed(seed, crate::constants::CHILD_SEED_OFFSET + c as u64);
            nd_subproblem(sub, map, off, seed, opts, writer, acc)?;
            off += count;
        }
        return Ok(());
    }

    if n <= opts.nd_to_amd_switch as usize {
        amd_leaf(&subgraph, &vtx_map, offset, writer, &mut local)?;
        acc.add(&local);
        return Ok(());
    }

    let mut rng = SplitMix::new(seed);
    let labels = multilevel_node_bisection(&subgraph, opts, &mut rng, &mut local)?;
    let (members, na, separator) = sides(&labels);
    let nb = members.len() - na;

    let wa: i64 = members[..na]
        .iter()
        .map(|&v| subgraph.vwgt[v as usize] as i64)
        .sum();
    let wb: i64 = members[na..]
        .iter()
        .map(|&v| subgraph.vwgt[v as usize] as i64)
        .sum();
    let total_w: i64 = subgraph.vwgt.iter().map(|&w| w as i64).sum();
    let big_w = wa.max(wb);
    if na == 0
        || nb == 0
        || big_w as f64 >= crate::constants::UNBALANCED_SPLIT_FRACTION * total_w as f64
    {
        amd_leaf(&subgraph, &vtx_map, offset, writer, &mut local)?;
        acc.add(&local);
        return Ok(());
    }

    for (i, &v) in separator.iter().enumerate() {
        writer.set(vtx_map[v as usize] as usize, (offset + na + nb + i) as i32);
    }
    local.n_separator_vertices += separator.len() as u32;
    writer.placed.add(separator.len());

    let min_vertices = opts
        .parallel_min_vertices
        .unwrap_or(crate::constants::PAR_MIN_VERTICES);
    let par = n >= min_vertices && rspool::threads() > 1;
    let mut halves =
        induced_parts(&subgraph, &vtx_map, &members, &[0, na, na + nb], par).into_iter();
    let (sub_a, map_a) = halves.next().expect("two halves");
    let (sub_b, map_b) = halves.next().expect("two halves");
    drop(subgraph);
    drop(vtx_map);
    acc.add(&local);

    let (seed_a, seed_b) = (child_seed(seed, 1), child_seed(seed, 2));
    if par {
        let (ra, rb) = rspool::join(
            rspool::Work::ns(f64::INFINITY),
            || nd_subproblem(sub_a, map_a, offset, seed_a, opts, writer, acc),
            || nd_subproblem(sub_b, map_b, offset + na, seed_b, opts, writer, acc),
        );
        ra?;
        rb
    } else {
        nd_subproblem(sub_a, map_a, offset, seed_a, opts, writer, acc)?;
        nd_subproblem(sub_b, map_b, offset + na, seed_b, opts, writer, acc)
    }
}

// https://github.com/milanofthe/rslab/issues/291
fn multilevel_node_bisection(
    graph: &Graph,
    opts: &MetisOptions,
    rng: &mut SplitMix,
    stats: &mut MetisStats,
) -> Result<Vec<u8>, OrderingError> {
    let mut counters = CoarsenCounters::default();
    let mut levels = {
        let _s = rsprobe::scope!(DEBUG, "coarsen");
        coarsen(graph, opts, rng, &mut counters)?
    };
    stats.n_two_hop_fallbacks += counters.n_two_hop_fallbacks;
    stats.n_levels += levels.len() as u32;

    let coarsest: &Graph = match levels.last() {
        Some(cg) => &cg.graph,
        None => graph,
    };
    let mut labels = {
        let _s = rsprobe::scope!(DEBUG, "bisect");
        let total: i64 = coarsest.vwgt.iter().map(|&w| w as i64).sum();
        let target = total / 2;

        let mut best_labels: Vec<u8> = vec![PART_A; coarsest.nvtxs as usize];
        let mut trial_labels: Vec<u8> = Vec::with_capacity(coarsest.nvtxs as usize);
        let mut init_sc = InitScratch::new(coarsest);
        let mut fm_ws = FmWorkspace::new(coarsest.nvtxs as usize);
        let mut best_cut: i64 = i64::MAX;
        let mut best_diff: i64 = i64::MAX;
        for trial in 0..opts.niparts {
            if trial % 2 == 0 {
                initial_bisect_ggp_into(coarsest, rng, target, &mut init_sc, &mut trial_labels);
            } else {
                initial_bisect_bfs_into(coarsest, rng, target, &mut init_sc, &mut trial_labels);
            }
            let cut = refine_bisection_with(
                coarsest,
                &mut trial_labels,
                opts.max_imbalance,
                opts.fm_passes,
                &mut fm_ws,
            );
            stats.n_fm_passes += opts.fm_passes;
            let a_w = crate::initial_partition::part_weight(coarsest, &trial_labels, PART_A);
            let diff = (2 * a_w - total).abs();
            if cut < best_cut || (cut == best_cut && diff < best_diff) {
                best_cut = cut;
                best_diff = diff;
                std::mem::swap(&mut best_labels, &mut trial_labels);
            }
        }
        best_labels
    };

    {
        let _s = rsprobe::scope!(DEBUG, "refine");
        let mut ws = Workspace::new(graph.nvtxs as usize);
        construct_separator(coarsest, &mut labels);
        refine_node_separator(coarsest, &mut labels, opts, rng, &mut ws);
        stats.n_fm_passes += opts.fm_passes;

        let mut proj: Vec<u8> = Vec::with_capacity(graph.nvtxs as usize);
        while let Some(cg) = levels.pop() {
            stopped(opts)?;
            let prev_graph: &Graph = levels.last().map_or(graph, |l| &l.graph);
            let prev_n = prev_graph.nvtxs as usize;
            proj.clear();
            proj.extend((0..prev_n).map(|v| labels[cg.cmap[v] as usize]));
            std::mem::swap(&mut labels, &mut proj);
            balance_and_refine_separator(prev_graph, &mut labels, opts, rng, &mut ws);
            stats.n_fm_passes += opts.fm_passes;
        }
    }

    Ok(labels)
}

pub(crate) fn stopped(opts: &MetisOptions) -> Result<(), OrderingError> {
    match &opts.stop {
        Some(f) if f.load(Ordering::Relaxed) => Err(OrderingError::Stopped),
        _ => Ok(()),
    }
}

fn amd_leaf(
    subgraph: &Graph,
    vtx_map: &[i32],
    offset: usize,
    iperm: &IpermWriter,
    stats: &mut MetisStats,
) -> Result<(), OrderingError> {
    stats.n_amd_leaf_calls += 1;
    let n = subgraph.nvtxs as usize;
    if n == 0 {
        return Ok(());
    }
    let (col_ptr, row_idx) = graph_to_csc_pattern(subgraph);
    let pattern = CscPattern::new(n, &col_ptr, &row_idx).ok_or(OrderingError::MalformedInput)?;
    let perm_local = if subgraph.vwgt.iter().any(|&w| w > 1) {
        rslab_ordering_core::amd_order_weighted(
            &pattern,
            &subgraph.vwgt,
            &rslab_ordering_core::OrderOptions::default(),
        )
        .map(|(p, _)| p)?
    } else {
        rslab_ordering_core::amd_order(&pattern)?
    };
    debug_assert_eq!(perm_local.len(), n);
    for (new_pos, &local_id) in perm_local.iter().enumerate() {
        let orig = vtx_map[local_id as usize];
        iperm.set(orig as usize, (offset + new_pos) as i32);
    }
    iperm.placed.add(n);
    Ok(())
}

fn graph_to_csc_pattern(graph: &Graph) -> (Vec<i32>, Vec<i32>) {
    let n = graph.nvtxs as usize;
    let mut col_ptr: Vec<i32> = Vec::with_capacity(n + 1);
    let mut row_idx: Vec<i32> = Vec::with_capacity(graph.adjncy.len() + n);
    col_ptr.push(0);
    for v in 0..n {
        let lo = graph.xadj[v] as usize;
        let hi = graph.xadj[v + 1] as usize;
        let mut diag_inserted = false;
        for &u in &graph.adjncy[lo..hi] {
            if !diag_inserted && u as usize > v {
                row_idx.push(v as i32);
                diag_inserted = true;
            }
            row_idx.push(u);
        }
        if !diag_inserted {
            row_idx.push(v as i32);
        }
        col_ptr.push(row_idx.len() as i32);
    }
    (col_ptr, row_idx)
}

fn invert_iperm(iperm: &[i32], n: usize) -> Result<Vec<i32>, OrderingError> {
    let mut perm: Vec<i32> = vec![-1; n];
    for (old, &new_pos) in iperm.iter().enumerate() {
        if new_pos < 0 || (new_pos as usize) >= n {
            return Err(OrderingError::Internal(
                "metis nd produced invalid permutation",
            ));
        }
        let np = new_pos as usize;
        if perm[np] >= 0 {
            return Err(OrderingError::Internal(
                "metis nd produced duplicate position",
            ));
        }
        perm[np] = old as i32;
    }
    Ok(perm)
}

fn connected_components(graph: &Graph) -> (Vec<i32>, Vec<usize>) {
    let n = graph.nvtxs as usize;
    let mut cc: Vec<i32> = vec![-1; n];
    let mut size: Vec<usize> = Vec::new();
    let mut queue: Vec<i32> = Vec::new();
    for start in 0..n {
        if cc[start] >= 0 {
            continue;
        }
        let ncc = size.len() as i32;
        cc[start] = ncc;
        let mut count = 1;
        queue.clear();
        queue.push(start as i32);
        while let Some(v) = queue.pop() {
            let vu = v as usize;
            let lo = graph.xadj[vu] as usize;
            let hi = graph.xadj[vu + 1] as usize;
            for &u in &graph.adjncy[lo..hi] {
                if cc[u as usize] < 0 {
                    cc[u as usize] = ncc;
                    count += 1;
                    queue.push(u);
                }
            }
        }
        size.push(count);
    }
    (cc, size)
}

fn sides(labels: &[u8]) -> (Vec<i32>, usize, Vec<i32>) {
    let (mut a, mut b, mut separator) = (Vec::new(), Vec::new(), Vec::new());
    for (v, &l) in labels.iter().enumerate() {
        match l {
            PART_A => a.push(v as i32),
            PART_B => b.push(v as i32),
            _ => separator.push(v as i32),
        }
    }
    let na = a.len();
    a.append(&mut b);
    (a, na, separator)
}

fn group(label: &[i32], size: &[usize]) -> (Vec<i32>, Vec<usize>) {
    let mut start = Vec::with_capacity(size.len() + 1);
    start.push(0);
    for &s in size {
        start.push(start[start.len() - 1] + s);
    }
    let mut members = vec![0i32; label.len()];
    let mut next = start.clone();
    for (v, &p) in label.iter().enumerate() {
        members[next[p as usize]] = v as i32;
        next[p as usize] += 1;
    }
    (members, start)
}

fn induced_parts(
    graph: &Graph,
    vtx_map: &[i32],
    members: &[i32],
    start: &[usize],
    parallel: bool,
) -> Vec<(Graph, Vec<i32>)> {
    let mut at = vec![-1i32; graph.nvtxs as usize];
    for (i, &v) in members.iter().enumerate() {
        at[v as usize] = i as i32;
    }
    let build = |w: &[usize]| {
        let verts = &members[w[0]..w[1]];
        let map = verts.iter().map(|&v| vtx_map[v as usize]).collect();
        (induced(graph, verts, &at, w[0] as i32), map)
    };
    if parallel {
        if let &[s0, s1, s2] = start {
            let (a, b) = rspool::join(
                rspool::Work::ns(f64::INFINITY),
                || build(&[s0, s1]),
                || build(&[s1, s2]),
            );
            return vec![a, b];
        }
    }
    start.windows(2).map(build).collect()
}

fn induced(graph: &Graph, verts: &[i32], at: &[i32], first: i32) -> Graph {
    let size = verts.len() as u32;
    let unit = graph.adjwgt.is_empty();
    let bound: usize = verts.iter().map(|&v| graph.degree(v) as usize).sum();
    let mut xadj: Vec<i32> = Vec::with_capacity(verts.len() + 1);
    let mut adjncy: Vec<i32> = Vec::with_capacity(bound);
    let mut adjwgt: Vec<i32> = Vec::with_capacity(if unit { 0 } else { bound });
    let mut vwgt: Vec<i32> = Vec::with_capacity(verts.len());
    xadj.push(0);
    for &v in verts {
        let v = v as usize;
        vwgt.push(graph.vwgt[v]);
        for k in graph.xadj[v] as usize..graph.xadj[v + 1] as usize {
            let local = at[graph.adjncy[k] as usize].wrapping_sub(first);
            if (local as u32) < size {
                adjncy.push(local);
                if !unit {
                    adjwgt.push(graph.adjwgt[k]);
                }
            }
        }
        xadj.push(adjncy.len() as i32);
    }
    Graph {
        nvtxs: verts.len() as i32,
        xadj,
        adjncy,
        vwgt,
        adjwgt,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::patterns::{csc_from_triples, grid_triples};
    use rslab_ordering_core::CscPattern;

    fn assert_permutation(perm: &[i32]) {
        let n = perm.len();
        let mut seen = vec![false; n];
        for &p in perm {
            let p = p as usize;
            assert!(p < n && !seen[p], "invalid or duplicate index {p}");
            seen[p] = true;
        }
    }

    #[test]
    fn invert_iperm_rejects_duplicate_positions() {
        assert_eq!(invert_iperm(&[2, 0, 1], 3).unwrap(), vec![1, 2, 0]);
        assert!(matches!(
            invert_iperm(&[0, 0, 2], 3),
            Err(OrderingError::Internal(_))
        ));
        assert!(matches!(
            invert_iperm(&[3, 0, 1], 3),
            Err(OrderingError::Internal(_))
        ));
    }

    #[test]
    fn nd_order_grids_disconnected_and_deterministic() {
        let (cp, ri) = csc_from_triples(100, &grid_triples(10, 10));
        let pat = CscPattern::new(100, &cp, &ri).unwrap();
        let opts = MetisOptions::default();
        let mut stats = MetisStats::default();
        let p1 = nd_order(&pat, None, &opts, &mut stats).unwrap();
        assert_permutation(&p1);
        assert!(stats.n_amd_leaf_calls >= 1);
        assert_eq!(
            p1,
            nd_order(&pat, None, &opts, &mut MetisStats::default()).unwrap()
        );

        let (cp, ri) = csc_from_triples(400, &grid_triples(20, 20));
        let pat = CscPattern::new(400, &cp, &ri).unwrap();
        let mut stats = MetisStats::default();
        let perm = nd_order(&pat, None, &opts, &mut stats).unwrap();
        assert_permutation(&perm);
        assert!(stats.n_separator_vertices > 0);

        let mut t = grid_triples(6, 6);
        t.extend(
            grid_triples(6, 6)
                .into_iter()
                .map(|(i, j)| (i + 36, j + 36)),
        );
        let (cp, ri) = csc_from_triples(72, &t);
        let pat = CscPattern::new(72, &cp, &ri).unwrap();
        let g = Graph::from_csc_pattern(&pat).unwrap();
        assert_eq!(connected_components(&g).1, vec![36, 36]);
        let mut stats = MetisStats::default();
        let perm = nd_order(&pat, None, &opts, &mut stats).unwrap();
        assert_permutation(&perm);
        assert_eq!(stats.n_components, 2);
    }

    #[test]
    fn nd_order_stops_on_the_flag_and_only_then() {
        let (cp, ri) = csc_from_triples(1600, &grid_triples(40, 40));
        let pat = CscPattern::new(1600, &cp, &ri).unwrap();
        let flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let opts = MetisOptions {
            stop: Some(flag.clone()),
            ..MetisOptions::default()
        };
        let free = nd_order(
            &pat,
            None,
            &MetisOptions::default(),
            &mut MetisStats::default(),
        );
        let armed = nd_order(&pat, None, &opts, &mut MetisStats::default());
        assert_eq!(free.unwrap(), armed.unwrap());
        flag.store(true, Ordering::Relaxed);
        assert_eq!(
            nd_order(&pat, None, &opts, &mut MetisStats::default()),
            Err(OrderingError::Stopped)
        );
    }

    fn induced_one(graph: &Graph, vtx_map: &[i32], label: &[i32], p: i32) -> (Graph, Vec<i32>) {
        let verts: Vec<usize> = (0..label.len()).filter(|&v| label[v] == p).collect();
        let local = |u: usize| verts.iter().position(|&w| w == u).unwrap() as i32;
        let mut sub = Graph {
            nvtxs: verts.len() as i32,
            xadj: vec![0],
            adjncy: Vec::new(),
            vwgt: verts.iter().map(|&v| graph.vwgt[v]).collect(),
            adjwgt: Vec::new(),
        };
        for &v in &verts {
            for k in graph.xadj[v] as usize..graph.xadj[v + 1] as usize {
                let u = graph.adjncy[k] as usize;
                if label[u] == p {
                    sub.adjncy.push(local(u));
                    if !graph.adjwgt.is_empty() {
                        sub.adjwgt.push(graph.adjwgt[k]);
                    }
                }
            }
            sub.xadj.push(sub.adjncy.len() as i32);
        }
        (sub, verts.iter().map(|&v| vtx_map[v]).collect())
    }

    #[test]
    fn split_equals_extraction_part_by_part() {
        let mut rng = SplitMix::new(11);
        for trial in 0..300 {
            let n = 1 + rng.gen_range(120) as usize;
            let hubs = rng.gen_range(3) as usize;
            let mut t: Vec<(usize, usize)> = (0..n).map(|v| (v, v)).collect();
            for _ in 0..rng.gen_range(2 * n as u64) {
                let (u, v) = (rng.gen_range(n as u64), rng.gen_range(n as u64));
                t.push((u.max(v) as usize, u.min(v) as usize));
            }
            for h in 0..hubs.min(n) {
                for v in h + 1..n {
                    if rng.gen_range(2) == 0 {
                        t.push((v, h));
                    }
                }
            }
            let (cp, ri) = csc_from_triples(n, &t);
            let pat = CscPattern::new(n, &cp, &ri).unwrap();
            let mut g = Graph::from_csc_pattern(&pat).unwrap();
            g.vwgt = (0..n).map(|_| 1 + rng.gen_range(5) as i32).collect();
            if trial % 2 == 1 {
                g.adjwgt = (0..g.adjncy.len())
                    .map(|_| 1 + rng.gen_range(9) as i32)
                    .collect();
            }
            let mut vtx_map: Vec<i32> = (0..n as i32).map(|v| 3 * v + 1).collect();
            rng.shuffle(&mut vtx_map);
            let (label, members, start) = match trial % 3 {
                0 => {
                    let (label, size) = connected_components(&g);
                    let (members, start) = group(&label, &size);
                    (label, members, start)
                }
                _ => {
                    let nparts = 1 + rng.gen_range(n as u64) as i32;
                    let label: Vec<i32> = (0..n)
                        .map(|_| rng.gen_range(nparts as u64 + 1) as i32 - 1)
                        .collect();
                    let (mut members, mut start) = (Vec::new(), vec![0]);
                    for p in 0..nparts {
                        members.extend((0..n as i32).filter(|&v| label[v as usize] == p));
                        start.push(members.len());
                    }
                    (label, members, start)
                }
            };
            let parts = induced_parts(&g, &vtx_map, &members, &start, false);
            assert_eq!(parts.len(), start.len() - 1);
            for (p, (sub, map)) in parts.iter().enumerate() {
                let (want, want_map) = induced_one(&g, &vtx_map, &label, p as i32);
                assert_eq!(map, &want_map, "trial {trial} part {p}");
                assert_eq!(
                    (sub.nvtxs, &sub.xadj, &sub.adjncy, &sub.vwgt, &sub.adjwgt),
                    (
                        want.nvtxs,
                        &want.xadj,
                        &want.adjncy,
                        &want.vwgt,
                        &want.adjwgt
                    )
                );
            }
        }
    }

    #[test]
    fn nd_order_weighted_balance_uses_vertex_weights() {
        let left_n = 5usize;
        let bridge = left_n;
        let right_start = bridge + 1;
        let right_n = 6 * 20;
        let n = right_start + right_n;

        let mut triples: Vec<(usize, usize)> = (0..n).map(|i| (i, i)).collect();
        for i in 0..left_n {
            for j in (i + 1)..left_n {
                triples.push((i, j));
            }
        }
        triples.push((left_n - 1, bridge));
        triples.push((bridge, right_start));
        triples.extend(
            grid_triples(6, 20)
                .into_iter()
                .map(|(i, j)| (i + right_start, j + right_start)),
        );

        let (cp, ri) = csc_from_triples(n, &triples);
        let pat = CscPattern::new(n, &cp, &ri).unwrap();
        let mut vwgt = vec![10i32; n];
        for w in vwgt.iter_mut().take(left_n) {
            *w = 240;
        }
        vwgt[bridge] = 1;

        let opts = MetisOptions {
            nd_to_amd_switch: right_n as u32,
            coarsen_floor: 20,
            ..MetisOptions::default()
        };
        let mut stats = MetisStats::default();
        let perm = nd_order(&pat, Some(&vwgt), &opts, &mut stats).unwrap();
        assert_permutation(&perm);
        assert!(
            stats.n_separator_vertices > 0,
            "weight-balanced split must not be rejected as unbalanced"
        );
        assert!(
            stats.n_amd_leaf_calls >= 2,
            "accepted split must recurse into both sides"
        );
        assert_eq!(
            perm,
            nd_order(&pat, Some(&vwgt), &opts, &mut MetisStats::default()).unwrap()
        );
    }
}
