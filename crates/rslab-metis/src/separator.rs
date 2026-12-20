//! Convert an edge bisection to a node separator.
//!
//! Given `labels[v] in {PART_A, PART_B}`, we compute a vertex set
//! `S subset boundary(A) union boundary(B)` such that removing `S` disconnects
//! the remaining A-vertices from the remaining B-vertices. The
//! minimum-weight such set (weighted by `graph.vwgt`) is the minimum-weight
//! vertex cover of the bipartite graph between A-boundary and B-boundary
//! induced by crossing edges.
//!
//! Algorithm:
//!
//! 1. Identify the A-boundary and B-boundary (vertices on each side
//!    incident to a crossing edge).
//! 2. Build a flow network from a source to A-boundary (capacity `vwgt[a]`),
//!    crossing edges A-boundary to B-boundary (infinite capacity), and
//!    B-boundary to a sink (capacity `vwgt[b]`).
//! 3. Compute a maximum flow with iterative Dinic's algorithm.
//! 4. Extract the minimum-weight vertex cover from the final residual
//!    reachability set `R`: `(A \ R) union (B intersect R)` (which reduces
//!    to Konig's construction when all vertex weights are 1), and relabel
//!    those vertices as `PART_SEP`.
//!
//! References:
//! - Karypis & Kumar, *A Fast and High Quality Multilevel Scheme for
//!   Partitioning Irregular Graphs*, 1998 (section 5).
//! - METIS 5.2.0 `libmetis/separator.c::ConstructMinCoverSeparator`.

use std::collections::VecDeque;

use crate::fm_refine::PART_SEP;
use crate::graph::Graph;
use crate::initial_partition::{PART_A, PART_B};

/// Convert an edge bisection (labels in {PART_A, PART_B}) to a node
/// separator (labels in {PART_A, PART_B, PART_SEP}) in place.
///
/// Returns the number of separator vertices.
pub fn construct_separator(graph: &Graph, labels: &mut [u8]) -> usize {
    let n = graph.nvtxs as usize;
    debug_assert_eq!(labels.len(), n);

    let mut is_bnd_a: Vec<bool> = vec![false; n];
    let mut is_bnd_b: Vec<bool> = vec![false; n];
    for v in 0..n {
        let lv = labels[v];
        if lv != PART_A && lv != PART_B {
            continue;
        }
        let lo = graph.xadj[v] as usize;
        let hi = graph.xadj[v + 1] as usize;
        for &u in &graph.adjncy[lo..hi] {
            let u = u as usize;
            if labels[u] != lv && (labels[u] == PART_A || labels[u] == PART_B) {
                if lv == PART_A {
                    is_bnd_a[v] = true;
                } else {
                    is_bnd_b[v] = true;
                }
                break;
            }
        }
    }

    let mut a_list: Vec<i32> = Vec::new();
    let mut b_list: Vec<i32> = Vec::new();
    let mut a_idx: Vec<i32> = vec![-1; n];
    let mut b_idx: Vec<i32> = vec![-1; n];
    for v in 0..n {
        if is_bnd_a[v] {
            a_idx[v] = a_list.len() as i32;
            a_list.push(v as i32);
        }
        if is_bnd_b[v] {
            b_idx[v] = b_list.len() as i32;
            b_list.push(v as i32);
        }
    }
    if a_list.is_empty() || b_list.is_empty() {
        return 0;
    }

    let na = a_list.len();
    let nb = b_list.len();
    let src = 0usize;
    let snk = 1 + na + nb;
    let num_nodes = snk + 1;

    let total_w: i64 = a_list
        .iter()
        .chain(b_list.iter())
        .map(|&v| (graph.vwgt[v as usize] as i64).max(0))
        .sum();
    let inf_cap = total_w.saturating_add(1);

    let mut adj: Vec<Vec<FlowEdge>> = vec![Vec::new(); num_nodes];
    for (ai, &v) in a_list.iter().enumerate() {
        let cap = (graph.vwgt[v as usize] as i64).max(0);
        add_flow_edge(&mut adj, src, 1 + ai, cap);
    }
    for (bi, &v) in b_list.iter().enumerate() {
        let cap = (graph.vwgt[v as usize] as i64).max(0);
        add_flow_edge(&mut adj, 1 + na + bi, snk, cap);
    }
    for (ai, &v) in a_list.iter().enumerate() {
        let vu = v as usize;
        let lo = graph.xadj[vu] as usize;
        let hi = graph.xadj[vu + 1] as usize;
        for &u in &graph.adjncy[lo..hi] {
            let bi = b_idx[u as usize];
            if bi >= 0 {
                add_flow_edge(&mut adj, 1 + ai, 1 + na + bi as usize, inf_cap);
            }
        }
    }

    let mut level: Vec<i32> = vec![-1; num_nodes];
    let mut ptr: Vec<usize> = vec![0; num_nodes];
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(num_nodes);
    let mut stack_node: Vec<usize> = Vec::new();
    let mut stack_edge: Vec<usize> = Vec::new();
    while dinic_bfs(src, snk, &adj, &mut level, &mut queue) {
        dinic_blocking_flow(
            src,
            snk,
            &mut adj,
            &mut level,
            &mut ptr,
            &mut stack_node,
            &mut stack_edge,
        );
    }

    let mut sep_count: usize = 0;
    for (ai, &v) in a_list.iter().enumerate() {
        if level[1 + ai] < 0 {
            labels[v as usize] = PART_SEP;
            sep_count += 1;
        }
    }
    for (bi, &v) in b_list.iter().enumerate() {
        if level[1 + na + bi] >= 0 {
            labels[v as usize] = PART_SEP;
            sep_count += 1;
        }
    }
    sep_count
}

#[derive(Clone, Copy)]
struct FlowEdge {
    to: usize,
    rev: usize,
    cap: i64,
}

fn add_flow_edge(adj: &mut [Vec<FlowEdge>], u: usize, v: usize, cap: i64) {
    let rev_u = adj[v].len();
    let rev_v = adj[u].len();
    adj[u].push(FlowEdge {
        to: v,
        rev: rev_u,
        cap,
    });
    adj[v].push(FlowEdge {
        to: u,
        rev: rev_v,
        cap: 0,
    });
}

fn dinic_bfs(
    src: usize,
    snk: usize,
    adj: &[Vec<FlowEdge>],
    level: &mut [i32],
    queue: &mut VecDeque<usize>,
) -> bool {
    level.fill(-1);
    level[src] = 0;
    queue.clear();
    queue.push_back(src);
    while let Some(u) = queue.pop_front() {
        let next_level = level[u] + 1;
        for e in &adj[u] {
            if e.cap > 0 && level[e.to] < 0 {
                level[e.to] = next_level;
                queue.push_back(e.to);
            }
        }
    }
    level[snk] >= 0
}

fn dinic_blocking_flow(
    src: usize,
    snk: usize,
    adj: &mut [Vec<FlowEdge>],
    level: &mut [i32],
    ptr: &mut [usize],
    stack_node: &mut Vec<usize>,
    stack_edge: &mut Vec<usize>,
) {
    ptr.fill(0);
    stack_node.clear();
    stack_edge.clear();
    stack_node.push(src);
    while let Some(&u) = stack_node.last() {
        if u == snk {
            let mut bottleneck = i64::MAX;
            for (&from, &ei) in stack_node.iter().zip(stack_edge.iter()) {
                let cap = adj[from][ei].cap;
                if cap < bottleneck {
                    bottleneck = cap;
                }
            }
            let mut backtrack_to = 0usize;
            let mut found_sat = false;
            for (i, (&from, &ei)) in stack_node.iter().zip(stack_edge.iter()).enumerate() {
                adj[from][ei].cap -= bottleneck;
                let to = adj[from][ei].to;
                let rev = adj[from][ei].rev;
                adj[to][rev].cap += bottleneck;
                if !found_sat && adj[from][ei].cap == 0 {
                    backtrack_to = i;
                    found_sat = true;
                }
            }
            stack_node.truncate(backtrack_to + 1);
            stack_edge.truncate(backtrack_to);
            continue;
        }
        let mut advanced = false;
        while ptr[u] < adj[u].len() {
            let ei = ptr[u];
            let e = adj[u][ei];
            if e.cap > 0 && level[e.to] == level[u] + 1 {
                stack_edge.push(ei);
                stack_node.push(e.to);
                advanced = true;
                break;
            }
            ptr[u] += 1;
        }
        if !advanced {
            level[u] = -1;
            stack_node.pop();
            if let (Some(_), Some(&parent)) = (stack_edge.pop(), stack_node.last()) {
                ptr[parent] += 1;
            }
        }
    }
}

/// Verify that labels form a valid node separator: no edge connects a
/// PART_A vertex directly to a PART_B vertex.
#[cfg(test)]
pub fn is_valid_separator(graph: &Graph, labels: &[u8]) -> bool {
    for v in 0..graph.nvtxs as usize {
        let lv = labels[v];
        if lv != PART_A && lv != PART_B {
            continue;
        }
        for &u in graph.neighbors(v as i32) {
            let lu = labels[u as usize];
            if (lv == PART_A && lu == PART_B) || (lv == PART_B && lu == PART_A) {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::initial_partition::{cut_size, initial_bisect_ggp, part_weight};
    use crate::rng::SplitMix;
    use crate::tests::grid;

    #[test]
    fn separator_disconnects_parts_on_grid() {
        let g = grid(6, 6);
        let total: i64 = g.vwgt.iter().map(|&w| w as i64).sum();
        let mut rng = SplitMix::new(21);
        let mut labels = initial_bisect_ggp(&g, &mut rng, total / 2);
        let sep_count = construct_separator(&g, &mut labels);
        assert!(sep_count > 0, "expected non-trivial separator");
        assert!(is_valid_separator(&g, &labels));
    }

    #[test]
    fn separator_empty_if_no_cut() {
        let g = grid(3, 3);
        let mut labels: Vec<u8> = vec![PART_A; 9];
        let sep_count = construct_separator(&g, &mut labels);
        assert_eq!(sep_count, 0);
        assert!(is_valid_separator(&g, &labels));
    }

    #[test]
    fn separator_on_4x4_grid_balanced() {
        let g = grid(4, 4);
        let mut labels: Vec<u8> = (0..16u8)
            .map(|k| if (k % 4) < 2 { PART_A } else { PART_B })
            .collect();
        let cut = cut_size(&g, &labels);
        assert!(cut > 0);
        let sep_count = construct_separator(&g, &mut labels);
        assert!(sep_count > 0);
        assert!(is_valid_separator(&g, &labels));
        let a = part_weight(&g, &labels, PART_A);
        let b = part_weight(&g, &labels, PART_B);
        assert!(a > 0 && b > 0);
    }

    #[test]
    fn min_cover_no_larger_than_lighter_boundary() {
        let g = grid(8, 8);
        let total: i64 = g.vwgt.iter().map(|&w| w as i64).sum();
        let mut rng = SplitMix::new(33);
        let labels_init = initial_bisect_ggp(&g, &mut rng, total / 2);
        let n = g.nvtxs as usize;
        let mut bnd_a = 0usize;
        let mut bnd_b = 0usize;
        for v in 0..n {
            let lv = labels_init[v];
            let lo = g.xadj[v] as usize;
            let hi = g.xadj[v + 1] as usize;
            let mut is_bnd = false;
            for k in lo..hi {
                if labels_init[g.adjncy[k] as usize] != lv {
                    is_bnd = true;
                    break;
                }
            }
            if is_bnd {
                if lv == PART_A {
                    bnd_a += 1;
                } else {
                    bnd_b += 1;
                }
            }
        }
        let mut labels = labels_init.clone();
        let sep_count = construct_separator(&g, &mut labels);
        assert!(sep_count <= bnd_a.min(bnd_b).max(1));
    }

    #[test]
    fn weighted_separator_minimizes_vertex_weight() {
        use crate::fm_refine::separator_weight;

        let g = Graph {
            nvtxs: 6,
            xadj: vec![0, 4, 6, 8, 10, 11, 14],
            adjncy: vec![1, 2, 3, 4, 0, 5, 0, 5, 0, 5, 0, 1, 2, 3],
            vwgt: vec![100, 10, 10, 10, 1, 1],
            adjwgt: Vec::new(),
        };
        let mut labels = vec![PART_A, PART_B, PART_B, PART_B, PART_A, PART_B];
        let sep_count = construct_separator(&g, &mut labels);
        assert!(is_valid_separator(&g, &labels));
        assert_eq!(sep_count, 3);
        assert_eq!(separator_weight(&g, &labels), 30);
        assert_eq!(labels[0], PART_A);
        assert_eq!(labels[1], PART_SEP);
        assert_eq!(labels[2], PART_SEP);
        assert_eq!(labels[3], PART_SEP);

        let g2 = Graph {
            nvtxs: 6,
            xadj: vec![0, 3, 5, 8, 10, 12, 14],
            adjncy: vec![2, 3, 4, 2, 4, 0, 1, 5, 0, 5, 0, 1, 2, 3],
            vwgt: vec![2, 10, 1, 10, 1, 1],
            adjwgt: Vec::new(),
        };
        let mut labels2 = vec![PART_A, PART_A, PART_B, PART_B, PART_A, PART_B];
        let sep_count2 = construct_separator(&g2, &mut labels2);
        assert!(is_valid_separator(&g2, &labels2));
        assert_eq!(sep_count2, 2);
        assert_eq!(separator_weight(&g2, &labels2), 3);
        assert_eq!(labels2[0], PART_SEP);
        assert_eq!(labels2[1], PART_A);
        assert_eq!(labels2[2], PART_SEP);
        assert_eq!(labels2[3], PART_B);
    }

    #[test]
    fn weighted_separator_matches_exact_min_weight_cover() {
        use crate::fm_refine::separator_weight;

        let mut rng = SplitMix::new(77);
        for _ in 0..20 {
            let na = 1 + rng.gen_range(5) as usize;
            let nb = 1 + rng.gen_range(5) as usize;
            let n = na + nb;
            let mut adj_lists: Vec<Vec<i32>> = vec![Vec::new(); n];
            for a in 0..na {
                for b in 0..nb {
                    if rng.gen_range(2) == 0 {
                        adj_lists[a].push((na + b) as i32);
                        adj_lists[na + b].push(a as i32);
                    }
                }
            }
            let mut xadj = vec![0i32];
            let mut adjncy = Vec::new();
            for list in &adj_lists {
                adjncy.extend_from_slice(list);
                xadj.push(adjncy.len() as i32);
            }
            let vwgt: Vec<i32> = (0..n).map(|_| 1 + rng.gen_range(50) as i32).collect();
            let g = Graph {
                nvtxs: n as i32,
                xadj,
                adjncy,
                vwgt,
                adjwgt: Vec::new(),
            };
            let mut best_w = i64::MAX;
            for mask in 0usize..(1usize << n) {
                let mut covers = true;
                for a in 0..na {
                    if (mask >> a) & 1 == 1 {
                        continue;
                    }
                    for &u in g.neighbors(a as i32) {
                        if (mask >> (u as usize)) & 1 == 0 {
                            covers = false;
                            break;
                        }
                    }
                    if !covers {
                        break;
                    }
                }
                if covers {
                    let w: i64 = (0..n)
                        .filter(|&v| (mask >> v) & 1 == 1)
                        .map(|v| g.vwgt[v] as i64)
                        .sum();
                    if w < best_w {
                        best_w = w;
                    }
                }
            }
            let mut labels: Vec<u8> = (0..n)
                .map(|v| if v < na { PART_A } else { PART_B })
                .collect();
            let sep_count = construct_separator(&g, &mut labels);
            assert!(is_valid_separator(&g, &labels));
            assert_eq!(sep_count, labels.iter().filter(|&&l| l == PART_SEP).count());
            assert_eq!(separator_weight(&g, &labels), best_w);
        }
    }
}
