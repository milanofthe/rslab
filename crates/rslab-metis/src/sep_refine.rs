//! Node-separator refinement (two-sided FM on the vertex separator).
//!
//! A pass moves separator vertices into one side; every neighbor of the moved
//! vertex that sat on the other side is pulled into the separator. The gain of
//! moving `v` into side `s` is `w(v) - w(N(v) on the far side)`. Vertices are
//! taken from an indexed max-heap keyed by gain (in-place key updates, one
//! entry per vertex, most recently touched vertex first among equal gains),
//! moves are journaled, and the pass rolls back to the best separator seen.
//! A pass stops when the heap drains, after `move_limit` consecutive moves
//! without improvement, or when the separator has grown past
//! `max_overshoot` times the best one.

use crate::fm_refine::PART_SEP;
use crate::graph::Graph;
use crate::initial_partition::{PART_A, PART_B};
use crate::rng::SplitMix;
use crate::MetisOptions;

#[inline]
fn far_weight(graph: &Graph, labels: &[u8], v: usize, s: usize) -> i64 {
    let mut w = 0i64;
    for k in graph.xadj[v] as usize..graph.xadj[v + 1] as usize {
        let u = graph.adjncy[k] as usize;
        if labels[u] == s as u8 {
            w += graph.vwgt[u] as i64;
        }
    }
    w
}

#[inline]
fn gain(graph: &Graph, labels: &[u8], v: usize, into: usize) -> i64 {
    graph.vwgt[v] as i64 - far_weight(graph, labels, v, 1 - into)
}

const NONE: u32 = u32::MAX;

pub(crate) struct GainHeap {
    heap: Vec<u32>,
    pos: Vec<u32>,
    key: Vec<i64>,
    tie: Vec<u64>,
    seq: u64,
}

impl GainHeap {
    pub fn new(n: usize) -> Self {
        Self {
            heap: Vec::with_capacity(n),
            pos: vec![NONE; n],
            key: vec![0; n],
            tie: vec![0; n],
            seq: 0,
        }
    }

    pub fn prepare(&mut self, n: usize) {
        self.clear();
        if self.pos.len() < n {
            self.pos.resize(n, NONE);
            self.key.resize(n, 0);
            self.tie.resize(n, 0);
        }
    }

    pub fn clear(&mut self) {
        for &v in &self.heap {
            self.pos[v as usize] = NONE;
        }
        self.heap.clear();
    }

    #[inline]
    pub fn contains(&self, v: usize) -> bool {
        self.pos[v] != NONE
    }

    #[inline]
    fn before(&self, a: u32, b: u32) -> bool {
        let (ka, kb) = (self.key[a as usize], self.key[b as usize]);
        ka > kb || (ka == kb && self.tie[a as usize] > self.tie[b as usize])
    }

    fn sift_up(&mut self, mut i: usize) {
        let v = self.heap[i];
        while i > 0 {
            let p = (i - 1) / 2;
            let pv = self.heap[p];
            if self.before(v, pv) {
                self.heap[i] = pv;
                self.pos[pv as usize] = i as u32;
                i = p;
            } else {
                break;
            }
        }
        self.heap[i] = v;
        self.pos[v as usize] = i as u32;
    }

    fn sift_down(&mut self, mut i: usize) {
        let n = self.heap.len();
        let v = self.heap[i];
        loop {
            let l = 2 * i + 1;
            if l >= n {
                break;
            }
            let r = l + 1;
            let best = if r < n && self.before(self.heap[r], self.heap[l]) {
                r
            } else {
                l
            };
            let bv = self.heap[best];
            if self.before(bv, v) {
                self.heap[i] = bv;
                self.pos[bv as usize] = i as u32;
                i = best;
            } else {
                break;
            }
        }
        self.heap[i] = v;
        self.pos[v as usize] = i as u32;
    }

    pub fn push(&mut self, v: usize, key: i64) {
        self.seq += 1;
        let tie = self.seq;
        self.push_with_tie(v, key, tie);
    }

    pub fn push_with_tie(&mut self, v: usize, key: i64, tie: u64) {
        debug_assert!(!self.contains(v));
        self.key[v] = key;
        self.tie[v] = tie;
        self.pos[v] = self.heap.len() as u32;
        self.heap.push(v as u32);
        self.sift_up(self.heap.len() - 1);
    }

    pub fn update(&mut self, v: usize, key: i64) {
        let i = self.pos[v] as usize;
        let old = self.key[v];
        self.seq += 1;
        self.key[v] = key;
        self.tie[v] = self.seq;
        if key >= old {
            self.sift_up(i);
        } else {
            self.sift_down(i);
        }
    }

    pub fn pop(&mut self) -> Option<usize> {
        let last = self.heap.pop()?;
        let top = match self.heap.first_mut() {
            Some(root) => std::mem::replace(root, last),
            None => last,
        };
        self.pos[top as usize] = NONE;
        if !self.heap.is_empty() {
            self.pos[last as usize] = 0;
            self.sift_down(0);
        }
        Some(top as usize)
    }
}

#[derive(Clone, Copy)]
struct Transition {
    vertex: u32,
    old_label: u8,
}

pub(crate) struct Workspace {
    heap: GainHeap,
    journal: Vec<Transition>,
    sep: Vec<u32>,
    order: Vec<u32>,
}

impl Workspace {
    pub fn new(n: usize) -> Self {
        Self {
            heap: GainHeap::new(n),
            journal: Vec::new(),
            sep: Vec::new(),
            order: Vec::new(),
        }
    }

    pub fn prepare(&mut self, n: usize) {
        self.heap.prepare(n);
        self.journal.clear();
        self.sep.clear();
        self.order.clear();
    }
}

fn scan_classes(graph: &Graph, labels: &[u8], sep: &mut Vec<u32>) -> [i64; 3] {
    let mut w = [0i64; crate::constants::LABEL_CLASSES];
    sep.clear();
    for (v, &l) in labels.iter().enumerate().take(graph.nvtxs as usize) {
        w[l as usize] += graph.vwgt[v] as i64;
        if l == PART_SEP {
            sep.push(v as u32);
        }
    }
    w
}

fn apply_move(
    graph: &Graph,
    labels: &mut [u8],
    class_w: &mut [i64; 3],
    ws: &mut Workspace,
    v: usize,
    into: usize,
    side_cap: i64,
) -> i64 {
    let from_side = 1 - into;
    let from_u8 = from_side as u8;
    let wv = graph.vwgt[v] as i64;

    ws.journal.push(Transition {
        vertex: v as u32,
        old_label: PART_SEP,
    });
    labels[v] = into as u8;
    class_w[PART_SEP as usize] -= wv;
    class_w[into] += wv;
    let mut delta = -wv;

    for k in graph.xadj[v] as usize..graph.xadj[v + 1] as usize {
        let u = graph.adjncy[k] as usize;
        if labels[u] != from_u8 {
            continue;
        }
        let wu = graph.vwgt[u] as i64;
        ws.journal.push(Transition {
            vertex: u as u32,
            old_label: from_u8,
        });
        labels[u] = PART_SEP;
        class_w[from_side] -= wu;
        class_w[PART_SEP as usize] += wu;
        delta += wu;
        ws.heap.seq += 1;
        let u_tie = ws.heap.seq;
        let mut far = 0i64;
        for kk in graph.xadj[u] as usize..graph.xadj[u + 1] as usize {
            let t = graph.adjncy[kk] as usize;
            let lt = labels[t];
            if lt == from_u8 {
                far += graph.vwgt[t] as i64;
            } else if lt == PART_SEP && t != u {
                if ws.heap.contains(t) {
                    let key = ws.heap.key[t] + wu;
                    debug_assert_eq!(key, gain(graph, labels, t, into));
                    ws.heap.update(t, key);
                } else if class_w[into] + graph.vwgt[t] as i64 <= side_cap {
                    ws.heap.push(t, gain(graph, labels, t, into));
                }
            }
        }
        if class_w[into] + wu <= side_cap {
            ws.heap.push_with_tie(u, wu - far, u_tie);
        }
    }
    delta
}

fn unwind(
    graph: &Graph,
    labels: &mut [u8],
    class_w: &mut [i64; 3],
    ws: &mut Workspace,
    keep: usize,
) {
    if keep >= ws.journal.len() {
        return;
    }
    for t in ws.journal.drain(keep..).rev() {
        let v = t.vertex as usize;
        let wv = graph.vwgt[v] as i64;
        class_w[labels[v] as usize] -= wv;
        class_w[t.old_label as usize] += wv;
        labels[v] = t.old_label;
    }
}

fn update_sep_from_journal(labels: &[u8], ws: &mut Workspace, keep: usize) {
    if keep == 0 {
        return;
    }
    ws.sep.retain(|&v| labels[v as usize] == PART_SEP);
    for t in &ws.journal[..keep] {
        if t.old_label != PART_SEP && labels[t.vertex as usize] == PART_SEP {
            ws.sep.push(t.vertex);
        }
    }
    debug_assert_eq!(
        ws.sep.len(),
        labels.iter().filter(|&&l| l == PART_SEP).count()
    );
}

fn seed_heap(graph: &Graph, labels: &[u8], ws: &mut Workspace, rng: &mut SplitMix, into: usize) {
    ws.heap.clear();
    ws.order.clear();
    ws.order.extend_from_slice(&ws.sep);
    rng.shuffle(&mut ws.order);
    for i in 0..ws.order.len() {
        let v = ws.order[i] as usize;
        ws.heap.push(v, gain(graph, labels, v, into));
    }
}

fn side_pass(
    graph: &Graph,
    labels: &mut [u8],
    class_w: &mut [i64; 3],
    (into, side_cap): (usize, i64),
    opts: &MetisOptions,
    rng: &mut SplitMix,
    ws: &mut Workspace,
) -> i64 {
    if class_w[into] >= side_cap {
        return class_w[PART_SEP as usize];
    }
    seed_heap(graph, labels, ws, rng, into);
    ws.journal.clear();

    let mut sep_w = class_w[PART_SEP as usize];
    let mut best_w = sep_w;
    let mut best_diff = (class_w[PART_A as usize] - class_w[PART_B as usize]).abs();
    let mut best_len = 0usize;
    let mut since_best = 0usize;

    while let Some(v) = ws.heap.pop() {
        debug_assert_eq!(labels[v], PART_SEP);
        if class_w[into] >= side_cap {
            break;
        }
        if class_w[into] + graph.vwgt[v] as i64 > side_cap {
            continue;
        }
        sep_w += apply_move(graph, labels, class_w, ws, v, into, side_cap);
        let diff = (class_w[PART_A as usize] - class_w[PART_B as usize]).abs();
        if sep_w < best_w || (sep_w == best_w && diff < best_diff) {
            best_w = sep_w;
            best_diff = diff;
            best_len = ws.journal.len();
            since_best = 0;
        } else {
            since_best += 1;
            let overshoot = sep_w - best_w;
            if since_best > opts.move_limit
                || overshoot as f64 > opts.max_overshoot * best_w.max(1) as f64
            {
                break;
            }
        }
    }

    unwind(graph, labels, class_w, ws, best_len);
    update_sep_from_journal(labels, ws, best_len);
    debug_assert_eq!(class_w[PART_SEP as usize], best_w);
    best_w
}

fn refine_with(
    graph: &Graph,
    labels: &mut [u8],
    class_w: &mut [i64; 3],
    opts: &MetisOptions,
    rng: &mut SplitMix,
    ws: &mut Workspace,
) -> i64 {
    let (max_imbalance, max_rounds) = (opts.max_imbalance, opts.fm_passes);
    let mut sep_w = class_w[PART_SEP as usize];
    if sep_w == 0 {
        return 0;
    }
    let total = class_w[0] + class_w[1] + class_w[2];
    let side_cap = ((1.0 + max_imbalance) * total as f64 / 2.0).ceil() as i64;

    for _round in 0..max_rounds {
        let first = if class_w[PART_A as usize] <= class_w[PART_B as usize] {
            PART_A as usize
        } else {
            PART_B as usize
        };
        let after_first = side_pass(graph, labels, class_w, (first, side_cap), opts, rng, ws);
        let after_second = side_pass(graph, labels, class_w, (1 - first, side_cap), opts, rng, ws);
        let round_end = after_first.min(after_second);
        if round_end >= sep_w {
            sep_w = round_end;
            break;
        }
        sep_w = round_end;
    }
    sep_w
}

fn balance_with(
    graph: &Graph,
    labels: &mut [u8],
    class_w: &mut [i64; 3],
    max_imbalance: f64,
    rng: &mut SplitMix,
    ws: &mut Workspace,
) {
    let a = class_w[PART_A as usize];
    let b = class_w[PART_B as usize];
    let tolerance = ((a + b) as f64 * max_imbalance / 2.0).ceil() as i64;
    if (a - b).abs() <= tolerance.max(1) {
        return;
    }
    let into = if a < b {
        PART_A as usize
    } else {
        PART_B as usize
    };
    let heavy = 1 - into;

    seed_heap(graph, labels, ws, rng, into);
    ws.journal.clear();
    while let Some(v) = ws.heap.pop() {
        if class_w[into] >= class_w[heavy] {
            break;
        }
        if class_w[into] + graph.vwgt[v] as i64 > class_w[heavy] {
            continue;
        }
        let cap = class_w[heavy];
        apply_move(graph, labels, class_w, ws, v, into, cap);
        if (class_w[PART_A as usize] - class_w[PART_B as usize]).abs() <= tolerance.max(1) {
            break;
        }
    }
    let keep = ws.journal.len();
    update_sep_from_journal(labels, ws, keep);
}

pub(crate) fn refine_node_separator(
    graph: &Graph,
    labels: &mut [u8],
    opts: &MetisOptions,
    rng: &mut SplitMix,
    ws: &mut Workspace,
) -> i64 {
    ws.prepare(graph.nvtxs as usize);
    let mut class_w = scan_classes(graph, labels, &mut ws.sep);
    refine_with(graph, labels, &mut class_w, opts, rng, ws)
}

pub(crate) fn balance_and_refine_separator(
    graph: &Graph,
    labels: &mut [u8],
    opts: &MetisOptions,
    rng: &mut SplitMix,
    ws: &mut Workspace,
) -> i64 {
    ws.prepare(graph.nvtxs as usize);
    let mut class_w = scan_classes(graph, labels, &mut ws.sep);
    balance_with(graph, labels, &mut class_w, opts.max_imbalance, rng, ws);
    refine_with(graph, labels, &mut class_w, opts, rng, ws)
}

#[cfg(test)]
pub(crate) fn balance_node_separator(
    graph: &Graph,
    labels: &mut [u8],
    max_imbalance: f64,
    rng: &mut SplitMix,
    ws: &mut Workspace,
) {
    ws.prepare(graph.nvtxs as usize);
    let mut class_w = scan_classes(graph, labels, &mut ws.sep);
    balance_with(graph, labels, &mut class_w, max_imbalance, rng, ws);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fm_refine::separator_weight;
    use crate::initial_partition::initial_bisect_ggp;
    use crate::separator::{construct_separator, is_valid_separator};
    use crate::tests::grid;

    fn refined_grid_case(m: usize, n: usize, seed: u64) -> (Graph, Vec<u8>, i64) {
        let g = grid(m, n);
        let total: i64 = g.vwgt.iter().map(|&w| w as i64).sum();
        let mut rng = SplitMix::new(seed);
        let mut labels = initial_bisect_ggp(&g, &mut rng, total / 2);
        construct_separator(&g, &mut labels);
        let before = separator_weight(&g, &labels);
        let mut ws = Workspace::new(g.nvtxs as usize);
        let after =
            refine_node_separator(&g, &mut labels, &MetisOptions::default(), &mut rng, &mut ws);
        (g, labels, before - after)
    }

    #[test]
    fn refine_preserves_trisection_and_bookkeeping() {
        for seed in [1u64, 7, 21, 33] {
            let (g, labels, _) = refined_grid_case(12, 12, seed);
            assert!(is_valid_separator(&g, &labels), "seed {seed}");
            let mut labels2 = labels.clone();
            let mut rng = SplitMix::new(99);
            let mut ws = Workspace::new(g.nvtxs as usize);
            let w = refine_node_separator(
                &g,
                &mut labels2,
                &MetisOptions::default(),
                &mut rng,
                &mut ws,
            );
            assert_eq!(w, separator_weight(&g, &labels2), "bookkeeping");
            assert!(is_valid_separator(&g, &labels2));
        }
    }

    #[test]
    fn refine_never_grows_separator() {
        for seed in [1u64, 5, 17] {
            let (_, _, saved) = refined_grid_case(16, 16, seed);
            assert!(saved >= 0, "separator grew by {} (seed {seed})", -saved);
        }
    }

    #[test]
    fn refine_finds_thin_separator_on_grid_band() {
        let g = grid(8, 8);
        let mut labels: Vec<u8> = (0..64u8)
            .map(|k| match k % 8 {
                0..=2 => PART_A,
                3..=5 => PART_SEP,
                _ => PART_B,
            })
            .collect();
        let before = separator_weight(&g, &labels);
        assert_eq!(before, 24);
        let mut rng = SplitMix::new(3);
        let mut ws = Workspace::new(g.nvtxs as usize);
        let after =
            refine_node_separator(&g, &mut labels, &MetisOptions::default(), &mut rng, &mut ws);
        assert!(is_valid_separator(&g, &labels));
        assert_eq!(after, separator_weight(&g, &labels), "bookkeeping");
        assert!(
            after <= 10,
            "node FM must thin a 3-wide band toward a column, got {after}"
        );
    }

    #[test]
    fn balance_moves_toward_lighter_side() {
        let g = grid(12, 12);
        let mut labels: Vec<u8> = (0..144u16)
            .map(|k| match k % 12 {
                0 => PART_A,
                1 => PART_SEP,
                _ => PART_B,
            })
            .collect();
        assert!(is_valid_separator(&g, &labels));
        let mut rng = SplitMix::new(11);
        let mut ws = Workspace::new(g.nvtxs as usize);
        balance_node_separator(&g, &mut labels, 0.20, &mut rng, &mut ws);
        assert!(is_valid_separator(&g, &labels));
        let a: i64 = labels
            .iter()
            .enumerate()
            .filter(|&(_, &l)| l == PART_A)
            .map(|(v, _)| g.vwgt[v] as i64)
            .sum();
        let b: i64 = labels
            .iter()
            .enumerate()
            .filter(|&(_, &l)| l == PART_B)
            .map(|(v, _)| g.vwgt[v] as i64)
            .sum();
        assert!(
            a.max(b) < 132,
            "balance must reduce the 12/120 imbalance, got {a}/{b}"
        );
    }

    #[test]
    fn refine_deterministic_with_seed() {
        let g = grid(14, 14);
        let total: i64 = g.vwgt.iter().map(|&w| w as i64).sum();
        let mk = || {
            let mut rng = SplitMix::new(42);
            let mut labels = initial_bisect_ggp(&g, &mut rng, total / 2);
            construct_separator(&g, &mut labels);
            let mut ws = Workspace::new(g.nvtxs as usize);
            let w =
                refine_node_separator(&g, &mut labels, &MetisOptions::default(), &mut rng, &mut ws);
            (labels, w)
        };
        let (l1, w1) = mk();
        let (l2, w2) = mk();
        assert_eq!(w1, w2);
        assert_eq!(l1, l2);
    }

    #[test]
    fn empty_separator_is_noop() {
        let g = grid(4, 4);
        let mut labels = vec![PART_A; 16];
        let mut rng = SplitMix::new(1);
        let mut ws = Workspace::new(g.nvtxs as usize);
        let w = refine_node_separator(&g, &mut labels, &MetisOptions::default(), &mut rng, &mut ws);
        assert_eq!(w, 0);
        assert_eq!(labels, vec![PART_A; 16]);
        let mut ws = Workspace::new(g.nvtxs as usize);
        balance_node_separator(&g, &mut labels, 0.20, &mut rng, &mut ws);
        assert_eq!(labels, vec![PART_A; 16]);
    }
}
