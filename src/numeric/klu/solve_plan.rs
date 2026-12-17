//! Parallel solve plans for KLU factors:
//!
//! 1. [`BtfSolvePlan`]: reverse-BTF level schedule across independent diagonal
//!    blocks when `F` has width > 1.
//! 2. [`SolveTree`]: exact union-find elimination-tree partition of a large
//!    diagonal block into independent leaf subtrees plus an ancestor set, so
//!    forward `L` and backward `U` solves run in parallel while keeping
//!    bit-identical results across thread counts and between `solve` and
//!    `solve_many`.

use super::{Ki, KI_UNSET};
use crate::constants::{KLU_SOLVE_TREE_MIN_NNZ, SOLVE_LEAF_SUBTREES, SOLVE_RHS_TILE};
use std::collections::BinaryHeap;

#[derive(Debug, Clone, Default)]
pub(super) struct BtfSolvePlan {
    pub(super) level_ptr: Vec<usize>,
    pub(super) level_blocks: Vec<usize>,
    pub(super) level_work: Vec<u64>,
}

impl BtfSolvePlan {
    pub(super) fn build(
        block_ptr: &[usize],
        l_colptr: &[usize],
        u_colptr: &[usize],
        f_colptr: &[usize],
        f_rowidx: &[Ki],
    ) -> Self {
        let nblocks = block_ptr.len().saturating_sub(1);
        if nblocks < 2 {
            return Self::default();
        }
        let mut level = vec![0usize; nblocks];
        let mut nlev = 1usize;
        for b in (0..nblocks).rev() {
            let (bs, be) = (block_ptr[b], block_ptr[b + 1]);
            let lb = level[b];
            for &r in &f_rowidx[f_colptr[bs]..f_colptr[be]] {
                let target = block_ptr.partition_point(|&p| p <= r as usize) - 1;
                if level[target] < lb + 1 {
                    level[target] = lb + 1;
                    nlev = nlev.max(lb + 2);
                }
            }
        }
        if nlev == nblocks {
            return Self::default();
        }
        let mut level_ptr = vec![0usize; nlev + 1];
        let mut level_work = vec![0u64; nlev];
        for (b, &l) in level.iter().enumerate() {
            let (bs, be) = (block_ptr[b], block_ptr[b + 1]);
            level_ptr[l + 1] += 1;
            let work = (l_colptr[be] - l_colptr[bs]) + (u_colptr[be] - u_colptr[bs]) + (be - bs);
            level_work[l] += work as u64;
        }
        for l in 0..nlev {
            level_ptr[l + 1] += level_ptr[l];
        }
        let mut fill = level_ptr.clone();
        let mut level_blocks = vec![0usize; nblocks];
        for b in (0..nblocks).rev() {
            let l = level[b];
            level_blocks[fill[l]] = b;
            fill[l] += 1;
        }
        Self {
            level_ptr,
            level_blocks,
            level_work,
        }
    }

    pub(super) fn is_active(&self) -> bool {
        !self.level_blocks.is_empty()
    }

    pub(super) fn heap_bytes(&self) -> u64 {
        use crate::memory::vec_bytes;
        vec_bytes(&self.level_ptr) + vec_bytes(&self.level_blocks) + vec_bytes(&self.level_work)
    }
}

#[derive(Debug, Clone)]
pub(super) struct SolveTree {
    pub(super) block: usize,
    pub(super) sub_ptr: Vec<usize>,
    pub(super) cols: Vec<Ki>,
    pub(super) anc_slot: Vec<Ki>,
    pub(super) ext_ptr: Vec<usize>,
    pub(super) ext_rows: Vec<Ki>,
    pub(super) par_work: u64,
    pub(super) anc_len: usize,
}

fn for_each_group_edge(
    bs: usize,
    bn: usize,
    gid: &[u32],
    (l_colptr, l_rowidx): (&[usize], &[Ki]),
    (u_colptr, u_rowidx): (&[usize], &[Ki]),
    (sn_last, u_sn_first): (&[Ki], &[Ki]),
    mut emit: impl FnMut(usize, usize),
) {
    let loc = |r: Ki| r as usize - bs;
    let mut j = 0;
    while j < bn {
        let q = loc(sn_last[bs + j]);
        let gk = gid[q] as usize;
        for &r in &l_rowidx[l_colptr[bs + q]..l_colptr[bs + q + 1]] {
            let gr = gid[loc(r)] as usize;
            if gk < gr {
                emit(gk, gr);
            }
        }
        j = q + 1;
    }
    let mut j = bn;
    while j > 0 {
        j -= 1;
        let p = loc(u_sn_first[bs + j]);
        let gr = gid[p] as usize;
        for &r in &u_rowidx[u_colptr[bs + p]..u_colptr[bs + p + 1]] {
            let gk = gid[loc(r)] as usize;
            if gk < gr {
                emit(gk, gr);
            }
        }
        j = p;
    }
}

impl SolveTree {
    pub(super) fn heap_bytes(&self) -> u64 {
        use crate::memory::vec_bytes;
        vec_bytes(&self.sub_ptr)
            + vec_bytes(&self.cols)
            + vec_bytes(&self.anc_slot)
            + vec_bytes(&self.ext_ptr)
            + vec_bytes(&self.ext_rows)
    }

    pub(super) fn build_all(
        block_ptr: &[usize],
        l_colptr: &[usize],
        l_rowidx: &[Ki],
        u_colptr: &[usize],
        u_rowidx: &[Ki],
        sn_last: &[Ki],
        u_sn_first: &[Ki],
    ) -> Vec<Self> {
        let mut out = Vec::new();
        for b in 0..block_ptr.len().saturating_sub(1) {
            let (bs, be) = (block_ptr[b], block_ptr[b + 1]);
            let nnz = (l_colptr[be] - l_colptr[bs]) + (u_colptr[be] - u_colptr[bs]);
            if nnz < KLU_SOLVE_TREE_MIN_NNZ {
                continue;
            }
            if let Some(tree) = Self::build_block(
                b,
                (bs, be),
                (l_colptr, l_rowidx),
                (u_colptr, u_rowidx),
                (sn_last, u_sn_first),
            ) {
                out.push(tree);
            }
        }
        out
    }

    #[cfg(test)]
    pub(super) fn build_block_for_test(
        block: usize,
        range: (usize, usize),
        l: (&[usize], &[Ki]),
        u: (&[usize], &[Ki]),
        sn: (&[Ki], &[Ki]),
    ) -> Option<Self> {
        Self::build_block(block, range, l, u, sn)
    }

    fn build_block(
        block: usize,
        (bs, be): (usize, usize),
        l: (&[usize], &[Ki]),
        u: (&[usize], &[Ki]),
        sn: (&[Ki], &[Ki]),
    ) -> Option<Self> {
        let bn = be - bs;
        let (l_colptr, l_rowidx) = l;
        let (u_colptr, _) = u;
        let (sn_last, u_sn_first) = sn;
        let loc = |r: Ki| r as usize - bs;

        let mut gid = vec![0u32; bn];
        let mut g_lo: Vec<usize> = Vec::new();
        let mut g_hi: Vec<usize> = Vec::new();
        let mut c = 0;
        while c < bn {
            let g = g_lo.len() as u32;
            let lo = c;
            let mut hi = c;
            while hi + 1 < bn && (loc(sn_last[bs + hi]) > hi || loc(u_sn_first[bs + hi + 1]) <= hi)
            {
                hi += 1;
            }
            gid[lo..=hi].fill(g);
            g_lo.push(lo);
            g_hi.push(hi);
            c = hi + 1;
        }
        let ng = g_lo.len();
        if ng < 2 {
            return None;
        }

        let mut deg = vec![0u32; ng];
        for_each_group_edge(bs, bn, &gid, l, u, sn, |_, gr| deg[gr] += 1);
        let mut edge_ptr = vec![0usize; ng + 1];
        for g in 0..ng {
            edge_ptr[g + 1] = edge_ptr[g] + deg[g] as usize;
        }
        let mut fill = edge_ptr.clone();
        let mut edges = vec![0u32; edge_ptr[ng]];
        for_each_group_edge(bs, bn, &gid, l, u, sn, |gk, gr| {
            edges[fill[gr]] = gk as u32;
            fill[gr] += 1;
        });

        let mut parent = vec![KI_UNSET; ng];
        let mut uf: Vec<u32> = (0..ng as u32).collect();
        for gr in 0..ng {
            for &gk in &edges[edge_ptr[gr]..edge_ptr[gr + 1]] {
                let mut root = gk as usize;
                while uf[root] as usize != root {
                    root = uf[root] as usize;
                }
                let mut v = gk as usize;
                while uf[v] as usize != root {
                    let next = uf[v] as usize;
                    uf[v] = root as u32;
                    v = next;
                }
                if root != gr {
                    parent[root] = gr as Ki;
                    uf[root] = gr as u32;
                }
            }
        }

        let mut g_work = vec![0u64; ng];
        for g in 0..ng {
            let (lo, hi) = (bs + g_lo[g], bs + g_hi[g] + 1);
            g_work[g] =
                ((l_colptr[hi] - l_colptr[lo]) + (u_colptr[hi] - u_colptr[lo]) + (hi - lo)) as u64;
        }
        let mut sub_work = g_work.clone();
        let mut child_deg = vec![0u32; ng];
        for g in 0..ng {
            let p = parent[g];
            if p != KI_UNSET {
                sub_work[p as usize] += sub_work[g];
                child_deg[p as usize] += 1;
            }
        }
        let total_work: u64 = (0..ng)
            .filter(|&g| parent[g] == KI_UNSET)
            .map(|g| sub_work[g])
            .sum();
        let mut child_ptr = vec![0usize; ng + 1];
        for g in 0..ng {
            child_ptr[g + 1] = child_ptr[g] + child_deg[g] as usize;
        }
        let mut cfill = child_ptr.clone();
        let mut children = vec![0u32; child_ptr[ng]];
        for (g, &p) in parent.iter().enumerate() {
            if p != KI_UNSET {
                children[cfill[p as usize]] = g as u32;
                cfill[p as usize] += 1;
            }
        }

        let mut heap: BinaryHeap<(u64, usize)> = BinaryHeap::new();
        for g in 0..ng {
            if parent[g] == KI_UNSET {
                heap.push((sub_work[g], g));
            }
        }
        let mut peeled: Vec<usize> = Vec::new();
        let mut anc_work = 0u64;
        let mut best_score = total_work;
        let mut best_step = 0usize;
        let assumed_workers = (2 * SOLVE_RHS_TILE) as u64;
        if heap.len() >= 2 {
            let max_sub = heap.peek().map_or(0, |&(w, _)| w);
            best_score = max_sub.max(total_work / assumed_workers);
        }
        while heap.len() < SOLVE_LEAF_SUBTREES {
            let Some((_, g)) = heap.pop() else {
                break;
            };
            let kids = &children[child_ptr[g]..child_ptr[g + 1]];
            if kids.is_empty() || anc_work + g_work[g] > total_work / 2 {
                break;
            }
            anc_work += g_work[g];
            peeled.push(g);
            for &ch in kids {
                heap.push((sub_work[ch as usize], ch as usize));
            }
            let max_sub = heap.peek().map_or(0, |&(w, _)| w);
            let par_work = total_work - anc_work;
            let score = anc_work + max_sub.max(par_work / assumed_workers);
            if heap.len() >= 2 && score < best_score {
                best_score = score;
                best_step = peeled.len();
            }
        }
        if best_step == 0 && best_score == total_work {
            return None;
        }
        let gain_num = SOLVE_RHS_TILE as u64;
        if best_score * gain_num >= total_work * (gain_num - 1) {
            return None;
        }

        let mut is_anc = vec![false; ng];
        for &g in &peeled[..best_step] {
            is_anc[g] = true;
        }
        let mut sub_roots: Vec<usize> = Vec::new();
        for g in 0..ng {
            if !is_anc[g] && (parent[g] == KI_UNSET || is_anc[parent[g] as usize]) {
                sub_roots.push(g);
            }
        }
        let nsub = sub_roots.len();
        if nsub < 2 {
            return None;
        }
        sub_roots.sort_unstable_by(|&a, &b| sub_work[b].cmp(&sub_work[a]).then(a.cmp(&b)));
        let mut g_sub = vec![KI_UNSET; ng];
        for (p, &root) in sub_roots.iter().enumerate() {
            g_sub[root] = p as Ki;
        }
        for g in (0..ng).rev() {
            if !is_anc[g] && g_sub[g] == KI_UNSET {
                g_sub[g] = g_sub[parent[g] as usize];
            }
        }

        let mut anc_slot = vec![KI_UNSET; bn];
        let mut sub_counts = vec![0usize; nsub + 1];
        let mut anc_len = 0usize;
        for c in 0..bn {
            let g = gid[c] as usize;
            if is_anc[g] {
                anc_slot[c] = anc_len as Ki;
                anc_len += 1;
                sub_counts[nsub] += 1;
            } else {
                sub_counts[g_sub[g] as usize] += 1;
            }
        }
        let mut sub_ptr = vec![0usize; nsub + 2];
        for i in 0..=nsub {
            sub_ptr[i + 1] = sub_ptr[i] + sub_counts[i];
        }
        let mut cpos = sub_ptr.clone();
        let mut cols = vec![0 as Ki; bn];
        for (c, &gv) in gid.iter().enumerate() {
            let g = gv as usize;
            let bucket = if is_anc[g] { nsub } else { g_sub[g] as usize };
            cols[cpos[bucket]] = (bs + c) as Ki;
            cpos[bucket] += 1;
        }
        sub_ptr.pop();

        let mut ext_ptr = Vec::with_capacity(nsub + 1);
        ext_ptr.push(0);
        let mut ext_rows: Vec<Ki> = Vec::new();
        let mut seen = vec![0u32; anc_len];
        for p in 0..nsub {
            let stamp = (p + 1) as u32;
            let scols = &cols[sub_ptr[p]..sub_ptr[p + 1]];
            let start = ext_rows.len();
            let mut i = 0;
            while i < scols.len() {
                let j = scols[i] as usize;
                let q = sn_last[j] as usize;
                let tail_col = if q > j { q } else { j };
                for &r in &l_rowidx[l_colptr[tail_col]..l_colptr[tail_col + 1]] {
                    let s = anc_slot[r as usize - bs];
                    if s != KI_UNSET && seen[s as usize] != stamp {
                        seen[s as usize] = stamp;
                        ext_rows.push(r);
                    }
                }
                i += q + 1 - j;
            }
            ext_rows[start..].sort_unstable();
            ext_ptr.push(ext_rows.len());
        }
        let par_work: u64 = sub_roots.iter().map(|&r| sub_work[r]).sum();

        Some(Self {
            block,
            sub_ptr,
            cols,
            anc_slot,
            ext_ptr,
            ext_rows,
            par_work,
            anc_len,
        })
    }
}
