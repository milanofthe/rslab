//! Sparse right-hand sides on the plan: the reach of a sparse column in the
//! supernodal factor and the port matrix `Z = B^T A^-1 B` from forward
//! sweeps limited to it.
//!
//! ## Reach
//!
//! Column `j` of `L` has its nonzeros in rows of the supernodes its
//! supernode's off-block rows lie in, so `L^-1 b` is zero outside the
//! closure of `b`'s nonzeros under "the supernodes of a supernode's
//! off-block rows" (Gilbert and Peierls 1988; Davis, *Direct Methods for
//! Sparse Linear Systems*, SIAM 2006, sec. 3.2). On an elimination tree that
//! is the path from each nonzero's supernode to the root. The closure is
//! taken over the row lists themselves, so it holds on any structure the
//! plan accepts. A supernode's off-block rows lie in later supernodes, so
//! the reach in ascending order is an order a forward sweep may take.
//!
//! ## Port matrix
//!
//! With `P^T S A S P = L D L^T` (`S` the real equilibration, `P` the
//! elimination order, `D` with 1x1 and 2x2 blocks):
//!
//! ```text
//! Z = B^T A^-1 B = (L^-1 P^T S B)^T D^-1 (L^-1 P^T S B) = Y^T D^-1 Y
//! ```
//!
//! with the plain transpose (complex symmetric, not Hermitian). `Y` is the
//! forward sweep of the scaled, permuted columns, restricted to their reach;
//! no backward sweep is needed. A 2x2 block of `D` couples two columns of
//! one supernode, which a reach holds together.
//!
//! The columns go in blocks of [`SOLVE_PORT_BLOCK`](crate::constants::SOLVE_PORT_BLOCK),
//! ordered by the first supernode each one reaches (columns starting in one
//! subtree share most of their reach). A block's `Y` is swept on the union
//! of its columns' reaches in a compact buffer of just those rows, node by
//! node with the plan's own node kernel (its triangle and GEMM products);
//! only where a node's off-block rows land differs. Only `Y` is kept: an
//! entry block of `Z` is `Y_I^T D^-1 Y_J` over the nodes two blocks share,
//! in ascending order, `D^-1` applied to a node's rows of `Y_J` when the
//! product reaches it, each node's rows as one GEMM. The rows of a block's
//! union outside a column's own reach hold exact zeros there. Each pair of
//! blocks is computed once, so `Z` is exactly symmetric, and the blocks and
//! pairs are fixed by the columns, so `Z` has the same bits for every thread
//! count.

use super::kernels::{solve_diagonal, sub_assign};
use super::plan::supernode_of;
use super::{SolvePlan, NONE};
use crate::constants::SOLVE_PORT_BLOCK;
use crate::error::RslabError;
use crate::memory::pushed;
use crate::numeric::ldlt::LdltPivots;
use crate::numeric::supernodal::panel::Layout;
use crate::numeric::supernodal::LlSchedule;
use crate::scalar::Scalar;
use crate::sparse::rhs::SparseRhs;
use crate::symbolic::SymbolicFactorization;
use rspool::Work;

/// How much of the factor a sparse right-hand side reaches
/// ([`LdltSolver::sparse_reach`](crate::LdltSolver::sparse_reach)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseReach {
    /// Supernodes in the reach.
    pub supernodes: usize,
    /// Factor columns (unknowns) in the reach.
    pub columns: usize,
    /// Panel entries of the reach's supernodes: the factor values a forward
    /// sweep limited to it reads.
    pub panel_entries: usize,
    /// Supernodes of the factor.
    pub total_supernodes: usize,
    /// Panel entries of the factor.
    pub total_panel_entries: usize,
}

pub(crate) struct ColumnMaps {
    sn_of: Vec<u32>,
    elim_of: Vec<usize>,
}

struct ReachScratch<T> {
    mark: Vec<u32>,
    stamp: u32,
    stack: Vec<u32>,
    map: Vec<u32>,
    t: Vec<T>,
}

impl<T> Default for ReachScratch<T> {
    fn default() -> Self {
        Self {
            mark: Vec::new(),
            stamp: 0,
            stack: Vec::new(),
            map: Vec::new(),
            t: Vec::new(),
        }
    }
}

impl<T> ReachScratch<T> {
    fn fit(&mut self, ns: usize, n: usize) {
        if self.mark.len() != ns {
            self.mark = vec![0; ns];
            self.stamp = 0;
        }
        if self.map.len() != n {
            self.map = vec![NONE; n];
        }
    }
}

struct ForwardBlock<T> {
    cols: Vec<usize>,
    nodes: Vec<u32>,
    offsets: Vec<usize>,
    y: Vec<T>,
}

fn collect_reach<'a>(
    sn_of: &[u32],
    off_rows: impl Fn(usize) -> &'a [u32],
    cols: impl Iterator<Item = usize>,
    mark: &mut [u32],
    stamp: &mut u32,
    stack: &mut Vec<u32>,
    out: &mut Vec<u32>,
) {
    if *stamp == u32::MAX {
        mark.fill(0);
        *stamp = 0;
    }
    *stamp += 1;
    let cur = *stamp;
    out.clear();
    for c in cols {
        let s0 = sn_of[c];
        if mark[s0 as usize] == cur {
            continue;
        }
        mark[s0 as usize] = cur;
        stack.push(s0);
        while let Some(s) = stack.pop() {
            out.push(s);
            let mut last = NONE;
            for &r in off_rows(s as usize) {
                let a = sn_of[r as usize];
                if a != last && mark[a as usize] != cur {
                    mark[a as usize] = cur;
                    stack.push(a);
                }
                last = a;
            }
        }
    }
    out.sort_unstable();
}

fn sparse_col_order<T: Scalar>(sn_of: &[u32], elim_of: &[usize], b: &SparseRhs<T>) -> Vec<usize> {
    let key = |c: usize| {
        (b.column(c).0.iter())
            .map(|&i| sn_of[elim_of[i]])
            .min()
            .unwrap_or(NONE)
    };
    let mut order: Vec<(u32, usize)> = (0..b.ncols()).map(|c| (key(c), c)).collect();
    order.sort_unstable();
    order.into_iter().map(|(_, c)| c).collect()
}

fn symbolic_sn_of(sym: &SymbolicFactorization) -> Vec<u32> {
    let mut sn_of = vec![0u32; sym.n];
    let mut col = 0usize;
    for (s, sn) in sym.supernodes.iter().enumerate() {
        sn_of[col..col + sn.ncol].fill(s as u32);
        col += sn.ncol;
    }
    sn_of
}

pub(crate) fn symbolic_sparse_reach(
    sym: &SymbolicFactorization,
    sched: &LlSchedule,
    rows: &[usize],
) -> SparseReach {
    let ns = sym.supernodes.len();
    let sn_of = symbolic_sn_of(sym);
    let mut mark = vec![0u32; ns];
    let mut stamp = 0u32;
    let mut stack = Vec::new();
    let mut nodes = Vec::new();
    let off = |s: usize| &sched.rows(s)[sym.supernodes[s].ncol..];
    collect_reach(
        &sn_of,
        off,
        rows.iter().map(|&i| sym.perm_inv[i]),
        &mut mark,
        &mut stamp,
        &mut stack,
        &mut nodes,
    );
    let entries = |s: usize| {
        let w = sym.supernodes[s].ncol;
        Layout::new(w, sched.rows(s).len() - w).len()
    };
    SparseReach {
        supernodes: nodes.len(),
        columns: nodes.iter().map(|&s| sym.supernodes[s as usize].ncol).sum(),
        panel_entries: nodes.iter().map(|&s| entries(s as usize)).sum(),
        total_supernodes: ns,
        total_panel_entries: (0..ns).map(entries).sum(),
    }
}

pub(crate) fn symbolic_port_matrix_bytes<T: Scalar>(
    sym: &SymbolicFactorization,
    sched: &LlSchedule,
    b: &SparseRhs<T>,
    threads: usize,
    serial: bool,
) -> u64 {
    let (n, ns, p) = (sym.n, sym.supernodes.len(), b.ncols());
    let (idx, word, vb) = (
        std::mem::size_of::<u32>(),
        std::mem::size_of::<usize>(),
        std::mem::size_of::<T>(),
    );
    let maps_bytes = n * (idx + word);
    if p == 0 {
        return maps_bytes as u64;
    }
    let sn_of = symbolic_sn_of(sym);
    let order = sparse_col_order(&sn_of, &sym.perm_inv, b);
    let groups: Vec<&[usize]> = order.chunks(SOLVE_PORT_BLOCK).collect();
    let n_groups = groups.len();
    let order_bytes = p * word + n_groups * std::mem::size_of::<&[usize]>();
    let off = |s: usize| &sched.rows(s)[sym.supernodes[s].ncol..];
    let mut mark = vec![0u32; ns];
    let mut stamp = 0u32;
    let mut stack = Vec::new();
    let mut nodes = Vec::new();
    let (mut blocks_y, mut blocks_meta, mut max_nodes, mut max_t) =
        (0usize, 0usize, 0usize, 0usize);
    for grp in &groups {
        let starts = grp
            .iter()
            .flat_map(|&c| b.column(c).0.iter().map(|&i| sym.perm_inv[i]));
        collect_reach(
            &sn_of, off, starts, &mut mark, &mut stamp, &mut stack, &mut nodes,
        );
        let nr = grp.len();
        let mut rows_g = 0usize;
        let mut max_m = 0usize;
        for &s in &nodes {
            let w = sym.supernodes[s as usize].ncol;
            rows_g += w;
            max_m = max_m.max(sched.rows(s as usize).len() - w);
        }
        blocks_y += rows_g * nr * vb;
        blocks_meta += pushed(nodes.len()) * idx + nodes.len() * word + nr * word;
        max_nodes = max_nodes.max(nodes.len());
        max_t = max_t.max(max_m * nr);
    }
    let workers = if serial || n_groups <= 1 {
        1
    } else {
        threads.min(n_groups).max(1)
    };
    let scratch_each = (ns + n + pushed(max_nodes)) * idx + 2 * max_t * vb;
    let block_hdrs = 2 * pushed(n_groups) * std::mem::size_of::<ForwardBlock<T>>();
    let phase1 = blocks_y + blocks_meta + block_hdrs + workers * scratch_each;
    let n_pairs = n_groups * (n_groups + 1) / 2;
    let mut products_vals = 0usize;
    for (i, gi) in groups.iter().enumerate() {
        for gj in &groups[i..] {
            products_vals += gi.len() * gj.len();
        }
    }
    products_vals *= vb;
    let scaled_bytes = blocks_y + 2 * pushed(n_groups) * std::mem::size_of::<Vec<T>>();
    let pairs_bytes = pushed(n_pairs) * std::mem::size_of::<(usize, usize)>();
    let products_bytes = products_vals + 2 * pushed(n_pairs) * std::mem::size_of::<Vec<T>>();
    let z_bytes = p * p * vb;
    let phase2 = blocks_y
        + blocks_meta
        + n_groups * std::mem::size_of::<ForwardBlock<T>>()
        + scaled_bytes
        + pairs_bytes
        + products_bytes
        + z_bytes;
    let order_build = p * (std::mem::size_of::<(u32, usize)>() + word);
    (maps_bytes + order_build.max(order_bytes + phase1.max(phase2))) as u64
}

impl<T: Scalar> SolvePlan<T> {
    pub(crate) fn column_maps(&self, perm: &[usize]) -> ColumnMaps {
        let sn_of = supernode_of(&self.sn_col, self.n);
        let elim_of = crate::ordering::inverse(perm);
        ColumnMaps { sn_of, elim_of }
    }

    fn reach_into(
        &self,
        maps: &ColumnMaps,
        cols: impl Iterator<Item = usize>,
        sc: &mut ReachScratch<T>,
        out: &mut Vec<u32>,
    ) {
        sc.fit(self.sn_col.len() - 1, self.n);
        collect_reach(
            &maps.sn_of,
            |s| &self.rows[self.row_ptr[s]..self.row_ptr[s + 1]],
            cols,
            &mut sc.mark,
            &mut sc.stamp,
            &mut sc.stack,
            out,
        );
    }

    pub(crate) fn sparse_reach(&self, perm: &[usize], rows: &[usize]) -> SparseReach {
        let maps = self.column_maps(perm);
        let mut sc = ReachScratch::<T>::default();
        let mut nodes = Vec::new();
        self.reach_into(
            &maps,
            rows.iter().map(|&i| maps.elim_of[i]),
            &mut sc,
            &mut nodes,
        );
        let entries = |s: usize| self.val_rng[s].1 - self.val_rng[s].0;
        SparseReach {
            supernodes: nodes.len(),
            columns: nodes
                .iter()
                .map(|&s| (self.sn_col[s as usize + 1] - self.sn_col[s as usize]) as usize)
                .sum(),
            panel_entries: nodes.iter().map(|&s| entries(s as usize)).sum(),
            total_supernodes: self.sn_col.len() - 1,
            total_panel_entries: self.vals.len(),
        }
    }

    fn fwd_node_compact(
        &self,
        s: u32,
        base: usize,
        nr: usize,
        y: &mut [T],
        map: &[u32],
        t: &mut Vec<T>,
    ) {
        debug_assert!(self.diag_inv.is_empty(), "the plan is not unit-diagonal");
        let nd = self.view(s);
        self.fwd_node_core(s, nr, &mut y[base * nr..(base + nd.w) * nr], false, t);
        for (r, &row) in self.rows[nd.r0..nd.r0 + nd.m].iter().enumerate() {
            let q = map[row as usize] as usize;
            sub_assign(&mut y[q * nr..(q + 1) * nr], &t[r * nr..(r + 1) * nr]);
        }
    }

    fn sparse_forward(
        &self,
        maps: &ColumnMaps,
        scale: &[f64],
        b: &SparseRhs<T>,
        cols: &[usize],
        sc: &mut ReachScratch<T>,
    ) -> ForwardBlock<T> {
        let nr = cols.len();
        let mut nodes = Vec::new();
        let starts = cols
            .iter()
            .flat_map(|&c| b.column(c).0.iter().map(|&i| maps.elim_of[i]));
        self.reach_into(maps, starts, sc, &mut nodes);
        let mut offsets = Vec::with_capacity(nodes.len());
        let mut rows = 0usize;
        for &s in &nodes {
            offsets.push(rows);
            let (lo, hi) = (
                self.sn_col[s as usize] as usize,
                self.sn_col[s as usize + 1] as usize,
            );
            for slot in &mut sc.map[lo..hi] {
                *slot = rows as u32;
                rows += 1;
            }
        }
        let mut y = vec![T::zero(); rows * nr];
        for (lane, &c) in cols.iter().enumerate() {
            let (rs, vs) = b.column(c);
            for (&i, &v) in rs.iter().zip(vs) {
                let q = sc.map[maps.elim_of[i]] as usize;
                y[q * nr + lane] = y[q * nr + lane] + v * T::from_real(scale[i]);
            }
        }
        let mut t = std::mem::take(&mut sc.t);
        for (&s, &base) in nodes.iter().zip(&offsets) {
            self.fwd_node_compact(s, base, nr, &mut y, &sc.map, &mut t);
        }
        sc.t = t;
        for &s in &nodes {
            sc.map[self.sn_col[s as usize] as usize..self.sn_col[s as usize + 1] as usize]
                .fill(NONE);
        }
        ForwardBlock {
            cols: cols.to_vec(),
            nodes,
            offsets,
            y,
        }
    }

    fn map_blocks<R: Send>(
        &self,
        n: usize,
        f: impl Fn(&mut ReachScratch<T>, usize) -> R + Sync + Send,
    ) -> Vec<R> {
        if n == 0 {
            return Vec::new();
        }
        if self.serial {
            let mut sc = ReachScratch::default();
            return (0..n).map(|i| f(&mut sc, i)).collect();
        }
        let started = rsprobe::Instant::now();
        let first = f(&mut ReachScratch::default(), 0);
        let ns = started.elapsed().as_nanos() as f64;
        let rest = rspool::map_init(
            n - 1,
            Work::ns(ns * (n - 1) as f64),
            ReachScratch::default,
            |sc, i| f(sc, i + 1),
        );
        std::iter::once(first).chain(rest).collect()
    }

    fn sparse_order(&self, maps: &ColumnMaps, b: &SparseRhs<T>) -> Vec<usize> {
        sparse_col_order(&maps.sn_of, &maps.elim_of, b)
    }

    pub(crate) fn port_matrix(
        &self,
        f: &LdltPivots<T>,
        scale: &[f64],
        b: &SparseRhs<T>,
    ) -> Result<Vec<T>, RslabError> {
        let p = b.ncols();
        let maps = self.column_maps(&f.perm);
        let order = self.sparse_order(&maps, b);
        let groups: Vec<&[usize]> = order.chunks(SOLVE_PORT_BLOCK).collect();
        let blocks = self.map_blocks(groups.len(), |sc, i| {
            self.sparse_forward(&maps, scale, b, groups[i], sc)
        });
        let scaled: Vec<Vec<T>> = self
            .map_blocks(blocks.len(), |_, i| {
                let bi = &blocks[i];
                let li = bi.cols.len();
                let mut v = bi.y.clone();
                for (&s, &off) in bi.nodes.iter().zip(&bi.offsets) {
                    let c0 = self.sn_col[s as usize] as usize;
                    let w = self.sn_col[s as usize + 1] as usize - c0;
                    solve_diagonal(f, &mut v[off * li..(off + w) * li], li, c0..c0 + w)?;
                }
                Ok::<_, RslabError>(v)
            })
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
        let pairs: Vec<(usize, usize)> = (0..blocks.len())
            .flat_map(|i| (i..blocks.len()).map(move |j| (i, j)))
            .collect();
        let products = self.map_blocks(pairs.len(), |_, k| {
            let (i, j) = pairs[k];
            self.block_product(&blocks[i], &blocks[j], &scaled[j])
        });
        let mut z = vec![T::zero(); p * p];
        for (&(i, j), prod) in pairs.iter().zip(&products) {
            let (bi, bj) = (&blocks[i], &blocks[j]);
            let lj = bj.cols.len();
            for (a, &pa) in bi.cols.iter().enumerate() {
                for (c, &pc) in bj.cols.iter().enumerate() {
                    if i == j && c < a {
                        continue;
                    }
                    let v = prod[a * lj + c];
                    z[pc * p + pa] = v;
                    z[pa * p + pc] = v;
                }
            }
        }
        Ok(z)
    }

    fn block_product(&self, bi: &ForwardBlock<T>, bj: &ForwardBlock<T>, bj_scaled: &[T]) -> Vec<T> {
        debug_assert!(bi.nodes.windows(2).all(|n| n[0] < n[1]));
        debug_assert!(bj.nodes.windows(2).all(|n| n[0] < n[1]));
        let (li, lj) = (bi.cols.len(), bj.cols.len());
        let mut out = vec![T::zero(); li * lj];
        let (mut p, mut q) = (0, 0);
        while p < bi.nodes.len() && q < bj.nodes.len() {
            let (s, t) = (bi.nodes[p], bj.nodes[q]);
            if s != t {
                if s < t {
                    p += 1;
                } else {
                    q += 1;
                }
                continue;
            }
            let c0 = self.sn_col[s as usize] as usize;
            let w = self.sn_col[s as usize + 1] as usize - c0;
            let (oi, oj) = (bi.offsets[p], bj.offsets[q]);
            // SAFETY: `out` is `li x lj` (column stride 1, row stride `lj`);
            // `Y_I^T`'s `li x w` entries are `bi.y[(oi + k) * li + a]` and
            // `(D^-1 Y_J)`'s `w x lj` entries are `bj_scaled[(oj + k) * lj + c]`.
            unsafe {
                crate::dense::gemm_backend::gemm(
                    li,
                    lj,
                    w,
                    out.as_mut_ptr(),
                    1,
                    lj as isize,
                    true,
                    bi.y.as_ptr().add(oi * li),
                    li as isize,
                    1,
                    bj_scaled.as_ptr().add(oj * lj),
                    1,
                    lj as isize,
                    T::one(),
                    T::one(),
                    false,
                    false,
                    false,
                    false,
                );
            }
            p += 1;
            q += 1;
        }
        out
    }
}

#[cfg(all(test, feature = "matgen"))]
mod tests {
    use super::*;
    use crate::numeric::settings::Settings;
    use crate::numeric::supernodal::solve::PlanWork;
    use crate::sparse::csc::CscMatrix;
    use crate::LdltSolver;
    use num_complex::Complex;

    type C = Complex<f64>;

    fn grid(m: usize) -> CscMatrix<C> {
        crate::matgen::stencil::helmholtz(
            &[m, m],
            C::new(0.3, -0.05),
            &crate::matgen::stencil::StencilOpts::default(),
        )
    }

    #[test]
    fn reach_holds_the_forward_sweep_and_compact_equals_full() {
        let a = grid(18);
        let f = LdltSolver::factor(&a, &Settings::default()).unwrap();
        let (plan, pv, scale) = f.parts();
        let maps = plan.column_maps(&pv.perm);
        let mut sc = ReachScratch::default();
        for &row in &[0usize, 17, 150, 323] {
            let b = SparseRhs::from_columns(a.n, &[vec![(row, C::new(1.0, 0.5))]]).unwrap();
            let blk = plan.sparse_forward(&maps, scale, &b, &[0], &mut sc);
            let mut y = vec![C::new(0.0, 0.0); a.n];
            y[maps.elim_of[row]] = C::new(1.0, 0.5) * scale[row];
            let mut work = PlanWork::default();
            plan.sweep(&mut work, 1, |w| plan.forward_block(1, &mut y, w));
            let mut covered = vec![false; a.n];
            for (&s, &base) in blk.nodes.iter().zip(&blk.offsets) {
                let c0 = plan.sn_col[s as usize] as usize;
                for k in 0..(plan.sn_col[s as usize + 1] as usize - c0) {
                    covered[c0 + k] = true;
                    let d = (blk.y[base + k] - y[c0 + k]).norm();
                    assert!(
                        d <= 1e-13 * (1.0 + y[c0 + k].norm()),
                        "row {row} col {}",
                        c0 + k
                    );
                }
            }
            for (&cov, &ye) in covered.iter().zip(&y) {
                assert!(cov || ye == C::new(0.0, 0.0), "nonzero outside the reach");
            }
        }
    }
}
