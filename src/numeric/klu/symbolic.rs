//! The analysis: the block triangular form and the per-block orderings.

use super::*;
use crate::constants::{
    IDX32_BYTES, KLU_DFS_BYTES_PER_COL, KLU_FACTOR_ARRAYS, KLU_F_RESERVE_DIV, KLU_L_RESERVE,
    KLU_PAR_BLOCK_BYTES, KLU_U_RESERVE, WORD_BYTES,
};
use crate::sparse::csc::CscPattern;
use crate::symbolic::OrderingMethod::{self, Amd, Amf};

impl KluSymbolic {
    /// Heap bytes this analysis holds: the block permutations and the stored
    /// pattern the refactorization checks against.
    pub fn heap_bytes(&self) -> u64 {
        use crate::memory::vec_bytes;
        vec_bytes(&self.pre_row_perm)
            + vec_bytes(&self.col_perm)
            + vec_bytes(&self.block_ptr)
            + vec_bytes(&self.pat_col_ptr)
            + vec_bytes(&self.pat_row_idx)
    }

    /// Analyze the pattern of `a`: BTF, AMD on every block, and AMF next to
    /// it on the blocks where another order can have a smaller factor (see
    /// [`KluOrdering::race`]). The values are read only by the row matching.
    ///
    /// Fails with [`RslabError::StructurallySingular`] when no complete
    /// matching exists (some set of `k` columns has entries in fewer than `k`
    /// rows), such a matrix is singular for *every* value assignment.
    pub fn analyze<T: Scalar>(a: &GeneralCsc<T>, settings: &Settings) -> Result<Self, RslabError> {
        let ordering = KluOrdering::amd(a, settings)?.race(a)?;
        Ok(Self::from_ordering(a, ordering))
    }

    /// The analysis of `a` with the block orders of `ordering`.
    pub(crate) fn from_ordering<T: Scalar>(a: &GeneralCsc<T>, ordering: KluOrdering) -> Self {
        let n = a.n;
        let (predicted, blocks) = (ordering.estimate(), ordering.used());
        let (pre_row_perm, col_perm, block_ptr) = ordering.permutations();
        let mut pinv_pre = vec![0 as Ki; n];
        for (k, &r) in pre_row_perm.iter().enumerate() {
            pinv_pre[r] = k as Ki;
        }
        let mut pat_col_ptr = Vec::with_capacity(n + 1);
        let mut pat_row_idx = Vec::with_capacity(a.nnz());
        pat_col_ptr.push(0);
        for &c in &col_perm {
            for &r in &a.row_idx[a.col_ptr[c]..a.col_ptr[c + 1]] {
                pat_row_idx.push(pinv_pre[r] as usize);
            }
            pat_col_ptr.push(pat_row_idx.len());
        }
        Self {
            n,
            nnz: a.nnz(),
            pre_row_perm,
            col_perm,
            block_ptr,
            pat_col_ptr,
            pat_row_idx,
            predicted,
            blocks,
            fill: std::sync::OnceLock::new(),
        }
    }

    // https://github.com/milanofthe/rslab/issues/290
    fn symbolic_fill(&self) -> &KluFill {
        self.fill.get_or_init(|| self.symbolic_fill_uncached())
    }

    fn symbolic_fill_uncached(&self) -> KluFill {
        let n = self.n;
        let mut stamp = vec![0usize; n];
        let mut node_stack = vec![0usize; n];
        let mut cur_stack = vec![0usize; n];
        let mut l_colptr = vec![0usize];
        let mut l_rowidx: Vec<usize> = Vec::new();
        let mut leaves: Vec<usize> = Vec::new();
        let (mut u_nnz, mut f_nnz, mut flops) = (0u64, 0u64, 0u64);
        let mut level = vec![0usize; n];
        let mut replay = Vec::new();
        let nblocks = self.block_ptr.len() - 1;
        let (mut seq, mut par) = (BlockCaps::default(), (0u64, 0u64));
        let mut cap = [
            KLU_L_RESERVE * self.nnz,
            KLU_U_RESERVE * self.nnz,
            self.nnz / KLU_F_RESERVE_DIV,
        ];
        let mut len = [0usize; KLU_FACTOR_ARRAYS];

        for b in 0..nblocks {
            let (bs, be) = (self.block_ptr[b], self.block_ptr[b + 1]);
            let before = (l_rowidx.len(), u_nnz as usize, f_nnz as usize);
            let (mut w_b, mut nlev) = (0u64, 1usize);
            for j in bs..be {
                let sj = j + 1;
                let mut lj = 0usize;
                w_b += crate::constants::COL_WORK;
                leaves.clear();
                for &pre in &self.pat_row_idx[self.pat_col_ptr[j]..self.pat_col_ptr[j + 1]] {
                    if pre < bs {
                        f_nnz += 1;
                        continue;
                    }
                    if stamp[pre] == sj {
                        continue;
                    }
                    stamp[pre] = sj;
                    if pre >= j {
                        leaves.push(pre);
                        continue;
                    }
                    let mut d = 0usize;
                    node_stack[0] = pre;
                    cur_stack[0] = l_colptr[pre];
                    loop {
                        let u = node_stack[d];
                        let endp = l_colptr[u + 1];
                        let mut descended = false;
                        while cur_stack[d] < endp {
                            let ch = l_rowidx[cur_stack[d]];
                            cur_stack[d] += 1;
                            if stamp[ch] == sj {
                                continue;
                            }
                            stamp[ch] = sj;
                            if ch >= j {
                                leaves.push(ch);
                                continue;
                            }
                            d += 1;
                            node_stack[d] = ch;
                            cur_stack[d] = l_colptr[ch];
                            descended = true;
                            break;
                        }
                        if descended {
                            continue;
                        }
                        u_nnz += 1;
                        flops += 2 * (l_colptr[u + 1] - l_colptr[u]) as u64;
                        w_b += (l_colptr[u + 1] - l_colptr[u]) as u64;
                        lj = lj.max(level[u] + 1);
                        if d == 0 {
                            break;
                        }
                        d -= 1;
                    }
                }
                for &lv in &leaves {
                    if lv != j {
                        l_rowidx.push(lv);
                    }
                }
                flops += (l_rowidx.len() - l_colptr[j]) as u64;
                l_colptr.push(l_rowidx.len());
                level[j] = lj;
                nlev = nlev.max(lj + 1);
            }
            replay.push((w_b, nlev));
            let annz = self.pat_col_ptr[be] - self.pat_col_ptr[bs];
            let got = [
                l_rowidx.len() - before.0,
                u_nnz as usize - before.1,
                f_nnz as usize - before.2,
            ];
            seq.fill(be - bs, annz, got[0], got[1], got[2]);
            let mut fresh = BlockCaps::default();
            fresh.fill(be - bs, annz, got[0], got[1], got[2]);
            let (v, o) = fresh.bytes();
            par = (par.0 + v, par.1 + o);
            for i in 0..KLU_FACTOR_ARRAYS {
                cap[i] = crate::memory::grown(cap[i], len[i] + got[i]);
                len[i] += got[i];
            }
        }
        let n1 = (n + 1) as u64;
        let (idx, word) = (IDX32_BYTES as u64, WORD_BYTES as u64);
        let (seq_arrays, seq_block) = if nblocks == 1 {
            let moved = (
                (seq.l + seq.u + seq.diag) as u64,
                (IDX32_BYTES * (seq.l + seq.u) + WORD_BYTES * (seq.colptr[0] + seq.colptr[1]))
                    as u64,
            );
            let all = seq.bytes();
            (
                (moved.0, moved.1 + word * n1),
                (all.0 - moved.0, all.1 - moved.1),
            )
        } else {
            let entries = cap.iter().sum::<usize>() as u64;
            let colptrs = (KLU_FACTOR_ARRAYS * WORD_BYTES) as u64;
            (
                (entries + n as u64, idx * entries + colptrs * n1),
                seq.bytes(),
            )
        };
        KluFill {
            l_nnz: l_rowidx.len() as u64,
            u_nnz,
            f_nnz,
            flops,
            seq_arrays,
            seq_block,
            par_blocks: par,
            replay,
        }
    }

    pub(super) fn parallel_blocks<T: Scalar>(&self) -> bool {
        let nblocks = self.block_ptr.len() - 1;
        if nblocks < 2 {
            return false;
        }
        let entries = |b: usize| {
            (self.pat_col_ptr[self.block_ptr[b + 1]] - self.pat_col_ptr[self.block_ptr[b]]) as f64
        };
        let largest = (0..nblocks).map(entries).fold(0.0, f64::max).max(1.0);
        let total = self.nnz as f64;
        let pieces = ((total / largest) as usize).min(nblocks);
        let rate = super::factor::FACTOR_RATE.of::<T>();
        rspool::Work::of(total, rate).width(pieces) > 1
    }

    /// **A-priori** factor fill (`L` + `U` + diagonal + off-block entries),
    /// from the analysis alone: each block's `L` as the Cholesky factor of
    /// its symmetrized, ordered pattern predicts it (Gilbert-Ng-Peyton
    /// column counts, computed with the ordering at near-linear cost), `U`
    /// as its transpose. Under diagonal pivoting an upper bound on
    /// [`symbolic_factor_nnz`](Self::symbolic_factor_nnz) (George and Ng),
    /// tight on a structurally symmetric block; without its cost, which is
    /// about that of a numeric factor. The fill estimate to route on.
    pub fn estimated_factor_nnz(&self) -> usize {
        self.predicted.factor_nnz as usize
    }

    /// **A-priori** flop count of the factorization on the same prediction
    /// as [`estimated_factor_nnz`](Self::estimated_factor_nnz): per column
    /// with `c` entries below the diagonal, `c` divisions and `c^2`
    /// multiply-subtract pairs.
    pub fn estimated_flops(&self) -> u64 {
        self.predicted.flops
    }

    /// Exact symbolic factor fill (`L` + `U` + diagonal + off-block entries)
    /// under the diagonal-pivoting assumption, the memory-backstop metric,
    /// mirroring [`LuSymbolic::symbolic_factor_nnz`](crate::LuSymbolic::symbolic_factor_nnz).
    pub fn symbolic_factor_nnz(&self) -> usize {
        let fill = self.symbolic_fill();
        (fill.l_nnz + fill.u_nnz + self.n as u64 + fill.f_nnz) as usize
    }

    /// **A-priori** memory/work estimate for factoring a matrix of scalar
    /// type `T` with this analysis, deterministic, computed from the stored
    /// pattern alone, mirroring [`LuSymbolic::estimate_memory`](crate::LuSymbolic::estimate_memory).
    ///
    /// KLU specifics: the fill is exact under diagonal pivoting (threshold
    /// pivoting can shift it slightly); `factor_flops` is the Gilbert-Peierls
    /// flop count (not the supernodal `nrow^2*ncol` proxy); the estimate
    /// counts the factorization as sequential, so `critical_path_flops ==
    /// factor_flops` and `max_tree_width == 1`; there are no dense panels.
    pub fn estimate_memory<T: Scalar>(&self) -> crate::diagnostics::MemoryEstimate {
        let fill = self.symbolic_fill();
        let plan = self.memory_plan::<T>(&Settings::default(), 1);
        crate::diagnostics::MemoryEstimate {
            value_bytes: std::mem::size_of::<T>(),
            factor_nnz: fill.l_nnz + fill.u_nnz + self.n as u64 + fill.f_nnz,
            factor_bytes: plan.factor_bytes,
            panels_all_bytes: 0,
            panel_live_peak_bytes: 0,
            transient_peak_bytes: plan.peak_bytes(),
            factor_flops: fill.flops,
            critical_path_flops: fill.flops,
            max_tree_width: 1,
        }
    }

    /// The heap a factorization of scalar type `T` needs, and a solve of
    /// `nrhs` right-hand sides after it, predicted from the stored pattern
    /// before any numeric work, mirroring
    /// [`LuSymbolic::memory_plan`](crate::LuSymbolic::memory_plan). The KLU
    /// plan does not depend on the settings. The fill is exact under
    /// diagonal pivoting; the first call pays the symbolic fill pass, about
    /// the cost of a factorization.
    pub fn memory_plan<T: Scalar>(&self, _settings: &Settings, nrhs: usize) -> crate::MemoryPlan {
        let fill = self.symbolic_fill();
        let vb = std::mem::size_of::<T>() as u64;
        let (n, nnz) = (self.n as u64, self.nnz as u64);
        let nblocks = (self.block_ptr.len() - 1) as u64;
        let price = |(v, o): (u64, u64)| v * vb + o;
        let (idx, word) = (IDX32_BYTES as u64, WORD_BYTES as u64);
        let parallel = self.parallel_blocks::<T>();
        let threads = if parallel { rspool::threads() } else { 1 };
        let entries = fill.l_nnz + fill.u_nnz + fill.f_nnz;
        let colptrs = (KLU_FACTOR_ARRAYS * WORD_BYTES) as u64;
        let exact = (entries + n) * vb + idx * entries + colptrs * (n + 1);
        let arrays = if parallel {
            exact
        } else {
            price(fill.seq_arrays)
        };
        let supernode_layout = (idx + 1) * n;
        let row_scaling = word * n;
        let row_perm_and_inverse = 2 * word * n;
        let col_perm = word * n;
        let block_ptr = word * (nblocks + 1);
        let scatter_program = word * nnz;
        let around = supernode_layout
            + row_scaling
            + row_perm_and_inverse
            + col_perm
            + block_ptr
            + scatter_program
            + 2 * word * nblocks;
        let (mut planned, mut levels) = (0usize, 0u64);
        for (b, &(_, nlev)) in fill.replay.iter().enumerate() {
            let bn = self.block_ptr[b + 1] - self.block_ptr[b];
            if super::factor::planned(bn, nlev) {
                planned += 1;
                levels += (std::mem::size_of::<Ki>() * bn
                    + IDX32_BYTES * (nlev + 1)
                    + std::mem::size_of::<u64>() * nlev) as u64;
            }
        }
        let entry = std::mem::size_of::<BlockPlan>();
        let around = around + (crate::memory::pushed(planned) * entry) as u64 + levels;
        let factor = arrays + around;
        let max_bn = self.max_block_size() as u64;
        let scratch = max_bn * (KLU_DFS_BYTES_PER_COL + vb);
        let base = word * n + word * nnz + word * n;
        let during = if parallel {
            base + price(fill.par_blocks)
                + exact
                + threads as u64 * scratch
                + KLU_PAR_BLOCK_BYTES * nblocks
        } else {
            base + arrays + price(fill.seq_block) + scratch
        };
        crate::MemoryPlan {
            threads,
            nrhs,
            analysis_bytes: self.heap_bytes(),
            analysis_growth_bytes: 0,
            factor_bytes: factor,
            factor_peak_bytes: during.max(factor + word * n) + crate::constants::BOOKKEEPING,
            solve_bytes: 2 * n * nrhs as u64 * vb + max_bn * vb,
            kept_bytes: 0,
        }
    }

    /// Matrix dimension.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Number of diagonal blocks in the BTF form.
    pub fn n_blocks(&self) -> usize {
        self.block_ptr.len() - 1
    }

    /// Size of the largest diagonal block (the only part that generates fill).
    pub fn max_block_size(&self) -> usize {
        (0..self.n_blocks())
            .map(|b| self.block_ptr[b + 1] - self.block_ptr[b])
            .max()
            .unwrap_or(0)
    }

    /// Diagonal-block boundaries (`n_blocks + 1` entries).
    pub fn block_ptr(&self) -> &[usize] {
        &self.block_ptr
    }

    /// Numeric factorization of `a`, which must share the analyzed pattern.
    /// Records the measured factor stage in the solver's
    /// [`diagnostics`](KluSolver::diagnostics), and the a-priori estimate when
    /// [`estimate_memory`](Self::estimate_memory) computed it (the estimate
    /// costs about as much as the factorization, so it is never computed
    /// implicitly).
    pub fn factor<T: Scalar>(
        &self,
        a: &GeneralCsc<T>,
        settings: &Settings,
    ) -> Result<KluSolver<T>, RslabError> {
        let _s = rsprobe::scope!("factor");
        rsprobe::add!("blocks", self.n_blocks());
        let estimate = self.fill.get().map(|_| self.estimate_memory::<T>());
        let factors = factor_impl(self, a, settings)?;
        let nnz =
            (factors.l_val.len() + factors.u_val.len() + factors.udiag.len() + factors.f_val.len())
                as u64;
        let entry = (std::mem::size_of::<T>() + std::mem::size_of::<Ki>()) as u64;
        let diagnostics = crate::diagnostics::Diagnostics {
            threads: 1,
            n: a.n,
            nnz_a: a.row_idx.len() as u64,
            factor_nnz: nnz,
            factor_bytes: nnz * entry,
            estimate,
            decisions: crate::diagnostics::Decisions {
                ordering_requested: format!("{:?}", settings.ordering.method),
                ordering_used: self.blocks.used().to_string(),
                scaling: if settings.row_scaled() {
                    "RowMaxAbs".to_string()
                } else {
                    "Identity".to_string()
                },
                method: "Klu".to_string(),
                btf_blocks: self.n_blocks(),
                ..Default::default()
            },
            warnings: settings.ignored_on(FactorPath::Klu),
            ..Default::default()
        };
        diagnostics.probe();
        Ok(KluSolver {
            factors,
            diagnostics,
            solves: Default::default(),
            works: Default::default(),
        })
    }
}

/// The block orders of the analysis: the block triangular form of the
/// matching that the analysis takes, and one order per block of more than
/// two columns, as a permutation of its columns in that form.
pub(crate) struct KluOrdering {
    form: btf::BtfForm,
    orders: Vec<Option<BlockOrder>>,
    off_block: u64,
}

impl KluOrdering {
    /// AMD on every block. Without a weighted matching, of the forms of the
    /// candidate matchings the one with the least predicted factor, the
    /// earliest of equals.
    pub(crate) fn amd<T: Scalar>(
        a: &GeneralCsc<T>,
        settings: &Settings,
    ) -> Result<Self, RslabError> {
        a.validate()?;
        let _s = rsprobe::scope!("analyze");
        rsprobe::add!("nonzeros", a.nnz());
        let n = a.n;
        if n as u64 >= KI_FBIT as u64 || a.nnz() as u64 >= KI_FBIT as u64 {
            return Err(RslabError::InvalidInput(
                "klu: dimension/nnz exceeds the 31-bit index range of this path".to_string(),
            ));
        }
        let weighted = if settings.matching {
            let _s = rsprobe::scope!(DEBUG, "matching");
            let cache = crate::scaling::mc64::compute_matching_general(a)?;
            (cache.n_matched == n).then_some(cache.perm)
        } else {
            None
        };
        if let Some(m) = weighted {
            return Self::of_form(a, btf::btf_from_matching(n, &a.col_ptr, &a.row_idx, m));
        }
        // https://github.com/milanofthe/rslab/issues/290
        let cands = btf::matching_candidates(n, &a.col_ptr, &a.row_idx)
            .ok_or(RslabError::StructurallySingular)?;
        let mut failed = None;
        let forms = cands.into_iter().map_while(|m| {
            let form = btf::btf_from_matching(n, &a.col_ptr, &a.row_idx, m);
            Self::of_form(a, form).map_err(|e| failed = Some(e)).ok()
        });
        let best = crate::symbolic::least(forms, Self::score);
        if let Some(e) = failed {
            return Err(e);
        }
        best.ok_or_else(|| RslabError::InvalidInput("klu: no matching candidate".to_string()))
    }

    // https://github.com/milanofthe/rslab/issues/290
    fn of_form<T: Scalar>(a: &GeneralCsc<T>, form: btf::BtfForm) -> Result<Self, RslabError> {
        let _s = rsprobe::scope!(DEBUG, "ordering");
        let pinv = inverse(&form.row_perm);
        let nblocks = form.block_ptr.len() - 1;
        let mut orders = Vec::with_capacity(nblocks);
        let mut off_block = 0u64;
        for b in 0..nblocks {
            let (bs, be) = (form.block_ptr[b], form.block_ptr[b + 1]);
            for &c in &form.col_perm[bs..be] {
                let rows = &a.row_idx[a.col_ptr[c]..a.col_ptr[c + 1]];
                off_block += rows.iter().filter(|&&r| (pinv[r] as usize) < bs).count() as u64;
            }
            orders.push(match be - bs {
                bn if bn <= 2 => None,
                _ => Some(BlockOrder::of(&block_pattern(a, &form, &pinv, b)?, Amd)?),
            });
        }
        Ok(Self {
            form,
            orders,
            off_block,
        })
    }

    /// AMF next to the order of every block that another order can improve,
    /// keeping the smaller predicted factor and AMD on a tie
    /// ([`BlockOrder::least`]). A block whose order has no fill is kept as it
    /// is: the factor of every order holds the pattern, so none is smaller.
    pub(crate) fn race<T: Scalar>(mut self, a: &GeneralCsc<T>) -> Result<Self, RslabError> {
        let _s = rsprobe::scope!("race");
        let pinv = inverse(&self.form.row_perm);
        for b in 0..self.orders.len() {
            let Some(order) = self.orders[b].take_if(|o| o.lnz > o.no_fill) else {
                continue;
            };
            let amf = BlockOrder::of(&block_pattern(a, &self.form, &pinv, b)?, Amf)?;
            self.orders[b] = BlockOrder::least([order, amf]);
        }
        Ok(self)
    }

    fn score(&self) -> u64 {
        self.orders.iter().flatten().map(|o| o.lnz).sum()
    }

    /// The predicted factor and flops, see
    /// [`KluSymbolic::estimated_factor_nnz`].
    pub(crate) fn estimate(&self) -> KluEstimate {
        let mut estimate = KluEstimate {
            factor_nnz: self.off_block,
            flops: 0,
        };
        for (b, order) in self.orders.iter().enumerate() {
            let bn = self.form.block_ptr[b + 1] - self.form.block_ptr[b];
            match order {
                Some(o) => {
                    estimate.factor_nnz += 2 * o.lnz - bn as u64;
                    estimate.flops += o.flops;
                }
                None => {
                    estimate.factor_nnz += (bn * bn) as u64;
                    estimate.flops += column_flops(bn);
                }
            }
        }
        estimate
    }

    fn used(&self) -> BlockOrders {
        let mut used = BlockOrders::default();
        for o in self.orders.iter().flatten() {
            match o.method {
                Amf => used.amf += 1,
                _ => used.amd += 1,
            }
        }
        used
    }

    /// The row permutation (before pivoting), the column permutation and the
    /// block boundaries of the ordered form.
    fn permutations(self) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let btf::BtfForm {
            row_perm: mut rows,
            col_perm: mut cols,
            block_ptr,
        } = self.form;
        for (b, order) in self.orders.iter().enumerate() {
            let Some(o) = order else { continue };
            let bs = block_ptr[b];
            let be = bs + o.perm.len();
            let (old_rows, old_cols) = (rows[bs..be].to_vec(), cols[bs..be].to_vec());
            for (i, &lp) in o.perm.iter().enumerate() {
                rows[bs + i] = old_rows[lp];
                cols[bs + i] = old_cols[lp];
            }
        }
        (rows, cols, block_ptr)
    }

    /// The column permutation of the ordered form.
    pub(crate) fn into_col_perm(self) -> Vec<usize> {
        self.permutations().1
    }
}

fn inverse(perm: &[usize]) -> Vec<Ki> {
    let mut pinv = vec![0 as Ki; perm.len()];
    for (k, &r) in perm.iter().enumerate() {
        pinv[r] = k as Ki;
    }
    pinv
}

/// The symmetrized pattern of block `b` of `form`, in the positions of the
/// block.
fn block_pattern<T: Scalar>(
    a: &GeneralCsc<T>,
    form: &btf::BtfForm,
    pinv: &[Ki],
    b: usize,
) -> Result<(CscPattern<i32>, usize), RslabError> {
    let (bs, be) = (form.block_ptr[b], form.block_ptr[b + 1]);
    crate::symbolic::symmetrized(be - bs, |lj| {
        let c = form.col_perm[bs + lj];
        a.row_idx[a.col_ptr[c]..a.col_ptr[c + 1]]
            .iter()
            .filter_map(move |&r| {
                let pre = pinv[r] as usize;
                (bs..be).contains(&pre).then(|| pre - bs)
            })
    })
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct BlockOrders {
    amd: usize,
    amf: usize,
}

impl BlockOrders {
    fn used(&self) -> &'static str {
        match (self.amd, self.amf) {
            (_, 0) => "Amd",
            (0, _) => "Amf",
            _ => "Amd+Amf",
        }
    }
}

/// An order of one block and the factor that it predicts: the column counts
/// of the Cholesky factor of the symmetrized pattern of the block.
pub(super) struct BlockOrder {
    pub(super) method: OrderingMethod,
    perm: Vec<usize>,
    pub(super) lnz: u64,
    pub(super) flops: u64,
    /// The entries of the lower triangle of the pattern, diagonal included:
    /// the `lnz` of an order without fill, the least of any order.
    pub(super) no_fill: u64,
}

impl BlockOrder {
    pub(super) fn of(
        (full, lower): &(CscPattern<i32>, usize),
        method: OrderingMethod,
    ) -> Result<Self, RslabError> {
        let (perm, counts) = crate::symbolic::order_plain(full, method)?;
        Ok(BlockOrder {
            method,
            lnz: counts.iter().sum::<usize>() as u64,
            flops: counts.iter().map(|&count| column_flops(count)).sum(),
            perm,
            no_fill: *lower as u64,
        })
    }

    /// The order with the smaller predicted factor, the earlier of equals.
    // https://github.com/milanofthe/rslab/issues/291
    pub(super) fn least(orders: impl IntoIterator<Item = Self>) -> Option<Self> {
        crate::symbolic::least(orders, |o| o.lnz)
    }
}

fn column_flops(count: usize) -> u64 {
    let c = count.saturating_sub(1) as u64;
    c + c * c
}
