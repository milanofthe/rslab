//! The analysis: the block triangular form and the per-block orderings.

use super::*;
use crate::constants::{
    IDX32_BYTES, KLU_DFS_BYTES_PER_COL, KLU_FACTOR_ARRAYS, KLU_F_RESERVE_DIV, KLU_L_RESERVE,
    KLU_PAR_BLOCK_BYTES, KLU_U_RESERVE, WORD_BYTES,
};
use crate::sparse::csc::CscPattern;
use crate::symbolic::OrderingMethod::{self, Amd, Amf};

impl KluSymbolic {
    /// Heap bytes this analysis holds: the block permutations of its one or
    /// two orders and the stored pattern the refactorization checks against.
    pub fn heap_bytes(&self) -> u64 {
        use crate::memory::vec_bytes;
        vec_bytes(&self.pre_row_perm)
            + vec_bytes(&self.col_perm)
            + vec_bytes(&self.block_ptr)
            + vec_bytes(&self.pat_col_ptr)
            + vec_bytes(&self.pat_row_idx)
            + (self.second.as_ref()).map_or(0, |s| {
                vec_bytes(&s.pre_row_perm) + vec_bytes(&s.col_perm) + vec_bytes(&s.contested)
            })
    }

    /// Analyze the pattern of `a`: BTF, AMD on every block, and AMF next to
    /// it on every block whose AMD order has fill. A block whose AMF order
    /// differs from its AMD order is contested and keeps both; each
    /// factorization from this analysis factors a contested block in both
    /// orders and keeps the one its refactorization reads with fewer memory
    /// accesses, AMD on a tie (see [`factor`](Self::factor)). The values are
    /// read only by the row matching.
    ///
    /// Fails with [`RslabError::StructurallySingular`] when no complete
    /// matching exists (some set of `k` columns has entries in fewer than `k`
    /// rows), such a matrix is singular for *every* value assignment.
    pub fn analyze<T: Scalar>(a: &GeneralCsc<T>, settings: &Settings) -> Result<Self, RslabError> {
        let ordering = KluOrdering::amd(a, settings)?.contest(a)?;
        Ok(Self::from_ordering(a, ordering))
    }

    pub(crate) fn from_ordering<T: Scalar>(a: &GeneralCsc<T>, ordering: KluOrdering) -> Self {
        let n = a.n;
        let predicted = ordering.estimate();
        let (pre_row_perm, col_perm, block_ptr, second) = ordering.permutations();
        let (pat_col_ptr, pat_row_idx) = stored_pattern(a, &pre_row_perm, &col_perm);
        Self {
            n,
            nnz: a.nnz(),
            pre_row_perm,
            col_perm,
            block_ptr,
            pat_col_ptr,
            pat_row_idx,
            predicted,
            second,
            fill: std::sync::OnceLock::new(),
        }
    }

    // https://github.com/milanofthe/rslab/issues/290
    fn symbolic_fill(&self) -> &KluFill {
        self.fill.get_or_init(|| self.symbolic_fill_uncached())
    }

    // The fill of every block under diagonal pivots; on a contested block
    // the fill of both of its orders: the larger of the two bounds what the
    // factor keeps, and both are held at once while the factorization
    // decides between them.
    fn symbolic_fill_uncached(&self) -> KluFill {
        let n = self.n;
        let nblocks = self.block_ptr.len() - 1;
        let mut dfs = FillDfs::new(self.max_block_size());
        let mut second = self.second.as_ref().map(|s| SecondPattern::new(self, s));
        let (mut l_nnz, mut u_nnz, mut f_nnz, mut flops) = (0u64, 0u64, 0u64, 0u64);
        let mut replay = Vec::with_capacity(nblocks);
        let (mut seq, mut seq_second) = (BlockCaps::default(), BlockCaps::default());
        let mut par = (0u64, 0u64);
        let mut cap = [
            KLU_L_RESERVE * self.nnz,
            KLU_U_RESERVE * self.nnz,
            self.nnz / KLU_F_RESERVE_DIV,
        ];
        let mut len = [0usize; KLU_FACTOR_ARRAYS];
        let mut fresh = |fill: &BlockFill, bn: usize, annz: usize| {
            let mut caps = BlockCaps::default();
            caps.fill(bn, annz, fill.got);
            let (v, o) = caps.bytes();
            par = (par.0 + v, par.1 + o);
        };

        for b in 0..nblocks {
            let (bs, be) = (self.block_ptr[b], self.block_ptr[b + 1]);
            let (bn, annz) = (be - bs, self.pat_col_ptr[be] - self.pat_col_ptr[bs]);
            let mut kept = dfs.block(bs, &self.pat_col_ptr[bs..=be], &self.pat_row_idx);
            seq.fill(bn, annz, kept.got);
            fresh(&kept, bn, annz);
            if let Some(s) = second.as_mut().filter(|s| s.second.contested[b]) {
                let (ptr, rows) = s.block(b);
                let other = dfs.block(bs, ptr, rows);
                seq_second.fill(bn, annz, other.got);
                fresh(&other, bn, annz);
                kept = kept.max(&other);
            }
            l_nnz += kept.got[0] as u64;
            u_nnz += kept.got[1] as u64;
            f_nnz += kept.got[2] as u64;
            flops += kept.flops;
            replay.push((kept.work, kept.levels));
            for i in 0..KLU_FACTOR_ARRAYS {
                cap[i] = crate::memory::grown(cap[i], len[i] + kept.got[i]);
                len[i] += kept.got[i];
            }
        }
        let n1 = (n + 1) as u64;
        let (idx, word) = (IDX32_BYTES as u64, WORD_BYTES as u64);
        let (seq_arrays, seq_block) = if nblocks == 1 {
            let moved = |s: &BlockCaps| {
                (
                    (s.l + s.u + s.diag) as u64,
                    (IDX32_BYTES * (s.l + s.u) + WORD_BYTES * (s.colptr[0] + s.colptr[1])) as u64,
                )
            };
            let (m1, m2) = (moved(&seq), moved(&seq_second));
            let moved = (m1.0.max(m2.0), m1.1.max(m2.1));
            let (a1, a2) = (seq.bytes(), seq_second.bytes());
            (
                (moved.0, moved.1 + word * n1),
                (a1.0 + a2.0 - moved.0, a1.1 + a2.1 - moved.1),
            )
        } else {
            let entries = cap.iter().sum::<usize>() as u64;
            let colptrs = (KLU_FACTOR_ARRAYS * WORD_BYTES) as u64;
            let (a1, a2) = (seq.bytes(), seq_second.bytes());
            (
                (entries + n as u64, idx * entries + colptrs * n1),
                (a1.0 + a2.0, a1.1 + a2.1),
            )
        };
        KluFill {
            l_nnz,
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
    /// as its transpose; on a contested block the larger of the predictions
    /// of its two orders. Under diagonal pivoting an upper bound on
    /// [`symbolic_factor_nnz`](Self::symbolic_factor_nnz) (George and Ng),
    /// tight on a structurally symmetric block; without its cost, which is
    /// about that of a numeric factor.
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
    /// under the diagonal-pivoting assumption, on a contested block that of
    /// the order with the larger fill, the memory-backstop metric, mirroring
    /// [`LuSymbolic::symbolic_factor_nnz`](crate::LuSymbolic::symbolic_factor_nnz).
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
    /// the cost of a factorization, and on contested blocks that of both of
    /// their orders. On a contested block the factor is planned with the
    /// order of the larger fill, and the factorization with both orders'
    /// buffers at once, as the factorization holds them while it decides.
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
        let sort_entry = std::mem::size_of::<(Ki, T)>() as u64;
        let scratch = max_bn * (KLU_DFS_BYTES_PER_COL + vb + sort_entry);
        // Next to the blocks' own buffers: the row scaling, the row
        // positions of each order and the final rows, the scatter program,
        // and the supernode layout the blocks hand over one by one.
        let second_pinv = self.second.as_ref().map_or(0, |_| idx * n);
        let base = word * n + word * nnz + word * n + second_pinv + supernode_layout;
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

    /// The orderings a factor used: `Amd`, `Amf`, or `Amd+Amf` where some of
    /// the ordered blocks (those of more than two columns) kept each.
    fn ordering_used(&self, second_kept: usize) -> &'static str {
        let ordered = (self.block_ptr.windows(2))
            .filter(|w| w[1] - w[0] > 2)
            .count();
        match second_kept {
            0 => "Amd",
            k if k == ordered => "Amf",
            _ => "Amd+Amf",
        }
    }

    /// Numeric factorization of `a`, which must share the analyzed pattern.
    /// A contested block (see [`analyze`](Self::analyze)) is factored in
    /// both of its orders, and the factor keeps the order whose `L` and `U`
    /// the refactorization reads with fewer memory accesses, counted with
    /// the access counts of its column and supernode kernels; AMD on a tie,
    /// and AMD where the AMF trial meets a zero pivot. The factor carries
    /// the kept order: its refactorizations and solves, and every copy of
    /// it, use it. Two factorizations of one analysis with different values
    /// may keep different orders.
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
        let (factors, second_kept) = factor_impl(self, a, settings)?;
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
                ordering_used: self.ordering_used(second_kept).to_string(),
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

pub(crate) struct KluOrdering {
    form: btf::BtfForm,
    orders: Vec<Option<BlockOrder>>,
    second: Vec<(usize, BlockOrder)>,
    off_block: u64,
}

impl KluOrdering {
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
        let pinv = crate::ordering::inverse(&form.row_perm);
        let nblocks = form.block_ptr.len() - 1;
        let mut orders = Vec::with_capacity(nblocks);
        let mut off_block = 0u64;
        for b in 0..nblocks {
            let (bs, be) = (form.block_ptr[b], form.block_ptr[b + 1]);
            for &c in &form.col_perm[bs..be] {
                let rows = &a.row_idx[a.col_ptr[c]..a.col_ptr[c + 1]];
                off_block += rows.iter().filter(|&&r| pinv[r] < bs).count() as u64;
            }
            orders.push(match be - bs {
                bn if bn <= 2 => None,
                _ => Some(BlockOrder::of(&block_pattern(a, &form, &pinv, b)?, Amd)?),
            });
        }
        Ok(Self {
            form,
            orders,
            second: Vec::new(),
            off_block,
        })
    }

    /// Order AMF next to AMD on every block whose AMD order has fill, and
    /// keep it as the block's second order where its permutation differs
    /// from the AMD one: those blocks are contested, and each numerical
    /// factorization decides between their two orders. A block whose AMD
    /// order has no fill is not contested, because no order of it factors
    /// with fewer entries than its own pattern under diagonal pivots.
    pub(crate) fn contest<T: Scalar>(mut self, a: &GeneralCsc<T>) -> Result<Self, RslabError> {
        let _s = rsprobe::scope!("second ordering");
        let pinv = crate::ordering::inverse(&self.form.row_perm);
        for (b, order) in self.orders.iter().enumerate() {
            let Some(amd) = order.as_ref().filter(|o| o.has_fill()) else {
                continue;
            };
            let amf = BlockOrder::of(&block_pattern(a, &self.form, &pinv, b)?, Amf)?;
            if amf.perm != amd.perm {
                self.second.push((b, amf));
            }
        }
        rsprobe::add!("contested", self.second.len());
        Ok(self)
    }

    fn score(&self) -> u64 {
        self.orders.iter().flatten().map(|o| o.lnz).sum()
    }

    /// The prediction of the factor: on a contested block the larger of
    /// the predictions of its two orders, a bound for the order that the
    /// factorization keeps.
    pub(crate) fn estimate(&self) -> KluEstimate {
        let mut estimate = KluEstimate {
            factor_nnz: self.off_block,
            flops: 0,
        };
        let mut second = self.second.iter().peekable();
        for (b, order) in self.orders.iter().enumerate() {
            let bn = self.form.block_ptr[b + 1] - self.form.block_ptr[b];
            match order {
                Some(o) => {
                    let s = second.next_if(|(sb, _)| *sb == b).map(|(_, s)| s);
                    let lnz = s.map_or(o.lnz, |s| s.lnz.max(o.lnz));
                    estimate.factor_nnz += 2 * lnz - bn as u64;
                    estimate.flops += s.map_or(o.flops, |s| s.flops.max(o.flops));
                }
                None => {
                    estimate.factor_nnz += (bn * bn) as u64;
                    estimate.flops += column_flops(bn);
                }
            }
        }
        estimate
    }

    /// The row and column permutations of the first order (AMD on every
    /// block) and, where a block is contested, of the second (AMF on the
    /// contested blocks, AMD on the others), and the block boundaries.
    fn permutations(self) -> (Vec<usize>, Vec<usize>, Vec<usize>, Option<SecondOrder>) {
        let form = self.form;
        let place = |rows: &mut [usize], cols: &mut [usize], b: usize, o: &BlockOrder| {
            let bs = form.block_ptr[b];
            for (i, &lp) in o.perm.iter().enumerate() {
                rows[bs + i] = form.row_perm[bs + lp];
                cols[bs + i] = form.col_perm[bs + lp];
            }
        };
        let (mut rows, mut cols) = (form.row_perm.clone(), form.col_perm.clone());
        for (b, order) in self.orders.iter().enumerate() {
            if let Some(o) = order {
                place(&mut rows, &mut cols, b, o);
            }
        }
        let second = (!self.second.is_empty()).then(|| {
            let (mut rows2, mut cols2) = (rows.clone(), cols.clone());
            let mut contested = vec![false; self.orders.len()];
            for (b, o) in &self.second {
                place(&mut rows2, &mut cols2, *b, o);
                contested[*b] = true;
            }
            SecondOrder {
                pre_row_perm: rows2,
                col_perm: cols2,
                contested,
            }
        });
        (rows, cols, form.block_ptr, second)
    }

    pub(crate) fn into_col_perm(self) -> Vec<usize> {
        self.permutations().1
    }
}

/// The pattern of `a` in an order: its columns in the order `col_perm`,
/// their rows as positions of `pre_row_perm`.
pub(super) fn stored_pattern<T: Scalar>(
    a: &GeneralCsc<T>,
    pre_row_perm: &[usize],
    col_perm: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    let pinv_pre = crate::ordering::inverse(pre_row_perm);
    let mut pat_col_ptr = Vec::with_capacity(a.n + 1);
    let mut pat_row_idx = Vec::with_capacity(a.nnz());
    pat_col_ptr.push(0);
    for &c in col_perm {
        for &r in &a.row_idx[a.col_ptr[c]..a.col_ptr[c + 1]] {
            pat_row_idx.push(pinv_pre[r]);
        }
        pat_col_ptr.push(pat_row_idx.len());
    }
    (pat_col_ptr, pat_row_idx)
}

fn block_pattern<T: Scalar>(
    a: &GeneralCsc<T>,
    form: &btf::BtfForm,
    pinv: &[usize],
    b: usize,
) -> Result<(CscPattern<i32>, usize), RslabError> {
    let (bs, be) = (form.block_ptr[b], form.block_ptr[b + 1]);
    crate::symbolic::symmetrized(be - bs, |lj| {
        let c = form.col_perm[bs + lj];
        a.row_idx[a.col_ptr[c]..a.col_ptr[c + 1]]
            .iter()
            .filter_map(move |&r| {
                let pre = pinv[r];
                (bs..be).contains(&pre).then(|| pre - bs)
            })
    })
}

/// The second order of an analysis with contested blocks: AMF on the
/// contested blocks and AMD on the others, with the same blocks.
#[derive(Debug, Clone)]
pub(super) struct SecondOrder {
    pub(super) pre_row_perm: Vec<usize>,
    pub(super) col_perm: Vec<usize>,
    pub(super) contested: Vec<bool>,
}

struct BlockOrder {
    perm: Vec<usize>,
    lnz: u64,
    flops: u64,
    lnz_without_fill: u64,
}

impl BlockOrder {
    fn of(
        (full, lower): &(CscPattern<i32>, usize),
        method: OrderingMethod,
    ) -> Result<Self, RslabError> {
        let (perm, counts) = crate::symbolic::order_plain(full, method)?;
        Ok(BlockOrder {
            lnz: counts.iter().sum::<usize>() as u64,
            flops: counts.iter().map(|&count| column_flops(count)).sum(),
            perm,
            lnz_without_fill: *lower as u64,
        })
    }

    fn has_fill(&self) -> bool {
        self.lnz > self.lnz_without_fill
    }
}

fn column_flops(count: usize) -> u64 {
    let c = count.saturating_sub(1) as u64;
    c + c * c
}

/// The fill of one block in one order under diagonal pivots: the entries of
/// `L`, `U` and the off-block part (`got`), the flops, the replay's work
/// and its number of levels.
#[derive(Debug, Clone, Copy)]
struct BlockFill {
    got: [usize; KLU_FACTOR_ARRAYS],
    flops: u64,
    work: u64,
    levels: usize,
}

impl BlockFill {
    fn max(&self, other: &Self) -> Self {
        BlockFill {
            got: std::array::from_fn(|i| self.got[i].max(other.got[i])),
            flops: self.flops.max(other.flops),
            work: self.work.max(other.work),
            levels: self.levels.max(other.levels),
        }
    }
}

// https://github.com/milanofthe/rslab/issues/290
struct FillDfs {
    stamp: Vec<usize>,
    now: usize,
    node_stack: Vec<usize>,
    cur_stack: Vec<usize>,
    level: Vec<usize>,
    l_colptr: Vec<usize>,
    l_rowidx: Vec<usize>,
    leaves: Vec<usize>,
}

impl FillDfs {
    fn new(max_bn: usize) -> Self {
        FillDfs {
            stamp: vec![0; max_bn],
            now: 0,
            node_stack: vec![0; max_bn],
            cur_stack: vec![0; max_bn],
            level: vec![0; max_bn],
            l_colptr: Vec::new(),
            l_rowidx: Vec::new(),
            leaves: Vec::new(),
        }
    }

    /// The fill of the block that starts at `bs`, its columns `ptr` (into
    /// `rows`) in one of its orders, their rows as positions of that order:
    /// `bs` and above inside the block, below `bs` off-block.
    fn block(&mut self, bs: usize, ptr: &[usize], rows: &[usize]) -> BlockFill {
        let FillDfs {
            stamp,
            now,
            node_stack,
            cur_stack,
            level,
            l_colptr,
            l_rowidx,
            leaves,
        } = self;
        let bn = ptr.len() - 1;
        l_colptr.clear();
        l_colptr.push(0);
        l_rowidx.clear();
        let mut fill = BlockFill {
            got: [0; KLU_FACTOR_ARRAYS],
            flops: 0,
            work: 0,
            levels: 1,
        };
        for j in 0..bn {
            *now += 1;
            let sj = *now;
            let mut lj = 0usize;
            fill.work += crate::constants::COL_WORK;
            leaves.clear();
            for &pre in &rows[ptr[j]..ptr[j + 1]] {
                if pre < bs {
                    fill.got[2] += 1;
                    continue;
                }
                let p = pre - bs;
                if stamp[p] == sj {
                    continue;
                }
                stamp[p] = sj;
                if p >= j {
                    leaves.push(p);
                    continue;
                }
                let mut d = 0usize;
                node_stack[0] = p;
                cur_stack[0] = l_colptr[p];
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
                    let lu = (l_colptr[u + 1] - l_colptr[u]) as u64;
                    fill.got[1] += 1;
                    fill.flops += 2 * lu;
                    fill.work += lu;
                    lj = lj.max(level[u] + 1);
                    if d == 0 {
                        break;
                    }
                    d -= 1;
                }
            }
            for &lv in leaves.iter() {
                if lv != j {
                    l_rowidx.push(lv);
                }
            }
            fill.flops += (l_rowidx.len() - l_colptr[j]) as u64;
            l_colptr.push(l_rowidx.len());
            level[j] = lj;
            fill.levels = fill.levels.max(lj + 1);
        }
        fill.got[0] = l_rowidx.len();
        fill
    }
}

/// The stored pattern (columns and rows in the first order) read in the
/// second order, one contested block at a time.
struct SecondPattern<'a> {
    sym: &'a KluSymbolic,
    second: &'a SecondOrder,
    first_pos: Vec<usize>,
    pinv: Vec<usize>,
    ptr: Vec<usize>,
    rows: Vec<usize>,
}

impl<'a> SecondPattern<'a> {
    fn new(sym: &'a KluSymbolic, second: &'a SecondOrder) -> Self {
        SecondPattern {
            sym,
            second,
            first_pos: crate::ordering::inverse(&sym.col_perm),
            pinv: crate::ordering::inverse(&second.pre_row_perm),
            ptr: Vec::new(),
            rows: Vec::new(),
        }
    }

    fn block(&mut self, b: usize) -> (&[usize], &[usize]) {
        let sym = self.sym;
        let (bs, be) = (sym.block_ptr[b], sym.block_ptr[b + 1]);
        self.ptr.clear();
        self.rows.clear();
        self.ptr.push(0);
        for &c in &self.second.col_perm[bs..be] {
            let k = self.first_pos[c];
            for &pre in &sym.pat_row_idx[sym.pat_col_ptr[k]..sym.pat_col_ptr[k + 1]] {
                self.rows.push(if pre < bs {
                    pre
                } else {
                    self.pinv[sym.pre_row_perm[pre]]
                });
            }
            self.ptr.push(self.rows.len());
        }
        (&self.ptr, &self.rows)
    }
}
