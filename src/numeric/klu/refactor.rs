//! The numeric-only refactorization on a frozen pattern and pivot order.

use super::*;
use crate::constants::PIPE_RUN;
use pulp::{Simd, WithSimd};
use rspool::Dispatch;
use std::sync::atomic::{AtomicU32, Ordering};

pub(super) struct Decide {
    dispatch: Dispatch,
    threads: usize,
    ns_per_work: f64,
}

impl Decide {
    pub(super) fn new(threads: usize, ns_per_work: f64) -> Self {
        Decide {
            dispatch: if threads < 2 {
                Dispatch::never()
            } else {
                rspool::dispatch()
            },
            threads,
            ns_per_work,
        }
    }

    fn width(&self, work: f64, pieces: usize) -> usize {
        self.dispatch.width(work, pieces).min(self.threads).max(1)
    }

    fn level(&self, bp: &BlockPlan, l: usize) -> (usize, f64) {
        let work = bp.level_work[l] as f64 * self.ns_per_work;
        let p = (bp.level_ptr[l + 1] - bp.level_ptr[l]) as usize;
        match self.width(work, p) {
            k if k >= 2 => (
                k,
                work * p.div_ceil(k) as f64 / p as f64 + self.dispatch.cost(k),
            ),
            _ => (1, work),
        }
    }

    fn level_per(&self, bp: &BlockPlan, l: usize, k: usize) -> usize {
        let p = (bp.level_ptr[l + 1] - bp.level_ptr[l]) as usize;
        let work = bp.level_work[l] as f64 * self.ns_per_work;
        p.div_ceil(self.dispatch.ranges(work, p, k).max(1))
    }

    // https://github.com/milanofthe/rslab/issues/290
    pub(super) fn mode(&self, bp: &BlockPlan, bn: usize, way: Way) -> Mode {
        let serial = bp.work as f64 * self.ns_per_work;
        let saves = |m: Mode| match m {
            Mode::Levels => (0..bp.level_work.len())
                .map(|l| match self.level(bp, l) {
                    (k, t) if k >= 2 => bp.level_work[l] as f64 * self.ns_per_work - t,
                    _ => 0.0,
                })
                .sum(),
            Mode::Pipelined(k) => match k.min(bn.div_ceil(PIPE_RUN)) {
                k if k >= 2 => serial - serial / k as f64 - self.dispatch.cost(k),
                _ => 0.0,
            },
            Mode::Serial => 0.0,
        };
        match way {
            Way::Each(m) if saves(m) > 0.0 => m,
            _ => Mode::Serial,
        }
    }

    fn ways(&self, plan: &ReplayPlan, block_ptr: &[usize]) -> Vec<Way> {
        let mut ways = Vec::new();
        if self.threads < 2 {
            return ways;
        }
        let nblocks = block_ptr.len() - 1;
        let pieces = ((plan.total / plan.largest.max(1)) as usize).min(nblocks);
        let side = self.width(plan.total as f64 * self.ns_per_work, pieces);
        if side >= 2 {
            ways.push(Way::Blocks(side));
        }
        let mut each = |m: Mode| {
            let pays = (plan.blocks.iter()).any(|bp| {
                let bn = block_ptr[bp.block + 1] - block_ptr[bp.block];
                self.mode(bp, bn, Way::Each(m)) != Mode::Serial
            });
            if pays {
                ways.push(Way::Each(m));
            }
        };
        each(Mode::Levels);
        let mut k = 2;
        while k < self.threads {
            each(Mode::Pipelined(k));
            k *= 2;
        }
        each(Mode::Pipelined(self.threads));
        ways
    }
}

struct BlockPtrs<T> {
    l_v: PanelPtr<T>,
    u_v: PanelPtr<T>,
    ud: PanelPtr<T>,
    f_v: PanelPtr<T>,
}

impl<T> Clone for BlockPtrs<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for BlockPtrs<T> {}

type Wait<'w> = (&'w [AtomicU32], u32);

fn await_cols((done, epoch): Wait<'_>, lo: usize, hi: usize) {
    let wait_one = |d: &AtomicU32| {
        let mut spins = 0u32;
        while d.load(Ordering::Acquire) != epoch {
            spins += 1;
            if spins & crate::constants::SPIN_YIELD_MASK == 0 {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    };
    wait_one(&done[hi]);
    for d in &done[lo..hi] {
        wait_one(d);
    }
}

struct Replay<'a, T> {
    arch: pulp::Arch,
    a: &'a GeneralCsc<T>,
    rs_inv: &'a [f64],
    scaled: bool,
    col_perm: &'a [usize],
    scatter_target: &'a [Ki],
    l_colptr: &'a [usize],
    l_rowidx: &'a [Ki],
    u_colptr: &'a [usize],
    u_rowidx: &'a [Ki],
    sn_last: &'a [Ki],
    u_dense: &'a [bool],
    l_widest: usize,
}

impl<T: Scalar> Replay<'_, T> {
    // https://github.com/milanofthe/rslab/issues/372
    unsafe fn columns(
        &self,
        cols: impl Iterator<Item = usize>,
        bs: usize,
        bases: (usize, usize, usize),
        p: BlockPtrs<T>,
        x: &mut [T],
        wait: Option<Wait<'_>>,
    ) -> Result<(), RslabError> {
        self.arch.dispatch(Columns {
            replay: self,
            cols,
            bs,
            bases,
            p,
            x,
            wait,
        })
    }

    // https://github.com/milanofthe/rslab/issues/372
    unsafe fn block(
        &self,
        (bs, be): (usize, usize),
        bases: (usize, usize, usize),
        p: BlockPtrs<T>,
        x: &mut [T],
    ) -> Result<(), RslabError> {
        if be - bs == 1 {
            self.column(bs, bs, bases, p, x, None)
        } else {
            self.columns(bs..be, bs, bases, p, x, None)
        }
    }

    #[inline(always)]
    unsafe fn column(
        &self,
        j: usize,
        bs: usize,
        (l_base, u_base, f_base): (usize, usize, usize),
        p: BlockPtrs<T>,
        x: &mut [T],
        wait: Option<Wait<'_>>,
    ) -> Result<(), RslabError> {
        let (a, l_colptr, l_rowidx) = (self.a, self.l_colptr, self.l_rowidx);
        let (x, tmp) = x.split_at_mut(x.len() - self.l_widest);
        let c = self.col_perm[j];
        if self.scaled {
            for k in a.col_ptr[c]..a.col_ptr[c + 1] {
                let r = a.row_idx[k];
                let sv = a.values[k] * T::from_real(self.rs_inv[r]);
                let tv = self.scatter_target[k];
                if tv & KI_FBIT != 0 {
                    *p.f_v.get().add((tv & !KI_FBIT) as usize - f_base) = sv;
                } else {
                    x[tv as usize - bs] = sv;
                }
            }
        } else {
            for k in a.col_ptr[c]..a.col_ptr[c + 1] {
                let sv = a.values[k];
                let tv = self.scatter_target[k];
                if tv & KI_FBIT != 0 {
                    *p.f_v.get().add((tv & !KI_FBIT) as usize - f_base) = sv;
                } else {
                    x[tv as usize - bs] = sv;
                }
            }
        }
        super::supernode::eliminate(
            (&mut *x, &mut *tmp),
            (j, bs, self.u_dense[j]),
            (
                self.u_rowidx,
                self.u_colptr[j]..self.u_colptr[j + 1],
                self.sn_last,
            ),
            (l_colptr, l_rowidx),
            (p.l_v.get(), l_base),
            (p.u_v.get(), u_base),
            |lo: usize, hi: usize| {
                if let Some(wait) = wait {
                    await_cols(wait, lo, hi);
                }
            },
        );
        let d = x[j - bs];
        x[j - bs] = T::zero();
        if d.magnitude() == 0.0 || !d.is_finite() {
            return Err(RslabError::SingularBasis { column: c });
        }
        *p.ud.get().add(j - bs) = d;
        let (lo, hi) = (l_colptr[j], l_colptr[j + 1]);
        for (k, &r) in (lo..hi).zip(&l_rowidx[lo..hi]) {
            let lr = r as usize - bs;
            *p.l_v.get().add(k - l_base) = x[lr] / d;
            x[lr] = T::zero();
        }
        Ok(())
    }
}

struct Columns<'r, 'a, T, I> {
    replay: &'r Replay<'a, T>,
    cols: I,
    bs: usize,
    bases: (usize, usize, usize),
    p: BlockPtrs<T>,
    x: &'r mut [T],
    wait: Option<Wait<'r>>,
}

impl<T: Scalar, I: Iterator<Item = usize>> WithSimd for Columns<'_, '_, T, I> {
    type Output = Result<(), RslabError>;
    #[inline(always)]
    fn with_simd<S: Simd>(self, _: S) -> Self::Output {
        let Columns {
            replay,
            cols,
            bs,
            bases,
            p,
            x,
            wait,
        } = self;
        let mut first = None;
        for j in cols {
            // SAFETY: the caller of `columns` owns the output slots of the
            // columns exclusively, and every `L` column that a column reads
            // is complete or, with `wait`, read only once `wait.0` carries
            // the refactor's number `wait.1` for it. `x` is the caller's
            // scratch, the block's work vector and the supernode kernel's
            // gather (`l_widest` behind it), all-zero on entry and left
            // all-zero.
            if let Err(e) = unsafe { replay.column(j, bs, bases, p, x, wait) } {
                x.fill(T::zero());
                first.get_or_insert(e);
                if wait.is_none() {
                    break;
                }
            }
            if let Some((done, epoch)) = wait {
                done[j].store(epoch, Ordering::Release);
            }
        }
        first.map_or(Ok(()), Err)
    }
}

impl<T: Scalar> KluSolver<T> {
    /// Numeric-only refactorization: replay the stored pattern and pivot
    /// sequence on new values with the **same** sparsity pattern. No symbolic
    /// work, no pivot search, the fast path for frequency sweeps and Newton
    /// steps. Fails with a pattern-mismatch error if `a`'s pattern deviates
    /// from the factored one, and with [`RslabError::SingularBasis`] if a
    /// frozen pivot becomes zero (re-`factor` with pivoting in that case).
    /// After an error the factorization is invalid; a subsequent successful
    /// `refactor` or a fresh `factor` makes it valid again.
    ///
    /// The blocks replay on the workers the caller lends ([`rspool`]) in one
    /// of several ways: sequentially, level by level, pipelined, or blocks
    /// side by side. On a given number of workers, the first refactor runs
    /// sequentially and is timed as a whole. Each following refactor runs one
    /// of the other ways, timed as well, until every way has run once, and
    /// from then on the fastest. A way is left out where its time at the measured
    /// rate and the pool's measured section cost is not below the sequential
    /// time. A refactor on one worker enters no pool.
    pub fn refactor(&mut self, a: &GeneralCsc<T>) -> Result<(), RslabError> {
        let _s = rsprobe::scope!("refactor");
        self.replay(a)
    }

    #[allow(clippy::needless_range_loop)]
    fn replay(&mut self, a: &GeneralCsc<T>) -> Result<(), RslabError> {
        let started = rsprobe::Instant::now();
        let int_flag = self.factors.interrupt.clone();
        let int_flag = int_flag.as_deref();
        let f = &mut self.factors;
        {
            let _s = rsprobe::scope!(DEBUG, "pattern check");
            let same_pattern = a.n == f.n
                && a.values.len() == a.row_idx.len()
                && a.col_ptr == f.input_col_ptr
                && a.row_idx.len() == f.input_rows.len()
                && a.row_idx
                    .iter()
                    .zip(&f.input_rows)
                    .all(|(&r, &expected)| r == expected as usize);
            if !same_pattern {
                a.validate()?;
                if a.n != f.n {
                    return Err(RslabError::DimensionMismatch {
                        expected: f.n,
                        got: a.n,
                    });
                }
                return Err(pattern_mismatch());
            }
        }
        let mut rs_inv = std::mem::take(&mut f.rs_next);
        {
            let _s = rsprobe::scope!(DEBUG, "row scaling");
            row_scale_inv_into(a, f.scaled, &mut rs_inv);
        }

        struct RJob<'s, T> {
            b: usize,
            l_v: &'s mut [T],
            u_v: &'s mut [T],
            ud: &'s mut [T],
            f_v: &'s mut [T],
        }
        let nblocks = f.block_ptr.len() - 1;
        let threads = rspool::threads();
        let at = f.tuned.fastest.next(threads);
        let way = at.checked_sub(1).map_or(Way::Serial, |w| f.tuned.ways[w]);
        let plan = &f.plan;
        let decide = Decide::new(threads, f.tuned.ns_per_work);
        let mut modes = std::mem::take(&mut f.modes);
        if f.tuned.current != Some(way) || modes.len() != plan.blocks.len() {
            modes.clear();
            for bp in &plan.blocks {
                let bn = f.block_ptr[bp.block + 1] - f.block_ptr[bp.block];
                modes.push(decide.mode(bp, bn, way));
            }
            f.tuned.current = Some(way);
        }
        #[cfg(test)]
        if let Some(m) = plan.forced {
            modes.iter_mut().for_each(|x| *x = m);
            f.tuned.current = None;
        }
        let width_blocks = match way {
            Way::Blocks(w) => w,
            _ => 1,
        };
        let serial = plan.total as f64 * decide.ns_per_work;
        let wide = width_blocks > 1 || modes.iter().any(|m| *m != Mode::Serial);
        let _replay = rsprobe::scope!(DEBUG, "replay");
        rsprobe::add!(DEBUG, "work", plan.total);
        rsprobe::add!(
            DEBUG,
            "factor_nnz",
            f.l_val.len() + f.u_val.len() + f.udiag.len()
        );
        let mut scratch = std::mem::take(&mut f.scratch);
        if modes.iter().any(|m| matches!(m, Mode::Pipelined(_))) {
            scratch.next(f.n);
        }
        if wide && scratch.workers.len() < decide.threads {
            scratch
                .workers
                .resize_with(decide.threads, Default::default);
        }
        let mut next_job = {
            let (mut lv, mut uv) = (f.l_val.as_mut_slice(), f.u_val.as_mut_slice());
            let (mut ud, mut fv) = (f.udiag.as_mut_slice(), f.f_val.as_mut_slice());
            let (block_ptr, l_colptr) = (&f.block_ptr, &f.l_colptr);
            let (u_colptr, f_colptr) = (&f.u_colptr, &f.f_colptr);
            move |b: usize| {
                let (bs, be) = (block_ptr[b], block_ptr[b + 1]);
                let (a1, r1) = std::mem::take(&mut lv).split_at_mut(l_colptr[be] - l_colptr[bs]);
                lv = r1;
                let (a2, r2) = std::mem::take(&mut uv).split_at_mut(u_colptr[be] - u_colptr[bs]);
                uv = r2;
                let (a3, r3) = std::mem::take(&mut ud).split_at_mut(be - bs);
                ud = r3;
                let (a4, r4) = std::mem::take(&mut fv).split_at_mut(f_colptr[be] - f_colptr[bs]);
                fv = r4;
                RJob {
                    b,
                    l_v: a1,
                    u_v: a2,
                    ud: a3,
                    f_v: a4,
                }
            }
        };
        let (block_ptr, l_colptr) = (&f.block_ptr, &f.l_colptr);
        let (u_colptr, f_colptr, l_widest) = (&f.u_colptr, &f.f_colptr, f.l_widest);
        let replay = Replay {
            arch: pulp::Arch::new(),
            a,
            rs_inv: &rs_inv,
            scaled: f.scaled,
            col_perm: &f.col_perm,
            scatter_target: &f.scatter_target,
            l_colptr,
            l_rowidx: &f.l_rowidx,
            u_colptr,
            u_rowidx: &f.u_rowidx,
            sn_last: &f.sn_last,
            u_dense: &f.u_dense,
            l_widest,
        };
        let replay = &replay;
        let keep_lowest = |slot: &std::sync::Mutex<Option<RslabError>>, e: RslabError| {
            let mut slot = slot.lock().unwrap_or_else(|e| e.into_inner());
            let lower = match (&e, &*slot) {
                (_, None) => true,
                (RslabError::Interrupted, _) => true,
                (
                    RslabError::SingularBasis { column: c1 },
                    Some(RslabError::SingularBasis { column: c0 }),
                ) => c1 < c0,
                _ => false,
            };
            if lower {
                *slot = Some(e);
            }
        };
        let xs_ref = &scratch.workers;
        let with_work = |k: usize, run: &mut dyn FnMut(&mut Vec<T>)| {
            let free =
                (xs_ref.iter().cycle().skip(k).take(xs_ref.len())).find_map(|m| m.try_lock().ok());
            match free {
                Some(mut w) => run(&mut w),
                None => run(&mut Vec::new()),
            }
        };
        let decide_ref = &decide;
        let replay_levels = |bp: &BlockPlan,
                             bs: usize,
                             bases: (usize, usize, usize),
                             p: BlockPtrs<T>,
                             x: &mut [T]|
         -> Result<(), RslabError> {
            let bn = x.len();
            for l in 0..bp.level_work.len() {
                interrupt_check(int_flag)?;
                let cols = &bp.level_cols[bp.level_ptr[l] as usize..bp.level_ptr[l + 1] as usize];
                let (k, _) = decide_ref.level(bp, l);
                let cols_of = move |q: std::ops::Range<usize>| cols[q].iter().map(|&j| j as usize);
                if k < 2 {
                    // SAFETY: the level's columns, one after the other.
                    unsafe { replay.columns(cols_of(0..cols.len()), bs, bases, p, x, None)? };
                    continue;
                }
                let per = decide_ref.level_per(bp, l, k);
                let failed: std::sync::Mutex<Option<RslabError>> = std::sync::Mutex::new(None);
                rspool::run_width(cols.len().div_ceil(per), k, &|q| {
                    with_work(q, &mut |w: &mut Vec<T>| {
                        if w.len() < bn {
                            w.resize(bn, T::zero());
                        }
                        let n = cols.len();
                        let mine = cols_of((q * per).min(n)..((q + 1) * per).min(n));
                        // SAFETY: the columns of one level write disjoint
                        // slots and read `L` columns of earlier levels.
                        if let Err(e) =
                            unsafe { replay.columns(mine, bs, bases, p, &mut w[..bn], None) }
                        {
                            keep_lowest(&failed, e);
                        }
                    });
                });
                if let Some(e) = failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
                    return Err(e);
                }
            }
            Ok(())
        };
        // https://doi.org/10.1109/TCAD.2012.2217964
        let replay_pipelined = |(bs, be): (usize, usize),
                                bases: (usize, usize, usize),
                                p: BlockPtrs<T>,
                                k: usize|
         -> Result<(), RslabError> {
            use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AOrd};
            let (bn, epoch, done) = (be - bs + l_widest, scratch.epoch, &scratch.done);
            let next = AtomicUsize::new(bs & !(PIPE_RUN - 1));
            let stop = AtomicBool::new(false);
            let failed: std::sync::Mutex<Option<RslabError>> = std::sync::Mutex::new(None);
            let pieces = k.min((be - bs).div_ceil(PIPE_RUN)).max(1);
            rspool::run_width(pieces, pieces, &|q| {
                with_work(q, &mut |w: &mut Vec<T>| {
                    if w.len() < bn {
                        w.resize(bn, T::zero());
                    }
                    let w = &mut w[..bn];
                    while !stop.load(AOrd::Relaxed) {
                        if let Err(e) = interrupt_check(int_flag) {
                            stop.store(true, AOrd::Relaxed);
                            keep_lowest(&failed, e);
                            return;
                        }
                        let j0 = next.fetch_add(PIPE_RUN, AOrd::Relaxed);
                        if j0 >= be {
                            return;
                        }
                        let run = j0.max(bs)..(j0 + PIPE_RUN).min(be);
                        // SAFETY: a pipelined column writes only its own
                        // slots and reads the `L` columns that `done` marks.
                        if let Err(e) =
                            unsafe { replay.columns(run, bs, bases, p, w, Some((done, epoch))) }
                        {
                            keep_lowest(&failed, e);
                        }
                    }
                });
            });
            match failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
                Some(e) => Err(e),
                None => Ok(()),
            }
        };
        let plan_at = |cursor: &mut usize, b: usize| -> Option<usize> {
            while plan.blocks.get(*cursor).is_some_and(|p| p.block < b) {
                *cursor += 1;
            }
            plan.blocks
                .get(*cursor)
                .is_some_and(|p| p.block == b)
                .then_some(*cursor)
        };
        let modes_ref = &modes;
        let replay_block =
            |job: RJob<'_, T>, x: &mut Vec<T>, at: Option<usize>| -> Result<(), RslabError> {
                let b = job.b;
                let (bs, be) = (block_ptr[b], block_ptr[b + 1]);
                let bases = (l_colptr[bs], u_colptr[bs], f_colptr[bs]);
                let ptrs = BlockPtrs {
                    l_v: PanelPtr(job.l_v.as_mut_ptr()),
                    u_v: PanelPtr(job.u_v.as_mut_ptr()),
                    ud: PanelPtr(job.ud.as_mut_ptr()),
                    f_v: PanelPtr(job.f_v.as_mut_ptr()),
                };
                let mode = at.map(|i| (&plan.blocks[i], modes_ref[i]));
                // https://github.com/milanofthe/rslab/issues/290
                if let Some((bp, Mode::Pipelined(k))) = mode {
                    let _s = rsprobe::scope!(DEBUG, "pipelined");
                    rsprobe::add!(DEBUG, "work", bp.work);
                    return replay_pipelined((bs, be), bases, ptrs, k);
                }
                let need = be - bs + l_widest;
                if x.len() < need {
                    x.resize(need, T::zero());
                }
                let x = &mut x[..need];
                if let Some((bp, Mode::Levels)) = mode {
                    let _s = rsprobe::scope!(DEBUG, "levels");
                    rsprobe::add!(DEBUG, "work", bp.work);
                    return replay_levels(bp, bs, bases, ptrs, x);
                }
                let _s = at.map(|_| rsprobe::scope!(DEBUG, "serial block"));
                if let Some(i) = at {
                    rsprobe::add!(DEBUG, "work", plan.blocks[i].work);
                }
                // SAFETY: the block is owned whole by this closure.
                unsafe { replay.block((bs, be), bases, ptrs, x) }
            };
        if width_blocks > 1 {
            let runs = decide.dispatch.ranges(serial, f.n, width_blocks).max(1);
            let target = f.n.div_ceil(runs).max(1);
            let mut pieces: Vec<std::sync::Mutex<Vec<RJob<'_, T>>>> = Vec::new();
            let mut run: Vec<RJob<'_, T>> = Vec::new();
            let mut run_start = 0;
            for b in 0..nblocks {
                interrupt_check(int_flag)?;
                if !run.is_empty() && block_ptr[b + 1] - run_start > target {
                    pieces.push(std::sync::Mutex::new(std::mem::take(&mut run)));
                }
                if run.is_empty() {
                    run_start = block_ptr[b];
                }
                run.push(next_job(b));
            }
            pieces.push(std::sync::Mutex::new(run));
            let failed: std::sync::Mutex<Option<(usize, RslabError)>> = std::sync::Mutex::new(None);
            rspool::run_width(pieces.len(), width_blocks, &|q| {
                let mut jobs = Some(std::mem::take(
                    &mut *pieces[q].lock().unwrap_or_else(|e| e.into_inner()),
                ));
                with_work(q, &mut |x: &mut Vec<T>| {
                    let mut cursor = 0;
                    for job in jobs.take().into_iter().flatten() {
                        let b = job.b;
                        let at = plan_at(&mut cursor, b);
                        let r = interrupt_check(int_flag).and_then(|()| replay_block(job, x, at));
                        if let Err(e) = r {
                            let mut slot = failed.lock().unwrap_or_else(|e| e.into_inner());
                            if slot.as_ref().is_none_or(|(b0, _)| b < *b0) {
                                *slot = Some((b, e));
                            }
                            return;
                        }
                    }
                });
            });
            if let Some((_, e)) = failed.into_inner().unwrap_or_else(|e| e.into_inner()) {
                return Err(e);
            }
        } else {
            let mut cursor = 0;
            for b in 0..nblocks {
                interrupt_check(int_flag)?;
                let at = plan_at(&mut cursor, b);
                replay_block(next_job(b), &mut scratch.serial, at)?;
            }
        }
        let ns = started.elapsed().as_nanos() as u64;
        if let Some(serial) = f.tuned.fastest.record(at, ns) {
            f.tuned.ns_per_work = serial as f64 / plan.total.max(1) as f64;
            f.tuned.ways = Decide::new(threads, f.tuned.ns_per_work).ways(plan, block_ptr);
            f.tuned.fastest.offer(f.tuned.ways.len());
        }
        f.rs_next = std::mem::replace(&mut f.rs_inv, rs_inv);
        f.scratch = scratch;
        f.modes = modes;
        Ok(())
    }
}
