//! Block GMRES for many right-hand sides with delayed CGS2 over the whole panel,
//! as a solve that can be continued to a tighter tolerance in the same Krylov
//! space.

use super::util::*;
use super::*;

use super::settings::{BasisSwitch, BlockBasis};
use crate::constants::{BLOCK_GMRES_INDEX_VECTORS, BLOCK_GMRES_PANELS};
use crate::error::RslabError;
use crate::scalar::Scalar;
use crate::stored::Stored;
use rspool::Disjoint;

struct Column<T: Scalar> {
    v: Stored<T>,
    zb: Stored<T>,
    qr: HessenbergQr<T>,
    raw_column: Vec<T>,
    su: Vec<T>,
    gp: T,
    steps: Option<usize>,
    stepped: usize,
    waits: bool,
    evict: bool,
}

impl<T: Scalar> Column<T> {
    fn new(m: usize) -> Self {
        Column {
            v: Stored::default(),
            zb: Stored::default(),
            qr: HessenbergQr::new(m),
            raw_column: vec![T::zero(); m + 1],
            su: vec![T::zero(); packed_offset(m)],
            gp: T::zero(),
            steps: None,
            stepped: 0,
            waits: false,
            evict: false,
        }
    }

    fn holds(&self) -> bool {
        self.v.capacity() > 0
    }

    fn basis_bytes(&self) -> u64 {
        self.v.bytes() + self.zb.bytes()
    }

    fn growth(&self, n: usize, j: usize, to: usize, per: u64) -> u64 {
        let written = (self.v.len() / n).saturating_sub(1).max(j);
        to.saturating_sub(written) as u64 * per
    }

    fn release(&mut self) {
        self.v = Stored::default();
        self.zb = Stored::default();
        self.steps = None;
    }

    fn estimate(&self, bnorm: f64) -> f64 {
        self.steps
            .map_or(f64::INFINITY, |j| self.qr.estimate(j, bnorm))
    }

    fn open(&mut self, r: &mut [T], beta: f64, basis: BlockBasis) {
        let n = r.len();
        if !self.holds() {
            let m = self.qr.restart();
            self.v = Stored::with_capacity(n * (m + 1), basis.single);
            if basis.flexible {
                self.zb = Stored::with_capacity(n * m, basis.single);
            }
        }
        self.qr.reset(beta);
        let inv = T::from_real(1.0 / beta);
        if inv.is_finite() && inv != T::zero() {
            for ri in r.iter_mut() {
                *ri = *ri * inv;
            }
        } else {
            let scale = T::from_real(beta);
            for ri in r.iter_mut() {
                *ri = *ri / scale;
            }
        }
        self.v.write(0, r);
        self.steps = Some(0);
    }

    fn coefficients(&self, y: &mut [T]) -> usize {
        self.qr.solve(self.steps.unwrap_or(0), y)
    }

    fn lift(&self, jd: usize, y: &mut [T]) {
        for i in 0..jd {
            y[i] = (i..jd).fold(T::zero(), |a, k| a + self.su[packed_offset(k) + i] * y[k]);
        }
    }

    fn dcgs2_rotate(&mut self, k: usize, o: &[T]) -> (f64, f64, T) {
        let unorm = o[2 * k].real().max(0.0).sqrt();
        let inv_u = if unorm > 0.0 { 1.0 / unorm } else { 0.0 };
        let iu = T::from_real(inv_u);
        let su = &mut self.su[packed_offset(k)..packed_offset(k + 1)];
        let mut ss = 0.0;
        for (dst, &oi) in su[..k].iter_mut().zip(&o[..k]) {
            let s = oi * iu;
            *dst = s;
            ss += s.magnitude_sq();
        }
        let nrm = (1.0 - ss).max(0.0).sqrt();
        let inv_nrm = if nrm > 0.0 { 1.0 / nrm } else { 0.0 };
        su[k] = T::from_real(nrm);
        if k > 0 {
            for (rc, &oi) in self.raw_column[..k].iter_mut().zip(&o[..k]) {
                *rc = *rc + oi;
            }
            self.raw_column[k] = T::from_real(unorm * nrm);
            self.qr.rotate(k - 1, &self.raw_column, self.gp);
        }
        let mut sq = T::zero();
        for ((rc, &oki), &si) in self.raw_column[..k]
            .iter_mut()
            .zip(&o[k..2 * k])
            .zip(&su[..k])
        {
            let qi = oki * iu;
            *rc = qi;
            sq = sq + si.conj() * qi;
        }
        let h = ((o[2 * k + 1] * iu) * iu - sq) * T::from_real(inv_nrm);
        self.raw_column[k] = h;
        (inv_u, inv_nrm, h)
    }

    unsafe fn finish_step(&mut self, k: usize, norm: f64, flexible: bool, n: usize) {
        // SAFETY: caller's update wrote layers `k` and `k + 1` of `v` and layer `k` of `z`.
        unsafe {
            self.v.written((k + 2) * n);
            if flexible {
                self.zb.written((k + 1) * n);
            }
        }
        self.raw_column[k + 1] = T::from_real(norm);
        self.gp = self.qr.rhs(k);
        self.qr.rotate(k, &self.raw_column, self.gp);
        self.steps = Some(k + 1);
        self.stepped += 1;
    }

    fn total_bytes(&self) -> u64 {
        use crate::memory::vec_bytes;
        self.basis_bytes() + self.qr.bytes() + vec_bytes(&self.raw_column) + vec_bytes(&self.su)
    }
}

/// Reusable storage for successive, independent single-RHS GMRES solves.
///
/// Each call starts at the supplied guess or zero, even when the operator,
/// right-hand side or preconditioner changes. For an existing Krylov space
/// continued to tighter tolerances, use [`BlockGmres`].
///
/// ```
/// use rslab::{FnOperator, GmresWork, KrylovSettings, NoPreconditioner};
/// let op = FnOperator::new(2, |x: &[f64], y: &mut [f64], _| y.copy_from_slice(x));
/// let mut work = GmresWork::new();
/// let mut x = [0.0; 2];
/// for b in [[1.0, 0.0], [0.0, 2.0]] {
///     let info = work.solve_into(&op, &b, &NoPreconditioner,
///         &KrylovSettings::default(), None, &mut x).unwrap();
///     assert!(info.converged);
///     assert_eq!(x, b);
/// }
/// ```
pub struct GmresWork<T: Scalar> {
    state: Option<State<T>>,
}

impl<T: Scalar> Default for GmresWork<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Scalar> GmresWork<T> {
    /// Empty workspace. Storage is allocated on first use.
    pub fn new() -> Self {
        Self { state: None }
    }

    /// Solve `A x = b` as [`gmres`] does, writing the solution into `out`.
    /// The output also receives the iterate when the iteration budget runs out.
    /// On error it is untouched. The initial guess is independent of `out`.
    ///
    /// The panels, QR factors and basis buffers are reused for the same
    /// dimension, restart length, reduction chunk and basis representation.
    /// A memory limit can release the bases between solves.
    pub fn solve_into<A: LinearOperator<T> + ?Sized, M: Preconditioner<T> + ?Sized>(
        &mut self,
        op: &A,
        b: &[T],
        precond: &M,
        settings: &KrylovSettings,
        x0: Option<&[T]>,
        out: &mut [T],
    ) -> Result<GmresInfo, RslabError> {
        let _s = rsprobe::scope!("gmres");
        let n = op.n();
        check_start(n, b, x0)?;
        if out.len() != n {
            return Err(RslabError::DimensionMismatch {
                expected: n,
                got: out.len(),
            });
        }
        if self.state.as_ref().is_some_and(|s| {
            s.n != n
                || s.m != settings.block_restart::<T>(n, 1)
                || s.chunk != settings.tuning.ortho_chunk.max(1)
                || s.basis != settings.basis()
        }) {
            self.state = None;
        }
        let state = self.state.get_or_insert_with(|| State::new(n, 1, settings));
        state.begin(b, x0, settings);
        let system = System {
            op,
            b,
            precond,
            probe: None,
        };
        let stop = state.run(&system, settings.tol, None, None)?;
        rsprobe::add!("iterations", state.iters);
        out.copy_from_slice(&state.out);
        Ok(GmresInfo {
            iters: state.iters,
            final_res: state.res[0].unwrap_or(f64::INFINITY),
            converged: stop == StopReason::Converged,
            stop,
        })
    }
}

/// Outcome of [`GmresWork::solve_into`]. The caller owns the solution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GmresInfo {
    /// Number of GMRES iterations in this solve.
    pub iters: usize,
    /// Whether the final relative residual met the requested tolerance.
    pub converged: bool,
    /// True relative residual `||b - A x|| / ||b||`, zero for a zero right-hand side.
    pub final_res: f64,
    /// Reason for termination.
    pub stop: StopReason,
}

/// A right-preconditioned block GMRES solve of `A X = B` that can be continued:
/// [`solve`](Self::solve) runs every right-hand side to a tolerance and hands out
/// the solutions, a later call with a tighter tolerance carries on in the same
/// Krylov space instead of restarting from the solution handed out. A ladder of
/// tolerances (solve, inspect, tighten) then costs about what one solve to the
/// last tolerance costs; a fresh GMRES per rung rebuilds most of the space (a
/// 79 k unknown MoM system: 26 iterations for the rung from `1e-6` to `1e-8`
/// restarted, 8 continued).
///
/// Each right-hand side keeps its own basis, Hessenberg matrix and Givens
/// rotations, so a column converges as the single-RHS [`gmres`] does; the
/// columns share the batched operator and preconditioner applies of every step.
///
/// **Flexible:** like [`gmres`], every column keeps its preconditioned basis
/// `Z = M^-1 V` next to `V` and forms its solution as `x0 + Z y` from the vectors
/// the Arnoldi relation `A Z = V H` holds, so the least-squares residual is the
/// true one up to rounding of `A` alone, and the preconditioner may change from
/// step to step. Applying `M^-1` once more to `V y` instead breaks that
/// relation by the preconditioner's own rounding: a static-pivoted near-field LU
/// of a 79 k unknown MoM system (backward error 2e-3) left the true residuals at
/// 1e-5 to 2e-5 where the least squares said 1e-6, and every column restarted.
/// The price is the second basis in memory; a preconditioner that is one fixed
/// operator can do without it ([`KrylovSettings::flexible`] `false`).
///
/// **Room:** within [`KrylovSettings::room_bytes`] and the memory a probe reports
/// ([`within`](Self::within)) the columns run in waves: where the bases would
/// outgrow it, those with the worst estimates close their cycles and wait until
/// the others finished, every column at the restart. With a fixed preconditioner
/// ([`KrylovSettings::downgrade`]) the bases are lowered first: `Z` dropped, then
/// `V` rounded to single precision where the tolerance allows it, the open cycles
/// carried on.
///
/// A column whose least-squares residual reaches the tolerance pauses: it leaves
/// the batched applies and keeps its cycle open. Once no column can step, the
/// paused columns' solutions are formed and their true residuals `||b - A x||`
/// checked in one batched operator apply: a column above the tolerance closes
/// its cycle and restarts from its true residual, as does a column whose cycle
/// reached the restart.
pub struct BlockGmres<'a, T: Scalar, A: ?Sized, M: ?Sized> {
    system: System<'a, T, A, M>,
    state: State<T>,
}

struct System<'a, T: Scalar, A: ?Sized, M: ?Sized> {
    op: &'a A,
    precond: &'a M,
    b: &'a [T],
    probe: Option<&'a (dyn Fn() -> Option<u64> + Sync)>,
}

struct State<T: Scalar> {
    n: usize,
    s: usize,
    m: usize,
    max_iter: usize,
    chunk: usize,
    bnorm: Vec<f64>,
    x: Vec<T>,
    out: Vec<T>,
    res: Vec<Option<f64>>,
    cols: Vec<Column<T>>,
    iters: usize,
    deepest: usize,
    panel: Vec<T>,
    z: Vec<T>,
    w: Vec<T>,
    proj: Vec<T>,
    proj_scratch: Vec<T>,
    off: Vec<usize>,
    delayed: Vec<Delayed<T>>,
    norms: Vec<f64>,
    norm_scratch: Vec<f64>,
    y: Vec<T>,
    jd: Vec<usize>,
    act: Vec<(usize, usize)>,
    chk: Vec<usize>,
    closing: Vec<usize>,
    est: Vec<Option<f64>>,
    basis: BlockBasis,
    downgrade: bool,
    lowered: Vec<BasisSwitch>,
    layer: u64,
    room: Option<u64>,
    closed: usize,
    side: u64,
}

impl<'a, T, A, M> BlockGmres<'a, T, A, M>
where
    T: Scalar,
    A: LinearOperator<T> + ?Sized,
    M: Preconditioner<T> + ?Sized,
{
    /// A solve of the `s` right-hand sides `b` (column-major `n x s`) from `x0`
    /// (column-major `n x s`, default zero), nothing computed yet. The restart,
    /// the iteration budget of every [`solve`](Self::solve) call and the
    /// reduction chunk come from `settings`; its `tol` is not read (each call
    /// names its own).
    pub fn new(
        op: &'a A,
        b: &'a [T],
        s: usize,
        precond: &'a M,
        settings: &KrylovSettings,
        x0: Option<&[T]>,
    ) -> Result<Self, RslabError> {
        let n = op.n();
        if s == 0 {
            return Err(RslabError::DimensionMismatch {
                expected: 0,
                got: b.len(),
            });
        }
        check_start(n * s, b, x0)?;
        let mut state = State::new(n, s, settings);
        state.begin(b, x0, settings);
        Ok(Self {
            system: System {
                op,
                b,
                precond,
                probe: None,
            },
            state,
        })
    }

    /// This solve within the memory `probe` says the process may still take
    /// (bytes, `None`: not known), asked before every step and after it: the
    /// bases grow only into it, less the most a step took beside them (what the
    /// operator and the preconditioner kept, as measured), as within
    /// [`KrylovSettings::room_bytes`]. Before the first [`solve`](Self::solve).
    pub fn within(mut self, probe: &'a (dyn Fn() -> Option<u64> + Sync)) -> Self {
        self.system.probe = Some(probe);
        self
    }

    /// Heap bytes the solve holds now: every column's basis as far as it is
    /// written in the precision it is stored in (the restart's reservation is
    /// address space only), the
    /// Hessenberg matrices, the panels and the reduction scratch.
    /// [`KrylovSettings::block_bytes`] predicts it for a given depth.
    pub fn resident_bytes(&self) -> u64 {
        self.state.resident_bytes()
    }

    /// The operator the solve runs on, for the caller's own products between
    /// [`solve`](Self::solve) calls (a diagnosis of an unconverged rung).
    pub fn operator(&self) -> &'a A {
        self.system.op
    }

    /// Block iterations over all [`solve`](Self::solve) calls so far.
    pub fn iterations(&self) -> usize {
        self.state.iters
    }

    /// The deepest basis a column has held so far, in vectors of length `n`
    /// (the open cycle's steps plus its starting vector): with
    /// [`KrylovSettings::block_bytes`] what the solve's memory came to.
    pub fn deepest(&self) -> usize {
        self.state.deepest
    }

    /// Run every right-hand side to the relative residual `tol` (or the
    /// iteration budget, or a cancel from `mon`) and hand out the solutions. A
    /// further call continues: columns whose cycle is open carry on in their
    /// Krylov space, so a tighter `tol` costs only the steps past the last one.
    ///
    /// **Budget:** every column takes at most `max_iter` steps a call.
    ///
    /// **Monitor:** after every check of true residuals (the start, every
    /// restart, a cycle closed for room, the hand-out) `mon` receives the
    /// [`BlockProgress`] and returns whether to go on; `false` ends the call
    /// with `StopReason::Stalled` and the solutions so far.
    pub fn solve(
        &mut self,
        tol: f64,
        mon: Option<&mut dyn FnMut(&BlockProgress<'_>) -> bool>,
    ) -> Result<BlockKrylovResult<T>, RslabError> {
        self.solve_watched(tol, mon, None)
    }

    /// [`solve`](Self::solve) with a step monitor as well: after every block
    /// step `step` receives the [`StepProgress`] (the open cycles' estimates,
    /// no true residual formed) and returns whether to go on; `false` ends the
    /// call as `mon` does (`StopReason::Stalled`, the solutions formed). A
    /// further call continues the open cycles; a caller that changes the
    /// preconditioner in between [`restart`](Self::restart)s first.
    pub fn solve_watched(
        &mut self,
        tol: f64,
        mon: Option<&mut dyn FnMut(&BlockProgress<'_>) -> bool>,
        step: Option<&mut dyn FnMut(&StepProgress<'_>) -> bool>,
    ) -> Result<BlockKrylovResult<T>, RslabError> {
        let state = &mut self.state;
        let start = state.iters;
        let stop = state.run(&self.system, tol, mon, step)?;
        Ok(BlockKrylovResult {
            x: state.out.clone(),
            iters: state.iters - start,
            converged: stop == StopReason::Converged,
            final_res: state
                .res
                .iter()
                .map(|r| r.unwrap_or(f64::INFINITY))
                .collect(),
            stop,
            closed: state.closed,
            basis: state.basis,
            lowered: state.lowered.clone(),
        })
    }

    /// The representation of the bases now.
    pub fn basis(&self) -> BlockBasis {
        self.state.basis
    }

    /// Close every open cycle on the solution handed out by the last call: the next call
    /// starts a new one from its true residual, the Krylov space so far released. A caller
    /// that changes the preconditioner between calls restarts so: a cycle is formed under one
    /// preconditioner (`x0 + M^-1 (V y)` needs it, and the flexible bases built on the one it
    /// dropped carried no gain on the measured systems).
    pub fn restart(&mut self) {
        for c in 0..self.state.s {
            if self.state.cols[c].steps.is_some() && self.state.res[c].is_some() {
                self.state.close(c);
                self.state.res[c] = None;
            }
        }
    }
}

impl<T: Scalar> State<T> {
    fn new(n: usize, s: usize, settings: &KrylovSettings) -> Self {
        let m = settings.block_restart::<T>(n, s);
        let chunk = settings.tuning.ortho_chunk.max(1);
        Self {
            n,
            s,
            m,
            max_iter: settings.max_iter,
            chunk,
            bnorm: vec![0.0; s],
            out: vec![T::zero(); n * s],
            x: vec![T::zero(); n * s],
            res: vec![None; s],
            cols: (0..s).map(|_| Column::new(m)).collect(),
            basis: settings.basis(),
            downgrade: settings.downgrade,
            lowered: Vec::new(),
            est: Vec::new(),
            layer: settings.basis().layer_bytes::<T>(n),
            room: None,
            closed: 0,
            side: 0,
            iters: 0,
            deepest: 0,
            panel: vec![T::zero(); n * s],
            z: vec![T::zero(); n * s],
            w: vec![T::zero(); n * s],
            proj: vec![T::zero(); 2 * s * (m + 1)],
            proj_scratch: vec![T::zero(); n.div_ceil(chunk) * 2 * s * (m + 1)],
            off: vec![0; s + 1],
            delayed: Vec::with_capacity(s),
            norms: vec![0.0; s],
            norm_scratch: vec![0.0; n.div_ceil(chunk) * s],
            y: vec![T::zero(); s * m],
            jd: vec![0; s],
            act: Vec::with_capacity(s),
            chk: Vec::with_capacity(s),
            closing: Vec::with_capacity(s),
        }
    }

    fn begin(&mut self, b: &[T], x0: Option<&[T]>, settings: &KrylovSettings) {
        self.iters = 0;
        self.deepest = 0;
        self.closed = 0;
        self.side = 0;
        self.max_iter = settings.max_iter;
        self.downgrade = settings.downgrade;
        self.lowered.clear();
        self.delayed.clear();
        if let Some(x) = x0 {
            self.x.copy_from_slice(x);
        } else {
            self.x.fill(T::zero());
        }
        let n = self.n;
        for (c, col) in self.cols.iter_mut().enumerate() {
            col.steps = None;
            col.waits = false;
            col.evict = false;
            if settings.room_bytes.is_some() {
                col.release();
            }
            let range = c * n..(c + 1) * n;
            let norm = norm2(&b[range.clone()]);
            self.bnorm[c] = norm;
            self.res[c] = if norm == 0.0 {
                self.x[range].fill(T::zero());
                Some(0.0)
            } else {
                None
            };
        }
        self.out.copy_from_slice(&self.x);
        self.room = settings
            .room_bytes
            .map(|r| r.saturating_sub(self.resident_bytes()));
    }

    fn resident_bytes(&self) -> u64 {
        use crate::memory::vec_bytes;
        let cols: u64 = self.cols.iter().map(Column::total_bytes).sum();
        let scalars: u64 = [
            &self.x,
            &self.out,
            &self.panel,
            &self.z,
            &self.w,
            &self.proj,
            &self.proj_scratch,
            &self.y,
        ]
        .into_iter()
        .map(vec_bytes)
        .sum();
        let reals: u64 = [&self.bnorm, &self.norms, &self.norm_scratch]
            .into_iter()
            .map(vec_bytes)
            .sum();
        let idx: u64 = [&self.jd, &self.off, &self.chk, &self.closing]
            .into_iter()
            .map(vec_bytes)
            .sum();
        cols + scalars
            + reals
            + idx
            + vec_bytes(&self.res)
            + vec_bytes(&self.delayed)
            + vec_bytes(&self.act)
    }

    fn run<A: LinearOperator<T> + ?Sized, M: Preconditioner<T> + ?Sized>(
        &mut self,
        sys: &System<'_, T, A, M>,
        tol: f64,
        mut mon: Option<&mut dyn FnMut(&BlockProgress<'_>) -> bool>,
        mut step: Option<&mut dyn FnMut(&StepProgress<'_>) -> bool>,
    ) -> Result<StopReason, RslabError> {
        let _s = rsprobe::scope!("block_gmres");
        let start = self.iters;
        let mut stalled = false;
        for c in 0..self.s {
            self.cols[c].stepped = 0;
            if self.bnorm[c] == 0.0 || self.max_iter == 0 {
                continue;
            }
            if self.res[c].is_some_and(|r| r > tol || !r.is_finite()) {
                match self.cols[c].steps {
                    None if !self.cols[c].waits => self.res[c] = None,
                    Some(j)
                        if j >= self.m || {
                            let est = self.cols[c].estimate(self.bnorm[c]);
                            est <= tol || !est.is_finite()
                        } =>
                    {
                        self.close(c);
                        self.res[c] = None;
                    }
                    _ => {}
                }
            }
        }
        loop {
            self.select_active(tol);
            if self.act.is_empty() {
                self.admit();
            }
            self.evict(tol, sys.probe.and_then(|p| p()));
            let stepping = !self.act.is_empty();
            let checked = self.check(sys, !stepping)?;
            if checked {
                if let Some(mo) = mon.as_mut() {
                    let worst = self.worst_residual(|c| {
                        self.res[c].unwrap_or_else(|| self.cols[c].estimate(self.bnorm[c]))
                    });
                    self.closing.clear();
                    let cols = &self.cols;
                    self.closing
                        .extend(self.chk.iter().filter(|&&c| cols[c].evict));
                    let progress = BlockProgress {
                        iterations: self.iters - start,
                        worst,
                        active: self.act.len(),
                        waiting: self.cols.iter().filter(|c| c.waits).count(),
                        checked: &self.chk,
                        closing: &self.closing,
                        residuals: &self.res,
                        resident: self.resident_bytes(),
                        basis: self.basis,
                        lowered: &self.lowered,
                    };
                    if !mo(&progress) {
                        stalled = true;
                        break;
                    }
                }
                self.restart_above(tol);
                continue;
            }
            if !stepping {
                break;
            }
            let before = sys.probe.and_then(|p| p());
            let held = self.basis_bytes();
            self.step(sys)?;
            rsprobe::progress!(DEBUG, self.iters - start, self.max_iter; "active {}", self.act.len());
            if let (Some(b), Some(a)) = (before, sys.probe.and_then(|p| p())) {
                let grown = self.basis_bytes() - held;
                self.side = self.side.max(b.saturating_sub(a).saturating_sub(grown));
            }
            if let Some(st) = step.as_mut() {
                self.est.clear();
                for c in 0..self.s {
                    let col = &self.cols[c];
                    self.est.push(match (col.steps, self.res[c]) {
                        (Some(_), None) => Some(col.estimate(self.bnorm[c])),
                        (_, r) => r,
                    });
                }
                let worst = self.worst_residual(|c| self.est[c].unwrap_or(f64::INFINITY));
                let progress = StepProgress {
                    iterations: self.iters - start,
                    worst,
                    active: self.act.len(),
                    estimates: &self.est,
                    basis: self.basis,
                };
                if !st(&progress) {
                    stalled = true;
                    break;
                }
            }
        }
        self.check(sys, true)?;
        rsprobe::add!("iterations", self.iters - start);
        Ok(
            if self.res.iter().all(|r| r.unwrap_or(f64::INFINITY) <= tol) {
                StopReason::Converged
            } else if stalled {
                StopReason::Stalled
            } else {
                StopReason::MaxIter
            },
        )
    }

    fn worst_residual(&self, value: impl Fn(usize) -> f64) -> f64 {
        (0..self.s)
            .filter(|&c| !self.cols[c].waits)
            .map(value)
            .fold(
                0.0_f64,
                |a, r| if r.is_nan() { f64::INFINITY } else { a.max(r) },
            )
    }

    fn select_active(&mut self, tol: f64) {
        self.act.clear();
        for c in 0..self.s {
            let col = &self.cols[c];
            if let Some(j) = col.steps {
                if j < self.m && col.stepped < self.max_iter && col.estimate(self.bnorm[c]) > tol {
                    self.act.push((c, j));
                }
            }
        }
    }

    fn admit(&mut self) {
        let m = self.m;
        if (0..self.s).any(|c| self.cols[c].steps == Some(m) && self.res[c].is_none()) {
            return;
        }
        for c in 0..self.s {
            if self.cols[c].waits {
                self.cols[c].waits = false;
                self.res[c] = None;
            }
        }
    }

    fn free(&self, live: Option<u64>) -> Option<u64> {
        let room = self.room.map(|r| r.saturating_sub(self.basis_bytes()));
        let live = live.map(|r| r.saturating_sub(self.side));
        match (room, live) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    fn basis_bytes(&self) -> u64 {
        self.cols.iter().map(Column::basis_bytes).sum()
    }

    fn step_growth(&self) -> u64 {
        self.act
            .iter()
            .map(|&(c, j)| self.cols[c].growth(self.n, j, j + 1, self.layer))
            .sum()
    }

    // https://github.com/milanofthe/rslab/issues/287
    fn evict(&mut self, tol: f64, live: Option<u64>) {
        let Some(mut free) = self.free(live) else {
            return;
        };
        while free < self.step_growth() {
            let Some(to) = self.basis.lower::<T>(tol).filter(|_| self.downgrade) else {
                break;
            };
            let held = self.basis_bytes();
            self.lower(to);
            free += held - self.basis_bytes();
        }
        if free >= self.step_growth() {
            return;
        }
        let (n, m, layer) = (self.n, self.m, self.layer);
        let mut freed = 0;
        let stepping =
            |act: &[(usize, usize)], c: usize| act.binary_search_by_key(&c, |a| a.0).is_ok();
        for c in 0..self.s {
            if !self.cols[c].holds() || stepping(&self.act, c) {
                continue;
            }
            freed += self.cols[c].basis_bytes();
            if self.res[c].is_some() {
                self.close(c);
            } else {
                self.cols[c].evict = true;
            }
        }
        let est = |i: usize| {
            let c = self.act[i].0;
            self.cols[c].estimate(self.bnorm[c])
        };
        let mut order: Vec<usize> = (0..self.act.len()).collect();
        order.sort_by(|&a, &b| est(b).total_cmp(&est(a)).then(a.cmp(&b)));
        let mut need: u64 = self
            .act
            .iter()
            .map(|&(c, j)| self.cols[c].growth(n, j, m, layer))
            .sum();
        let mut out = vec![false; self.act.len()];
        let mut kept = self.act.len();
        for i in order {
            if free + freed >= need {
                break;
            }
            let (c, j) = self.act[i];
            if kept == 1 && (j == 0 || free + freed >= self.cols[c].growth(n, j, j + 1, layer)) {
                break;
            }
            out[i] = true;
            kept -= 1;
            freed += self.cols[c].basis_bytes();
            need -= self.cols[c].growth(n, j, m, layer);
            self.closed += 1;
            if self.res[c].is_some() {
                self.close(c);
                self.cols[c].waits = true;
            } else {
                self.cols[c].evict = true;
            }
        }
        let mut i = 0;
        self.act.retain(|_| {
            i += 1;
            !out[i - 1]
        });
    }

    fn lower(&mut self, to: BlockBasis) {
        for col in &mut self.cols {
            if !to.flexible {
                col.zb = Stored::default();
            }
            if to.single {
                col.v.round_to_single();
                col.zb.round_to_single();
            }
        }
        self.basis = to;
        self.layer = to.layer_bytes::<T>(self.n);
        self.lowered.push(BasisSwitch {
            iteration: self.iters,
            basis: to,
        });
    }

    fn close(&mut self, c: usize) {
        let (cb, n) = (c * self.n, self.n);
        self.x[cb..cb + n].copy_from_slice(&self.out[cb..cb + n]);
        self.cols[c].release();
    }

    fn check<A: LinearOperator<T> + ?Sized, M: Preconditioner<T> + ?Sized>(
        &mut self,
        sys: &System<'_, T, A, M>,
        all: bool,
    ) -> Result<bool, RslabError> {
        let m = self.m;
        self.chk.clear();
        for c in 0..self.s {
            let col = &self.cols[c];
            if self.res[c].is_none()
                && (all || col.evict || col.steps == Some(m) || col.steps.is_none())
            {
                self.chk.push(c);
            }
        }
        let k = self.chk.len();
        if k == 0 {
            return Ok(false);
        }
        if self.iters == 0 && self.x.iter().all(|&x| x == T::zero()) {
            self.w[..k * self.n].fill(T::zero());
        } else {
            self.check_product(sys)?;
        }
        self.check_residuals(sys.b);
        Ok(true)
    }

    fn check_product<A: LinearOperator<T> + ?Sized, M: Preconditioner<T> + ?Sized>(
        &mut self,
        sys: &System<'_, T, A, M>,
    ) -> Result<(), RslabError> {
        let (n, m, k, chunk, flexible) = (
            self.n,
            self.m,
            self.chk.len(),
            self.chunk,
            self.basis.flexible,
        );
        self.delayed.clear();
        for a in 0..k {
            let col = &mut self.cols[self.chk[a]];
            let y = &mut self.y[a * m..(a + 1) * m];
            let jd = col.coefficients(y);
            self.jd[a] = jd;
            let basis = if flexible {
                col.zb.rows(jd * n)
            } else {
                col.lift(jd, y);
                col.v.rows(jd * n)
            };
            self.delayed.push(Delayed::new(jd, basis, None));
        }
        let (delayed, chk, y, x) = (&self.delayed, &self.chk, &self.y, &self.x);
        let depth: usize = delayed.iter().map(|d| d.k + 1).sum();
        let combine = |a: usize, r0: usize, dst: &mut [T]| {
            // SAFETY: layers `0..delayed[a].k` are written and read-only.
            unsafe {
                simd::panel_axpy_chunk(
                    delayed[a].v,
                    (delayed[a].k, n, r0),
                    &y[a * m..a * m + delayed[a].k],
                    false,
                    dst,
                );
            }
        };
        if flexible {
            write_out_panel(
                chk,
                x,
                &mut self.out,
                &mut self.panel,
                (n, chunk, n * depth),
                |a, r0, _, o| combine(a, r0, o),
            );
        } else {
            let pp = Disjoint::new(&mut self.panel);
            column_chunks::<T>(k, n, chunk, n * depth, |a, r0, r1| {
                // SAFETY: piece `(a, chunk)` owns rows `r0..r1` of `panel[:,a]`.
                let p = unsafe { pp.range(a * n + r0..a * n + r1) };
                p.fill(T::zero());
                combine(a, r0, p);
            });
            sys.precond
                .apply_block(&self.panel[..k * n], &mut self.z[..k * n], k, n)?;
            let z = &self.z;
            write_out_panel(
                chk,
                x,
                &mut self.out,
                &mut self.panel,
                (n, chunk, n * 2),
                |a, r0, r1, o| {
                    for (oi, &zi) in o.iter_mut().zip(&z[a * n + r0..a * n + r1]) {
                        *oi = *oi + zi;
                    }
                },
            );
        }
        sys.op
            .apply_block(&self.panel[..k * n], &mut self.w[..k * n], k);
        rsprobe::add!("matvecs", k);
        Ok(())
    }

    fn check_residuals(&mut self, b: &[T]) {
        let (n, k, chunk) = (self.n, self.chk.len(), self.chunk);
        let chk = &self.chk;
        let nchunks = n.div_ceil(chunk);
        let wp = Disjoint::new(&mut self.w);
        let sp = Disjoint::new(&mut self.norm_scratch[..k * nchunks]);
        column_chunks::<T>(k, n, chunk, 2 * k * n, |a, r0, r1| {
            let cb = chk[a] * n;
            // SAFETY: piece (a, chunk) alone holds these rows of column `a` and its sum.
            let wa = unsafe { wp.range(a * n + r0..a * n + r1) };
            let mut rn = 0.0;
            for (wi, &bi) in wa.iter_mut().zip(&b[cb + r0..cb + r1]) {
                *wi = bi - *wi;
                rn += wi.magnitude_sq();
            }
            let c = a * nchunks + r0 / chunk;
            unsafe { sp.range(c..c + 1)[0] = rn };
        });
        for (a, &c) in self.chk.iter().enumerate() {
            let rn: f64 = self.norm_scratch[a * nchunks..(a + 1) * nchunks]
                .iter()
                .sum();
            self.res[c] = Some(rn.sqrt() / self.bnorm[c]);
        }
    }

    fn restart_above(&mut self, tol: f64) {
        let n = self.n;
        for a in 0..self.chk.len() {
            let c = self.chk[a];
            let r = self.res[c].unwrap_or(f64::INFINITY);
            let done = r <= tol || self.bnorm[c] == 0.0 || self.cols[c].stepped >= self.max_iter;
            if self.cols[c].evict {
                self.cols[c].evict = false;
                self.close(c);
                self.cols[c].waits = !done;
                continue;
            }
            if done {
                continue;
            }
            let cb = c * n;
            self.x[cb..cb + n].copy_from_slice(&self.out[cb..cb + n]);
            let beta = r * self.bnorm[c];
            if beta > 0.0 {
                self.cols[c].open(&mut self.w[a * n..(a + 1) * n], beta, self.basis);
                self.deepest = self.deepest.max(1);
            }
        }
    }

    #[allow(clippy::needless_range_loop)]
    fn step<A: LinearOperator<T> + ?Sized, M: Preconditioner<T> + ?Sized>(
        &mut self,
        sys: &System<'_, T, A, M>,
    ) -> Result<(), RslabError> {
        let (n, sa, chunk) = (self.n, self.act.len(), self.chunk);
        {
            let (cols, act) = (&self.cols, &self.act);
            let pp = Disjoint::new(&mut self.panel[..sa * n]);
            column_chunks::<T>(sa, n, chunk, sa * n, |a, r0, r1| {
                let (c, j) = act[a];
                // SAFETY: piece (a, chunk) alone writes these rows of column `a`.
                cols[c]
                    .v
                    .read(j * n + r0, unsafe { pp.range(a * n + r0..a * n + r1) });
            });
        }
        for a in 0..sa {
            self.off[a + 1] = self.off[a] + 2 * self.act[a].1 + 2;
        }
        sys.precond
            .apply_block(&self.panel[..sa * n], &mut self.z[..sa * n], sa, n)?;
        sys.op
            .apply_block(&self.z[..sa * n], &mut self.w[..sa * n], sa);
        rsprobe::add!("matvecs", sa);
        let Self {
            cols,
            act,
            off,
            panel,
            z,
            w,
            proj,
            proj_scratch,
            delayed,
            norms,
            norm_scratch,
            basis,
            ..
        } = self;
        let off = &off[..=sa];
        let (panel, z, w) = (&mut panel[..sa * n], &mut z[..sa * n], &mut w[..sa * n]);
        delayed.clear();
        for &(c, k) in act.iter() {
            let col = &mut cols[c];
            let zr = basis.flexible.then(|| col.zb.rows((k + 1) * n));
            delayed.push(Delayed::new(k, col.v.rows((k + 2) * n), zr));
        }
        // SAFETY: layers `0..k` of each active column's `v` are written and read-only.
        {
            let (cols, act) = (&*cols, &*act);
            let layers = |a: usize| &cols[act[a].0].v;
            unsafe {
                delayed_project(
                    delayed,
                    &layers,
                    off,
                    panel,
                    w,
                    n,
                    chunk,
                    proj,
                    proj_scratch,
                )
            };
        }
        for (a, &(c, k)) in act.iter().enumerate() {
            let (inv_u, inv_nrm, h) = cols[c].dcgs2_rotate(k, &proj[off[a]..off[a + 1]]);
            let d = &mut delayed[a];
            (d.inv_u, d.inv_nrm, d.h) = (inv_u, inv_nrm, h);
        }
        // SAFETY: every column's rows reach its layers `k + 1` of `v` and `k` of `z`, and
        // the columns of a step are distinct.
        unsafe {
            delayed_update(
                delayed,
                off,
                proj,
                (panel, z, w),
                n,
                chunk,
                norms,
                norm_scratch,
            );
        }
        for (a, &(c, k)) in self.act.iter().enumerate() {
            // SAFETY: `delayed_update` wrote layers `k` and `k + 1` of `v` and layer `k` of `z`.
            unsafe { self.cols[c].finish_step(k, self.norms[a], self.basis.flexible, n) };
            self.res[c] = None;
            self.deepest = self.deepest.max(k + 2);
        }
        self.iters += 1;
        Ok(())
    }
}

#[cfg(test)]
impl<T, A, M> BlockGmres<'_, T, A, M>
where
    T: Scalar,
    A: LinearOperator<T> + ?Sized,
    M: Preconditioner<T> + ?Sized,
{
    pub(super) fn orthogonality_loss(&self, k: usize) -> f64 {
        let n = self.state.n;
        let (mut p, mut q) = (vec![T::zero(); n], vec![T::zero(); n]);
        let mut worst = 0.0_f64;
        for col in &self.state.cols {
            let Some(j) = col.steps else { continue };
            let mut f = 0.0;
            for i in 0..j.min(k) {
                col.v.read(i * n, &mut p);
                for l in 0..j.min(k) {
                    col.v.read(l * n, &mut q);
                    let e = if i == l { T::one() } else { T::zero() };
                    f += (dotc(&p, &q) - e).magnitude_sq();
                }
            }
            worst = worst.max(f.sqrt());
        }
        worst
    }

    pub(super) fn estimate(&self, c: usize) -> f64 {
        self.state.cols[c].estimate(self.state.bnorm[c])
    }
}

fn write_out_panel<T: Scalar>(
    chk: &[usize],
    x: &[T],
    out: &mut [T],
    panel: &mut [T],
    (n, chunk, work): (usize, usize, usize),
    fill: impl Fn(usize, usize, usize, &mut [T]) + Sync,
) {
    let (op, pp) = (Disjoint::new(out), Disjoint::new(panel));
    column_chunks::<T>(chk.len(), n, chunk, work, |a, r0, r1| {
        let c = chk[a];
        // SAFETY: piece `(a, chunk)` owns rows `r0..r1` of `out[:,c]` and `panel[:,a]`.
        let (o, p) = unsafe {
            (
                op.range(c * n + r0..c * n + r1),
                pp.range(a * n + r0..a * n + r1),
            )
        };
        o.copy_from_slice(&x[c * n + r0..c * n + r1]);
        fill(a, r0, r1, o);
        p.copy_from_slice(o);
    });
}

pub(super) fn block_bytes<T: Scalar>(
    n: usize,
    s: usize,
    m: usize,
    chunk: usize,
    depth: usize,
    flexible: bool,
    stored: usize,
) -> u64 {
    let sz = std::mem::size_of::<T>();
    let z = if flexible {
        n * depth.saturating_sub(1)
    } else {
        0
    };
    let bases = n * depth + z;
    let column = 2 * packed_offset(m) + (m + 1) + 2 * m + (m + 1);
    let panels = BLOCK_GMRES_PANELS * n * s;
    let nchunks = n.div_ceil(chunk.max(1));
    let shared = panels + 2 * s * (m + 1) * (1 + nchunks) + s * m;
    let per_rhs = (2 + nchunks) * std::mem::size_of::<f64>()
        + std::mem::size_of::<Option<f64>>()
        + BLOCK_GMRES_INDEX_VECTORS * std::mem::size_of::<usize>()
        + std::mem::size_of::<(usize, usize)>()
        + std::mem::size_of::<Delayed<T>>();
    ((s * column + shared) * sz + s * bases * stored + s * per_rhs + std::mem::size_of::<usize>())
        as u64
}

/// Right-preconditioned restarted **block GMRES** for `s` right-hand sides `b`
/// (column-major `n x s`) to `settings.tol`: one [`BlockGmres::solve`].
///
/// The `s` systems advance in lockstep over batched operator and preconditioner
/// applies ([`LinearOperator::apply_block`] / [`Preconditioner::apply_block`]),
/// with independent per-column Arnoldi bases orthogonalized by thread-parallel,
/// thread-count deterministic delayed CGS2 (see [`BlockGmres`] for flexible vs
/// fixed storage, warm starts, per-column deflation, memory room, and monitor
/// semantics).
pub fn gmres_block<T, A, M>(
    op: &A,
    b: &[T],
    s: usize,
    precond: &M,
    settings: &KrylovSettings,
    x0: Option<&[T]>,
    mon: Option<&mut dyn FnMut(&BlockProgress<'_>) -> bool>,
) -> Result<BlockKrylovResult<T>, RslabError>
where
    T: Scalar,
    A: LinearOperator<T> + ?Sized,
    M: Preconditioner<T> + ?Sized,
{
    BlockGmres::new(op, b, s, precond, settings, x0)?.solve(settings.tol, mon)
}
