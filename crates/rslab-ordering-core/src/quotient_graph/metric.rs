//! What AMD and AMF do differently on the shared elimination loop
//! ([`super::run_elimination`]), the workspace and the final postorder.
//!
//! 1. **Bucket array length.** AMD: `n` (degrees `0..n` indexable).
//!    AMF: `2 * n + 2` because the quantized RMF can exceed `n`; scores
//!    above `n` share coarse buckets with stride `PAS = max(n / 8, 1)`,
//!    which [`super::select_pivot`] scans for the smallest score.
//! 2. **Bucket of a variable** ([`Metric::bucket`]). AMD keeps a
//!    variable in the bucket of its degree, AMF in the quantized bucket
//!    of its score `wf[i]`.
//! 3. **The fill accumulators** ([`Metric::FILL`]). AMF caches the
//!    element surfaces in `wf`, accumulates `wf3` and `wf4` in Pass-2 and
//!    merges `wf` of supervariables by maximum (see
//!    [`super::finalize_step`]).
//! 4. **Score finalisation** at the end of Pass-2 ([`Metric::rescore`]).
//!    AMD's loose-degree formula `min(deg_prev, scan2_deg) + degme -
//!    nvi` clamped at `nleft - nvi`; AMF's quantized RMF (Amestoy 1999
//!    thesis).
//!
//! With `FILL` a constant, the AMD path compiles to the same steps as
//! SuiteSparse AMD and stays bit-identical to it.
//!
//! Reference: Amestoy (1999) habilitation thesis; MUMPS HAMF4.

use super::workspace::Workspace;

/// Selection metric for an AMD-family bottom-up ordering, the
/// metric-specific parts of [`super::run_elimination`], which is
/// monomorphized per metric.
pub trait Metric {
    /// Whether the score is the approximate fill (AMF) rather than the
    /// approximate degree (AMD).
    const FILL: bool;

    /// Length of the bucket head array `Workspace::head`.
    fn n_buckets(n: usize) -> usize;

    /// The bucket variable `i` is kept in.
    fn bucket(ws: &Workspace, i: usize) -> usize;

    /// Score variable `i` of the new element at the end of a step,
    /// given the element's degree `degme`, the size `nvi` of `i` and the
    /// `nleft` variables not yet eliminated. Updates `degree[i]` (and,
    /// for AMF, `wf[i]`) and returns the bucket to insert `i` into.
    fn rescore(ws: &mut Workspace, i: usize, degme: i32, nvi: i32, nleft: usize) -> usize;
}

/// Minimum-degree metric - the AMD selection rule of Amestoy, Davis,
/// Duff (1996).
///
/// Score is the running degree. Bucket index is the score itself.
/// All buckets are "fine" (head-only pivot selection). Supervariable
/// merge does not update the score (AMD tracks degree only via
/// `nv[i]` and the per-iteration Pass-2 monotone cap).
#[derive(Debug, Clone, Copy, Default)]
pub struct MinDegree;

impl Metric for MinDegree {
    const FILL: bool = false;

    #[inline(always)]
    fn n_buckets(n: usize) -> usize {
        n
    }

    #[inline(always)]
    fn bucket(ws: &Workspace, i: usize) -> usize {
        ws.degree[i] as usize
    }

    #[inline(always)]
    fn rescore(ws: &mut Workspace, i: usize, degme: i32, nvi: i32, nleft: usize) -> usize {
        let d = (ws.degree[i] as usize + degme as usize - nvi as usize).min(nleft - nvi as usize);
        ws.degree[i] = d as i32;
        d
    }
}

/// Approximate Minimum Fill metric (HAMF4) - Amestoy 1999 thesis.
///
/// AMF selects the next pivot to minimise the *fill* introduced by
/// the elimination, rather than the candidate's degree. On bipartite-
/// KKT graphs with a few "hub" rows AMF can give well over an order of
/// magnitude less `nnz_L` than AMD.
///
/// Score is a quantized `RMF = DEG*(DEG-1+2*DEGME) - WF(i)` value,
/// saturated at `i32::MAX - 1`, in buckets of [`amf_bucket_of`].
#[derive(Debug, Clone, Copy, Default)]
pub struct MinFill;

impl Metric for MinFill {
    const FILL: bool = true;

    #[inline(always)]
    fn n_buckets(n: usize) -> usize {
        2 * n + 2
    }

    #[inline(always)]
    fn bucket(ws: &Workspace, i: usize) -> usize {
        amf_bucket_of(ws.wf[i], ws.n_total)
    }

    #[inline(always)]
    fn rescore(ws: &mut Workspace, i: usize, degme: i32, nvi: i32, nleft: usize) -> usize {
        let n = ws.n_total;
        let dummy_f = AMF_DUMMY_I32 as f64;
        let n_f = if n == 0 { 1.0 } else { n as f64 };
        let deg_i = ws.degree[i];
        let rmf = if (deg_i as usize) + (degme as usize) > nleft {
            let deg_f = deg_i as f64;
            let rmf1 = deg_f * (deg_f - 1.0 + 2.0 * degme as f64) - ws.wf[i] as f64;
            let new_deg = (nleft as i32) - nvi;
            ws.degree[i] = new_deg;
            let nd = new_deg as f64;
            let rmf_new = nd * (nd - 1.0) - (degme - nvi) as f64 * (degme - nvi - 1) as f64;
            rmf_new.min(rmf1)
        } else {
            let deg_f = deg_i as f64;
            ws.degree[i] = deg_i + degme - nvi;
            deg_f * (deg_f - 1.0 + 2.0 * degme as f64) - ws.wf[i] as f64
        };
        let rmf = rmf / (nvi as f64 + 1.0);
        let qscore: i32 = if rmf < dummy_f {
            rmf.round() as i32
        } else if rmf / n_f < dummy_f {
            (rmf / n_f).round() as i32
        } else {
            AMF_DUMMY_I32
        };
        ws.wf[i] = qscore.max(1) as i64;
        amf_bucket_of(ws.wf[i], n)
    }
}

/// The bucket of AMF score `score`: one per integer score up to `n`,
/// above it quantized with stride `max(n / 8, 1)` up to `2 * n`.
#[inline(always)]
pub fn amf_bucket_of(score: i64, n: usize) -> usize {
    if score <= 0 {
        return 0;
    }
    let s = score as usize;
    if s <= n {
        return s;
    }
    let pas = (n / crate::constants::BUCKET_STEP_DIV).max(1);
    let nbbuck = 2 * n;
    ((s - n) / pas + n).min(nbbuck)
}

#[inline(always)]
pub(super) fn amf_wf_surface(dext: i64, degree: i64) -> i64 {
    dext * (2 * degree - dext - 1)
}

#[inline(always)]
pub(super) fn amf_wf_combine(wf4: i64, nvi: i64, wf3: i64) -> i64 {
    wf4 + 2 * nvi * wf3
}

// https://github.com/milanofthe/rslab/issues/291
const AMF_DUMMY_I32: i32 = i32::MAX - 1;
