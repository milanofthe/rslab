//! GCRO-DR: restarted GMRES that carries a recycled subspace across solves.

use super::gmres::fgmres;
use super::util::*;
use super::*;

use crate::dense::mat::{gemm_conj, Mat};
use crate::error::RslabError;
use crate::scalar::Scalar;
use num_complex::Complex;

mod recycle_sealed {
    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for f32 {}
    impl Sealed for num_complex::Complex<f64> {}
    impl Sealed for num_complex::Complex<f32> {}
}

/// Scalar fields that support GCRO-DR recycling. The small harmonic-Ritz
/// Schur problem runs in double precision over the same field (`f64` for real
/// fields, `Complex<f64>` for complex fields), so real fields keep an exact
/// real invariant subspace without splitting conjugate eigenvectors. A sealed
/// trait (impls for `f64` / `f32` / `Complex<f64>` / `Complex<f32>`); not
/// user-implementable.
pub trait RecycleScalar: Scalar + recycle_sealed::Sealed {
    #[doc(hidden)]
    type Work: Scalar;
    #[doc(hidden)]
    fn to_work(self) -> Self::Work;
    #[doc(hidden)]
    fn from_work(w: Self::Work) -> Self;
}

impl RecycleScalar for f64 {
    type Work = f64;
    fn to_work(self) -> f64 {
        self
    }
    fn from_work(w: f64) -> f64 {
        w
    }
}

impl RecycleScalar for f32 {
    type Work = f64;
    fn to_work(self) -> f64 {
        self as f64
    }
    fn from_work(w: f64) -> f32 {
        w as f32
    }
}

impl RecycleScalar for Complex<f64> {
    type Work = Complex<f64>;
    fn to_work(self) -> Complex<f64> {
        self
    }
    fn from_work(w: Complex<f64>) -> Complex<f64> {
        w
    }
}

impl RecycleScalar for Complex<f32> {
    type Work = Complex<f64>;
    fn to_work(self) -> Complex<f64> {
        Complex::<f64>::promote(self)
    }
    fn from_work(w: Complex<f64>) -> Complex<f32> {
        Scalar::demote(w)
    }
}

/// An opaque **recycle subspace** carried across a sequence of related solves
/// ([`gmres_recycled`]). Holds `k` harmonic-Ritz vectors `U` (in the
/// preconditioned space, i.e. approximate smallest eigenvectors of `A M^-1`) that
/// dominate GMRES stagnation, so the next related solve deflates them from the
/// start instead of re-discovering them.
///
/// **Lifetime / validity.** Create once with [`Recycle::new`] (target dimension
/// `k`) and pass `&mut` to each solve; the handle is *updated in place* at the
/// end of every solve with the freshest harmonic-Ritz vectors. It stays useful
/// across solves with the **same or slowly varying** `A` and `M`: the invariant
/// subspace it tracks drifts slowly, and `C = A M^-1 U` is recomputed from `U`
/// in the first cycle of every solve (`k` matvecs + `k` M-solves), so a changed
/// operator is handled exactly with no stale `C`. The later cycles of a solve
/// take `C` from the Arnoldi relation of the cycle before, without an apply.
/// If the dimension `n` changes the handle resets
/// itself. Reusing it on an *unrelated* system is safe (never wrong) but may not
/// help. Call [`Recycle::clear`] to forget the accumulated subspace.
///
/// **Memory:** `U` is `n*k` scalars; the transient `P = M^-1 U` and `C = A M^-1 U`
/// (another `2*n*k`) live only for the duration of a solve.
#[derive(Debug, Clone)]
pub struct Recycle<T> {
    pub(super) k: usize,
    pub(super) u: Vec<T>,
    pub(super) kc: usize,
    pub(super) n: usize,
}

impl<T: Scalar> Recycle<T> {
    /// The stored recycle vectors: column-major `n x kc` (`kc` columns of length `n`),
    /// in the preconditioned space: the approximate smallest-magnitude eigenvectors of
    /// `A M^-1` the last solve found. For inspection (which physical directions a solver
    /// keeps re-discovering); empty before the first solve.
    pub fn vectors(&self) -> (&[T], usize, usize) {
        (&self.u, self.n, self.kc)
    }

    /// A fresh, empty recycle handle targeting `k` harmonic-Ritz vectors. The
    /// first solve seeds `U` (there is nothing to deflate yet); subsequent solves
    /// deflate and refresh it.
    pub fn new(k: usize) -> Self {
        Recycle {
            k,
            u: Vec::new(),
            kc: 0,
            n: 0,
        }
    }

    /// The target subspace dimension `k`.
    pub fn dim(&self) -> usize {
        self.k
    }

    /// The number of recycle vectors currently stored (`<= k`, `0` until the first
    /// solve populates it or after [`clear`](Self::clear)).
    pub fn active(&self) -> usize {
        self.kc
    }

    /// Forget the accumulated subspace (e.g. before an unrelated system). The
    /// target dimension `k` is retained.
    pub fn clear(&mut self) {
        self.u.clear();
        self.kc = 0;
        self.n = 0;
    }
}

pub(super) struct CycleSubspace<'a, T> {
    pub u: &'a [T],
    pub pmat: &'a [T],
    pub cmat: &'a [T],
    pub vb: &'a [T],
    pub zb: &'a [T],
    pub hbar: &'a [T],
    pub bmat: &'a [T],
    pub n: usize,
    pub ncur: usize,
    pub jdim: usize,
    pub p_arn: usize,
    pub k: usize,
}

// https://github.com/milanofthe/rslab/issues/287
fn orthonormalize_recycle<T: Scalar>(
    lead: &mut [T],
    f: &mut [T],
    g: &mut [T],
    n: usize,
    kc: usize,
) -> usize {
    let mut w = 0usize;
    for src in 0..kc {
        if w != src {
            let range = src * n..(src + 1) * n;
            lead.copy_within(range.clone(), w * n);
            f.copy_within(range.clone(), w * n);
            g.copy_within(range, w * n);
        }
        let (lead_prev, lead_rest) = lead.split_at_mut(w * n);
        let lcol = &mut lead_rest[..n];
        let (f_prev, f_rest) = f.split_at_mut(w * n);
        let fcol = &mut f_rest[..n];
        let (g_prev, g_rest) = g.split_at_mut(w * n);
        let gcol = &mut g_rest[..n];
        let orig = norm2(lcol);
        if orig == 0.0 {
            continue;
        }
        for j in 0..w {
            let lj = &lead_prev[j * n..(j + 1) * n];
            let r = dotc(lj, lcol);
            axpy(lj, -r, lcol);
            axpy(&f_prev[j * n..(j + 1) * n], -r, fcol);
            axpy(&g_prev[j * n..(j + 1) * n], -r, gcol);
        }
        let nrm = norm2(lcol);
        if nrm <= crate::constants::RECYCLE_RANK_TOL * orig {
            continue;
        }
        let inv = T::from_real(1.0 / nrm);
        for v in [lcol, fcol, gcol] {
            for e in v.iter_mut() {
                *e = *e * inv;
            }
        }
        w += 1;
    }
    w
}

fn span<T: Scalar>(head: &[T], tail: &[T], n: usize, coef: &[T], rows: usize) -> Vec<T> {
    let mut out = vec![T::zero(); coef.len() / rows * n];
    for (a, o) in coef.chunks_exact(rows).zip(out.chunks_exact_mut(n)) {
        for (col, &aj) in head.chunks_exact(n).chain(tail.chunks_exact(n)).zip(a) {
            axpy(col, aj, o);
        }
    }
    out
}

pub(super) fn rebuild<T, A, M>(
    op: &A,
    precond: &M,
    u: &mut Vec<T>,
    n: usize,
    ncur: usize,
) -> Result<(Vec<T>, Vec<T>, usize), RslabError>
where
    T: Scalar,
    A: LinearOperator<T> + ?Sized,
    M: Preconditioner<T> + ?Sized,
{
    let mut pmat = vec![T::zero(); n * ncur];
    let mut cmat = vec![T::zero(); n * ncur];
    for i in 0..ncur {
        precond.apply(&u[i * n..i * n + n], &mut pmat[i * n..i * n + n])?;
        op.apply(&pmat[i * n..i * n + n], &mut cmat[i * n..i * n + n]);
    }
    let kept = orthonormalize_recycle(&mut cmat, &mut pmat, u, n, ncur);
    for v in [&mut *u, &mut pmat, &mut cmat] {
        v.truncate(kept * n);
    }
    Ok((pmat, cmat, kept))
}

// https://doi.org/10.1137/040607277
// https://github.com/milanofthe/rslab/issues/287
pub(super) fn update_recycle<T: RecycleScalar>(
    sub: &CycleSubspace<'_, T>,
) -> Option<(Vec<T>, Vec<T>, Vec<T>)> {
    let (n, ncur, jdim, p_arn, k) = (sub.n, sub.ncur, sub.jdim, sub.p_arn, sub.k);
    let d = ncur + jdim;
    if d == 0 || k == 0 {
        return None;
    }
    let rows = d + 1;
    let mut ghat = Mat::<T::Work>::zeros(rows, d);
    for i in 0..ncur {
        ghat[(i, i)] = T::Work::one();
        for j in 0..jdim {
            ghat[(i, ncur + j)] = sub.bmat[i * p_arn + j].to_work();
        }
    }
    for r in 0..=jdim {
        for j in 0..jdim {
            ghat[(ncur + r, ncur + j)] = sub.hbar[r * p_arn + j].to_work();
        }
    }
    let mut whatu = Mat::<T::Work>::zeros(rows, d);
    for a in 0..ncur {
        let ua = &sub.u[a * n..(a + 1) * n];
        for i in 0..ncur {
            whatu[(i, a)] = dotc(&sub.cmat[i * n..(i + 1) * n], ua).to_work();
        }
        for r in 0..=jdim {
            whatu[(ncur + r, a)] = dotc(&sub.vb[r * n..(r + 1) * n], ua).to_work();
        }
    }
    for j in 0..jdim {
        whatu[(ncur + j, ncur + j)] = T::Work::one();
    }
    let mut m1 = Mat::<T::Work>::zeros(d, d);
    let mut m2 = Mat::<T::Work>::zeros(d, d);
    gemm_conj(
        m1.as_mut(),
        false,
        ghat.as_ref().t(),
        ghat.as_ref(),
        T::Work::one(),
    );
    gemm_conj(
        m2.as_mut(),
        false,
        ghat.as_ref().t(),
        whatu.as_ref(),
        T::Work::one(),
    );
    let (q, cols) = crate::dense::eig::harmonic_ritz_subspace(m1, m2, k)?;
    let coef: Vec<T> = q.col_major()[..d * cols]
        .iter()
        .copied()
        .map(T::from_work)
        .collect();
    let mut gcoef = vec![T::zero(); cols * rows];
    for (a, ga) in coef.chunks_exact(d).zip(gcoef.chunks_exact_mut(rows)) {
        let (au, av) = a.split_at(ncur);
        for (i, &aui) in au.iter().enumerate() {
            ga[i] = (0..jdim).fold(aui, |s, j| s + sub.bmat[i * p_arn + j] * av[j]);
        }
        for r in 0..=jdim {
            ga[ncur + r] = (0..jdim).fold(T::zero(), |s, j| s + sub.hbar[r * p_arn + j] * av[j]);
        }
    }
    let mut newu = span(sub.u, &sub.vb[..jdim * n], n, &coef, d);
    let mut newp = span(sub.pmat, &sub.zb[..jdim * n], n, &coef, d);
    let mut newc = span(sub.cmat, &sub.vb[..(jdim + 1) * n], n, &gcoef, rows);
    let independent = orthonormalize_recycle(&mut newu, &mut newp, &mut newc, n, cols);
    let kept = orthonormalize_recycle(&mut newc, &mut newp, &mut newu, n, independent);
    if kept == 0 {
        return None;
    }
    for v in [&mut newu, &mut newp, &mut newc] {
        v.truncate(kept * n);
    }
    Some((newu, newp, newc))
}

/// **GCRO-DR** - flexible right-preconditioned restarted GMRES with **Krylov
/// subspace recycling** (Parks/de Sturler et al. 2006). The recycling
/// companion to [`gmres`]: identical convergence semantics and diagnostics, plus
/// a [`Recycle`] handle that (a) deflates a `k`-dimensional near-invariant
/// subspace *across restarts within this solve* and (b) *carries it to the next
/// solve*. It helps on stagnating and restart-limited solves and on sequences of
/// slowly varying systems.
///
/// `recycle.dim()` = `k`, on top of the `restart` Arnoldi steps of a cycle (the
/// default restart leaves the `3 k` vectors of `U`, `P = M^-1 U` and `C = A P`
/// out of the basis budget). Pass the **same** handle to a
/// sequence of related solves; it is refreshed in place at the end of each. The
/// optional `x0` warm start composes with recycling (seed from the previous
/// solution *and* recycle its stagnation subspace). With an empty handle and
/// `k = 0` this reduces to plain [`gmres`].
///
/// `iters` counts the preconditioned operator applies: one per Arnoldi step and
/// one per recycled vector whose `C = A M^-1 u` the first cycle rebuilds. The
/// rebuild counts against `max_iter` as well.
pub fn gmres_recycled<T, A, M>(
    op: &A,
    b: &[T],
    precond: &M,
    settings: &KrylovSettings,
    x0: Option<&[T]>,
    recycle: &mut Recycle<T>,
) -> Result<KrylovResult<T>, RslabError>
where
    T: RecycleScalar,
    A: LinearOperator<T> + ?Sized,
    M: Preconditioner<T> + ?Sized,
{
    fgmres(
        op,
        b,
        precond,
        settings,
        x0,
        Some((recycle, update_recycle::<T>)),
    )
}
