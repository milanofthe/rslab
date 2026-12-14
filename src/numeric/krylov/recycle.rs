//! GCRO-DR: restarted GMRES that carries a recycled subspace across solves.

use super::util::*;
use super::*;

use crate::constants::RECYCLE_BASES;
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

/// Scalar fields that support GCRO-DR recycling. The harmonic-Ritz small
/// eigenproblem is always solved in `Complex<f64>` (see the `dense::eig`
/// internals); this trait provides the two field-specific
/// bridges: promoting a scalar to `Complex<f64>` for the small matrices, and
/// the coefficients of the recycle vectors in the search space, which
/// for the **real** field must split a complex conjugate Ritz pair into its real
/// and imaginary parts (two real recycle vectors), since a real `U` cannot store
/// a complex eigenvector directly. A sealed trait (impls for the four scalar
/// fields `f64` / `f32` / `Complex<f64>` / `Complex<f32>`); not user-implementable.
pub trait RecycleScalar: Scalar + recycle_sealed::Sealed {
    /// Promote to `Complex<f64>` for the small dense harmonic-Ritz problem.
    #[doc(hidden)]
    fn to_c(self) -> Complex<f64>;
    /// The coefficients of up to `kmax` recycle vectors in the `d` columns of the
    /// search space (column-major `d x cnt`), from the harmonic-Ritz `(theta, g)`
    /// pairs (coefficient vectors of length `d`, sorted by ascending `|theta|`).
    /// Real fields split each complex conjugate pair into `Re g`, `Im g`.
    #[doc(hidden)]
    fn ritz_coefficients(
        d: usize,
        pairs: &[(Complex<f64>, Vec<Complex<f64>>)],
        kmax: usize,
    ) -> Vec<Self>;
}

fn ritz_coefficients_real<T: Scalar>(
    d: usize,
    pairs: &[(Complex<f64>, Vec<Complex<f64>>)],
    kmax: usize,
) -> Vec<T> {
    let mut out: Vec<T> = Vec::new();
    for (theta, g) in pairs {
        if out.len() / d >= kmax {
            break;
        }
        let mag = theta.norm().max(crate::constants::TINY);
        if theta.im.abs() <= crate::constants::RITZ_REAL_TOL * mag {
            out.extend(g[..d].iter().map(|gj| T::from_real(gj.re)));
        } else if theta.im > 0.0 {
            out.extend(g[..d].iter().map(|gj| T::from_real(gj.re)));
            if out.len() / d < kmax {
                out.extend(g[..d].iter().map(|gj| T::from_real(gj.im)));
            }
        }
    }
    out
}

fn ritz_coefficients_complex<T: Scalar>(
    d: usize,
    pairs: &[(Complex<f64>, Vec<Complex<f64>>)],
    kmax: usize,
    mk: impl Fn(Complex<f64>) -> T,
) -> Vec<T> {
    pairs
        .iter()
        .take(kmax)
        .flat_map(|(_theta, g)| g[..d].iter().map(|&gj| mk(gj)))
        .collect()
}

impl RecycleScalar for f64 {
    fn to_c(self) -> Complex<f64> {
        Complex::new(self, 0.0)
    }
    fn ritz_coefficients(
        d: usize,
        pairs: &[(Complex<f64>, Vec<Complex<f64>>)],
        kmax: usize,
    ) -> Vec<f64> {
        ritz_coefficients_real(d, pairs, kmax)
    }
}

impl RecycleScalar for f32 {
    fn to_c(self) -> Complex<f64> {
        Complex::new(self as f64, 0.0)
    }
    fn ritz_coefficients(
        d: usize,
        pairs: &[(Complex<f64>, Vec<Complex<f64>>)],
        kmax: usize,
    ) -> Vec<f32> {
        ritz_coefficients_real(d, pairs, kmax)
    }
}

impl RecycleScalar for Complex<f64> {
    fn to_c(self) -> Complex<f64> {
        self
    }
    fn ritz_coefficients(
        d: usize,
        pairs: &[(Complex<f64>, Vec<Complex<f64>>)],
        kmax: usize,
    ) -> Vec<Complex<f64>> {
        ritz_coefficients_complex(d, pairs, kmax, |z| z)
    }
}

impl RecycleScalar for Complex<f32> {
    fn to_c(self) -> Complex<f64> {
        Complex::<f64>::promote(self)
    }
    fn ritz_coefficients(
        d: usize,
        pairs: &[(Complex<f64>, Vec<Complex<f64>>)],
        kmax: usize,
    ) -> Vec<Complex<f32>> {
        ritz_coefficients_complex(d, pairs, kmax, Scalar::demote)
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
    k: usize,
    u: Vec<T>,
    kc: usize,
    n: usize,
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
        let mut lcol: Vec<T> = lead[src * n..src * n + n].to_vec();
        let mut fcol: Vec<T> = f[src * n..src * n + n].to_vec();
        let mut gcol: Vec<T> = g[src * n..src * n + n].to_vec();
        let orig = norm2(&lcol);
        if orig == 0.0 {
            continue;
        }
        for _pass in 0..2 {
            for j in 0..w {
                let r = dotc(&lead[j * n..j * n + n], &lcol);
                for kk in 0..n {
                    lcol[kk] = lcol[kk] - r * lead[j * n + kk];
                    fcol[kk] = fcol[kk] - r * f[j * n + kk];
                    gcol[kk] = gcol[kk] - r * g[j * n + kk];
                }
            }
        }
        let nrm = norm2(&lcol);
        if nrm <= crate::constants::RECYCLE_RANK_TOL * orig {
            continue;
        }
        let inv = T::from_real(1.0 / nrm);
        for kk in 0..n {
            lead[w * n + kk] = lcol[kk] * inv;
            f[w * n + kk] = fcol[kk] * inv;
            g[w * n + kk] = gcol[kk] * inv;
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
#[allow(clippy::too_many_arguments)]
pub(super) fn update_recycle<T: RecycleScalar>(
    u: &[T],
    pmat: &[T],
    cmat: &[T],
    vb: &[T],
    zb: &[T],
    hbar: &[T],
    bmat: &[T],
    n: usize,
    ncur: usize,
    jdim: usize,
    p_arn: usize,
    k: usize,
) -> Option<(Vec<T>, Vec<T>, Vec<T>, usize)> {
    let d = ncur + jdim;
    if d == 0 || k == 0 {
        return None;
    }
    let rows = d + 1;
    let c0 = Complex::new(0.0, 0.0);
    let c1 = Complex::new(1.0, 0.0);
    let mut ghat = vec![c0; rows * d];
    for i in 0..ncur {
        ghat[i * d + i] = c1;
    }
    for i in 0..ncur {
        for j in 0..jdim {
            ghat[i * d + (ncur + j)] = bmat[i * p_arn + j].to_c();
        }
    }
    for r in 0..(jdim + 1) {
        for j in 0..jdim {
            ghat[(ncur + r) * d + (ncur + j)] = hbar[r * p_arn + j].to_c();
        }
    }
    let mut whatu = vec![c0; rows * d];
    for i in 0..ncur {
        for a in 0..ncur {
            whatu[i * d + a] = dotc(&cmat[i * n..i * n + n], &u[a * n..a * n + n]).to_c();
        }
    }
    for r in 0..(jdim + 1) {
        for a in 0..ncur {
            whatu[(ncur + r) * d + a] = dotc(&vb[r * n..r * n + n], &u[a * n..a * n + n]).to_c();
        }
    }
    for j in 0..jdim {
        whatu[(ncur + j) * d + (ncur + j)] = c1;
    }
    let mut m1 = vec![c0; d * d];
    let mut m2 = vec![c0; d * d];
    for a in 0..d {
        for b in 0..d {
            let mut s1 = c0;
            let mut s2 = c0;
            for r in 0..rows {
                let ga = ghat[r * d + a].conj();
                s1 += ga * ghat[r * d + b];
                s2 += ga * whatu[r * d + b];
            }
            m1[a * d + b] = s1;
            m2[a * d + b] = s2;
        }
    }
    let pairs = crate::dense::eig::harmonic_ritz_smallest(&m1, &m2, d, k);
    let coef = T::ritz_coefficients(d, &pairs, k);
    if coef.is_empty() {
        return None;
    }
    let mut gcoef = vec![T::zero(); coef.len() / d * rows];
    for (a, ga) in coef.chunks_exact(d).zip(gcoef.chunks_exact_mut(rows)) {
        let (au, av) = a.split_at(ncur);
        for i in 0..ncur {
            ga[i] = (0..jdim).fold(au[i], |s, j| s + bmat[i * p_arn + j] * av[j]);
        }
        for r in 0..=jdim {
            ga[ncur + r] = (0..jdim).fold(T::zero(), |s, j| s + hbar[r * p_arn + j] * av[j]);
        }
    }
    let mut newu = span(u, &vb[..jdim * n], n, &coef, d);
    let mut newp = span(pmat, &zb[..jdim * n], n, &coef, d);
    let mut newc = span(cmat, &vb[..(jdim + 1) * n], n, &gcoef, rows);
    let independent = orthonormalize_recycle(&mut newu, &mut newp, &mut newc, n, coef.len() / d);
    let kept = orthonormalize_recycle(&mut newc, &mut newp, &mut newu, n, independent);
    if kept == 0 {
        return None;
    }
    for v in [&mut newu, &mut newp, &mut newc] {
        v.truncate(kept * n);
    }
    Some((newu, newp, newc, kept))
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
#[allow(clippy::too_many_arguments)]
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
    let n = op.n();
    let mut x = start(n, b, x0)?;
    let (tol, max_iter, reorth_eta) = (settings.tol, settings.max_iter, settings.tuning.reorth_eta);
    let k = recycle.k;
    let vb = std::mem::size_of::<T>();
    let flexible_bases = 2;
    let m = KrylovSettings {
        basis_budget_bytes: settings
            .basis_budget_bytes
            .saturating_sub(RECYCLE_BASES * k * n * vb),
        ..settings.clone()
    }
    .restart_for(n, 1, vb, flexible_bases);
    let bnorm = norm2(b);
    if bnorm == 0.0 {
        recycle.u.clear();
        recycle.kc = 0;
        recycle.n = 0;
        return Ok(KrylovResult::zero_rhs(n));
    }

    if recycle.n != n {
        recycle.u.clear();
        recycle.kc = 0;
    }
    let mut u: Vec<T> = recycle.u.clone();
    let mut ncur = recycle.kc.min(k);
    u.truncate(ncur * n);

    let mut w = vec![T::zero(); n];
    let mut ax = vec![T::zero(); n];
    let mut total = 0usize;
    let mut final_res;
    let mut products: Option<(Vec<T>, Vec<T>)> = None;
    let mut predicted_residual: Option<Vec<T>> = None;

    loop {
        op.apply(&x, &mut ax);
        let mut r: Vec<T> = (0..n).map(|i| b[i] - ax[i]).collect();
        let beta0 = norm2(&r);
        final_res = beta0 / bnorm;
        if final_res <= tol || total >= max_iter {
            break;
        }
        // https://github.com/milanofthe/rslab/issues/287
        if let Some(rp) = predicted_residual.take() {
            let gap = (0..n)
                .map(|i| (r[i] - rp[i]).magnitude_sq())
                .sum::<f64>()
                .sqrt();
            if gap > tol * bnorm {
                products = None;
            }
        }

        let from_update = products.is_some();
        let (pmat, cmat) = match products.take() {
            Some(built) => built,
            None => {
                let want = ncur.min(max_iter - total);
                let (pmat, cmat, kept) = rebuild(op, precond, &mut u, n, want)?;
                total += want;
                ncur = kept;
                (pmat, cmat)
            }
        };
        for i in 0..ncur {
            let di = dotc(&cmat[i * n..i * n + n], &r);
            for kk in 0..n {
                x[kk] = x[kk] + pmat[i * n + kk] * di;
                r[kk] = r[kk] - cmat[i * n + kk] * di;
            }
        }
        let beta = norm2(&r);
        if beta == 0.0 {
            products = Some((pmat, cmat));
            continue;
        }

        // https://github.com/milanofthe/rslab/issues/287
        let p_arn = m;
        let inv_beta = T::from_real(1.0 / beta);
        let mut vb = vec![T::zero(); n * (p_arn + 1)];
        let mut zb = vec![T::zero(); n * p_arn];
        for kk in 0..n {
            vb[kk] = r[kk] * inv_beta;
        }
        let mut hbar = vec![T::zero(); (p_arn + 1) * p_arn];
        let mut rmat = vec![T::zero(); (p_arn + 1) * p_arn];
        let mut bmat = vec![T::zero(); ncur.max(1) * p_arn];
        let mut cs = vec![T::zero(); p_arn];
        let mut sn = vec![T::zero(); p_arn];
        let mut g = vec![T::zero(); p_arn + 1];
        let mut y = vec![T::zero(); p_arn];
        g[0] = T::from_real(beta);
        let mut jdim = 0usize;
        for j in 0..p_arn {
            if total >= max_iter {
                break;
            }
            precond.apply(&vb[j * n..j * n + n], &mut zb[j * n..j * n + n])?;
            op.apply(&zb[j * n..j * n + n], &mut w);
            let wnorm0 = norm2(&w);
            for i in 0..ncur {
                let bij = dotc(&cmat[i * n..i * n + n], &w);
                bmat[i * p_arn + j] = bij;
                for kk in 0..n {
                    w[kk] = w[kk] - cmat[i * n + kk] * bij;
                }
            }
            for i in 0..=j {
                let hij = dotc(&vb[i * n..i * n + n], &w);
                hbar[i * p_arn + j] = hij;
                for kk in 0..n {
                    w[kk] = w[kk] - vb[i * n + kk] * hij;
                }
            }
            let mut hn = norm2(&w);
            if hn < reorth_eta * wnorm0 {
                for i in 0..ncur {
                    let s = dotc(&cmat[i * n..i * n + n], &w);
                    bmat[i * p_arn + j] = bmat[i * p_arn + j] + s;
                    for kk in 0..n {
                        w[kk] = w[kk] - cmat[i * n + kk] * s;
                    }
                }
                for i in 0..=j {
                    let s = dotc(&vb[i * n..i * n + n], &w);
                    hbar[i * p_arn + j] = hbar[i * p_arn + j] + s;
                    for kk in 0..n {
                        w[kk] = w[kk] - vb[i * n + kk] * s;
                    }
                }
                hn = norm2(&w);
            }
            hbar[(j + 1) * p_arn + j] = T::from_real(hn);
            if hn > 0.0 {
                let inv = T::from_real(1.0 / hn);
                for kk in 0..n {
                    vb[(j + 1) * n + kk] = w[kk] * inv;
                }
            } else {
                for kk in 0..n {
                    vb[(j + 1) * n + kk] = T::zero();
                }
            }
            for i in 0..=(j + 1) {
                rmat[i * p_arn + j] = hbar[i * p_arn + j];
            }
            for i in 0..j {
                let temp =
                    cs[i].conj() * rmat[i * p_arn + j] + sn[i].conj() * rmat[(i + 1) * p_arn + j];
                rmat[(i + 1) * p_arn + j] =
                    -sn[i] * rmat[i * p_arn + j] + cs[i] * rmat[(i + 1) * p_arn + j];
                rmat[i * p_arn + j] = temp;
            }
            let (c, s) = givens(rmat[j * p_arn + j], rmat[(j + 1) * p_arn + j]);
            cs[j] = c;
            sn[j] = s;
            rmat[j * p_arn + j] =
                c.conj() * rmat[j * p_arn + j] + s.conj() * rmat[(j + 1) * p_arn + j];
            rmat[(j + 1) * p_arn + j] = T::zero();
            let g_next = -s * g[j];
            g[j] = c.conj() * g[j];
            g[j + 1] = g_next;
            total += 1;
            jdim = j + 1;
            if g[j + 1].magnitude() / bnorm <= tol {
                break;
            }
        }

        let jd = well_conditioned_dim(&rmat, p_arn, jdim);
        for i in (0..jd).rev() {
            let mut s = g[i];
            for kk in (i + 1)..jd {
                s = s - rmat[i * p_arn + kk] * y[kk];
            }
            y[i] = s * rmat[i * p_arn + i].recip();
        }
        for i in 0..jd {
            let yi = y[i];
            for kk in 0..n {
                x[kk] = x[kk] + zb[i * n + kk] * yi;
            }
        }
        if from_update {
            let mut rp = r;
            for i in 0..=jd {
                let hy = (0..jd).fold(T::zero(), |s, j| s + hbar[i * p_arn + j] * y[j]);
                axpy(&vb[i * n..i * n + n], -hy, &mut rp);
            }
            predicted_residual = Some(rp);
        }
        for i in 0..ncur {
            let mut z1i = T::zero();
            for j in 0..jd {
                z1i = z1i - bmat[i * p_arn + j] * y[j];
            }
            for kk in 0..n {
                x[kk] = x[kk] + pmat[i * n + kk] * z1i;
            }
        }

        let updated = (k > 0 && jdim > 0)
            .then(|| {
                update_recycle(
                    &u, &pmat, &cmat, &vb, &zb, &hbar, &bmat, n, ncur, jdim, p_arn, k,
                )
            })
            .flatten();
        products = Some(match updated {
            Some((newu, newp, newc, kept)) => {
                u = newu;
                ncur = kept;
                (newp, newc)
            }
            None => (pmat, cmat),
        });
    }

    debug_assert_eq!(
        u.len(),
        ncur * n,
        "the recycle space holds its valid columns only"
    );
    recycle.u = u;
    recycle.kc = ncur;
    recycle.n = n;

    Ok(KrylovResult {
        x,
        iters: total,
        converged: final_res <= tol,
        final_res,
        stop: if final_res <= tol {
            StopReason::Converged
        } else {
            StopReason::MaxIter
        },
    })
}
