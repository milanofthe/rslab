//! Restarted FGMRES with modified Gram-Schmidt, conditional DGKS second pass,
//! and optional GCRO-DR subspace recycling.

use super::recycle::{rebuild, CycleSubspace};
use super::util::*;
use super::*;
use crate::constants::RECYCLE_BASES;
use crate::memory::grow;

use crate::error::RslabError;
use crate::scalar::Scalar;

pub(super) type UpdateRecycleFn<T> = fn(&CycleSubspace<'_, T>) -> Option<(Vec<T>, Vec<T>, Vec<T>)>;

/// **Flexible** right-preconditioned restarted **GMRES(`restart`)** (FGMRES,
/// Saad 1993) for a general (unsymmetric) operator - the natural Krylov method
/// for unsymmetric MoM/FEM systems where COCG/COCR do not apply. `op` may be
/// matrix-free; `precond` supplies `M^-1` (e.g. an
/// [`LuSolver`](crate::LuSolver) near-field factor).
/// Solves `A x = b` from the optional initial guess `x0` (default `x_0 = 0`).
///
/// **Warm start:** pass `x0 = Some(prev)` to seed the iteration from a
/// previous, related solution - on a sequence of slowly varying systems this
/// often cuts the iteration count substantially. Convergence is still measured
/// relative to ||b||.
///
/// **Flexible variant:** the preconditioned Arnoldi vectors
/// `z_j = M^-1 v_j` (already formed to build `w = A z_j`) are *kept* as a second
/// basis `Z = [z_0 ... z_{m-1}]`, and the restart update is `x += Z y` directly.
/// This (a) removes the one extra `M^-1` solve per cycle that plain right-
/// preconditioned GMRES spends rebuilding `M^-1(V y)`, and (b) makes the method
/// flexible: `M` may **vary** between steps (an inner Krylov solve, or a
/// preconditioner strengthened across iterations). Cost: one extra `n*(m+1)`
/// basis of storage.
pub fn gmres<T, A, M>(
    op: &A,
    b: &[T],
    precond: &M,
    settings: &KrylovSettings,
    x0: Option<&[T]>,
) -> Result<KrylovResult<T>, RslabError>
where
    T: Scalar,
    A: LinearOperator<T> + ?Sized,
    M: Preconditioner<T> + ?Sized,
{
    fgmres(op, b, precond, settings, x0, None)
}

pub(super) fn fgmres<T, A, M>(
    op: &A,
    b: &[T],
    precond: &M,
    settings: &KrylovSettings,
    x0: Option<&[T]>,
    mut recycle: Option<(&mut Recycle<T>, UpdateRecycleFn<T>)>,
) -> Result<KrylovResult<T>, RslabError>
where
    T: Scalar,
    A: LinearOperator<T> + ?Sized,
    M: Preconditioner<T> + ?Sized,
{
    let n = op.n();
    let mut x = start(n, b, x0)?;
    let (tol, max_iter, reorth_eta) = (settings.tol, settings.max_iter, settings.tuning.reorth_eta);
    let k = recycle.as_ref().map_or(0, |(rec, _)| rec.k);
    let flexible_bases = 2;
    let scalar_bytes = std::mem::size_of::<T>();
    let budget = settings
        .basis_budget_bytes
        .saturating_sub(RECYCLE_BASES * k * n * scalar_bytes);
    let m = settings.restart_with_budget(n, 1, scalar_bytes, flexible_bases, budget);
    let bnorm = norm2(b);
    if bnorm == 0.0 {
        if let Some((rec, _)) = recycle {
            rec.clear();
        }
        return Ok(KrylovResult::zero_rhs(n));
    }

    let recycling = recycle.is_some();
    let (mut u, mut ncur) = match recycle.as_mut() {
        Some((rec, _)) => {
            if rec.n != n {
                rec.clear();
            }
            let ncur = rec.kc.min(k);
            let mut u = rec.u.clone();
            u.truncate(ncur * n);
            (u, ncur)
        }
        None => (Vec::new(), 0),
    };
    let mut products: Option<(Vec<T>, Vec<T>)> = None;
    let mut rp = Vec::<T>::new();
    let mut has_predicted = false;
    let mut hbar = if recycling {
        vec![T::zero(); (m + 1) * m]
    } else {
        Vec::new()
    };
    let mut bmat = if recycling {
        vec![T::zero(); k.max(1) * m]
    } else {
        Vec::new()
    };

    let mut total = 0usize;
    let mut r = vec![T::zero(); n];
    let mut w = vec![T::zero(); n];
    let mut v = Vec::with_capacity(n * (m + 1));
    let mut zb = Vec::with_capacity(n * m);
    let mut raw_col = vec![T::zero(); m + 1];
    let mut qr = HessenbergQr::new(m);
    let mut y = vec![T::zero(); m];

    let final_res = loop {
        op.apply(&x, &mut r);
        for (ri, &bi) in r.iter_mut().zip(b) {
            *ri = bi - *ri;
        }
        let beta0 = norm2(&r);
        let res = beta0 / bnorm;
        if res <= tol || total >= max_iter {
            break res;
        }

        if has_predicted {
            has_predicted = false;
            let gap = r
                .iter()
                .zip(&rp)
                .map(|(&ri, &rpi)| (ri - rpi).magnitude_sq())
                .sum::<f64>()
                .sqrt();
            if gap > tol * bnorm {
                products = None;
            }
        }

        let from_update = products.is_some();
        let (pmat, cmat) = if recycling {
            match products.take() {
                Some(built) => built,
                None => {
                    let want = ncur.min(max_iter - total);
                    let (pmat, cmat, kept) = rebuild(op, precond, &mut u, n, want)?;
                    total += want;
                    ncur = kept;
                    (pmat, cmat)
                }
            }
        } else {
            (Vec::new(), Vec::new())
        };

        for i in 0..ncur {
            let ci = &cmat[i * n..(i + 1) * n];
            let di = dotc(ci, &r);
            axpy(&pmat[i * n..(i + 1) * n], di, &mut x);
            axpy(ci, -di, &mut r);
        }
        let beta = if ncur > 0 { norm2(&r) } else { beta0 };
        if beta == 0.0 {
            products = Some((pmat, cmat));
            continue;
        }

        grow(&mut v, n);
        scale_into(&r, beta, &mut v[..n]);
        qr.reset(beta);
        if recycling {
            hbar.fill(T::zero());
            bmat.fill(T::zero());
        }

        let mut jdim = 0usize;
        for j in 0..m {
            if total >= max_iter {
                break;
            }
            grow(&mut zb, (j + 1) * n);
            let (vj, zj) = (&v[j * n..(j + 1) * n], &mut zb[j * n..(j + 1) * n]);
            precond.apply(vj, zj)?;
            op.apply(zj, &mut w);
            let wnorm0 = norm2(&w);
            if ncur > 0 {
                mgs_sweep(&cmat, ncur, n, &mut w, |i, s| bmat[i * m + j] = s);
            }
            mgs_sweep(&v, j + 1, n, &mut w, |i, s| raw_col[i] = s);
            let mut hn = norm2(&w);
            if hn < reorth_eta * wnorm0 {
                if ncur > 0 {
                    mgs_sweep(&cmat, ncur, n, &mut w, |i, s| {
                        bmat[i * m + j] = bmat[i * m + j] + s;
                    });
                }
                mgs_sweep(&v, j + 1, n, &mut w, |i, s| raw_col[i] = raw_col[i] + s);
                hn = norm2(&w);
            }
            raw_col[j + 1] = T::from_real(hn);
            if recycling {
                for (i, &val) in raw_col.iter().enumerate().take(j + 2) {
                    hbar[i * m + j] = val;
                }
            }
            grow(&mut v, (j + 2) * n);
            scale_into(&w, hn, &mut v[(j + 1) * n..(j + 2) * n]);
            qr.push(j, &raw_col);
            total += 1;
            jdim = j + 1;
            if qr.estimate(j + 1, bnorm) <= tol {
                break;
            }
        }

        let jd = qr.solve(jdim, &mut y);
        for (i, &yi) in y.iter().enumerate().take(jd) {
            axpy(&zb[i * n..(i + 1) * n], yi, &mut x);
        }
        if from_update {
            rp.resize(n, T::zero());
            rp.copy_from_slice(&r);
            for i in 0..=jd {
                let hy = (0..jd).fold(T::zero(), |s, j| s + hbar[i * m + j] * y[j]);
                axpy(&v[i * n..(i + 1) * n], -hy, &mut rp);
            }
            has_predicted = true;
        }
        for i in 0..ncur {
            let z1i = (0..jd).fold(T::zero(), |s, j| s - bmat[i * m + j] * y[j]);
            axpy(&pmat[i * n..(i + 1) * n], z1i, &mut x);
        }

        if let Some((_, update)) = recycle.as_ref() {
            let updated = (k > 0 && jdim > 0)
                .then(|| {
                    update(&CycleSubspace {
                        u: &u,
                        pmat: &pmat,
                        cmat: &cmat,
                        vb: &v,
                        zb: &zb,
                        hbar: &hbar,
                        bmat: &bmat,
                        n,
                        ncur,
                        jdim,
                        p_arn: m,
                        k,
                    })
                })
                .flatten();
            products = Some(match updated {
                Some((newu, newp, newc)) => {
                    ncur = newu.len() / n;
                    u = newu;
                    (newp, newc)
                }
                None => (pmat, cmat),
            });
        }
    };

    if let Some((rec, _)) = recycle {
        debug_assert_eq!(
            u.len(),
            ncur * n,
            "the recycle space holds its valid columns only"
        );
        rec.u = u;
        rec.kc = ncur;
        rec.n = n;
    }

    Ok(KrylovResult::finish(x, total, final_res, tol, false))
}
