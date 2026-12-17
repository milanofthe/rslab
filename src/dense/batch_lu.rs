//! Batched small dense LU solver vectorized across systems with `pulp`.
//!
//! Solves `count` independent `n x n` linear systems with `nrhs` right-hand
//! sides each. For orders up to [`DENSE_BATCH_MAX_N`], `S::F64_LANES` systems
//! (8 on AVX-512, 4 on AVX2, 2 on SSE2/NEON) are transposed into SIMD lanes
//! and factored and solved together without heap allocations or calls into
//! `rspool`. Remaining tail systems and larger orders delegate to
//! [`solve_dense_many_into`].
//! <https://github.com/milanofthe/rslab/issues/418>

use pulp::{Arch, Simd, WithSimd};

use crate::constants::{DENSE_BATCH_MAX_K, DENSE_BATCH_MAX_N, DENSE_MAX_SIMD_LANES};
use crate::dense::lu::{check_len, check_min_len, solve_dense_many_into, solve_dense_scratch_len};
use crate::error::RslabError;

#[inline(always)]
fn load_lanes<S: Simd>(simd: S, f: impl Fn(usize) -> f64) -> S::f64s {
    let _ = simd;
    let mut buf = [0.0f64; DENSE_MAX_SIMD_LANES];
    for (q, slot) in buf.iter_mut().take(S::F64_LANES).enumerate() {
        *slot = f(q);
    }
    S::as_simd_f64s(&buf[..S::F64_LANES]).0[0]
}

#[inline(always)]
fn store_lanes<S: Simd>(simd: S, v: S::f64s, mut f: impl FnMut(usize, f64)) {
    let _ = simd;
    let mut buf = [0.0f64; DENSE_MAX_SIMD_LANES];
    S::as_mut_simd_f64s(&mut buf[..S::F64_LANES]).0[0] = v;
    for (q, &val) in buf.iter().take(S::F64_LANES).enumerate() {
        f(q, val);
    }
}

#[inline(always)]
fn valid_mask<S: Simd>(simd: S, v: S::f64s, zero: S::f64s, inf: S::f64s) -> S::m64s {
    let av = simd.abs_f64s(v);
    simd.and_m64s(
        simd.greater_than_f64s(av, zero),
        simd.less_than_f64s(av, inf),
    )
}

#[inline(always)]
fn all_true<S: Simd>(simd: S, mask: S::m64s) -> bool {
    simd.first_true_m64s(simd.not_m64s(mask)) >= S::F64_LANES
}

#[inline(always)]
fn back_substitute_lanes<S: Simd, const N: usize>(
    simd: S,
    col: &[[S::f64s; N]; N],
    x: &mut [[S::f64s; N]],
    sb: usize,
    c_offset: usize,
    out: &mut [f64],
) {
    for (c_local, xc) in x.iter_mut().enumerate() {
        let c = c_offset + c_local;
        for i in (0..N).rev() {
            let mut s = xc[i];
            for j in i + 1..N {
                s = simd.sub_f64s(s, simd.mul_f64s(col[j][i], xc[j]));
            }
            let xi = simd.div_f64s(s, col[i][i]);
            xc[i] = xi;
            store_lanes(simd, xi, |q, v| out[q * sb + c * N + i] = v);
        }
    }
}

#[inline(always)]
fn solve_lanes_1<S: Simd>(
    simd: S,
    a: &[f64],
    b: &[f64],
    nrhs: usize,
    out: &mut [f64],
) -> Result<(), RslabError> {
    let zero = simd.splat_f64s(0.0);
    let inf = simd.splat_f64s(f64::INFINITY);
    let piv = load_lanes(simd, |q| a[q]);
    if !all_true(simd, valid_mask(simd, piv, zero, inf)) {
        return Err(RslabError::NumericallyRankDeficient);
    }
    if nrhs == 1 {
        let rhs = load_lanes(simd, |q| b[q]);
        let sol = simd.div_f64s(rhs, piv);
        store_lanes(simd, sol, |q, v| out[q] = v);
        return Ok(());
    }
    let inv = simd.div_f64s(simd.splat_f64s(1.0), piv);
    let use_inv = all_true(simd, valid_mask(simd, inv, zero, inf));
    for c in 0..nrhs {
        let rhs = load_lanes(simd, |q| b[q * nrhs + c]);
        let sol = if use_inv {
            simd.mul_f64s(rhs, inv)
        } else {
            simd.div_f64s(rhs, piv)
        };
        store_lanes(simd, sol, |q, v| out[q * nrhs + c] = v);
    }
    Ok(())
}

#[inline(always)]
fn solve_lanes_2<S: Simd>(
    simd: S,
    a: &[f64],
    b: &[f64],
    nrhs: usize,
    out: &mut [f64],
) -> Result<(), RslabError> {
    let zero = simd.splat_f64s(0.0);
    let inf = simd.splat_f64s(f64::INFINITY);
    let sb = 2 * nrhs;
    let sa = 2 * 2;
    let a00 = load_lanes(simd, |q| a[q * sa]);
    let a01 = load_lanes(simd, |q| a[q * sa + 1]);
    let a10 = load_lanes(simd, |q| a[q * sa + 2]);
    let a11 = load_lanes(simd, |q| a[q * sa + 3]);

    let swap = simd.greater_than_f64s(simd.abs_f64s(a10), simd.abs_f64s(a00));
    let u00 = simd.select_f64s(swap, a10, a00);
    let r10 = simd.select_f64s(swap, a00, a10);
    let u01 = simd.select_f64s(swap, a11, a01);
    let r11 = simd.select_f64s(swap, a01, a11);

    let l10 = simd.div_f64s(r10, u00);
    let u11 = simd.mul_add_e_f64s(simd.neg_f64s(l10), u01, r11);

    let ok = simd.and_m64s(
        valid_mask(simd, u00, zero, inf),
        valid_mask(simd, u11, zero, inf),
    );
    if !all_true(simd, ok) {
        return Err(RslabError::NumericallyRankDeficient);
    }

    for c in 0..nrhs {
        let b0 = load_lanes(simd, |q| b[q * sb + c * 2]);
        let b1 = load_lanes(simd, |q| b[q * sb + c * 2 + 1]);
        let y0 = simd.select_f64s(swap, b1, b0);
        let y1 = simd.select_f64s(swap, b0, b1);
        let z1 = simd.mul_add_e_f64s(simd.neg_f64s(l10), y0, y1);
        let x1 = simd.div_f64s(z1, u11);
        let x0 = simd.div_f64s(simd.mul_add_e_f64s(simd.neg_f64s(u01), x1, y0), u00);
        store_lanes(simd, x0, |q, v| out[q * sb + c * 2] = v);
        store_lanes(simd, x1, |q, v| out[q * sb + c * 2 + 1] = v);
    }
    Ok(())
}

#[inline(always)]
fn swap_pivot_rows<S: Simd, const N: usize>(
    simd: S,
    p: S::f64s,
    kk: usize,
    cols: &mut [[S::f64s; N]],
) {
    for i in kk + 1..N {
        let swap = simd.equal_f64s(p, simd.splat_f64s(i as f64));
        for c in cols.iter_mut() {
            let (u, v) = (c[kk], c[i]);
            c[kk] = simd.select_f64s(swap, v, u);
            c[i] = simd.select_f64s(swap, u, v);
        }
    }
}

#[inline(always)]
fn eliminate_rows<S: Simd, const N: usize>(
    simd: S,
    l: &[S::f64s; N],
    kk: usize,
    cols: &mut [[S::f64s; N]],
) {
    for c in cols.iter_mut() {
        let neg_u = simd.neg_f64s(c[kk]);
        for i in kk + 1..N {
            c[i] = simd.mul_add_e_f64s(l[i], neg_u, c[i]);
        }
    }
}

#[inline(always)]
fn solve_lanes<S: Simd, const N: usize, const K: usize>(
    simd: S,
    a: &[f64],
    b: &[f64],
    nrhs: usize,
    out: &mut [f64],
) -> Result<(), RslabError> {
    let (sa, sb) = (N * N, N * nrhs);
    let zero = simd.splat_f64s(0.0);
    let one = simd.splat_f64s(1.0);
    let inf = simd.splat_f64s(f64::INFINITY);
    let mut ok = simd.greater_than_f64s(one, zero);
    let keep_l = nrhs > K;

    let mut col = [[zero; N]; N];
    for i in 0..N {
        for (j, cj) in col.iter_mut().enumerate() {
            cj[i] = load_lanes(simd, |q| a[q * sa + i * N + j]);
        }
    }

    let first_k = nrhs.min(K);
    let mut x = [[zero; N]; K];
    for (c, xc) in x.iter_mut().enumerate().take(first_k) {
        for (i, xi) in xc.iter_mut().enumerate() {
            *xi = load_lanes(simd, |q| b[q * sb + c * N + i]);
        }
    }

    let mut piv_rows = [zero; N];
    for kk in 0..N {
        let mut best = simd.abs_f64s(col[kk][kk]);
        let mut p = simd.splat_f64s(kk as f64);
        for (i, &entry) in col[kk].iter().enumerate().skip(kk + 1) {
            let v = simd.abs_f64s(entry);
            let gt = simd.greater_than_f64s(v, best);
            best = simd.select_f64s(gt, v, best);
            p = simd.select_f64s(gt, simd.splat_f64s(i as f64), p);
        }
        if keep_l {
            piv_rows[kk] = p;
        }
        let col_start = if keep_l { 0 } else { kk };
        swap_pivot_rows(simd, p, kk, &mut col[col_start..]);
        swap_pivot_rows(simd, p, kk, &mut x[..first_k]);
        let piv = col[kk][kk];
        ok = simd.and_m64s(ok, valid_mask(simd, piv, zero, inf));
        let mut l = [zero; N];
        let inv = simd.div_f64s(one, piv);
        if N > DENSE_BATCH_MAX_K && kk + 2 < N && all_true(simd, valid_mask(simd, inv, zero, inf)) {
            for i in kk + 1..N {
                let li = simd.mul_f64s(col[kk][i], inv);
                l[i] = li;
                if keep_l {
                    col[kk][i] = li;
                }
            }
        } else {
            for i in kk + 1..N {
                let li = simd.div_f64s(col[kk][i], piv);
                l[i] = li;
                if keep_l {
                    col[kk][i] = li;
                }
            }
        }
        eliminate_rows(simd, &l, kk, &mut col[kk + 1..]);
        eliminate_rows(simd, &l, kk, &mut x[..first_k]);
    }

    if !all_true(simd, ok) {
        return Err(RslabError::NumericallyRankDeficient);
    }

    back_substitute_lanes::<S, N>(simd, &col, &mut x[..first_k], sb, 0, out);

    let mut c0 = first_k;
    while c0 < nrhs {
        let take = (nrhs - c0).min(K);
        for (c_local, xc) in x.iter_mut().enumerate().take(take) {
            let c = c0 + c_local;
            for (i, xi) in xc.iter_mut().enumerate() {
                *xi = load_lanes(simd, |q| b[q * sb + c * N + i]);
            }
        }
        for kk in 0..N {
            swap_pivot_rows(simd, piv_rows[kk], kk, &mut x[..take]);
            eliminate_rows(simd, &col[kk], kk, &mut x[..take]);
        }
        back_substitute_lanes::<S, N>(simd, &col, &mut x[..take], sb, c0, out);
        c0 += take;
    }

    Ok(())
}

#[inline(always)]
fn run_batch_n<S: Simd, const N: usize>(
    simd: S,
    a: &[f64],
    b: &[f64],
    nrhs: usize,
    count: usize,
    out: &mut [f64],
) -> Result<usize, RslabError> {
    let lanes = S::F64_LANES;
    let (sa, sb) = (N * N, N * nrhs);
    let mut done = 0usize;
    if nrhs == 1 {
        while done + lanes <= count {
            solve_lanes::<S, N, 1>(
                simd,
                &a[done * sa..],
                &b[done * sb..],
                1,
                &mut out[done * sb..],
            )?;
            done += lanes;
        }
    } else {
        while done + lanes <= count {
            solve_lanes::<S, N, DENSE_BATCH_MAX_K>(
                simd,
                &a[done * sa..],
                &b[done * sb..],
                nrhs,
                &mut out[done * sb..],
            )?;
            done += lanes;
        }
    }
    Ok(done)
}

struct BatchDispatch<'a> {
    a: &'a [f64],
    b: &'a [f64],
    n: usize,
    nrhs: usize,
    count: usize,
    out: &'a mut [f64],
}

impl WithSimd for BatchDispatch<'_> {
    type Output = Result<usize, RslabError>;
    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let lanes = S::F64_LANES;
        if lanes <= 1 || self.count < lanes || self.n == 0 || self.n > DENSE_BATCH_MAX_N {
            return Ok(0);
        }
        let (a, b, nrhs, count, out) = (self.a, self.b, self.nrhs, self.count, self.out);
        match self.n {
            1 => {
                let mut done = 0usize;
                while done + lanes <= count {
                    solve_lanes_1(
                        simd,
                        &a[done..],
                        &b[done * nrhs..],
                        nrhs,
                        &mut out[done * nrhs..],
                    )?;
                    done += lanes;
                }
                Ok(done)
            }
            2 => {
                let sb = 2 * nrhs;
                let sa = 2 * 2;
                let mut done = 0usize;
                while done + lanes <= count {
                    solve_lanes_2(
                        simd,
                        &a[done * sa..],
                        &b[done * sb..],
                        nrhs,
                        &mut out[done * sb..],
                    )?;
                    done += lanes;
                }
                Ok(done)
            }
            3 => run_batch_n::<S, 3>(simd, a, b, nrhs, count, out),
            4 => run_batch_n::<S, 4>(simd, a, b, nrhs, count, out),
            5 => run_batch_n::<S, 5>(simd, a, b, nrhs, count, out),
            6 => run_batch_n::<S, 6>(simd, a, b, nrhs, count, out),
            7 => run_batch_n::<S, 7>(simd, a, b, nrhs, count, out),
            8 => run_batch_n::<S, 8>(simd, a, b, nrhs, count, out),
            9 => run_batch_n::<S, 9>(simd, a, b, nrhs, count, out),
            10 => run_batch_n::<S, 10>(simd, a, b, nrhs, count, out),
            11 => run_batch_n::<S, 11>(simd, a, b, nrhs, count, out),
            12 => run_batch_n::<S, 12>(simd, a, b, nrhs, count, out),
            13 => run_batch_n::<S, 13>(simd, a, b, nrhs, count, out),
            14 => run_batch_n::<S, 14>(simd, a, b, nrhs, count, out),
            15 => run_batch_n::<S, 15>(simd, a, b, nrhs, count, out),
            16 => run_batch_n::<S, 16>(simd, a, b, nrhs, count, out),
            _ => Ok(0),
        }
    }
}

/// Required `f64` scratch length for [`solve_batch_into`].
pub const fn solve_batch_scratch_len(n: usize, nrhs: usize) -> usize {
    solve_dense_scratch_len(n, nrhs)
}

/// Solve `count` independent `n x n` `f64` linear systems laid back to back.
///
/// `a` holds `count` row-major `n x n` matrices back to back. `b` holds `count`
/// column-major `n x nrhs` blocks back to back (`nrhs` vectors of length `n`
/// per system), and `out` receives the solutions in the same layout. The
/// caller lends `scratch` of length at least
/// [`solve_batch_scratch_len(n, nrhs)`](solve_batch_scratch_len), so this
/// function performs zero heap allocations and never enters `rspool`.
///
/// For orders up to [`DENSE_BATCH_MAX_N`], groups of systems run in parallel
/// across SIMD lanes (8 on AVX-512, 4 on AVX2, 2 on SSE2/NEON). Returns
/// [`RslabError::NumericallyRankDeficient`] if any system has a zero or
/// non-finite pivot.
pub fn solve_batch_into(
    a: &[f64],
    b: &[f64],
    n: usize,
    nrhs: usize,
    count: usize,
    out: &mut [f64],
    scratch: &mut [f64],
) -> Result<(), RslabError> {
    let (sa, sb) = (n * n, n * nrhs);
    check_len(a.len(), count * sa)?;
    check_len(b.len(), count * sb)?;
    check_len(out.len(), count * sb)?;
    check_min_len(scratch.len(), solve_batch_scratch_len(n, nrhs))?;
    if count == 0 || n == 0 {
        return Ok(());
    }
    let done = if n <= DENSE_BATCH_MAX_N {
        Arch::new().dispatch(BatchDispatch {
            a,
            b,
            n,
            nrhs,
            count,
            out,
        })?
    } else {
        0
    };
    for c in done..count {
        solve_dense_many_into(
            &a[c * sa..(c + 1) * sa],
            &b[c * sb..(c + 1) * sb],
            n,
            nrhs,
            &mut out[c * sb..(c + 1) * sb],
            scratch,
        )?;
    }
    Ok(())
}
