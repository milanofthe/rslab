//! The finite roots of a dense regular pencil `M + s N`: `det(M + s N) = 0`.

use num_complex::Complex;

use super::small::{check, Schur};
use crate::constants::{
    BALANCE_GAIN, PENCIL_BANDS_MAX, PENCIL_BAND_RANGE, PENCIL_COUNT_SPAN, PENCIL_SHIFTS,
};
use crate::dense::eig::{normalize, ComplexLu};
use crate::error::RslabError;

type C = Complex<f64>;

/// A finite root `s` of a pencil `M + s N`, with its right and left vectors
/// where asked for: `(M + s N) v = 0`, `y^T (M + s N) = 0`, scaled to
/// `y^T N v = 1`, so that the root moves by `-y^T (dM + s dN) v` under a
/// perturbation of the pencil.
#[derive(Clone, Debug)]
pub struct PencilRoot {
    pub s: C,
    pub vectors: Option<(Vec<C>, Vec<C>)>,
}

fn check_square(len: usize, d: usize) -> Result<(), RslabError> {
    match d.checked_mul(d) {
        Some(expected) => check(len, expected),
        None => Err(RslabError::DimensionMismatch {
            expected: usize::MAX,
            got: len,
        }),
    }
}

/// `ln |det A|` of a `d x d` row-major matrix by elimination with partial
/// pivoting, `-inf` where a pivot is zero, `DimensionMismatch` where `a`
/// has another length.
pub fn log_abs_det(a: &[C], d: usize) -> Result<f64, RslabError> {
    check_square(a.len(), d)?;
    let mut a = a.to_vec();
    let mut sum = 0.0;
    for k in 0..d {
        let p = (k..d)
            .max_by(|&i, &j| a[i * d + k].norm().total_cmp(&a[j * d + k].norm()))
            .unwrap_or(k);
        if p != k {
            for j in 0..d {
                a.swap(k * d + j, p * d + j);
            }
        }
        let pivot = a[k * d + k];
        if pivot.norm() == 0.0 {
            return Ok(f64::NEG_INFINITY);
        }
        sum += pivot.norm().ln();
        for i in k + 1..d {
            let f = a[i * d + k] / pivot;
            for j in k..d {
                let u = a[k * d + j];
                a[i * d + j] -= f * u;
            }
        }
    }
    Ok(sum)
}

fn row_scaled(a: &[C], b: &[C], d: usize) -> (Vec<C>, Vec<C>, Vec<f64>) {
    let (mut a, mut b) = (a.to_vec(), b.to_vec());
    let scale = (a.chunks_mut(d).zip(b.chunks_mut(d)))
        .map(|(a, b)| {
            let largest = a.iter().map(|v| v.norm()).fold(0.0, f64::max);
            if largest == 0.0 {
                return 1.0;
            }
            a.iter_mut().for_each(|v| *v /= largest);
            b.iter_mut().for_each(|v| *v /= largest);
            1.0 / largest
        })
        .collect();
    (a, b, scale)
}

fn bilinear(y: &[C], a: &[C], v: &[C], d: usize) -> C {
    (0..d)
        .map(|i| y[i] * (0..d).map(|j| a[i * d + j] * v[j]).sum::<C>())
        .sum()
}

/// The finite roots of the regular pencil `M + s N` (`m`, `n` both `d x d`
/// row-major) of modulus below `root_max`, the larger taken as infinite.
///
/// Their number is the slope of `ln |det(M + s N)|` in `ln s` between
/// `root_max` and `PENCIL_COUNT_SPAN` times it on the positive real axis
/// (the determinant is `c prod (s - s_i)`). The roots come from bands of
/// shift-and-invert reductions `(M + sigma N)^-1 N`, each balanced (LAPACK's
/// `gebal`) and reduced to Schur form: a band resolves the roots whose
/// `mu` is within `PENCIL_BAND_RANGE` of its largest, the next shift lies
/// past them, a shift the pencil is singular at moves by `PENCIL_SHIFTS`
/// times the larger of the shift and `|M| / |N|`. Each root is refined to the
/// two-sided Rayleigh quotient `-y^T M v / y^T N v` of the pencil itself, its
/// band's right and left vectors `x`, `l` carried back through the shifted
/// pencil, `v = (M + sigma N)^-1 N x`, `y = (M + sigma N)^-T l`, and is
/// kept from the band that resolves it best, the one whose
/// `|sigma - s|^2 max |mu|` is least. `vectors` asks for each root's right and
/// left vectors.
pub fn pencil_roots(
    m: &[C],
    n: &[C],
    d: usize,
    root_max: f64,
    vectors: bool,
) -> Result<Vec<PencilRoot>, RslabError> {
    check_square(m.len(), d)?;
    check_square(n.len(), d)?;
    if d == 0 {
        return Ok(Vec::new());
    }
    let finite = finite_roots(m, n, d, root_max)?;
    if finite == 0 {
        return Ok(Vec::new());
    }
    let norm = |a: &[C]| a.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    let rate = norm(m) / norm(n).max(f64::MIN_POSITIVE);
    let mut cover = 0.0f64;
    let mut bands: Vec<(f64, f64)> = Vec::new();
    let mut found: Vec<(usize, PencilRoot)> = Vec::new();
    let (mut sigma, mut nudges) = (0.0f64, 0usize);
    for _ in 0..PENCIL_BANDS_MAX {
        let shifted: Vec<C> = m.iter().zip(n).map(|(a, b)| a + b * sigma).collect();
        let (shifted, rhs, rows) = row_scaled(&shifted, n, d);
        let Some(lu) = ComplexLu::factor(&shifted, d) else {
            sigma += PENCIL_SHIFTS[nudges % PENCIL_SHIFTS.len()] * sigma.abs().max(rate);
            nudges += 1;
            continue;
        };
        let mut a = lu.solve(&rhs, d);
        let scale = balance(&mut a, d);
        let schur = Schur::new(&a, d)?;
        let mu = schur.eigenvalues();
        let band = Band {
            d,
            lu: &lu,
            rhs: &rhs,
            rows: &rows,
            balance: &scale,
        };
        let mumax = mu.iter().map(|m| m.norm()).fold(0.0_f64, f64::max);
        let radius = match mumax > 0.0 {
            true => 1.0 / (2.0 * PENCIL_BAND_RANGE * mumax),
            false => f64::INFINITY,
        };
        let mut largest: Vec<usize> = (0..d).collect();
        largest.sort_by(|&a, &b| mu[b].norm().total_cmp(&mu[a].norm()));
        for &i in largest.iter().take(finite) {
            let s = C::new(sigma, 0.0) - C::new(1.0, 0.0) / mu[i];
            if !(s.re.is_finite() && s.im.is_finite()) || s.norm() >= root_max {
                continue;
            }
            let root = match schur.eigenvectors(i) {
                Some((v, l)) => band.refined(m, n, s, v, l),
                None => PencilRoot { s, vectors: None },
            };
            found.push((bands.len(), root));
        }
        bands.push((sigma, mumax));
        cover = cover.max(radius - sigma.abs());
        if cover >= root_max {
            break;
        }
        sigma = -2.0 * cover.max(sigma.abs());
    }
    if cover < root_max {
        rsprobe::warn!("pencil roots: the roots above |s| = {cover:.3e} are not resolved");
    }
    let owner = |s: C| {
        let err = |&(sigma, mumax): &(f64, f64)| (C::new(sigma, 0.0) - s).norm_sqr() * mumax;
        (0..bands.len()).min_by(|&a, &b| err(&bands[a]).total_cmp(&err(&bands[b])))
    };
    Ok((found.into_iter())
        .filter(|(band, root)| owner(root.s) == Some(*band))
        .map(|(_, root)| PencilRoot {
            vectors: root.vectors.filter(|_| vectors),
            ..root
        })
        .collect())
}

struct Band<'a> {
    d: usize,
    lu: &'a ComplexLu,
    rhs: &'a [C],
    rows: &'a [f64],
    balance: &'a [f64],
}

impl Band<'_> {
    fn refined(&self, m: &[C], n: &[C], s: C, v: Vec<C>, l: Vec<C>) -> PencilRoot {
        let Band {
            d,
            lu,
            rhs,
            rows,
            balance,
        } = *self;
        let v: Vec<C> = v.iter().zip(balance).map(|(&x, &k)| x * k).collect();
        let nv: Vec<C> = (0..d)
            .map(|i| (0..d).map(|j| rhs[i * d + j] * v[j]).sum())
            .collect();
        let mut v = lu.solve(&nv, 1);
        normalize(&mut v);
        let l: Vec<C> = l.iter().zip(balance).map(|(&x, &k)| x / k).collect();
        let mut y = lu.solve_transpose(&l, 1);
        y.iter_mut().zip(rows).for_each(|(x, &r)| *x *= r);
        let norm = bilinear(&y, n, &v, d);
        let q = -bilinear(&y, m, &v, d) / norm;
        match q.re.is_finite() && q.im.is_finite() {
            true => {
                y.iter_mut().for_each(|x| *x /= norm);
                PencilRoot {
                    s: q,
                    vectors: Some((v, y)),
                }
            }
            false => PencilRoot { s, vectors: None },
        }
    }
}

fn finite_roots(m: &[C], n: &[C], d: usize, root_max: f64) -> Result<usize, RslabError> {
    let log_det = |r: f64| -> Result<f64, RslabError> {
        let a: Vec<C> = m.iter().zip(n).map(|(a, b)| a + b * r).collect();
        log_abs_det(&a, d)
    };
    let (near, far) = (root_max, root_max * PENCIL_COUNT_SPAN);
    let slope = (log_det(far)? - log_det(near)?) / PENCIL_COUNT_SPAN.ln();
    if !slope.is_finite() {
        return Err(RslabError::NumericallyRankDeficient);
    }
    Ok(slope.round().clamp(0.0, d as f64) as usize)
}

fn balance(a: &mut [C], n: usize) -> Vec<f64> {
    let mut d = vec![1.0f64; n];
    let radix = 2.0f64;
    let sqrdx = radix * radix;
    let mut done = false;
    while !done {
        done = true;
        for i in 0..n {
            let (mut c, mut r) = (0.0f64, 0.0f64);
            for j in (0..n).filter(|&j| j != i) {
                c += a[j * n + i].norm();
                r += a[i * n + j].norm();
            }
            if c == 0.0 || r == 0.0 {
                continue;
            }
            let s = c + r;
            let mut f = 1.0f64;
            while c < r / radix {
                f *= radix;
                c *= sqrdx;
            }
            while c > r * radix {
                f /= radix;
                c /= sqrdx;
            }
            if (c + r) / f < BALANCE_GAIN * s {
                done = false;
                d[i] *= f;
                for j in 0..n {
                    a[i * n + j] /= f;
                    a[j * n + i] *= f;
                }
            }
        }
    }
    d
}
