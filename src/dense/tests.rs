//! The dense kernels of the hierarchical matrices against the test ratios
//! of LAPACK's test suite. Every test runs on the four scalar types.

use num_complex::Complex;

use crate::constants::JACOBI_SWEEPS;
use crate::dense::lu::Lu;
use crate::dense::mat::{gemm, norm, Mat, MatRef};
use crate::dense::qr::{Bound, Qr};
use crate::dense::svd::dense_svd;
use crate::dense::{least_squares, log_abs_det, pencil_roots, qr_triangle, svd, Svd};
use crate::error::RslabError;
use crate::rng::Rng;
use crate::scalar::Scalar;
use crate::test_constants::{LAPACK_THRESHOLD, U32, U64};

pub(crate) trait Sample: Scalar {
    const UNIT_ROUNDOFF: f64;
    fn of(re: f64, im: f64) -> Self;
    fn sample(rng: &mut Rng) -> Self {
        Self::of(rng.range(-0.5, 0.5), rng.range(-0.5, 0.5))
    }
}

impl Sample for f64 {
    const UNIT_ROUNDOFF: f64 = U64;
    fn of(re: f64, _: f64) -> Self {
        re
    }
}

impl Sample for f32 {
    const UNIT_ROUNDOFF: f64 = U32;
    fn of(re: f64, _: f64) -> Self {
        re as f32
    }
}

impl Sample for Complex<f64> {
    const UNIT_ROUNDOFF: f64 = U64;
    fn of(re: f64, im: f64) -> Self {
        Complex::new(re, im)
    }
}

impl Sample for Complex<f32> {
    const UNIT_ROUNDOFF: f64 = U32;
    fn of(re: f64, im: f64) -> Self {
        Complex::new(re as f32, im as f32)
    }
}

macro_rules! on_every_scalar {
    ($body:ident) => {
        $body::<f64>();
        $body::<f32>();
        $body::<Complex<f64>>();
        $body::<Complex<f32>>();
    };
}
pub(crate) use on_every_scalar;

pub(crate) fn random<T: Sample>(rows: usize, cols: usize, rng: &mut Rng) -> Mat<T> {
    Mat::from_fn(rows, cols, |_, _| T::sample(rng))
}

pub(crate) fn frobenius<T: Scalar>(a: &Mat<T>) -> f64 {
    a.col_major()
        .iter()
        .map(|x| x.magnitude_sq())
        .sum::<f64>()
        .sqrt()
}

pub(crate) fn adjoint<T: Scalar>(a: &Mat<T>) -> Mat<T> {
    Mat::from_fn(a.cols(), a.rows(), |i, j| a[(j, i)].conj())
}

pub(crate) fn triple_sum<T: Scalar>(a: &Mat<T>, b: &Mat<T>) -> Mat<T> {
    assert_eq!(a.cols(), b.rows());
    Mat::from_fn(a.rows(), b.cols(), |i, j| {
        (0..b.rows()).fold(T::zero(), |s, k| s + a[(i, k)] * b[(k, j)])
    })
}

pub(crate) fn distance<T: Scalar>(a: &Mat<T>, b: &Mat<T>) -> f64 {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    frobenius(&Mat::from_fn(a.rows(), a.cols(), |i, j| {
        a[(i, j)] - b[(i, j)]
    }))
}

fn off_orthonormal<T: Scalar>(q: &Mat<T>) -> f64 {
    distance(&triple_sum(&adjoint(q), q), &Mat::identity(q.cols()))
}

fn q_of<T: Sample>(qr: &Qr<T>) -> Mat<T> {
    qr.q_times(Mat::identity(qr.rank()).as_ref())
}

fn of_singular_values<T: Sample>(m: usize, given: &[f64], rng: &mut Rng) -> Mat<T> {
    let n = given.len();
    let left = q_of(&Qr::of(random::<T>(m, n, rng)));
    let right = q_of(&Qr::of(random::<T>(n, n, rng)));
    let scaled = Mat::from_fn(m, n, |i, j| left[(i, j)] * T::from_real(given[j]));
    triple_sum(&scaled, &adjoint(&right))
}

fn decade_matrix<T: Sample>(m: usize, n: usize, rng: &mut Rng) -> (Mat<T>, Vec<f64>) {
    let given: Vec<f64> = (0..n).map(|j| 10f64.powi(-(j as i32))).collect();
    (of_singular_values(m, &given, rng), given)
}

fn flat<T: Scalar>(a: &Mat<T>) -> Vec<T> {
    a.as_ref().t().to_mat().col_major().to_vec()
}

fn unflat<T: Scalar>(a: &[T], rows: usize, cols: usize) -> Mat<T> {
    MatRef::from_col_major(a, cols, rows).t().to_mat()
}

fn normal_equations_ratio<T: Sample>(a: &Mat<T>, x: &Mat<T>, b: &Mat<T>) -> f64 {
    let ax = triple_sum(a, x);
    let residual = Mat::from_fn(b.rows(), b.cols(), |i, j| b[(i, j)] - ax[(i, j)]);
    let dim = a.rows().max(a.cols()) as f64;
    frobenius(&triple_sum(&adjoint(a), &residual))
        / (dim * T::UNIT_ROUNDOFF * frobenius(a) * (frobenius(a) * frobenius(x) + frobenius(b)))
}

fn gemm_and_qr_ratios<T: Sample>() {
    let mut rng = Rng::new(7);
    let (m, k, n) = (13, 9, 11);
    let (a, bt, before): (Mat<T>, Mat<T>, Mat<T>) = (
        random(m, k, &mut rng),
        random(n, k, &mut rng),
        random(m, n, &mut rng),
    );
    let beta = T::sample(&mut rng);
    let b = bt.as_ref().t().to_mat();
    let ab = triple_sum(&a, &b);
    let bound = LAPACK_THRESHOLD
        * k as f64
        * T::UNIT_ROUNDOFF
        * frobenius(&a)
        * frobenius(&b)
        * beta.magnitude().max(1.0);
    for keep in [false, true] {
        let mut c = before.clone();
        gemm(c.as_mut(), keep, a.as_ref(), bt.as_ref().t(), beta);
        let exact = Mat::from_fn(m, n, |i, j| {
            beta * ab[(i, j)] + if keep { before[(i, j)] } else { T::zero() }
        });
        assert!(distance(&c, &exact) <= bound);
    }

    for (m, k) in [(40, 12), (12, 12), (9, 20), (96, 72), (48, 48), (30, 64)] {
        let mut a: Mat<T> = random(m, k, &mut rng);
        a.col_mut(3)[3..].fill(T::zero());
        let qr = Qr::of(a.clone());
        let (q, r) = (q_of(&qr), qr.r());
        let rank = m.min(k);
        assert_eq!((q.rows(), q.cols(), r.rows(), r.cols()), (m, rank, rank, k));
        assert!((0..k)
            .flat_map(|j| (j + 1..rank).map(move |i| (i, j)))
            .all(|at| r[at] == T::zero()));
        let scale = m.max(k) as f64 * T::UNIT_ROUNDOFF * frobenius(&a);
        assert!(distance(&triple_sum(&q, &r), &a) / scale <= LAPACK_THRESHOLD);
        assert!(off_orthonormal(&q) / (m as f64 * T::UNIT_ROUNDOFF) <= LAPACK_THRESHOLD);

        let rt = unflat(&qr_triangle(&flat(&a), m, k).unwrap(), rank, k);
        assert!((0..k)
            .flat_map(|j| (j + 1..rank).map(move |i| (i, j)))
            .all(|at| rt[at] == T::zero()));
        let gscale = m as f64 * T::UNIT_ROUNDOFF * frobenius(&a) * frobenius(&a);
        assert!(
            distance(
                &triple_sum(&adjoint(&rt), &rt),
                &triple_sum(&adjoint(&a), &a)
            ) / gscale
                <= LAPACK_THRESHOLD
        );
    }

    for (m, n) in [(24, 10), (72, 48), (96, 72)] {
        let (a, _) = decade_matrix::<T>(m, n, &mut rng);
        let largest_col = (0..n).map(|j| norm(a.col(j))).fold(0.0, f64::max);
        let rounding = LAPACK_THRESHOLD * m as f64 * T::UNIT_ROUNDOFF * frobenius(&a);
        for tol in [1e-1, 1e-3] {
            let qr = Qr::pivoted(a.clone(), Bound::Relative(tol));
            let (q, r) = (q_of(&qr), qr.r());
            assert!(qr.rank() < n && qr.remainder() <= tol * largest_col);
            assert!(distance(&triple_sum(&q, &r), &a) <= qr.remainder() + rounding);
            assert!(off_orthonormal(&q) / (m as f64 * T::UNIT_ROUNDOFF) <= LAPACK_THRESHOLD);
        }
        let all = Qr::pivoted(a.clone(), Bound::Relative(0.0));
        assert!(distance(&triple_sum(&q_of(&all), &all.r()), &a) <= rounding);
    }
}

fn svd_and_least_squares_ratios<T: Sample>() {
    let mut rng = Rng::new(13);
    for (m, n) in [
        (30, 12),
        (12, 12),
        (8, 17),
        (50, 36),
        (80, 68),
        (90, 28),
        (28, 52),
    ] {
        let a: Mat<T> = random(m, n, &mut rng);
        let s = dense_svd(a.as_ref()).unwrap();
        let rank = m.min(n);
        assert_eq!((s.u.cols(), s.v.cols(), s.s.len()), (rank, rank, rank));
        assert!(s.s.windows(2).all(|w| w[0] >= w[1]));
        let scaled = Mat::from_fn(m, rank, |i, j| s.u[(i, j)] * T::from_real(s.s[j]));
        let dim = m.max(n) as f64;
        assert!(
            distance(&triple_sum(&scaled, &adjoint(&s.v)), &a)
                / (dim * T::UNIT_ROUNDOFF * frobenius(&a))
                <= LAPACK_THRESHOLD
        );
        for q in [&s.u, &s.v] {
            assert!(off_orthonormal(q) / (dim * T::UNIT_ROUNDOFF) <= LAPACK_THRESHOLD);
        }

        let Svd { u, s: sv, v } = svd(&flat(&a), m, n).unwrap();
        let (um, vm) = (unflat(&u, m, rank), unflat(&v, n, rank));
        let sc = Mat::from_fn(m, rank, |i, j| um[(i, j)] * T::from_real(sv[j]));
        assert!(
            distance(&triple_sum(&sc, &adjoint(&vm)), &a)
                / (dim * T::UNIT_ROUNDOFF * frobenius(&a))
                <= LAPACK_THRESHOLD
        );
    }

    let (m, n) = (24, 10);
    let (a, given) = decade_matrix::<T>(m, n, &mut rng);
    let s = dense_svd(a.as_ref()).unwrap();
    let weyl = LAPACK_THRESHOLD * m as f64 * T::UNIT_ROUNDOFF * given[0];
    assert!(s.s.iter().zip(&given).all(|(f, e)| (f - e).abs() <= weyl));

    for (m, k) in [(40, 12), (12, 12)] {
        let (a, b): (Mat<T>, Mat<T>) = (random(m, k, &mut rng), random(m, 3, &mut rng));
        let x = unflat(&least_squares(&flat(&a), m, k, &flat(&b), 3).unwrap(), k, 3);
        assert!(normal_equations_ratio(&a, &x, &b) <= LAPACK_THRESHOLD);
    }

    let (m, k, zero) = (30, 8, 5);
    let full: Mat<T> = random(m, k, &mut rng);
    let az = Mat::from_fn(m, k + 1, |i, j| match j.cmp(&zero) {
        std::cmp::Ordering::Less => full[(i, j)],
        std::cmp::Ordering::Equal => T::zero(),
        std::cmp::Ordering::Greater => full[(i, j - 1)],
    });
    let b: Mat<T> = random(m, 2, &mut rng);
    let x = unflat(
        &least_squares(&flat(&az), m, k + 1, &flat(&b), 2).unwrap(),
        k + 1,
        2,
    );
    let without = unflat(
        &least_squares(&flat(&full), m, k, &flat(&b), 2).unwrap(),
        k,
        2,
    );
    assert!((0..2).all(|c| x[(zero, c)] == T::zero()));
    let rest = Mat::from_fn(k, 2, |i, c| x[(if i < zero { i } else { i + 1 }, c)]);
    let sv = dense_svd(full.as_ref()).unwrap().s;
    let cond = sv[0] / sv[k - 1];
    assert!(
        distance(&rest, &without) / (m as f64 * T::UNIT_ROUNDOFF * frobenius(&without) * cond)
            <= LAPACK_THRESHOLD
    );

    let (wide, rhs): (Mat<T>, Mat<T>) = (random(6, 15, &mut rng), random(6, 1, &mut rng));
    let xw = unflat(
        &least_squares(&flat(&wide), 6, 15, &flat(&rhs), 1).unwrap(),
        15,
        1,
    );
    let adj = adjoint(&wide);
    let proj = unflat(
        &least_squares(&flat(&adj), 15, 6, &flat(&xw), 1).unwrap(),
        6,
        1,
    );
    assert!(normal_equations_ratio(&adj, &proj, &xw) <= LAPACK_THRESHOLD);
}

fn dense_lu_ratios<T: Sample>() {
    let mut rng = Rng::new(37);
    for n in [1, 5, 16, 17, 40, 97, 300] {
        let a: Mat<T> = random(n, n, &mut rng);
        let lu = Lu::factor(a.clone(), 0.0).unwrap();
        let b: Mat<T> = random(n, 3, &mut rng);
        let scale = |x: &Mat<T>| n as f64 * T::UNIT_ROUNDOFF * frobenius(&a) * frobenius(x);
        let mut x = b.clone();
        lu.solve(x.as_mut());
        assert!(distance(&triple_sum(&a, &x), &b) / scale(&x) <= LAPACK_THRESHOLD);
        let mut y = b.clone();
        lu.solve_transposed(y.as_mut());
        assert!(
            distance(&triple_sum(&a.as_ref().t().to_mat(), &y), &b) / scale(&y) <= LAPACK_THRESHOLD
        );
    }

    let n = 40;
    let rev: Mat<T> = Mat::from_fn(n, n, |i, j| {
        if i + j == n - 1 {
            T::of(1.0 + i as f64, 0.0)
        } else {
            T::zero()
        }
    });
    let lu = Lu::factor(rev, 0.0).unwrap();
    let mut x: Mat<T> = Mat::from_fn(n, 1, |i, _| T::of(1.0 + i as f64, 0.0));
    lu.solve(x.as_mut());
    assert!((0..n).all(|i| x[(i, 0)] == T::one()));
}

#[test]
fn dense_gemm_qr_svd_lu_and_least_squares() {
    on_every_scalar!(gemm_and_qr_ratios);
    on_every_scalar!(svd_and_least_squares_ratios);
    on_every_scalar!(dense_lu_ratios);
}

#[test]
fn dense_error_and_floor_handling() {
    let mut nan_mat: Mat<f64> = random(6, 4, &mut Rng::new(19));
    nan_mat[(2, 1)] = f64::NAN;
    assert!(matches!(
        dense_svd(nan_mat.as_ref()),
        Err(RslabError::NotConverged {
            iterations: JACOBI_SWEEPS
        })
    ));

    let singular = Mat::from_fn(20, 20, |i, j| ((i + 1) * (j + 1)) as f64);
    assert!(Lu::factor(singular, 0.0).is_none());
    let diag = |e: [f64; 3]| Mat::from_fn(3, 3, |i, j| if i == j { e[i] } else { 0.0 });
    let smallest = 1e-3;
    assert!(Lu::factor(diag([1.0, smallest, 1.0]), smallest / 2.0).is_some());
    assert!(Lu::factor(diag([1.0, smallest, 1.0]), smallest).is_none());
    let mut nf: Mat<f64> = Mat::identity(3);
    nf[(1, 1)] = f64::NAN;
    assert!(Lu::factor(nf.clone(), 0.0).is_none() && Lu::factor_raising(nf, smallest).is_none());

    let floor = 0.5;
    let (lu, raised) = Lu::factor_raising(diag([2.0, 0.0, -0.25]), floor).unwrap();
    assert_eq!(raised, 2);
    let mut x = Mat::from_fn(3, 1, |_, _| 1.0);
    lu.solve(x.as_mut());
    assert_eq!(x.col_major(), [0.5, 1.0 / floor, -1.0 / floor]);
    assert_eq!(
        Lu::factor_raising(diag([2.0, 1.0, -1.0]), floor).unwrap().1,
        0
    );
    assert!(Lu::factor_raising(diag([2.0, 0.0, 1.0]), 0.0).is_none());

    let mismatch = |r: Result<(), RslabError>| {
        matches!(
            r,
            Err(RslabError::DimensionMismatch {
                expected: 6,
                got: 5
            })
        )
    };
    assert!(mismatch(qr_triangle(&[1.0; 5], 2, 3).map(drop)));
    assert!(mismatch(svd(&[1.0; 5], 3, 2).map(drop)));
    assert!(mismatch(
        least_squares(&[1.0; 5], 3, 2, &[1.0; 3], 1).map(drop)
    ));
}

#[test]
fn qr_handles_subnormal_entries() {
    fn check<T: Sample>() {
        let tiny = T::SAFE_MIN * T::EPSILON;
        let a = Mat::from_col_major(
            3,
            2,
            vec![
                T::of(tiny, -tiny),
                T::of(1.0, -0.5),
                T::of(0.25, 0.75),
                T::of(tiny, 0.0),
                T::of(0.0, tiny),
                T::of(-tiny, tiny),
            ],
        );
        let qr = Qr::of(a.clone());
        let r = qr.r();
        assert!(r.col_major().iter().all(|v| v.is_finite()));
        let recon = qr.q_times(r.as_ref());
        assert!(recon.col_major().iter().all(|v| v.is_finite()));
        let residual = norm(
            &recon
                .col_major()
                .iter()
                .zip(a.col_major())
                .map(|(&p, &q)| p - q)
                .collect::<Vec<_>>(),
        );
        assert!(residual <= LAPACK_THRESHOLD * T::UNIT_ROUNDOFF * norm(a.col_major()));
    }
    on_every_scalar!(check);
}

#[test]
fn rank_deficient_least_squares_filters_noise_singular_values() {
    fn check<T: Sample>() {
        let mut rng = Rng::new(41);
        let given = [1.0, 0.5, 0.25, 2.0 * T::EPSILON, 0.0, 0.0];
        let s_min = given[2];

        let tall: Mat<T> = of_singular_values(10, &given, &mut rng);
        let b_tall: Mat<T> = random(10, 2, &mut rng);
        let x_tall = unflat(
            &least_squares(&flat(&tall), 10, 6, &flat(&b_tall), 2).unwrap(),
            6,
            2,
        );
        assert!(normal_equations_ratio(&tall, &x_tall, &b_tall) <= LAPACK_THRESHOLD);
        let tall_bound =
            (1.0 + LAPACK_THRESHOLD * 10.0 * T::UNIT_ROUNDOFF) * frobenius(&b_tall) / s_min;
        assert!(frobenius(&x_tall) <= tall_bound);

        let wide = adjoint(&tall);
        let b_wide: Mat<T> = random(6, 2, &mut rng);
        let x_wide = unflat(
            &least_squares(&flat(&wide), 6, 10, &flat(&b_wide), 2).unwrap(),
            10,
            2,
        );
        assert!(normal_equations_ratio(&wide, &x_wide, &b_wide) <= LAPACK_THRESHOLD);
        let wide_bound =
            (1.0 + LAPACK_THRESHOLD * 10.0 * T::UNIT_ROUNDOFF) * frobenius(&b_wide) / s_min;
        assert!(frobenius(&x_wide) <= wide_bound);

        let zeros = vec![T::zero(); 12];
        let rhs: Mat<T> = random(4, 2, &mut rng);
        let x_zero = least_squares(&zeros, 4, 3, &flat(&rhs), 2).unwrap();
        assert!(x_zero.iter().all(|&v| v == T::zero()));
    }
    on_every_scalar!(check);
}

#[test]
fn svd_zero_singular_values_keep_orthonormal_factors() {
    fn check_matrix<T: Sample>(a: &Mat<T>) {
        let (m, n) = (a.rows(), a.cols());
        let rank = m.min(n);
        let s = dense_svd(a.as_ref()).unwrap();
        assert_eq!(
            (s.u.rows(), s.u.cols(), s.v.rows(), s.v.cols(), s.s.len()),
            (m, rank, n, rank, rank)
        );
        assert!(s.s.windows(2).all(|w| w[0] >= w[1]));
        let dim = m.max(n) as f64;
        for q in [&s.u, &s.v] {
            assert!(off_orthonormal(q) / (dim * T::UNIT_ROUNDOFF) <= LAPACK_THRESHOLD);
        }
        let scaled = Mat::from_fn(m, rank, |i, j| s.u[(i, j)] * T::from_real(s.s[j]));
        let recon = triple_sum(&scaled, &adjoint(&s.v));
        let scale = frobenius(a);
        if scale == 0.0 {
            assert_eq!(distance(&recon, a), 0.0);
        } else {
            assert!(distance(&recon, a) / (dim * T::UNIT_ROUNDOFF * scale) <= LAPACK_THRESHOLD);
        }
    }

    fn check<T: Sample>() {
        let mut rng = Rng::new(53);

        let mut small_tall: Mat<T> = random(10, 6, &mut rng);
        for c in 3..6 {
            small_tall.col_mut(c).fill(T::zero());
        }
        check_matrix(&small_tall);
        check_matrix(&adjoint(&small_tall));

        let mut large_tall: Mat<T> = random(24, 20, &mut rng);
        for c in 5..20 {
            large_tall.col_mut(c).fill(T::zero());
        }
        check_matrix(&large_tall);
        check_matrix(&adjoint(&large_tall));

        let small_sv = [2.0, 0.5, 0.0, 0.0, 0.0, 0.0];
        check_matrix(&of_singular_values::<T>(10, &small_sv, &mut rng));
        let mut large_sv = vec![0.0; 20];
        large_sv[0] = 3.0;
        large_sv[1] = 1.5;
        large_sv[2] = 0.5;
        check_matrix(&of_singular_values::<T>(24, &large_sv, &mut rng));

        check_matrix(&Mat::<T>::zeros(6, 4));
        check_matrix(&Mat::<T>::zeros(24, 20));
        check_matrix(&Mat::<T>::zeros(4, 6));
    }
    on_every_scalar!(check);
}

#[test]
fn roots_validate_slice_lengths() {
    let one = Complex::new(1.0, 0.0);
    let root_max = 1e6;
    assert!(matches!(
        log_abs_det(&[one; 3], 2),
        Err(RslabError::DimensionMismatch {
            expected: 4,
            got: 3
        })
    ));
    assert!(matches!(
        log_abs_det(&[one; 5], 2),
        Err(RslabError::DimensionMismatch {
            expected: 4,
            got: 5
        })
    ));
    assert_eq!(log_abs_det(&[], 0).unwrap(), 0.0);

    assert!(matches!(
        pencil_roots(&[one; 3], &[one; 4], 2, root_max, false),
        Err(RslabError::DimensionMismatch {
            expected: 4,
            got: 3
        })
    ));
    assert!(matches!(
        pencil_roots(&[one; 4], &[one; 2], 2, root_max, false),
        Err(RslabError::DimensionMismatch {
            expected: 4,
            got: 2
        })
    ));
    assert!(pencil_roots(&[], &[], 0, root_max, false)
        .unwrap()
        .is_empty());
}

#[test]
fn public_gemm_views_handle_layouts_submatrices_and_conjugation() {
    let i = Complex::new(0.0, 1.0);
    let a = [i, Complex::new(2.0, 0.0), Complex::new(3.0, 0.0), i];
    let b = [
        Complex::new(0.0, 0.0),
        i,
        Complex::new(1.0, 0.0),
        Complex::new(0.0, 0.0),
    ];
    let mut out = [Complex::new(10.0, 0.0); 4];
    crate::dense::gemm(
        crate::dense::MatMut::from_col_major(&mut out, 4, 1).sub(1, 2, 0, 1),
        false,
        crate::dense::MatRef::from_col_major(&a, 2, 2).t(),
        crate::dense::MatRef::from_col_major(&b, 4, 1).sub(1, 2, 0, 1),
        Complex::new(1.0, 0.0),
    );
    assert_eq!(out[0], Complex::new(10.0, 0.0));
    assert_eq!(out[1], Complex::new(1.0, 0.0));
    assert_eq!(out[2], Complex::new(0.0, 4.0));
    assert_eq!(out[3], Complex::new(10.0, 0.0));

    crate::dense::gemm_conj(
        crate::dense::MatMut::from_col_major(&mut out, 4, 1).sub(1, 2, 0, 1),
        true,
        crate::dense::MatRef::from_col_major(&a, 2, 2),
        crate::dense::MatRef::from_col_major(&b, 4, 1).sub(1, 2, 0, 1),
        Complex::new(1.0, 0.0),
    );
    assert_eq!(out[1], Complex::new(5.0, 0.0));
    assert_eq!(out[2], Complex::new(0.0, 5.0));

    let rm_a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let cm_b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
    let mut rm_c = [0.0; 4];
    crate::dense::gemm(
        crate::dense::MatMut::from_row_major(&mut rm_c, 2, 2),
        false,
        crate::dense::MatRef::from_row_major(&rm_a, 2, 3),
        crate::dense::MatRef::from_col_major(&cm_b, 3, 2),
        1.0,
    );
    assert_eq!(rm_c, [50.0, 68.0, 122.0, 167.0]);
}
