//! The dense kernels of the hierarchical matrices against the test ratios
//! of LAPACK's test suite: a residual over the norm of the data, the
//! dimension and the unit roundoff stays below
//! [`LAPACK_THRESHOLD`](crate::test_constants::LAPACK_THRESHOLD). Every
//! test runs on the four scalar types ([`Sample`], [`on_every_scalar`]).

use num_complex::Complex;

use crate::constants::JACOBI_SWEEPS;
use crate::dense::lu::Lu;
use crate::dense::mat::{gemm, norm, Mat, MatRef};
use crate::dense::qr::{Bound, Qr};
use crate::dense::svd::jacobi_svd;
use crate::dense::{least_squares, qr_triangle, svd, Svd};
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

fn product_of_views<T: Sample>() {
    let mut rng = Rng::new(7);
    let (m, k, n) = (13, 9, 11);
    let (a, b_transposed, before): (Mat<T>, Mat<T>, Mat<T>) = (
        random(m, k, &mut rng),
        random(n, k, &mut rng),
        random(m, n, &mut rng),
    );
    let beta = T::sample(&mut rng);
    let b = b_transposed.as_ref().t().to_mat();
    let ab = triple_sum(&a, &b);
    let bound = LAPACK_THRESHOLD
        * k as f64
        * T::UNIT_ROUNDOFF
        * frobenius(&a)
        * frobenius(&b)
        * beta.magnitude().max(1.0);
    for keep in [false, true] {
        let mut c = before.clone();
        gemm(
            c.as_mut(),
            keep,
            a.as_ref(),
            b_transposed.as_ref().t(),
            beta,
        );
        let kept = |i, j| if keep { before[(i, j)] } else { T::zero() };
        let exact = Mat::from_fn(m, n, |i, j| beta * ab[(i, j)] + kept(i, j));
        let error = distance(&c, &exact);
        assert!(error <= bound, "keep {keep}: {error:e} above {bound:e}");
    }
}

#[test]
fn the_product_of_views_is_the_triple_sum() {
    on_every_scalar!(product_of_views);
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

fn qr_ratios<T: Sample>() {
    let mut rng = Rng::new(11);
    for (m, k) in [(40, 12), (12, 12), (9, 20)] {
        let mut a: Mat<T> = random(m, k, &mut rng);
        let zero_from_its_diagonal = 3;
        a.col_mut(zero_from_its_diagonal)[zero_from_its_diagonal..].fill(T::zero());
        let qr = Qr::of(a.clone());
        let (q, r) = (q_of(&qr), qr.r());
        let rank = m.min(k);
        assert_eq!((q.rows(), q.cols(), r.rows(), r.cols()), (m, rank, rank, k));
        let below_the_diagonal = (0..k).flat_map(|j| (j + 1..rank).map(move |i| (i, j)));
        assert!(
            below_the_diagonal.into_iter().all(|at| r[at] == T::zero()),
            "R is upper triangular"
        );
        let scale = m.max(k) as f64 * T::UNIT_ROUNDOFF * frobenius(&a);
        let residual = distance(&triple_sum(&q, &r), &a) / scale;
        let orthogonality = off_orthonormal(&q) / (m as f64 * T::UNIT_ROUNDOFF);
        assert!(
            residual <= LAPACK_THRESHOLD,
            "{m} x {k}: |A - Q R| ratio {residual}"
        );
        assert!(
            orthogonality <= LAPACK_THRESHOLD,
            "{m} x {k}: |Q^H Q - I| ratio {orthogonality}"
        );
    }
}

#[test]
fn the_qr_reproduces_the_matrix_with_orthonormal_columns() {
    on_every_scalar!(qr_ratios);
}

fn svd_ratios<T: Sample>() {
    let mut rng = Rng::new(13);
    for (m, n) in [(30, 12), (12, 12), (8, 17)] {
        let a: Mat<T> = random(m, n, &mut rng);
        let svd = jacobi_svd(a.as_ref()).expect("a finite matrix");
        let rank = m.min(n);
        assert_eq!(
            (svd.u.cols(), svd.v.cols(), svd.s.len()),
            (rank, rank, rank)
        );
        assert!(
            svd.s.windows(2).all(|s| s[0] >= s[1]),
            "descending: {:?}",
            svd.s
        );
        let scaled = Mat::from_fn(m, rank, |i, j| svd.u[(i, j)] * T::from_real(svd.s[j]));
        let dim = m.max(n) as f64;
        let scale = dim * T::UNIT_ROUNDOFF * frobenius(&a);
        let residual = distance(&triple_sum(&scaled, &adjoint(&svd.v)), &a) / scale;
        assert!(
            residual <= LAPACK_THRESHOLD,
            "{m} x {n}: |A - U S V^H| ratio {residual}"
        );
        for (name, q) in [("U", &svd.u), ("V", &svd.v)] {
            let orthogonality = off_orthonormal(q) / (dim * T::UNIT_ROUNDOFF);
            assert!(
                orthogonality <= LAPACK_THRESHOLD,
                "{m} x {n}: |{name}^H {name} - I| ratio {orthogonality}"
            );
        }
    }
}

#[test]
fn the_svd_reproduces_the_matrix_with_orthonormal_factors() {
    on_every_scalar!(svd_ratios);
}

fn given_singular_values<T: Sample>() {
    let mut rng = Rng::new(17);
    let (m, n): (usize, usize) = (24, 10);
    let given: Vec<f64> = (0..n).map(|j| 10f64.powi(-(j as i32))).collect();
    let a: Mat<T> = of_singular_values(m, &given, &mut rng);
    let svd = jacobi_svd(a.as_ref()).expect("a finite matrix");
    let weyl_of_the_backward_error = LAPACK_THRESHOLD * m as f64 * T::UNIT_ROUNDOFF * given[0];
    for (found, exact) in svd.s.iter().zip(&given) {
        let error = (found - exact).abs();
        assert!(
            error <= weyl_of_the_backward_error,
            "{found:e} for {exact:e}: off by {error:e}"
        );
    }
}

fn pivoted_qr_to_a_tolerance<T: Sample>() {
    let mut rng = Rng::new(23);
    let (m, n): (usize, usize) = (24, 10);
    let given: Vec<f64> = (0..n).map(|j| 10f64.powi(-(j as i32))).collect();
    let a: Mat<T> = of_singular_values(m, &given, &mut rng);
    let largest_column = (0..n).map(|j| norm(a.col(j))).fold(0.0, f64::max);
    let rounding = LAPACK_THRESHOLD * m as f64 * T::UNIT_ROUNDOFF * frobenius(&a);
    for tol in [1e-1, 1e-3] {
        let qr = Qr::pivoted(a.clone(), Bound::Relative(tol));
        let (q, r) = (q_of(&qr), qr.r());
        assert!(qr.rank() < n, "tolerance {tol:e} keeps every column");
        assert!(
            qr.remainder() <= tol * largest_column,
            "tolerance {tol:e}: a remainder of {:e}",
            qr.remainder()
        );
        let error = distance(&triple_sum(&q, &r), &a);
        assert!(
            error <= qr.remainder() + rounding,
            "tolerance {tol:e}: |A - Q R| is {error:e}, the remainder {:e}",
            qr.remainder()
        );
        let orthogonality = off_orthonormal(&q) / (m as f64 * T::UNIT_ROUNDOFF);
        assert!(
            orthogonality <= LAPACK_THRESHOLD,
            "tolerance {tol:e}: |Q^H Q - I| ratio {orthogonality}"
        );
    }
    let all = Qr::pivoted(a.clone(), Bound::Relative(0.0));
    let error = distance(&triple_sum(&q_of(&all), &all.r()), &a);
    assert!(
        error <= rounding,
        "without a tolerance: |A - Q R| is {error:e}"
    );
}

#[test]
fn the_pivoted_qr_ends_at_its_tolerance() {
    on_every_scalar!(pivoted_qr_to_a_tolerance);
}

#[test]
fn the_svd_finds_given_singular_values() {
    on_every_scalar!(given_singular_values);
}

#[test]
fn the_svd_of_a_matrix_that_is_not_finite_does_not_converge() {
    let mut a: Mat<f64> = random(6, 4, &mut Rng::new(19));
    a[(2, 1)] = f64::NAN;
    assert!(matches!(
        jacobi_svd(a.as_ref()),
        Err(RslabError::NotConverged {
            iterations: JACOBI_SWEEPS
        })
    ));
}

fn solve_ratios<T: Sample>() {
    let mut rng = Rng::new(37);
    for n in [1, 5, 16, 17, 40, 97, 300] {
        let a: Mat<T> = random(n, n, &mut rng);
        let lu = Lu::factor(a.clone(), 0.0).expect("a regular matrix");
        let b: Mat<T> = random(n, 3, &mut rng);
        let scale = |x: &Mat<T>| n as f64 * T::UNIT_ROUNDOFF * frobenius(&a) * frobenius(x);
        let mut x = b.clone();
        lu.solve(x.as_mut());
        let residual = distance(&triple_sum(&a, &x), &b) / scale(&x);
        assert!(
            residual <= LAPACK_THRESHOLD,
            "order {n}: |A x - b| ratio {residual}"
        );
        let mut y = b.clone();
        lu.solve_transposed(y.as_mut());
        let transposed = a.as_ref().t().to_mat();
        let residual = distance(&triple_sum(&transposed, &y), &b) / scale(&y);
        assert!(
            residual <= LAPACK_THRESHOLD,
            "order {n}: |A^T y - b| ratio {residual}"
        );
    }
}

#[test]
fn the_lu_solves_with_the_matrix_and_its_transpose() {
    on_every_scalar!(solve_ratios);
}

fn pivoted_rows<T: Sample>() {
    let n = 40;
    let reversed: Mat<T> = Mat::from_fn(n, n, |i, j| {
        if i + j == n - 1 {
            T::of(1.0 + i as f64, 0.0)
        } else {
            T::zero()
        }
    });
    let lu = Lu::factor(reversed.clone(), 0.0).expect("a regular matrix");
    let mut x: Mat<T> = Mat::from_fn(n, 1, |i, _| T::of(1.0 + i as f64, 0.0));
    lu.solve(x.as_mut());
    assert!(
        (0..n).all(|i| x[(i, 0)] == T::one()),
        "a permuted diagonal solves exactly"
    );
}

#[test]
fn a_zero_diagonal_is_pivoted() {
    on_every_scalar!(pivoted_rows);
}

#[test]
fn a_pivot_at_the_floor_or_not_finite_ends_the_lu() {
    let singular = Mat::from_fn(20, 20, |i, j| ((i + 1) * (j + 1)) as f64);
    assert!(Lu::factor(singular, 0.0).is_none(), "a matrix of rank one");
    let smallest = 1e-3;
    let diagonal = Mat::from_fn(
        3,
        3,
        |i, j| if i == j { [1.0, smallest, 1.0][i] } else { 0.0 },
    );
    assert!(
        Lu::factor(diagonal.clone(), smallest / 2.0).is_some(),
        "a floor below every pivot"
    );
    assert!(
        Lu::factor(diagonal, smallest).is_none(),
        "a pivot equal to the floor"
    );
    let mut not_finite: Mat<f64> = Mat::identity(3);
    not_finite[(1, 1)] = f64::NAN;
    assert!(Lu::factor(not_finite.clone(), 0.0).is_none());
    assert!(Lu::factor_raising(not_finite, smallest).is_none());
}

#[test]
fn a_pivot_below_the_floor_is_raised() {
    let floor = 0.5;
    let diagonal =
        |entries: [f64; 3]| Mat::from_fn(3, 3, |i, j| if i == j { entries[i] } else { 0.0 });
    let (lu, raised) =
        Lu::factor_raising(diagonal([2.0, 0.0, -0.25]), floor).expect("raised pivots");
    assert_eq!(raised, 2);
    let mut x = Mat::from_fn(3, 1, |_, _| 1.0);
    lu.solve(x.as_mut());
    assert_eq!(x.col_major(), [0.5, 1.0 / floor, -1.0 / floor]);
    let (_, raised) = Lu::factor_raising(diagonal([2.0, 1.0, -1.0]), floor).expect("regular");
    assert_eq!(raised, 0);
    assert!(
        Lu::factor_raising(diagonal([2.0, 0.0, 1.0]), 0.0).is_none(),
        "no floor to raise to"
    );
}

fn flat<T: Scalar>(a: &Mat<T>) -> Vec<T> {
    a.as_ref().t().to_mat().col_major().to_vec()
}

fn unflat<T: Scalar>(a: &[T], rows: usize, cols: usize) -> Mat<T> {
    MatRef::from_col_major(a, cols, rows).t().to_mat()
}

fn triangle_ratios<T: Sample>() {
    let mut rng = Rng::new(41);
    for (m, k) in [(40, 12), (12, 12), (9, 20)] {
        let a: Mat<T> = random(m, k, &mut rng);
        let rank = m.min(k);
        let r = unflat(
            &qr_triangle(&flat(&a), m, k).expect("an m x k matrix"),
            rank,
            k,
        );
        let below_the_diagonal = (0..k).flat_map(|j| (j + 1..rank).map(move |i| (i, j)));
        assert!(
            below_the_diagonal.into_iter().all(|at| r[at] == T::zero()),
            "R is upper triangular"
        );
        let scale = m as f64 * T::UNIT_ROUNDOFF * frobenius(&a) * frobenius(&a);
        let gram = distance(&triple_sum(&adjoint(&r), &r), &triple_sum(&adjoint(&a), &a)) / scale;
        assert!(
            gram <= LAPACK_THRESHOLD,
            "{m} x {k}: |R^H R - A^H A| ratio {gram}"
        );
    }
}

#[test]
fn the_triangle_of_the_qr_has_the_gram_matrix_of_the_matrix() {
    on_every_scalar!(triangle_ratios);
}

fn normal_equations_ratio<T: Sample>(a: &Mat<T>, x: &Mat<T>, b: &Mat<T>) -> f64 {
    let ax = triple_sum(a, x);
    let residual = Mat::from_fn(b.rows(), b.cols(), |i, j| b[(i, j)] - ax[(i, j)]);
    let dim = a.rows().max(a.cols()) as f64;
    frobenius(&triple_sum(&adjoint(a), &residual))
        / (dim * T::UNIT_ROUNDOFF * frobenius(a) * (frobenius(a) * frobenius(x) + frobenius(b)))
}

fn least_squares_ratios<T: Sample>() {
    let mut rng = Rng::new(43);
    for (m, k) in [(40, 12), (12, 12)] {
        let (a, b): (Mat<T>, Mat<T>) = (random(m, k, &mut rng), random(m, 3, &mut rng));
        let x = unflat(
            &least_squares(&flat(&a), m, k, &flat(&b), 3).expect("an m x k system"),
            k,
            3,
        );
        let ratio = normal_equations_ratio(&a, &x, &b);
        assert!(
            ratio <= LAPACK_THRESHOLD,
            "{m} x {k}: |A^H (B - A X)| ratio {ratio}"
        );
    }
}

#[test]
fn the_least_squares_solution_solves_the_normal_equations() {
    on_every_scalar!(least_squares_ratios);
}

fn least_norm_ratios<T: Sample>() {
    let mut rng = Rng::new(47);
    let (m, k, zero) = (30, 8, 5);
    let full: Mat<T> = random(m, k, &mut rng);
    let a = Mat::from_fn(m, k + 1, |i, j| match j.cmp(&zero) {
        std::cmp::Ordering::Less => full[(i, j)],
        std::cmp::Ordering::Equal => T::zero(),
        std::cmp::Ordering::Greater => full[(i, j - 1)],
    });
    let b: Mat<T> = random(m, 2, &mut rng);
    let x = unflat(
        &least_squares(&flat(&a), m, k + 1, &flat(&b), 2).expect("a system with a zero column"),
        k + 1,
        2,
    );
    let without = unflat(
        &least_squares(&flat(&full), m, k, &flat(&b), 2).expect("a full rank system"),
        k,
        2,
    );
    assert!(
        (0..2).all(|c| x[(zero, c)] == T::zero()),
        "nothing at the zero column"
    );
    let rest = Mat::from_fn(k, 2, |i, c| x[(if i < zero { i } else { i + 1 }, c)]);
    let scale = m as f64 * T::UNIT_ROUNDOFF * frobenius(&without);
    let condition = {
        let s = jacobi_svd(full.as_ref()).expect("a finite matrix").s;
        s[0] / s[k - 1]
    };
    let difference = distance(&rest, &without) / (scale * condition);
    assert!(
        difference <= LAPACK_THRESHOLD,
        "the least norm solution differs from that without the zero column by a ratio {difference}"
    );
    let (wide, rhs): (Mat<T>, Mat<T>) = (random(6, 15, &mut rng), random(6, 1, &mut rng));
    let x = unflat(
        &least_squares(&flat(&wide), 6, 15, &flat(&rhs), 1).expect("a wide system"),
        15,
        1,
    );
    let ratio = normal_equations_ratio(
        &adjoint(&wide),
        &unflat(
            &least_squares(&flat(&adjoint(&wide)), 15, 6, &flat(&x), 1).expect("its adjoint"),
            6,
            1,
        ),
        &x,
    );
    assert!(
        ratio <= LAPACK_THRESHOLD,
        "the solution of a wide system lies in the range of the adjoint: ratio {ratio}"
    );
}

#[test]
fn a_rank_deficient_system_has_the_solution_of_least_norm() {
    on_every_scalar!(least_norm_ratios);
}

fn row_major_svd<T: Sample>() {
    let mut rng = Rng::new(53);
    for (m, n) in [(14, 6), (5, 9)] {
        let a: Mat<T> = random(m, n, &mut rng);
        let r = m.min(n);
        let Svd { u, s, v } = svd(&flat(&a), m, n).expect("a finite matrix");
        let (u, v) = (unflat(&u, m, r), unflat(&v, n, r));
        let scaled = Mat::from_fn(m, r, |i, j| u[(i, j)] * T::from_real(s[j]));
        let residual = distance(&triple_sum(&scaled, &adjoint(&v)), &a)
            / (m.max(n) as f64 * T::UNIT_ROUNDOFF * frobenius(&a));
        assert!(
            residual <= LAPACK_THRESHOLD,
            "{m} x {n}: |A - U S V^H| ratio {residual}"
        );
    }
}

#[test]
fn the_row_major_svd_reproduces_the_matrix() {
    on_every_scalar!(row_major_svd);
}

#[test]
fn a_general_matrix_of_another_size_is_refused() {
    let refused = |result: Result<(), RslabError>| {
        matches!(
            result,
            Err(RslabError::DimensionMismatch {
                expected: 6,
                got: 5
            })
        )
    };
    assert!(refused(qr_triangle(&[1.0; 5], 2, 3).map(drop)));
    assert!(refused(svd(&[1.0; 5], 3, 2).map(drop)));
    assert!(refused(
        least_squares(&[1.0; 5], 3, 2, &[1.0; 3], 1).map(drop)
    ));
}
