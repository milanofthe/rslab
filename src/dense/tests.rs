//! The dense kernels of the hierarchical matrices against the test ratios
//! of LAPACK's test suite: a residual over the norm of the data, the
//! dimension and the unit roundoff stays below
//! [`LAPACK_THRESHOLD`](crate::test_constants::LAPACK_THRESHOLD).

use num_complex::Complex;

use crate::constants::JACOBI_SWEEPS;
use crate::dense::gemm_backend::GemmMode;
use crate::dense::mat::{gemm, Mat};
use crate::dense::qr::thin_qr;
use crate::dense::svd::jacobi_svd;
use crate::error::RslabError;
use crate::numeric::settings::KernelSettings;
use crate::scalar::Scalar;
use crate::test_constants::{LAPACK_THRESHOLD, U32, U64};
use crate::test_xorshift::Rng;

/// A scalar type of the tests: its unit roundoff and a random value.
pub(crate) trait Sample: Scalar {
    const U: f64;
    fn sample(rng: &mut Rng) -> Self;
}

impl Sample for f64 {
    const U: f64 = U64;
    fn sample(rng: &mut Rng) -> Self {
        rng.next_f64()
    }
}

impl Sample for f32 {
    const U: f64 = U32;
    fn sample(rng: &mut Rng) -> Self {
        rng.next_f64() as f32
    }
}

impl Sample for Complex<f64> {
    const U: f64 = U64;
    fn sample(rng: &mut Rng) -> Self {
        Complex::new(rng.next_f64(), rng.next_f64())
    }
}

impl Sample for Complex<f32> {
    const U: f64 = U32;
    fn sample(rng: &mut Rng) -> Self {
        Complex::new(rng.next_f64() as f32, rng.next_f64() as f32)
    }
}

/// Runs a test body on the four scalar types.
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

/// The Frobenius norm.
pub(crate) fn norm<T: Scalar>(a: &Mat<T>) -> f64 {
    a.col_major()
        .iter()
        .map(|x| x.magnitude_sq())
        .sum::<f64>()
        .sqrt()
}

/// `a op(b)` by the triple sum, `op` the conjugate transpose where `adjoint`.
pub(crate) fn product<T: Scalar>(a: &Mat<T>, b: &Mat<T>, adjoint: bool) -> Mat<T> {
    let (inner, cols) = if adjoint {
        (b.cols(), b.rows())
    } else {
        (b.rows(), b.cols())
    };
    assert_eq!(a.cols(), inner);
    Mat::from_fn(a.rows(), cols, |i, j| {
        (0..inner).fold(T::zero(), |s, k| {
            s + a[(i, k)] * if adjoint { b[(j, k)].conj() } else { b[(k, j)] }
        })
    })
}

pub(crate) fn difference<T: Scalar>(a: &Mat<T>, b: &Mat<T>) -> f64 {
    assert_eq!((a.rows(), a.cols()), (b.rows(), b.cols()));
    norm(&Mat::from_fn(a.rows(), a.cols(), |i, j| {
        a[(i, j)] - b[(i, j)]
    }))
}

/// `|Q^H Q - I|`.
fn off_orthonormal<T: Scalar>(q: &Mat<T>) -> f64 {
    let adjoint = Mat::from_fn(q.cols(), q.rows(), |i, j| q[(j, i)].conj());
    difference(&product(&adjoint, q, false), &Mat::identity(q.cols()))
}

fn the_product_of_views_is_the_triple_sum_on<T: Sample>() {
    let mut rng = Rng(7);
    let (m, k, n) = (13, 9, 11);
    let (a, bt, c0): (Mat<T>, Mat<T>, Mat<T>) = (
        random(m, k, &mut rng),
        random(n, k, &mut rng),
        random(m, n, &mut rng),
    );
    let mode = GemmMode::new(gemm::Parallelism::None, &KernelSettings::default());
    let beta = T::sample(&mut rng);
    let b = bt.as_ref().t().to_mat();
    let ab = product(&a, &b, false);
    let bound =
        LAPACK_THRESHOLD * k as f64 * T::U * norm(&a) * norm(&b) * beta.magnitude().max(1.0);
    for keep in [false, true] {
        let mut c = c0.clone();
        gemm(c.as_mut(), keep, a.as_ref(), bt.as_ref().t(), beta, mode);
        let exact = Mat::from_fn(m, n, |i, j| {
            beta * ab[(i, j)] + if keep { c0[(i, j)] } else { T::zero() }
        });
        assert!(
            difference(&c, &exact) <= bound,
            "keep {keep}: {:e} above {bound:e}",
            difference(&c, &exact)
        );
    }
}

#[test]
fn the_product_of_views_is_the_triple_sum() {
    on_every_scalar!(the_product_of_views_is_the_triple_sum_on);
}

fn the_qr_reproduces_the_matrix_with_orthonormal_columns_on<T: Sample>() {
    let mut rng = Rng(11);
    for (m, k) in [(40, 12), (12, 12), (9, 20)] {
        let mut a: Mat<T> = random(m, k, &mut rng);
        // a column that is zero from its diagonal entry down keeps the identity
        a.col_mut(3)[3..].fill(T::zero());
        let (q, r) = thin_qr(a.as_ref());
        let rank = m.min(k);
        assert_eq!((q.rows(), q.cols(), r.rows(), r.cols()), (m, rank, rank, k));
        assert!(
            (0..k).all(|j| (j + 1..rank).all(|i| r[(i, j)] == T::zero())),
            "R is upper triangular"
        );
        let residual =
            difference(&product(&q, &r, false), &a) / (m.max(k) as f64 * T::U * norm(&a));
        let orthogonality = off_orthonormal(&q) / (m as f64 * T::U);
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
    on_every_scalar!(the_qr_reproduces_the_matrix_with_orthonormal_columns_on);
}

fn the_svd_reproduces_the_matrix_with_orthonormal_factors_on<T: Sample>() {
    let mut rng = Rng(13);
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
        let residual = difference(&product(&scaled, &svd.v, true), &a) / (dim * T::U * norm(&a));
        assert!(
            residual <= LAPACK_THRESHOLD,
            "{m} x {n}: |A - U S V^H| ratio {residual}"
        );
        for (name, q) in [("U", &svd.u), ("V", &svd.v)] {
            let orthogonality = off_orthonormal(q) / (dim * T::U);
            assert!(
                orthogonality <= LAPACK_THRESHOLD,
                "{m} x {n}: |{name}^H {name} - I| ratio {orthogonality}"
            );
        }
    }
}

#[test]
fn the_svd_reproduces_the_matrix_with_orthonormal_factors() {
    on_every_scalar!(the_svd_reproduces_the_matrix_with_orthonormal_factors_on);
}

fn the_svd_finds_given_singular_values_on<T: Sample>() {
    let mut rng = Rng(17);
    let (m, n) = (24, 10);
    let given: Vec<f64> = (0..n).map(|j| 10f64.powi(-(j as i32))).collect();
    let (left, _) = thin_qr(random::<T>(m, n, &mut rng).as_ref());
    let (right, _) = thin_qr(random::<T>(n, n, &mut rng).as_ref());
    let scaled = Mat::from_fn(m, n, |i, j| left[(i, j)] * T::from_real(given[j]));
    let a = product(&scaled, &right, true);
    let svd = jacobi_svd(a.as_ref()).expect("a finite matrix");
    // a singular value moves by the backward error at most (Weyl)
    let bound = LAPACK_THRESHOLD * m as f64 * T::U * given[0];
    for (found, exact) in svd.s.iter().zip(&given) {
        assert!(
            (found - exact).abs() <= bound,
            "{found:e} for {exact:e}, bound {bound:e}"
        );
    }
}

#[test]
fn the_svd_finds_given_singular_values() {
    on_every_scalar!(the_svd_finds_given_singular_values_on);
}

#[test]
fn the_svd_of_a_matrix_that_is_not_finite_does_not_converge() {
    let mut a: Mat<f64> = random(6, 4, &mut Rng(19));
    a[(2, 1)] = f64::NAN;
    assert!(matches!(
        jacobi_svd(a.as_ref()),
        Err(RslabError::NotConverged {
            iterations: JACOBI_SWEEPS
        })
    ));
}
