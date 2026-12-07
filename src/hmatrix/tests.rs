//! The low-rank block against its dense form, on the four scalar types.

use num_complex::Complex;

use super::LowRank;
use crate::dense::mat::Mat;
use crate::dense::svd::jacobi_svd;
use crate::dense::tests::{distance, frobenius, on_every_scalar, random, triple_sum, Sample};
use crate::error::RslabError;
use crate::test_constants::LAPACK_THRESHOLD;
use crate::test_xorshift::Rng;

fn dense<T: Sample>(block: &LowRank<T>) -> Mat<T> {
    let (m, n, k) = (block.rows(), block.cols(), block.rank());
    let (u, v) = (block.u(), block.v());
    Mat::from_fn(m, n, |i, j| {
        (0..k).fold(T::zero(), |s, c| s + u[c * m + i] * v[c * n + j])
    })
}

fn of_factors<T: Sample>(u: &Mat<T>, v: &Mat<T>) -> LowRank<T> {
    let (m, n, k) = (u.rows(), v.rows(), u.cols());
    LowRank::new(m, n, k, u.col_major().to_vec(), v.col_major().to_vec())
        .expect("factors of matching sizes")
}

fn rounding_over_the_norm<T: Sample>(m: usize, n: usize) -> f64 {
    LAPACK_THRESHOLD * m.max(n) as f64 * T::UNIT_ROUNDOFF
}

fn dependent_sum<T: Sample>() {
    let mut rng = Rng(23);
    let (m, n, k) = (50, 40, 4);
    let first: LowRank<T> = of_factors(&random(m, k, &mut rng), &random(n, k, &mut rng));
    let mut sum = first.clone();
    sum.add(T::from_real(2.0), &first)
        .expect("blocks of one shape");
    assert_eq!(sum.rank(), 2 * k);
    let exact = dense(&sum);
    sum.truncate(rounding_over_the_norm::<T>(m, n))
        .expect("finite factors");
    assert_eq!(sum.rank(), k, "three times a block of rank {k}");
    let (error, scale) = (distance(&dense(&sum), &exact), frobenius(&exact));
    assert!(
        error <= rounding_over_the_norm::<T>(m, n) * scale,
        "{error:e} over {scale:e}"
    );
}

#[test]
fn a_sum_of_dependent_blocks_truncates_to_its_rank() {
    on_every_scalar!(dependent_sum);
}

fn truncation_error<T: Sample>() {
    let mut rng = Rng(29);
    let (m, n, k) = (36, 28, 10);
    let a_decade_per_column = |a: Mat<T>| {
        Mat::from_fn(m, k, |i, j| {
            a[(i, j)] * T::from_real(10f64.powi(-(j as i32)))
        })
    };
    let full = of_factors(
        &a_decade_per_column(random(m, k, &mut rng)),
        &random::<T>(n, k, &mut rng),
    );
    let exact = dense(&full);
    let largest = jacobi_svd(exact.as_ref()).expect("a finite matrix").s[0];
    let mut rank_before = k;
    for tol in [1e-6, 1e-4, 1e-2] {
        let mut cut = full.clone();
        cut.truncate(tol).expect("finite factors");
        assert!(
            cut.rank() < rank_before,
            "rank {} at tolerance {tol:e} after {rank_before}",
            cut.rank()
        );
        rank_before = cut.rank();
        let of_k_dropped_values = (k as f64).sqrt() * tol * largest;
        let bound = of_k_dropped_values + rounding_over_the_norm::<T>(m, n) * frobenius(&exact);
        let error = distance(&dense(&cut), &exact);
        assert!(
            error <= bound,
            "tolerance {tol:e}: {error:e} above {bound:e}"
        );
    }
}

#[test]
fn a_truncation_errs_by_its_tolerance_at_most() {
    on_every_scalar!(truncation_error);
}

fn apply_add_as_dense<T: Sample>() {
    let mut rng = Rng(31);
    let (m, n, k, s) = (17, 21, 5, 3);
    let block: LowRank<T> = of_factors(&random(m, k, &mut rng), &random(n, k, &mut rng));
    let (x, before): (Mat<T>, Mat<T>) = (random(n, s, &mut rng), random(m, s, &mut rng));
    let alpha = T::sample(&mut rng);
    let mut y = before.col_major().to_vec();
    block
        .apply_add(alpha, x.col_major(), &mut y, s)
        .expect("vectors of matching sizes");
    let ax = triple_sum(&dense(&block), &x);
    let exact = Mat::from_fn(m, s, |i, j| before[(i, j)] + alpha * ax[(i, j)]);
    let scale = frobenius(&before) + alpha.magnitude() * frobenius(&dense(&block)) * frobenius(&x);
    let error = distance(&Mat::from_col_major(m, s, y), &exact);
    assert!(
        error <= rounding_over_the_norm::<T>(m, n) * scale,
        "{error:e} over {scale:e}"
    );
}

#[test]
fn a_block_applies_as_its_dense_form() {
    on_every_scalar!(apply_add_as_dense);
}

#[test]
fn a_block_of_rank_zero_stays_zero() {
    let mut zero = LowRank::<f64>::zero(5, 7);
    zero.truncate(0.0).expect("nothing to truncate");
    assert_eq!((zero.rows(), zero.cols(), zero.rank()), (5, 7, 0));
    let mut y = vec![1.0; 5];
    zero.apply_add(1.0, &[1.0; 7], &mut y, 1)
        .expect("vectors of matching sizes");
    assert_eq!(y, vec![1.0; 5]);
}

#[test]
fn sizes_that_do_not_match_are_reported() {
    let mismatch =
        |r: Result<(), RslabError>| matches!(r, Err(RslabError::DimensionMismatch { .. }));
    assert!(mismatch(
        LowRank::new(3, 4, 2, vec![0.0; 6], vec![0.0; 7]).map(|_| ())
    ));
    let mut a = LowRank::<f64>::zero(3, 4);
    assert!(mismatch(a.add(1.0, &LowRank::zero(3, 5))));
    assert!(mismatch(a.apply_add(1.0, &[0.0; 4], &mut [0.0; 2], 1)));
}
