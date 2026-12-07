//! The low-rank block against its dense form.

use num_complex::Complex;

use super::LowRank;
use crate::dense::mat::Mat;
use crate::dense::svd::jacobi_svd;
use crate::dense::tests::{difference, norm, on_every_scalar, product, random, Sample};
use crate::error::RslabError;
use crate::test_constants::LAPACK_THRESHOLD;
use crate::test_xorshift::Rng;

/// `U V^T` as a dense matrix.
fn dense<T: Sample>(block: &LowRank<T>) -> Mat<T> {
    let (m, n, k) = (block.rows(), block.cols(), block.rank());
    let (u, v) = (block.u(), block.v());
    Mat::from_fn(m, n, |i, j| {
        (0..k).fold(T::zero(), |s, c| s + u[c * m + i] * v[c * n + j])
    })
}

fn block<T: Sample>(m: usize, n: usize, k: usize, rng: &mut Rng) -> LowRank<T> {
    let (u, v) = (random::<T>(m, k, rng), random::<T>(n, k, rng));
    LowRank::new(m, n, k, u.col_major().to_vec(), v.col_major().to_vec())
        .expect("factors of matching sizes")
}

/// The rounding a block of these sizes is reproduced to, over its norm.
fn rounding<T: Sample>(m: usize, n: usize) -> f64 {
    LAPACK_THRESHOLD * m.max(n) as f64 * T::U
}

fn a_sum_of_dependent_blocks_truncates_to_its_rank_on<T: Sample>() {
    let mut rng = Rng(23);
    let (m, n, k) = (50, 40, 4);
    let first: LowRank<T> = block(m, n, k, &mut rng);
    let mut sum = first.clone();
    sum.add(T::from_real(2.0), &first)
        .expect("blocks of one shape");
    assert_eq!(sum.rank(), 2 * k);
    let exact = dense(&sum);
    sum.truncate(rounding::<T>(m, n)).expect("finite factors");
    assert_eq!(sum.rank(), k, "three times a block of rank {k}");
    let error = difference(&dense(&sum), &exact);
    assert!(
        error <= rounding::<T>(m, n) * norm(&exact),
        "{error:e} over {:e}",
        norm(&exact)
    );
}

#[test]
fn a_sum_of_dependent_blocks_truncates_to_its_rank() {
    on_every_scalar!(a_sum_of_dependent_blocks_truncates_to_its_rank_on);
}

fn a_truncation_errs_by_its_tolerance_at_most_on<T: Sample>() {
    let mut rng = Rng(29);
    let (m, n, k) = (36, 28, 10);
    // columns that decay by a decade each: singular values across the tolerances
    let decay = |a: Mat<T>| {
        Mat::from_fn(a.rows(), k, |i, j| {
            a[(i, j)] * T::from_real(10f64.powi(-(j as i32)))
        })
    };
    let (u, v) = (decay(random(m, k, &mut rng)), random::<T>(n, k, &mut rng));
    let full = LowRank::new(m, n, k, u.col_major().to_vec(), v.col_major().to_vec())
        .expect("factors of matching sizes");
    let exact = dense(&full);
    let largest = jacobi_svd(exact.as_ref()).expect("a finite matrix").s[0];
    let mut last = k;
    for tol in [1e-6, 1e-4, 1e-2] {
        let mut cut = full.clone();
        cut.truncate(tol).expect("finite factors");
        assert!(
            cut.rank() < last,
            "rank {} at tolerance {tol:e} after {last}",
            cut.rank()
        );
        last = cut.rank();
        // the dropped singular values are below tol times the largest each, k of them at most
        let bound = (k as f64).sqrt() * tol * largest + rounding::<T>(m, n) * norm(&exact);
        let error = difference(&dense(&cut), &exact);
        assert!(
            error <= bound,
            "tolerance {tol:e}: {error:e} above {bound:e}"
        );
    }
}

#[test]
fn a_truncation_errs_by_its_tolerance_at_most() {
    on_every_scalar!(a_truncation_errs_by_its_tolerance_at_most_on);
}

fn a_block_applies_as_its_dense_form_on<T: Sample>() {
    let mut rng = Rng(31);
    let (m, n, k, s) = (17, 21, 5, 3);
    let lr: LowRank<T> = block(m, n, k, &mut rng);
    let (x, y0): (Mat<T>, Mat<T>) = (random(n, s, &mut rng), random(m, s, &mut rng));
    let alpha = T::sample(&mut rng);
    let mut y = y0.col_major().to_vec();
    lr.apply(alpha, x.col_major(), &mut y, s)
        .expect("vectors of matching sizes");
    let ax = product(&dense(&lr), &x, false);
    let exact = Mat::from_fn(m, s, |i, j| y0[(i, j)] + alpha * ax[(i, j)]);
    let scale = norm(&y0) + alpha.magnitude() * norm(&dense(&lr)) * norm(&x);
    let error = difference(&Mat::from_col_major(m, s, y), &exact);
    assert!(
        error <= rounding::<T>(m, n) * scale,
        "{error:e} over {scale:e}"
    );
}

#[test]
fn a_block_applies_as_its_dense_form() {
    on_every_scalar!(a_block_applies_as_its_dense_form_on);
}

#[test]
fn a_block_of_rank_zero_stays_zero() {
    let mut zero = LowRank::<f64>::zero(5, 7);
    zero.truncate(0.0).expect("nothing to truncate");
    assert_eq!((zero.rows(), zero.cols(), zero.rank()), (5, 7, 0));
    let mut y = vec![1.0; 5];
    zero.apply(1.0, &[1.0; 7], &mut y, 1)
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
    assert!(mismatch(a.apply(1.0, &[0.0; 4], &mut [0.0; 2], 1)));
}
