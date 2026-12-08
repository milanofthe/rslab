//! The low-rank block and the hierarchical matrix against their dense
//! forms, on the four scalar types.

use num_complex::Complex;

use super::{BlockSource, Cluster, ClusterTree, HMatrix, LowRank};
use crate::dense::mat::Mat;
use crate::dense::svd::jacobi_svd;
use crate::dense::tests::{distance, frobenius, on_every_scalar, random, triple_sum, Sample};
use crate::error::RslabError;
use crate::numeric::krylov::LinearOperator;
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

const UNKNOWNS: usize = 240;
const LEAF: usize = 16;

fn halved(start: usize, len: usize, clusters: &mut Vec<Cluster>) {
    let at = clusters.len();
    clusters.push(Cluster {
        start,
        len,
        children: None,
    });
    if len > LEAF {
        let first = len / 2;
        let halves = (at + 1, {
            halved(start, first, clusters);
            clusters.len()
        });
        halved(start + first, len - first, clusters);
        clusters[at].children = Some(halves);
    }
}

struct Line<T> {
    at: Vec<f64>,
    tree: ClusterTree,
    spans: Vec<(f64, f64)>,
    tol: Option<f64>,
    scalar: std::marker::PhantomData<T>,
}

impl<T: Sample> Line<T> {
    fn new(tol: Option<f64>) -> Self {
        let scattered = |i: usize| (i * 7919) % UNKNOWNS;
        let at: Vec<f64> = (0..UNKNOWNS)
            .map(|i| scattered(i) as f64 / UNKNOWNS as f64)
            .collect();
        let mut order: Vec<usize> = (0..UNKNOWNS).collect();
        order.sort_by(|&i, &j| at[i].total_cmp(&at[j]));
        let mut clusters = Vec::new();
        halved(0, UNKNOWNS, &mut clusters);
        let spans = clusters
            .iter()
            .map(|c| (at[order[c.start]], at[order[c.start + c.len - 1]]))
            .collect();
        let tree = ClusterTree::new(order, clusters).expect("a tree of halves");
        Line {
            at,
            tree,
            spans,
            tol,
            scalar: std::marker::PhantomData,
        }
    }

    fn entry(&self, i: usize, j: usize) -> T {
        let (x, y) = (self.at[i], self.at[j]);
        let near = 1.0 / (1.0 + 40.0 * (x - y).abs());
        T::of((1.0 + 0.5 * x) * near, 0.3 * x * (1.0 - y) * near)
    }

    fn exact(&self) -> Mat<T> {
        Mat::from_fn(UNKNOWNS, UNKNOWNS, |i, j| self.entry(i, j))
    }
}

impl<T: Sample> BlockSource<T> for Line<T> {
    fn admissible(&self, rows: usize, cols: usize) -> bool {
        let ((a0, a1), (b0, b1)) = (self.spans[rows], self.spans[cols]);
        let apart = (b0 - a1).max(a0 - b1);
        apart > 0.0 && (a1 - a0).min(b1 - b0) <= apart
    }

    fn dense(&self, rows: &[usize], cols: &[usize], out: &mut [T]) {
        for (c, &j) in cols.iter().enumerate() {
            for (r, &i) in rows.iter().enumerate() {
                out[c * rows.len() + r] = self.entry(i, j);
            }
        }
    }

    fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<T>> {
        let tol = self.tol?;
        let block = Mat::from_fn(rows.len(), cols.len(), |r, c| self.entry(rows[r], cols[c]));
        let svd = jacobi_svd(block.as_ref()).ok()?;
        let k = svd.s.iter().take_while(|&&s| s > tol * svd.s[0]).count();
        let u = Mat::from_fn(rows.len(), k, |i, c| svd.u[(i, c)] * T::from_real(svd.s[c]));
        let v = Mat::from_fn(cols.len(), k, |i, c| svd.v[(i, c)].conj());
        Some(of_factors(&u, &v))
    }
}

fn applied<T: Sample>(h: &HMatrix<T>) -> Mat<T> {
    let n = h.n();
    let identity = Mat::<T>::identity(n);
    let mut product = vec![T::zero(); n * n];
    h.apply_block(identity.col_major(), &mut product, n);
    Mat::from_col_major(n, n, product)
}

fn operator_within_tolerance<T: Sample>() {
    for tol in [1e-2, 1e-4] {
        let line = Line::<T>::new(Some(tol));
        let h = HMatrix::build(&line.tree, &line).expect("factors of the sizes of their clusters");
        let exact = line.exact();
        let n = UNKNOWNS as f64;
        let of_the_truncated_blocks = n.sqrt() * tol * frobenius(&exact);
        let bound = of_the_truncated_blocks
            + rounding_over_the_norm::<T>(UNKNOWNS, UNKNOWNS) * frobenius(&exact);
        let error = distance(&applied(&h), &exact);
        assert!(
            error <= bound,
            "tolerance {tol:e}: {error:e} above {bound:e}"
        );
        assert!(
            h.max_rank() > 0 && h.stored() < UNKNOWNS * UNKNOWNS,
            "{} scalars, rank {}",
            h.stored(),
            h.max_rank()
        );
    }
}

#[test]
fn the_matrix_applies_as_the_operator_within_its_tolerance() {
    on_every_scalar!(operator_within_tolerance);
}

fn dense_leaves_alone<T: Sample>() {
    let line = Line::<T>::new(None);
    let h = HMatrix::build(&line.tree, &line).expect("dense leaves");
    assert_eq!((h.stored(), h.max_rank()), (UNKNOWNS * UNKNOWNS, 0));
    let exact = line.exact();
    let error = distance(&applied(&h), &exact);
    let bound = rounding_over_the_norm::<T>(UNKNOWNS, UNKNOWNS) * frobenius(&exact);
    assert!(error <= bound, "{error:e} above {bound:e}");
    let x: Vec<T> = (0..UNKNOWNS).map(|i| T::of(i as f64, 1.0)).collect();
    let (mut one, mut block) = (vec![T::zero(); UNKNOWNS], vec![T::zero(); UNKNOWNS]);
    h.apply(&x, &mut one);
    h.apply_block(&x, &mut block, 1);
    assert_eq!(one, block);
}

#[test]
fn blocks_that_do_not_compress_make_the_dense_matrix() {
    on_every_scalar!(dense_leaves_alone);
}

#[test]
fn a_tree_that_is_no_nested_partition_is_rejected() {
    let leaf = |start, len| Cluster {
        start,
        len,
        children: None,
    };
    let root = |len, children| Cluster {
        start: 0,
        len,
        children,
    };
    let rejected = |order: Vec<usize>, clusters: Vec<Cluster>| {
        matches!(
            ClusterTree::new(order, clusters),
            Err(RslabError::InvalidInput(_))
        )
    };
    assert!(ClusterTree::new(
        vec![1, 0, 2],
        vec![root(3, Some((1, 2))), leaf(0, 1), leaf(1, 2)]
    )
    .is_ok());
    assert!(rejected(vec![], vec![]), "no unknown");
    assert!(
        rejected(vec![0, 0, 2], vec![root(3, None)]),
        "an unknown twice"
    );
    assert!(
        rejected(vec![0, 1, 2], vec![root(2, None)]),
        "a root short of the unknowns"
    );
    assert!(
        rejected(
            vec![0, 1, 2],
            vec![root(3, Some((1, 2))), leaf(0, 1), leaf(2, 1)]
        ),
        "a gap between halves"
    );
    assert!(
        rejected(
            vec![0, 1, 2],
            vec![root(3, Some((1, 2))), leaf(0, 3), leaf(3, 0)]
        ),
        "an empty half"
    );
    assert!(
        rejected(vec![0, 1, 2], vec![root(3, Some((0, 1))), leaf(0, 3)]),
        "a half before its cluster"
    );
    assert!(
        rejected(vec![0, 1, 2], vec![root(3, None), leaf(0, 3)]),
        "a cluster that is no half"
    );
}

struct WrongSize;

impl BlockSource<f64> for WrongSize {
    fn admissible(&self, rows: usize, cols: usize) -> bool {
        rows != cols
    }
    fn dense(&self, _: &[usize], _: &[usize], out: &mut [f64]) {
        out.fill(1.0);
    }
    fn low_rank(&self, _: &[usize], _: &[usize]) -> Option<LowRank<f64>> {
        Some(LowRank::zero(1, 1))
    }
}

#[test]
fn factors_of_the_wrong_size_are_reported() {
    let tree = Line::<f64>::new(None).tree;
    assert!(matches!(
        HMatrix::build(&tree, &WrongSize),
        Err(RslabError::DimensionMismatch { .. })
    ));
}
