//! The low-rank block and the hierarchical matrix against their dense
//! forms, on the four scalar types.

use num_complex::Complex;

use super::matrix::{Held, Leaf};
use super::plan::{Op, Plan};
use super::sum::Sum;
use super::{
    cross, BlockSource, Bounds, Cluster, ClusterTree, Entries, HLu, HMatrix, Halving, LowRank,
};
use crate::dense::mat::Mat;
use crate::dense::qr::Bound;
use crate::dense::svd::jacobi_svd;
use crate::dense::tests::{distance, frobenius, on_every_scalar, random, triple_sum, Sample};
use crate::error::RslabError;
use crate::numeric::krylov::LinearOperator;
use crate::numeric::krylov::{
    gmres, KrylovSettings, MixedPrecision, NoPreconditioner, Preconditioner,
};
use crate::rng::Rng;
use crate::scalar::Scalar;
use crate::scaling::Transversal;
use crate::sparse::general::GeneralCsc;
use crate::test_constants::{LAPACK_THRESHOLD, U64};
use rspool::{install, Workers};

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
    let mut rng = Rng::new(23);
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
    let mut rng = Rng::new(29);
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

fn truncation_of_a_scaled_block<T: Sample>() {
    let mut rng = Rng::new(59);
    let (m, n, k, tol) = (36, 28, 10, 1e-4);
    let u: Mat<T> = random(m, k, &mut rng);
    let u = Mat::from_fn(m, k, |i, j| {
        u[(i, j)] * T::from_real(10f64.powi(-(j as i32)))
    });
    let v: Mat<T> = random(n, k, &mut rng);
    let mut unscaled = of_factors(&u, &v);
    unscaled.truncate(tol).expect("finite factors");
    let exact = dense(&unscaled);
    let times = |a: &Mat<T>, factor: f64| {
        Mat::from_fn(a.rows(), a.cols(), |i, j| a[(i, j)] * T::from_real(factor))
    };
    for exponent in [-70, -35, 30] {
        let scale = 2f64.powi(exponent);
        for (u, v) in [(times(&u, scale), v.clone()), (u.clone(), times(&v, scale))] {
            let mut block = of_factors(&u, &v);
            block.truncate(tol).expect("finite factors");
            assert_eq!(
                block.rank(),
                unscaled.rank(),
                "the rank of the block times 2^{exponent}"
            );
            let error = distance(&times(&dense(&block), 1.0 / scale), &exact);
            let bound = rounding_over_the_norm::<T>(m, n) * frobenius(&exact);
            assert!(
                error <= bound,
                "the block times 2^{exponent}: {error:e} above {bound:e}"
            );
        }
    }
}

#[test]
fn a_truncation_does_not_depend_on_the_scale_of_the_block() {
    on_every_scalar!(truncation_of_a_scaled_block);
}

fn apply_add_as_dense<T: Sample>() {
    let mut rng = Rng::new(31);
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

type Point = [f64; 2];

struct Points<T> {
    at: Vec<Point>,
    tree: ClusterTree,
    boxes: Vec<(Point, Point)>,
    tol: Option<f64>,
    on_the_diagonal: f64,
    rows_swapped_in_pairs: bool,
    rows_from_far_away: Option<Vec<usize>>,
    matched: Option<Transversal>,
    scalar: std::marker::PhantomData<T>,
}

impl<T: Sample> Points<T> {
    fn in_order(at: Vec<Point>, order: Vec<usize>, tol: Option<f64>) -> Self {
        let mut clusters = Vec::new();
        halved(0, at.len(), &mut clusters);
        let corners = |c: &Cluster| {
            let members = order[c.start..c.start + c.len].iter().map(|&i| at[i]);
            members.fold(
                ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]),
                |(lo, hi), p| {
                    (
                        [lo[0].min(p[0]), lo[1].min(p[1])],
                        [hi[0].max(p[0]), hi[1].max(p[1])],
                    )
                },
            )
        };
        let boxes = clusters.iter().map(corners).collect();
        let tree = ClusterTree::new(order, clusters).expect("a tree of halves");
        Points {
            at,
            tree,
            boxes,
            tol,
            on_the_diagonal: 0.0,
            rows_swapped_in_pairs: false,
            rows_from_far_away: None,
            matched: None,
            scalar: std::marker::PhantomData,
        }
    }

    fn on_a_line(at: Vec<f64>, tol: Option<f64>) -> Self {
        let mut order: Vec<usize> = (0..at.len()).collect();
        order.sort_by(|&i, &j| at[i].total_cmp(&at[j]));
        Self::in_order(at.into_iter().map(|x| [x, 0.0]).collect(), order, tol)
    }

    fn scattered(tol: Option<f64>) -> Self {
        let n = 240;
        Self::on_a_line(
            (0..n).map(|i| ((i * 7919) % n) as f64 / n as f64).collect(),
            tol,
        )
    }

    fn in_pairs(tol: Option<f64>) -> Self {
        let pairs = 128;
        let dominant = 8.0;
        let of_pair = |i: usize| (((i / 2) * 7919) % pairs) as f64 / pairs as f64;
        Points {
            on_the_diagonal: dominant,
            ..Self::on_a_line((0..2 * pairs).map(of_pair).collect(), tol)
        }
    }

    fn on_a_grid(tol: Option<f64>) -> Self {
        let (edge, dominant) = (16, 8.0);
        let at = (0..edge * edge)
            .map(|p| {
                [
                    (p % edge) as f64 / edge as f64,
                    (p / edge) as f64 / edge as f64,
                ]
            })
            .collect();
        let interleaved = |p: &usize| {
            let (x, y) = (p % edge, p / edge);
            (0..usize::BITS / 2).fold(0, |z, bit| {
                z | ((x >> bit) & 1) << (2 * bit) | ((y >> bit) & 1) << (2 * bit + 1)
            })
        };
        let mut order: Vec<usize> = (0..edge * edge).collect();
        order.sort_by_key(interleaved);
        Points {
            on_the_diagonal: dominant,
            ..Self::in_order(at, order, tol)
        }
    }

    fn displaced_and_scaled(self) -> Self {
        let (n, order) = (self.n(), self.tree.order());
        let mut from = vec![0; n];
        for (p, &unknown) in order.iter().enumerate() {
            from[unknown] = order[(p + n / 2) % n];
        }
        Points {
            rows_from_far_away: Some(from),
            ..self
        }
    }

    fn n(&self) -> usize {
        self.at.len()
    }

    fn unmatched(&self, i: usize, j: usize) -> T {
        if let Some(from) = &self.rows_from_far_away {
            let scale = 2f64.powi(2 * (i % 3) as i32 - (j % 2) as i32);
            return self.of_the_points(from[i], j) * T::from_real(scale);
        }
        self.of_the_points(i, j)
    }

    fn of_the_points(&self, i: usize, j: usize) -> T {
        let row = if self.rows_swapped_in_pairs { i ^ 1 } else { i };
        if self.rows_swapped_in_pairs && row != j && row / 2 == j / 2 {
            return T::zero();
        }
        let (p, q) = (self.at[row], self.at[j]);
        let near = 1.0 / (1.0 + 40.0 * (p[0] - q[0]).hypot(p[1] - q[1]));
        let shift = if row == j { self.on_the_diagonal } else { 0.0 };
        T::of(
            (1.0 + 0.5 * p[0]) * near + shift,
            0.3 * p[0] * (1.0 - q[0]) * near,
        )
    }

    fn exact(&self) -> Mat<T> {
        Mat::from_fn(self.n(), self.n(), |i, j| self.entry(i, j))
    }
}

impl<T: Sample> Entries<T> for Points<T> {
    fn entry(&self, i: usize, j: usize) -> T {
        match &self.matched {
            Some(by) => self.unmatched(by.row_of(i), j) * T::from_real(by.scale(i, j)),
            None => self.unmatched(i, j),
        }
    }
}

impl<T: Sample> BlockSource<T> for Points<T> {
    fn admissible(&self, rows: usize, cols: usize) -> bool {
        let ((a0, a1), (b0, b1)) = (self.boxes[rows], self.boxes[cols]);
        let gap = |k: usize| (b0[k] - a1[k]).max(a0[k] - b1[k]).max(0.0);
        let across = |lo: Point, hi: Point| (hi[0] - lo[0]).hypot(hi[1] - lo[1]);
        let apart = gap(0).hypot(gap(1));
        apart > 0.0 && across(a0, a1).min(across(b0, b1)) <= apart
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
        let line = Points::<T>::scattered(Some(tol));
        let n = line.n();
        let h = HMatrix::build(&line.tree, &line).expect("factors of the sizes of their clusters");
        let exact = line.exact();
        let of_the_truncated_blocks = (n as f64).sqrt() * tol * frobenius(&exact);
        let bound = of_the_truncated_blocks + rounding_over_the_norm::<T>(n, n) * frobenius(&exact);
        let error = distance(&applied(&h), &exact);
        assert!(
            error <= bound,
            "tolerance {tol:e}: {error:e} above {bound:e}"
        );
        assert!(
            h.max_rank() > 0 && h.stored() < n * n,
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
    let line = Points::<T>::scattered(None);
    let n = line.n();
    let h = HMatrix::build(&line.tree, &line).expect("dense leaves");
    assert_eq!((h.stored(), h.max_rank()), (n * n, 0));
    let exact = line.exact();
    let error = distance(&applied(&h), &exact);
    let bound = rounding_over_the_norm::<T>(n, n) * frobenius(&exact);
    assert!(error <= bound, "{error:e} above {bound:e}");
    let x: Vec<T> = (0..n).map(|i| T::of(i as f64, 1.0)).collect();
    let (mut one, mut block) = (vec![T::zero(); n], vec![T::zero(); n]);
    h.apply(&x, &mut one);
    h.apply_block(&x, &mut block, 1);
    assert_eq!(one, block);
}

#[test]
fn blocks_that_do_not_compress_make_the_dense_matrix() {
    on_every_scalar!(dense_leaves_alone);
}

#[test]
fn the_blocks_of_a_tree_are_its_matrix() {
    let line = Points::<f64>::scattered(Some(1e-4));
    let (n, clusters) = (line.n(), line.tree.clusters());
    let blocks = line.tree.blocks(|rows, cols| line.admissible(rows, cols));
    let h = HMatrix::build(&line.tree, &line).expect("factors of the sizes of their clusters");
    assert_eq!(blocks.len(), h.leaves.len());
    let entries = |&(rows, cols, _): &(usize, usize, bool)| clusters[rows].len * clusters[cols].len;
    assert_eq!(blocks.iter().map(entries).sum::<usize>(), n * n);
    for (&(rows, cols, admissible), leaf) in blocks.iter().zip(&h.leaves) {
        assert_eq!(admissible, line.admissible(rows, cols));
        assert_eq!(admissible, matches!(leaf, Held::Full(Leaf::LowRank(_))));
    }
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

struct Constant {
    entry: f64,
    every_block_admissible: bool,
    rows_of_factors: Option<usize>,
}

impl Entries<f64> for Constant {
    fn entry(&self, _: usize, _: usize) -> f64 {
        self.entry
    }
}

impl BlockSource<f64> for Constant {
    fn admissible(&self, rows: usize, cols: usize) -> bool {
        self.every_block_admissible || rows != cols
    }

    fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<f64>> {
        Some(LowRank::zero(
            self.rows_of_factors.unwrap_or(rows.len()),
            cols.len(),
        ))
    }
}

#[test]
fn factors_of_the_wrong_size_are_reported() {
    let tree = Points::<f64>::scattered(None).tree;
    let wrong = Constant {
        entry: 1.0,
        every_block_admissible: false,
        rows_of_factors: Some(1),
    };
    assert!(matches!(
        HMatrix::build(&tree, &wrong),
        Err(RslabError::DimensionMismatch { .. })
    ));
}

fn residual<T: Sample>(h: &HMatrix<T>, lu: &impl Preconditioner<T>) -> f64 {
    let (n, columns) = (h.n(), 3);
    let b: Mat<T> = random(n, columns, &mut Rng::new(41));
    let mut x = vec![T::zero(); n * columns];
    lu.apply_block(b.col_major(), &mut x, columns, n)
        .expect("right-hand sides of the order of the matrix");
    let mut hx = vec![T::zero(); n * columns];
    h.apply_block(&x, &mut hx, columns);
    distance(&Mat::from_col_major(n, columns, hx), &b) / frobenius(&b)
}

fn rounding_of_a_solve<T: Sample>(h: &HMatrix<T>) -> f64 {
    rounding_of_a_solve_with(&applied(h))
}

fn rounding_of_a_solve_with<T: Sample>(a: &Mat<T>) -> f64 {
    let singular = jacobi_svd(a.as_ref()).expect("a finite matrix").s;
    let condition = singular[0] / singular[singular.len() - 1];
    LAPACK_THRESHOLD * a.rows() as f64 * T::UNIT_ROUNDOFF * condition
}

fn lu_without_truncation<T: Sample>() {
    let tol = Some(T::UNIT_ROUNDOFF);
    let cases = [
        ("pairs", Points::<T>::in_pairs(tol)),
        (
            "rows swapped in pairs",
            Points::<T> {
                rows_swapped_in_pairs: true,
                ..Points::in_pairs(tol)
            },
        ),
        ("grid", Points::<T>::on_a_grid(tol)),
    ];
    for (case, points) in cases {
        let h =
            HMatrix::build(&points.tree, &points).expect("factors of the sizes of their clusters");
        assert!(h.max_rank() > 0, "the factorization meets low-rank blocks");
        let lu = h.lu(0.0, 0.0).expect("a pivot in every leaf");
        let (error, bound) = (residual(&h, &lu), rounding_of_a_solve(&h));
        assert!(error <= bound, "{case}: {error:e} above {bound:e}");
    }
}

#[test]
fn the_lu_without_truncation_solves_to_rounding_also_with_a_zero_diagonal() {
    on_every_scalar!(lu_without_truncation);
}

fn matched_lu<T: Sample>() {
    let points = Points::<T>::in_pairs(Some(T::UNIT_ROUNDOFF)).displaced_and_scaled();
    let n = points.n();
    let a = points.exact();
    let (rows, cols): (Vec<usize>, Vec<usize>) = (0..n * n).map(|e| (e % n, e / n)).unzip();
    let entries = GeneralCsc::from_triplets(n, &rows, &cols, a.col_major())
        .expect("the entries of a square matrix");
    let transversal = Transversal::of(&entries).expect("an entry in every row and column");
    let from = points.rows_from_far_away.as_ref();
    for k in 0..n {
        assert_eq!(
            from.map(|from| from[transversal.row_of(k)]),
            Some(k),
            "the dominant entry of column {k} is the diagonal one of the points"
        );
    }
    let scales_differ = |of: &dyn Fn(usize) -> f64| (1..n).any(|k| of(k) != of(0));
    assert!(
        scales_differ(&|i| transversal.scale(i, 0)) && scales_differ(&|j| transversal.scale(0, j)),
        "the rows and the columns are scaled"
    );
    let matched = Points {
        matched: Some(transversal.clone()),
        ..points
    };
    let h =
        HMatrix::build(&matched.tree, &matched).expect("factors of the sizes of their clusters");
    assert!(h.max_rank() > 0, "the factorization meets low-rank blocks");
    let factors = h.lu(0.0, 0.0).expect("a pivot in every leaf");
    let solve = transversal.around(factors);
    let columns = 2 * crate::constants::SWEEP_GROUP_COLS + 1;
    let b: Mat<T> = random(n, columns, &mut Rng::new(43));
    let solved = || {
        let mut x = vec![T::zero(); n * columns];
        solve
            .apply_block(b.col_major(), &mut x, columns, n)
            .expect("right-hand sides of the order of the matrix");
        x
    };
    let x = solved();
    for threads in THREADS {
        let workers = Workers::new(threads).expect("the workers start");
        assert!(install(std::sync::Arc::new(workers), solved) == x);
    }
    let ax = triple_sum(&a, &Mat::from_col_major(n, columns, x));
    let (error, bound) = (
        distance(&ax, &b) / frobenius(&b),
        rounding_of_a_solve_with(&a),
    );
    assert!(error <= bound, "{error:e} above {bound:e}");
}

#[test]
fn the_lu_of_the_matched_form_solves_an_operator_with_displaced_rows() {
    on_every_scalar!(matched_lu);
}

fn residual_against_tolerance<T: Sample>() {
    for points in [
        Points::<T>::in_pairs(Some(T::UNIT_ROUNDOFF)),
        Points::<T>::on_a_grid(Some(T::UNIT_ROUNDOFF)),
    ] {
        let h =
            HMatrix::build(&points.tree, &points).expect("factors of the sizes of their clusters");
        let floor = rounding_of_a_solve(&h);
        let tols = [1e-1, 1e-3, 1e-5];
        let residuals: Vec<f64> = tols
            .iter()
            .map(|&tol| residual(&h, &h.lu(tol, 0.0).expect("a pivot in every leaf")))
            .collect();
        for k in 1..tols.len() {
            let half_the_order = (tols[k] / tols[k - 1]).sqrt();
            let falls = residuals[k] <= half_the_order * residuals[k - 1];
            assert!(
                falls || residuals[k] <= floor,
                "tolerances {tols:?}: residuals {residuals:?}"
            );
        }
        let coarse = h.lu(tols[0], 0.0).expect("a pivot in every leaf");
        let fine = h
            .lu(tols[tols.len() - 1], 0.0)
            .expect("a pivot in every leaf");
        assert!(coarse.stored() <= fine.stored() && coarse.max_rank() <= fine.max_rank());
    }
}

#[test]
fn the_residual_of_the_lu_falls_with_its_tolerance() {
    on_every_scalar!(residual_against_tolerance);
}

fn preconditioned_gmres<T: Sample>() {
    let line = Points::<T>::scattered(Some(T::UNIT_ROUNDOFF.sqrt()));
    let h = HMatrix::build(&line.tree, &line).expect("factors of the sizes of their clusters");
    let lu = h
        .lu(T::UNIT_ROUNDOFF.sqrt(), 0.0)
        .expect("a pivot in every leaf");
    let b: Vec<T> = (0..h.n())
        .map(|i| T::of(1.0, i as f64 / h.n() as f64))
        .collect();
    let settings = KrylovSettings::default().with_tol(T::UNIT_ROUNDOFF.sqrt());
    let plain = gmres(&h, &b, &NoPreconditioner, &settings, None)
        .expect("vectors of the order of the matrix");
    let with_lu = gmres(&h, &b, &lu, &settings, None).expect("vectors of the order of the matrix");
    assert!(with_lu.converged, "residual {:e}", with_lu.final_res);
    assert!(
        with_lu.iters < plain.iters,
        "{} iterations with the LU, {} without",
        with_lu.iters,
        plain.iters
    );
}

#[test]
fn the_lu_preconditions_gmres() {
    on_every_scalar!(preconditioned_gmres);
}

#[test]
fn a_sum_preserves_earlier_terms_when_a_partial_update_makes_it_dense() {
    let (m, n) = (24, 16);
    let mut sum = Sum::<f64>::zero(m, n);
    let bound = Bound::Absolute(0.0);
    let u = Mat::from_fn(m, 1, |i, _| i as f64);
    let v = Mat::from_fn(n, 1, |j, _| j as f64);
    sum.add(1.0, (0, 0), u.as_ref(), v.as_ref(), bound)
        .expect("finite factors");
    let eye = Mat::identity(n);
    let offset = m - n;
    sum.add(-1.0, (offset, 0), eye.as_ref(), eye.as_ref(), bound)
        .expect("finite factors");
    let mut leaf = Leaf::Dense(Mat::zeros(m, n));
    sum.add_to(&mut leaf, bound).expect("a dense leaf");
    let Leaf::Dense(entries) = leaf else {
        unreachable!()
    };
    let expected = Mat::from_fn(m, n, |i, j| {
        (i * j) as f64 - if i == offset + j { 1.0 } else { 0.0 }
    });
    assert_eq!(entries, expected);
}

fn weak_half_of_a_sum<T: Sample>() {
    let mut rng = Rng::new(53);
    let (m, one) = (12, T::one());
    let (tol, weak) = (T::UNIT_ROUNDOFF.sqrt().sqrt(), T::UNIT_ROUNDOFF.sqrt());
    let strong: [Mat<T>; 2] = [random(m, 1, &mut rng), random(m, 1, &mut rng)];
    let direction: Mat<T> = random(m, 1, &mut rng);
    let faint = [
        Mat::from_fn(m, 1, |i, _| direction[(i, 0)] * T::from_real(weak)),
        random(m, 1, &mut rng),
    ];
    let of_the_weak_half = Bound::Absolute(tol * weak);
    let mut whole = Sum::<T>::zero(2 * m, 2 * m);
    for (at, [u, v]) in [((0, 0), &strong), ((m, m), &faint)] {
        whole
            .add(one, at, u.as_ref(), v.as_ref(), of_the_weak_half)
            .expect("finite factors");
    }
    whole.settle(of_the_weak_half).expect("finite factors");
    let mut half = Sum::<T>::zero(m, m);
    half.add_part_of(&whole, (m, m), of_the_weak_half)
        .expect("finite factors");
    let passed_down = match &half {
        Sum::Factored { terms, .. } => dense(terms),
        Sum::Dense(entries) => entries.clone(),
    };
    let exact = triple_sum(&faint[0], &faint[1].as_ref().t().to_mat());
    let rounding_of_the_whole =
        LAPACK_THRESHOLD * T::UNIT_ROUNDOFF * frobenius(&strong[0]) * frobenius(&strong[1]);
    let error = distance(&passed_down, &exact);
    assert!(
        error <= tol * weak + rounding_of_the_whole,
        "the weak half is off by {error:e} of {:e}",
        frobenius(&exact)
    );
}

#[test]
fn a_sum_passes_a_weak_half_down_at_the_bound_of_that_half() {
    on_every_scalar!(weak_half_of_a_sum);
}

fn factors_of_the_lower_field<T: Sample>() {
    let grid = Points::<T>::on_a_grid(Some(T::UNIT_ROUNDOFF));
    let h = HMatrix::build(&grid.tree, &grid).expect("factors of the sizes of their clusters");
    let rounding_of_the_factors = <T::Low as Scalar>::EPSILON;
    let factors = h
        .demoted()
        .lu(rounding_of_the_factors.sqrt(), 0.0)
        .expect("a pivot in every leaf");
    let lu = MixedPrecision::new(factors);
    let b: Vec<T> = (0..h.n())
        .map(|i| T::of(1.0, i as f64 / h.n() as f64))
        .collect();
    let near_the_rounding_of_the_solve = LAPACK_THRESHOLD * h.n() as f64 * T::UNIT_ROUNDOFF;
    let settings = KrylovSettings::default().with_tol(near_the_rounding_of_the_solve);
    let solved = gmres(&h, &b, &lu, &settings, None).expect("vectors of the order of the matrix");
    assert!(solved.converged, "residual {:e}", solved.final_res);
}

#[test]
fn factors_of_the_lower_field_precondition_a_solve_in_the_higher() {
    on_every_scalar!(factors_of_the_lower_field);
}

const THREADS: [usize; 3] = [2, 4, 7];

fn solved_on<T: Sample>(threads: usize) -> Vec<T> {
    let grid = Points::<T>::on_a_grid(Some(T::UNIT_ROUNDOFF.sqrt()));
    let solved = || {
        let h = HMatrix::build(&grid.tree, &grid).expect("factors of the sizes of their clusters");
        let lu = h
            .lu(T::UNIT_ROUNDOFF.sqrt(), 0.0)
            .expect("a pivot in every leaf");
        let b: Mat<T> = random(h.n(), 1, &mut Rng::new(43));
        let mut x = vec![T::zero(); h.n()];
        lu.apply(b.col_major(), &mut x)
            .expect("a right-hand side of the order of the matrix");
        x
    };
    if threads < 2 {
        return solved();
    }
    let workers = Workers::new(threads).expect("the workers start");
    install(std::sync::Arc::new(workers), solved)
}

fn same_on_any_threads<T: Sample>() {
    let alone = solved_on::<T>(1);
    for threads in THREADS {
        assert!(
            solved_on::<T>(threads) == alone,
            "{threads} threads give other factors than one"
        );
    }
}

fn a_block_on<T: Sample>(threads: usize) -> Vec<T> {
    let grid = Points::<T>::on_a_grid(Some(T::UNIT_ROUNDOFF.sqrt()));
    let h = HMatrix::build(&grid.tree, &grid).expect("factors of the sizes of their clusters");
    let (n, columns) = (h.n(), 2 * crate::constants::SWEEP_GROUP_COLS + 1);
    let lu = h
        .into_lu(T::UNIT_ROUNDOFF.sqrt(), 0.0)
        .expect("a pivot in every leaf");
    let b: Mat<T> = random(n, columns, &mut Rng::new(47));
    let mut x = vec![T::zero(); n * columns];
    let mut solved = || {
        lu.apply_block(b.col_major(), &mut x, columns, n)
            .expect("right-hand sides of the order of the matrix")
    };
    if threads < 2 {
        solved();
    } else {
        let workers = Workers::new(threads).expect("the workers start");
        install(std::sync::Arc::new(workers), solved);
    }
    x
}

fn a_block_on_any_threads<T: Sample>() {
    let alone = a_block_on::<T>(1);
    for threads in THREADS {
        assert!(
            a_block_on::<T>(threads) == alone,
            "{threads} threads solve a block to other bits than one"
        );
    }
}

#[test]
fn a_block_of_right_hand_sides_solves_the_same_on_any_threads() {
    on_every_scalar!(a_block_on_any_threads);
}

fn factors_of_a_taken_matrix<T: Sample>() {
    let grid = Points::<T>::on_a_grid(Some(T::UNIT_ROUNDOFF.sqrt()));
    let h = HMatrix::build(&grid.tree, &grid).expect("factors of the sizes of their clusters");
    let b: Mat<T> = random(h.n(), 1, &mut Rng::new(61));
    let solved = |lu: HLu<T>| {
        let mut x = vec![T::zero(); b.rows()];
        lu.apply(b.col_major(), &mut x)
            .expect("a right-hand side of the order of the matrix");
        x
    };
    let tol = T::UNIT_ROUNDOFF.sqrt();
    let kept = solved(h.lu(tol, 0.0).expect("a pivot in every leaf"));
    let taken = solved(h.into_lu(tol, 0.0).expect("a pivot in every leaf"));
    assert!(kept == taken, "other factors where the matrix is taken");
}

#[test]
fn the_lu_in_the_memory_of_the_matrix_gives_the_same_factors() {
    on_every_scalar!(factors_of_a_taken_matrix);
}

#[test]
fn the_plan_makes_every_leaf_final_once() {
    let grid = Points::<f64>::on_a_grid(Some(U64.sqrt()));
    let h = HMatrix::build(&grid.tree, &grid).expect("factors of the sizes of their clusters");
    let plan = Plan::new(&h.nodes).expect("halves of both clusters of a split block");
    let mut made_final = vec![0; h.leaves.len()];
    let mut merges = 0;
    for op in &plan.ops {
        match *op {
            Op::Factor { leaf, .. } | Op::Solve { leaf, .. } => made_final[leaf] += 1,
            Op::Merge(_) => merges += 1,
            Op::Push(_) | Op::Product { .. } | Op::Done(_) => {}
        }
    }
    assert!(made_final.iter().all(|&times| times == 1));
    assert!(merges > 0, "no leaf takes a product of two split blocks");
}

#[test]
fn the_factors_do_not_depend_on_the_number_of_threads() {
    on_every_scalar!(same_on_any_threads);
}

#[test]
fn a_factorization_that_cannot_be_is_reported() {
    let line = Points::<f64>::scattered(None);
    let build = |source: &Constant| {
        HMatrix::build(&line.tree, source).expect("blocks of the sizes of their clusters")
    };
    let rank_one = build(&Constant {
        entry: 1.0,
        every_block_admissible: false,
        rows_of_factors: None,
    });
    assert!(matches!(
        rank_one.lu(0.0, 0.0),
        Err(RslabError::NumericallyRankDeficient)
    ));
    let floor = f64::EPSILON.sqrt();
    let raised = rank_one.lu(0.0, floor).expect("pivots raised to the floor");
    assert!(raised.raised() > 0);
    let n = line.n();
    let mut solved = vec![0.0; n];
    raised
        .apply(&vec![1.0; n], &mut solved)
        .expect("a right-hand side of the order");
    assert!(solved.iter().all(|x| x.is_finite()));
    let regular = HMatrix::build(&line.tree, &line).expect("dense leaves");
    let factors = regular.lu(0.0, floor).expect("a pivot in every leaf");
    assert_eq!(factors.raised(), 0);
    let no_dense_block = build(&Constant {
        entry: 1.0,
        every_block_admissible: true,
        rows_of_factors: None,
    });
    assert!(matches!(
        no_dense_block.lu(0.0, 0.0),
        Err(RslabError::InvalidInput(_))
    ));
    let wrong_order = line.n() + 1;
    let lu = HMatrix::build(&line.tree, &line)
        .expect("dense leaves")
        .lu(0.0, 0.0)
        .expect("a pivot in every leaf");
    let mut z = vec![0.0; wrong_order];
    let mismatch = lu.apply_block(&vec![0.0; wrong_order], &mut z, 1, wrong_order);
    assert!(matches!(
        mismatch,
        Err(RslabError::DimensionMismatch { .. })
    ));
}

fn scattered_supports(n: usize) -> Vec<Bounds> {
    let mut rng = Rng::new(29);
    let mut coordinate = || rng.range(-0.5, 0.5);
    (0..n)
        .map(|_| {
            let at = [coordinate(), coordinate(), 0.1 * coordinate()];
            Bounds::new(at, [at[0] + 0.01, at[1] + 0.02, at[2]])
        })
        .collect()
}

fn leaves(tree: &ClusterTree) -> impl Iterator<Item = usize> + '_ {
    let clusters = tree.clusters();
    (0..clusters.len()).filter(|&at| clusters[at].children.is_none())
}

#[test]
fn a_bisected_tree_holds_every_unknown_in_a_leaf_of_the_leaf_size() {
    let supports = scattered_supports(300);
    for halving in [Halving::Median, Halving::Middle] {
        let tree = ClusterTree::bisected(&supports, 16, halving).expect("a tree over 300 unknowns");
        let mut seen = vec![0usize; supports.len()];
        for leaf in leaves(&tree) {
            assert!(tree.unknowns(leaf).len() <= 16, "{halving:?}");
            tree.unknowns(leaf)
                .iter()
                .for_each(|&unknown| seen[unknown] += 1);
        }
        assert!(seen.iter().all(|&times| times == 1), "{halving:?}");
    }
}

#[test]
fn the_median_balances_a_tree_and_the_middle_halves_the_box() {
    let line = [0.0, 0.1, 0.2, 10.0].map(|x| Bounds::point([x, 0.0, 0.0]));
    let halves = |halving| {
        let tree = ClusterTree::bisected(&line, 2, halving).expect("a tree over four points");
        let (first, second) = tree.clusters()[0].children.expect("a root of two halves");
        (
            tree.unknowns(first).to_vec(),
            tree.unknowns(second).to_vec(),
        )
    };
    assert_eq!(halves(Halving::Median), (vec![0, 1], vec![2, 3]));
    assert_eq!(halves(Halving::Middle), (vec![0, 1, 2], vec![3]));
    let one_place = [Bounds::point([1.0; 3]); 5];
    let tree =
        ClusterTree::bisected(&one_place, 2, Halving::Middle).expect("a tree over five points");
    assert!(leaves(&tree).all(|leaf| tree.unknowns(leaf).len() <= 2));
}

#[test]
fn the_unknowns_of_a_group_stay_in_one_leaf() {
    let supports = scattered_supports(200);
    let groups: Vec<Vec<usize>> = (0..50).map(|g| vec![g, 199 - g, 50 + g, 149 - g]).collect();
    let tree = ClusterTree::bisected_in_groups(&supports, &groups, 8, Halving::Median)
        .expect("a tree over 50 groups");
    let mut leaf_of = vec![0usize; supports.len()];
    for leaf in leaves(&tree) {
        assert!(tree.unknowns(leaf).len() <= 8);
        tree.unknowns(leaf)
            .iter()
            .for_each(|&unknown| leaf_of[unknown] = leaf);
    }
    for group in &groups {
        assert!(group
            .iter()
            .all(|&unknown| leaf_of[unknown] == leaf_of[group[0]]));
    }
    let twice = vec![vec![0, 1], vec![1, 2]];
    let rejected = |groups: &[Vec<usize>]| {
        let tree = ClusterTree::bisected_in_groups(&supports[..3], groups, 8, Halving::Median);
        matches!(tree, Err(RslabError::InvalidInput(_)))
    };
    assert!(rejected(&twice));
    assert!(rejected(&[vec![0, 1]]));
    assert!(rejected(&[vec![0, 1, 3], vec![2]]));
    assert!(rejected(&[]));
}

#[test]
fn no_cluster_below_the_top_holds_two_parts() {
    let supports = scattered_supports(300);
    let part_of = |unknown: usize| unknown % 3;
    let parts: Vec<Vec<Vec<usize>>> = (0..3)
        .map(|part| {
            (0..300)
                .filter(|&u| part_of(u) == part)
                .map(|u| vec![u])
                .collect()
        })
        .collect();
    let parts: Vec<&[Vec<usize>]> = parts.iter().map(Vec::as_slice).collect();
    let tree = ClusterTree::bisected_in_parts(&supports, &parts, 8, Halving::Middle)
        .expect("a tree over three parts");
    let mixed = (0..tree.clusters().len()).filter(|&at| {
        let unknowns = tree.unknowns(at);
        unknowns.iter().any(|&u| part_of(u) != part_of(unknowns[0]))
    });
    assert_eq!(mixed.collect::<Vec<_>>().len(), parts.len() - 1);
    assert!(leaves(&tree).all(|leaf| tree.unknowns(leaf).len() <= 8));
    let rejected = |parts: &[&[Vec<usize>]]| {
        let tree = ClusterTree::bisected_in_parts(&supports[..2], parts, 8, Halving::Middle);
        matches!(tree, Err(RslabError::InvalidInput(_)))
    };
    assert!(rejected(&[&[vec![0]], &[vec![0], vec![1]]]));
    assert!(rejected(&[&[vec![0], vec![1], vec![]]]));
    let one_part = ClusterTree::bisected_in_parts(
        &supports[..2],
        &[&[vec![0], vec![1]], &[]],
        8,
        Halving::Middle,
    );
    assert_eq!(
        one_part.expect("a tree over one part and an empty one").n(),
        2
    );
}

#[test]
fn an_operator_on_no_unknowns_is_empty() {
    let tree = ClusterTree::bisected(&[], 8, Halving::Middle).expect("the tree over no unknowns");
    assert_eq!((tree.n(), tree.clusters().len()), (0, 1));
    let source = Crossed(|_: usize, _: usize| 1.0, CROSS_TOL);
    for h in [
        HMatrix::build(&tree, &source),
        HMatrix::build_symmetric(&tree, &source),
    ] {
        let h = h.expect("the matrix on no unknowns");
        let mut y: Vec<f64> = Vec::new();
        h.product(&[], &mut y, 3).expect("a product of no entries");
        assert_eq!((h.stored(), h.diagonal().len()), (0, 0));
    }
}

#[test]
fn a_restriction_and_a_cut_keep_the_clusters_of_the_tree() {
    let supports = scattered_supports(300);
    let tree =
        ClusterTree::bisected(&supports, 8, Halving::Middle).expect("a tree over 300 unknowns");
    let sets: Vec<Vec<usize>> = (0..tree.clusters().len())
        .map(|at| {
            let mut set = tree.unknowns(at).to_vec();
            set.sort_unstable();
            set
        })
        .collect();
    let kept = |u: usize| (u % 3 == 1).then_some(u / 3);
    let restricted = tree
        .restricted(kept)
        .expect("the restriction to every third unknown");
    assert_eq!(restricted.n(), 100);
    for at in 0..restricted.clusters().len() {
        let mut back: Vec<usize> = restricted.unknowns(at).iter().map(|&k| 3 * k + 1).collect();
        back.sort_unstable();
        let within = |set: &Vec<usize>| {
            set.iter()
                .copied()
                .filter(|&u| kept(u).is_some())
                .collect::<Vec<_>>()
        };
        assert!(!back.is_empty() && sets.iter().any(|set| within(set) == back));
    }
    let none = tree
        .restricted(|_| None)
        .expect("the restriction to no unknown");
    assert_eq!((none.n(), none.clusters().len()), (0, 1));
    let cut = tree.cut(40);
    assert_eq!(cut.order(), tree.order());
    for at in 0..cut.clusters().len() {
        let mut set = cut.unknowns(at).to_vec();
        set.sort_unstable();
        assert!(sets.contains(&set));
        if cut.clusters()[at].children.is_none() {
            assert!(
                set.len() <= 40
                    || tree
                        .clusters()
                        .iter()
                        .all(|c| c.len != set.len() || c.children.is_none())
            );
        }
    }
    assert!(leaves(&cut).all(|leaf| cut.unknowns(leaf).len() <= 40));
}

#[test]
fn the_box_of_a_cluster_holds_the_supports_of_its_unknowns() {
    let supports = scattered_supports(120);
    let tree =
        ClusterTree::bisected(&supports, 10, Halving::Median).expect("a tree over 120 unknowns");
    let bounds = tree.bounds(|unknown| supports[unknown]);
    for (at, around) in bounds.iter().enumerate() {
        let expected = tree.unknowns(at).iter().map(|&unknown| supports[unknown]);
        assert_eq!(Some(*around), expected.reduce(Bounds::joined));
    }
}

#[test]
fn two_boxes_lie_apart_by_their_diameters_and_their_gap() {
    let unit = Bounds::new([0.0; 3], [1.0, 0.0, 0.0]);
    let at = |x: f64| Bounds::new([x, 0.0, 0.0], [x + 3.0, 0.0, 0.0]);
    assert_eq!(unit.diameter(), 1.0);
    assert_eq!(unit.gap(&at(3.0)), 2.0);
    assert_eq!(at(3.0).gap(&unit), 2.0);
    assert_eq!(unit.gap(&at(0.5)), 0.0);
    assert!(unit.apart(&at(2.0), 1.0));
    assert!(!unit.apart(&at(1.5), 1.0));
    assert!(unit.apart(&at(1.5), 2.0));
    assert!(!unit.apart(&at(1.0), 100.0));
}

struct Crossed<F>(F, f64);

impl<T: Sample, F: Fn(usize, usize) -> T + Sync> Entries<T> for Crossed<F> {
    fn entry(&self, i: usize, j: usize) -> T {
        (self.0)(i, j)
    }
}

impl<T: Sample, F: Fn(usize, usize) -> T + Sync> BlockSource<T> for Crossed<F> {
    fn admissible(&self, _: usize, _: usize) -> bool {
        true
    }

    fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<T>> {
        cross(self, rows, cols, Bound::Relative(self.1))
    }
}

const CROSS_TOL: f64 = 1e-3;

fn crossed<T: Sample>(
    (m, n): (usize, usize),
    entry: impl Fn(usize, usize) -> T + Sync,
) -> Option<(usize, f64)> {
    let exact = Mat::from_fn(m, n, &entry);
    let (rows, cols): (Vec<usize>, Vec<usize>) = ((0..m).collect(), (0..n).collect());
    let block = Crossed(entry, CROSS_TOL).low_rank(&rows, &cols)?;
    Some((
        block.rank(),
        distance(&dense(&block), &exact) / frobenius(&exact).max(f64::MIN_POSITIVE),
    ))
}

fn between_two_segments<T: Sample>(i: usize, j: usize) -> T {
    let (x, y) = (i as f64 / 60.0, 3.0 + j as f64 / 45.0);
    T::of((y - x).recip(), (y - x).sin() / (y - x))
}

fn a_kernel_between_clusters_apart<T: Sample>() {
    let (_, error) = crossed((60, 45), between_two_segments::<T>).expect("a block of low rank");
    assert!(error <= CROSS_TOL, "{error:e}");
}

#[test]
fn the_cross_approximation_holds_a_block_to_its_tolerance() {
    on_every_scalar!(a_kernel_between_clusters_apart);
}

fn weak_block_absolute<T: Sample>() {
    let (m, n) = (60, 45);
    let weak = 1e-6;
    let entry = |i: usize, j: usize| {
        let gap = 1.25 + j as f64 / 45.0 - i as f64 / 60.0;
        T::of(weak / gap, weak * gap.sin() / gap)
    };
    let exact = Mat::from_fn(m, n, entry);
    let (rows, cols): (Vec<usize>, Vec<usize>) = ((0..m).collect(), (0..n).collect());
    let tol = 1e-6;
    let held =
        |bound| cross(&Crossed(entry, tol), &rows, &cols, bound).expect("a block of low rank");
    let (relative, absolute) = (held(Bound::Relative(tol)), held(Bound::Absolute(tol)));
    assert!(
        absolute.rank() < relative.rank(),
        "{} {}",
        absolute.rank(),
        relative.rank()
    );
    let error = distance(&dense(&absolute), &exact);
    let dropped = tol * (m.min(n) as f64).sqrt();
    assert!(error <= dropped, "{error:e} against {dropped:e}");
}

#[test]
fn an_absolute_bound_keeps_less_rank_on_a_weak_block() {
    on_every_scalar!(weak_block_absolute);
}

fn a_block_of_two_parts<T: Sample>() {
    let part = |k: usize| usize::from(k >= 30);
    let entry = |i: usize, j: usize| {
        if part(i) == part(j) {
            between_two_segments::<T>(i, j)
        } else {
            T::zero()
        }
    };
    let (_, error) = crossed((60, 60), entry).expect("a block of low rank");
    assert!(error <= CROSS_TOL, "{error:e}");
}

#[test]
fn the_cross_approximation_finds_a_part_that_its_rows_do_not_touch() {
    on_every_scalar!(a_block_of_two_parts);
}

fn a_block_with_a_tiny_second_pivot<T: Sample>() {
    // The first column and the remaining identical columns span rank two.
    // In the second row, 7 * (1 / 3) * 3 leaves a rounding error in the
    // first column. Dividing by the tiny entry in any other column would
    // spread that error to every row below it.
    let tiny = T::EPSILON * T::EPSILON;
    let entry = |i, j| {
        T::from_real(match (i, j) {
            (0, 0) => 3.0,
            (1, 0) => 7.0,
            (0, _) | (_, 0) => 0.0,
            (1, _) => tiny,
            _ => 1.0,
        })
    };
    let (_, error) = crossed((16, 16), entry).expect("a block of rank two");
    assert!(error <= CROSS_TOL, "{error:e}");
}

#[test]
fn the_cross_approximation_recovers_from_a_pivot_below_roundoff() {
    on_every_scalar!(a_block_with_a_tiny_second_pivot);
}

fn a_block_with_empty_rows<T: Sample>() {
    let entry = |i: usize, j: usize| {
        if i < 30 {
            T::zero()
        } else {
            between_two_segments::<T>(i, j)
        }
    };
    let (rank, error) = crossed((60, 45), entry).expect("a block of low rank");
    assert!(error <= CROSS_TOL, "{error:e}");
    assert!(rank >= 1);
    assert_eq!(crossed((60, 45), |_, _| T::zero()), Some((0, 0.0)));
}

#[test]
fn the_cross_approximation_starts_on_a_row_that_holds_entries() {
    on_every_scalar!(a_block_with_empty_rows);
}

fn a_block_of_full_rank<T: Sample>() {
    let entries: Mat<T> = random(40, 40, &mut Rng::new(53));
    assert_eq!(crossed((40, 40), |i, j| entries[(i, j)]), None);
}

#[test]
fn a_block_that_does_not_compress_has_no_factors() {
    on_every_scalar!(a_block_of_full_rank);
}

struct Symmetric {
    at: Vec<[f64; 3]>,
    tree: ClusterTree,
    boxes: Vec<Bounds>,
    tol: f64,
}

impl Symmetric {
    fn scattered(tol: f64) -> Self {
        let supports = scattered_supports(300);
        let tree = ClusterTree::bisected(&supports, 16, Halving::Median)
            .expect("a tree over 300 unknowns");
        Symmetric {
            at: supports.iter().map(Bounds::centre).collect(),
            boxes: tree.bounds(|unknown| supports[unknown]),
            tree,
            tol,
        }
    }
}

impl<T: Sample> Entries<T> for Symmetric {
    fn entry(&self, i: usize, j: usize) -> T {
        let r = Bounds::point(self.at[i]).gap(&Bounds::point(self.at[j]));
        let near = if i == j { 8.0 } else { 0.0 };
        T::of(near + (r + 0.1).recip(), r.sin() / (r + 0.1))
    }
}

impl<T: Sample> BlockSource<T> for Symmetric {
    fn admissible(&self, rows: usize, cols: usize) -> bool {
        self.boxes[rows].apart(&self.boxes[cols], 1.0)
    }

    fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<T>> {
        cross(self, rows, cols, Bound::Relative(self.tol))
    }
}

fn a_triangle_of_blocks<T: Sample>() {
    let tol = T::UNIT_ROUNDOFF.sqrt();
    let source = Symmetric::scattered(tol);
    let n = source.at.len();
    let exact: Mat<T> = Mat::from_fn(n, n, |i, j| source.entry(i, j));
    let full: HMatrix<T> = HMatrix::build(&source.tree, &source).expect("blocks of their clusters");
    let half: HMatrix<T> =
        HMatrix::build_symmetric(&source.tree, &source).expect("blocks of their clusters");
    let of_the_truncated_blocks = (n as f64).sqrt() * tol * frobenius(&exact);
    let bound = of_the_truncated_blocks + rounding_over_the_norm::<T>(n, n) * frobenius(&exact);
    for h in [&full, &half] {
        let error = distance(&applied(h), &exact);
        assert!(error <= bound, "{error:e} above {bound:e}");
    }
    assert!(half.stored() < full.stored());
    assert!(matches!(
        half.lu(tol, 0.0),
        Err(RslabError::InvalidInput(_))
    ));
}

#[test]
fn a_symmetric_matrix_is_the_operator_from_the_blocks_of_a_triangle() {
    on_every_scalar!(a_triangle_of_blocks);
}

fn multiplied_on<T: Sample>(h: &HMatrix<T>, from: usize, threads: usize) -> Vec<T> {
    let columns = 3;
    let x: Mat<T> = random(from, columns, &mut Rng::new(67));
    let mut y = vec![T::zero(); h.n() * columns];
    let mut multiplied = || {
        h.product(x.col_major(), &mut y, columns)
            .expect("vectors of the columns and the rows of the matrix")
    };
    if threads < 2 {
        multiplied();
    } else {
        let workers = Workers::new(threads).expect("the workers start");
        install(std::sync::Arc::new(workers), multiplied);
    }
    y
}

fn products_on_any_threads<T: Sample>() {
    let tol = T::UNIT_ROUNDOFF.sqrt();
    let (grid, scattered) = (Points::<T>::on_a_grid(Some(tol)), Symmetric::scattered(tol));
    let full = HMatrix::build(&grid.tree, &grid).expect("blocks of their clusters");
    let half: HMatrix<T> =
        HMatrix::build_symmetric(&scattered.tree, &scattered).expect("blocks of their clusters");
    let apart = Between::scattered(tol);
    let between: HMatrix<T> = HMatrix::build_between(&apart.trees.0, &apart.trees.1, &apart)
        .expect("blocks of their clusters");
    let rounded = half.clone().rounded(1.0);
    let sides = [full.n(), half.n(), apart.at.1.len(), rounded.n()];
    for (h, from) in [&full, &half, &between, &rounded].into_iter().zip(sides) {
        let alone = multiplied_on(h, from, 1);
        for threads in THREADS {
            assert!(
                multiplied_on(h, from, threads) == alone,
                "{threads} threads multiply to other bits than one"
            );
        }
    }
}

struct Between {
    at: (Vec<[f64; 3]>, Vec<[f64; 3]>),
    trees: (ClusterTree, ClusterTree),
    boxes: (Vec<Bounds>, Vec<Bounds>),
    tol: f64,
}

impl Between {
    fn scattered(tol: f64) -> Self {
        let supports = scattered_supports(370);
        let (rows, cols) = supports.split_at(150);
        let tree = |of: &[Bounds], leaf| {
            ClusterTree::bisected(of, leaf, Halving::Median).expect("a tree over the unknowns")
        };
        let trees = (tree(rows, 48), tree(cols, 8));
        Between {
            at: (
                rows.iter().map(Bounds::centre).collect(),
                cols.iter().map(Bounds::centre).collect(),
            ),
            boxes: (
                trees.0.bounds(|unknown| rows[unknown]),
                trees.1.bounds(|unknown| cols[unknown]),
            ),
            trees,
            tol,
        }
    }
}

impl<T: Sample> Entries<T> for Between {
    fn entry(&self, i: usize, j: usize) -> T {
        let r = Bounds::point(self.at.0[i]).gap(&Bounds::point(self.at.1[j]));
        T::of((r + 0.1).recip(), r.sin() / (r + 0.1))
    }
}

impl<T: Sample> BlockSource<T> for Between {
    fn admissible(&self, rows: usize, cols: usize) -> bool {
        self.boxes.0[rows].apart(&self.boxes.1[cols], 1.0)
    }

    fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<T>> {
        cross(self, rows, cols, Bound::Relative(self.tol))
    }
}

fn a_matrix_between_two_trees<T: Sample>() {
    let tol = CROSS_TOL;
    let source = Between::scattered(tol);
    let (m, n) = (source.at.0.len(), source.at.1.len());
    let exact: Mat<T> = Mat::from_fn(m, n, |i, j| source.entry(i, j));
    let h: HMatrix<T> = HMatrix::build_between(&source.trees.0, &source.trees.1, &source)
        .expect("blocks of their clusters");
    let identity = Mat::<T>::identity(n);
    let mut product = vec![T::zero(); m * n];
    h.product(identity.col_major(), &mut product, n)
        .expect("vectors of the columns and the rows of the matrix");
    let error = distance(&Mat::from_col_major(m, n, product), &exact);
    let of_the_truncated_blocks = (m.max(n) as f64).sqrt() * tol * frobenius(&exact);
    let bound = of_the_truncated_blocks + rounding_over_the_norm::<T>(m, n) * frobenius(&exact);
    assert!(error <= bound, "{error:e} above {bound:e}");
    assert!(h.stored() < m * n, "no block of the matrix is of low rank");
    let mut short = vec![T::zero(); m];
    assert!(matches!(
        h.product(&short.clone(), &mut short, 1),
        Err(RslabError::DimensionMismatch { .. })
    ));
    assert!(matches!(h.lu(tol, 0.0), Err(RslabError::InvalidInput(_))));
}

#[test]
fn a_matrix_between_two_trees_is_the_operator_between_their_unknowns() {
    on_every_scalar!(a_matrix_between_two_trees);
}

#[test]
fn a_product_with_vectors_is_the_same_on_any_threads() {
    on_every_scalar!(products_on_any_threads);
}

fn blocks_in_the_lower_precision<T: Sample>() {
    let tol = T::UNIT_ROUNDOFF.sqrt();
    let source = Symmetric::scattered(tol);
    let h: HMatrix<T> = HMatrix::build(&source.tree, &source).expect("blocks of their clusters");
    let in_the_field = h.stored() * std::mem::size_of::<T>();
    let kept = h.clone().rounded(0.0);
    assert_eq!(kept.bytes(), in_the_field);
    assert!(
        applied(&kept) == applied(&h),
        "a matrix that rounds no block is another one"
    );
    let loose = 1e-2;
    let rounded = h.clone().rounded(loose);
    assert_eq!(rounded.stored(), h.stored());
    let halves = std::mem::size_of::<T::Low>() < std::mem::size_of::<T>();
    assert_eq!(rounded.bytes() < in_the_field, halves);
    let of_the_rounding = loose / crate::constants::SINGLE_MARGIN * frobenius(&applied(&h));
    let error = distance(&applied(&rounded), &applied(&h));
    assert!(
        error <= of_the_rounding,
        "{error:e} above {of_the_rounding:e}"
    );
    let lu = rounded.lu(0.0, 0.0).expect("a pivot in every leaf");
    let (error, bound) = (residual(&rounded, &lu), rounding_of_a_solve(&rounded));
    assert!(error <= bound, "{error:e} above {bound:e}");
}

#[test]
fn a_rounded_matrix_holds_its_blocks_in_the_precision_of_the_tolerance() {
    on_every_scalar!(blocks_in_the_lower_precision);
}

fn entries_of_the_blocks<T: Sample>() {
    let tol = CROSS_TOL;
    let source = Symmetric::scattered(tol);
    let n = source.at.len();
    let exact: Mat<T> = Mat::from_fn(n, n, |i, j| source.entry(i, j));
    let full: HMatrix<T> = HMatrix::build(&source.tree, &source).expect("blocks of their clusters");
    let half: HMatrix<T> =
        HMatrix::build_symmetric(&source.tree, &source).expect("blocks of their clusters");
    let rounded = half.clone().rounded(1.0);
    for h in [&full, &half, &rounded] {
        let read = Mat::from_fn(n, n, |i, j| h.entry(i, j));
        let (error, rounding) = (
            distance(&read, &applied(h)),
            rounding_over_the_norm::<T>(n, n),
        );
        assert!(
            error <= rounding * frobenius(&read),
            "{error:e} off the products with unit vectors"
        );
        let diagonal: Vec<T> = (0..n).map(|i| read[(i, i)]).collect();
        assert!(h.diagonal() == diagonal);
        let mut bytes = Vec::new();
        h.le_bytes(&mut bytes);
        assert_eq!(bytes.len(), h.bytes());
        assert!(h.product_bytes(3) >= 2 * n * 3 * std::mem::size_of::<T>());
    }
    let of_the_truncated_blocks = (n as f64).sqrt() * tol * frobenius(&exact);
    let bound = of_the_truncated_blocks + rounding_over_the_norm::<T>(n, n) * frobenius(&exact);
    let read = Mat::from_fn(n, n, |i, j| half.entry(i, j));
    let error = distance(&read, &exact);
    assert!(error <= bound, "{error:e} above {bound:e}");
    let apart = |rows: usize, cols: usize| BlockSource::<T>::admissible(&source, rows, cols);
    assert_eq!(
        source.tree.blocks_of_a_triangle(apart).len(),
        half.leaves.len()
    );
    let between = Between::scattered(tol);
    let (m, k) = (between.at.0.len(), between.at.1.len());
    let h: HMatrix<T> = HMatrix::build_between(&between.trees.0, &between.trees.1, &between)
        .expect("blocks of their clusters");
    let mut product = vec![T::zero(); m * k];
    h.product(Mat::<T>::identity(k).col_major(), &mut product, k)
        .expect("vectors of the columns and the rows of the matrix");
    let read = Mat::from_fn(m, k, |i, j| h.entry(i, j));
    let error = distance(&read, &Mat::from_col_major(m, k, product));
    assert!(error <= rounding_over_the_norm::<T>(m, k) * frobenius(&read));
    let apart = |rows: usize, cols: usize| BlockSource::<T>::admissible(&between, rows, cols);
    let blocks = between.trees.0.blocks_between(&between.trees.1, apart);
    assert_eq!(blocks.len(), h.leaves.len());
}

#[test]
fn an_entry_of_a_matrix_is_read_from_the_block_that_holds_it() {
    on_every_scalar!(entries_of_the_blocks);
}

fn read_on_rows_and_columns<T: Sample>(h: &HMatrix<T>, rows: &[usize], cols: &[usize], tol: f64) {
    let (m, n) = (rows.len(), cols.len());
    let exact = Mat::from_fn(m, n, |i, j| h.entry(rows[i], cols[j]));
    let mut read = vec![T::zero(); m * n];
    h.dense_block(rows, cols, &mut read)
        .expect("a block of unknowns of the matrix");
    let read = Mat::from_col_major(m, n, read);
    let rounding = rounding_over_the_norm::<T>(m, n) * frobenius(&exact);
    let error = distance(&read, &exact);
    assert!(error <= rounding, "{error:e} off the entries");
    let block = h
        .low_rank_block(rows, cols, tol)
        .expect("a block of unknowns of the matrix");
    let mut product = Mat::zeros(m, n);
    let (u, v) = block.factors();
    crate::dense::mat::gemm(product.as_mut(), false, u, v.t(), T::one());
    let parts = (h.leaves.len() + 1) as f64;
    let bound = parts * tol * (m.min(n) as f64).sqrt() * frobenius(&exact) + rounding;
    let error = distance(&product, &exact);
    assert!(
        error <= bound,
        "{error:e} above {bound:e} in factors of rank {}",
        block.rank()
    );
}

fn blocks_of_any_rows_and_columns<T: Sample>() {
    let tol = T::UNIT_ROUNDOFF.sqrt();
    let source = Symmetric::scattered(CROSS_TOL);
    let n = source.at.len();
    let rows: Vec<usize> = (0..n).rev().step_by(7).collect();
    let cols: Vec<usize> = (0..n).filter(|j| j % 5 == 2 || *j < 20).collect();
    let full: HMatrix<T> = HMatrix::build(&source.tree, &source).expect("blocks of their clusters");
    let half: HMatrix<T> =
        HMatrix::build_symmetric(&source.tree, &source).expect("blocks of their clusters");
    let rounded = half.clone().rounded(1.0);
    for h in [&full, &half, &rounded] {
        read_on_rows_and_columns(h, &rows, &cols, tol);
        read_on_rows_and_columns(h, &cols, &rows, tol);
        read_on_rows_and_columns(h, &rows[..1], &rows[..1], tol);
    }
    let between = Between::scattered(CROSS_TOL);
    let h: HMatrix<T> = HMatrix::build_between(&between.trees.0, &between.trees.1, &between)
        .expect("blocks of their clusters");
    let (m, k) = (between.at.0.len(), between.at.1.len());
    let rows: Vec<usize> = (0..m).step_by(3).collect();
    let cols: Vec<usize> = (0..k).rev().step_by(2).collect();
    read_on_rows_and_columns(&h, &rows, &cols, tol);
    read_on_rows_and_columns(&h, &[], &cols, tol);
    let mut short = vec![T::zero(); 1];
    assert!(h.dense_block(&rows, &cols, &mut short).is_err());
    assert!(h.low_rank_block(&[m], &cols, tol).is_err());
}

#[test]
fn a_block_of_any_rows_and_columns_is_read_from_the_leaves() {
    on_every_scalar!(blocks_of_any_rows_and_columns);
}
