//! The low-rank block and the hierarchical matrix against their dense
//! forms, on the four scalar types.

use num_complex::Complex;

use super::matrix::{Held, Leaf};
use super::plan::{Op, Plan};
use super::sum::Sum;
use super::{cross, BlockSource, Bounds, Cluster, ClusterTree, Entries, HMatrix, Halving, LowRank};
use crate::dense::mat::Mat;
use crate::dense::qr::{Bound, Qr};
use crate::dense::svd::dense_svd;
use crate::dense::tests::{distance, frobenius, on_every_scalar, random, triple_sum, Sample};
use crate::error::RslabError;
use crate::numeric::krylov::{
    gmres, KrylovSettings, LinearOperator, MixedPrecision, NoPreconditioner, Preconditioner,
};
use crate::rng::Rng;
use crate::scalar::Scalar;
use crate::scaling::Transversal;
use crate::sparse::general::GeneralCsc;
use crate::test_constants::{LAPACK_THRESHOLD, U64};
use crate::test_pool::on;

const LEAF: usize = 16;
const CROSS_TOL: f64 = 1e-3;
const THREADS: [usize; 3] = [2, 4, 7];

fn dense<T: Sample>(block: &LowRank<T>) -> Mat<T> {
    let (m, n, k) = (block.rows(), block.cols(), block.rank());
    let (u, v) = (block.u(), block.v());
    Mat::from_fn(m, n, |i, j| {
        (0..k).fold(T::zero(), |s, c| s + u[c * m + i] * v[c * n + j])
    })
}

fn of_factors<T: Sample>(u: &Mat<T>, v: &Mat<T>) -> LowRank<T> {
    LowRank::new(
        u.rows(),
        v.rows(),
        u.cols(),
        u.col_major().to_vec(),
        v.col_major().to_vec(),
    )
    .expect("factors of matching sizes")
}

fn rounding_over_the_norm<T: Sample>(m: usize, n: usize) -> f64 {
    LAPACK_THRESHOLD * m.max(n) as f64 * T::UNIT_ROUNDOFF
}

fn low_rank_properties<T: Sample>() {
    let mut rng = Rng::new(23);
    let (m, n, k) = (50, 40, 4);
    let first: LowRank<T> = of_factors(&random(m, k, &mut rng), &random(n, k, &mut rng));
    let mut sum = first.clone();
    sum.add(T::from_real(2.0), &first).unwrap();
    assert_eq!(sum.rank(), 2 * k);
    let exact = dense(&sum);
    sum.truncate(rounding_over_the_norm::<T>(m, n)).unwrap();
    assert_eq!(sum.rank(), k);
    assert!(
        distance(&dense(&sum), &exact) <= rounding_over_the_norm::<T>(m, n) * frobenius(&exact)
    );

    let mut rng = Rng::new(29);
    let (m, n, k) = (36, 28, 10);
    let u_raw: Mat<T> = random(m, k, &mut rng);
    let u = Mat::from_fn(m, k, |i, j| {
        u_raw[(i, j)] * T::from_real(10f64.powi(-(j as i32)))
    });
    let v: Mat<T> = random(n, k, &mut rng);
    let full = of_factors(&u, &v);
    let exact = dense(&full);
    let largest = dense_svd(exact.as_ref()).unwrap().s[0];
    let mut rank_before = k;
    for tol in [1e-6, 1e-4, 1e-2] {
        let mut cut = full.clone();
        cut.truncate(tol).unwrap();
        assert!(cut.rank() < rank_before);
        rank_before = cut.rank();
        let bound = (k as f64).sqrt() * tol * largest
            + rounding_over_the_norm::<T>(m, n) * frobenius(&exact);
        assert!(distance(&dense(&cut), &exact) <= bound);
    }

    let tol = 1e-4;
    let mut unscaled = full;
    unscaled.truncate(tol).unwrap();
    let exact_u = dense(&unscaled);
    let times =
        |a: &Mat<T>, f: f64| Mat::from_fn(a.rows(), a.cols(), |i, j| a[(i, j)] * T::from_real(f));
    for exponent in [-70, -35, 30] {
        let scale = 2f64.powi(exponent);
        for (us, vs) in [(times(&u, scale), v.clone()), (u.clone(), times(&v, scale))] {
            let mut block = of_factors(&us, &vs);
            block.truncate(tol).unwrap();
            assert_eq!(block.rank(), unscaled.rank());
            let error = distance(&times(&dense(&block), 1.0 / scale), &exact_u);
            assert!(error <= rounding_over_the_norm::<T>(m, n) * frobenius(&exact_u));
        }
    }

    let mut rng = Rng::new(31);
    let (m, n, k, s) = (17, 21, 5, 3);
    let block: LowRank<T> = of_factors(&random(m, k, &mut rng), &random(n, k, &mut rng));
    let (x, before): (Mat<T>, Mat<T>) = (random(n, s, &mut rng), random(m, s, &mut rng));
    let alpha = T::sample(&mut rng);
    let mut y = before.col_major().to_vec();
    block.apply_add(alpha, x.col_major(), &mut y, s).unwrap();
    let ax = triple_sum(&dense(&block), &x);
    let exact = Mat::from_fn(m, s, |i, j| before[(i, j)] + alpha * ax[(i, j)]);
    let scale = frobenius(&before) + alpha.magnitude() * frobenius(&dense(&block)) * frobenius(&x);
    assert!(
        distance(&Mat::from_col_major(m, s, y), &exact)
            <= rounding_over_the_norm::<T>(m, n) * scale
    );
}

#[test]
fn low_rank_block_properties_and_errors() {
    on_every_scalar!(low_rank_properties);

    let mut zero = LowRank::<f64>::zero(5, 7);
    zero.truncate(0.0).unwrap();
    assert_eq!((zero.rows(), zero.cols(), zero.rank()), (5, 7, 0));
    let mut y = vec![1.0; 5];
    zero.apply_add(1.0, &[1.0; 7], &mut y, 1).unwrap();
    assert_eq!(y, vec![1.0; 5]);

    let mismatch =
        |r: Result<(), RslabError>| matches!(r, Err(RslabError::DimensionMismatch { .. }));
    assert!(mismatch(
        LowRank::new(3, 4, 2, vec![0.0; 6], vec![0.0; 7]).map(|_| ())
    ));
    let mut a = LowRank::<f64>::zero(3, 4);
    assert!(mismatch(a.add(1.0, &LowRank::zero(3, 5))));
    assert!(mismatch(a.apply_add(1.0, &[0.0; 4], &mut [0.0; 2], 1)));
}

fn halved(start: usize, len: usize, clusters: &mut Vec<Cluster>) {
    let at = clusters.len();
    clusters.push(Cluster {
        start,
        len,
        children: None,
    });
    if len > LEAF {
        let first = len / 2;
        let left = at + 1;
        halved(start, first, clusters);
        let right = clusters.len();
        halved(start + first, len - first, clusters);
        clusters[at].children = Some((left, right));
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
        let boxes = clusters
            .iter()
            .map(|c| {
                order[c.start..c.start + c.len].iter().map(|&i| at[i]).fold(
                    ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]),
                    |(lo, hi), p| {
                        (
                            [lo[0].min(p[0]), lo[1].min(p[1])],
                            [hi[0].max(p[0]), hi[1].max(p[1])],
                        )
                    },
                )
            })
            .collect();
        let tree = ClusterTree::new(order, clusters).unwrap();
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
        let of_pair = |i: usize| (((i / 2) * 7919) % pairs) as f64 / pairs as f64;
        Points {
            on_the_diagonal: 8.0,
            ..Self::on_a_line((0..2 * pairs).map(of_pair).collect(), tol)
        }
    }

    fn on_a_grid(tol: Option<f64>) -> Self {
        let edge = 16;
        let at = (0..edge * edge)
            .map(|p| {
                [
                    (p % edge) as f64 / edge as f64,
                    (p / edge) as f64 / edge as f64,
                ]
            })
            .collect();
        let mut order: Vec<usize> = (0..edge * edge).collect();
        order.sort_by_key(|&p| {
            let (x, y) = (p % edge, p / edge);
            (0..usize::BITS / 2).fold(0, |z, bit| {
                z | ((x >> bit) & 1) << (2 * bit) | ((y >> bit) & 1) << (2 * bit + 1)
            })
        });
        Points {
            on_the_diagonal: 8.0,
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
        let svd = dense_svd(block.as_ref()).ok()?;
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

fn operator_and_dense_leaves<T: Sample>() {
    for tol in [1e-2, 1e-4] {
        let line = Points::<T>::scattered(Some(tol));
        let n = line.n();
        let h = HMatrix::build(&line.tree, &line).unwrap();
        let exact = line.exact();
        let bound = (n as f64).sqrt() * tol * frobenius(&exact)
            + rounding_over_the_norm::<T>(n, n) * frobenius(&exact);
        assert!(distance(&applied(&h), &exact) <= bound);
        assert!(h.max_rank() > 0 && h.stored() < n * n);
    }

    let line = Points::<T>::scattered(None);
    let n = line.n();
    let h = HMatrix::build(&line.tree, &line).unwrap();
    assert_eq!((h.stored(), h.max_rank()), (n * n, 0));
    let exact = line.exact();
    assert!(
        distance(&applied(&h), &exact) <= rounding_over_the_norm::<T>(n, n) * frobenius(&exact)
    );
    let x: Vec<T> = (0..n).map(|i| T::of(i as f64, 1.0)).collect();
    let (mut one, mut block) = (vec![T::zero(); n], vec![T::zero(); n]);
    h.apply(&x, &mut one);
    h.apply_block(&x, &mut block, 1);
    assert_eq!(one, block);
}

#[test]
fn hmatrix_apply_blocks_and_tree_validation() {
    on_every_scalar!(operator_and_dense_leaves);

    let line = Points::<f64>::scattered(Some(1e-4));
    let (n, clusters) = (line.n(), line.tree.clusters());
    let blocks = line.tree.blocks(|rows, cols| line.admissible(rows, cols));
    let h = HMatrix::build(&line.tree, &line).unwrap();
    assert_eq!(blocks.len(), h.leaves.len());
    assert_eq!(
        blocks
            .iter()
            .map(|&(r, c, _)| clusters[r].len * clusters[c].len)
            .sum::<usize>(),
        n * n
    );
    for (&(r, c, adm), leaf) in blocks.iter().zip(&h.leaves) {
        assert_eq!(adm, line.admissible(r, c));
        assert_eq!(adm, matches!(leaf, Held::Full(Leaf::LowRank(_))));
    }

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
    let rejected = |order, clusters| {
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
    assert!(rejected(vec![], vec![]));
    assert!(rejected(vec![0, 0, 2], vec![root(3, None)]));
    assert!(rejected(vec![0, 1, 2], vec![root(2, None)]));
    assert!(rejected(
        vec![0, 1, 2],
        vec![root(3, Some((1, 2))), leaf(0, 1), leaf(2, 1)]
    ));
    assert!(rejected(
        vec![0, 1, 2],
        vec![root(3, Some((1, 2))), leaf(0, 3), leaf(3, 0)]
    ));
    assert!(rejected(
        vec![0, 1, 2],
        vec![root(3, Some((0, 1))), leaf(0, 3)]
    ));
    assert!(rejected(vec![0, 1, 2], vec![root(3, None), leaf(0, 3)]));

    let wrong = Constant {
        entry: 1.0,
        every_block_admissible: false,
        rows_of_factors: Some(1),
    };
    assert!(matches!(
        HMatrix::build(&line.tree, &wrong),
        Err(RslabError::DimensionMismatch { .. })
    ));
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

fn residual<T: Sample>(h: &HMatrix<T>, lu: &impl Preconditioner<T>) -> f64 {
    let (n, columns) = (h.n(), 3);
    let b: Mat<T> = random(n, columns, &mut Rng::new(41));
    let mut x = vec![T::zero(); n * columns];
    lu.apply_block(b.col_major(), &mut x, columns, n).unwrap();
    let mut hx = vec![T::zero(); n * columns];
    h.apply_block(&x, &mut hx, columns);
    distance(&Mat::from_col_major(n, columns, hx), &b) / frobenius(&b)
}

fn rounding_of_a_solve_with<T: Sample>(a: &Mat<T>) -> f64 {
    let singular = dense_svd(a.as_ref()).unwrap().s;
    let condition = singular[0] / singular[singular.len() - 1];
    LAPACK_THRESHOLD * a.rows() as f64 * T::UNIT_ROUNDOFF * condition
}

fn rounding_of_a_solve<T: Sample>(h: &HMatrix<T>) -> f64 {
    rounding_of_a_solve_with(&applied(h))
}

fn lu_accuracy_and_preconditioning<T: Sample>() {
    let tol = Some(T::UNIT_ROUNDOFF);
    let cases = [
        ("pairs", Points::<T>::in_pairs(tol)),
        (
            "swapped",
            Points::<T> {
                rows_swapped_in_pairs: true,
                ..Points::in_pairs(tol)
            },
        ),
        ("grid", Points::<T>::on_a_grid(tol)),
    ];
    for (case, points) in cases {
        let h = HMatrix::build(&points.tree, &points).unwrap();
        assert!(h.max_rank() > 0);
        let lu = h.lu(0.0, 0.0).unwrap();
        assert!(residual(&h, &lu) <= rounding_of_a_solve(&h), "{case}");
    }

    for points in [Points::<T>::in_pairs(tol), Points::<T>::on_a_grid(tol)] {
        let h = HMatrix::build(&points.tree, &points).unwrap();
        let floor = rounding_of_a_solve(&h);
        let tols = [1e-1, 1e-3, 1e-5];
        let lus: Vec<_> = tols.iter().map(|&t| h.lu(t, 0.0).unwrap()).collect();
        let res: Vec<f64> = lus.iter().map(|lu| residual(&h, lu)).collect();
        for k in 1..tols.len() {
            let half_order = (tols[k] / tols[k - 1]).sqrt();
            assert!(res[k] <= half_order * res[k - 1] || res[k] <= floor);
        }
        assert!(lus[0].stored() <= lus[2].stored() && lus[0].max_rank() <= lus[2].max_rank());
    }

    let line = Points::<T>::scattered(Some(T::UNIT_ROUNDOFF.sqrt()));
    let h = HMatrix::build(&line.tree, &line).unwrap();
    let lu = h.lu(T::UNIT_ROUNDOFF.sqrt(), 0.0).unwrap();
    let b: Vec<T> = (0..h.n())
        .map(|i| T::of(1.0, i as f64 / h.n() as f64))
        .collect();
    let settings = KrylovSettings::default().with_tol(T::UNIT_ROUNDOFF.sqrt());
    let plain = gmres(&h, &b, &NoPreconditioner, &settings, None).unwrap();
    let with_lu = gmres(&h, &b, &lu, &settings, None).unwrap();
    assert!(with_lu.converged && with_lu.iters < plain.iters);

    let grid = Points::<T>::on_a_grid(tol);
    let hg = HMatrix::build(&grid.tree, &grid).unwrap();
    let factors = hg
        .demoted()
        .lu(<T::Low as Scalar>::EPSILON.sqrt(), 0.0)
        .unwrap();
    let mp = MixedPrecision::new(factors);
    let bg: Vec<T> = (0..hg.n())
        .map(|i| T::of(1.0, i as f64 / hg.n() as f64))
        .collect();
    let set =
        KrylovSettings::default().with_tol(LAPACK_THRESHOLD * hg.n() as f64 * T::UNIT_ROUNDOFF);
    assert!(gmres(&hg, &bg, &mp, &set, None).unwrap().converged);
}

fn matched_lu<T: Sample>() {
    let points = Points::<T>::in_pairs(Some(T::UNIT_ROUNDOFF)).displaced_and_scaled();
    let n = points.n();
    let a = points.exact();
    let (rows, cols): (Vec<usize>, Vec<usize>) = (0..n * n).map(|e| (e % n, e / n)).unzip();
    let entries = GeneralCsc::from_triplets(n, &rows, &cols, a.col_major()).unwrap();
    let transversal = Transversal::of(&entries).unwrap();
    let from = points.rows_from_far_away.as_ref();
    for k in 0..n {
        assert_eq!(from.map(|from| from[transversal.row_of(k)]), Some(k));
    }
    let differs = |of: &dyn Fn(usize) -> f64| (1..n).any(|k| of(k) != of(0));
    assert!(differs(&|i| transversal.scale(i, 0)) && differs(&|j| transversal.scale(0, j)));
    let matched = Points {
        matched: Some(transversal.clone()),
        ..points
    };
    let h = HMatrix::build(&matched.tree, &matched).unwrap();
    assert!(h.max_rank() > 0);
    let solve = transversal.around(h.lu(0.0, 0.0).unwrap());
    let columns = 2 * crate::constants::SWEEP_GROUP_COLS + 1;
    let b: Mat<T> = random(n, columns, &mut Rng::new(43));
    let solved = || {
        let mut x = vec![T::zero(); n * columns];
        solve
            .apply_block(b.col_major(), &mut x, columns, n)
            .unwrap();
        x
    };
    let x = solved();
    for threads in THREADS {
        assert!(on(threads, solved) == x);
    }
    let ax = triple_sum(&a, &Mat::from_col_major(n, columns, x));
    assert!(distance(&ax, &b) / frobenius(&b) <= rounding_of_a_solve_with(&a));
}

#[test]
fn hlu_accuracy_and_preconditioning() {
    on_every_scalar!(lu_accuracy_and_preconditioning);
}

#[test]
fn hlu_matched_and_errors() {
    on_every_scalar!(matched_lu);

    let grid = Points::<f64>::on_a_grid(Some(U64.sqrt()));
    let h = HMatrix::build(&grid.tree, &grid).unwrap();
    let plan = Plan::new(&h.nodes).unwrap();
    let mut made_final = vec![0; h.leaves.len()];
    let mut merges = 0;
    for op in &plan.ops {
        match *op {
            Op::Factor { leaf, .. } | Op::Solve { leaf, .. } => made_final[leaf as usize] += 1,
            Op::Merge(_) => merges += 1,
            Op::Settle { .. }
            | Op::PushTo { .. }
            | Op::Product { .. }
            | Op::Combine { .. }
            | Op::Done(_) => {}
        }
    }
    assert!(made_final.iter().all(|&t| t == 1) && merges > 0);

    let line = Points::<f64>::scattered(None);
    let rank_one = HMatrix::build(
        &line.tree,
        &Constant {
            entry: 1.0,
            every_block_admissible: false,
            rows_of_factors: None,
        },
    )
    .unwrap();
    assert!(matches!(
        rank_one.lu(0.0, 0.0),
        Err(RslabError::NumericallyRankDeficient)
    ));
    let floor = f64::EPSILON.sqrt();
    let raised = rank_one.lu(0.0, floor).unwrap();
    assert!(raised.raised() > 0);
    let mut solved = vec![0.0; line.n()];
    raised.apply(&vec![1.0; line.n()], &mut solved).unwrap();
    assert!(solved.iter().all(|x| x.is_finite()));
    let regular = HMatrix::build(&line.tree, &line).unwrap();
    assert_eq!(regular.lu(0.0, floor).unwrap().raised(), 0);
    let no_dense = HMatrix::build(
        &line.tree,
        &Constant {
            entry: 1.0,
            every_block_admissible: true,
            rows_of_factors: None,
        },
    )
    .unwrap();
    assert!(matches!(
        no_dense.lu(0.0, 0.0),
        Err(RslabError::InvalidInput(_))
    ));
    let lu = regular.lu(0.0, 0.0).unwrap();
    let wrong = line.n() + 1;
    let mut z = vec![0.0; wrong];
    assert!(matches!(
        lu.apply_block(&vec![0.0; wrong], &mut z, 1, wrong),
        Err(RslabError::DimensionMismatch { .. })
    ));
}

fn weak_half_of_a_sum<T: Sample>() {
    let mut rng = Rng::new(53);
    let (m, one) = (12, T::one());
    let (tol, weak) = (T::UNIT_ROUNDOFF.sqrt().sqrt(), T::UNIT_ROUNDOFF.sqrt());
    let strong: [Mat<T>; 2] = [random(m, 1, &mut rng), random(m, 1, &mut rng)];
    let dir: Mat<T> = random(m, 1, &mut rng);
    let faint = [
        Mat::from_fn(m, 1, |i, _| dir[(i, 0)] * T::from_real(weak)),
        random(m, 1, &mut rng),
    ];
    let bound = Bound::Absolute(tol * weak);
    let mut whole = Sum::<T>::zero(2 * m, 2 * m);
    for (at, [u, v]) in [((0, 0), &strong), ((m, m), &faint)] {
        whole.add(one, at, u.as_ref(), v.as_ref(), bound).unwrap();
    }
    whole.settle(bound).unwrap();
    let mut half = Sum::<T>::zero(m, m);
    half.add_part_of(&whole, (m, m), bound).unwrap();
    let passed_down = match &half {
        Sum::Factored { terms, .. } => dense(terms),
        Sum::Dense(entries) => entries.clone(),
    };
    let exact = triple_sum(&faint[0], &faint[1].as_ref().t().to_mat());
    let rounding =
        LAPACK_THRESHOLD * T::UNIT_ROUNDOFF * frobenius(&strong[0]) * frobenius(&strong[1]);
    assert!(distance(&passed_down, &exact) <= tol * weak + rounding);
}

#[test]
fn sum_accumulator_dense_transition_and_weak_half() {
    let (m, n) = (24, 16);
    let mut sum = Sum::<f64>::zero(m, n);
    let bound = Bound::Absolute(0.0);
    let u = Mat::from_fn(m, 1, |i, _| i as f64);
    let v = Mat::from_fn(n, 1, |j, _| j as f64);
    sum.add(1.0, (0, 0), u.as_ref(), v.as_ref(), bound).unwrap();
    let eye = Mat::identity(n);
    let offset = m - n;
    sum.add(-1.0, (offset, 0), eye.as_ref(), eye.as_ref(), bound)
        .unwrap();
    let mut leaf = Leaf::Dense(Mat::zeros(m, n));
    sum.add_to(&mut leaf, bound).unwrap();
    let Leaf::Dense(entries) = leaf else {
        unreachable!()
    };
    let expected = Mat::from_fn(m, n, |i, j| {
        (i * j) as f64 - if i == offset + j { 1.0 } else { 0.0 }
    });
    assert_eq!(entries, expected);

    on_every_scalar!(weak_half_of_a_sum);
}

fn scattered_supports(n: usize) -> Vec<Bounds> {
    let mut rng = Rng::new(29);
    let mut coord = || rng.range(-0.5, 0.5);
    (0..n)
        .map(|_| {
            let at = [coord(), coord(), 0.1 * coord()];
            Bounds::new(at, [at[0] + 0.01, at[1] + 0.02, at[2]])
        })
        .collect()
}

fn leaves(tree: &ClusterTree) -> impl Iterator<Item = usize> + '_ {
    let clusters = tree.clusters();
    (0..clusters.len()).filter(|&at| clusters[at].children.is_none())
}

#[test]
fn cluster_tree_bisection_groups_parts_and_bounds() {
    let supports = scattered_supports(300);
    for halving in [Halving::Median, Halving::Middle] {
        let tree = ClusterTree::bisected(&supports, 16, halving).unwrap();
        let mut seen = vec![0usize; supports.len()];
        for leaf in leaves(&tree) {
            assert!(tree.unknowns(leaf).len() <= 16);
            tree.unknowns(leaf).iter().for_each(|&u| seen[u] += 1);
        }
        assert!(seen.iter().all(|&t| t == 1));
    }

    let line = [0.0, 0.1, 0.2, 10.0].map(|x| Bounds::point([x, 0.0, 0.0]));
    let halves = |h| {
        let t = ClusterTree::bisected(&line, 2, h).unwrap();
        let (a, b) = t.clusters()[0].children.unwrap();
        (t.unknowns(a).to_vec(), t.unknowns(b).to_vec())
    };
    assert_eq!(halves(Halving::Median), (vec![0, 1], vec![2, 3]));
    assert_eq!(halves(Halving::Middle), (vec![0, 1, 2], vec![3]));
    let same = ClusterTree::bisected(&[Bounds::point([1.0; 3]); 5], 2, Halving::Middle).unwrap();
    assert!(leaves(&same).all(|l| same.unknowns(l).len() <= 2));

    let s200 = &supports[..200];
    let groups: Vec<Vec<usize>> = (0..50).map(|g| vec![g, 199 - g, 50 + g, 149 - g]).collect();
    let tree = ClusterTree::bisected_in_groups(s200, &groups, 8, Halving::Median).unwrap();
    let mut leaf_of = vec![0usize; 200];
    for leaf in leaves(&tree) {
        assert!(tree.unknowns(leaf).len() <= 8);
        tree.unknowns(leaf).iter().for_each(|&u| leaf_of[u] = leaf);
    }
    assert!(groups
        .iter()
        .all(|g| g.iter().all(|&u| leaf_of[u] == leaf_of[g[0]])));
    let bad_g = |g: &[Vec<usize>]| {
        matches!(
            ClusterTree::bisected_in_groups(&supports[..3], g, 8, Halving::Median),
            Err(RslabError::InvalidInput(_))
        )
    };
    assert!(
        bad_g(&[vec![0, 1], vec![1, 2]])
            && bad_g(&[vec![0, 1]])
            && bad_g(&[vec![0, 1, 3], vec![2]])
            && bad_g(&[])
    );

    let part_of = |u: usize| u % 3;
    let parts: Vec<Vec<Vec<usize>>> = (0..3)
        .map(|p| {
            (0..300)
                .filter(|&u| part_of(u) == p)
                .map(|u| vec![u])
                .collect()
        })
        .collect();
    let pref: Vec<&[Vec<usize>]> = parts.iter().map(Vec::as_slice).collect();
    let ptree = ClusterTree::bisected_in_parts(&supports, &pref, 8, Halving::Middle).unwrap();
    let mixed = (0..ptree.clusters().len())
        .filter(|&at| {
            let u = ptree.unknowns(at);
            u.iter().any(|&k| part_of(k) != part_of(u[0]))
        })
        .count();
    assert_eq!(mixed, pref.len() - 1);
    assert!(leaves(&ptree).all(|l| ptree.unknowns(l).len() <= 8));
    let bad_p = |p: &[&[Vec<usize>]]| {
        matches!(
            ClusterTree::bisected_in_parts(&supports[..2], p, 8, Halving::Middle),
            Err(RslabError::InvalidInput(_))
        )
    };
    assert!(bad_p(&[&[vec![0]], &[vec![0], vec![1]]]) && bad_p(&[&[vec![0], vec![1], vec![]]]));
    assert_eq!(
        ClusterTree::bisected_in_parts(
            &supports[..2],
            &[&[vec![0], vec![1]], &[]],
            8,
            Halving::Middle
        )
        .unwrap()
        .n(),
        2
    );

    let btree = ClusterTree::bisected(&supports[..120], 10, Halving::Median).unwrap();
    for (at, around) in btree.bounds(|u| supports[u]).iter().enumerate() {
        let expected = btree
            .unknowns(at)
            .iter()
            .map(|&u| supports[u])
            .reduce(Bounds::joined);
        assert_eq!(Some(*around), expected);
    }
    let unit = Bounds::new([0.0; 3], [1.0, 0.0, 0.0]);
    let at = |x: f64| Bounds::new([x, 0.0, 0.0], [x + 3.0, 0.0, 0.0]);
    assert_eq!(
        (
            unit.diameter(),
            unit.gap(&at(3.0)),
            at(3.0).gap(&unit),
            unit.gap(&at(0.5))
        ),
        (1.0, 2.0, 2.0, 0.0)
    );
    assert!(
        unit.apart(&at(2.0), 1.0)
            && !unit.apart(&at(1.5), 1.0)
            && unit.apart(&at(1.5), 2.0)
            && !unit.apart(&at(1.0), 100.0)
    );
}

#[test]
fn cluster_tree_restriction_cut_and_empty_operator() {
    let empty = ClusterTree::bisected(&[], 8, Halving::Middle).unwrap();
    assert_eq!((empty.n(), empty.clusters().len()), (0, 1));
    let src = Crossed(|_: usize, _: usize| 1.0, CROSS_TOL);
    for h in [
        HMatrix::build(&empty, &src).unwrap(),
        HMatrix::build_symmetric(&empty, &src).unwrap(),
    ] {
        let mut y: Vec<f64> = Vec::new();
        h.product(&[], &mut y, 3).unwrap();
        assert_eq!((h.stored(), h.diagonal().len()), (0, 0));
    }

    let supports = scattered_supports(300);
    let tree = ClusterTree::bisected(&supports, 8, Halving::Middle).unwrap();
    let sets: Vec<Vec<usize>> = (0..tree.clusters().len())
        .map(|at| {
            let mut s = tree.unknowns(at).to_vec();
            s.sort_unstable();
            s
        })
        .collect();
    let kept = |u: usize| (u % 3 == 1).then_some(u / 3);
    let restricted = tree.restricted(kept).unwrap();
    assert_eq!(restricted.n(), 100);
    for at in 0..restricted.clusters().len() {
        let mut back: Vec<usize> = restricted.unknowns(at).iter().map(|&k| 3 * k + 1).collect();
        back.sort_unstable();
        assert!(
            !back.is_empty()
                && sets.iter().any(|set| set
                    .iter()
                    .copied()
                    .filter(|&u| kept(u).is_some())
                    .eq(back.iter().copied()))
        );
    }
    let none = tree.restricted(|_| None).unwrap();
    assert_eq!((none.n(), none.clusters().len()), (0, 1));

    let cut = tree.cut(40);
    assert_eq!(cut.order(), tree.order());
    for at in 0..cut.clusters().len() {
        let mut s = cut.unknowns(at).to_vec();
        s.sort_unstable();
        assert!(sets.contains(&s));
    }
    assert!(leaves(&cut).all(|l| cut.unknowns(l).len() <= 40));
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

fn cross_approximation_properties<T: Sample>() {
    assert!(crossed((60, 45), between_two_segments::<T>).unwrap().1 <= CROSS_TOL);

    let (m, n, weak, tol) = (60, 45, 1e-6, 1e-6);
    let entry = |i: usize, j: usize| {
        let gap = 1.25 + j as f64 / 45.0 - i as f64 / 60.0;
        T::of(weak / gap, weak * gap.sin() / gap)
    };
    let exact = Mat::from_fn(m, n, entry);
    let (rows, cols): (Vec<usize>, Vec<usize>) = ((0..m).collect(), (0..n).collect());
    let rel = cross(&Crossed(entry, tol), &rows, &cols, Bound::Relative(tol)).unwrap();
    let abs = cross(&Crossed(entry, tol), &rows, &cols, Bound::Absolute(tol)).unwrap();
    assert!(abs.rank() < rel.rank());
    assert!(distance(&dense(&abs), &exact) <= tol * (m.min(n) as f64).sqrt());

    let two_part = |i: usize, j: usize| {
        if (i >= 30) == (j >= 30) {
            between_two_segments::<T>(i, j)
        } else {
            T::zero()
        }
    };
    assert!(crossed((60, 60), two_part).unwrap().1 <= CROSS_TOL);

    let tiny = T::EPSILON * T::EPSILON;
    let tiny_piv = |i, j| {
        T::from_real(match (i, j) {
            (0, 0) => 3.0,
            (1, 0) => 7.0,
            (0, _) | (_, 0) => 0.0,
            (1, _) => tiny,
            _ => 1.0,
        })
    };
    assert!(crossed((16, 16), tiny_piv).unwrap().1 <= CROSS_TOL);

    let (rank, err) = crossed((60, 45), |i, j| {
        if i < 30 {
            T::zero()
        } else {
            between_two_segments::<T>(i, j)
        }
    })
    .unwrap();
    assert!(rank >= 1 && err <= CROSS_TOL);
    assert_eq!(crossed((60, 45), |_, _| T::zero()), Some((0, 0.0)));

    let full: Mat<T> = random(40, 40, &mut Rng::new(53));
    assert_eq!(crossed((40, 40), |i, j| full[(i, j)]), None);
}

#[test]
fn cross_approximation_handles_kernels_bounds_and_edge_cases() {
    on_every_scalar!(cross_approximation_properties);
}

fn orthonormal<T: Sample>(rows: usize, cols: usize, rng: &mut Rng) -> Mat<T> {
    let qr = Qr::of(random::<T>(rows, cols, rng));
    qr.q_times(Mat::<T>::identity(cols).as_ref())
}

fn cross_frobenius_and_probing<T: Sample>() {
    let tol = CROSS_TOL;
    let mut rng = Rng::new(71);

    let (m, n, k) = (36, 36, 18);
    let u_orth: Mat<T> = orthonormal(m, k, &mut rng);
    let v_orth: Mat<T> = orthonormal(n, k, &mut rng);
    let mut singular = vec![0.5 * tol; k];
    singular[0] = 1.0;
    singular[1] = 0.8;
    let u_scaled = Mat::from_fn(m, k, |i, c| u_orth[(i, c)] * T::from_real(singular[c]));
    let full = of_factors(&u_scaled, &v_orth);
    let exact = dense(&full);
    let exact_fro = frobenius(&exact);
    let rounding = rounding_over_the_norm::<T>(m, n) * exact_fro;

    let mut fro_cut = full.clone();
    fro_cut.truncate_frobenius(Bound::Relative(tol)).unwrap();
    assert!(fro_cut.rank() > 2 && fro_cut.rank() < k);
    assert!(distance(&dense(&fro_cut), &exact) <= tol * exact_fro + rounding);

    let mut abs_cut = full.clone();
    abs_cut.truncate_frobenius(Bound::Absolute(tol)).unwrap();
    assert!(abs_cut.rank() > 2 && abs_cut.rank() < k);
    assert!(distance(&dense(&abs_cut), &exact) <= tol + rounding);

    let mut dropped = full.clone();
    dropped
        .truncate_frobenius(Bound::Absolute(2.0 * exact_fro))
        .unwrap();
    assert_eq!(dropped.rank(), 0);

    let exact_cut = dense(&fro_cut);
    let times =
        |a: &Mat<T>, f: f64| Mat::from_fn(a.rows(), a.cols(), |i, j| a[(i, j)] * T::from_real(f));
    for exponent in [-70, 30] {
        let scale = 2f64.powi(exponent);
        let mut block = of_factors(&times(&u_scaled, scale), &v_orth);
        block.truncate_frobenius(Bound::Relative(tol)).unwrap();
        assert_eq!(block.rank(), fro_cut.rank());
        let err = distance(&times(&dense(&block), 1.0 / scale), &exact_cut);
        let limit = rounding_over_the_norm::<T>(m, n) * frobenius(&exact_cut);
        assert!(
            err <= limit,
            "type={} exp={} rank={} err={err:e} limit={limit:e}",
            std::any::type_name::<T>(),
            exponent,
            block.rank()
        );
    }

    let (m_out, n_out) = (32, 24);
    let smooth_norm = frobenius(&Mat::from_fn(m_out - 1, n_out, |i, j| {
        between_two_segments::<T>(i, j)
    }));
    let outlier = |i: usize, j: usize| {
        if i + 1 < m_out {
            between_two_segments::<T>(i, j) * T::from_real(1.0 / smooth_norm)
        } else {
            let sign = if j.is_multiple_of(2) { 1.0 } else { -1.0 };
            T::from_real(sign * 5.0 * tol / (n_out as f64).sqrt())
        }
    };
    let (rank_out, err_out) = crossed((m_out, n_out), outlier).unwrap();
    assert!(rank_out >= 2 && err_out <= tol);

    let (m_sub, n_sub) = (14, 14);
    let small_rows = |i: usize, j: usize| {
        if i < 8 && j < 2 {
            T::from_real(0.25)
        } else if i >= 8 {
            let k = i - 8;
            if j == 2 + 2 * k || j == 3 + 2 * k {
                T::from_real(0.45 * tol / 2.0_f64.sqrt())
            } else {
                T::zero()
            }
        } else {
            T::zero()
        }
    };
    let (rank_sub, err_sub) = crossed((m_sub, n_sub), small_rows).unwrap();
    assert!(rank_sub >= 4 && err_sub <= tol);

    let (m_sp, n_sp, k_sp) = (48, 48, 16);
    let u_sp: Mat<T> = orthonormal(m_sp, k_sp, &mut rng);
    let v_sp: Mat<T> = orthonormal(n_sp, k_sp, &mut rng);
    let mut s_sp = vec![0.7 * tol; k_sp];
    s_sp[0] = 1.0;
    s_sp[1] = 0.8;
    s_sp[2] = 0.2;
    s_sp[3] = 0.05;
    let u_sp_s = Mat::from_fn(m_sp, k_sp, |i, c| u_sp[(i, c)] * T::from_real(s_sp[c]));
    let plateau = dense(&of_factors(&u_sp_s, &v_sp));
    let (rank_sp, err_sp) = crossed((m_sp, n_sp), |i, j| plateau[(i, j)]).unwrap();
    assert!(rank_sp > 4 && err_sp <= tol);

    let (m_g, n_g, k_g) = (48, 48, 24);
    let u_g: Mat<T> = orthonormal(m_g, k_g, &mut rng);
    let v_g: Mat<T> = orthonormal(n_g, k_g, &mut rng);
    let u_g_s = Mat::from_fn(m_g, k_g, |i, c| {
        u_g[(i, c)] * T::from_real(0.55_f64.powi(c as i32))
    });
    let geom = dense(&of_factors(&u_g_s, &v_g));
    let rows_g: Vec<usize> = (0..m_g).collect();
    let cols_g: Vec<usize> = (0..n_g).collect();
    let geom_fro = frobenius(&geom);
    for test_tol in [1e-3, 1e-4, 1e-5] {
        if test_tol < 100.0 * T::EPSILON {
            continue;
        }
        let src = Crossed(|i, j| geom[(i, j)], test_tol);
        if let Some(block) = cross(&src, &rows_g, &cols_g, Bound::Relative(test_tol)) {
            let rel_err = distance(&dense(&block), &geom) / geom_fro;
            assert!(
                rel_err <= test_tol,
                "tol={test_tol:e} rank={} rel_err={rel_err:e}",
                block.rank()
            );
        }
    }
}

#[test]
fn cross_approximation_enforces_frobenius_bound_and_probing() {
    on_every_scalar!(cross_frobenius_and_probing);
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
        let tree = ClusterTree::bisected(&supports, 16, Halving::Median).unwrap();
        Symmetric {
            at: supports.iter().map(Bounds::centre).collect(),
            boxes: tree.bounds(|u| supports[u]),
            tree,
            tol,
        }
    }

    fn build_pair<T: Sample>(&self) -> (Mat<T>, HMatrix<T>, HMatrix<T>) {
        let n = self.at.len();
        let exact = Mat::from_fn(n, n, |i, j| self.entry(i, j));
        let full = HMatrix::build(&self.tree, self).unwrap();
        let half = HMatrix::build_symmetric(&self.tree, self).unwrap();
        (exact, full, half)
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
        let trees = (
            ClusterTree::bisected(rows, 48, Halving::Median).unwrap(),
            ClusterTree::bisected(cols, 8, Halving::Median).unwrap(),
        );
        Between {
            at: (
                rows.iter().map(Bounds::centre).collect(),
                cols.iter().map(Bounds::centre).collect(),
            ),
            boxes: (trees.0.bounds(|u| rows[u]), trees.1.bounds(|u| cols[u])),
            trees,
            tol,
        }
    }

    fn build<T: Sample>(&self) -> HMatrix<T> {
        HMatrix::build_between(&self.trees.0, &self.trees.1, self).unwrap()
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

fn read_on_rows_and_columns<T: Sample>(h: &HMatrix<T>, rows: &[usize], cols: &[usize], tol: f64) {
    let (m, n) = (rows.len(), cols.len());
    let exact = Mat::from_fn(m, n, |i, j| h.entry(rows[i], cols[j]));
    let mut read = vec![T::zero(); m * n];
    h.dense_block(rows, cols, &mut read).unwrap();
    let rounding = rounding_over_the_norm::<T>(m, n) * frobenius(&exact);
    assert!(distance(&Mat::from_col_major(m, n, read), &exact) <= rounding);
    let block = h.low_rank_block(rows, cols, tol).unwrap();
    let mut product = Mat::zeros(m, n);
    let (u, v) = block.factors();
    crate::dense::mat::gemm(product.as_mut(), false, u, v.t(), T::one());
    let bound =
        (h.leaves.len() + 1) as f64 * tol * (m.min(n) as f64).sqrt() * frobenius(&exact) + rounding;
    assert!(distance(&product, &exact) <= bound);
}

fn symmetric_between_and_reads<T: Sample>() {
    let tol = T::UNIT_ROUNDOFF.sqrt();
    let source = Symmetric::scattered(tol);
    let n = source.at.len();
    let (exact, full, half) = source.build_pair::<T>();
    let bound = (n as f64).sqrt() * tol * frobenius(&exact)
        + rounding_over_the_norm::<T>(n, n) * frobenius(&exact);
    for h in [&full, &half] {
        assert!(distance(&applied(h), &exact) <= bound);
    }
    assert!(half.stored() < full.stored());
    assert!(matches!(
        half.lu(tol, 0.0),
        Err(RslabError::InvalidInput(_))
    ));

    let in_field = full.stored() * std::mem::size_of::<T>();
    let kept = full.clone().rounded(0.0);
    assert_eq!(kept.bytes(), in_field);
    assert!(applied(&kept) == applied(&full));
    let loose = 1e-2;
    let rounded = full.clone().rounded(loose);
    assert_eq!(rounded.stored(), full.stored());
    assert_eq!(
        rounded.bytes() < in_field,
        std::mem::size_of::<T::Low>() < std::mem::size_of::<T>()
    );
    assert!(
        distance(&applied(&rounded), &applied(&full))
            <= loose / crate::constants::SINGLE_MARGIN * frobenius(&applied(&full))
    );
    let lu = rounded.lu(0.0, 0.0).unwrap();
    assert!(residual(&rounded, &lu) <= rounding_of_a_solve(&rounded));

    let src_c = Symmetric::scattered(CROSS_TOL);
    let (exact_c, full_c, half_c) = src_c.build_pair::<T>();
    let rounded_c = half_c.clone().rounded(1.0);
    let rows: Vec<usize> = (0..n).rev().step_by(7).collect();
    let cols: Vec<usize> = (0..n).filter(|j| j % 5 == 2 || *j < 20).collect();
    for h in [&full_c, &half_c, &rounded_c] {
        let read = Mat::from_fn(n, n, |i, j| h.entry(i, j));
        assert!(
            distance(&read, &applied(h)) <= rounding_over_the_norm::<T>(n, n) * frobenius(&read)
        );
        assert!(h.diagonal() == (0..n).map(|i| read[(i, i)]).collect::<Vec<_>>());
        let mut bytes = Vec::new();
        h.le_bytes(&mut bytes);
        assert_eq!(bytes.len(), h.bytes());
        assert!(h.product_bytes(3) >= 2 * n * 3 * std::mem::size_of::<T>());
        read_on_rows_and_columns(h, &rows, &cols, tol);
        read_on_rows_and_columns(h, &cols, &rows, tol);
        read_on_rows_and_columns(h, &rows[..1], &rows[..1], tol);
    }
    let bound_c = (n as f64).sqrt() * CROSS_TOL * frobenius(&exact_c)
        + rounding_over_the_norm::<T>(n, n) * frobenius(&exact_c);
    assert!(distance(&Mat::from_fn(n, n, |i, j| half_c.entry(i, j)), &exact_c) <= bound_c);
    assert_eq!(
        src_c
            .tree
            .blocks_symmetric(|r, c| BlockSource::<T>::admissible(&src_c, r, c))
            .len(),
        half_c.leaves.len()
    );
    let tri_c = HMatrix::<T>::build_triangle(&src_c.tree, &src_c).unwrap();
    assert_eq!(
        src_c
            .tree
            .blocks_of_a_triangle(|r, c| BlockSource::<T>::admissible(&src_c, r, c))
            .len(),
        tri_c.leaves.len()
    );
    assert!(distance(&Mat::from_fn(n, n, |i, j| tri_c.entry(i, j)), &exact_c) <= bound_c);

    let between = Between::scattered(CROSS_TOL);
    let (m, k) = (between.at.0.len(), between.at.1.len());
    let exact_b: Mat<T> = Mat::from_fn(m, k, |i, j| between.entry(i, j));
    let hb: HMatrix<T> = between.build();
    let mut prod = vec![T::zero(); m * k];
    hb.product(Mat::<T>::identity(k).col_major(), &mut prod, k)
        .unwrap();
    let prod_m = Mat::from_col_major(m, k, prod);
    let bound_b = (m.max(k) as f64).sqrt() * CROSS_TOL * frobenius(&exact_b)
        + rounding_over_the_norm::<T>(m, k) * frobenius(&exact_b);
    assert!(distance(&prod_m, &exact_b) <= bound_b && hb.stored() < m * k);
    let read_b = Mat::from_fn(m, k, |i, j| hb.entry(i, j));
    assert!(distance(&read_b, &prod_m) <= rounding_over_the_norm::<T>(m, k) * frobenius(&read_b));
    assert_eq!(
        between
            .trees
            .0
            .blocks_between(&between.trees.1, |r, c| BlockSource::<T>::admissible(
                &between, r, c
            ))
            .len(),
        hb.leaves.len()
    );
    let mut short = vec![T::zero(); m];
    assert!(matches!(
        hb.product(&short.clone(), &mut short, 1),
        Err(RslabError::DimensionMismatch { .. })
    ));
    assert!(matches!(
        hb.lu(CROSS_TOL, 0.0),
        Err(RslabError::InvalidInput(_))
    ));
    let brows: Vec<usize> = (0..m).step_by(3).collect();
    let bcols: Vec<usize> = (0..k).rev().step_by(2).collect();
    read_on_rows_and_columns(&hb, &brows, &bcols, tol);
    read_on_rows_and_columns(&hb, &[], &bcols, tol);
    assert!(hb.dense_block(&brows, &bcols, &mut [T::zero(); 1]).is_err());
    assert!(hb.low_rank_block(&[m], &bcols, tol).is_err());
}

#[test]
fn symmetric_between_rounded_and_block_reads() {
    on_every_scalar!(symmetric_between_and_reads);
}

fn thread_determinism_and_into_lu<T: Sample>() {
    let tol = T::UNIT_ROUNDOFF.sqrt();
    let grid = Points::<T>::on_a_grid(Some(tol));
    let n = grid.n();

    let b1: Mat<T> = random(n, 1, &mut Rng::new(43));
    let factor_and_solve = |threads: usize| {
        on(threads, || {
            let h = HMatrix::build(&grid.tree, &grid).unwrap();
            let lu = h.lu(tol, 0.0).unwrap();
            let mut x = vec![T::zero(); n];
            lu.apply(b1.col_major(), &mut x).unwrap();
            x
        })
    };
    let alone = factor_and_solve(1);
    for threads in THREADS {
        assert!(factor_and_solve(threads) == alone);
    }

    let h = HMatrix::build(&grid.tree, &grid).unwrap();
    let mut x_into = vec![T::zero(); n];
    let lu = h.clone().into_lu(tol, 0.0).unwrap();
    lu.apply(b1.col_major(), &mut x_into).unwrap();
    assert!(x_into == alone);

    let cols = 2 * crate::constants::SWEEP_GROUP_COLS + 1;
    let bm: Mat<T> = random(n, cols, &mut Rng::new(47));
    let solve_block = |threads: usize| {
        let mut x = vec![T::zero(); n * cols];
        on(threads, || {
            lu.apply_block(bm.col_major(), &mut x, cols, n).unwrap()
        });
        x
    };
    let blk1 = solve_block(1);
    for threads in THREADS {
        assert!(solve_block(threads) == blk1);
    }

    let scattered = Symmetric::scattered(tol);
    let half: HMatrix<T> = HMatrix::build_symmetric(&scattered.tree, &scattered).unwrap();
    let apart = Between::scattered(tol);
    let between: HMatrix<T> = apart.build();
    let rounded = half.clone().rounded(1.0);
    for (mat, from) in [
        (&h, h.n()),
        (&half, half.n()),
        (&between, apart.at.1.len()),
        (&rounded, rounded.n()),
    ] {
        let x: Mat<T> = random(from, 3, &mut Rng::new(67));
        let mul = |threads: usize| {
            let mut y = vec![T::zero(); mat.n() * 3];
            on(threads, || mat.product(x.col_major(), &mut y, 3).unwrap());
            y
        };
        let y1 = mul(1);
        for threads in THREADS {
            assert!(mul(threads) == y1);
        }
    }
}

#[test]
fn hmatrix_and_hlu_are_deterministic_across_threads() {
    on_every_scalar!(thread_determinism_and_into_lu);
}

fn noncontiguous_block_reads_for<T: Sample>() {
    let tol = T::UNIT_ROUNDOFF.sqrt();
    let src = Symmetric::scattered(tol);
    let full: HMatrix<T> = HMatrix::build(&src.tree, &src).unwrap();
    let sym: HMatrix<T> = HMatrix::build_symmetric(&src.tree, &src).unwrap();
    let n = full.n();
    let cases = [
        (vec![0, n - 1], vec![0, n - 1]),
        (vec![n - 1, 0, n / 2], vec![1, n - 2, n / 3]),
        (
            (0..n).step_by(7).rev().collect(),
            (2..n).step_by(9).collect(),
        ),
    ];
    for h in [&full, &sym] {
        for (rows, cols) in &cases {
            let mut got = vec![T::zero(); rows.len() * cols.len()];
            h.dense_block(rows, cols, &mut got).unwrap();
            let want = Mat::from_fn(rows.len(), cols.len(), |i, j| h.entry(rows[i], cols[j]));
            let bound = rounding_over_the_norm::<T>(rows.len(), cols.len()) * frobenius(&want);
            assert!(distance(&Mat::from_col_major(rows.len(), cols.len(), got), &want) <= bound);
        }
    }
}

#[test]
fn noncontiguous_block_reads_match_entries() {
    on_every_scalar!(noncontiguous_block_reads_for);
}

#[test]
fn cross_stops_when_remaining_entries_lie_at_single_precision_roundoff() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Counting {
        u: Vec<Complex<f32>>,
        v: Vec<Complex<f32>>,
        m: usize,
        reads: AtomicUsize,
    }

    impl Entries<Complex<f32>> for Counting {
        fn entry(&self, i: usize, j: usize) -> Complex<f32> {
            self.reads.fetch_add(1, Ordering::Relaxed);
            let mut sum = Complex::new(0.0f32, 0.0f32);
            for k in 0..2 {
                sum += self.u[k * self.m + i] * self.v[k * self.m + j];
            }
            sum
        }
    }

    let m = 256;
    let mut u = Vec::with_capacity(2 * m);
    let mut v = Vec::with_capacity(2 * m);
    for k in 0..2 {
        for i in 0..m {
            let t = (i + 1) as f32 / m as f32;
            u.push(Complex::new(10.0 * (t + 0.3 * k as f32), -5.0 * t));
            v.push(Complex::new(10.0 * (1.0 - t + 0.2 * k as f32), 4.0 * t));
        }
    }
    let src = Counting {
        u,
        v,
        m,
        reads: AtomicUsize::new(0),
    };
    let idx: Vec<usize> = (0..m).collect();
    let lr = cross(&src, &idx, &idx, Bound::Absolute(1e-4)).expect("rank-2 block compresses");
    assert_eq!(lr.rank(), 2);
    assert!(
        src.reads.load(Ordering::Relaxed) < m * m / 4,
        "cross scanned {} entries on a rank-2 {m}x{m} block",
        src.reads.load(Ordering::Relaxed)
    );
}

fn check_lowered_plan(plan: &Plan<'_>) {
    let _graph = plan.graph_with_barriers(&[]);
    let mut settles = 0usize;
    let mut push_tos = 0usize;
    let mut combines = 0usize;
    let mut expected_pushes = vec![0usize; plan.spots.len()];
    let mut actual_pushes = vec![0usize; plan.spots.len()];
    for &op in &plan.ops {
        match op {
            Op::Settle { at, kids } => {
                settles += 1;
                assert_eq!(expected_pushes[at as usize], 0);
                expected_pushes[at as usize] = kids as usize;
            }
            Op::PushTo { from, .. } => {
                push_tos += 1;
                actual_pushes[from as usize] += 1;
            }
            Op::Combine { .. } => combines += 1,
            Op::Merge(_)
            | Op::Product { .. }
            | Op::Factor { .. }
            | Op::Solve { .. }
            | Op::Done(_) => {}
        }
    }
    assert_eq!(expected_pushes, actual_pushes);
    assert!(
        settles > 0 && push_tos > 0 && combines > 0,
        "expected Settle/PushTo/Combine ops, got settles={settles} push_tos={push_tos} combines={combines}"
    );
}

#[test]
fn plan_lower_fan_in_and_hlu_hldlt_thread_bit_identity() {
    let tol = U64.sqrt();
    let source = Symmetric::scattered(tol);
    let (_, full, half) = source.build_pair::<f64>();
    check_lowered_plan(&Plan::new(&full.nodes).unwrap());
    check_lowered_plan(&super::ldlt::build_sym_plan(&half.nodes).unwrap());

    let n = full.n();
    let b: Mat<f64> = random(n, 3, &mut Rng::new(71));
    let solve_lu = |threads: usize| {
        on(threads, || {
            let fac = full.lu(tol, 0.0).unwrap();
            let mut x = vec![0.0; n * 3];
            fac.apply_block(b.col_major(), &mut x, 3, n).unwrap();
            (fac.stored(), x)
        })
    };
    let solve_ldlt = |threads: usize| {
        on(threads, || {
            let fac = half.ldlt(tol, 0.0).unwrap();
            let mut x = vec![0.0; n * 3];
            fac.apply_block(b.col_major(), &mut x, 3, n).unwrap();
            (fac.stored(), x)
        })
    };
    let lu1 = solve_lu(1);
    let ldlt1 = solve_ldlt(1);
    for threads in THREADS {
        assert_eq!(solve_lu(threads), lu1, "HLu differs on {threads} threads");
        assert_eq!(
            solve_ldlt(threads),
            ldlt1,
            "HLdlt differs on {threads} threads"
        );
    }
}

#[test]
fn disjoint_far_fields_keep_their_support_in_matched_order() {
    type C = Complex<f64>;
    let nd = 48;
    let rows: Vec<_> = (0..nd).step_by(2).flat_map(|i| [i + nd, i]).collect();
    let cols: Vec<_> = (1..nd).step_by(2).rev().flat_map(|j| [j, j + nd]).collect();
    let value = |i: usize, j: usize| {
        assert_eq!(i < nd, j < nd);
        C::new((1 + i) as f64, 1.0) * C::new(1.0, (1 + j) as f64) / (nd * nd) as f64
    };
    let tol = rounding_over_the_norm::<C>(nd, nd);
    let assemble = |r: &[usize], c: &[usize]| {
        LowRank::direct_sum(
            r,
            c,
            |i| i < nd,
            |_, rs, cs, b| cross(&value, rs, cs, b),
            tol,
        )
        .unwrap()
    };
    let block = assemble(&rows, &cols);
    for (c, &j) in cols.iter().enumerate() {
        for (r, &i) in rows.iter().enumerate() {
            let found: C = (0..block.rank())
                .map(|k| block.u()[k * rows.len() + r] * block.v()[k * cols.len() + c])
                .sum();
            if (i < nd) == (j < nd) {
                let expected = value(i, j);
                assert!((found - expected).norm() <= tol * expected.norm());
            } else {
                assert_eq!(found, C::default());
            }
        }
    }
    let empty = assemble(&[1, 2], &[nd, nd + 1]);
    assert_eq!(empty.rank(), 0);
}

#[test]
fn scaled_restriction_follows_mirrored_and_split_leaves() {
    type C = Complex<f64>;
    struct Outer;
    impl Entries<C> for Outer {
        fn entry(&self, i: usize, j: usize) -> C {
            let at = |i| C::new(1.0, i as f64 / LEAF as f64);
            at(i) * at(j)
        }
    }
    impl BlockSource<C> for Outer {
        fn admissible(&self, r: usize, c: usize) -> bool {
            r != c
        }
        fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<C>> {
            cross(self, rows, cols, Bound::Relative(CROSS_TOL))
        }
    }
    let tree = Symmetric::scattered(CROSS_TOL).tree;
    let h = HMatrix::build_symmetric(&tree, &Outer).unwrap();
    let n = tree.n();
    let rows = &tree.order()[..LEAF];
    let cols = &tree.order()[n - LEAF..];
    let split: Vec<_> = tree.order().iter().rev().step_by(3).copied().collect();
    let weights = |i: usize| C::new((i % LEAF) as f64, 1.0);
    for a in [&h, &h.clone().rounded(1.0)] {
        for (r, c) in [(rows, cols), (cols, rows), (&split[..], tree.order())] {
            let expected = Mat::from_fn(r.len(), c.len(), |i, j| {
                a.entry(r[i], c[j]) * weights(r[i]) * weights(c[j])
            });
            let bound = CROSS_TOL * frobenius(&expected);
            let scaled = |&i: &usize| (i, weights(i));
            let b = a
                .projected_block(
                    r.iter().map(scaled),
                    c.iter().map(scaled),
                    |v| v,
                    Bound::Absolute(bound),
                )
                .unwrap();
            assert!(distance(&dense(&b), &expected) <= bound);
        }
    }
}
