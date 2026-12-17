//! The hierarchical matrix of a kernel on stacked planes of points through
//! its phases: the build, the LU factorization at a truncation tolerance, a
//! product, the product of the matrix in symmetric storage and of that
//! matrix with its blocks rounded at the tolerance, the time to read one
//! of its entries, the product
//! of the block between the lower and the upper half of the planes on two
//! trees, a solve with the factors (each the fastest of five), and GMRES
//! with the factors as the preconditioner. One JSON line with the wall times,
//! the scalars and ranks of the matrix and the factors and the iterations.
//! The product and the solve take a block of right-hand sides (8 unless
//! given). The timed phases record into an rsprobe context,
//! written to the path in `RSPROBE_RECORD` for `python -m rsprobe report`
//! (with `--features rsprobe/on` only), at the level of `RSPROBE_LEVEL`
//! (`debug` shows the truncations and products below the phases).
//!
//! `cargo run --release --example hmatrix_bench -- [edge] [planes] [leaf] [tol] [threads] [double|single] [right-hand sides] [median|middle]`
//!
//! The points are `planes` square grids of `edge x edge` points, stacked at
//! twice the grid spacing, so that a leaf has near neighbours in its plane
//! and in the planes above and below, as the unknowns of a layered circuit
//! have. The kernel is a retarded potential `exp(-i k r) / (r + h)` with a
//! heavier diagonal. The tree is bisected at the median or at the middle
//! of a cluster, a block of clusters is admissible where the smaller
//! diameter is at most the distance, and its factors come from the cross
//! approximation of the library.
use num_complex::Complex;
use rslab::hmatrix::{
    cross, BlockSource, Bound, Bounds, ClusterTree, Entries, HLu, HMatrix, Halving, LowRank,
};
use rslab::{gmres, KrylovSettings, LinearOperator, MixedPrecision, Preconditioner};
use rspool::{install, Pool, Workers};
use std::sync::Arc;
use std::time::Instant;

type C = Complex<f64>;

const WAVE_NUMBER: f64 = 2.0;
const DIAGONAL: f64 = 4.0;
const SOLVES_TIMED: usize = 5;
const ENTRIES_READ: usize = 1 << 20;

struct Planes {
    at: Vec<[f64; 3]>,
    spacing: f64,
    boxes: Vec<Bounds>,
    tol: f64,
}

impl Entries<C> for Planes {
    fn entry(&self, i: usize, j: usize) -> C {
        if i == j {
            return C::new(DIAGONAL / self.spacing, 0.0);
        }
        let r = (0..3)
            .map(|k| (self.at[i][k] - self.at[j][k]).powi(2))
            .sum::<f64>()
            .sqrt();
        C::from_polar(1.0 / (r + self.spacing), -WAVE_NUMBER * r)
    }
}

impl BlockSource<C> for Planes {
    fn admissible(&self, rows: usize, cols: usize) -> bool {
        self.boxes[rows].apart(&self.boxes[cols], 1.0)
    }

    fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<C>> {
        cross(self, rows, cols, Bound::Relative(self.tol))
    }
}

struct Halves<'a> {
    planes: &'a Planes,
    first_column: usize,
    boxes: (Vec<Bounds>, Vec<Bounds>),
}

impl Entries<C> for Halves<'_> {
    fn entry(&self, i: usize, j: usize) -> C {
        self.planes.entry(i, self.first_column + j)
    }
}

impl BlockSource<C> for Halves<'_> {
    fn admissible(&self, rows: usize, cols: usize) -> bool {
        self.boxes.0[rows].apart(&self.boxes.1[cols], 1.0)
    }

    fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<C>> {
        cross(self, rows, cols, Bound::Relative(self.planes.tol))
    }
}

enum Factors {
    Double(HLu<C>),
    Single(MixedPrecision<HLu<Complex<f32>>>),
}

impl Factors {
    fn apply_block(&self, x: &[C], out: &mut [C], nrhs: usize, n: usize) {
        let r = match self {
            Factors::Double(lu) => lu.apply_block(x, out, nrhs, n),
            Factors::Single(lu) => lu.apply_block(x, out, nrhs, n),
        };
        r.expect("right-hand sides of the order of the matrix");
    }

    fn gmres_iters(&self, h: &HMatrix<C>, b: &[C], settings: &KrylovSettings) -> usize {
        let out = match self {
            Factors::Double(lu) => gmres(h, b, lu, settings, None),
            Factors::Single(lu) => gmres(h, b, lu, settings, None),
        };
        out.expect("vectors of the order of the matrix").iters
    }

    fn stats(&self) -> (usize, usize) {
        match self {
            Factors::Double(lu) => (lu.stored(), lu.max_rank()),
            Factors::Single(lu) => (lu.inner().stored(), lu.inner().max_rank()),
        }
    }
}

fn run_timed<R>(
    ctx: &rslab::rsprobe::Context,
    workers: Option<&Arc<dyn Pool>>,
    f: impl FnOnce() -> R,
) -> (f64, R) {
    let t = Instant::now();
    let probed = || {
        let _on = ctx.enter();
        f()
    };
    let out = match workers {
        Some(w) => install(w.clone(), probed),
        None => probed(),
    };
    (t.elapsed().as_secs_f64(), out)
}

fn fastest(
    ctx: &rslab::rsprobe::Context,
    workers: Option<&Arc<dyn Pool>>,
    mut f: impl FnMut(),
) -> f64 {
    (0..SOLVES_TIMED)
        .map(|_| run_timed(ctx, workers, &mut f).0)
        .fold(f64::INFINITY, f64::min)
}

fn main() {
    let arg = |k: usize| std::env::args().nth(k);
    let edge: usize = arg(1).and_then(|s| s.parse().ok()).unwrap_or(48);
    let planes: usize = arg(2).and_then(|s| s.parse().ok()).unwrap_or(4);
    let leaf: usize = arg(3).and_then(|s| s.parse().ok()).unwrap_or(64);
    let tol: f64 = arg(4).and_then(|s| s.parse().ok()).unwrap_or(1e-5);
    let threads: usize = arg(5).and_then(|s| s.parse().ok()).unwrap_or(1);
    let single = arg(6).as_deref() == Some("single");
    let right_hand_sides: usize = arg(7).and_then(|s| s.parse().ok()).unwrap_or(8);
    let halving = match arg(8).as_deref() {
        Some("middle") => Halving::Middle,
        _ => Halving::Median,
    };
    let spacing = 1.0 / edge as f64;
    let at: Vec<[f64; 3]> = (0..planes * edge * edge)
        .map(|p| {
            [
                (p % edge) as f64 * spacing,
                (p / edge % edge) as f64 * spacing,
                (p / (edge * edge)) as f64 * 2.0 * spacing,
            ]
        })
        .collect();
    let n = at.len();
    let supports: Vec<Bounds> = at.iter().map(|&point| Bounds::point(point)).collect();
    let started = Instant::now();
    let clusters = ClusterTree::bisected(&supports, leaf, halving).expect("a tree of halves");
    let tree_s = started.elapsed().as_secs_f64();
    let source = Planes {
        at,
        spacing,
        boxes: clusters.bounds(|unknown| supports[unknown]),
        tol,
    };
    let level = match std::env::var("RSPROBE_LEVEL").as_deref() {
        Ok("trace") => rslab::rsprobe::Level::TRACE,
        Ok("debug") => rslab::rsprobe::Level::DEBUG,
        _ => rslab::rsprobe::Level::INFO,
    };
    let ctx = rslab::rsprobe::Context::builder().threshold(level).build();
    let workers = (threads > 1)
        .then(|| -> Arc<dyn Pool> { Arc::new(Workers::new(threads).expect("the workers start")) });
    let w = workers.as_ref();

    let (build_s, h) = run_timed(&ctx, w, || {
        HMatrix::build(&clusters, &source).expect("blocks of the sizes of their clusters")
    });
    let (lu_s, factors) = run_timed(&ctx, w, || {
        if single {
            Factors::Single(MixedPrecision::new(
                h.demoted().lu(tol, 0.0).expect("a pivot in every leaf"),
            ))
        } else {
            Factors::Double(h.lu(tol, 0.0).expect("a pivot in every leaf"))
        }
    });

    let x: Vec<C> = (0..n * right_hand_sides)
        .map(|k| C::new((k as f64 * 0.37).sin(), (k as f64 * 0.11).cos()))
        .collect();
    let mut y = vec![C::new(0.0, 0.0); n * right_hand_sides];
    let apply_s = fastest(&ctx, w, || h.apply_block(&x, &mut y, right_hand_sides));
    let half = HMatrix::build_symmetric(&clusters, &source)
        .expect("blocks of the sizes of their clusters");
    let symmetric_apply_s = fastest(&ctx, w, || half.apply_block(&x, &mut y, right_hand_sides));
    let symmetric_scalars = half.stored();
    let rounded = half.rounded(tol);
    let rounded_apply_s = fastest(&ctx, w, || {
        rounded.apply_block(&x, &mut y, right_hand_sides)
    });
    let entry_ns = {
        std::hint::black_box(rounded.entry(0, 0));
        let started = Instant::now();
        for pick in 0..ENTRIES_READ {
            std::hint::black_box(rounded.entry(pick * 7919 % n, pick * 104729 % n));
        }
        started.elapsed().as_secs_f64() * 1e9 / ENTRIES_READ as f64
    };
    let (lower, upper) = supports.split_at(n / 2);
    let tree = |of: &[Bounds]| ClusterTree::bisected(of, leaf, halving).expect("a tree of halves");
    let trees = (tree(lower), tree(upper));
    let halves = Halves {
        planes: &source,
        first_column: lower.len(),
        boxes: (
            trees.0.bounds(|unknown| lower[unknown]),
            trees.1.bounds(|unknown| upper[unknown]),
        ),
    };
    let between = HMatrix::build_between(&trees.0, &trees.1, &halves)
        .expect("blocks of the sizes of their clusters");
    let (from, onto) = (
        upper.len() * right_hand_sides,
        lower.len() * right_hand_sides,
    );
    let between_apply_s = fastest(&ctx, w, || {
        between
            .product(&x[..from], &mut y[..onto], right_hand_sides)
            .expect("vectors of the two halves")
    });
    let mut solved = vec![C::new(0.0, 0.0); n * right_hand_sides];
    let solve_s = fastest(&ctx, w, || {
        factors.apply_block(&x, &mut solved, right_hand_sides, n)
    });
    let settings = KrylovSettings::default().with_tol(1e-8);
    let (gmres_s, iterations) = run_timed(&ctx, w, || factors.gmres_iters(&h, &x[..n], &settings));
    let (factor_scalars, factor_rank) = factors.stats();
    let peak_mb = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            let line = status.lines().find(|line| line.starts_with("VmHWM:"))?;
            line.split_whitespace().nth(1)?.parse::<usize>().ok()
        })
        .map_or(0, |kb| kb / 1024);
    println!(
        "{{\"n\": {n}, \"peak_mb\": {peak_mb}, \"leaf\": {leaf}, \"tol\": {tol:e}, \"threads\": {threads}, \"halving\": \"{halving:?}\", \"tree_s\": {tree_s:.4}, \"build_s\": {build_s:.3}, \
         \"lu_s\": {lu_s:.3}, \"apply_s\": {apply_s:.4}, \"symmetric_apply_s\": {symmetric_apply_s:.4}, \"symmetric_scalars\": {symmetric_scalars}, \"rounded_apply_s\": {rounded_apply_s:.4}, \"rounded_bytes\": {}, \"entry_ns\": {entry_ns:.0}, \"between_apply_s\": {between_apply_s:.4}, \"between_scalars\": {}, \"solve_s\": {solve_s:.4}, \"gmres_s\": {gmres_s:.3}, \"iterations\": {iterations}, \
         \"matrix_scalars\": {}, \"matrix_rank\": {}, \"factor_scalars\": {factor_scalars}, \
         \"factor_rank\": {factor_rank}, \"single\": {single}, \"right_hand_sides\": {right_hand_sides}}}",
        rounded.bytes(),
        between.stored(),
        h.stored(),
        h.max_rank(),
    );
    ctx.param("n", n);
    ctx.param("leaf", leaf);
    ctx.param("threads", threads);
    if let Ok(path) = std::env::var("RSPROBE_RECORD") {
        std::fs::write(path, ctx.record().to_string()).expect("writing the record");
    }
}
