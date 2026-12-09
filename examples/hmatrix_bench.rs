//! The hierarchical matrix of a kernel on stacked planes of points through
//! its phases: the build, the LU factorization at a truncation tolerance, a
//! product, a solve with the factors (the fastest of five), and GMRES with
//! the factors as the preconditioner. One JSON line with the wall times,
//! the scalars and ranks of the matrix and the factors and the iterations.
//! The product and the solve take a block of right-hand sides (8 unless
//! given). The timed phases record into an rsprobe context,
//! written to the path in `RSPROBE_RECORD` for `python -m rsprobe report`
//! (with `--features rsprobe/on` only), at the level of `RSPROBE_LEVEL`
//! (`debug` shows the truncations and products below the phases).
//!
//! `cargo run --release --example hmatrix_bench -- [edge] [planes] [leaf] [tol] [threads] [double|single] [right-hand sides]`
//!
//! The points are `planes` square grids of `edge x edge` points, stacked at
//! twice the grid spacing, so that a leaf has near neighbours in its plane
//! and in the planes above and below, as the unknowns of a layered circuit
//! have. The kernel is a retarded potential `exp(-i k r) / (r + h)` with a
//! heavier diagonal. A block of clusters is admissible where the smaller
//! diameter is at most the distance, and its factors come from a cross
//! approximation with partial pivoting.
use num_complex::Complex;
use rslab::hmatrix::{BlockSource, Cluster, ClusterTree, HMatrix, LowRank};
use rslab::parallel::{install, Pool, Workers};
use rslab::{gmres, KrylovSettings, LinearOperator, MixedPrecision, Preconditioner};
use std::sync::Arc;
use std::time::Instant;

type C = Complex<f64>;

const WAVE_NUMBER: f64 = 2.0;
const DIAGONAL: f64 = 4.0;
const SOLVES_TIMED: usize = 5;

struct Planes {
    at: Vec<[f64; 3]>,
    spacing: f64,
    boxes: Vec<([f64; 3], [f64; 3])>,
    tol: f64,
}

type Tree = (Vec<Cluster>, Vec<([f64; 3], [f64; 3])>);

fn halved(at: &[[f64; 3]], order: &mut [usize], start: usize, leaf: usize, out: &mut Tree) {
    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
    for &i in order.iter() {
        for k in 0..3 {
            lo[k] = lo[k].min(at[i][k]);
            hi[k] = hi[k].max(at[i][k]);
        }
    }
    let here = out.0.len();
    out.0.push(Cluster {
        start,
        len: order.len(),
        children: None,
    });
    out.1.push((lo, hi));
    if order.len() > leaf {
        let axis = (0..3)
            .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])))
            .unwrap_or(0);
        order.sort_by(|&i, &j| at[i][axis].total_cmp(&at[j][axis]));
        let (first, second) = order.split_at_mut(order.len() / 2);
        let a = out.0.len();
        halved(at, first, start, leaf, out);
        let b = out.0.len();
        halved(at, second, start + first.len(), leaf, out);
        out.0[here].children = Some((a, b));
    }
}

impl BlockSource<C> for Planes {
    fn admissible(&self, rows: usize, cols: usize) -> bool {
        let ((amin, amax), (bmin, bmax)) = (self.boxes[rows], self.boxes[cols]);
        let diameter = |lo: [f64; 3], hi: [f64; 3]| {
            (0..3).map(|k| (hi[k] - lo[k]).powi(2)).sum::<f64>().sqrt()
        };
        let gap = (0..3)
            .map(|k| (amin[k] - bmax[k]).max(bmin[k] - amax[k]).max(0.0).powi(2))
            .sum::<f64>()
            .sqrt();
        gap > 0.0 && diameter(amin, amax).min(diameter(bmin, bmax)) <= gap
    }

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

    fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<C>> {
        let (m, n) = (rows.len(), cols.len());
        let (mut u, mut v): (Vec<C>, Vec<C>) = (Vec::new(), Vec::new());
        let (mut k, mut norm2, mut row) = (0usize, 0.0f64, 0usize);
        let mut used = vec![false; m];
        while k < m.min(n) {
            used[row] = true;
            let mut r: Vec<C> = cols.iter().map(|&j| self.entry(rows[row], j)).collect();
            for t in 0..k {
                let scale = u[t * m + row];
                r.iter_mut()
                    .zip(&v[t * n..(t + 1) * n])
                    .for_each(|(x, y)| *x -= scale * y);
            }
            let col = (0..n)
                .max_by(|&a, &b| r[a].norm_sqr().total_cmp(&r[b].norm_sqr()))
                .unwrap_or(0);
            if r[col].norm_sqr() == 0.0 {
                match used.iter().position(|&x| !x) {
                    Some(next) => {
                        row = next;
                        continue;
                    }
                    None => break,
                }
            }
            let pivot = r[col];
            let mut c: Vec<C> = rows
                .iter()
                .map(|&i| self.entry(i, cols[col]) / pivot)
                .collect();
            for t in 0..k {
                let scale = v[t * n + col] / pivot;
                c.iter_mut()
                    .zip(&u[t * m..(t + 1) * m])
                    .for_each(|(x, y)| *x -= scale * y);
            }
            let term2 = c.iter().map(|x| x.norm_sqr()).sum::<f64>()
                * r.iter().map(|x| x.norm_sqr()).sum::<f64>();
            norm2 += term2;
            row = (0..m)
                .filter(|&i| !used[i])
                .max_by(|&a, &b| c[a].norm_sqr().total_cmp(&c[b].norm_sqr()))
                .unwrap_or(0);
            u.extend(c);
            v.extend(r);
            k += 1;
            if term2 <= (self.tol / 10.0).powi(2) * norm2 || used.iter().all(|&x| x) {
                break;
            }
        }
        let mut block = LowRank::new(m, n, k, u, v).ok()?;
        block.truncate(self.tol).ok()?;
        Some(block)
    }
}

fn iterations_of(
    h: &HMatrix<C>,
    b: &[C],
    lu: &impl Preconditioner<C>,
    settings: &KrylovSettings,
) -> usize {
    gmres(h, b, lu, settings, None)
        .expect("vectors of the order of the matrix")
        .iters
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
    let mut order: Vec<usize> = (0..n).collect();
    let mut tree = (Vec::new(), Vec::new());
    halved(&at, &mut order, 0, leaf, &mut tree);
    let source = Planes {
        at,
        spacing,
        boxes: tree.1,
        tol,
    };
    let clusters = ClusterTree::new(order, tree.0).expect("a tree of halves");
    let level = match std::env::var("RSPROBE_LEVEL").as_deref() {
        Ok("trace") => rslab::rsprobe::Level::TRACE,
        Ok("debug") => rslab::rsprobe::Level::DEBUG,
        _ => rslab::rsprobe::Level::INFO,
    };
    let ctx = rslab::rsprobe::Context::builder().threshold(level).build();
    let workers = (threads > 1)
        .then(|| -> Arc<dyn Pool> { Arc::new(Workers::new(threads).expect("the workers start")) });
    let timed = |f: &mut dyn FnMut()| {
        let t = Instant::now();
        let mut probed = || {
            let _on = ctx.enter();
            f()
        };
        match &workers {
            Some(workers) => install(workers.clone(), probed),
            None => probed(),
        }
        t.elapsed().as_secs_f64()
    };
    let (mut h, mut double, mut low) = (None, None, None);
    let build_s = timed(&mut || {
        h = Some(HMatrix::build(&clusters, &source).expect("blocks of the sizes of their clusters"))
    });
    let h = h.expect("the matrix is built");
    let lu_s = timed(&mut || {
        if single {
            let factors = h.demoted().lu(tol, 0.0).expect("a pivot in every leaf");
            low = Some(MixedPrecision::new(factors));
        } else {
            double = Some(h.lu(tol, 0.0).expect("a pivot in every leaf"));
        }
    });
    let x: Vec<C> = (0..n * right_hand_sides)
        .map(|k| C::new((k as f64 * 0.37).sin(), (k as f64 * 0.11).cos()))
        .collect();
    let mut y = vec![C::new(0.0, 0.0); n * right_hand_sides];
    let apply_s = timed(&mut || h.apply_block(&x, &mut y, right_hand_sides));
    let mut solved = vec![C::new(0.0, 0.0); n * right_hand_sides];
    let mut solve = |f: &dyn Preconditioner<C>| {
        f.apply_block(&x, &mut solved, right_hand_sides, n)
            .expect("right-hand sides of the order of the matrix")
    };
    let solve_s = (0..SOLVES_TIMED)
        .map(|_| {
            timed(&mut || match (&double, &low) {
                (Some(lu), _) => solve(lu),
                (_, Some(lu)) => solve(lu),
                _ => {}
            })
        })
        .fold(f64::INFINITY, f64::min);
    let mut iterations = 0;
    let settings = KrylovSettings::default().with_tol(1e-8);
    let gmres_s = timed(&mut || {
        iterations = match (&double, &low) {
            (Some(lu), _) => iterations_of(&h, &x[..n], lu, &settings),
            (_, Some(lu)) => iterations_of(&h, &x[..n], lu, &settings),
            _ => 0,
        };
    });
    let (factor_scalars, factor_rank) = match (&double, &low) {
        (Some(lu), _) => (lu.stored(), lu.max_rank()),
        (_, Some(lu)) => (lu.inner().stored(), lu.inner().max_rank()),
        _ => (0, 0),
    };
    let peak_mb = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            let line = status.lines().find(|line| line.starts_with("VmHWM:"))?;
            line.split_whitespace().nth(1)?.parse::<usize>().ok()
        })
        .map_or(0, |kb| kb / 1024);
    println!(
        "{{\"n\": {n}, \"peak_mb\": {peak_mb}, \"leaf\": {leaf}, \"tol\": {tol:e}, \"threads\": {threads}, \"build_s\": {build_s:.3}, \
         \"lu_s\": {lu_s:.3}, \"apply_s\": {apply_s:.4}, \"solve_s\": {solve_s:.4}, \"gmres_s\": {gmres_s:.3}, \"iterations\": {iterations}, \
         \"matrix_scalars\": {}, \"matrix_rank\": {}, \"factor_scalars\": {factor_scalars}, \
         \"factor_rank\": {factor_rank}, \"single\": {single}, \"right_hand_sides\": {right_hand_sides}}}",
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
