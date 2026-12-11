//! The eigenvalues of dense random matrices against faer, for each scalar type
//! and size: `eigenvalues_timing [threads] [sizes...]`. One line per type and
//! size with the best time of a few runs of each and the largest distance of
//! an rslab eigenvalue to the nearest one of faer, relative to the norm.

use std::time::Instant;

use faer::{c32, c64};
use num_complex::Complex;
use rslab::Scalar;

fn random(n: usize, seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(n as u64);
    move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
    }
}

fn best(runs: usize, mut f: impl FnMut()) -> f64 {
    (0..runs)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64()
        })
        .fold(f64::INFINITY, f64::min)
}

fn distance(ours: &[Complex<f64>], theirs: &[Complex<f64>], scale: f64) -> f64 {
    ours.iter()
        .map(|a| {
            theirs
                .iter()
                .map(|b| (a - b).norm())
                .fold(f64::INFINITY, f64::min)
        })
        .fold(0.0, f64::max)
        / scale
}

fn ours<T: Scalar>(a: &[T], n: usize) -> Vec<Complex<f64>> {
    rslab::dense::eigenvalues(a, n).unwrap()
}

fn case<T: Scalar>(name: &str, n: usize, a: &[T], faer_eigs: impl Fn() -> Vec<Complex<f64>>) {
    let runs = if n <= 160 { 7 } else { 3 };
    let theirs = faer_eigs();
    let mine = ours(a, n);
    let scale = (a.iter().map(|x| x.magnitude_sq()).sum::<f64>()).sqrt();
    let t_faer = best(runs, || {
        std::hint::black_box(faer_eigs());
    });
    let t_ours = best(runs, || {
        std::hint::black_box(ours(a, n));
    });
    if std::env::var("EIG_PROBE").is_ok() {
        let ctx = rsprobe::Context::new();
        {
            let _on = ctx.enter();
            std::hint::black_box(ours(a, n));
        }
        let record = ctx.record();
        for (k, node) in record.nodes.iter().enumerate().skip(1) {
            let path: Vec<&str> = record.path(k as u32).iter().map(|s| s.name).collect();
            let values: Vec<String> = node
                .values
                .iter()
                .filter(|v| v.1 > 0)
                .map(|(m, v)| match *m {
                    "wall" => format!("{:.3} ms", *v as f64 / 1e6),
                    _ => format!("{m} {v}"),
                })
                .collect();
            println!("    {:50} {}", path.join(" / "), values.join("  "));
        }
    }
    println!(
        "{name:4} n={n:5}  faer {:9.3} ms  rslab {:9.3} ms  ratio {:6.2}  dist {:.1e}",
        t_faer * 1e3,
        t_ours * 1e3,
        t_ours / t_faer,
        distance(&mine, &theirs, scale)
    );
}

fn faer_hessenberg<F: faer::traits::ComplexField>(m: &faer::Mat<F>) -> f64 {
    let n = m.nrows();
    let bs = faer::linalg::qr::no_pivoting::factor::recommended_block_size::<F>(n - 1, n - 1);
    let par = faer::get_global_parallelism();
    let req = faer::linalg::evd::hessenberg::hessenberg_in_place_scratch::<F>(
        n,
        bs,
        par,
        Default::default(),
    );
    best(3, || {
        let mut a = m.clone();
        let mut hh = faer::Mat::<F>::zeros(bs, n - 1);
        let mut mem = faer::dyn_stack::MemBuffer::new(req);
        faer::linalg::evd::hessenberg::hessenberg_in_place(
            a.as_mut(),
            hh.as_mut(),
            par,
            faer::dyn_stack::MemStack::new(&mut mem),
            Default::default(),
        );
        std::hint::black_box(&a);
    })
}

fn widen(z: &Complex<f32>) -> Complex<f64> {
    Complex::new(z.re as f64, z.im as f64)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let threads: usize = args.next().and_then(|a| a.parse().ok()).unwrap_or(1);
    let sizes: Vec<usize> = args.filter_map(|a| a.parse().ok()).collect();
    let sizes = if sizes.is_empty() {
        vec![50, 100, 160, 320, 560, 1000]
    } else {
        sizes
    };
    faer::set_global_parallelism(match threads {
        1 => faer::Par::Seq,
        t => faer::Par::rayon(t),
    });
    let workers = std::sync::Arc::new(rspool::Workers::new(threads).unwrap());
    rspool::install(workers, || {
        for &n in &sizes {
            let mut r = random(n, 7);
            let re: Vec<f64> = (0..n * n).map(|_| r()).collect();
            let im: Vec<f64> = (0..n * n).map(|_| r()).collect();
            let at = |k: usize| Complex::new(re[k], im[k]);

            let fa = faer::Mat::<f64>::from_fn(n, n, |i, j| re[i * n + j]);
            if std::env::var("EIG_PROBE").is_ok() {
                println!(
                    "    faer hessenberg f64 {:.3} ms",
                    faer_hessenberg(&fa) * 1e3
                );
            }
            case("f64", n, &re, || fa.eigenvalues().unwrap());

            let c: Vec<Complex<f64>> = (0..n * n).map(at).collect();
            let fa = faer::Mat::<c64>::from_fn(n, n, |i, j| c[i * n + j]);
            if std::env::var("EIG_PROBE").is_ok() {
                println!(
                    "    faer hessenberg c64 {:.3} ms",
                    faer_hessenberg(&fa) * 1e3
                );
            }
            case("c64", n, &c, || fa.eigenvalues().unwrap());

            let s: Vec<f32> = re.iter().map(|&x| x as f32).collect();
            let fa = faer::Mat::<f32>::from_fn(n, n, |i, j| s[i * n + j]);
            if std::env::var("EIG_PROBE").is_ok() {
                println!(
                    "    faer hessenberg f32 {:.3} ms",
                    faer_hessenberg(&fa) * 1e3
                );
            }
            case("f32", n, &s, || {
                fa.eigenvalues().unwrap().iter().map(widen).collect()
            });

            let cs: Vec<Complex<f32>> = c
                .iter()
                .map(|z| Complex::new(z.re as f32, z.im as f32))
                .collect();
            let fa = faer::Mat::<c32>::from_fn(n, n, |i, j| cs[i * n + j]);
            if std::env::var("EIG_PROBE").is_ok() {
                println!(
                    "    faer hessenberg c32 {:.3} ms",
                    faer_hessenberg(&fa) * 1e3
                );
            }
            case("c32", n, &cs, || {
                fa.eigenvalues().unwrap().iter().map(widen).collect()
            });
        }
    });
}
