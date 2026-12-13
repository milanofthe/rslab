//! The KLU factor, refactor and solve of a real Matrix Market matrix: the
//! best time of each in `--reps` runs, a buffer of
//! `--interleave <MB>` written before each run, as a solver's evaluations
//! evict the caches between its factorizations, and a digest of the bits of
//! the factor, of the refactor and of the solution. The refactors and the
//! solves run on the last factor, so that a refactor on a pool tries its
//! ways over the runs. The parallel sections run on a lent pool of
//! `threads` workers.
//!
//! `cargo run --release --example klu_refactor -- <file.mtx> [threads] [--reps n] [--interleave MB]`
use rslab::{GeneralCsc, MtxLoaded, Settings};
use std::time::Instant;

#[path = "lent.rs"]
mod lent;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse::<usize>().ok())
    };
    let reps = opt("--reps").unwrap_or(20);
    let mut buf = vec![0u8; opt("--interleave").unwrap_or(0) << 20];
    let mut pollute = || {
        for (i, b) in buf.iter_mut().enumerate().step_by(64) {
            *b = b.wrapping_add(i as u8);
        }
    };
    let threads = args
        .get(2)
        .filter(|a| !a.starts_with("--"))
        .and_then(|a| a.parse().ok())
        .unwrap_or(0);
    rspool::install(lent::lend(Some(threads)), || {
        let MtxLoaded::General(a) =
            rslab::read_mtx_any(std::path::Path::new(&args[1])).expect("read mtx")
        else {
            panic!("a general matrix");
        };
        let a = GeneralCsc {
            n: a.n,
            col_ptr: a.col_ptr.clone(),
            row_idx: a.row_idx.clone(),
            values: a.values.iter().map(|v| v.re).collect::<Vec<f64>>(),
        };
        let b: Vec<f64> = (0..a.n).map(|i| ((i * 7) % 13) as f64 - 6.0).collect();
        println!(
            "n={} nnz={} threads={}",
            a.n,
            a.values.len(),
            rspool::threads(),
        );
        let settings = Settings::default();
        let sym = rslab::KluSymbolic::analyze(&a, &settings).unwrap();
        let mut k = sym.factor(&a, &settings).unwrap();
        let factored = bits(&k);
        let (mut tf, mut tr, mut ts) = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut x = Vec::new();
        for _ in 0..reps {
            drop(k);
            pollute();
            let t = Instant::now();
            k = sym.factor(&a, &settings).unwrap();
            tf = tf.min(t.elapsed().as_secs_f64());
        }
        for _ in 0..reps {
            pollute();
            let t = Instant::now();
            k.refactor(&a).unwrap();
            tr = tr.min(t.elapsed().as_secs_f64());
            pollute();
            let t = Instant::now();
            x = k.solve(&b).unwrap();
            ts = ts.min(t.elapsed().as_secs_f64());
        }
        println!(
            "factor {:>7.3} ms  refactor {:>7.3} ms  solve {:>7.3} ms",
            tf * 1e3,
            tr * 1e3,
            ts * 1e3,
        );
        println!(
            "bits: factor {factored:016x}  refactor {:016x}  solve {:016x}",
            bits(&k),
            digest(&x),
        );
    })
}

fn bits(k: &rslab::KluSolver<f64>) -> u64 {
    digest(&[k.l_matrix().values, k.u_matrix().values].concat())
}

fn digest(v: &[f64]) -> u64 {
    let mut h = std::hash::DefaultHasher::new();
    for x in v {
        std::hash::Hasher::write_u64(&mut h, x.to_bits());
    }
    std::hash::Hasher::finish(&h)
}
