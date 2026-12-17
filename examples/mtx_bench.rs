//! Throughput of the direct paths on a Matrix Market file: per ordering the
//! analysis, factorization and solve rates, and for general (circuit)
//! matrices the KLU factor / refactor / solve. Bit-for-bit identical
//! numerics aside, this is the loop-closing view on real matrices.
//!
//! `cargo run --release --example mtx_bench -- <file.mtx> [threads]`
use num_complex::Complex;
use rslab::{
    CscMatrix, GeneralCsc, KluSymbolic, LdltSymbolic, LuSolver, LuSymbolic, MtxLoaded,
    OrderingMethod, RefinePolicy, Scalar, ScalingStrategy, Settings,
};
use std::panic::{RefUnwindSafe, UnwindSafe};
use std::time::Instant;

type C = Complex<f64>;

#[path = "lent.rs"]
mod lent;

fn best<R>(reps: usize, mut f: impl FnMut() -> R) -> (f64, R) {
    let mut t_best = f64::INFINITY;
    let mut out = None;
    for _ in 0..reps {
        let t = Instant::now();
        let r = f();
        t_best = t_best.min(t.elapsed().as_secs_f64());
        out = Some(r);
    }
    (t_best, out.unwrap())
}

fn mdof_gflop_rates(n: usize, d: &rslab::Diagnostics, secs: f64) -> (f64, f64) {
    let flops = d.estimate.map_or(0, |e| e.factor_flops) as f64;
    (n as f64 / secs / 1e6, flops / secs / 1e9)
}

fn rel_resid<T: Scalar>(ax: &[T], b: &[T]) -> f64 {
    let num = ax
        .iter()
        .zip(b)
        .map(|(&p, &q)| (p - q).magnitude_sq())
        .sum::<f64>()
        .sqrt();
    let den = b.iter().map(|v| v.magnitude_sq()).sum::<f64>().sqrt();
    num / den
}

fn general_resid<T: Scalar>(a: &GeneralCsc<T>, x: &[T], b: &[T]) -> f64 {
    let mut ax = vec![T::zero(); a.n];
    a.matvec(x, &mut ax);
    rel_resid(&ax, b)
}

fn bench_sym<T: Scalar>(
    a: &CscMatrix<T>,
    kind: &str,
    orderings: &[(&str, Option<OrderingMethod>)],
    reps: usize,
) {
    let n = a.n;
    let b: Vec<T> = (0..n)
        .map(|i| T::from_real(((i * 7) % 13) as f64 - 6.0))
        .collect();
    let bb: Vec<T> = (0..n * 8)
        .map(|k| T::from_real(((k * 11) % 17) as f64 - 8.0))
        .collect();
    println!(
        "symmetric n={n} nnz(lower)={} {kind} threads={}",
        a.values.len(),
        rspool::threads()
    );
    println!(
        "{:>7} {:>10} {:>5} | {:>8} {:>8} {:>7} {:>6} | {:>8} {:>7} {:>9} {:>7}",
        "order",
        "nnzL",
        "fill",
        "ana ms",
        "fac ms",
        "MDOF/s",
        "GF/s",
        "solve ms",
        "MDOF/s",
        "solve8 ms",
        "MDOF/s"
    );
    let nemin: Option<usize> = std::env::var("MTX_NEMIN").ok().and_then(|v| v.parse().ok());
    for &(name, om) in orderings {
        let mut opts = Settings::default();
        if let Some(o) = om {
            opts = opts.with_ordering(o);
        }
        if let Some(nm) = nemin {
            opts = opts.tuned(|t| t.amalgamation.nemin = nm);
        }
        let (ta, sym) = best(reps, || LdltSymbolic::analyze(a, &opts).unwrap());
        let (tf, s) = best(reps, || sym.factor(a, &opts).unwrap());
        let (mdof, gf) = mdof_gflop_rates(n, &s.diagnostics(), tf);
        let (ts, x) = best(5, || s.solve(&b).unwrap());
        let (t8, _) = best(3, || s.solve_many(&bb, 8).unwrap());
        let mut ax = vec![T::zero(); n];
        a.symv(&x, &mut ax);
        let rn = rel_resid(&ax, &b);
        println!(
            "{name:>7} {:>10} {:>5.1} | {:>8.0} {:>8.1} {mdof:>7.2} {gf:>6.1} | {:>8.2} {:>7.1} {:>9.2} {:>7.1}   total={:.2}s res={rn:.1e}",
            s.factor_nnz(),
            s.factor_nnz() as f64 / a.values.len() as f64,
            ta * 1e3,
            tf * 1e3,
            ts * 1e3,
            n as f64 / ts / 1e6,
            t8 * 1e3,
            8.0 * n as f64 / t8 / 1e6,
            ta + tf,
        );
    }
}

fn bench_klu<T: Scalar + UnwindSafe + RefUnwindSafe>(
    label: &str,
    a: &GeneralCsc<T>,
    b: &[T],
    settings: &Settings,
) {
    let Ok((ta, sym)) =
        std::panic::catch_unwind(|| best(2, || KluSymbolic::analyze(a, settings).unwrap()))
    else {
        println!("{label:>9} analysis failed");
        return;
    };
    let Ok((tf, mut k)) = std::panic::catch_unwind(|| best(2, || sym.factor(a, settings).unwrap()))
    else {
        println!("{label:>9} failed");
        return;
    };
    let (tr, _) = best(2, || k.refactor(a).unwrap());
    let (ts, x) = best(5, || k.solve(b).unwrap());
    let res = general_resid(a, &x, b);
    let n = a.n as f64;
    println!(
        "{label:>9} nnzLU={:>9} blocks={:>6} | analyze {:>7.2} ms factor {:>8.2} ms ({:.2} MDOF/s) refactor {:>8.2} ms ({:.2} MDOF/s) solve {:>7.3} ms ({:.1} MDOF/s) res={res:.1e}",
        k.factor_nnz(), k.n_blocks(),
        ta * 1e3, tf * 1e3, n / tf / 1e6,
        tr * 1e3, n / tr / 1e6,
        ts * 1e3, n / ts / 1e6
    );
}

fn main() {
    let path = std::env::args().nth(1).expect("matrix path");
    let reps: usize = std::env::var("MTX_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let threads: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    rspool::install(lent::lend(Some(threads)), || {
        let loaded = rslab::read_mtx_any(std::path::Path::new(&path)).expect("read mtx");
        let only = std::env::var("MTX_ORDERINGS").ok();
        let orderings: Vec<_> = [
            ("auto", None),
            ("amd", Some(OrderingMethod::Amd)),
            ("amf", Some(OrderingMethod::Amf)),
            ("metis", Some(OrderingMethod::MetisND)),
        ]
        .into_iter()
        .filter(|(name, _)| {
            only.as_ref()
                .is_none_or(|f| f.split(',').any(|x| x == *name))
        })
        .collect();
        match loaded {
            MtxLoaded::Symmetric(a) => {
                if a.values.iter().all(|v| v.im == 0.0) {
                    let ar = CscMatrix {
                        n: a.n,
                        col_ptr: a.col_ptr,
                        row_idx: a.row_idx,
                        values: a.values.into_iter().map(|v| v.re).collect(),
                    };
                    bench_sym(&ar, "real", &orderings, reps);
                } else {
                    bench_sym(&a, "complex", &orderings, reps);
                }
            }
            MtxLoaded::General(a) => {
                let n = a.n;
                println!(
                    "general n={n} nnz={} threads={}",
                    a.values.len(),
                    rspool::threads()
                );
                let b: Vec<C> = (0..n)
                    .map(|i| C::new(((i * 7) % 13) as f64 - 6.0, 0.0))
                    .collect();
                for (label, settings) in [
                    ("klu", Settings::default()),
                    ("klu-p1", Settings::default().with_pivot_threshold(1.0)),
                    ("klu-p.1", Settings::default().with_pivot_threshold(0.1)),
                    (
                        "klu-noscl",
                        Settings::default().with_scaling(ScalingStrategy::Identity),
                    ),
                ] {
                    bench_klu(label, &a, &b, &settings);
                }
                // https://github.com/milanofthe/rslab/issues/294
                if a.values.iter().all(|v| v.im == 0.0) {
                    let ar = GeneralCsc {
                        n: a.n,
                        col_ptr: a.col_ptr.clone(),
                        row_idx: a.row_idx.clone(),
                        values: a.values.iter().map(|v| v.re).collect(),
                    };
                    let br: Vec<f64> = b.iter().map(|v| v.re).collect();
                    bench_klu("klu-f64", &ar, &br, &Settings::default());
                }
                {
                    let defs = Settings::default();
                    let sym = KluSymbolic::analyze(&a, &defs).unwrap();
                    let k = sym.factor(&a, &defs).unwrap();
                    let d = k.diagnostics();
                    println!(
                        "{:>9} symbolic nnzLU={} actual={} max_block={} | {}",
                        "klu-sym",
                        sym.symbolic_factor_nnz(),
                        k.factor_nnz(),
                        sym.max_block_size(),
                        d.summary()
                    );
                    for w in &d.warnings {
                        println!("          warning: {w}");
                    }
                }
                {
                    let s = LuSolver::factor(&a, &Settings::default().with_pivot_threshold(1.0))
                        .unwrap();
                    let x = s.solve(&b).unwrap();
                    let (xr, out) = s.solve_refined(&a, &b, &RefinePolicy::steps(3)).unwrap();
                    println!(
                        "{:>9} nnzLU={} perturbed={} res={:.1e} refined({} steps) res={:.1e}",
                        "lu-u1",
                        s.factor_nnz(),
                        s.n_perturbed(),
                        general_resid(&a, &x, &b),
                        out.steps,
                        general_resid(&a, &xr, &b)
                    );
                    let s = LuSolver::factor(&a, &Settings::default()).unwrap();
                    let (xr, out) = s.solve_refined(&a, &b, &RefinePolicy::steps(3)).unwrap();
                    println!(
                        "{:>9} perturbed={} refined({} steps) res={:.1e}",
                        "lu-u.1",
                        s.n_perturbed(),
                        out.steps,
                        general_resid(&a, &xr, &b)
                    );
                }
                for &(name, om) in &orderings {
                    let mut opts = Settings::default();
                    if let Some(o) = om {
                        opts = opts.with_ordering(o);
                    }
                    let Ok((ta, tf, s)) = std::panic::catch_unwind(|| {
                        let (ta, sym) = best(1, || LuSymbolic::analyze(&a, &opts).unwrap());
                        let (tf, s) = best(1, || sym.factor(&a, &opts).unwrap());
                        (ta, tf, s)
                    }) else {
                        println!("{name:>7} lu failed");
                        continue;
                    };
                    let (mdof, gf) = mdof_gflop_rates(n, &s.diagnostics(), tf);
                    let (ts, x) = best(5, || s.solve(&b).unwrap());
                    println!(
                        "{:>7} nnzLU={:>9} fill={:>5.1} | analyze {:>8.0} ms factor {:>8.1} ms ({mdof:.2} MDOF/s, {gf:.1} GF/s) solve {:>7.3} ms ({:.1} MDOF/s) res={:.1e}",
                        format!("lu-{name}"),
                        s.factor_nnz(),
                        s.factor_nnz() as f64 / a.values.len() as f64,
                        ta * 1e3,
                        tf * 1e3,
                        ts * 1e3,
                        n as f64 / ts / 1e6,
                        general_resid(&a, &x, &b)
                    );
                }
            }
        }
    })
}
