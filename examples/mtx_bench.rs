#![allow(clippy::needless_range_loop)]
//! Throughput of the direct paths on a Matrix Market file: per ordering the
//! analysis, factorization and solve rates, and for general (circuit)
//! matrices the KLU factor / refactor / solve. Bit-for-bit identical
//! numerics aside, this is the loop-closing view on real matrices.
//!
//! `cargo run --release --example mtx_bench -- <file.mtx> [threads]`
use num_complex::Complex;
use rslab::{
    KluSettings, LdltSymbolic, LuSolver, LuSymbolic, MtxLoaded, OrderingMethod, SolverSettings,
};
use std::time::Instant;

type C = Complex<f64>;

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

#[path = "lent.rs"]
mod lent;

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
    rslab::parallel::install(lent::lend(Some(threads)), || {
        let loaded = rslab::read_mtx_any(std::path::Path::new(&path)).expect("read mtx");
        let orderings = [
            ("auto", None),
            ("amd", Some(OrderingMethod::Amd)),
            ("amf", Some(OrderingMethod::Amf)),
            ("metis", Some(OrderingMethod::MetisND)),
        ];
        let only = std::env::var("MTX_ORDERINGS").ok();
        let orderings: Vec<_> = orderings
            .into_iter()
            .filter(|(name, _)| {
                only.as_ref()
                    .is_none_or(|f| f.split(',').any(|x| x == *name))
            })
            .collect();
        match loaded {
            MtxLoaded::Symmetric(a) => {
                let n = a.n;
                let real = a.values.iter().all(|v| v.im == 0.0);
                if real {
                    let ar = rslab::CscMatrix {
                        n,
                        col_ptr: a.col_ptr.clone(),
                        row_idx: a.row_idx.clone(),
                        values: a.values.iter().map(|v| v.re).collect::<Vec<f64>>(),
                    };
                    let b: Vec<f64> = (0..n).map(|i| ((i * 7) % 13) as f64 - 6.0).collect();
                    println!(
                        "symmetric n={n} nnz(lower)={} real threads={}",
                        ar.values.len(),
                        rslab::parallel::threads()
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
                    for &(name, om) in &orderings {
                        let mut opts = SolverSettings::default();
                        if let Some(o) = om {
                            opts = opts.with_ordering(o);
                        }
                        if let Some(n) =
                            std::env::var("MTX_NEMIN").ok().and_then(|v| v.parse().ok())
                        {
                            opts = opts.with_nemin(n);
                        }
                        let (ta, sym) = best(reps, || LdltSymbolic::analyze(&ar, &opts).unwrap());
                        let (tf, s) = best(reps, || sym.factor(&ar, &opts).unwrap());
                        let (t_all, ana) = (ta + tf, ta * 1e3);
                        let (mdof, gf) = mdof_gflop_rates(n, &s.diagnostics(), tf);
                        let (ts, x) = best(5, || s.solve(&b).unwrap());
                        let bb: Vec<f64> =
                            (0..n * 8).map(|k| ((k * 11) % 17) as f64 - 8.0).collect();
                        let (t8, _) = best(3, || s.solve_many(&bb, 8).unwrap());
                        let mut res = b.clone();
                        for j in 0..n {
                            for k in ar.col_ptr[j]..ar.col_ptr[j + 1] {
                                let i = ar.row_idx[k];
                                res[i] -= ar.values[k] * x[j];
                                if i != j {
                                    res[j] -= ar.values[k] * x[i];
                                }
                            }
                        }
                        let rn = res.iter().map(|v| v * v).sum::<f64>().sqrt()
                            / b.iter().map(|v| v * v).sum::<f64>().sqrt();
                        println!("{name:>7} {:>10} {:>5.1} | {ana:>8.0} {:>8.1} {:>7.2} {:>6.1} | {:>8.2} {:>7.1} {:>9.2} {:>7.1}   total={t_all:.2}s res={rn:.1e}",
                        s.factor_nnz(), s.factor_nnz() as f64 / ar.values.len() as f64,
                        tf * 1e3, mdof, gf,
                        ts * 1e3, n as f64 / ts / 1e6, t8 * 1e3, 8.0 * n as f64 / t8 / 1e6);
                    }
                    return;
                }
                println!(
                    "symmetric n={n} nnz(lower)={} {} threads={}",
                    a.values.len(),
                    if real { "real" } else { "complex" },
                    rslab::parallel::threads()
                );
                let b: Vec<C> = (0..n)
                    .map(|i| C::new(((i * 7) % 13) as f64 - 6.0, 0.0))
                    .collect();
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
                for &(name, om) in &orderings {
                    let mut opts = SolverSettings::default();
                    if let Some(o) = om {
                        opts = opts.with_ordering(o);
                    }
                    let (ta, sym) = best(reps, || LdltSymbolic::analyze(&a, &opts).unwrap());
                    let (tf, s) = best(reps, || sym.factor(&a, &opts).unwrap());
                    let (t_all, ana) = (ta + tf, ta * 1e3);
                    let (mdof, gf) = mdof_gflop_rates(n, &s.diagnostics(), tf);
                    let (ts, x) = best(5, || s.solve(&b).unwrap());
                    let bb: Vec<C> = (0..n * 8)
                        .map(|k| C::new(((k * 11) % 17) as f64 - 8.0, 0.0))
                        .collect();
                    let (t8, _) = best(3, || s.solve_many(&bb, 8).unwrap());
                    let mut res = b.clone();
                    for j in 0..n {
                        for k in a.col_ptr[j]..a.col_ptr[j + 1] {
                            let i = a.row_idx[k];
                            res[i] -= a.values[k] * x[j];
                            if i != j {
                                res[j] -= a.values[k] * x[i];
                            }
                        }
                    }
                    let rn = res.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt()
                        / b.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
                    println!("{name:>7} {:>10} {:>5.1} | {ana:>8.0} {:>8.1} {:>7.2} {:>6.1} | {:>8.2} {:>7.1} {:>9.2} {:>7.1}   total={t_all:.2}s res={rn:.1e}",
                    s.factor_nnz(), s.factor_nnz() as f64 / a.values.len() as f64,
                    tf * 1e3, mdof, gf,
                    ts * 1e3, n as f64 / ts / 1e6, t8 * 1e3, 8.0 * n as f64 / t8 / 1e6);
                }
            }
            MtxLoaded::General(a) => {
                let n = a.n;
                println!(
                    "general n={n} nnz={} threads={}",
                    a.values.len(),
                    rslab::parallel::threads()
                );
                let b: Vec<C> = (0..n)
                    .map(|i| C::new(((i * 7) % 13) as f64 - 6.0, 0.0))
                    .collect();
                for (label, settings) in [
                    ("klu", KluSettings::default()),
                    ("klu-p1", KluSettings::default().with_pivot_threshold(1.0)),
                    ("klu-p.1", KluSettings::default().with_pivot_threshold(0.1)),
                    ("klu-nobtf", KluSettings::default().with_btf(false)),
                    ("klu-noscl", KluSettings::default().with_row_scaling(false)),
                ] {
                    let Ok((ta, sym)) = std::panic::catch_unwind(|| {
                        best(2, || rslab::KluSymbolic::analyze(&a, &settings).unwrap())
                    }) else {
                        println!("{label:>9} analysis failed");
                        continue;
                    };
                    let Ok((tf, mut k)) =
                        std::panic::catch_unwind(|| best(2, || sym.factor(&a, &settings).unwrap()))
                    else {
                        println!("{label:>9} failed");
                        continue;
                    };
                    let (tr, _) = best(2, || k.refactor(&a).unwrap());
                    let (ts, x) = best(5, || k.solve(&b).unwrap());
                    let res = resid(&a, &x, &b);
                    println!("{label:>9} nnzLU={:>9} blocks={:>6} | analyze {:>7.2} ms factor {:>8.2} ms ({:.2} MDOF/s) refactor {:>8.2} ms ({:.2} MDOF/s) solve {:>7.3} ms ({:.1} MDOF/s) res={res:.1e}",
                    k.factor_nnz(), k.n_blocks(), ta * 1e3, tf * 1e3, n as f64 / tf / 1e6, tr * 1e3, n as f64 / tr / 1e6, ts * 1e3, n as f64 / ts / 1e6);
                }
                // https://github.com/milanofthe/rslab/issues/294
                if a.values.iter().all(|v| v.im == 0.0) {
                    let ar = rslab::GeneralCsc {
                        n: a.n,
                        col_ptr: a.col_ptr.clone(),
                        row_idx: a.row_idx.clone(),
                        values: a.values.iter().map(|v| v.re).collect::<Vec<f64>>(),
                    };
                    let br: Vec<f64> = b.iter().map(|v| v.re).collect();
                    let settings = KluSettings::default();
                    let (ta, sym) =
                        best(2, || rslab::KluSymbolic::analyze(&ar, &settings).unwrap());
                    let (tf, mut k) = best(2, || sym.factor(&ar, &settings).unwrap());
                    let (tr, _) = best(2, || k.refactor(&ar).unwrap());
                    let (ts, x) = best(5, || k.solve(&br).unwrap());
                    let mut ax = vec![0.0f64; n];
                    for j in 0..n {
                        for e in ar.col_ptr[j]..ar.col_ptr[j + 1] {
                            ax[ar.row_idx[e]] += ar.values[e] * x[j];
                        }
                    }
                    let res = ax
                        .iter()
                        .zip(&br)
                        .map(|(p, q)| (p - q) * (p - q))
                        .sum::<f64>()
                        .sqrt()
                        / br.iter().map(|v| v * v).sum::<f64>().sqrt();
                    println!("  klu-f64 nnzLU={:>9} blocks={:>6} | analyze {:>7.2} ms factor {:>8.2} ms ({:.2} MDOF/s) refactor {:>8.2} ms ({:.2} MDOF/s) solve {:>7.3} ms ({:.1} MDOF/s) res={res:.1e}",
                    k.factor_nnz(), k.n_blocks(), ta * 1e3, tf * 1e3, n as f64 / tf / 1e6, tr * 1e3, n as f64 / tr / 1e6, ts * 1e3, n as f64 / ts / 1e6);
                }
                {
                    let sym = rslab::KluSymbolic::analyze(&a, &KluSettings::default()).unwrap();
                    let k = sym.factor(&a, &KluSettings::default()).unwrap();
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
                    let s =
                        LuSolver::factor(&a, &SolverSettings::default().with_pivot_threshold(1.0))
                            .unwrap();
                    let x = s.solve(&b).unwrap();
                    let (xr, out) = s
                        .solve_refined(&a, &b, &rslab::RefinePolicy::steps(3))
                        .unwrap();
                    println!(
                        "{:>9} nnzLU={} perturbed={} res={:.1e} refined({} steps) res={:.1e}",
                        "lu-u1",
                        s.factor_nnz(),
                        s.n_perturbed(),
                        resid(&a, &x, &b),
                        out.steps,
                        resid(&a, &xr, &b)
                    );
                    let s = LuSolver::factor(&a, &SolverSettings::default()).unwrap();
                    let (xr, out) = s
                        .solve_refined(&a, &b, &rslab::RefinePolicy::steps(3))
                        .unwrap();
                    println!(
                        "{:>9} perturbed={} refined({} steps) res={:.1e}",
                        "lu-u.1",
                        s.n_perturbed(),
                        out.steps,
                        resid(&a, &xr, &b)
                    );
                }
                for &(name, om) in &orderings {
                    let mut opts = SolverSettings::default();
                    if let Some(o) = om {
                        opts = opts.with_ordering(o);
                    }
                    let r = std::panic::catch_unwind(|| {
                        let (ta, sym) = best(1, || LuSymbolic::analyze(&a, &opts).unwrap());
                        let (tf, s) = best(1, || sym.factor(&a, &opts).unwrap());
                        (ta, tf, s)
                    });
                    let Ok((ta, tf, s)) = r else {
                        println!("{name:>7} lu failed");
                        continue;
                    };
                    let (mdof, gf) = mdof_gflop_rates(n, &s.diagnostics(), tf);
                    let (ts, x) = best(5, || s.solve(&b).unwrap());
                    println!("{:>7} nnzLU={:>9} fill={:>5.1} | analyze {:>8.0} ms factor {:>8.1} ms ({mdof:.2} MDOF/s, {gf:.1} GF/s) solve {:>7.3} ms ({:.1} MDOF/s) res={:.1e}",
                    format!("lu-{name}"), s.factor_nnz(), s.factor_nnz() as f64 / a.values.len() as f64,
                    ta * 1e3, tf * 1e3, ts * 1e3, n as f64 / ts / 1e6, resid(&a, &x, &b));
                }
            }
        }
    })
}

fn resid(a: &rslab::GeneralCsc<C>, x: &[C], b: &[C]) -> f64 {
    let mut r = b.to_vec();
    for j in 0..a.n {
        for k in a.col_ptr[j]..a.col_ptr[j + 1] {
            r[a.row_idx[k]] -= a.values[k] * x[j];
        }
    }
    let rn: f64 = r.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    let bn: f64 = b.iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
    rn / bn
}
