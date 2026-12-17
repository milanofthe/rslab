//! RSLAB KLU vs SuiteSparse KLU on real circuit matrices (SuiteSparse Matrix
//! Collection, the KLU paper's application domain).
//!
//! Downloads each matrix once into the matgen cache (`RLA_MATGEN_CACHE` or the
//! system temp dir), then runs the same phases on both solvers with identical
//! settings (threshold partial pivoting `tol=1e-3`, row-max scaling, BTF):
//! analyze / factor / numeric-only refactor / solve, plus a frequency-sweep
//! proxy of 20 refactor+solve cycles on unchanged values. RSLAB is measured
//! strictly sequentially and (separately) with the opt-in parallel per-block
//! factor/refactor; SuiteSparse KLU is sequential by design.
//!
//! Run: `cargo bench --bench klu_realworld --features matgen-download`
//! Env:  `RLA_KLU_SS_PREFIX` - SuiteSparse install for the reference shim
//!       (see `benches/ss_klu_ref.rs`); without it only RSLAB rows appear.
//!       `RLA_KLU_RW_BIG=1` - include the multi-million-row Freescale set.
//!       `RLA_BENCH_OUT=path.jsonl` - append one JSONL record per
//!       (matrix, solver) for `benches/klu_realworld_plot.py`.

use std::io::Write;

use rslab::matgen::download::fetch;
use rslab::{read_mtx_any, GeneralCsc, KluSolver, KluSymbolic, MtxLoaded, Settings};

#[path = "ss_klu_ref.rs"]
mod ss_klu_ref;
use ss_klu_ref::common::{env_flag, timed};
use ss_klu_ref::{resid, SsKlu};

#[path = "../examples/lent.rs"]
mod lent;

// https://doi.org/10.1145/1824801.1824814
const CORPUS: &[(&str, &str)] = &[
    ("Bomhof", "circuit_1"),
    ("Bomhof", "circuit_2"),
    ("Hamm", "add32"),
    ("Bomhof", "circuit_3"),
    ("Hamm", "memplus"),
    ("ATandT", "onetone2"),
    ("ATandT", "onetone1"),
    ("Rajat", "rajat15"),
    ("Bomhof", "circuit_4"),
    ("Sandia", "ASIC_100ks"),
    ("ATandT", "twotone"),
    ("Hamm", "scircuit"),
    ("Sandia", "ASIC_320ks"),
];
const CORPUS_BIG: &[(&str, &str)] = &[("Freescale", "memchip")];

const SWEEP: usize = 20;

fn timed_s<R>(f: impl FnOnce() -> R) -> (f64, R) {
    let (d, r) = timed(f);
    (d.as_secs_f64(), r)
}

fn run_sweep(klu: &mut KluSolver<f64>, a: &GeneralCsc<f64>, b: &[f64]) -> f64 {
    timed_s(|| {
        for _ in 0..SWEEP {
            klu.refactor(a).unwrap();
            let _ = klu.solve(b).unwrap();
        }
    })
    .0
}

fn load(group: &str, name: &str) -> Result<GeneralCsc<f64>, String> {
    let path = fetch(group, name)?;
    match read_mtx_any(&path).map_err(|e| format!("parse: {e}"))? {
        MtxLoaded::General(c) => {
            if c.values.iter().any(|v| v.im != 0.0) {
                return Err("complex values (real corpus expected)".into());
            }
            let a = GeneralCsc {
                n: c.n,
                col_ptr: c.col_ptr,
                row_idx: c.row_idx,
                values: c.values.iter().map(|v| v.re).collect(),
            };
            a.validate().map_err(|e| format!("validate: {e}"))?;
            Ok(a)
        }
        MtxLoaded::Symmetric(_) => Err("symmetric file (unsymmetric corpus expected)".into()),
    }
}

struct MatrixMeta<'a> {
    group: &'a str,
    name: &'a str,
    n: usize,
    nnz: usize,
}

fn print_row(
    label: &str,
    [ana, fac, refac, slv, sweep]: [f64; 5],
    fill: i64,
    blocks: i64,
    res: f64,
) {
    println!(
        "  {label:<14} ana {:8.1}ms  fac {:8.1}ms  refac {:8.1}ms  solve {:6.2}ms  \
         nnz {:>9}  blocks {:>5}  sweep {:8.1}ms  res {:.1e}",
        ana * 1e3,
        fac * 1e3,
        refac * 1e3,
        slv * 1e3,
        fill,
        blocks,
        sweep * 1e3,
        res
    );
}

fn emit(meta: &MatrixMeta<'_>, solver: &str, times: [f64; 5], fill: i64, blocks: i64, res: f64) {
    let Ok(path) = std::env::var("RLA_BENCH_OUT") else {
        return;
    };
    let num = |v: f64| {
        if v.is_finite() {
            format!("{v:e}")
        } else {
            "null".into()
        }
    };
    let rec = format!(
        "{{\"group\":\"{}\",\"name\":\"{}\",\"n\":{},\"nnz\":{},\"solver\":\"{solver}\",\
         \"ana_s\":{},\"fac_s\":{},\"refac_s\":{},\"slv_s\":{},\"sweep_s\":{},\
         \"fill\":{fill},\"blocks\":{blocks},\"res\":{}}}",
        meta.group,
        meta.name,
        meta.n,
        meta.nnz,
        num(times[0]),
        num(times[1]),
        num(times[2]),
        num(times[3]),
        num(times[4]),
        num(res)
    );
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = writeln!(f, "{rec}");
    }
}

fn main() {
    let big = env_flag("RLA_KLU_RW_BIG");
    let ss = SsKlu::try_new();
    if ss.is_none() {
        println!("[note] SuiteSparse KLU reference not available; RSLAB rows only.");
    }
    let mut ratios: Vec<[f64; 5]> = Vec::new();
    let settings = Settings::default();

    let list = CORPUS.iter().chain(if big { CORPUS_BIG } else { &[] });
    for &(group, name) in list {
        let a = match load(group, name) {
            Ok(a) => a,
            Err(e) => {
                println!("=== {group}/{name}: SKIP ({e})");
                continue;
            }
        };
        let meta = MatrixMeta {
            group,
            name,
            n: a.n,
            nnz: a.nnz(),
        };
        println!("=== {group}/{name}  n={}  nnz={} ===", meta.n, meta.nnz);
        let xt: Vec<f64> = (0..meta.n)
            .map(|i| 1.0 + ((i * 7) % 13) as f64 / 13.0)
            .collect();
        let mut b = vec![0.0; meta.n];
        a.matvec(&xt, &mut b);

        let (t_ana, sym) = timed_s(|| KluSymbolic::analyze(&a, &settings));
        let sym = match sym {
            Ok(s) => s,
            Err(e) => {
                println!("  rslab analyze FAILED: {e}");
                continue;
            }
        };
        let (t_fac, klu) = timed_s(|| sym.factor(&a, &settings));
        let mut klu = match klu {
            Ok(f) => f,
            Err(e) => {
                println!("  rslab factor FAILED: {e}");
                continue;
            }
        };
        let (t_refac, _) = timed_s(|| klu.refactor(&a).unwrap());
        let (t_slv, x) = timed_s(|| klu.solve(&b).unwrap());
        let res = resid(&a, &x, &b);
        let t_sweep = run_sweep(&mut klu, &a, &b);
        let times = [t_ana, t_fac, t_refac, t_slv, t_sweep];
        let (fill, blocks) = (klu.factor_nnz() as i64, klu.n_blocks() as i64);
        print_row("rslab-klu:", times, fill, blocks, res);
        emit(&meta, "rslab", times, fill, blocks, res);

        let (t_fac_p, t_sweep_p) = rspool::install(
            lent::lend(std::thread::available_parallelism().ok().map(|n| n.get())),
            || {
                let (t_fac_p, mut klu_p) = timed_s(|| sym.factor(&a, &settings).unwrap());
                assert_eq!(
                    klu_p.factor_nnz(),
                    klu.factor_nnz(),
                    "parallel factor differs"
                );
                let (t_refac_p, _) = timed_s(|| klu_p.refactor(&a).unwrap());
                let t_sweep_p = run_sweep(&mut klu_p, &a, &b);
                println!(
                    "  rslab-klu-par: fac {:8.1}ms ({:.1}x)  refac {:8.1}ms ({:.1}x)  sweep {:8.1}ms ({:.1}x vs seq)",
                    t_fac_p * 1e3, t_fac / t_fac_p,
                    t_refac_p * 1e3, t_refac / t_refac_p,
                    t_sweep_p * 1e3, t_sweep / t_sweep_p
                );
                emit(
                    &meta,
                    "rslab-par",
                    [f64::NAN, t_fac_p, t_refac_p, f64::NAN, t_sweep_p],
                    klu_p.factor_nnz() as i64,
                    klu_p.n_blocks() as i64,
                    res,
                );
                (t_fac_p, t_sweep_p)
            },
        );

        if let Some(ss) = &ss {
            if let Some((r, xs)) = ss.run(&a, &b, SWEEP) {
                let res_ss = resid(&a, &xs, &b);
                let ss_times = [r.ana_s, r.fac_s, r.refac_s, r.slv_s, r.sweep_s];
                print_row("ss-klu:", ss_times, r.lnz + r.unz, r.nblocks as i64, res_ss);
                let row = [
                    r.fac_s / t_fac,
                    r.refac_s / t_refac,
                    r.sweep_s / t_sweep,
                    r.fac_s / t_fac_p,
                    r.sweep_s / t_sweep_p,
                ];
                println!(
                    "  ratio ss/rslab (>1 = rslab faster): fac {:.2}x  refac {:.2}x  sweep {:.2}x  \
                     | parallel: fac {:.2}x  sweep {:.2}x",
                    row[0], row[1], row[2], row[3], row[4]
                );
                ratios.push(row);
                emit(
                    &meta,
                    "ss-klu",
                    ss_times,
                    r.lnz + r.unz,
                    r.nblocks as i64,
                    res_ss,
                );
            }
        }
        println!();
    }

    if !ratios.is_empty() {
        let geo =
            |i: usize| (ratios.iter().map(|r| r[i].ln()).sum::<f64>() / ratios.len() as f64).exp();
        println!(
            "geomean over {} matrices, ss/rslab (>1 = rslab faster):",
            ratios.len()
        );
        println!(
            "  sequential: fac {:.2}x  refac {:.2}x  sweep {:.2}x",
            geo(0),
            geo(1),
            geo(2)
        );
        println!("  parallel:   fac {:.2}x  sweep {:.2}x", geo(3), geo(4));
    }
}
