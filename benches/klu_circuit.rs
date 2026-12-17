//! KLU path vs supernodal LU on circuit-shaped matrices.
//!
//! Generates MNA-like matrices: very sparse (~4-5 nnz/col), unsymmetric,
//! diagonally weighted, with reducible (block upper triangular) structure,
//! and reports for each size:
//!   * KLU: analyze / factor / refactor / solve wall time, factor nnz, blocks
//!   * supernodal LU (defaults): factor / solve wall time, factor nnz
//!
//! plus the frequency-sweep proxy: 20 refactor+solve cycles KLU vs 20
//! factor+solve cycles supernodal.
//!
//! Run: `cargo bench --bench klu_circuit`.

use std::time::Duration;

use rslab::{GeneralCsc, KluSolver, KluSymbolic, LuSolver, ScalingStrategy, Settings};

#[path = "ss_klu_ref.rs"]
mod ss_klu_ref;
use ss_klu_ref::common::{self, env_flag, timed};
use ss_klu_ref::{resid, SsKlu};

#[path = "../tests/common/constants.rs"]
pub mod constants;
use constants::{solve_backward_error, U64};

#[path = "../examples/lent.rs"]
mod lent;

fn circuit(n: usize, n_stages: usize, seed: u64) -> GeneralCsc<f64> {
    common::circuit_matrix(n, n_stages, seed, |cs, rng| {
        cs + 0.1 + 0.1 * rng.range(-0.5, 0.5).abs()
    })
}

fn test_rhs(n: usize) -> Vec<f64> {
    (0..n).map(|i| ((i * 7) % 13) as f64 - 6.0).collect()
}

fn time_sweep(
    a: &GeneralCsc<f64>,
    steps: usize,
    mut step: impl FnMut(&GeneralCsc<f64>),
) -> Duration {
    timed(|| {
        for k in 0..steps {
            let scale = 1.0 + 0.03 * k as f64;
            let a2 = GeneralCsc {
                n: a.n,
                col_ptr: a.col_ptr.clone(),
                row_idx: a.row_idx.clone(),
                values: a.values.iter().map(|&v| v * scale).collect(),
            };
            step(&a2);
        }
    })
    .0
}

fn time_klu_sweep(
    klu: &mut KluSolver<f64>,
    a: &GeneralCsc<f64>,
    b: &[f64],
    steps: usize,
) -> Duration {
    time_sweep(a, steps, |a2| {
        klu.refactor(a2).unwrap();
        let _ = klu.solve(b).unwrap();
    })
}

// https://github.com/milanofthe/rslab/issues/294
fn settings_sweep() {
    println!(
        "{:>10} {:>8} {:>5} | {:>9} {:>9} {:>9} {:>10} {:>7} {:>9}",
        "matrix", "ptol", "scal", "ana-ms", "fac-ms", "refac-ms", "fill", "blocks", "resid"
    );
    for &(n, stages, bad_scaling) in &[
        (10_000usize, 16usize, false),
        (50_000, 32, false),
        (200_000, 64, false),
        (50_000, 32, true),
    ] {
        let mut a = circuit(n, stages, 0xC0FFEE ^ n as u64);
        if bad_scaling {
            let scale = |i: usize| 10f64.powi(((i * 7919) % 13) as i32 - 6);
            for (k, &i) in a.row_idx.iter().enumerate() {
                a.values[k] *= scale(i);
            }
        }
        let name = format!("{n}{}", if bad_scaling { "-badscale" } else { "" });
        let b = test_rhs(n);
        for &scal in &[true, false] {
            for &ptol in &[1e-3f64, 1e-2, 0.1, 1.0] {
                let s = Settings::default()
                    .with_pivot_threshold(ptol)
                    .with_scaling(if scal {
                        ScalingStrategy::RowMax
                    } else {
                        ScalingStrategy::Identity
                    });
                let (t_ana, sym) = timed(|| KluSymbolic::analyze(&a, &s));
                let sym = match sym {
                    Ok(x) => x,
                    Err(e) => {
                        println!("{name:>10} {ptol:>8.0e} {scal:>5} | analyze FAILED {e}");
                        continue;
                    }
                };
                let (mut fac_best, mut refac_best) = (f64::INFINITY, f64::INFINITY);
                let (mut fill, mut blocks, mut res, mut failed) = (0, 0, f64::NAN, false);
                for _ in 0..3 {
                    let (t_fac, fr) = timed(|| sym.factor(&a, &s));
                    match fr {
                        Ok(mut f) => {
                            fac_best = fac_best.min(t_fac.as_secs_f64() * 1e3);
                            let (t_ref, rr) = timed(|| f.refactor(&a));
                            if rr.is_ok() {
                                refac_best = refac_best.min(t_ref.as_secs_f64() * 1e3);
                            }
                            fill = f.factor_nnz();
                            blocks = f.n_blocks();
                            if let Ok(x) = f.solve(&b) {
                                res = resid(&a, &x, &b);
                            }
                        }
                        Err(e) => {
                            println!("{name:>10} {ptol:>8.0e} {scal:>5} | factor FAILED {e}");
                            failed = true;
                            break;
                        }
                    }
                }
                if !failed {
                    let ana = t_ana.as_secs_f64() * 1e3;
                    println!(
                        "{name:>10} {ptol:>8.0e} {scal:>5} | {ana:>9.1} {fac_best:>9.1} {refac_best:>9.1} {fill:>10} {blocks:>7} {res:>9.1e}"
                    );
                }
            }
        }
    }
}

fn main() {
    const SWEEP: usize = 20;
    const NRHS: usize = 8;
    if env_flag("RLA_KLU_SWEEP") {
        settings_sweep();
        return;
    }
    println!(
        "{:>8} {:>9} | {:>9} {:>9} {:>9} {:>9} {:>9} {:>7} | {:>9} {:>9} {:>9} | {:>8} {:>8}",
        "n",
        "nnz",
        "klu-ana",
        "klu-fac",
        "klu-refac",
        "klu-solve",
        "klu-nnz",
        "blocks",
        "mf-fac",
        "mf-solve",
        "mf-nnz",
        "sweep-klu",
        "sweep-mf"
    );
    let defs = Settings::default();
    for &(n, stages) in &[
        (2_000usize, 8usize),
        (10_000, 16),
        (50_000, 32),
        (200_000, 64),
    ] {
        let a = circuit(n, stages, 0xC0FFEE ^ n as u64);
        let b = test_rhs(n);

        let (t_ana, sym) = timed(|| KluSymbolic::analyze(&a, &defs).unwrap());
        let (t_fac, mut klu) = timed(|| sym.factor(&a, &defs).unwrap());
        let (t_refac, _) = timed(|| klu.refactor(&a).unwrap());
        let (t_solve, x) = timed(|| klu.solve(&b).unwrap());
        let (klu_res, klu_nnz, blocks) = (resid(&a, &x, &b), klu.factor_nnz(), klu.n_blocks());

        let (t_mf_fac, f) = timed(|| LuSolver::factor(&a, &defs).unwrap());
        let (t_mf_solve, xm) = timed(|| f.solve(&b).unwrap());
        let (mf_res, mf_nnz) = (resid(&a, &xm, &b), f.factor_nnz());
        let bound = solve_backward_error(a.n, U64);
        assert!(
            klu_res <= bound,
            "klu residual {klu_res} (mf residual {mf_res})"
        );
        assert!(mf_res <= bound, "supernodal residual {mf_res}");

        let t_sweep_klu = time_klu_sweep(&mut klu, &a, &b, SWEEP);
        let t_sweep_mf = time_sweep(&a, SWEEP, |a2| {
            let f2 = LuSolver::factor(a2, &defs).unwrap();
            let _ = f2.solve(&b).unwrap();
        });

        println!(
            "{:>8} {:>9} | {:>9.2?} {:>9.2?} {:>9.2?} {:>9.2?} {:>9} {:>7} | {:>9.2?} {:>9.2?} {:>9} | {:>8.2?} {:>8.2?}",
            n, a.nnz(), t_ana, t_fac, t_refac, t_solve, klu_nnz, blocks,
            t_mf_fac, t_mf_solve, mf_nnz, t_sweep_klu, t_sweep_mf
        );
        println!(
            "{:>8} residuals: klu {:.1e}  mf {:.1e}",
            "", klu_res, mf_res
        );

        rspool::install(
            lent::lend(std::thread::available_parallelism().ok().map(|n| n.get())),
            || {
                let (t_fac_par, mut klu_par) = timed(|| sym.factor(&a, &defs).unwrap());
                assert_eq!(klu_par.factor_nnz(), klu_nnz, "parallel factor differs");
                let (t_refac_par, _) = timed(|| klu_par.refactor(&a).unwrap());
                let t_sweep_par = time_klu_sweep(&mut klu_par, &a, &b, SWEEP);
                println!(
                    "{:>8} parallel-blocks: fac {:>8.2?} ({:.1}x) refac {:>8.2?} ({:.1}x) sweep {:>8.2?} ({:.1}x vs sequential)",
                    "",
                    t_fac_par, t_fac.as_secs_f64() / t_fac_par.as_secs_f64(),
                    t_refac_par, t_refac.as_secs_f64() / t_refac_par.as_secs_f64(),
                    t_sweep_par, t_sweep_klu.as_secs_f64() / t_sweep_par.as_secs_f64()
                );
            },
        );

        if let Some(ss) = SsKlu::try_new() {
            if let Some((r, xs)) = ss.run(&a, &b, SWEEP) {
                let ss_res = resid(&a, &xs, &b);
                assert!(ss_res <= bound, "suitesparse klu residual {ss_res}");
                println!(
                    "{:>8} suitesparse-klu: ana {:>8.2?} fac {:>8.2?} refac {:>8.2?} solve {:>8.2?} lnz+unz {:>9} blocks {:>5} sweep {:>8.2?} res {:.1e}",
                    "",
                    Duration::from_secs_f64(r.ana_s),
                    Duration::from_secs_f64(r.fac_s),
                    Duration::from_secs_f64(r.refac_s),
                    Duration::from_secs_f64(r.slv_s),
                    r.lnz + r.unz,
                    r.nblocks,
                    Duration::from_secs_f64(r.sweep_s),
                    ss_res
                );
            }
        }

        let bm: Vec<f64> = (0..n * NRHS).map(|k| ((k * 3) % 17) as f64 - 8.0).collect();
        let (t_batched, xm_batched) = timed(|| klu.solve_many(&bm, NRHS).unwrap());
        let (t_loop, xm_loop) = timed(|| {
            let mut out = vec![0.0; n * NRHS];
            for c in 0..NRHS {
                let xc = klu.solve(&bm[c * n..(c + 1) * n]).unwrap();
                out[c * n..(c + 1) * n].copy_from_slice(&xc);
            }
            out
        });
        assert_eq!(
            xm_batched, xm_loop,
            "batched solve_many must be bit-identical"
        );
        println!(
            "{:>8} solve x{NRHS}: batched {t_batched:.2?} vs looped {t_loop:.2?} ({:.1}x)",
            "",
            t_loop.as_secs_f64() / t_batched.as_secs_f64()
        );
    }
}
