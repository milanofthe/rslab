//! The Newton loop's contract: once a factorization exists and a
//! `SolveWork` has served one solve, refactoring (KLU) and solving into the
//! caller's buffers (all three direct solvers, one right-hand side plain and
//! transposed, and several) allocate nothing on the calling thread and give
//! the bits of the allocating entry points. The block solves of the
//! supernodal solvers take their nodes' products as GEMMs, whose scratch the
//! patched `gemm-common` keeps per thread. The pool's path is held to the
//! bits of the calling thread's: its tasks allocate on the workers they run
//! on.
//!
//! The counts are the `allocs` of an rsprobe scope around the runs, in a
//! context of the test's own (`rsprobe::Alloc`, feature `rsprobe/alloc`), at
//! INFO, the default threshold: rslab's scopes and measures are active.

use rslab::prelude::*;
use rslab::{GeneralCsc, KluSolver, LdltSymbolic, LuSymbolic, Settings, SolveWork};
use rsprobe::{Context, Level};

pub mod common;

#[global_allocator]
static ALLOC: rsprobe::Alloc = rsprobe::Alloc::new();

fn allocs(threshold: Level, f: impl FnMut()) -> u64 {
    counted(threshold, 2, 100, f)
}

fn counted(threshold: Level, warm: usize, runs: usize, mut f: impl FnMut()) -> u64 {
    let ctx = Context::builder().threshold(threshold).build();
    let _on = ctx.enter();
    (0..warm).for_each(|_| f());
    {
        let _s = rsprobe::scope!(ERROR, "runs");
        (0..runs).for_each(|_| f());
    }
    let r = ctx.record();
    let node = r.find(&["runs"]).expect("the runs' scope");
    r.nodes[node as usize].get("allocs")
}

fn five_point_grid(m: usize, lower_only: bool) -> (usize, Vec<usize>, Vec<usize>, Vec<f64>) {
    let (r, c, v) = common::grid::grid2d_shifted(m, 0.0, lower_only);
    (m * m, r, c, v)
}

macro_rules! check_solves {
    ($what:expr, $s:expr, $n:expr, $level:expr, $limit:expr) => {{
        let (s, n) = (&$s, $n);
        let nrhs = 3;
        let b: Vec<f64> = (0..n * nrhs).map(|i| 1.0 + (i % 7) as f64).collect();
        let mut x = vec![0.0; n * nrhs];
        let mut work = SolveWork::new();
        let one = allocs($level, || {
            s.solve_into(&b[..n], &mut x[..n], &mut work).unwrap()
        });
        assert!(one <= $limit, "{}: solve_into allocates {one}", $what);
        assert_eq!(
            x[..n],
            s.solve(&b[..n]).unwrap()[..],
            "{}: solve bits",
            $what
        );
        let tr = allocs($level, || {
            s.solve_transpose_into(&b[..n], &mut x[..n], &mut work)
                .unwrap()
        });
        assert!(
            tr <= $limit,
            "{}: solve_transpose_into allocates {tr}",
            $what
        );
        assert_eq!(
            x[..n],
            s.solve_transpose(&b[..n]).unwrap()[..],
            "{}: transpose bits",
            $what
        );
        let many = allocs($level, || {
            s.solve_many_into(&b, nrhs, &mut x, &mut work).unwrap()
        });
        assert!(
            many <= $limit,
            "{}: solve_many_into allocates {many}",
            $what
        );
        assert_eq!(
            x,
            s.solve_many(&b, nrhs).unwrap(),
            "{}: solve_many bits",
            $what
        );
    }};
}

#[test]
fn klu_reuses_the_workspace_after_parallel_replay() {
    let (n, r, c, v) = five_point_grid(10, false);
    let a = GeneralCsc::from_triplets(n, &r, &c, &v).unwrap();
    let mut klu = KluSolver::factor(&a, &Settings::default()).unwrap();
    common::on(2, || {
        for _ in 0..10 {
            klu.refactor(&a).unwrap();
        }
    });
    assert_eq!(allocs(Level::INFO, || klu.refactor(&a).unwrap()), 0);
}

#[test]
fn a_warm_newton_loop_allocates_nothing() {
    let opts = Settings::default();
    for m in [6, 40] {
        let (n, r, c, v) = five_point_grid(m, false);
        let a = GeneralCsc::from_triplets(n, &r, &c, &v).unwrap();
        let mut klu = KluSolver::factor(&a, &opts).unwrap();
        let refactor = allocs(Level::INFO, || klu.refactor(&a).unwrap());
        assert_eq!(refactor, 0, "KLU refactor allocates (n = {n})");
        check_solves!(format!("KLU n={n}"), klu, n, Level::INFO, 0);

        let lu = LuSymbolic::analyze(&a, &opts)
            .unwrap()
            .factor(&a, &opts)
            .unwrap();
        check_solves!(format!("LU n={n}"), lu, n, Level::INFO, 0);

        let (n, r, c, v) = five_point_grid(m, true);
        let s = CscMatrix::from_triplets(n, &r, &c, &v).unwrap();
        let ldlt = LdltSymbolic::analyze(&s, &opts)
            .unwrap()
            .factor(&s, &opts)
            .unwrap();
        check_solves!(format!("LDLT n={n}"), ldlt, n, Level::INFO, 0);

        let lu_par = LuSymbolic::analyze(&a, &opts)
            .unwrap()
            .factor(&a, &opts)
            .unwrap();
        let ldlt_par = LdltSymbolic::analyze(&s, &opts)
            .unwrap()
            .factor(&s, &opts)
            .unwrap();
        common::on(4, || {
            check_solves!(format!("LU n={n}, pool"), lu_par, n, Level::INFO, u64::MAX);
            check_solves!(
                format!("LDLT n={n}, pool"),
                ldlt_par,
                n,
                Level::INFO,
                u64::MAX
            );
        });
        let b: Vec<f64> = (0..n).map(|i| 1.0 - (i % 5) as f64).collect();
        assert_eq!(
            lu_par.solve(&b).unwrap(),
            lu.solve(&b).unwrap(),
            "LU n={n}: the pool's path differs from the calling thread's bits"
        );
        assert_eq!(
            ldlt_par.solve(&b).unwrap(),
            ldlt.solve(&b).unwrap(),
            "LDLT n={n}: the pool's path differs from the calling thread's bits"
        );
    }
}

// https://github.com/milanofthe/rslab/issues/294
#[test]
fn a_warm_supernodal_refactor_allocates_the_same_at_every_size() {
    let opts = Settings::default();
    let count = |m: usize| {
        let (n, r, c, v) = five_point_grid(m, false);
        let a = GeneralCsc::from_triplets(n, &r, &c, &v).unwrap();
        let sym = LuSymbolic::analyze(&a, &opts).unwrap();
        let mut lu = sym.factor(&a, &opts).unwrap();
        let lu_count = allocs(Level::INFO, || sym.refactor(&a, &opts, &mut lu).unwrap());
        let (n, r, c, v) = five_point_grid(m, true);
        let s = CscMatrix::from_triplets(n, &r, &c, &v).unwrap();
        let dsym = LdltSymbolic::analyze(&s, &opts).unwrap();
        let mut ldlt = dsym.factor(&s, &opts).unwrap();
        let ldlt_count = allocs(Level::INFO, || dsym.refactor(&s, &opts, &mut ldlt).unwrap());
        (lu_count, ldlt_count)
    };
    let (smallest_side, larger_side) = (6, 12);
    let (lu, ldlt) = count(smallest_side);
    assert_eq!(
        count(larger_side),
        (lu, ldlt),
        "per 100 refactors, n = 144 against n = 36"
    );
}

#[test]
fn block_arnoldi_steps_allocate_nothing() {
    use num_complex::Complex;
    use rslab::{BlockArnoldi, FnOperator, KrylovSettings};
    let n = 64;
    let a: Vec<Complex<f64>> = (0..n * n)
        .map(|q| Complex::new(((q * 7 + 3) % 11) as f64, ((q * 5 + 1) % 13) as f64))
        .collect();
    let op = FnOperator::new(n, |x: &[Complex<f64>], y: &mut [Complex<f64>], s: usize| {
        for c in 0..s {
            for i in 0..n {
                let mut acc = Complex::new(0.0, 0.0);
                for j in 0..n {
                    acc += a[i * n + j] * x[c * n + j];
                }
                y[c * n + i] = acc;
            }
        }
    });
    let r: Vec<Complex<f64>> = (0..2 * n)
        .map(|i| Complex::new(1.0 + i as f64, 0.5))
        .collect();
    let mut ar = BlockArnoldi::new(&r, n, 2, 24, &KrylovSettings::default()).unwrap();
    let steps = counted(Level::INFO, 1, 20, || {
        ar.step(&op).unwrap();
    });
    assert_eq!(steps, 0, "allocations in 20 steps");
}

#[test]
fn dense_lu_and_batch_allocate_nothing() {
    use rslab::dense::{
        solve_batch_into, solve_batch_scratch_len, solve_dense_many_into, solve_dense_scratch_len,
        DenseLu,
    };

    for n in [1, 2, 4, 8, 16, 32, 64] {
        let mut a = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = ((i * 3 + j * 5) % 7) as f64 * 0.1;
            }
            a[i * n + i] += (n as f64) + 2.0;
        }
        let b: Vec<f64> = (0..n * 3).map(|i| 1.0 + (i % 5) as f64).collect();
        let mut out = vec![0.0; n * 3];
        let mut packed = vec![0.0; DenseLu::<f64>::storage_len(n)];
        let mut pivots = vec![0usize; DenseLu::<f64>::pivots_len(n)];
        let mut scratch = vec![0.0; solve_dense_scratch_len(n, 3)];

        let lu_allocs = allocs(Level::INFO, || {
            let lu = DenseLu::factor_row_major(n, &a, &mut packed, &mut pivots).unwrap();
            lu.solve_into(&b[..n], &mut out[..n]).unwrap();
            lu.solve_transpose_into(&b[..n], &mut out[..n]).unwrap();
            lu.solve_many_into(&b, 3, &mut out).unwrap();
            lu.solve_many_transpose_into(&b, 3, &mut out).unwrap();
        });
        assert_eq!(lu_allocs, 0, "DenseLu n={n} allocates {lu_allocs}");

        let one_shot = allocs(Level::INFO, || {
            solve_dense_many_into(&a, &b, n, 3, &mut out, &mut scratch).unwrap();
        });
        assert_eq!(
            one_shot, 0,
            "solve_dense_many_into n={n} allocates {one_shot}"
        );

        let singular = vec![0.0f64; n * n];
        let fail_allocs = allocs(Level::INFO, || {
            assert!(DenseLu::factor_row_major(n, &singular, &mut packed, &mut pivots).is_err());
        });
        assert_eq!(
            fail_allocs, 0,
            "DenseLu singular n={n} allocates {fail_allocs}"
        );

        if n <= 16 {
            let count = 12;
            let ba: Vec<f64> = a.iter().copied().cycle().take(count * n * n).collect();
            let bb: Vec<f64> = b[..n * 2]
                .iter()
                .copied()
                .cycle()
                .take(count * n * 2)
                .collect();
            let mut bout = vec![0.0; count * n * 2];
            let mut bscratch = vec![0.0; solve_batch_scratch_len(n, 2)];
            let batch_allocs = allocs(Level::INFO, || {
                solve_batch_into(&ba, &bb, n, 2, count, &mut bout, &mut bscratch).unwrap();
            });
            assert_eq!(
                batch_allocs, 0,
                "solve_batch_into n={n} allocates {batch_allocs}"
            );
        }
    }
}

#[test]
fn klu_refactor_values_failure_and_auto_dense_allocate_nothing() {
    let opts = Settings::default().with_serial(true);

    let (n, r, c, v) = five_point_grid(10, false);
    let a = GeneralCsc::from_triplets(n, &r, &c, &v).unwrap();
    let mut klu = KluSolver::factor(&a, &opts).unwrap();
    let mut bad_vals = a.values.clone();
    bad_vals.fill(0.0);
    let b: Vec<f64> = (0..n * 2).map(|i| 1.0 + (i % 7) as f64).collect();
    let mut x = vec![0.0; n * 2];
    let mut work = SolveWork::new();

    let klu_allocs = allocs(Level::INFO, || {
        klu.refactor_values(&a.values).unwrap();
        klu.solve_into(&b[..n], &mut x[..n], &mut work).unwrap();
        klu.solve_many_transpose_into(&b, 2, &mut x, &mut work)
            .unwrap();
        assert!(matches!(
            klu.refactor_values(&bad_vals),
            Err(RslabError::SingularBasis { .. })
        ));
        klu.refactor_values(&a.values).unwrap();
    });
    assert_eq!(
        klu_allocs, 0,
        "KLU refactor_values + failure allocates {klu_allocs}"
    );

    for (m, want_backend) in [
        (3, rslab::AutoBackend::Dense),
        (10, rslab::AutoBackend::Klu),
    ] {
        let (n, r, c, v) = five_point_grid(m, false);
        let a = GeneralCsc::from_triplets(n, &r, &c, &v).unwrap();
        let mut auto = rslab::AutoSolver::factor(&a, &opts).unwrap();
        assert_eq!(auto.backend(), Some(want_backend));
        let mut vals_a = a.values.clone();
        let mut vals_b = a.values.clone();
        vals_b[0] += 0.25;
        let b: Vec<f64> = (0..n * 2).map(|i| 1.0 + (i % 5) as f64).collect();
        let mut x = vec![0.0; n * 2];
        let mut work = SolveWork::new();
        let mut toggle = false;
        let auto_allocs = allocs(Level::INFO, || {
            toggle = !toggle;
            let src = if toggle { &vals_a } else { &vals_b };
            auto.values_mut().copy_from_slice(src);
            auto.refactor(&opts).unwrap();
            auto.solve_into(&b[..n], &mut x[..n], &mut work).unwrap();
            auto.solve_transpose_into(&b[..n], &mut x[..n], &mut work)
                .unwrap();
            auto.solve_many_into(&b, 2, &mut x, &mut work).unwrap();
            auto.solve_many_transpose_into(&b, 2, &mut x, &mut work)
                .unwrap();
        });
        assert_eq!(
            auto_allocs, 0,
            "AutoSolver ({want_backend:?}, n={n}) allocates {auto_allocs}"
        );
        vals_a.fill(0.0);
        if want_backend == rslab::AutoBackend::Dense {
            let dense_fail = allocs(Level::INFO, || {
                auto.values_mut().copy_from_slice(&vals_a);
                assert!(auto.refactor(&opts).is_err());
                auto.values_mut().copy_from_slice(&vals_b);
                auto.refactor(&opts).unwrap();
            });
            assert_eq!(
                dense_fail, 0,
                "AutoSolver Dense singular allocates {dense_fail}"
            );
        }
    }
}

#[test]
fn gmres_reuses_panels_and_bases_across_restarts() {
    use rslab::{gmres, GmresWork, KrylovSettings, NoPreconditioner};
    let (n, r, c, v) = five_point_grid(5, false);
    let a = GeneralCsc::from_triplets(n, &r, &c, &v).unwrap();
    let b: Vec<_> = (1..=n).map(|i| i as f64).collect();
    let settings = KrylovSettings::default().with_restart(4);
    let expected = gmres(&a, &b, &NoPreconditioner, &settings, None).unwrap();
    assert!(expected.converged && expected.iters > 4);
    let mut work = GmresWork::new();
    let mut x = vec![0.0; n];
    let count = allocs(Level::INFO, || {
        let info = work
            .solve_into(&a, &b, &NoPreconditioner, &settings, None, &mut x)
            .unwrap();
        assert_eq!(info.iters, expected.iters);
        assert_eq!(info.final_res, expected.final_res);
        assert_eq!(x, expected.x);
    });
    assert_eq!(count, 0);
}
