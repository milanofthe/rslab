//! Tests for public small dense LU (`DenseLu`, `solve_dense_into`,
//! `solve_dense_many_into`), batched SIMD LU (`solve_batch_into`), KLU
//! Newton-loop ergonomics (`refactor_values`, `solve_many_transpose*`,
//! `Settings::with_serial`), and `AutoBackend::Dense`.

use std::sync::Arc;

use num_complex::Complex;
use rslab::dense::{
    solve_batch_into, solve_batch_scratch_len, solve_dense_into, solve_dense_many_into,
    solve_dense_scratch_len, DenseLu,
};
use rslab::{
    AutoBackend, AutoSolver, AutoSymbolic, CscLayout, CscMatrix, GeneralCsc, KluSymbolic,
    LdltSolver, LuSolver, RslabError, Scalar, Settings, SolveWork, ZeroPivotAction,
};

pub mod common;
use common::constants::{solve_backward_error, U32, U64, UC32, UC64};

fn assert_send_sync<T: Send + Sync>() {}

fn lcg(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 33) as f64 / (1u64 << 31) as f64) - 0.5
}

fn dense_row_major<T: Scalar>(n: usize, seed: u64) -> Vec<T> {
    let mut s = seed.wrapping_add(1);
    let mut a = vec![T::zero(); n * n];
    for i in 0..n {
        for j in 0..n {
            let re = lcg(&mut s);
            let im = if T::COMPLEX { lcg(&mut s) } else { 0.0 };
            a[i * n + j] = T::from_parts(re, im);
        }
        let diag = T::from_real((n as f64) + 1.5);
        a[i * n + i] = a[i * n + i] + diag;
    }
    a
}

fn dense_rhs<T: Scalar>(n: usize, nrhs: usize, seed: u64) -> Vec<T> {
    let mut s = seed.wrapping_add(7);
    (0..n * nrhs)
        .map(|_| {
            let re = lcg(&mut s);
            let im = if T::COMPLEX { lcg(&mut s) } else { 0.0 };
            T::from_parts(re, im)
        })
        .collect()
}

fn backward_error_dense<T: Scalar>(a: &[T], n: usize, x: &[T], b: &[T], transpose: bool) -> f64 {
    let mut a_inf = 0.0f64;
    for i in 0..n {
        let mut row = 0.0f64;
        for j in 0..n {
            let v = if transpose {
                a[j * n + i]
            } else {
                a[i * n + j]
            };
            row += v.magnitude();
        }
        a_inf = a_inf.max(row);
    }
    let x_inf = x.iter().map(|v| v.magnitude()).fold(0.0f64, f64::max);
    let b_inf = b.iter().map(|v| v.magnitude()).fold(0.0f64, f64::max);
    let mut r_inf = 0.0f64;
    for i in 0..n {
        let mut ax = T::zero();
        for j in 0..n {
            let v = if transpose {
                a[j * n + i]
            } else {
                a[i * n + j]
            };
            ax = ax + v * x[j];
        }
        r_inf = r_inf.max((ax - b[i]).magnitude());
    }
    r_inf / (a_inf * x_inf + b_inf).max(f64::MIN_POSITIVE)
}

fn check_dense_lu_scalar<T: Scalar>(unit_roundoff: f64) {
    for &n in &[0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 32, 64, 72] {
        let a = dense_row_major::<T>(n, n as u64 + 10);
        let mut packed = vec![T::zero(); DenseLu::<T>::storage_len(n)];
        let mut pivots = vec![0usize; DenseLu::<T>::pivots_len(n)];
        let lu = DenseLu::factor_row_major(n, &a, &mut packed, &mut pivots).unwrap();
        assert_eq!(lu.n(), n);
        if n == 0 {
            continue;
        }
        let bound = solve_backward_error(n, unit_roundoff);
        for nrhs in [1, 3] {
            let b = dense_rhs::<T>(n, nrhs, n as u64 + 100 + nrhs as u64);
            let mut x = vec![T::zero(); n * nrhs];
            lu.solve_many_into(&b, nrhs, &mut x).unwrap();
            for c in 0..nrhs {
                let err = backward_error_dense(
                    &a,
                    n,
                    &x[c * n..(c + 1) * n],
                    &b[c * n..(c + 1) * n],
                    false,
                );
                assert!(
                    err <= bound,
                    "n={n} nrhs={nrhs} col={c}: err={err:e} > {bound:e}"
                );
            }
            let mut xt = vec![T::zero(); n * nrhs];
            lu.solve_many_transpose_into(&b, nrhs, &mut xt).unwrap();
            for c in 0..nrhs {
                let err = backward_error_dense(
                    &a,
                    n,
                    &xt[c * n..(c + 1) * n],
                    &b[c * n..(c + 1) * n],
                    true,
                );
                assert!(
                    err <= bound,
                    "transpose n={n} nrhs={nrhs} col={c}: err={err:e} > {bound:e}"
                );
            }
        }
    }
}

#[test]
fn dense_lu_accuracy_across_all_scalars_and_sizes() {
    check_dense_lu_scalar::<f64>(U64);
    check_dense_lu_scalar::<f32>(U32);
    check_dense_lu_scalar::<Complex<f64>>(UC64);
    check_dense_lu_scalar::<Complex<f32>>(UC32);
}

#[test]
fn dense_one_shot_and_batch_accuracy_and_tails() {
    for &n in &[0, 1, 2, 3, 4, 5, 8, 15, 16, 17, 32, 64, 75] {
        let a = dense_row_major::<f64>(n, n as u64 + 50);
        let bound = solve_backward_error(n.max(1), U64);
        for &nrhs in &[1, 2, 4, 6] {
            let b = dense_rhs::<f64>(n, nrhs, n as u64 + nrhs as u64);
            let mut out = vec![0.0; n * nrhs];
            let mut scratch = vec![0.0; solve_dense_scratch_len(n, nrhs)];
            if nrhs == 1 {
                solve_dense_into(&a, &b, n, &mut out, &mut scratch).unwrap();
            } else {
                solve_dense_many_into(&a, &b, n, nrhs, &mut out, &mut scratch).unwrap();
            }
            for c in 0..nrhs {
                if n > 0 {
                    let err = backward_error_dense(
                        &a,
                        n,
                        &out[c * n..(c + 1) * n],
                        &b[c * n..(c + 1) * n],
                        false,
                    );
                    assert!(err <= bound, "one-shot n={n} nrhs={nrhs}: err={err:e}");
                }
            }
        }
    }

    for &n in &[1, 2, 3, 4, 8, 15, 16, 20] {
        let bound = solve_backward_error(n, U64);
        for &nrhs in &[1, 4, 6] {
            for &count in &[0, 1, 3, 4, 5, 8, 11] {
                let mut a = Vec::with_capacity(count * n * n);
                let mut b = Vec::with_capacity(count * n * nrhs);
                for q in 0..count {
                    a.extend_from_slice(&dense_row_major::<f64>(n, (q * 31 + n) as u64));
                    b.extend_from_slice(&dense_rhs::<f64>(n, nrhs, (q * 17 + nrhs) as u64));
                }
                let mut out = vec![0.0; count * n * nrhs];
                let mut scratch = vec![0.0; solve_batch_scratch_len(n, nrhs)];
                solve_batch_into(&a, &b, n, nrhs, count, &mut out, &mut scratch).unwrap();
                for q in 0..count {
                    let aq = &a[q * n * n..(q + 1) * n * n];
                    for c in 0..nrhs {
                        let off = q * n * nrhs + c * n;
                        let err = backward_error_dense(
                            aq,
                            n,
                            &out[off..off + n],
                            &b[off..off + n],
                            false,
                        );
                        assert!(
                            err <= bound,
                            "batch n={n} nrhs={nrhs} count={count} sys={q} col={c}: err={err:e}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn dense_lu_and_batch_reject_singular_non_finite_and_mismatched_inputs() {
    for &n in &[1, 2, 4, 8, 16, 20, 70] {
        let mut packed = vec![0.0; DenseLu::<f64>::storage_len(n)];
        let mut pivots = vec![0usize; DenseLu::<f64>::pivots_len(n)];
        let mut out = vec![0.0; n];
        let mut scratch = vec![0.0; solve_dense_scratch_len(n, 1)];
        let b = vec![1.0; n];

        for bad in [0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut a = dense_row_major::<f64>(n, 99);
            for i in 0..n {
                a[i * n] = bad;
            }
            assert!(matches!(
                DenseLu::factor_row_major(n, &a, &mut packed, &mut pivots),
                Err(RslabError::NumericallyRankDeficient)
            ));
            assert!(matches!(
                solve_dense_into(&a, &b, n, &mut out, &mut scratch),
                Err(RslabError::NumericallyRankDeficient)
            ));
        }

        let count = 9;
        let mut ba = Vec::with_capacity(count * n * n);
        for q in 0..count {
            let mut m = dense_row_major::<f64>(n, q as u64 + 3);
            if q == 3 {
                for i in 0..n {
                    m[i * n] = 0.0;
                }
            }
            ba.extend_from_slice(&m);
        }
        let bb = vec![1.0; count * n];
        let mut bout = vec![0.0; count * n];
        let mut bscratch = vec![0.0; solve_batch_scratch_len(n, 1)];
        assert!(matches!(
            solve_batch_into(&ba, &bb, n, 1, count, &mut bout, &mut bscratch),
            Err(RslabError::NumericallyRankDeficient)
        ));
    }

    let mut p = [0.0; 3];
    let mut piv = [0usize; 2];
    assert!(matches!(
        DenseLu::factor_in_place(2, &mut p, &mut piv),
        Err(RslabError::DimensionMismatch {
            expected: 4,
            got: 3
        })
    ));
    let mut out = [0.0; 2];
    let mut scr = [0.0; 0];
    assert!(matches!(
        solve_dense_into(&[1.0; 3], &[1.0; 2], 2, &mut out, &mut scr),
        Err(RslabError::DimensionMismatch {
            expected: 4,
            got: 3
        })
    ));
}

#[test]
fn dense_lu_is_thread_safe_on_separate_storage() {
    std::thread::scope(|scope| {
        for tid in 0..4u64 {
            scope.spawn(move || {
                let n = 8;
                let a = dense_row_major::<f64>(n, tid + 1);
                let b = dense_rhs::<f64>(n, 2, tid + 10);
                let mut packed = vec![0.0; DenseLu::<f64>::storage_len(n)];
                let mut pivots = vec![0usize; DenseLu::<f64>::pivots_len(n)];
                let mut x = vec![0.0; n * 2];
                for _ in 0..50 {
                    let lu = DenseLu::factor_row_major(n, &a, &mut packed, &mut pivots).unwrap();
                    lu.solve_many_into(&b, 2, &mut x).unwrap();
                }
                let bound = solve_backward_error(n, U64);
                assert!(backward_error_dense(&a, n, &x[..n], &b[..n], false) <= bound);
            });
        }
    });
}

#[test]
fn klu_and_auto_send_sync_serial_and_many_transpose() {
    assert_send_sync::<KluSymbolic>();
    assert_send_sync::<AutoSymbolic>();

    let n = 30;
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();
    for i in 0..n {
        rows.push(i);
        cols.push(i);
        vals.push(5.0 + 0.1 * i as f64);
        if i > 0 {
            rows.push(i);
            cols.push(i - 1);
            vals.push(-0.6);
        }
        if i + 1 < n {
            rows.push(i);
            cols.push(i + 1);
            vals.push(-1.3);
        }
    }
    let a = GeneralCsc::from_triplets(n, &rows, &cols, &vals).unwrap();
    let opts = Settings::default().with_serial(true);
    let sym = Arc::new(KluSymbolic::analyze(&a, &opts).unwrap());

    let nrhs = 3;
    let b = dense_rhs::<f64>(n, nrhs, 42);
    let bound = solve_backward_error(n, U64);

    let klu = sym.factor(&a, &opts).unwrap();
    let xt_klu = klu.solve_many_transpose(&b, nrhs).unwrap();
    let mut xt_klu_into = vec![0.0; n * nrhs];
    let mut work = SolveWork::new();
    klu.solve_many_transpose_into(&b, nrhs, &mut xt_klu_into, &mut work)
        .unwrap();
    assert_eq!(xt_klu, xt_klu_into);

    let lu = LuSolver::factor(&a, &opts).unwrap();
    let xt_lu = lu.solve_many_transpose(&b, nrhs).unwrap();

    let auto = AutoSolver::factor(&a, &opts).unwrap();
    assert_eq!(auto.backend(), Some(AutoBackend::Klu));
    let xt_auto = auto.solve_many_transpose(&b, nrhs).unwrap();

    for c in 0..nrhs {
        let col_b = &b[c * n..(c + 1) * n];
        for xt in [&xt_klu, &xt_lu, &xt_auto] {
            let col_x = &xt[c * n..(c + 1) * n];
            let mut atx = vec![0.0; n];
            for (j, slot) in atx.iter_mut().enumerate().take(n) {
                let mut s = 0.0;
                for k in a.col_ptr[j]..a.col_ptr[j + 1] {
                    s += a.values[k] * col_x[a.row_idx[k]];
                }
                *slot = s;
            }
            let r_inf = atx
                .iter()
                .zip(col_b)
                .map(|(u, v)| (u - v).abs())
                .fold(0.0f64, f64::max);
            let x_inf = col_x.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            let b_inf = col_b.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            assert!(r_inf / (10.0 * x_inf + b_inf) <= bound);
        }
    }

    let (sr, sc, sv) = common::grid::grid2d_shifted(5, 0.0, true);
    let sym_a = CscMatrix::from_triplets(25, &sr, &sc, &sv).unwrap();
    let ldlt = LdltSolver::factor(&sym_a, &opts).unwrap();
    let sb = dense_rhs::<f64>(25, 2, 77);
    assert_eq!(
        ldlt.solve_many(&sb, 2).unwrap(),
        ldlt.solve_many_transpose(&sb, 2).unwrap()
    );

    common::on(4, || {
        std::thread::scope(|scope| {
            for t in 0..4usize {
                let sym = Arc::clone(&sym);
                let a = a.clone();
                let opts = opts.clone();
                scope.spawn(move || {
                    let mut solver = sym.factor(&a, &opts).unwrap();
                    let mut vals = a.values.clone();
                    vals[0] += (t + 1) as f64;
                    solver.refactor_values(&vals).unwrap();
                    let mut x = vec![0.0; n];
                    let mut w = SolveWork::new();
                    solver.solve_into(&vec![1.0; n], &mut x, &mut w).unwrap();
                });
            }
        });
    });
}

#[test]
fn auto_routes_small_and_dense_to_dense_and_sparse_to_klu() {
    let opts = Settings::default().with_serial(true);

    for n in [1, 2, 8, 16] {
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            vals.push(4.0);
            if i + 1 < n {
                rows.push(i);
                cols.push(i + 1);
                vals.push(-1.0);
                rows.push(i + 1);
                cols.push(i);
                vals.push(-0.5);
            }
        }
        let a = GeneralCsc::from_triplets(n, &rows, &cols, &vals).unwrap();
        let sym = AutoSymbolic::analyze(CscLayout::of(&a).unwrap(), &a.values, &opts).unwrap();
        assert_eq!(sym.is_dense(), Some(true));
        let mut f = sym.factorizer::<f64>();
        assert_eq!(
            f.refactor_values(&a.values, &opts).unwrap(),
            AutoBackend::Dense
        );
        let b = dense_rhs::<f64>(n, 1, n as u64);
        let x = f.solve(&b).unwrap();
        let xt = f.solve_transpose(&b).unwrap();
        let bound = solve_backward_error(n, U64);
        let mut dense_a = vec![0.0; n * n];
        for j in 0..n {
            for k in a.col_ptr[j]..a.col_ptr[j + 1] {
                dense_a[a.row_idx[k] * n + j] = a.values[k];
            }
        }
        assert!(backward_error_dense(&dense_a, n, &x, &b, false) <= bound);
        assert!(backward_error_dense(&dense_a, n, &xt, &b, true) <= bound);
        let (phase, log_abs) = f.log_det().unwrap();
        assert!(phase.abs() == 1.0 && log_abs.is_finite());
    }

    let n = 32;
    let dense_vals = dense_row_major::<f64>(n, 5);
    let mut rows = Vec::with_capacity(n * n);
    let mut cols = Vec::with_capacity(n * n);
    let mut vals = Vec::with_capacity(n * n);
    for j in 0..n {
        for i in 0..n {
            rows.push(i);
            cols.push(j);
            vals.push(dense_vals[i * n + j]);
        }
    }
    let a_dense = GeneralCsc::from_triplets(n, &rows, &cols, &vals).unwrap();
    assert_eq!(
        AutoSolver::factor(&a_dense, &opts).unwrap().backend(),
        Some(AutoBackend::Dense)
    );

    let prec =
        Settings::default().with_zero_pivot(ZeroPivotAction::PerturbToEps { abs_floor: 1e-8 });
    assert_ne!(
        AutoSolver::factor(&a_dense, &prec).unwrap().backend(),
        Some(AutoBackend::Dense)
    );
}
