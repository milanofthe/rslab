//! The memory plan bounds the heap peak of the first factorization of the
//! KLU path, on matrices with contested blocks.

use num_complex::Complex64;
use rslab::hmatrix::{H2Matrix, H2Options};
use rslab::{KluSymbolic, LdltSymbolic, Scalar, Settings, SparseRhs};
use rsprobe::Context;
use std::alloc::System;
use std::sync::Mutex;

pub mod common;
use common::grid::{grid2d_general, grid2d_lower};
use common::hmatrix::GridKernel;

#[global_allocator]
static ALLOC: rsprobe::Heap = rsprobe::Heap::track(System);

static SERIAL: Mutex<()> = Mutex::new(());

#[test]
fn h2_lu_plan_bounds_factorization_peak() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for n_threads in [1usize, 4] {
        common::on(n_threads, || {
            for symmetric in [true, false] {
                let (tree, src) = GridKernel::new(16, 16, 16, !symmetric);
                let opts = H2Options::new(1e-4);
                let h2 = if symmetric {
                    H2Matrix::build_symmetric(&tree, &src, &opts).unwrap()
                } else {
                    H2Matrix::build(&tree, &src, &opts).unwrap()
                };
                for tol in [0.0, 1e-4] {
                    let plan = h2.lu_memory_plan(tol, 4).unwrap();
                    let h2_copy = h2.clone();
                    let base = ALLOC.live();
                    ALLOC.reset_peak();
                    let fac = h2_copy.into_lu(tol, 0.0).unwrap();
                    let peak = ALLOC.peak().saturating_sub(base) as u64;
                    assert!(
                        peak <= plan.factor_peak_bytes,
                        "threads={n_threads} sym={symmetric} tol={tol}: peak {peak} above plan {}",
                        plan.factor_peak_bytes
                    );
                    assert!(
                        plan.factor_bytes >= fac.bytes() as u64,
                        "threads={n_threads} sym={symmetric} tol={tol}: factor_bytes {} below built {}",
                        plan.factor_bytes,
                        fac.bytes()
                    );
                    assert!(plan.solve_bytes >= fac.apply_bytes(4) as u64);
                }
            }
        });
    }
}

#[test]
fn klu_plan_bounds_the_first_factorization() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let s = Settings::default().with_klu_contest(true);
    common::on(1, || {
        for m in [30, 60] {
            let a = grid2d_general(m, 4.5, -1.0, -0.9, -1.0, -0.9);
            let ctx = Context::builder().build();
            let _on = ctx.enter();
            let sym = KluSymbolic::analyze(&a, &s).unwrap();
            let plan = sym.memory_plan::<f64>(&s, 1);
            let base = ALLOC.live();
            ALLOC.reset_peak();
            let f = {
                let _s = rsprobe::scope!(ERROR, "first factorization");
                sym.factor(&a, &s).unwrap()
            };
            let peak = ALLOC.peak().saturating_sub(base) as u64;
            let r = ctx.record();
            let contested: u64 = r.nodes.iter().map(|n| n.get("contested")).sum();
            assert!(contested > 0, "grid {m}: a contested block");
            assert!(
                peak <= plan.factor_peak_bytes,
                "grid {m}: peak {peak} above the plan {}",
                plan.factor_peak_bytes
            );
            assert!(plan.factor_bytes >= f.heap_bytes(), "grid {m}: factor");
        }
    });
}

fn check_port_matrix_peak<T: Scalar>() {
    let opts = Settings::default();
    let a = grid2d_lower::<T>(50, T::from_real(4.5), T::from_real(-1.0));
    let n = a.n;
    let cols: Vec<Vec<(usize, T)>> = (0..96)
        .map(|k| {
            vec![
                ((k * 23) % n, T::one()),
                ((k * 47 + 7) % n, T::from_real(-1.0)),
            ]
        })
        .collect();
    let b = SparseRhs::from_columns(n, &cols).unwrap();
    let sym = LdltSymbolic::analyze(&a, &opts).unwrap();
    for threads in [1usize, 4] {
        common::on(threads, || {
            let plan = sym.port_matrix_memory_plan(&opts, &b).unwrap();
            let dense = sym.memory_plan::<T>(&opts, b.ncols());
            assert!(
                plan.solve_bytes < dense.solve_bytes,
                "threads={threads}: sparse {} not below dense {}",
                plan.solve_bytes,
                dense.solve_bytes
            );
            let f = sym.factor(&a, &opts).unwrap();
            for _ in 0..4 {
                drop(f.port_matrix(&b).unwrap());
            }
            let base = ALLOC.live();
            ALLOC.reset_peak();
            let z = f.port_matrix(&b).unwrap();
            let peak = ALLOC.peak().saturating_sub(base) as u64;
            drop(z);
            assert!(
                peak <= plan.solve_bytes,
                "threads={threads}: port_matrix peak {peak} above plan {}",
                plan.solve_bytes
            );
        });
    }
}

#[test]
fn ldlt_port_matrix_plan_bounds_solve_peak() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    check_port_matrix_peak::<f64>();
    check_port_matrix_peak::<Complex64>();
}
