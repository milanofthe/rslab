//! The memory plan bounds the heap peak of the first factorization of the
//! KLU path, on matrices with contested blocks, whose first factorization
//! holds the factors of both of their orders at once. The peak is the
//! `peak` of an rsprobe scope around the factorization (`rsprobe::Alloc`,
//! feature `rsprobe/alloc`), which counts the calling thread, so the
//! factorizations run on one worker.

use rslab::{GeneralCsc, KluSymbolic, Settings};
use rsprobe::Context;

pub mod common;
#[path = "common/grid.rs"]
mod grid;

#[global_allocator]
static ALLOC: rsprobe::Alloc = rsprobe::Alloc::new();

#[test]
fn klu_plan_bounds_the_first_factorization() {
    let s = Settings::default().with_klu_contest(true);
    common::on(1, || {
        for m in [30, 60] {
            let (rows, cols) = grid::grid(m);
            let vals: Vec<f64> = (rows.iter().zip(&cols))
                .map(|(&r, &c)| match r.cmp(&c) {
                    std::cmp::Ordering::Equal => 4.5,
                    std::cmp::Ordering::Less => -1.0,
                    std::cmp::Ordering::Greater => -0.9,
                })
                .collect();
            let a = GeneralCsc::from_triplets(m * m, &rows, &cols, &vals).unwrap();
            let ctx = Context::builder().build();
            let _on = ctx.enter();
            let sym = KluSymbolic::analyze(&a, &s).unwrap();
            let plan = sym.memory_plan::<f64>(&s, 1);
            let f = {
                let _s = rsprobe::scope!(ERROR, "first factorization");
                sym.factor(&a, &s).unwrap()
            };
            let r = ctx.record();
            let contested: u64 = r.nodes.iter().map(|n| n.get("contested")).sum();
            assert!(contested > 0, "grid {m}: a contested block");
            let at = r.find(&["first factorization"]).expect("the scope");
            let peak = r.nodes[at as usize].get("peak");
            assert!(
                peak <= plan.factor_peak_bytes,
                "grid {m}: peak {peak} above the plan {}",
                plan.factor_peak_bytes
            );
            assert!(plan.factor_bytes >= f.heap_bytes(), "grid {m}: factor");
        }
    });
}
