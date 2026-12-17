//! The memory plan bounds the heap peak of the first factorization of the
//! KLU path, on matrices with contested blocks.

use rslab::{KluSymbolic, Settings};
use rsprobe::Context;

pub mod common;
use common::grid::grid2d_general;

#[global_allocator]
static ALLOC: rsprobe::Alloc = rsprobe::Alloc::new();

#[test]
fn klu_plan_bounds_the_first_factorization() {
    let s = Settings::default().with_klu_contest(true);
    common::on(1, || {
        for m in [30, 60] {
            let a = grid2d_general(m, 4.5, -1.0, -0.9, -1.0, -0.9);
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
