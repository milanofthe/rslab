//! The memory plan bounds the heap peak of the first factorization of the
//! KLU path, on matrices with contested blocks.

use num_complex::Complex64;
use rslab::hmatrix::{
    cross, BlockSource, Bound, Bounds, ClusterTree, Entries, H2Matrix, H2Options, Halving, LowRank,
};
use rslab::{KluSymbolic, Settings};
use rsprobe::Context;

pub mod common;
use common::grid::grid2d_general;

#[global_allocator]
static ALLOC: rsprobe::Alloc = rsprobe::Alloc::new();

struct GridKernel {
    pts: Vec<[f64; 3]>,
    boxes: Vec<Bounds>,
    asymmetric: bool,
}

impl GridKernel {
    fn new(nx: usize, ny: usize, leaf: usize, asymmetric: bool) -> (ClusterTree, Self) {
        let mut pts = Vec::with_capacity(nx * ny);
        for iy in 0..ny {
            for ix in 0..nx {
                pts.push([ix as f64 / nx as f64, iy as f64 / ny as f64, 0.0]);
            }
        }
        let sups: Vec<Bounds> = pts.iter().map(|&p| Bounds::point(p)).collect();
        let tree = ClusterTree::bisected(&sups, leaf, Halving::Median).unwrap();
        let boxes = tree.bounds(|i| sups[i]);
        (
            tree,
            GridKernel {
                pts,
                boxes,
                asymmetric,
            },
        )
    }
}

impl Entries<Complex64> for GridKernel {
    fn entry(&self, i: usize, j: usize) -> Complex64 {
        if i == j {
            return Complex64::new(20.0, 1.0);
        }
        let (p, q) = (self.pts[i], self.pts[j]);
        let r = ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt();
        let inv = 1.0 / (r + 0.05);
        let phase = 1.5 * r;
        let base = Complex64::new(inv * phase.cos(), inv * phase.sin());
        if self.asymmetric {
            base * (1.0 + 0.3 * p[0] - 0.2 * q[1])
        } else {
            base
        }
    }
}

impl BlockSource<Complex64> for GridKernel {
    fn admissible(&self, r: usize, c: usize) -> bool {
        self.boxes[r].apart(&self.boxes[c], 1.5)
    }

    fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<Complex64>> {
        cross(self, rows, cols, Bound::Relative(1e-5))
    }
}

#[test]
fn h2_lu_plan_bounds_factorization_peak() {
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
                    let ctx = Context::builder().build();
                    let _on = ctx.enter();
                    let fac = {
                        let _s = rsprobe::scope!(ERROR, "h2 lu factor");
                        h2_copy.into_lu(tol, 0.0).unwrap()
                    };
                    let r = ctx.record();
                    let at = r.find(&["h2 lu factor"]).expect("the scope");
                    let peak = r.nodes[at as usize].get("peak");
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
