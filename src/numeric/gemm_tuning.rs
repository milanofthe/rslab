//! The kernel knobs as the kernels take them.

use crate::constants::{WIDE_PANEL_MIN_NCOL, WIDE_PANEL_NB};
use crate::numeric::settings::Kernels;

pub(crate) fn panel_width(base: usize, ncol: usize) -> usize {
    if ncol >= WIDE_PANEL_MIN_NCOL {
        base.max(WIDE_PANEL_NB)
    } else {
        base
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct KernelTuning<'a> {
    pub k: Kernels,
    pub pivot_threshold: f64,
    pub interrupt: Option<&'a std::sync::atomic::AtomicBool>,
    /// The workers of the pool the factorization runs on (the whole pool,
    /// never a share of it): what the update of a large node is cut for
    /// ([`unit_share`](crate::numeric::supernodal::unit_share)).
    pub workers: usize,
}

impl KernelTuning<'_> {
    #[inline]
    pub fn interrupted(&self) -> Result<(), crate::error::RslabError> {
        match self.interrupt {
            Some(flag) if flag.load(std::sync::atomic::Ordering::Relaxed) => {
                Err(crate::error::RslabError::Interrupted)
            }
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::test_constants::{solve_backward_error, UC64};
    use crate::test_residual::backward_error;
    use crate::{CscMatrix, Kernels, LdltSolver, Settings};
    use num_complex::Complex;

    fn helmholtz(m: usize) -> (CscMatrix<Complex<f64>>, Vec<Complex<f64>>) {
        let c = |re, im| Complex::new(re, im);
        let n = m * m;
        let idx = |r: usize, cc: usize| r * m + cc;
        let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
        for r in 0..m {
            for cc in 0..m {
                let p = idx(r, cc);
                rows.push(p);
                cols.push(p);
                vals.push(c(4.0, 0.5));
                for (dr, dc) in [(1usize, 0usize), (0, 1)] {
                    if r + dr < m && cc + dc < m {
                        let q = idx(r + dr, cc + dc);
                        let (hi, lo) = if q >= p { (q, p) } else { (p, q) };
                        rows.push(hi);
                        cols.push(lo);
                        vals.push(c(-1.0, 0.1));
                    }
                }
            }
        }
        let a = CscMatrix::<Complex<f64>>::from_triplets(n, &rows, &cols, &vals).unwrap();
        let b: Vec<Complex<f64>> = (0..n).map(|i| c(i as f64 - 50.0, 1.0)).collect();
        (a, b)
    }

    #[test]
    fn scalar_serial_and_gemm_parallel_kernels_solve_alike() {
        let (a, b) = helmholtz(10);
        let solve = |s: &Settings| LdltSolver::factor(&a, s).unwrap().solve(&b).unwrap();

        let x_def = solve(&Settings::default());
        let x_scalar = solve(&Settings::default().tuned(|t| {
            t.kernels = Kernels {
                scalar_gate: usize::MAX,
                par_gemm: usize::MAX,
                par_cdiv: usize::MAX,
                ..Default::default()
            }
        }));
        let pool = std::sync::Arc::new(crate::parallel::FreeTestPool::new(4));
        let x_par = rspool::install(pool.clone() as std::sync::Arc<dyn rspool::Pool>, || {
            solve(&Settings::default().tuned(|t| {
                t.kernels = Kernels {
                    scalar_gate: 0,
                    par_gemm: 0,
                    par_cdiv: 0,
                    fork_min_flops: 0,
                    ..Default::default()
                }
            }))
        });
        assert!(
            pool.widest() > 1,
            "the parallel path ran on {} threads",
            pool.widest()
        );
        let bound = solve_backward_error(a.n, UC64);
        for (name, x) in [
            ("default", &x_def),
            ("scalar", &x_scalar),
            ("parallel", &x_par),
        ] {
            let omega = backward_error(&a, x, &b);
            assert!(omega <= bound, "{name} path: backward error {omega:e}");
        }
    }

    #[test]
    fn every_panel_width_gives_a_backward_stable_solve() {
        let (a, b) = helmholtz(9);
        for nb in [8usize, 12, 16, 64] {
            let mut s = Settings::default();
            s.tuning.kernels.panel_nb = nb;
            let x = LdltSolver::factor(&a, &s).unwrap().solve(&b).unwrap();
            let omega = backward_error(&a, &x, &b);
            assert!(
                omega <= solve_backward_error(a.n, UC64),
                "NB={nb} backward error {omega:.2e}"
            );
        }
    }
}
