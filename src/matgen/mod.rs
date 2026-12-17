//! Parametrized test-matrix generators for benchmarking and testing the solver
//! across the axes that matter for a sparse direct solver: **size**, **sparsity
//! structure**, **symmetry**, **conditioning**, and **density**.
//!
//! Design follows the established packages (MatrixDepot.jl, MATLAB `gallery`,
//! LAPACK `xLATMS`): parametrized *generators* for structured coverage plus an
//! optional *downloader* (module `download`, feature `matgen-download`) for
//! real SuiteSparse / Matrix Market matrices. Conditioning is steered
//! **structurally**: diagonal dominance, PDE refinement, near-resonance shift,
//! coefficient jumps.
//!
//! The real-valued structural families are generic over [`Scalar`]; the inherently
//! complex families (Helmholtz, BEM/MoM kernel) produce `Complex<f64>`.

use crate::scalar::Scalar;
use crate::sparse::csc::CscMatrix;
use crate::sparse::general::GeneralCsc;
use crate::sparse::layout::Triplets;

pub(crate) fn build_sym<T: Scalar>(
    n: usize,
    rows: &[usize],
    cols: &[usize],
    vals: &[T],
) -> CscMatrix<T> {
    built(CscMatrix::from_triplets(n, rows, cols, vals))
}

pub(crate) fn build_gen<T: Scalar>(
    n: usize,
    rows: &[usize],
    cols: &[usize],
    vals: &[T],
) -> GeneralCsc<T> {
    built(GeneralCsc::from_triplets(n, rows, cols, vals))
}

pub(crate) fn build_sym_triplets<T: Scalar>(n: usize, t: &Triplets<T>) -> CscMatrix<T> {
    build_sym(n, &t.rows, &t.cols, &t.vals)
}

pub(crate) fn build_gen_triplets<T: Scalar>(n: usize, t: &Triplets<T>) -> GeneralCsc<T> {
    build_gen(n, &t.rows, &t.cols, &t.vals)
}

pub(crate) fn grid_strides(dims: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; dims.len()];
    for d in 1..dims.len() {
        s[d] = s[d - 1] * dims[d - 1];
    }
    s
}

pub(crate) fn assemble_sym<T: Scalar>(
    n: usize,
    diag: &[f64],
    shift: T,
    off: impl IntoIterator<Item = (usize, usize, f64)>,
) -> CscMatrix<T> {
    let off = off.into_iter();
    let mut t = Triplets::with_capacity(n + off.size_hint().0);
    for (i, &d) in diag.iter().enumerate() {
        t.push(i, i, T::from_real(d) + shift);
    }
    for (r, c, w) in off {
        t.push(r, c, T::from_real(w));
    }
    build_sym_triplets(n, &t)
}

pub(crate) fn diag_loaded_triplets<T: Scalar>(
    n: usize,
    alpha: f64,
    symmetric: bool,
    seed: u64,
    mut emit: impl FnMut(&mut Rng, &mut dyn FnMut(usize, usize, f64)),
) -> Triplets<T> {
    let mut rng = Rng::new(seed);
    let mut t = Triplets::default();
    let mut absum = vec![0.0f64; n];
    emit(&mut rng, &mut |r, c, w| {
        t.push(r, c, T::from_real(w));
        let aw = w.abs();
        absum[c] += aw;
        if symmetric {
            absum[r] += aw;
        }
    });
    for (k, &s) in absum.iter().enumerate() {
        t.push(k, k, T::from_real(s + alpha));
    }
    t
}

fn built<M>(m: Result<M, crate::error::RslabError>) -> M {
    match m {
        Ok(m) => m,
        Err(e) => panic!("matgen: internal invariant - invalid triplets: {e}"),
    }
}

pub mod bem;
#[cfg(feature = "matgen-download")]
pub mod download;
pub mod fem;
pub mod random;
pub mod stencil;
pub mod structured;

pub use crate::rng::Rng;

#[cfg(test)]
mod integration {
    //! Every family must produce matrices the solver actually factors and solves -
    //! the whole point. Small instances, exact factorization, true residual.
    use super::*;
    use crate::refine::RefineOperator;
    use crate::test_constants::{solve_backward_error, U32, U64, UC32, UC64};
    use crate::test_residual::backward_error;
    use crate::{Factorization, LdltSymbolic, LuSymbolic, Settings};
    use num_complex::Complex;

    type C = Complex<f64>;

    fn rhs(n: usize) -> Vec<C> {
        (0..n)
            .map(|i| Complex::new((i % 5) as f64 - 2.0, (i % 3) as f64 - 1.0))
            .collect()
    }

    fn resid<A: RefineOperator<C>, F: Factorization<C>>(
        a: &A,
        factor: impl FnOnce(&A, &Settings) -> F,
    ) -> f64 {
        let b = rhs(a.n());
        let x = factor(a, &Settings::default()).solve(&b).unwrap();
        backward_error(a, &x, &b)
    }

    fn ldlt_resid(a: &CscMatrix<C>) -> f64 {
        resid(a, |a, s| {
            LdltSymbolic::analyze(a, s).unwrap().factor(a, s).unwrap()
        })
    }

    fn lu_resid(a: &GeneralCsc<C>) -> f64 {
        resid(a, |a, s| {
            LuSymbolic::analyze(a, s).unwrap().factor(a, s).unwrap()
        })
    }

    #[test]
    fn symmetric_families_factor_and_solve() {
        let cases: Vec<(&str, CscMatrix<C>)> = vec![
            (
                "poisson3d",
                stencil::laplacian(&[8, 8, 8], &stencil::StencilOpts::default()),
            ),
            (
                "helmholtz",
                stencil::helmholtz(
                    &[8, 8, 8],
                    Complex::new(3.0, 0.1),
                    &stencil::StencilOpts::default(),
                ),
            ),
            ("banded", structured::banded(400, 6, 1.0, 1)),
            ("kkt_arrow", structured::arrow(400, 16, 1e-2, 1)),
            ("spectral_ill", random::spectral(200, 1e8, false, 1)),
            ("rand_spd", random::random_spd(500, 12, 1.0, 1)),
        ];
        for (name, a) in cases {
            let r = ldlt_resid(&a);
            assert!(
                r <= solve_backward_error(a.n, UC64),
                "{name}: LDL^T backward error {r:.1e} too large"
            );
        }
    }

    #[test]
    fn unsymmetric_families_factor_and_solve() {
        let bem = bem::kernel(600, &bem::BemOpts::default());
        assert!(
            lu_resid(&bem) <= solve_backward_error(bem.n, UC64),
            "BEM LU backward error too large"
        );
        let r = random::random_unsym::<C>(500, 12, 2.0, 1);
        assert!(
            lu_resid(&r) <= solve_backward_error(r.n, UC64),
            "random unsymmetric LU backward error too large"
        );
    }

    #[test]
    fn solver_is_type_agnostic_all_four_scalars() {
        use crate::Scalar;
        fn sym_ok<T: Scalar>(u: f64) {
            let a = structured::banded::<T>(200, 6, 1.0, 1);
            let b: Vec<T> = (0..a.n)
                .map(|i| T::from_real((i % 7) as f64 - 3.0))
                .collect();
            let f = LdltSymbolic::analyze(&a, &Settings::default())
                .unwrap()
                .factor(&a, &Settings::default())
                .unwrap();
            let x = f.solve(&b).unwrap();
            let omega = backward_error(&a, &x, &b);
            assert!(
                omega <= solve_backward_error(a.n, u),
                "sym {} backward error {:.2e}",
                std::any::type_name::<T>(),
                omega
            );
        }
        fn unsym_ok<T: Scalar>(u: f64) {
            let a = random::random_unsym::<T>(200, 12, 3.0, 1);
            let b: Vec<T> = (0..a.n)
                .map(|i| T::from_real((i % 5) as f64 - 2.0))
                .collect();
            let f = LuSymbolic::analyze(&a, &Settings::default())
                .unwrap()
                .factor(&a, &Settings::default())
                .unwrap();
            let x = f.solve(&b).unwrap();
            let omega = backward_error(&a, &x, &b);
            assert!(
                omega <= solve_backward_error(a.n, u),
                "unsym {} backward error {:.2e}",
                std::any::type_name::<T>(),
                omega
            );
        }
        sym_ok::<f64>(U64);
        sym_ok::<f32>(U32);
        sym_ok::<C>(UC64);
        sym_ok::<Complex<f32>>(UC32);
        unsym_ok::<f64>(U64);
        unsym_ok::<f32>(U32);
        unsym_ok::<C>(UC64);
        unsym_ok::<Complex<f32>>(UC32);

        let a32 = random::random_unsym::<f32>(150, 8, 2.0, 1);
        let e32 = LuSymbolic::analyze(&a32, &Settings::default())
            .unwrap()
            .estimate_memory::<f32>();
        let ac64 = random::random_unsym::<Complex<f64>>(150, 8, 2.0, 1);
        let ec64 = LuSymbolic::analyze(&ac64, &Settings::default())
            .unwrap()
            .estimate_memory::<Complex<f64>>();
        assert_eq!(e32.value_bytes, 4);
        assert_eq!(ec64.value_bytes, 16);
        assert!(
            ec64.transient_peak_bytes > e32.transient_peak_bytes,
            "16B estimate > 4B"
        );
    }

    #[test]
    fn diagnostics_and_estimate_wired_on_both_paths() {
        let a = structured::banded::<C>(500, 8, 1.0, 1);
        let opts = Settings::default();
        let f = crate::test_pool::on(3, || {
            let sym = LdltSymbolic::analyze(&a, &Settings::default()).unwrap();
            sym.factor(&a, &opts).unwrap()
        });
        let d = f.diagnostics();
        assert_eq!(d.threads, 3, "the lent pool's threads recorded");
        assert!(d.factor_bytes > 0, "factor bytes");
        assert!(d.factor_nnz > 0);
        let est = d.estimate.expect("a-priori estimate attached");
        assert_eq!(est.value_bytes, 16);
        assert!(
            est.transient_peak_bytes > est.factor_bytes,
            "transient > factor alone"
        );

        let g = bem::kernel(600, &bem::BemOpts::default());
        let o2 = Settings::default();
        let lf = LuSymbolic::analyze(&g, &Settings::default())
            .unwrap()
            .factor(&g, &o2)
            .unwrap();
        let ld = lf.diagnostics();
        assert!(ld.threads >= 1);
        assert!(ld.estimate.is_some());
        assert_eq!(ld.estimate.unwrap().value_bytes, 16);
    }
}
