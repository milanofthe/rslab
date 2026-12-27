use super::*;
use crate::error::RslabError;
use crate::numeric::ldlt::LdltSolver;
use crate::numeric::lu::LuSolver;
use crate::numeric::settings::Settings;
use crate::scalar::Scalar;
use crate::sparse::csc::CscMatrix;
use crate::sparse::general::GeneralCsc;
use crate::test_constants::{
    estimate_growth, gamma, gram_schmidt, recomputed_residual, varah_condition, U64,
};
use crate::test_grid::{grid2d_general, grid2d_lower, tridiag_general};
use num_complex::Complex;
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

type C = Complex<f64>;

fn c(re: f64, im: f64) -> C {
    Complex::new(re, im)
}

fn grid(m: usize, diag: C, off: C) -> CscMatrix<C> {
    grid2d_lower(m, diag, off)
}

fn unsym_grid(m: usize) -> GeneralCsc<C> {
    grid2d_general(
        m,
        c(8.0, 1.0),
        c(-1.0, 0.2),
        c(-2.0, 0.1),
        c(-1.5, 0.3),
        c(-0.5, 0.4),
    )
}

fn diag_op(eigs: &[C]) -> GeneralCsc<C> {
    let idx: Vec<usize> = (0..eigs.len()).collect();
    GeneralCsc::<C>::from_triplets(eigs.len(), &idx, &idx, eigs).unwrap()
}

fn diagonal_part(a: &GeneralCsc<C>) -> GeneralCsc<C> {
    let (mut idx, mut vals) = (Vec::new(), Vec::new());
    for j in 0..a.n {
        for k in a.col_ptr[j]..a.col_ptr[j + 1] {
            if a.row_idx[k] == j {
                idx.push(j);
                vals.push(a.values[k]);
            }
        }
    }
    GeneralCsc::from_triplets(a.n, &idx, &idx, &vals).unwrap()
}

fn two(v: impl Iterator<Item = f64>) -> f64 {
    v.map(|t| t * t).sum::<f64>().sqrt()
}

pub(super) fn residual_norms<T: Scalar, A: crate::refine::RefineOperator<T> + ?Sized>(
    a: &A,
    x: &[T],
    b: &[T],
) -> (f64, f64, f64) {
    let n = b.len();
    let mut ax = vec![T::zero(); n];
    a.apply(x, &mut ax);
    let mut abs_ax = vec![0.0; n];
    a.apply_abs(x, &mut abs_ax);
    let r = two((0..n).map(|i| (b[i] - ax[i]).magnitude()));
    let abs_norm = two((0..n).map(|i| b[i].magnitude() + abs_ax[i]));
    let b_norm = two(b.iter().map(|v| v.magnitude()));
    (r, abs_norm, b_norm)
}

fn residual_bound<T: Scalar, A: crate::refine::RefineOperator<T> + ?Sized>(
    a: &A,
    x: &[T],
    b: &[T],
    tol: f64,
) -> (f64, f64) {
    let (r, abs_norm, b_norm) = residual_norms(a, x, b);
    let n = b.len();
    (r, recomputed_residual(tol, b_norm, abs_norm, n, n, U64))
}

fn assert_residual<T: Scalar, A: crate::refine::RefineOperator<T> + ?Sized>(
    a: &A,
    x: &[T],
    b: &[T],
    tol: f64,
    what: &str,
) {
    let (r, bound) = residual_bound(a, x, b, tol);
    assert!(r <= bound, "{what}: residual {r:e} > {bound:e}");
}

fn inverse_norm(a: &GeneralCsc<C>) -> f64 {
    let inf = |m: &GeneralCsc<C>| {
        let entries = (0..m.n).flat_map(|j| {
            (m.col_ptr[j]..m.col_ptr[j + 1]).map(move |k| (m.row_idx[k], j, m.values[k].norm()))
        });
        let mut rows = vec![0.0; m.n];
        crate::refine::RefineOperator::apply_abs(m, &vec![c(1.0, 0.0); m.n], &mut rows);
        varah_condition(m.n, entries) / rows.into_iter().fold(0.0, f64::max)
    };
    (inf(a) * inf(&a.transpose())).sqrt()
}

fn assert_close_to_solution(a: &GeneralCsc<C>, x: &[C], y: &[C], b: &[C], tol: f64, what: &str) {
    let diff = x
        .iter()
        .zip(y)
        .map(|(p, q)| (p - q).norm())
        .fold(0.0, f64::max);
    let gap = residual_bound(a, x, b, tol).1 + residual_bound(a, y, b, tol).1;
    assert!(diff <= inverse_norm(a) * gap, "{what}: diff {diff:e}");
}

fn assert_block_matches_scalar<M: Preconditioner<C> + ?Sized>(
    a: &GeneralCsc<C>,
    bblk: &[C],
    s: usize,
    xblk: &[C],
    pc: &M,
    settings: &KrylovSettings,
) {
    let n = a.n;
    for k in 0..s {
        let col = k * n..(k + 1) * n;
        let single = gmres(a, &bblk[col.clone()], pc, settings, None).unwrap();
        assert_close_to_solution(
            a,
            &xblk[col.clone()],
            &single.x,
            &bblk[col],
            settings.tol,
            &format!("column {k}"),
        );
    }
}

fn sample_rhs(n: usize) -> Vec<C> {
    (0..n).map(|i| c((i % 5) as f64 - 2.0, 1.0)).collect()
}

fn ladder_rhs(n: usize, s: usize) -> Vec<C> {
    let mut b = vec![C::default(); n * s];
    for k in 0..s {
        for i in 0..n {
            b[k * n + i] = c(((i + k) % 7) as f64 - 3.0, ((i + 2 * k) % 5) as f64 - 2.0);
        }
    }
    b
}

fn krylov_settings(tol: f64, max_iter: usize, restart: usize) -> KrylovSettings {
    KrylovSettings::default()
        .with_tol(tol)
        .with_max_iter(max_iter)
        .with_restart(restart)
}

fn row_length<T: Scalar>(a: &CscMatrix<T>) -> usize {
    let mut len = vec![0usize; a.n];
    for j in 0..a.n {
        for &i in &a.row_idx[a.col_ptr[j]..a.col_ptr[j + 1]] {
            len[i] += 1;
            if i != j {
                len[j] += 1;
            }
        }
    }
    len.into_iter().max().unwrap_or(0)
}

fn assert_true_residual(a: &CscMatrix<C>, b: &[C], res: &KrylovResult<C>, tol: f64, what: &str) {
    let (r, abs_norm, b_norm) = residual_norms(a, &res.x, b);
    let reported = res.final_res * b_norm;
    let rounding =
        recomputed_residual(res.final_res, b_norm, abs_norm, b.len(), row_length(a), U64)
            - reported;
    assert!(
        (r - reported).abs() <= rounding,
        "{what}: final_res {:e}, recomputed {:e}",
        res.final_res,
        r / b_norm
    );
    assert_eq!(res.converged, res.final_res <= tol, "{what}");
}

fn near_singular_grid(m: usize, gap: f64) -> CscMatrix<C> {
    let h = std::f64::consts::PI / (m as f64 + 1.0);
    let mode = 2.0 * (2.0 * h).cos() + 2.0 * (3.0 * h).cos();
    grid(m, c(gap - mode, 1e-6), c(1.0, 0.0))
}

pub(super) type DynPreconditioner = dyn Preconditioner<C>;
pub(super) type Recurrence = fn(
    &CscMatrix<C>,
    &[C],
    &DynPreconditioner,
    &KrylovSettings,
    Option<&[C]>,
) -> Result<KrylovResult<C>, RslabError>;
pub(super) const RECURRENCES: [(&str, Recurrence); 2] = [("COCG", cocg), ("COCR", cocr)];

struct CountingPc<'a, M: ?Sized> {
    inner: &'a M,
    applies: AtomicUsize,
}
impl<T: Scalar, M: Preconditioner<T> + ?Sized> Preconditioner<T> for CountingPc<'_, M> {
    fn apply(&self, r: &[T], z: &mut [T]) -> Result<(), RslabError> {
        self.applies.fetch_add(1, Ordering::Relaxed);
        self.inner.apply(r, z)
    }
}

struct WidthCountingOp<'a> {
    inner: &'a GeneralCsc<C>,
    widths: Mutex<Vec<usize>>,
}
impl LinearOperator<C> for WidthCountingOp<'_> {
    fn n(&self) -> usize {
        self.inner.n()
    }
    fn apply(&self, x: &[C], y: &mut [C]) {
        self.widths.lock().unwrap().push(1);
        self.inner.apply(x, y);
    }
    fn apply_block(&self, x: &[C], y: &mut [C], s: usize) {
        self.widths.lock().unwrap().push(s);
        self.inner.apply_block(x, y, s);
    }
}

struct ApplyLog<'a, X: ?Sized> {
    inner: &'a X,
    log: &'a RefCell<Vec<u8>>,
}
impl<T: Scalar, X: LinearOperator<T> + ?Sized> LinearOperator<T> for ApplyLog<'_, X> {
    fn n(&self) -> usize {
        self.inner.n()
    }
    fn apply(&self, x: &[T], y: &mut [T]) {
        self.log.borrow_mut().push(b'A');
        self.inner.apply(x, y)
    }
}
impl<T: Scalar, X: Preconditioner<T> + ?Sized> Preconditioner<T> for ApplyLog<'_, X> {
    fn apply(&self, r: &[T], z: &mut [T]) -> Result<(), RslabError> {
        self.log.borrow_mut().push(b'M');
        self.inner.apply(r, z)
    }
}

#[derive(Default)]
struct Widest(AtomicUsize);
impl Preconditioner<C> for Widest {
    fn apply(&self, r: &[C], z: &mut [C]) -> Result<(), RslabError> {
        self.apply_block(r, z, 1, r.len())
    }
    fn apply_block(&self, r: &[C], z: &mut [C], s: usize, n: usize) -> Result<(), RslabError> {
        self.0.fetch_max(s, Ordering::Relaxed);
        z[..n * s].copy_from_slice(&r[..n * s]);
        Ok(())
    }
}

fn stagnation_spectrum(n: usize, n_small: usize) -> Vec<C> {
    (0..n)
        .map(|i| {
            if i < n_small {
                c(0.01 + 0.004 * i as f64, 0.002 * i as f64)
            } else {
                let t = (i - n_small) as f64 / (n - n_small) as f64;
                c(1.0 + 10.0 * t, 0.3 * (i as f64).sin())
            }
        })
        .collect()
}

#[test]
fn cocg_and_cocr_solve_pre_unpre_and_indefinite() {
    let a = grid(10, c(4.0, 0.5), c(-1.0, 0.1));
    let b = sample_rhs(a.n);
    let settings = KrylovSettings::default()
        .with_tol(1e-10)
        .with_max_iter(3000);
    let m = LdltSolver::factor(&a, &Settings::default()).unwrap();
    for (name, solve) in RECURRENCES {
        let un = solve(&a, &b, &NoPreconditioner, &settings, None).unwrap();
        assert!(un.converged && un.stop == StopReason::Converged, "{name}");
        assert_residual(&a, &un.x, &b, settings.tol, name);

        let pre = solve(&a, &b, &m, &settings, None).unwrap();
        assert!(
            pre.converged && pre.iters <= 3 && pre.iters * 5 < un.iters,
            "{name}"
        );
        assert_residual(&a, &pre.x, &b, settings.tol, &format!("{name} pre"));
    }

    let capped = cocg(
        &a,
        &b,
        &NoPreconditioner,
        &KrylovSettings::default().with_tol(1e-14).with_max_iter(1),
        None,
    )
    .unwrap();
    assert!(!capped.converged && capped.stop == StopReason::MaxIter);

    let helm = grid(10, c(-1.0, 0.3), c(1.0, 0.05));
    let bh: Vec<C> = (0..helm.n).map(|i| c(1.0, (i % 3) as f64 - 1.0)).collect();
    let mh = LdltSolver::factor(&helm, &Settings::preconditioner(1e-10)).unwrap();
    let hs = KrylovSettings::default().with_tol(1e-9).with_max_iter(500);
    let pre = cocr(&helm, &bh, &mh, &hs, None).unwrap();
    assert!(pre.converged, "indefinite COCR res={}", pre.final_res);
    assert_residual(&helm, &pre.x, &bh, hs.tol, "indefinite COCR");
}

#[test]
fn cocg_cocr_report_the_true_residual() {
    let m = 16;
    let a = near_singular_grid(m, 1e-3);
    let b: Vec<C> = (0..a.n)
        .map(|i| c(((i * 7) % 11) as f64 - 5.0, 1.0))
        .collect();
    let tol = 1e-13;
    let settings = KrylovSettings::default().with_tol(tol).with_max_iter(2000);
    let shifted = LdltSolver::factor(&near_singular_grid(m, 2e-2), &Settings::default()).unwrap();
    let preconditioners: [(&str, &DynPreconditioner); 2] = [
        ("unpreconditioned", &NoPreconditioner),
        ("shifted factor", &shifted),
    ];
    for (method, solve) in RECURRENCES {
        for (pc, precond) in preconditioners {
            let cold = solve(&a, &b, precond, &settings, None).unwrap();
            assert_true_residual(&a, &b, &cold, tol, &format!("{method}, {pc}"));
            let x0: Vec<C> = cold.x.iter().map(|v| v * 1.001).collect();
            let warm = solve(&a, &b, precond, &settings, Some(&x0)).unwrap();
            assert_true_residual(&a, &b, &warm, tol, &format!("{method}, {pc}, x0"));
        }
    }
}

#[test]
fn gmres_unsymmetric_preconditioned_singular_and_happy_breakdown() {
    let a = unsym_grid(8);
    let b = sample_rhs(a.n);
    let un = gmres(
        &a,
        &b,
        &NoPreconditioner,
        &krylov_settings(1e-10, 2000, 40),
        None,
    )
    .unwrap();
    assert!(un.converged, "GMRES res={}", un.final_res);

    let lu = LuSolver::factor(&a, &Settings::default()).unwrap();
    let settings = krylov_settings(1e-10, 200, 40);
    let pre = gmres(&a, &b, &lu, &settings, None).unwrap();
    assert!(pre.converged && pre.iters <= 3, "iters {}", pre.iters);
    assert_residual(&a, &pre.x, &b, settings.tol, "preconditioned GMRES");

    let sing = GeneralCsc::<C>::from_triplets(3, &[0, 1], &[0, 1], &[c(1.0, 0.0); 2]).unwrap();
    let bs = vec![c(1.0, 0.0); 3];
    let res = gmres(
        &sing,
        &bs,
        &NoPreconditioner,
        &krylov_settings(1e-12, 50, 10),
        None,
    )
    .unwrap();
    assert!(
        res.x.iter().all(|z| z.re.is_finite() && z.im.is_finite()) && res.final_res.is_finite()
    );
    assert!(!res.converged);
    let floor = bs[2].norm() / two(bs.iter().map(|v| v.norm()));
    assert!(res.final_res >= floor * (1.0 - gamma(2 * bs.len() + 8, U64)) && res.final_res <= 1.0);

    let diag = diag_op(
        &(0..12)
            .map(|i| c(2.0 + i as f64, 0.5 - 0.05 * i as f64))
            .collect::<Vec<_>>(),
    );
    let mut be = vec![C::default(); 12];
    be[0] = c(1.0, 0.0);
    let es = krylov_settings(1e-12, 50, 30);
    let re = gmres(&diag, &be, &NoPreconditioner, &es, None).unwrap();
    assert!(re.converged && re.iters == 1);
    assert_residual(&diag, &re.x, &be, es.tol, "happy breakdown");
}

#[test]
fn fgmres_saves_one_precond_apply_per_restart_cycle() {
    let a = unsym_grid(10);
    let b = sample_rhs(a.n);
    let lu = LuSolver::factor(&diagonal_part(&a), &Settings::default()).unwrap();
    let restart = 5;
    let counting = CountingPc {
        inner: &lu,
        applies: AtomicUsize::new(0),
    };
    let res = gmres(
        &a,
        &b,
        &counting,
        &krylov_settings(1e-10, 2000, restart),
        None,
    )
    .unwrap();
    assert!(res.converged && res.iters > restart);
    assert_eq!(counting.applies.load(Ordering::Relaxed), res.iters);
}

#[test]
fn gmres_warm_start_cuts_total_iterations_on_related_sequence() {
    let a = unsym_grid(12);
    let n = a.n;
    let b0 = sample_rhs(n);
    let b1: Vec<C> = (0..n)
        .map(|i| c(((i * 3) % 7) as f64 - 3.0, (i % 3) as f64 - 1.0))
        .collect();
    let settings = krylov_settings(1e-8, 4000, 60);
    let bk = |k: usize| -> Vec<C> {
        let th = 5e-5 * k as f64;
        (0..n)
            .map(|i| b0[i] * th.cos() + b1[i] * th.sin())
            .collect()
    };

    let mut cold_total = 0;
    let mut warm_total = 0;
    let mut prev: Option<Vec<C>> = None;
    for k in 0..10 {
        let b = bk(k);
        let rc = gmres(&a, &b, &NoPreconditioner, &settings, None).unwrap();
        let rw = gmres(&a, &b, &NoPreconditioner, &settings, prev.as_deref()).unwrap();
        assert!(rc.converged && rw.converged);
        cold_total += rc.iters;
        warm_total += rw.iters;
        prev = Some(rw.x);
    }
    assert!(
        (warm_total as f64) < 0.7 * (cold_total as f64),
        "cold={cold_total}, warm={warm_total}"
    );
}

#[test]
fn gmres_nonnormal_and_illconditioned_arnoldi() {
    let a = tridiag_general(120, c(2.0, 0.02), c(-1.9, 0.0), c(-0.1, 0.0));
    let b: Vec<C> = (0..a.n).map(|i| c((i % 5) as f64 - 2.0, 0.5)).collect();
    let restart = 20;
    let s1 = krylov_settings(1e-8, 8000, restart);
    let r1 = gmres(&a, &b, &NoPreconditioner, &s1, None).unwrap();
    assert!(r1.converged && r1.iters > restart);
    assert_residual(&a, &r1.x, &b, s1.tol, "nonnormal GMRES");

    let n = 32;
    let jb = tridiag_general(n, c(2.0, 0.0), c(0.0, 0.0), c(3.0, 0.0));
    let bj = vec![c(1.0, 0.2); n];
    let s2 = krylov_settings(1e-10, 4000, n);
    let r2 = gmres(&jb, &bj, &NoPreconditioner, &s2, None).unwrap();
    assert!(r2.converged);
    assert_residual(&jb, &r2.x, &bj, s2.tol, "illconditioned Arnoldi");
}

#[test]
fn low_precision_preconditioners_keep_f64_accuracy() {
    let u = grid2d_general(
        10,
        c(20.0, 2.0),
        c(-1.0, 0.2),
        c(-2.0, 0.1),
        c(-1.5, 0.3),
        c(-0.5, 0.4),
    );
    let bu: Vec<C> = (0..u.n).map(|i| c((i % 7) as f64 - 3.0, 0.5)).collect();
    let lu_pc = LowPrecisionLu::factor(&u, &Settings::default()).unwrap();
    assert!(lu_pc.factor_nnz() > 0);
    let su = krylov_settings(1e-6, 200, 50);
    let ru = gmres(&u, &bu, &lu_pc, &su, None).unwrap();
    assert!(ru.converged && ru.iters <= 6);
    assert_residual(&u, &ru.x, &bu, su.tol, "f32 LU preconditioner");

    let sym = grid(14, c(4.0, 1.0), c(-1.0, 0.2));
    let bs: Vec<C> = (0..sym.n).map(|i| c((i % 7) as f64 - 3.0, 0.5)).collect();
    let ldlt_pc = LowPrecisionPreconditioner::factor(&sym, &Settings::default()).unwrap();
    assert!(ldlt_pc.factor_nnz() > 0);
    let ss = KrylovSettings::default().with_tol(1e-10).with_max_iter(500);
    let rs = cocg(&sym, &bs, &ldlt_pc, &ss, None).unwrap();
    assert!(rs.converged && rs.iters <= 12);
    assert_residual(&sym, &rs.x, &bs, ss.tol, "f32 LDLT preconditioner");
}

#[test]
fn gmres_block_single_and_multi_rhs_match_scalar() {
    let a = unsym_grid(10);
    let n = a.n;
    let lu = LuSolver::factor(&a, &Settings::default()).unwrap();
    let settings = krylov_settings(1e-10, 200, 40);

    let b1 = sample_rhs(n);
    let single = gmres(&a, &b1, &lu, &settings, None).unwrap();
    let blk1 = gmres_block(&a, &b1, 1, &lu, &settings, None, None).unwrap();
    assert!(blk1.converged && (blk1.iters as i64 - single.iters as i64).abs() <= 1);
    assert_close_to_solution(&a, &blk1.x, &single.x, &b1, settings.tol, "block(s=1)");

    let s = 5;
    let bblk = ladder_rhs(n, s);
    let res = gmres_block(&a, &bblk, s, &lu, &settings, None, None).unwrap();
    assert!(res.converged);
    for k in 0..s {
        let col = k * n..(k + 1) * n;
        assert_residual(
            &a,
            &res.x[col.clone()],
            &bblk[col],
            settings.tol,
            &format!("col {k}"),
        );
    }
    assert_block_matches_scalar(&a, &bblk, s, &res.x, &lu, &settings);
}

#[test]
fn gmres_block_within_cycle_deflation_shrinks_applies() {
    let (n, s) = (8, 4);
    let a = diag_op(
        &(0..n)
            .map(|i| c(2.0 + i as f64, 0.3 + 0.05 * i as f64))
            .collect::<Vec<_>>(),
    );
    let pmat = diag_op(&(0..n).map(|i| c(1.0 + i as f64, 0.1)).collect::<Vec<_>>());
    let lu = LuSolver::factor(&pmat, &Settings::default()).unwrap();
    let mut bblk = vec![C::default(); n * s];
    for k in 0..s {
        for i in 0..=k {
            bblk[k * n + i] = c(1.0, 0.0);
        }
    }
    let pcs: [(&str, &DynPreconditioner, f64); 2] = [
        ("unpreconditioned", &NoPreconditioner, 1e-12),
        ("nearby factor", &lu, 1e-10),
    ];
    for (name, pc, tol) in pcs {
        let op = WidthCountingOp {
            inner: &a,
            widths: Mutex::new(Vec::new()),
        };
        let settings = krylov_settings(tol, 200, 40);
        let res = gmres_block(&op, &bblk, s, pc, &settings, None, None).unwrap();
        assert!(res.converged, "{name}");
        assert_block_matches_scalar(&a, &bblk, s, &res.x, pc, &settings);

        let widths = op.widths.into_inner().unwrap();
        assert_eq!(*widths.iter().max().unwrap(), s, "{name}: open full width");
        assert!(
            *widths.iter().min().unwrap() < s && widths.contains(&1),
            "{name}: {widths:?}"
        );
        assert!(widths.iter().sum::<usize>() < s * widths.len(), "{name}");
    }
}

#[test]
fn gmres_block_dcgs2_bit_identical_across_thread_counts() {
    let a = unsym_grid(60);
    let s = 5;
    let bblk = ladder_rhs(a.n, s);
    let solve = || {
        gmres_block(
            &a,
            &bblk,
            s,
            &NoPreconditioner,
            &krylov_settings(1e-10, 300, 60),
            None,
            None,
        )
        .unwrap()
    };
    let x1 = crate::test_pool::on(1, solve);
    let x8 = crate::test_pool::on(8, solve);
    assert!(x1.converged && x8.converged && x1.iters == x8.iters && x1.x == x8.x);
}

#[test]
fn gmres_recycled_matches_plain_and_reduces_restarts() {
    let a = unsym_grid(12);
    let b = sample_rhs(a.n);
    let lu = LuSolver::factor(&diagonal_part(&a), &Settings::default()).unwrap();
    let settings = krylov_settings(1e-10, 4000, 12);
    let plain = gmres(&a, &b, &lu, &settings, None).unwrap();
    let mut rec = Recycle::new(8);
    let recd = gmres_recycled(&a, &b, &lu, &settings, None, &mut rec).unwrap();
    assert!(plain.converged && recd.converged && rec.active() > 0);
    assert_close_to_solution(&a, &plain.x, &recd.x, &b, settings.tol, "recycled vs plain");

    let diag = diag_op(&stagnation_spectrum(40, 4));
    let bd: Vec<C> = (0..diag.n)
        .map(|i| c(1.0, 0.2 * (i as f64).cos()))
        .collect();
    let ds = krylov_settings(1e-9, 5000, 10);
    let dp = gmres(&diag, &bd, &NoPreconditioner, &ds, None).unwrap();
    let mut drec = Recycle::new(6);
    let dr = gmres_recycled(&diag, &bd, &NoPreconditioner, &ds, None, &mut drec).unwrap();
    assert!(dp.converged && dr.converged);
    assert_close_to_solution(&diag, &dp.x, &dr.x, &bd, ds.tol, "stagnation recycled");
    assert!(
        (dr.iters as f64) < 0.75 * (dp.iters as f64),
        "plain={}, rec={}",
        dp.iters,
        dr.iters
    );

    let ar = grid2d_general(8, 4.0f64, -1.0, -1.8, -0.7, -1.3);
    let br: Vec<f64> = (0..ar.n).map(|i| (i % 7) as f64 - 3.0).collect();
    let mut rrec = Recycle::<f64>::new(6);
    let rs = krylov_settings(1e-9, 5000, 12);
    let rr = gmres_recycled(&ar, &br, &NoPreconditioner, &rs, None, &mut rrec).unwrap();
    assert!(rr.converged);
    assert_residual(&ar, &rr.x, &br, rs.tol, "real recycled");
}

#[test]
fn gmres_recycled_later_solve_needs_fewer_applies_than_cold() {
    let base = stagnation_spectrum(48, 5);
    let n = base.len();
    let b0: Vec<C> = (0..n).map(|i| c(1.0, 0.15 * (i as f64).cos())).collect();
    let b1: Vec<C> = (0..n).map(|i| c(0.4 * (i as f64).sin(), 1.0)).collect();
    let steps = 8;
    let settings = krylov_settings(1e-9, 6000, 12);
    let ak = |kk: usize| {
        let eps = 2e-3 * kk as f64;
        diag_op(
            &base
                .iter()
                .enumerate()
                .map(|(i, &e)| e + c(eps * (1.0 + 0.05 * i as f64), 0.0))
                .collect::<Vec<_>>(),
        )
    };
    let bk = |kk: usize| -> Vec<C> {
        let th = 0.02 * kk as f64;
        (0..n)
            .map(|i| b0[i] * th.cos() + b1[i] * th.sin())
            .collect()
    };
    let pc = CountingPc {
        inner: &NoPreconditioner,
        applies: AtomicUsize::new(0),
    };
    let mut rec = Recycle::new(8);
    let mut prev: Option<Vec<C>> = None;
    let mut last = 0;
    for kk in 0..steps {
        let (a, b) = (ak(kk), bk(kk));
        let r = gmres_recycled(&a, &b, &pc, &settings, prev.as_deref(), &mut rec).unwrap();
        assert!(r.converged && rec.active() > 0);
        assert_residual(&a, &r.x, &b, settings.tol, &format!("recycled {kk}"));
        last = pc.applies.swap(0, Ordering::Relaxed);
        assert_eq!(last, r.iters);
        prev = Some(r.x);
    }
    let (a, b) = (ak(steps - 1), bk(steps - 1));
    let cold = gmres(&a, &b, &pc, &settings, None).unwrap();
    assert!(cold.converged && last < pc.applies.swap(0, Ordering::Relaxed));
}

fn arnoldi_cycle_orthogonal_to_c(
    a: &GeneralCsc<C>,
    m: &dyn Preconditioner<C>,
    cmat: &[C],
    ncur: usize,
    r: &[C],
    steps: usize,
) -> (Vec<C>, Vec<C>, Vec<C>, Vec<C>) {
    use super::util::{axpy, dotc, norm2};
    let n = r.len();
    let mut vb = vec![C::default(); n * (steps + 1)];
    let mut zb = vec![C::default(); n * steps];
    let mut hbar = vec![C::default(); (steps + 1) * steps];
    let mut bmat = vec![C::default(); ncur.max(1) * steps];
    let nr = norm2(r);
    for (v, &ri) in vb.iter_mut().zip(r) {
        *v = ri / nr;
    }
    for j in 0..steps {
        m.apply(&vb[j * n..(j + 1) * n], &mut zb[j * n..(j + 1) * n])
            .unwrap();
        let mut w = vec![C::default(); n];
        a.apply(&zb[j * n..(j + 1) * n], &mut w);
        for _ in 0..2 {
            for i in 0..ncur {
                let s = dotc(&cmat[i * n..(i + 1) * n], &w);
                bmat[i * steps + j] += s;
                axpy(&cmat[i * n..(i + 1) * n], -s, &mut w);
            }
            for i in 0..=j {
                let s = dotc(&vb[i * n..(i + 1) * n], &w);
                hbar[i * steps + j] += s;
                axpy(&vb[i * n..(i + 1) * n], -s, &mut w);
            }
        }
        let h = norm2(&w);
        hbar[(j + 1) * steps + j] = c(h, 0.0);
        for (v, &wi) in vb[(j + 1) * n..(j + 2) * n].iter_mut().zip(&w) {
            *v = wi / h;
        }
    }
    (vb, zb, hbar, bmat)
}

struct DiagonalPerApply(std::cell::Cell<usize>);
impl Preconditioner<C> for DiagonalPerApply {
    fn apply(&self, r: &[C], z: &mut [C]) -> Result<(), RslabError> {
        let t = self.0.get();
        self.0.set(t + 1);
        for (i, (zi, &ri)) in z.iter_mut().zip(r).enumerate() {
            *zi = ri * (1.0 + 0.5 * ((i + 7 * t) as f64).sin());
        }
        Ok(())
    }
}

#[test]
fn recycle_update_keeps_c_equal_to_a_p_and_orthonormal() {
    use super::recycle::{rebuild, update_recycle, CycleSubspace};
    let a = unsym_grid(12);
    let n = a.n;
    let (k, steps, cycles) = (6, 10, 40);
    let lu = LuSolver::factor(&diagonal_part(&a), &Settings::default()).unwrap();
    let varying = DiagonalPerApply(std::cell::Cell::new(0));
    let frob = |v: &[C]| two(v.iter().map(|z| z.norm()));
    let a_frob = frob(&a.values);
    for (fixed, m) in [(true, &lu as &DynPreconditioner), (false, &varying)] {
        let mut u = crate::rng::complex(n * k, 3);
        let (mut p, mut cmat, mut kc) = rebuild(&a, m, &mut u, n, k).unwrap();
        for cycle in 0..cycles {
            let mut r = crate::rng::complex(n, 100 + cycle as u64);
            for i in 0..kc {
                let s = super::util::dotc(&cmat[i * n..(i + 1) * n], &r);
                super::util::axpy(&cmat[i * n..(i + 1) * n], -s, &mut r);
            }
            let (vb, zb, hbar, bmat) = arnoldi_cycle_orthogonal_to_c(&a, m, &cmat, kc, &r, steps);
            (u, p, cmat) = update_recycle(&CycleSubspace {
                u: &u,
                pmat: &p,
                cmat: &cmat,
                vb: &vb,
                zb: &zb,
                hbar: &hbar,
                bmat: &bmat,
                n,
                ncur: kc,
                jdim: steps,
                p_arn: steps,
                k,
            })
            .expect("the cycle gives a recycle space");
            kc = u.len() / n;
            let bound = (cycle + 1) as f64 * gram_schmidt(kc + steps + 1, n, U64);
            let mut ap = vec![C::default(); n * kc];
            a.apply_block(&p, &mut ap, kc);
            let rel = frob(&ap.iter().zip(&cmat).map(|(x, y)| x - y).collect::<Vec<_>>())
                / (a_frob * frob(&p));
            assert!(rel <= bound, "cycle {cycle}: ||A P - C|| = {rel:.3e}");
            let mut orth = 0.0f64;
            for i in 0..kc {
                for j in 0..kc {
                    let g = super::util::dotc(&cmat[i * n..(i + 1) * n], &cmat[j * n..(j + 1) * n]);
                    orth += if i == j { g - 1.0 } else { g }.norm_sqr();
                }
            }
            assert!(
                orth.sqrt() <= bound,
                "cycle {cycle}: ||C^H C - I|| = {:.3e}",
                orth.sqrt()
            );
            if fixed {
                let mut mu = vec![C::default(); n * kc];
                lu.apply_block(&u, &mut mu, kc, n).unwrap();
                let mut amu = vec![C::default(); n * kc];
                a.apply_block(&mu, &mut amu, kc);
                let rel = frob(
                    &amu.iter()
                        .zip(&cmat)
                        .map(|(x, y)| x - y)
                        .collect::<Vec<_>>(),
                ) / (a_frob * frob(&mu));
                assert!(rel <= bound, "cycle {cycle}: ||A M^-1 U - C|| = {rel:.3e}");
            }
        }
    }
}

#[test]
fn gmres_recycled_rebuilds_only_in_the_first_cycle() {
    let a = unsym_grid(12);
    let lu = LuSolver::factor(&diagonal_part(&a), &Settings::default()).unwrap();
    let (k, restart) = (8, 6);
    let settings = krylov_settings(1e-12, 4000, restart);
    let mut rec = Recycle::new(k);
    let b1: Vec<C> = (0..a.n).map(|i| c(1.0, (i % 3) as f64)).collect();
    for b in [sample_rhs(a.n), b1] {
        let log = RefCell::new(Vec::new());
        let (op, pc) = (
            ApplyLog {
                inner: &a,
                log: &log,
            },
            ApplyLog {
                inner: &lu,
                log: &log,
            },
        );
        let kc = rec.active();
        let r = gmres_recycled(&op, &b, &pc, &settings, None, &mut rec).unwrap();
        assert!(r.converged);
        let log = log.into_inner();
        assert_eq!(log.iter().filter(|&&e| e == b'M').count(), r.iters);
        let (mut cycles, mut i) = (Vec::new(), 0);
        while i < log.len() {
            assert_eq!(log[i], b'A');
            i += 1;
            let mut steps = 0;
            while i + 1 < log.len() && log[i] == b'M' {
                assert_eq!(log[i + 1], b'A');
                steps += 1;
                i += 2;
            }
            cycles.push(steps);
        }
        assert!(cycles.len() > 2 && cycles[0] <= restart + kc);
        assert!(cycles[1..].iter().all(|&s| s <= restart), "{cycles:?}");
    }
}

#[test]
fn gmres_work_starts_an_independent_system_each_time() {
    let mut work = GmresWork::new();
    let base = KrylovSettings::default().with_restart(3);
    let mut chunks = base.clone();
    chunks.tuning.ortho_chunk = 2;
    for (side, settings) in [
        (5, base.clone()),
        (
            5,
            base.clone()
                .with_room(1)
                .with_downgrade(true)
                .with_max_iter(5),
        ),
        (5, base.clone().with_max_iter(1)),
        (5, base.clone().with_max_iter(0)),
        (5, base.clone().with_flexible(false)),
        (5, base.clone().with_basis_single(true)),
        (5, chunks),
        (5, base.clone().with_restart(7)),
        (
            6,
            base.clone()
                .with_room(1)
                .with_downgrade(true)
                .with_max_iter(5),
        ),
        (6, base),
    ] {
        let a = unsym_grid(side);
        let b = ladder_rhs(a.n, 1);
        let mut x = vec![C::zero(); a.n];
        let zero = x.clone();
        let other = grid(side, c(9.0, 0.5), c(-0.2, 0.1));
        for (op, rhs, x0) in [
            (&a as &dyn LinearOperator<C>, &b, None),
            (&other, &zero, Some(b.as_slice())),
            (&other, &b, Some(b.as_slice())),
            (&a, &b, None),
        ] {
            let expected = gmres(op, rhs, &NoPreconditioner, &settings, x0).unwrap();
            let info = work
                .solve_into(op, rhs, &NoPreconditioner, &settings, x0, &mut x)
                .unwrap();
            assert_eq!(x, expected.x);
            assert_eq!(info.iters, expected.iters);
            assert_eq!(info.converged, expected.converged);
            assert_eq!(info.stop, expected.stop);
            assert_eq!(info.final_res, expected.final_res);
        }
    }
}

#[test]
fn gmres_work_recovers_after_an_interrupted_solve() {
    let a = unsym_grid(4);
    let b = ladder_rhs(a.n, 1);
    let settings = KrylovSettings::default();
    let mut work = GmresWork::new();
    let mut x = b.clone();
    let short = &b[1..];
    for (rhs, x0) in [(short, None), (b.as_slice(), Some(short))] {
        assert!(matches!(
            work.solve_into(&a, rhs, &NoPreconditioner, &settings, x0, &mut x),
            Err(RslabError::DimensionMismatch { .. })
        ));
    }
    assert!(matches!(
        work.solve_into(&a, &b, &NoPreconditioner, &settings, None, &mut x[1..]),
        Err(RslabError::DimensionMismatch { .. })
    ));
    let mut first = true;
    let fail = FnPreconditioner::new(|r: &[C], z: &mut [C], _| {
        if !first {
            return Err(RslabError::DimensionMismatch {
                expected: r.len(),
                got: 0,
            });
        }
        first = false;
        z.copy_from_slice(r);
        Ok(())
    });
    assert!(work
        .solve_into(&a, &b, &fail, &settings, None, &mut x)
        .is_err());
    assert_eq!(x, b);
    let info = work
        .solve_into(&a, &b, &NoPreconditioner, &settings, None, &mut x)
        .unwrap();
    assert!(info.converged);
    assert_eq!(
        x,
        gmres(&a, &b, &NoPreconditioner, &settings, None).unwrap().x
    );
}

#[test]
fn block_gmres_continued_matches_straight_and_beats_restart() {
    let a = unsym_grid(20);
    let b1 = ladder_rhs(a.n, 1);
    let set = KrylovSettings::default()
        .with_max_iter(2000)
        .with_restart(600);
    let straight = gmres_block(
        &a,
        &b1,
        1,
        &NoPreconditioner,
        &set.clone().with_tol(1e-10),
        None,
        None,
    )
    .unwrap();
    let mut g = BlockGmres::new(&a, &b1, 1, &NoPreconditioner, &set, None).unwrap();
    let (coarse, fine) = (1e-4, 1e-10);
    let r1 = g.solve(coarse, None).unwrap();
    let r2 = g.solve(fine, None).unwrap();
    assert!(r1.converged && r1.final_res[0] <= coarse && r2.converged && r2.final_res[0] <= fine);
    assert!(
        straight.iters > r1.iters && r1.iters + r2.iters == straight.iters && r2.x == straight.x
    );

    let h = grid(20, c(0.6, 0.02), c(-1.0, 0.0));
    let s = 3;
    let bh = ladder_rhs(h.n, s);
    let mut gh = BlockGmres::new(&h, &bh, s, &NoPreconditioner, &set, None).unwrap();
    let tol = 1e-10;
    let rh1 = gh.solve(1e-6, None).unwrap();
    let rh2 = gh.solve(tol, None).unwrap();
    let fresh = gmres_block(
        &h,
        &bh,
        s,
        &NoPreconditioner,
        &set.with_tol(tol),
        Some(&rh1.x),
        None,
    )
    .unwrap();
    assert!(rh2.converged && fresh.converged && rh2.iters < fresh.iters);
    for k in 0..s {
        let col = k * h.n..(k + 1) * h.n;
        assert_residual(
            &h,
            &rh2.x[col.clone()],
            &bh[col],
            tol,
            &format!("rung col {k}"),
        );
    }
}

// https://doi.org/10.1016/j.camwa.2005.08.009
#[test]
fn block_gmres_zero_start_and_delayed_cgs2_orthogonality() {
    let a = unsym_grid(4);
    let log = RefCell::new(Vec::new());
    let op = ApplyLog {
        inner: &a,
        log: &log,
    };
    let mut b = vec![C::default(); 2 * a.n];
    b[0] = c(1.0, 0.0);
    let set = KrylovSettings::default();
    for x0 in [None, Some(b.as_slice())] {
        let mut gm = BlockGmres::new(&op, &b, 2, &NoPreconditioner, &set, x0).unwrap();
        let mut checked = false;
        let mut monitor = |p: &BlockProgress<'_>| {
            checked = true;
            assert_eq!((p.iterations, p.residuals[1]), (0, Some(0.0)));
            if x0.is_none() {
                assert_eq!(p.residuals[0], Some(1.0));
            }
            false
        };
        gm.solve(1e-8, Some(&mut monitor)).unwrap();
        assert!(checked && log.borrow().is_empty() == x0.is_none());
    }

    let h = grid(20, c(0.6, 0.02), c(-1.0, 0.0));
    let (s, k) = (2, 200);
    let bh = ladder_rhs(h.n, s);
    let bound = gram_schmidt(k, h.n, U64);
    for flexible in [true, false] {
        let set = KrylovSettings::default()
            .with_max_iter(k)
            .with_restart(k)
            .with_flexible(flexible);
        let mut g = BlockGmres::new(&h, &bh, s, &NoPreconditioner, &set, None).unwrap();
        let r = g.solve(1e-15, None).unwrap();
        assert_eq!(r.iters, k);
        assert!(g.orthogonality_loss(k) <= bound);
        for (col, &res) in r.final_res.iter().enumerate() {
            assert!((g.estimate(col) - res).abs() <= bound);
        }
    }
}

#[test]
fn block_gmres_memory_plan_and_fixed_preconditioner() {
    let a = unsym_grid(16);
    for (s, single, restart, budget) in [
        (1, false, 1, 2),
        (1, false, 300, 2000),
        (4, false, 300, 2000),
        (1, true, 300, 2000),
        (4, true, 300, 2000),
    ] {
        let b = ladder_rhs(a.n, s);
        let set = KrylovSettings::default()
            .with_max_iter(budget)
            .with_restart(restart)
            .with_basis_single(single);
        let mut g = BlockGmres::new(&a, &b, s, &NoPreconditioner, &set, None).unwrap();
        g.solve(1e-9, None).unwrap();
        let plan = set.block_bytes::<C>(a.n, s, g.deepest());
        let held = g.resident_bytes();
        if s == 1 {
            assert_eq!(plan, held);
        } else {
            assert!(plan >= held && held > 0);
        }
    }

    let u = unsym_grid(14);
    let s = 4;
    let bu = ladder_rhs(u.n, s);
    let lu = LuSolver::factor(&u, &Settings::default()).unwrap();
    let set = KrylovSettings::default()
        .with_max_iter(400)
        .with_restart(12);
    let tol = 1e-11;
    let mut flex = BlockGmres::new(&u, &bu, s, &lu, &set, None).unwrap();
    let rf = flex.solve(tol, None).unwrap();
    let fixed_set = set.clone().with_flexible(false);
    let mut fixed = BlockGmres::new(&u, &bu, s, &lu, &fixed_set, None).unwrap();
    let rx = fixed.solve(tol, None).unwrap();
    assert!(rf.converged && rx.converged && rf.iters == rx.iters);
    let inv = inverse_norm(&u);
    for k in 0..s {
        let col = k * u.n..(k + 1) * u.n;
        let d = two((0..u.n).map(|i| (rf.x[k * u.n + i] - rx.x[k * u.n + i]).norm()));
        let gap = residual_bound(&u, &rf.x[col.clone()], &bu[col.clone()], tol).1
            + residual_bound(&u, &rx.x[col.clone()], &bu[col], tol).1;
        assert!(d <= inv * gap, "column {k}: {d}");
    }
    let plan = fixed_set.block_bytes::<C>(u.n, s, fixed.deepest());
    assert!(fixed.resident_bytes() < flex.resident_bytes() && plan >= fixed.resident_bytes());
    assert!(plan < set.block_bytes::<C>(u.n, s, fixed.deepest()));
}

#[test]
fn block_gmres_room_and_probe_run_columns_in_waves() {
    let a = grid(14, c(1.2, 0.05), c(-1.0, 0.0));
    let (n, s, tol) = (a.n, 6, 1e-10);
    let b = ladder_rhs(n, s);
    let set = KrylovSettings::default()
        .with_max_iter(4000)
        .with_restart(40)
        .with_flexible(false);
    let rf = BlockGmres::new(&a, &b, s, &NoPreconditioner, &set, None)
        .unwrap()
        .solve(tol, None)
        .unwrap();
    assert!(rf.converged);

    let column = set.block_bytes::<C>(n, 1, 41) - set.block_bytes::<C>(n, 1, 0);
    let room = set.block_bytes::<C>(n, s, 0) + 2 * column;
    let tight = set.clone().with_room(room);
    let mut g = BlockGmres::new(&a, &b, s, &NoPreconditioner, &tight, None).unwrap();
    let (mut peak, mut waited, mut closings) = (0, 0, 0);
    let mut mon = |p: &BlockProgress<'_>| {
        peak = peak.max(p.resident);
        waited = waited.max(p.waiting);
        assert!(p.closing.iter().all(|c| p.checked.contains(c)));
        closings += p.closing.len();
        true
    };
    let r = g.solve(tol, Some(&mut mon)).unwrap();
    assert!(r.converged && closings <= r.closed && r.closed > 0 && waited > 0);
    let step = (n * std::mem::size_of::<C>()) as u64;
    assert!(
        peak <= room + step
            && r.iters <= s / 2 * rf.iters
            && tight.block_bytes::<C>(n, s, 41) <= room
    );
    for k in 0..s {
        let col = k * n..(k + 1) * n;
        assert_residual(
            &a,
            &r.x[col.clone()],
            &b[col],
            tol,
            &format!("room col {k}"),
        );
    }

    let flex_set = set.with_flexible(true);
    let rf2 = BlockGmres::new(&a, &b, s, &NoPreconditioner, &flex_set, None)
        .unwrap()
        .solve(tol, None)
        .unwrap();
    let unknown = || -> Option<u64> { None };
    let r_none = BlockGmres::new(&a, &b, s, &NoPreconditioner, &flex_set, None)
        .unwrap()
        .within(&unknown)
        .solve(tol, None)
        .unwrap();
    assert_eq!(
        (r_none.iters, r_none.closed, &r_none.x),
        (rf2.iters, 0, &rf2.x)
    );

    let asked = AtomicUsize::new(0);
    let probe = || {
        asked.fetch_add(1, Ordering::Relaxed);
        Some(3 * (2 * n * std::mem::size_of::<C>()) as u64)
    };
    let pc = Widest::default();
    let mut waited = 0;
    let mut mon2 = |p: &BlockProgress<'_>| {
        waited = waited.max(p.waiting);
        true
    };
    let rp = BlockGmres::new(&a, &b, s, &pc, &flex_set, None)
        .unwrap()
        .within(&probe)
        .solve(tol, Some(&mut mon2))
        .unwrap();
    assert!(rp.converged && pc.0.load(Ordering::Relaxed) <= 3 && waited == s - 1);
    assert!(
        (s - 1..=s * (s - 1) / 2).contains(&rp.closed)
            && asked.load(Ordering::Relaxed) > 2 * rp.iters
    );
    for k in 0..s {
        let col = k * n..(k + 1) * n;
        assert_residual(
            &a,
            &rp.x[col.clone()],
            &b[col],
            tol,
            &format!("probe col {k}"),
        );
    }
}

struct BasisRun {
    iters: usize,
    converged: bool,
    first: f64,
    resident: u64,
    plan: u64,
    x: Vec<C>,
}

fn basis_run<A: LinearOperator<C> + ?Sized, M: Preconditioner<C> + ?Sized>(
    a: &A,
    b: &[C],
    s: usize,
    pc: &M,
    set: &KrylovSettings,
    tol: f64,
) -> BasisRun {
    let mut g = BlockGmres::new(a, b, s, pc, set, None).unwrap();
    let mut first = None;
    let mut mon = |p: &BlockProgress<'_>| {
        if p.iterations > 0 && first.is_none() {
            let r = p
                .checked
                .iter()
                .map(|&c| p.residuals[c].unwrap_or(f64::INFINITY));
            first = Some(r.fold(0.0, f64::max));
        }
        true
    };
    let r = g.solve(tol, Some(&mut mon)).unwrap();
    BasisRun {
        iters: r.iters,
        converged: r.converged,
        first: first.unwrap_or(f64::NAN),
        resident: g.resident_bytes(),
        plan: set.block_bytes::<C>(a.n(), s, g.deepest()),
        x: r.x,
    }
}

fn column_gap(x: &[C], y: &[C], n: usize) -> f64 {
    (0..x.len() / n)
        .map(|k| {
            let xn = x[k * n..(k + 1) * n]
                .iter()
                .map(|v| v.norm_sqr())
                .sum::<f64>();
            let d = (0..n)
                .map(|i| (x[k * n + i] - y[k * n + i]).norm_sqr())
                .sum::<f64>();
            (d / xn).sqrt()
        })
        .fold(0.0, f64::max)
}

// https://github.com/milanofthe/rslab/issues/287
#[test]
fn block_gmres_single_basis_reaches_tolerance_stalls_at_rounding_and_continues() {
    let u = unsym_grid(20);
    let h = grid(14, c(1.2, 0.05), c(-1.0, 0.0));
    let diag = LuSolver::factor(&diagonal_part(&u), &Settings::default()).unwrap();
    let low = LowPrecisionLu::factor(&u, &Settings::default()).unwrap();
    let s = 4;
    let cases: [(&str, &dyn LinearOperator<C>, &DynPreconditioner, usize); 4] = [
        ("unsym", &u, &NoPreconditioner, 30),
        ("unsym diag-lu", &u, &diag, 30),
        ("helmholtz", &h, &NoPreconditioner, 40),
        ("unsym c32-lu", &u, &low, 30),
    ];
    for (name, a, pc, m) in cases {
        let n = a.n();
        let b = ladder_rhs(n, s);
        for flexible in [true, false] {
            let set = KrylovSettings::default()
                .with_max_iter(4000)
                .with_restart(m)
                .with_flexible(flexible);
            let single = set.clone().with_basis_single(true);
            for tol in [1e-8, 1e-10] {
                let f = basis_run(a, &b, s, pc, &set, tol);
                let g = basis_run(a, &b, s, pc, &single, tol);
                assert!(f.converged && g.converged, "{name}");
                assert!(g.iters <= f.iters + f.iters / 4 + 2, "{name}");
                assert!(column_gap(&f.x, &g.x, n) <= 10.0 * tol, "{name}");
                assert!(g.plan >= g.resident && g.resident < f.resident, "{name}");
            }
            let bases =
                |t: &KrylovSettings| t.block_bytes::<C>(n, s, m + 1) - t.block_bytes::<C>(n, s, 0);
            assert_eq!(bases(&set), 2 * bases(&single));
        }
    }

    let b1 = ladder_rhs(u.n, 1);
    let edge = crate::constants::SINGLE_MARGIN * f32::EPSILON as f64 / 2.0;
    for flexible in [true, false] {
        let set = KrylovSettings::default()
            .with_max_iter(4000)
            .with_restart(300)
            .with_flexible(flexible);
        let tol = 1e-13;
        let f = basis_run(&u, &b1, 1, &NoPreconditioner, &set, tol);
        let g = basis_run(
            &u,
            &b1,
            1,
            &NoPreconditioner,
            &set.with_basis_single(true),
            tol,
        );
        assert!(f.converged && g.converged && f.first <= tol && f.first * 1e4 < g.first);
        assert!(g.first <= edge / 16.0 && g.iters <= f.iters + f.iters / 2);
    }

    let bu = ladder_rhs(u.n, s);
    let set = KrylovSettings::default()
        .with_max_iter(4000)
        .with_restart(80)
        .with_flexible(false);
    let mut f = BlockGmres::new(&u, &bu, s, &NoPreconditioner, &set, None).unwrap();
    let mut g = BlockGmres::new(
        &u,
        &bu,
        s,
        &NoPreconditioner,
        &set.with_basis_single(true),
        None,
    )
    .unwrap();
    let (mut fi, mut gi) = (0, 0);
    for tol in [1e-6, 1e-8, 1e-10] {
        let (rf, rg) = (f.solve(tol, None).unwrap(), g.solve(tol, None).unwrap());
        assert!(rf.converged && rg.converged && column_gap(&rf.x, &rg.x, u.n) <= 10.0 * tol);
        if crate::single_for::<C>(tol) {
            assert_eq!(rf.iters, rg.iters);
        }
        fi += rf.iters;
        gi += rg.iters;
    }
    assert!(gi <= fi + 4);
}

#[test]
fn block_gmres_lowers_its_bases_before_waves() {
    let u = unsym_grid(20);
    let (n, s, m) = (u.n, 4, 10);
    let deep = m + 1;
    let b = ladder_rhs(n, s);
    let pc = LuSolver::factor(&diagonal_part(&u), &Settings::default()).unwrap();
    let set = KrylovSettings::default()
        .with_max_iter(4000)
        .with_restart(m)
        .with_downgrade(true);
    let flexible = set.basis();
    let fixed = BlockBasis {
        flexible: false,
        single: false,
    };
    let single = BlockBasis {
        flexible: false,
        single: true,
    };
    let plan = |basis: BlockBasis, d: usize| {
        set.clone()
            .with_flexible(basis.flexible)
            .with_basis_single(basis.single)
            .with_downgrade(false)
            .block_bytes::<C>(n, s, d)
    };
    let column = |basis: BlockBasis| (plan(basis, deep) - plan(basis, 0)) / s as u64;
    for tol in [1e-6, 1e-10] {
        let rf = BlockGmres::new(&u, &b, s, &pc, &set.clone().with_downgrade(false), None)
            .unwrap()
            .solve(tol, None)
            .unwrap();
        assert!(rf.converged && rf.lowered.is_empty());
        let lowest = if crate::single_for::<C>(tol) {
            vec![fixed, single]
        } else {
            vec![fixed]
        };
        let bottom = *lowest.last().unwrap();
        let mut cases = vec![
            (plan(flexible, deep), vec![], false),
            (plan(fixed, deep), vec![fixed], false),
        ];
        if crate::single_for::<C>(tol) {
            cases.push((plan(single, deep), vec![fixed, single], false));
        }
        cases.push((plan(bottom, 0) + 2 * column(bottom), lowest, true));
        for (room, path, waves) in cases {
            let tight = set.clone().with_tol(tol).with_room(room);
            let mut g = BlockGmres::new(&u, &b, s, &pc, &tight, None).unwrap();
            let mut peak = 0;
            let mut mon = |p: &BlockProgress<'_>| {
                peak = peak.max(p.resident);
                assert_eq!(p.basis, p.lowered.last().map_or(flexible, |w| w.basis));
                true
            };
            let r = g.solve(tol, Some(&mut mon)).unwrap();
            assert!(r.converged);
            assert_eq!(r.lowered.iter().map(|w| w.basis).collect::<Vec<_>>(), path);
            assert_eq!(
                (r.basis, g.basis(), r.closed > 0),
                (*path.last().unwrap_or(&flexible), r.basis, waves)
            );
            assert!(peak <= room + r.basis.layer_bytes::<C>(n));
            if path.is_empty() {
                assert_eq!((r.iters, &r.x), (rf.iters, &rf.x));
            }
            assert!(column_gap(&rf.x, &r.x, n) <= 10.0 * tol);
            let within = tight.block_bytes::<C>(n, s, deep);
            if waves {
                assert!(within <= room);
            } else {
                assert_eq!(within, plan(r.basis, deep));
            }
        }
    }
}

#[test]
fn block_gmres_restarts_on_a_changed_preconditioner() {
    let a = unsym_grid(20);
    let (n, s, tol, probe) = (a.n, 3, 1e-10, 6usize);
    let b = ladder_rhs(n, s);
    let lu = LuSolver::factor(&a, &Settings::default()).unwrap();
    let base = KrylovSettings::default()
        .with_max_iter(4000)
        .with_restart(200);
    let weak_alone = gmres_block(
        &a,
        &b,
        s,
        &NoPreconditioner,
        &base.clone().with_tol(tol),
        None,
        None,
    )
    .unwrap();
    for (name, set) in [
        ("flexible", base.clone()),
        ("V alone", base.with_flexible(false)),
    ] {
        let good = AtomicBool::new(false);
        let pc = FnPreconditioner::new(|r: &[C], z: &mut [C], k: usize| {
            if good.load(Ordering::Relaxed) {
                z[..k * n].copy_from_slice(&lu.solve_many(&r[..k * n], k)?);
            } else {
                z[..k * n].copy_from_slice(&r[..k * n]);
            }
            Ok(())
        });
        let mut g = BlockGmres::new(&a, &b, s, &pc, &set, None).unwrap();
        let mut seen = Vec::new();
        let mut stop = |p: &StepProgress<'_>| {
            assert_eq!(p.estimates.len(), s);
            seen.push(p.worst);
            p.iterations < probe
        };
        let r1 = g.solve_watched(tol, None, Some(&mut stop)).unwrap();
        assert_eq!(
            (r1.stop, r1.iters, seen.len()),
            (StopReason::Stalled, probe, probe),
            "{name}"
        );
        assert!(
            seen.windows(2).all(|w| w[1] <= w[0] * estimate_growth(U64)),
            "{name}"
        );
        g.restart();
        good.store(true, Ordering::Relaxed);
        let r2 = g.solve(tol, None).unwrap();
        assert!(
            r2.converged && r1.iters + r2.iters < weak_alone.iters,
            "{name}"
        );
        for k in 0..s {
            let col = k * n..(k + 1) * n;
            assert_residual(&a, &r2.x[col.clone()], &b[col], tol, name);
        }
    }
}

#[test]
fn block_gmres_continues_after_full_cycle_and_stale_estimate() {
    let a = unsym_grid(12);
    let b = ladder_rhs(a.n, 2);
    let m = 4;
    let set = KrylovSettings::default().with_restart(m).with_max_iter(m);
    let mut g = BlockGmres::new(&a, &b, 2, &NoPreconditioner, &set, None).unwrap();
    let r1 = g.solve(1e-10, None).unwrap();
    assert_eq!(r1.iters, m);
    assert!(!r1.converged);
    let r2 = g.solve(1e-10, None).unwrap();
    assert!(r2.iters > 0 && r2.final_res[0] < r1.final_res[0]);

    let u = unsym_grid(20);
    let bu = ladder_rhs(u.n, 1);
    let single_set = KrylovSettings::default()
        .with_max_iter(2000)
        .with_restart(300)
        .with_basis_single(true);
    let mut gs = BlockGmres::new(&u, &bu, 1, &NoPreconditioner, &single_set, None).unwrap();
    let mut last_est = f64::INFINITY;
    let mut stop_at_est = |p: &StepProgress<'_>| {
        last_est = p.worst;
        p.worst > 1e-12
    };
    let rs1 = gs
        .solve_watched(1e-13, None, Some(&mut stop_at_est))
        .unwrap();
    assert!(last_est < rs1.final_res[0]);
    let tol2 = (last_est * rs1.final_res[0]).sqrt();
    assert!(last_est <= tol2 && tol2 < rs1.final_res[0]);
    let rs2 = gs.solve(tol2, None).unwrap();
    assert!(rs2.converged && rs2.iters > 0);
    assert_residual(&u, &rs2.x, &bu, tol2, "stale estimate continuation");
}

#[test]
fn block_gmres_handles_extreme_rhs_scales() {
    let a = unsym_grid(8);
    let base = ladder_rhs(a.n, 2);
    let set = KrylovSettings::default()
        .with_max_iter(400)
        .with_restart(30)
        .with_basis_single(true);
    let tol = 1e-8;
    for scale in [1e60_f64, 1e-60_f64] {
        let b: Vec<C> = base.iter().map(|&v| v * scale).collect();
        let r = BlockGmres::new(&a, &b, 2, &NoPreconditioner, &set, None)
            .unwrap()
            .solve(tol, None)
            .unwrap();
        assert!(r.converged && r.x.iter().all(|v| v.is_finite()));
        for col in 0..2 {
            let range = col * a.n..(col + 1) * a.n;
            assert_residual(&a, &r.x[range.clone()], &b[range], tol, "scaled single");
        }
    }

    let a32 = tridiag_general(10, 4.0_f32, -1.0_f32, -0.5_f32);
    let set32 = KrylovSettings::default()
        .with_max_iter(100)
        .with_restart(20);
    let tol32 = 1e-5;
    for scale in [1e25_f32, 1e-25_f32] {
        let b32: Vec<f32> = (0..a32.n).map(|i| ((i % 5) as f32 + 1.0) * scale).collect();
        let r = BlockGmres::new(&a32, &b32, 1, &NoPreconditioner, &set32, None)
            .unwrap()
            .solve(tol32, None)
            .unwrap();
        assert!(r.converged && r.x.iter().all(|v| v.is_finite()));
        let (res, abs_norm, b_norm) = residual_norms(&a32, &r.x, &b32);
        let bound = recomputed_residual(
            tol32,
            b_norm,
            abs_norm,
            a32.n,
            a32.n,
            crate::test_constants::U32,
        );
        assert!(res <= bound, "f32 scale {scale:e}: {res:e} > {bound:e}");
    }
}

#[test]
fn mixed_precision_apply_block_reuses_scratch_and_matches_inner() {
    let u = unsym_grid(10);
    let lu_pc = LowPrecisionLu::factor(&u, &Settings::default()).unwrap();
    let sym = grid(10, c(4.0, 1.0), c(-1.0, 0.2));
    let ldlt_pc = LowPrecisionPreconditioner::factor(&sym, &Settings::default()).unwrap();
    let check_send_sync = |_: &(dyn Send + Sync)| {};
    check_send_sync(&lu_pc);
    check_send_sync(&ldlt_pc);

    let reference = |m: &LowPrecisionLu, b: &[C], s: usize| -> Vec<C> {
        let low_b: Vec<Complex<f32>> = b.iter().map(|&v| v.demote()).collect();
        let mut low_z = vec![Complex::<f32>::zero(); b.len()];
        m.inner().apply_block(&low_b, &mut low_z, s, u.n).unwrap();
        low_z.into_iter().map(C::promote).collect()
    };

    let b4 = ladder_rhs(u.n, 4);
    let mut z4 = vec![c(7.0, -3.0); u.n * 4];
    lu_pc.apply_block(&b4, &mut z4, 4, u.n).unwrap();
    let expected4 = reference(&lu_pc, &b4, 4);
    assert_eq!(z4, expected4);
    let ptrs_after_4 = lu_pc.scratch_ptrs::<Complex<f32>>().unwrap();

    let b4_alt: Vec<C> = b4.iter().map(|&v| v * c(0.5, 1.25)).collect();
    lu_pc.apply_block(&b4_alt, &mut z4, 4, u.n).unwrap();
    assert_eq!(z4, reference(&lu_pc, &b4_alt, 4));
    assert_eq!(lu_pc.scratch_ptrs::<Complex<f32>>(), Some(ptrs_after_4));

    let b2 = ladder_rhs(u.n, 2);
    let mut z2 = vec![c(-5.0, 2.0); u.n * 2];
    lu_pc.apply_block(&b2, &mut z2, 2, u.n).unwrap();
    assert_eq!(z2, reference(&lu_pc, &b2, 2));
    assert_eq!(lu_pc.scratch_ptrs::<Complex<f32>>(), Some(ptrs_after_4));

    let b1 = sample_rhs(u.n);
    let mut z1 = vec![c(1.0, 1.0); u.n];
    lu_pc.apply(&b1, &mut z1).unwrap();
    assert_eq!(z1, reference(&lu_pc, &b1, 1));
    assert_eq!(lu_pc.scratch_ptrs::<Complex<f32>>(), Some(ptrs_after_4));

    let b6 = ladder_rhs(u.n, 6);
    let mut z6 = vec![C::zero(); u.n * 6];
    lu_pc.apply_block(&b6, &mut z6, 6, u.n).unwrap();
    assert_eq!(z6, reference(&lu_pc, &b6, 6));
    let ptrs_after_6 = lu_pc.scratch_ptrs::<Complex<f32>>().unwrap();
    lu_pc.apply_block(&b6, &mut z6, 6, u.n).unwrap();
    assert_eq!(lu_pc.scratch_ptrs::<Complex<f32>>(), Some(ptrs_after_6));

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for tid in 0..4usize {
            let b_ref = &b4;
            let exp_ref = &expected4;
            let pc_ref = &lu_pc;
            handles.push(scope.spawn(move || {
                let mut z = vec![c(tid as f64, -1.0); u.n * 4];
                pc_ref.apply_block(b_ref, &mut z, 4, u.n).unwrap();
                assert_eq!(&z, exp_ref);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });

    let bs = ladder_rhs(sym.n, 3);
    let mut zs = vec![c(3.0, -2.0); sym.n * 3];
    ldlt_pc.apply_block(&bs, &mut zs, 3, sym.n).unwrap();
    let low_bs: Vec<Complex<f32>> = bs.iter().map(|&v| v.demote()).collect();
    let mut low_zs = vec![Complex::<f32>::zero(); bs.len()];
    ldlt_pc
        .inner()
        .apply_block(&low_bs, &mut low_zs, 3, sym.n)
        .unwrap();
    let expected_s: Vec<C> = low_zs.into_iter().map(C::promote).collect();
    assert_eq!(zs, expected_s);
}

#[test]
fn csc_apply_block_matches_single_apply_and_is_thread_deterministic() {
    let sym = grid(14, c(4.0, 0.5), c(-1.0, 0.1));
    let gen = unsym_grid(14);
    let sym_r = grid2d_lower(12, 4.0_f64, -1.0);
    let gen_r = grid2d_general(12, 6.0_f64, -1.0, -1.5, -0.8, -1.2);

    for s in [1, 2, 3, 4, 5, 7, 8, 11] {
        let xs = ladder_rhs(sym.n, s);
        let mut ys = vec![c(9.0, -4.0); sym.n * s];
        sym.apply_block(&xs, &mut ys, s);
        for col in 0..s {
            let range = col * sym.n..(col + 1) * sym.n;
            let mut single = vec![C::zero(); sym.n];
            sym.apply(&xs[range.clone()], &mut single);
            assert_eq!(&ys[range], &single[..], "CscMatrix<C> s={s} col={col}");
        }

        let mut yg = vec![c(-3.0, 6.0); gen.n * s];
        gen.apply_block(&xs, &mut yg, s);
        for col in 0..s {
            let range = col * gen.n..(col + 1) * gen.n;
            let mut single = vec![C::zero(); gen.n];
            gen.apply(&xs[range.clone()], &mut single);
            assert_eq!(&yg[range], &single[..], "GeneralCsc<C> s={s} col={col}");
        }

        let xr: Vec<f64> = (0..sym_r.n * s)
            .map(|k| ((k % 13) as f64 - 6.0) * 0.25)
            .collect();
        let mut yr_sym = vec![5.0_f64; sym_r.n * s];
        sym_r.apply_block(&xr, &mut yr_sym, s);
        for col in 0..s {
            let range = col * sym_r.n..(col + 1) * sym_r.n;
            let mut single = vec![0.0_f64; sym_r.n];
            sym_r.apply(&xr[range.clone()], &mut single);
            assert_eq!(
                &yr_sym[range],
                &single[..],
                "CscMatrix<f64> s={s} col={col}"
            );
        }

        let mut yr_gen = vec![-2.0_f64; gen_r.n * s];
        gen_r.apply_block(&xr, &mut yr_gen, s);
        for col in 0..s {
            let range = col * gen_r.n..(col + 1) * gen_r.n;
            let mut single = vec![0.0_f64; gen_r.n];
            gen_r.apply(&xr[range.clone()], &mut single);
            assert_eq!(
                &yr_gen[range],
                &single[..],
                "GeneralCsc<f64> s={s} col={col}"
            );
        }
    }

    let empty = CscMatrix::<C>::from_triplets(6, &[], &[], &[]).unwrap();
    let x_empty = ladder_rhs(6, 3);
    let mut y_empty = vec![c(1.0, 1.0); 18];
    empty.apply_block(&x_empty, &mut y_empty, 3);
    assert!(y_empty.iter().all(|&v| v == C::zero()));

    let big_sym = grid(40, c(4.0, 0.5), c(-1.0, 0.1));
    let big_gen = unsym_grid(40);
    let s = 11;
    let x_big = ladder_rhs(big_sym.n, s);
    let run_sym = || {
        let mut y = vec![C::zero(); big_sym.n * s];
        big_sym.apply_block(&x_big, &mut y, s);
        y
    };
    let run_gen = || {
        let mut y = vec![C::zero(); big_gen.n * s];
        big_gen.apply_block(&x_big, &mut y, s);
        y
    };
    let sym1 = crate::test_pool::on(1, run_sym);
    let sym4 = crate::test_pool::on(4, run_sym);
    let sym8 = crate::test_pool::on(8, run_sym);
    assert_eq!(sym1, sym4);
    assert_eq!(sym1, sym8);

    let gen1 = crate::test_pool::on(1, run_gen);
    let gen4 = crate::test_pool::on(4, run_gen);
    let gen8 = crate::test_pool::on(8, run_gen);
    assert_eq!(gen1, gen4);
    assert_eq!(gen1, gen8);
}

#[test]
fn gmres_honors_flexibility_precision_and_memory_settings() {
    let a = unsym_grid(12);
    let b = sample_rhs(a.n);
    let lu = LuSolver::factor(&diagonal_part(&a), &Settings::default()).unwrap();
    let restart = 5;
    let tol = 1e-10;

    let fixed_set = krylov_settings(tol, 2000, restart).with_flexible(false);
    let counting = CountingPc {
        inner: &lu,
        applies: AtomicUsize::new(0),
    };
    let fixed_res = gmres(&a, &b, &counting, &fixed_set, None).unwrap();
    let fixed_blk = gmres_block(&a, &b, 1, &lu, &fixed_set, None, None).unwrap();
    assert!(fixed_res.converged && fixed_res.iters > restart);
    assert!(counting.applies.load(Ordering::Relaxed) > fixed_res.iters);
    assert_eq!(
        (fixed_res.iters, fixed_res.final_res, &fixed_res.x),
        (fixed_blk.iters, fixed_blk.final_res[0], &fixed_blk.x)
    );
    assert_residual(&a, &fixed_res.x, &b, tol, "gmres flexible=false");

    let u = unsym_grid(20);
    let bu = ladder_rhs(u.n, 1);
    let tight_tol = 1e-13;
    let full_set = krylov_settings(tight_tol, 4000, 300);
    let single_set = full_set.clone().with_basis_single(true);
    let full_res = gmres(&u, &bu, &NoPreconditioner, &full_set, None).unwrap();
    let single_res = gmres(&u, &bu, &NoPreconditioner, &single_set, None).unwrap();
    let single_blk = gmres_block(&u, &bu, 1, &NoPreconditioner, &single_set, None, None).unwrap();
    assert!(full_res.converged && single_res.converged);
    assert!(single_res.iters > full_res.iters);
    assert_eq!(
        (single_res.iters, single_res.final_res, &single_res.x),
        (single_blk.iters, single_blk.final_res[0], &single_blk.x)
    );
    assert_residual(&u, &single_res.x, &bu, tight_tol, "gmres basis_single");

    let base_set = krylov_settings(tol, 4000, 40);
    let room = base_set.block_bytes::<C>(a.n, 1, 5);
    let unbounded = gmres(&a, &b, &lu, &base_set, None).unwrap();
    let room_set = base_set.clone().with_room(room);
    let room_res = gmres(&a, &b, &lu, &room_set, None).unwrap();
    let room_blk = gmres_block(&a, &b, 1, &lu, &room_set, None, None).unwrap();
    assert!(unbounded.converged && room_res.converged && room_blk.closed > 0);
    assert!(room_res.iters > unbounded.iters);
    assert_eq!(
        (room_res.iters, room_res.final_res, &room_res.x),
        (room_blk.iters, room_blk.final_res[0], &room_blk.x)
    );
    assert_residual(&a, &room_res.x, &b, tol, "gmres room_bytes");

    let downgrade_set = room_set.with_downgrade(true);
    let counting_dg = CountingPc {
        inner: &lu,
        applies: AtomicUsize::new(0),
    };
    let dg_res = gmres(&a, &b, &counting_dg, &downgrade_set, None).unwrap();
    let dg_blk = gmres_block(&a, &b, 1, &lu, &downgrade_set, None, None).unwrap();
    assert!(dg_res.converged && !dg_blk.lowered.is_empty());
    assert!(counting_dg.applies.load(Ordering::Relaxed) > dg_res.iters);
    assert_eq!(
        (dg_res.iters, dg_res.final_res, &dg_res.x),
        (dg_blk.iters, dg_blk.final_res[0], &dg_blk.x)
    );
    assert_residual(&a, &dg_res.x, &b, tol, "gmres downgrade");
}
