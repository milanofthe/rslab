use super::*;
use crate::numeric::lu::LuSolver;
use crate::numeric::settings::Settings;
use crate::refine::RefineOperator;
use crate::rng::Rng;
use crate::scaling::ScalingStrategy;
use crate::test_constants::{
    factor_product, fixed_refinement, forward_error, recomputed_residual, solve_backward_error,
    varah_condition, U64, UC64,
};
use crate::test_grid::{grid2d_general, shifted_scaled_grid, tridiag_general};
use crate::test_residual::backward_error;
use num_complex::Complex;

fn resid<T: Scalar>(a: &GeneralCsc<T>, x: &[T], b: &[T]) -> f64 {
    backward_error(a, x, b)
}

fn resid_t<T: Scalar>(a: &GeneralCsc<T>, x: &[T], b: &[T]) -> f64 {
    backward_error(&a.transpose(), x, b)
}

fn componentwise(a: &GeneralCsc<f64>, x: &[f64], b: &[f64]) -> f64 {
    let mut ax = vec![0.0; a.n];
    a.matvec(x, &mut ax);
    let mut abs_ax = vec![0.0; a.n];
    a.apply_abs(x, &mut abs_ax);
    (0..a.n)
        .map(|i| (b[i] - ax[i]).abs() / (abs_ax[i] + b[i].abs()))
        .fold(0.0, f64::max)
}

fn solution_gap(a: &GeneralCsc<f64>, x: &[f64]) -> f64 {
    let entries = (0..a.n).flat_map(|j| {
        (a.col_ptr[j]..a.col_ptr[j + 1]).map(move |k| (a.row_idx[k], j, a.values[k].abs()))
    });
    let fe = forward_error(
        varah_condition(a.n, entries),
        solve_backward_error(a.n, U64),
    );
    2.0 * fe * x.iter().map(|v| v.abs()).fold(0.0, f64::max) / (1.0 - fe)
}

fn circuit_like(n: usize, seed: u64) -> GeneralCsc<f64> {
    let mut rng = Rng::new(seed | 1);
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    let half = n / 2;
    for j in 0..n {
        r.push(j);
        c.push(j);
        v.push(4.0 + rng.range(-0.5, 0.5));
        let (base, span) = if j < half {
            (0, half)
        } else {
            (half, n - half)
        };
        for t in 1..=3usize {
            let i = base + (j - base + t * 7 + 1) % span;
            if i != j {
                r.push(i);
                c.push(j);
                v.push(rng.range(-0.5, 0.5));
            }
        }
    }
    for k in 0..4usize {
        r.push(k * 3 % half);
        c.push(half + (k * 5) % (n - half));
        v.push(0.5 + rng.range(-0.5, 0.5).abs());
    }
    GeneralCsc::from_triplets(n, &r, &c, &v).unwrap()
}

fn grid_cd(m: usize) -> (GeneralCsc<f64>, Vec<f64>) {
    let mut a = grid2d_general(m, 4.0, -0.9, -1.1, -0.8, -1.2);
    for j in 0..a.n {
        for k in a.col_ptr[j]..a.col_ptr[j + 1] {
            if a.row_idx[k] == j {
                a.values[k] += 0.01 * (j % 7) as f64;
            }
        }
    }
    let b: Vec<f64> = (0..a.n).map(|i| (i % 5) as f64 - 2.0).collect();
    (a, b)
}

fn chain(n: usize) -> GeneralCsc<f64> {
    let mut a = tridiag_general(n, 4.0, -0.7, -1.0);
    for j in 0..a.n {
        for k in a.col_ptr[j]..a.col_ptr[j + 1] {
            if a.row_idx[k] == j {
                a.values[k] += 0.1 * (j % 3) as f64;
            }
        }
    }
    a
}

fn block_upper_triangular(parts: &[GeneralCsc<f64>]) -> GeneralCsc<f64> {
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    let mut off = 0;
    for (k, p) in parts.iter().enumerate() {
        for j in 0..p.n {
            for e in p.col_ptr[j]..p.col_ptr[j + 1] {
                r.push(off + p.row_idx[e]);
                c.push(off + j);
                v.push(p.values[e]);
            }
        }
        if k > 0 {
            r.push(off - 1);
            c.push(off);
            v.push(0.3);
        }
        off += p.n;
    }
    GeneralCsc::from_triplets(off, &r, &c, &v).unwrap()
}

fn cascaded(n: usize, stages: usize, seed: u64) -> GeneralCsc<f64> {
    let mut rng = Rng::new(seed | 1);
    let stage = n / stages;
    let blocks: Vec<GeneralCsc<f64>> = (0..stages)
        .map(|s| {
            let len = if s + 1 == stages {
                n - s * stage
            } else {
                stage
            };
            let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
            for j in 0..len {
                r.push(j);
                c.push(j);
                v.push(6.0 + rng.range(-0.5, 0.5));
                let next = (j + 1) % len;
                if next != j {
                    r.extend([next, j]);
                    c.extend([j, next]);
                    v.extend([
                        -1.0 + 0.1 * rng.range(-0.5, 0.5),
                        -1.0 + 0.1 * rng.range(-0.5, 0.5),
                    ]);
                }
            }
            GeneralCsc::from_triplets(len, &r, &c, &v).unwrap()
        })
        .collect();
    block_upper_triangular(&blocks)
}

fn with_order(sym: &KluSymbolic, cols: &[usize], a: &GeneralCsc<f64>) -> KluSymbolic {
    let mut k = sym.clone();
    if let Some(second) = k.second.take() {
        for b in (0..sym.n_blocks()).filter(|&b| second.contested[b]) {
            let (bs, be) = (sym.block_ptr[b], sym.block_ptr[b + 1]);
            if cols[bs..be] == second.col_perm[bs..be] {
                k.pre_row_perm[bs..be].copy_from_slice(&second.pre_row_perm[bs..be]);
                k.col_perm[bs..be].copy_from_slice(&second.col_perm[bs..be]);
            }
        }
    }
    assert_eq!(k.col_perm, cols);
    (k.pat_col_ptr, k.pat_row_idx) = symbolic::stored_pattern(a, &k.pre_row_perm, &k.col_perm);
    k.fill = Default::default();
    k
}

fn block_accesses(f: &KluSolver<f64>, b: usize) -> u64 {
    let f = &f.factors;
    let (bs, be) = (f.block_ptr[b], f.block_ptr[b + 1]);
    super::supernode::accesses(
        bs,
        &f.l_colptr[bs..=be],
        (&f.u_colptr[bs..=be], &f.u_rowidx),
        (&f.sn_last[bs..be], &f.u_dense[bs..be]),
    )
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn block_bits(f: &KluSolver<f64>, b: usize) -> Vec<Vec<u64>> {
    let f = &f.factors;
    let (bs, be) = (f.block_ptr[b], f.block_ptr[b + 1]);
    let (l, u, fo) = (
        f.l_colptr[bs]..f.l_colptr[be],
        f.u_colptr[bs]..f.u_colptr[be],
        f.f_colptr[bs]..f.f_colptr[be],
    );
    let rows = |r: &[Ki]| r.iter().map(|&x| x as u64).collect::<Vec<_>>();
    vec![
        bits(&f.l_val[l.clone()]),
        rows(&f.l_rowidx[l]),
        bits(&f.u_val[u.clone()]),
        rows(&f.u_rowidx[u]),
        bits(&f.udiag[bs..be]),
        bits(&f.f_val[fo]),
        f.row_perm[bs..be].iter().map(|&x| x as u64).collect(),
    ]
}

fn perturb_values(a: &GeneralCsc<f64>) -> GeneralCsc<f64> {
    GeneralCsc {
        values: a
            .values
            .iter()
            .enumerate()
            .map(|(k, &v)| v * (1.0 + 0.01 * ((k % 17) as f64)))
            .collect(),
        ..a.clone()
    }
}

#[test]
fn klu_matching_and_offdiagonal_pivot_fill() {
    let a = shifted_scaled_grid(40);
    let b: Vec<f64> = (0..a.n).map(|i| ((i * 31) % 17) as f64 - 8.0).collect();
    let with = Settings::default();
    let sym = KluSymbolic::analyze(&a, &with).unwrap();
    let s = sym.factor(&a, &with).unwrap();
    assert_eq!(
        s.factor_nnz(),
        with_order(&sym, &s.factors.col_perm, &a).symbolic_factor_nnz()
    );
    assert!(s.factor_nnz() <= sym.symbolic_factor_nnz());
    assert!(componentwise(&a, &s.solve(&b).unwrap(), &b) <= solve_backward_error(a.n, U64));
    let s0 = KluSolver::factor(&a, &with.with_matching(false)).unwrap();
    assert!(s0.factor_nnz() > s.factor_nnz());

    let n = 900;
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..n {
        for t in [1usize, 2] {
            r.push((j + t) % n);
            c.push(j);
            v.push(1.0);
        }
        let tiny = j % 21 == 5;
        r.push(j);
        c.push(j);
        v.push(if tiny { 1e-9 } else { 4.0 });
        if tiny {
            r.extend([j + 1, j]);
            c.extend([j, j + 1]);
            v.extend([10.0, 0.3]);
        }
    }
    for k in 0..6usize {
        let p = 100 + 130 * k;
        for j in (0..n).step_by(3) {
            if j != p && j + 1 != p && j + 2 != p {
                r.push(p);
                c.push(j);
                v.push(2.0);
            }
        }
    }
    let ao = GeneralCsc::from_triplets(n, &r, &c, &v).unwrap();
    let syo = KluSymbolic::analyze(&ao, &Settings::default()).unwrap();
    let fo = syo.factor(&ao, &Settings::default()).unwrap();
    assert!((fo.factor_nnz() as f64) < 1.5 * syo.symbolic_factor_nnz() as f64);
    let bo: Vec<f64> = (0..n).map(|i| ((i * 7) % 13) as f64 - 6.0).collect();
    assert!(resid(&ao, &fo.solve(&bo).unwrap(), &bo) <= solve_backward_error(n, U64));
}

#[test]
fn klu_solves_circuit_transpose_refactor_refine_and_many() {
    let a = circuit_like(200, 42);
    let b: Vec<f64> = (0..a.n).map(|i| (i % 11) as f64 - 5.0).collect();
    let mut s = KluSolver::factor(&a, &Settings::default()).unwrap();
    assert!(s.n_blocks() >= 2);
    let x = s.solve(&b).unwrap();
    assert!(resid(&a, &x, &b) <= solve_backward_error(a.n, U64));
    let xr = LuSolver::factor(&a, &Settings::default())
        .unwrap()
        .solve(&b)
        .unwrap();
    let diff = x
        .iter()
        .zip(&xr)
        .map(|(&p, &q)| (p - q).abs())
        .fold(0.0, f64::max);
    assert!(diff <= solution_gap(&a, &x));

    let s2 = KluSolver::factor(&a, &Settings::default()).unwrap();
    assert_eq!(
        (
            &s.factors.l_val,
            &s.factors.u_val,
            &s.factors.udiag,
            &s.factors.row_perm
        ),
        (
            &s2.factors.l_val,
            &s2.factors.u_val,
            &s2.factors.udiag,
            &s2.factors.row_perm
        )
    );
    assert_eq!(x, s2.solve(&b).unwrap());

    let xt = s.solve_transpose(&b).unwrap();
    assert!(resid_t(&a, &xt, &b) <= solve_backward_error(a.n, U64));
    let xtr = KluSolver::factor(&a.transpose(), &Settings::default())
        .unwrap()
        .solve(&b)
        .unwrap();
    let tdiff = xt
        .iter()
        .zip(&xtr)
        .map(|(&p, &q)| (p - q).abs())
        .fold(0.0, f64::max);
    assert!(tdiff <= solution_gap(&a.transpose(), &xt));

    let nrhs = 4;
    let bm: Vec<f64> = (0..a.n * nrhs).map(|k| (k % 7) as f64 - 3.0).collect();
    let xm = s.solve_many(&bm, nrhs).unwrap();
    for col in 0..nrhs {
        let xc = s.solve(&bm[col * a.n..(col + 1) * a.n]).unwrap();
        assert_eq!(&xm[col * a.n..(col + 1) * a.n], &xc[..]);
    }
    let (xref, refined) = s
        .solve_refined(&a, &b, &crate::RefinePolicy::steps(2))
        .unwrap();
    let plain = s
        .solve_refined(&a, &b, &crate::RefinePolicy::steps(0))
        .unwrap()
        .1;
    assert!(
        refined.omega <= plain.omega && componentwise(&a, &xref, &b) <= fixed_refinement(a.n, U64)
    );

    s.refactor(&a).unwrap();
    assert!(resid(&a, &s.solve(&b).unwrap(), &b) <= solve_backward_error(a.n, U64));
    let a2 = perturb_values(&a);
    s.refactor(&a2).unwrap();
    assert!(resid(&a2, &s.solve(&b).unwrap(), &b) <= solve_backward_error(a.n, U64));
    assert!(resid_t(&a2, &s.solve_transpose(&b).unwrap(), &b) <= solve_backward_error(a.n, U64));

    let custom = Settings::default()
        .with_pivot_threshold(1.0)
        .with_scaling(ScalingStrategy::Identity);
    assert_eq!(custom.pivoting.threshold, Some(1.0));
    assert!(!custom.row_scaled());
    let sc = KluSolver::factor(&a, &custom).unwrap();
    assert!(resid(&a, &sc.solve(&b).unwrap(), &b) <= solve_backward_error(a.n, U64));
    assert!(resid_t(&a, &sc.solve_transpose(&b).unwrap(), &b) <= solve_backward_error(a.n, U64));

    let kset = crate::KrylovSettings::default()
        .with_tol(1e-12)
        .with_max_iter(5)
        .with_restart(5);
    let kres = crate::numeric::krylov::gmres(&a, &b, &s2, &kset, None).unwrap();
    assert!(kres.converged && kres.iters <= 2);
    let mut ax = vec![0.0; a.n];
    a.matvec(&kres.x, &mut ax);
    let mut abs_ax = vec![0.0; a.n];
    a.apply_abs(&kres.x, &mut abs_ax);
    let two = |v: &mut dyn Iterator<Item = f64>| v.map(|t| t * t).sum::<f64>().sqrt();
    let r = two(&mut (0..a.n).map(|i| b[i] - ax[i]));
    let abs_norm = two(&mut (0..a.n).map(|i| b[i].abs() + abs_ax[i]));
    let b_norm = two(&mut b.iter().copied());
    assert!(r <= recomputed_residual(kset.tol, b_norm, abs_norm, a.n, a.n, U64));
}

#[test]
fn klu_complex_transpose_triangular_singular_and_pattern_errors() {
    let c = |re, im| Complex::new(re, im);
    let a = grid2d_general(
        6,
        c(0.3, 0.05),
        c(2.0, 0.3),
        c(1.5, -0.2),
        c(1.8, 0.1),
        c(2.2, 0.4),
    );
    let b: Vec<_> = (0..a.n)
        .map(|i| c((i % 5) as f64 - 2.0, (i % 3) as f64))
        .collect();
    let s = KluSolver::factor(&a, &Settings::default()).unwrap();
    assert!(resid(&a, &s.solve(&b).unwrap(), &b) <= solve_backward_error(a.n, UC64));
    assert!(resid_t(&a, &s.solve_transpose(&b).unwrap(), &b) <= solve_backward_error(a.n, UC64));
    let bc: Vec<_> = b.iter().map(|v| v.conj()).collect();
    let xh: Vec<_> = s
        .solve_transpose(&bc)
        .unwrap()
        .iter()
        .map(|v| v.conj())
        .collect();
    let t = a.transpose();
    let ah = GeneralCsc {
        values: t.values.iter().map(|v| v.conj()).collect(),
        ..t
    };
    assert!(resid(&ah, &xh, &b) <= solve_backward_error(a.n, UC64));

    let n = 50;
    let (mut r, mut cc, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..n {
        r.push(j);
        cc.push(j);
        v.push(2.0 + (j % 3) as f64);
        if j + 1 < n {
            r.push(j + 1);
            cc.push(j);
            v.push(-1.0);
        }
    }
    let tri = GeneralCsc::from_triplets(n, &r, &cc, &v).unwrap();
    let st = KluSolver::factor(&tri, &Settings::default()).unwrap();
    assert_eq!((st.n_blocks(), st.factor_nnz()), (n, 2 * n - 1));
    let bt: Vec<f64> = (0..n).map(|i| i as f64 - 7.0).collect();
    assert!(resid(&tri, &st.solve(&bt).unwrap(), &bt) <= solve_backward_error(n, U64));
    assert!(resid_t(&tri, &st.solve_transpose(&bt).unwrap(), &bt) <= solve_backward_error(n, U64));

    let empty = GeneralCsc::<f64>::from_triplets(0, &[], &[], &[]).unwrap();
    let se = KluSolver::factor(&empty, &Settings::default()).unwrap();
    assert_eq!(
        (se.solve(&[]).unwrap(), se.solve_transpose(&[]).unwrap()),
        (vec![], vec![])
    );
    assert!(st.solve_transpose(&vec![0.0; n - 1]).is_err());

    let struct_sing =
        GeneralCsc::<f64>::from_triplets(3, &[0, 1, 0], &[0, 1, 2], &[1.0, 1.0, 5.0]).unwrap();
    assert!(matches!(
        KluSymbolic::analyze(&struct_sing, &Settings::default()),
        Err(RslabError::StructurallySingular)
    ));
    let num_sing =
        GeneralCsc::<f64>::from_triplets(2, &[0, 1, 0, 1], &[0, 0, 1, 1], &[1.0, 2.0, 2.0, 4.0])
            .unwrap();
    assert!(matches!(
        KluSolver::factor(&num_sing, &Settings::default()),
        Err(RslabError::SingularBasis { .. })
    ));

    let pat = GeneralCsc {
        n: 5,
        col_ptr: vec![0, 2, 4, 6, 8, 10],
        row_idx: vec![0, 1, 2, 3, 0, 4, 1, 2, 3, 4],
        values: vec![10., 1., 10., 1., 1., 10., 10., 1., 10., 1.],
    };
    let opts = Settings::default();
    let sym = KluSymbolic::analyze(&pat, &opts).unwrap();
    let mut solver = sym.factor(&pat, &opts).unwrap();
    let (mut shifted, mut moved) = (pat.clone(), pat.clone());
    shifted.col_ptr[1] += 1;
    moved.row_idx[1] = 2;
    for changed in [shifted, moved] {
        KluSolver::factor(&changed, &opts).unwrap();
        assert!(matches!(
            sym.factor(&changed, &opts),
            Err(RslabError::InvalidInput(_))
        ));
        assert!(matches!(
            solver.refactor(&changed),
            Err(RslabError::InvalidInput(_))
        ));
        solver.refactor(&pat).unwrap();
    }
}

#[test]
fn klu_estimates_and_diagnostics() {
    let settings = Settings::default();
    let g = KluSymbolic::analyze(&grid_cd(30).0, &settings).unwrap();
    assert_eq!(g.estimated_factor_nnz(), g.symbolic_factor_nnz());

    let c_mat = circuit_like(150, 33);
    let sym = KluSymbolic::analyze(&c_mat, &settings).unwrap();
    let s0 = sym.factor(&c_mat, &settings).unwrap();
    assert!(s0.diagnostics().estimate.is_none());
    assert!(sym.estimated_factor_nnz() >= sym.symbolic_factor_nnz());
    let est = with_order(&sym, &s0.factors.col_perm, &c_mat).estimate_memory::<f64>();
    assert_eq!(
        (est.factor_nnz as usize, est.critical_path_flops),
        (s0.factor_nnz(), est.factor_flops)
    );
    assert!(est.factor_flops > 0 && est.transient_peak_bytes >= est.factor_bytes);

    let _ = sym.estimate_memory::<f64>();
    let s = sym.factor(&c_mat, &settings).unwrap();
    let d = s.diagnostics();
    assert!(d.estimate.is_some() && d.threads == 1 && d.factor_nnz as usize == s.factor_nnz());
    assert_eq!(d.factor_bytes, s0.diagnostics().factor_bytes);
    let mut s2 = KluSolver::factor(&c_mat, &settings).unwrap();
    assert_eq!(s2.diagnostics().factor_nnz, d.factor_nnz);
    s2.refactor(&c_mat).unwrap();
    assert_eq!(s2.diagnostics().factor_nnz, d.factor_nnz);

    let tr = tridiag_general(50, 4.0f64, -1.0, -1.0);
    let st = KluSymbolic::analyze(&tr, &settings).unwrap();
    assert_eq!(
        (st.estimated_factor_nnz(), st.estimated_flops()),
        (3 * 50 - 2, 2 * 49)
    );
}

#[test]
fn klu_contested_blocks_copies_and_thread_invariance() {
    let s = Settings::default().with_klu_contest(true);
    let a = block_upper_triangular(&[
        grid_cd(40).0,
        chain(30),
        grid_cd(12).0,
        circuit_like(400, 7),
        grid_cd(20).0,
    ]);
    assert!(KluSymbolic::analyze(&a, &Settings::default())
        .unwrap()
        .second
        .is_none());

    let sym = KluSymbolic::analyze(&a, &s).unwrap();
    let second = sym.second.as_ref().expect("a contested block");
    let f = sym.factor(&a, &s).unwrap();
    let first_f = with_order(&sym, &sym.col_perm, &a).factor(&a, &s).unwrap();
    let second_f = with_order(&sym, &second.col_perm, &a)
        .factor(&a, &s)
        .unwrap();
    let (mut contested, mut other) = (0, 0);
    for b in 0..sym.n_blocks() {
        let (bs, be) = (sym.block_ptr[b], sym.block_ptr[b + 1]);
        let kept = &f.factors.col_perm[bs..be];
        if second.contested[b] {
            assert_ne!(sym.col_perm[bs..be], second.col_perm[bs..be]);
            let (x1, x2) = (block_accesses(&first_f, b), block_accesses(&second_f, b));
            let (expect, like) = if x2 < x1 {
                (&second.col_perm[bs..be], &second_f)
            } else {
                (&sym.col_perm[bs..be], &first_f)
            };
            assert_eq!((kept, block_accesses(&f, b)), (expect, x1.min(x2)));
            assert_eq!(block_bits(&f, b), block_bits(like, b));
            contested += 1;
        } else {
            assert_eq!(kept, &sym.col_perm[bs..be]);
            assert_eq!(block_bits(&f, b), block_bits(&first_f, b));
            other += 1;
        }
    }
    assert!(contested > 0 && other > 0);

    let a2 = perturb_values(&a);
    let (mut g, mut h) = (f.clone(), f.clone());
    g.refactor(&a2).unwrap();
    h.refactor(&a2).unwrap();
    for c in [&g, &h] {
        assert_eq!((c.col_perm(), c.row_perm()), (f.col_perm(), f.row_perm()));
    }
    let bvec: Vec<f64> = (0..a.n).map(|i| (i % 5) as f64 - 2.0).collect();
    assert_eq!(
        bits(&g.solve(&bvec).unwrap()),
        bits(&h.solve(&bvec).unwrap())
    );

    let ap = block_upper_triangular(&[
        grid_cd(24).0,
        chain(40),
        grid_cd(20).0,
        circuit_like(300, 3),
        grid_cd(22).0,
        grid_cd(18).0,
    ]);
    let sym_p = KluSymbolic::analyze(&ap, &s).unwrap();
    assert!(sym_p.second.is_some());
    let bp: Vec<f64> = (0..ap.n).map(|i| (i % 5) as f64 - 2.0).collect();
    let ap2 = GeneralCsc {
        values: ap.values.iter().map(|&v| v * 1.25).collect(),
        ..ap.clone()
    };
    let lent = std::sync::Arc::new(crate::parallel::FreeTestPool::new(4));
    let run = |threads: usize| {
        let work = || {
            let mut f = sym_p.factor(&ap, &s).unwrap();
            let x = f.solve(&bp).unwrap();
            f.refactor(&ap2).unwrap();
            let y = f.solve(&bp).unwrap();
            let blks: Vec<_> = (0..sym_p.n_blocks()).map(|b| block_bits(&f, b)).collect();
            (f.col_perm().to_vec(), blks, bits(&x), bits(&y))
        };
        if threads == 1 {
            work()
        } else {
            rspool::install(lent.clone(), work)
        }
    };
    let (one, four) = (run(1), run(4));
    assert!(lent.widest() > 1 && one == four);
}

struct Costed(usize, rspool::Dispatch);
impl rspool::Pool for Costed {
    fn threads(&self) -> usize {
        self.0
    }
    fn dispatch(&self) -> rspool::Dispatch {
        self.1.clone()
    }
    fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        rspool::Pool::run(&crate::parallel::FreeTestPool::new(self.0), n, f)
    }
}

#[test]
fn klu_times_the_first_way_only_after_a_successful_warmup() {
    let c = Complex::new;
    let a = grid2d_general(
        10,
        c(5.0, 0.25),
        c(-1.0, 0.0),
        c(-1.0, 0.0),
        c(-1.0, 0.0),
        c(-1.0, 0.0),
    );
    let b = vec![c(1.0, -0.5); a.n];
    let mut solver = KluSolver::factor(&a, &Settings::default()).unwrap();
    let zeros = vec![c(0.0, 0.0); a.nnz()];
    for width in [4, 2] {
        let pool = std::sync::Arc::new(crate::parallel::FreeTestPool::new(width));
        rspool::install(pool, || {
            assert!(matches!(
                solver.refactor_values(&zeros),
                Err(RslabError::SingularBasis { .. })
            ));
            solver.refactor(&a).unwrap();
            let first = solver.factors.tuned.current.unwrap();
            assert!(resid(&a, &solver.solve(&b).unwrap(), &b) <= solve_backward_error(a.n, UC64));

            solver.refactor_values(&a.values).unwrap();
            assert_eq!(solver.factors.tuned.current, Some(first));
            solver.refactor(&a).unwrap();
            assert_ne!(solver.factors.tuned.current, Some(first));
        });
    }
}

#[test]
fn klu_parallel_replays_blocks_and_pool_costs() {
    use rspool::{install, Dispatch};

    let (a, b) = grid_cd(32);
    let mut s_seq = KluSolver::factor(&a, &Settings::default()).unwrap();
    let mut s_par = KluSolver::factor(&a, &Settings::default()).unwrap();
    assert!(matches!(&s_par.factors.plan.blocks[..], [bp] if bp.block == 0));
    let mut a2 = a.clone();
    for (k, v) in a2.values.iter_mut().enumerate() {
        *v += 1e-3 * ((k % 11) as f64 - 5.0);
    }
    s_seq.refactor(&a2).unwrap();
    let same = |s: &KluSolver<f64>| {
        assert_eq!(
            (
                &s_seq.factors.l_val,
                &s_seq.factors.u_val,
                &s_seq.factors.udiag
            ),
            (&s.factors.l_val, &s.factors.u_val, &s.factors.udiag)
        );
    };
    let lent: std::sync::Arc<dyn rspool::Pool> =
        std::sync::Arc::new(crate::parallel::FreeTestPool::new(4));
    let mut tried = Vec::new();
    for _ in 0..8 {
        install(lent.clone(), || s_par.refactor(&a2)).unwrap();
        tried.push(s_par.factors.modes[0]);
        same(&s_par);
    }
    assert!(tried.contains(&Mode::Levels) && tried.contains(&Mode::Pipelined(4)));
    for mode in [Mode::Levels, Mode::Pipelined(4)] {
        s_par.factors.plan.forced = Some(mode);
        install(lent.clone(), || s_par.refactor(&a2)).unwrap();
        same(&s_par);
    }
    assert!(resid(&a2, &s_par.solve(&b).unwrap(), &b) <= solve_backward_error(a2.n, U64));

    let on_cost =
        |d: Dispatch| -> std::sync::Arc<dyn rspool::Pool> { std::sync::Arc::new(Costed(4, d)) };
    let cas = cascaded(4000, 6, 9);
    let sym = KluSymbolic::analyze(&cas, &Settings::default()).unwrap();
    let wide = || sym.parallel_blocks::<f64>();
    assert!(sym.block_ptr().len() > 4);
    assert!(install(on_cost(Dispatch::free(4)), wide));
    assert!(!install(on_cost(Dispatch::never()), wide));
    assert!(!install(on_cost(Dispatch::new(vec![1e12; 5])), wide));

    let mut sc = KluSolver::factor(&a, &Settings::default()).unwrap();
    for _ in 0..3 {
        install(on_cost(Dispatch::new(vec![1e12; 5])), || sc.refactor(&a)).unwrap();
        assert_eq!(sc.factors.modes[..], [Mode::Serial]);
    }
    assert!(sc.factors.tuned.ways.is_empty());
    let two: std::sync::Arc<dyn rspool::Pool> = std::sync::Arc::new(Costed(2, Dispatch::free(2)));
    install(two, || sc.refactor(&a)).unwrap();
    assert!(!sc.factors.tuned.ways.is_empty());

    let mut p1 = sym.factor(&cas, &Settings::default()).unwrap();
    let pool = std::sync::Arc::new(crate::parallel::FreeTestPool::new(4));
    let mut p2 = install(pool.clone(), || sym.factor(&cas, &Settings::default())).unwrap();
    assert!(pool.widest() > 1 && p2.factors.block_ptr.len() > 2);
    assert_eq!(
        (
            &p1.factors.l_rowidx,
            &p1.factors.u_rowidx,
            &p1.factors.row_perm,
            &p1.factors.input_rows,
            &p1.factors.scatter_target
        ),
        (
            &p2.factors.l_rowidx,
            &p2.factors.u_rowidx,
            &p2.factors.row_perm,
            &p2.factors.input_rows,
            &p2.factors.scatter_target
        )
    );
    assert_eq!(
        (
            bits(&p1.factors.l_val),
            bits(&p1.factors.u_val),
            bits(&p1.factors.udiag)
        ),
        (
            bits(&p2.factors.l_val),
            bits(&p2.factors.u_val),
            bits(&p2.factors.udiag)
        )
    );
    let bc: Vec<f64> = (0..cas.n).map(|i| (i % 5) as f64 - 2.0).collect();
    assert_eq!(bits(&p1.solve(&bc).unwrap()), bits(&p2.solve(&bc).unwrap()));
    let cas2 = GeneralCsc {
        values: cas.values.iter().map(|&v| v * 1.25).collect(),
        ..cas
    };
    p1.refactor(&cas2).unwrap();
    p2.refactor(&cas2).unwrap();
    assert_eq!(bits(&p1.solve(&bc).unwrap()), bits(&p2.solve(&bc).unwrap()));
}

fn check_exported_factors<T: Scalar>(a: &GeneralCsc<T>, s: &Settings, x: &[T], u_round: f64) {
    let solver = KluSolver::factor(a, s).unwrap();
    let (l, u, f) = (solver.l_matrix(), solver.u_matrix(), solver.f_matrix());
    let bp = solver.block_ptr();
    let block = |i: usize| bp.partition_point(|&b| b <= i) - 1;
    for (m, name) in [(&l, "L"), (&u, "U"), (&f, "F")] {
        m.validate().unwrap();
        for j in 0..m.n {
            for &i in &m.row_idx[m.col_ptr[j]..m.col_ptr[j + 1]] {
                let inside = match name {
                    "L" => i >= j && block(i) == block(j),
                    "U" => i <= j && block(i) == block(j),
                    _ => block(i) < block(j),
                };
                assert!(inside, "{name} entry ({i}, {j}) out of place");
            }
        }
    }
    assert!((0..l.n).all(|j| l.row_idx[l.col_ptr[j]] == j && l.values[l.col_ptr[j]] == T::one()));
    let n = a.n;
    let (mut ux, mut lux, mut fx, mut xc, mut ax) = (
        vec![T::zero(); n],
        vec![T::zero(); n],
        vec![T::zero(); n],
        vec![T::zero(); n],
        vec![T::zero(); n],
    );
    u.matvec(x, &mut ux);
    l.matvec(&ux, &mut lux);
    f.matvec(x, &mut fx);
    for (k, &c) in solver.col_perm().iter().enumerate() {
        xc[c] = x[k];
    }
    a.matvec(&xc, &mut ax);
    let (mut ux_abs, mut lux_abs, mut fx_abs, mut ax_abs) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    u.apply_abs(x, &mut ux_abs);
    let ux_mag: Vec<T> = ux_abs.iter().map(|&v| T::from_real(v)).collect();
    l.apply_abs(&ux_mag, &mut lux_abs);
    f.apply_abs(x, &mut fx_abs);
    a.apply_abs(&xc, &mut ax_abs);
    let rs = solver.row_scale();
    for (k, &r) in solver.row_perm().iter().enumerate() {
        let scale = lux_abs[k] + fx_abs[k] + rs[r] * ax_abs[r];
        let diff = (lux[k] + fx[k] - ax[r] * T::from_real(rs[r])).magnitude();
        assert!(diff <= factor_product(n, u_round) * scale, "row {k}");
    }
}

#[test]
fn exported_factors_reproduce_real_and_complex_matrices() {
    for (seed, scaling) in [
        (10, ScalingStrategy::RowMax),
        (20, ScalingStrategy::Identity),
    ] {
        let a = cascaded(60, 4, seed);
        let mut rng = Rng::new(seed | 99);
        let x: Vec<f64> = (0..a.n).map(|_| rng.range(-0.5, 0.5)).collect();
        check_exported_factors(&a, &Settings::default().with_scaling(scaling), &x, U64);
    }
    let ar = cascaded(60, 4, 40);
    let ac = GeneralCsc {
        n: ar.n,
        col_ptr: ar.col_ptr,
        row_idx: ar.row_idx,
        values: ar
            .values
            .iter()
            .enumerate()
            .map(|(k, &v)| Complex::new(v, 0.3 * v * ((k % 3) as f64 - 1.0)))
            .collect(),
    };
    let xc: Vec<Complex<f64>> = (0..ac.n)
        .map(|i| Complex::new(i as f64 * 0.1, 1.0 - i as f64 * 0.02))
        .collect();
    check_exported_factors(&ac, &Settings::default(), &xc, UC64);
}

#[test]
fn klu_wide_panel_parallel_solve() {
    use crate::constants::{DENSE_LU_BLOCK, GEMM_PIECE_MIN_COLS};
    check_wide_panel(48);
    check_wide_panel(DENSE_LU_BLOCK + 2 * GEMM_PIECE_MIN_COLS + 1);
}

fn check_wide_panel(n: usize) {
    use rspool::install;

    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..n {
        for i in 0..n {
            r.push(i);
            c.push(j);
            v.push(if i == j {
                (2 * n) as f64 + (j % 5) as f64
            } else {
                ((i * 7 + j * 11) % 13) as f64 / 13.0 - 0.5
            });
        }
    }
    let dense_a = GeneralCsc::from_triplets(n, &r, &c, &v).unwrap();
    let dense_a2 = perturb_values(&dense_a);
    let mut seq = KluSolver::factor(&dense_a, &Settings::default()).unwrap();
    let mut par = seq.clone();
    assert!(seq.factors.plan.blocks[0].has_wide);
    seq.refactor(&dense_a2).unwrap();
    let pool: std::sync::Arc<dyn rspool::Pool> =
        std::sync::Arc::new(crate::parallel::FreeTestPool::new(4));
    for mode in [Mode::Levels, Mode::Pipelined(4)] {
        par.factors.plan.forced = Some(mode);
        install(pool.clone(), || par.refactor(&dense_a2)).unwrap();
        assert_eq!(
            (&seq.factors.l_val, &seq.factors.u_val, &seq.factors.udiag),
            (&par.factors.l_val, &par.factors.u_val, &par.factors.udiag)
        );
    }
    let b9: Vec<f64> = (0..n * 9).map(|k| ((k * 5) % 17) as f64 - 8.0).collect();
    let x9_seq = seq.solve_many(&b9, 9).unwrap();
    let x9_par = install(pool.clone(), || par.solve_many(&b9, 9).unwrap());
    assert_eq!(x9_seq, x9_par);
    for col in 0..9 {
        let xc = seq.solve(&b9[col * n..(col + 1) * n]).unwrap();
        assert_eq!(&x9_seq[col * n..(col + 1) * n], &xc[..]);
        assert!(resid(&dense_a2, &xc, &b9[col * n..(col + 1) * n]) <= solve_backward_error(n, U64));
    }
    let mut sing = dense_a.clone();
    for k in sing.col_ptr[0]..sing.col_ptr[1] {
        sing.values[k] = 0.0;
    }
    assert!(matches!(
        par.refactor(&sing),
        Err(RslabError::SingularBasis { .. })
    ));
}

#[test]
fn klu_parallel_solve_btf_levels() {
    use rspool::install;

    let pool = std::sync::Arc::new(crate::parallel::FreeTestPool::new(4));
    let parts = [grid_cd(10).0, grid_cd(10).0, grid_cd(10).0, grid_cd(10).0];
    let (mut br, mut bc, mut bv) = (Vec::new(), Vec::new(), Vec::new());
    let mut off = 0;
    for p in &parts {
        for j in 0..p.n {
            for e in p.col_ptr[j]..p.col_ptr[j + 1] {
                br.push(off + p.row_idx[e]);
                bc.push(off + j);
                bv.push(p.values[e]);
            }
        }
        off += p.n;
    }
    let indep = GeneralCsc::from_triplets(off, &br, &bc, &bv).unwrap();
    let ind_s = KluSolver::factor(&indep, &Settings::default()).unwrap();
    assert!(ind_s.factors.btf_solve.is_active());
    let bi: Vec<f64> = (0..off).map(|i| ((i * 3) % 11) as f64 - 5.0).collect();
    let xi_seq = ind_s.solve(&bi).unwrap();
    let xi_par = install(pool.clone(), || ind_s.solve(&bi).unwrap());
    assert_eq!(xi_seq, xi_par);
    assert!(resid(&indep, &xi_par, &bi) <= solve_backward_error(off, U64));

    let (ga, gb) = grid_cd(32);
    let mut gs = KluSolver::factor(&ga, &Settings::default()).unwrap();
    let f = &gs.factors;
    if let Some(tree) = solve_plan::SolveTree::build_block_for_test(
        0,
        (f.block_ptr[0], f.block_ptr[1]),
        (&f.l_colptr, &f.l_rowidx),
        (&f.u_colptr, &f.u_rowidx),
        (&f.sn_last, &f.u_sn_first),
    ) {
        gs.factors.solve_trees.push(tree);
        let xg1 = gs.solve(&gb).unwrap();
        let xg4 = install(pool.clone(), || gs.solve(&gb).unwrap());
        assert_eq!(xg1, xg4);
        assert!(resid(&ga, &xg4, &gb) <= solve_backward_error(ga.n, U64));
        let gm: Vec<f64> = (0..ga.n * 8).map(|k| ((k * 7) % 13) as f64 - 6.0).collect();
        let xm1 = gs.solve_many(&gm, 8).unwrap();
        let xm4 = install(pool.clone(), || gs.solve_many(&gm, 8).unwrap());
        assert_eq!(xm1, xm4);
        for col in 0..8 {
            let xc = gs.solve(&gm[col * ga.n..(col + 1) * ga.n]).unwrap();
            assert_eq!(&xm4[col * ga.n..(col + 1) * ga.n], &xc[..]);
        }
    }
}

#[test]
fn klu_refuses_to_solve_after_failed_refactor_until_refactored() {
    let (a, b) = grid_cd(6);
    let mut solver = KluSolver::factor(&a, &Settings::default()).unwrap();
    let x_ok = solver.solve(&b).unwrap();
    assert!(resid(&a, &x_ok, &b) <= solve_backward_error(a.n, U64));

    let mut singular = a.clone();
    for k in singular.col_ptr[0]..singular.col_ptr[1] {
        singular.values[k] = 0.0;
    }
    assert!(matches!(
        solver.refactor(&singular),
        Err(RslabError::SingularBasis { .. })
    ));
    assert!(matches!(solver.solve(&b), Err(RslabError::InvalidInput(_))));
    assert!(matches!(
        solver.solve_transpose(&b),
        Err(RslabError::InvalidInput(_))
    ));
    assert!(matches!(solver.log_det(), Err(RslabError::InvalidInput(_))));
    assert!(solver.diagnostics().numeric.min_pivot.is_none());

    solver.refactor(&a).unwrap();
    let x_recovered = solver.solve(&b).unwrap();
    assert!(resid(&a, &x_recovered, &b) <= solve_backward_error(a.n, U64));
    assert!(solver.diagnostics().numeric.min_pivot.is_some());
}

#[test]
fn klu_heap_bytes_counts_refactor_scratch_and_symbolic_fill() {
    let (a, _) = grid_cd(24);
    let opts = Settings::default();
    let sym = KluSymbolic::analyze(&a, &opts).unwrap();
    let sym_before = sym.heap_bytes();
    let plan = sym.memory_plan::<f64>(&opts, 1);
    assert!(sym.heap_bytes() > sym_before);
    assert_eq!(plan.analysis_bytes, sym.heap_bytes());

    let mut solver = sym.factor(&a, &opts).unwrap();
    let factor_only = solver.heap_bytes();
    assert!(plan.factor_bytes >= factor_only);

    solver.refactor(&a).unwrap();
    let after_serial_refactor = solver.heap_bytes();
    assert!(after_serial_refactor > factor_only);

    let pool: std::sync::Arc<dyn rspool::Pool> =
        std::sync::Arc::new(crate::parallel::FreeTestPool::new(4));
    for _ in 0..4 {
        rspool::install(pool.clone(), || solver.refactor(&a)).unwrap();
    }
    let after_par_refactor = solver.heap_bytes();
    assert!(after_par_refactor >= after_serial_refactor);
    assert!(solver.clone().heap_bytes() < after_par_refactor);
}

// Two independent dense leaves feed a common separator. The first couples
// to every separator column, the second to overlapping, unequal subsets.
// Both update the rows below the separator. Fix the ordering so this test
// exercises those dependencies independently of the ordering heuristic.
fn check_panel_updates<T: Scalar>(u_round: f64) {
    use crate::constants::LU_PANEL_NB;
    use crate::parallel::FreeTestPool;
    let w = LU_PANEL_NB + 1;
    let n = 4 * w;
    let mut rng = Rng::new(97);
    let mut a = GeneralCsc {
        n,
        col_ptr: vec![0],
        row_idx: Vec::new(),
        values: Vec::new(),
    };
    for j in 0..n {
        for i in 0..n {
            let present = match (i / w, j / w) {
                (r, c) if r == c => true,
                (0, 2) | (2, 0) | (2, 1) | (2, 3) | (3, 2) => true,
                (1, 2) => i % w >= j % 3,
                (3, 0 | 1) => i % 2 == 0,
                _ => false,
            };
            if present {
                a.row_idx.push(i);
                a.values.push(if i == j {
                    T::from_real(n as f64)
                } else {
                    T::from_parts(rng.range(-0.5, 0.5), rng.range(-0.5, 0.5))
                });
            }
        }
        a.col_ptr.push(a.values.len());
    }
    let settings = Settings::default().with_matching(false);
    let mut sym = KluSymbolic::analyze(&a, &settings).unwrap();
    assert_eq!(sym.n_blocks(), 1);
    sym.second = None;
    sym.col_perm = (0..n).collect();
    sym.pre_row_perm = sym.col_perm.clone();
    (sym.pat_col_ptr, sym.pat_row_idx) =
        symbolic::stored_pattern(&a, &sym.pre_row_perm, &sym.col_perm);
    sym.fill = Default::default();
    let base = sym.factor(&a, &settings).unwrap();
    assert!(base.factors.sn_last[2 * w] as usize + 1 >= 3 * w);
    let pool = std::sync::Arc::new(FreeTestPool::new(4));
    let b: Vec<_> = (0..n)
        .map(|_| T::from_parts(rng.range(-1., 1.), rng.range(-1., 1.)))
        .collect();
    let tol = solve_backward_error(n, u_round);
    let mut changed = a.clone();
    for x in &mut changed.values {
        *x = T::from_real(rng.range(0.9, 1.1)) * *x;
    }
    let mut singular = changed.clone();
    let col = 2 * w + w / 2;
    singular.values[a.col_ptr[col]..a.col_ptr[col + 1]].fill(T::zero());
    for mode in [Mode::Serial, Mode::Levels, Mode::Pipelined(4)] {
        let mut f = base.clone();
        f.factors.plan.forced = Some(mode);
        rspool::install(pool.clone(), || {
            for (mat, fails) in [(&changed, false), (&singular, true), (&a, false)] {
                let result = f.refactor_values(&mat.values);
                if fails {
                    assert!(matches!(result, Err(RslabError::SingularBasis { .. })));
                    assert!(f.solve(&b).is_err());
                    continue;
                }
                result.unwrap();
                assert!(resid(mat, &f.solve(&b).unwrap(), &b) <= tol);
                assert!(resid_t(mat, &f.solve_transpose(&b).unwrap(), &b) <= tol);
            }
        });
    }
}

#[test]
fn klu_panel_updates_with_ragged_external_columns() {
    check_panel_updates::<f64>(U64);
    check_panel_updates::<Complex<f64>>(UC64);
}
