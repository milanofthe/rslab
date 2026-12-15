#[test]
fn klu_matching_keeps_fill_at_the_symbolic_estimate() {
    let m = 40usize;
    let n = m * m;
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for j in 0..n {
        let (x, y) = (j % m, j / m);
        let rs = |i: usize| 10f64.powi(((i * 7919) % 13) as i32 - 6);
        let mut push = |i: usize, v: f64| cols[j].push(((i + 17) % n, v * rs(i)));
        push(j, 4.0);
        if x > 0 {
            push(j - 1, -1.4);
        }
        if x + 1 < m {
            push(j + 1, -0.6);
        }
        if y > 0 {
            push(j - m, -1.0);
        }
        if y + 1 < m {
            push(j + m, -1.0);
        }
    }
    let (mut col_ptr, mut row_idx, mut values) = (vec![0usize], Vec::new(), Vec::new());
    for c in &mut cols {
        c.sort_by_key(|e| e.0);
        for &(r, v) in c.iter() {
            row_idx.push(r);
            values.push(v);
        }
        col_ptr.push(row_idx.len());
    }
    let a = GeneralCsc {
        n,
        col_ptr,
        row_idx,
        values,
    };
    let b: Vec<f64> = (0..n).map(|i| ((i * 31) % 17) as f64 - 8.0).collect();
    let with = Settings::default();
    let sym = KluSymbolic::analyze(&a, &with).unwrap();
    let s = sym.factor(&a, &with).unwrap();
    assert_eq!(
        s.factor_nnz(),
        kept(&sym, &s, &a).symbolic_factor_nnz(),
        "no pivot-induced fill"
    );
    assert!(s.factor_nnz() <= sym.symbolic_factor_nnz());
    let x = s.solve(&b).unwrap();
    let omega = componentwise(&a, &x, &b);
    assert!(
        omega <= solve_backward_error(n, U64),
        "backward error {omega}"
    );
    let without = Settings::default().with_matching(false);
    let s0 = KluSolver::factor(&a, &without).unwrap();
    assert!(
        s0.factor_nnz() > s.factor_nnz(),
        "structural transversal fills more"
    );
}
use super::*;
use crate::numeric::lu::LuSolver;
use crate::numeric::settings::Settings;
use crate::refine::RefineOperator;
use crate::rng::Rng;
use crate::test_constants::{
    factor_product, fixed_refinement, forward_error, recomputed_residual, solve_backward_error,
    varah_condition, U64, UC64,
};
use num_complex::Complex;

fn resid<T: Scalar>(a: &GeneralCsc<T>, x: &[T], b: &[T]) -> f64 {
    let mut ax = vec![T::zero(); a.n];
    a.matvec(x, &mut ax);
    let inf = |v: &mut dyn Iterator<Item = f64>| v.fold(0.0, f64::max);
    let num = inf(&mut b.iter().zip(&ax).map(|(&bi, &axi)| (bi - axi).magnitude()));
    let ones = vec![T::one(); a.n];
    let mut rows = vec![0.0; a.n];
    a.apply_abs(&ones, &mut rows);
    let x_norm = inf(&mut x.iter().map(|v| v.magnitude()));
    let b_norm = inf(&mut b.iter().map(|v| v.magnitude()));
    num / (inf(&mut rows.into_iter()) * x_norm + b_norm)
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

fn entries(a: &GeneralCsc<f64>) -> impl Iterator<Item = (usize, usize, f64)> + '_ {
    (0..a.n).flat_map(move |j| {
        (a.col_ptr[j]..a.col_ptr[j + 1]).map(move |k| (a.row_idx[k], j, a.values[k].abs()))
    })
}

fn solution_gap(a: &GeneralCsc<f64>, x: &[f64]) -> f64 {
    let fe = forward_error(
        varah_condition(a.n, entries(a)),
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
        let base = if j < half { 0 } else { half };
        let span = if j < half { half } else { n - half };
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

#[test]
fn klu_offdiagonal_pivot_reassigns_diagonal() {
    let n = 900;
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..n {
        for t in [1usize, 2] {
            r.push((j + t) % n);
            c.push(j);
            v.push(1.0);
        }
        let tiny = j % 21 == 5;
        assert!(!tiny || j % 3 == 2);
        r.push(j);
        c.push(j);
        v.push(if tiny { 1e-9 } else { 4.0 });
        if tiny {
            r.push(j + 1);
            c.push(j);
            v.push(10.0);
            r.push(j);
            c.push(j + 1);
            v.push(0.3);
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
    let a = GeneralCsc::from_triplets(n, &r, &c, &v).unwrap();
    let sym = KluSymbolic::analyze(&a, &Settings::default()).unwrap();
    let f = sym.factor(&a, &Settings::default()).unwrap();
    assert!(
        (f.factor_nnz() as f64) < 1.5 * sym.symbolic_factor_nnz() as f64,
        "off-diagonal pivots cascaded: fill {} vs symbolic {}",
        f.factor_nnz(),
        sym.symbolic_factor_nnz()
    );
    let b: Vec<f64> = (0..n).map(|i| ((i * 7) % 13) as f64 - 6.0).collect();
    let x = f.solve(&b).unwrap();
    assert!(
        resid(&a, &x, &b) <= solve_backward_error(n, U64),
        "residual {}",
        resid(&a, &x, &b)
    );
}

#[test]
fn klu_solves_circuit_like_and_matches_lu() {
    let a = circuit_like(200, 42);
    let b: Vec<f64> = (0..200).map(|i| (i % 11) as f64 - 5.0).collect();
    let s = KluSolver::factor(&a, &Settings::default()).unwrap();
    assert!(s.n_blocks() >= 2, "bridge structure must be reducible");
    let x = s.solve(&b).unwrap();
    assert!(
        resid(&a, &x, &b) <= solve_backward_error(a.n, U64),
        "residual {}",
        resid(&a, &x, &b)
    );
    let f = LuSolver::factor(&a, &Settings::default()).unwrap();
    let xr = f.solve(&b).unwrap();
    let diff = x
        .iter()
        .zip(&xr)
        .map(|(&p, &q)| (p - q).abs())
        .fold(0.0, f64::max);
    assert!(diff <= solution_gap(&a, &x), "klu vs lu differ by {diff}");
}

#[test]
fn klu_complex_small_diagonal_pivots() {
    let c = |re, im| Complex::new(re, im);
    let m = 6;
    let n = m * m;
    let (mut rr, mut cc, mut vv) = (Vec::new(), Vec::new(), Vec::new());
    let idx = |a: usize, b: usize| a * m + b;
    for a in 0..m {
        for b in 0..m {
            let p = idx(a, b);
            rr.push(p);
            cc.push(p);
            vv.push(c(0.3, 0.05));
            if b + 1 < m {
                let q = idx(a, b + 1);
                rr.push(p);
                cc.push(q);
                vv.push(c(2.0, 0.3));
                rr.push(q);
                cc.push(p);
                vv.push(c(1.5, -0.2));
            }
            if a + 1 < m {
                let q = idx(a + 1, b);
                rr.push(p);
                cc.push(q);
                vv.push(c(1.8, 0.1));
                rr.push(q);
                cc.push(p);
                vv.push(c(2.2, 0.4));
            }
        }
    }
    let a = GeneralCsc::<Complex<f64>>::from_triplets(n, &rr, &cc, &vv).unwrap();
    let b: Vec<Complex<f64>> = (0..n).map(|i| c((i % 5) as f64 - 2.0, 1.0)).collect();
    let s = KluSolver::factor(&a, &Settings::default()).unwrap();
    let x = s.solve(&b).unwrap();
    assert!(
        resid(&a, &x, &b) <= solve_backward_error(n, UC64),
        "residual {}",
        resid(&a, &x, &b)
    );
}

#[test]
fn klu_lower_triangular_needs_no_fill() {
    let n = 50;
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        r.push(i);
        c.push(i);
        v.push(2.0 + (i % 3) as f64);
        if i + 1 < n {
            r.push(i + 1);
            c.push(i);
            v.push(-1.0);
        }
    }
    let a = GeneralCsc::<f64>::from_triplets(n, &r, &c, &v).unwrap();
    let s = KluSolver::factor(&a, &Settings::default()).unwrap();
    assert_eq!(s.n_blocks(), n);
    assert_eq!(s.factor_nnz(), 2 * n - 1);
    let b: Vec<f64> = (0..n).map(|i| i as f64 - 7.0).collect();
    let x = s.solve(&b).unwrap();
    assert!(resid(&a, &x, &b) <= solve_backward_error(n, U64));
}

#[test]
fn klu_structurally_singular_detected() {
    let a = GeneralCsc::<f64>::from_triplets(3, &[0, 1, 0], &[0, 1, 2], &[1.0, 1.0, 5.0]).unwrap();
    match KluSymbolic::analyze(&a, &Settings::default()) {
        Err(RslabError::StructurallySingular) => {}
        other => panic!("expected StructurallySingular, got {other:?}"),
    }
}

#[test]
fn klu_numerically_singular_detected() {
    let a =
        GeneralCsc::<f64>::from_triplets(2, &[0, 1, 0, 1], &[0, 0, 1, 1], &[1.0, 2.0, 2.0, 4.0])
            .unwrap();
    match KluSolver::factor(&a, &Settings::default()) {
        Err(RslabError::SingularBasis { .. }) => {}
        other => panic!("expected SingularBasis, got {other:?}"),
    }
}

#[test]
fn klu_factor_is_bit_deterministic() {
    let a = circuit_like(150, 7);
    let s1 = KluSolver::factor(&a, &Settings::default()).unwrap();
    let s2 = KluSolver::factor(&a, &Settings::default()).unwrap();
    assert_eq!(s1.factors.l_val, s2.factors.l_val);
    assert_eq!(s1.factors.u_val, s2.factors.u_val);
    assert_eq!(s1.factors.udiag, s2.factors.udiag);
    assert_eq!(s1.factors.row_perm, s2.factors.row_perm);
    let b: Vec<f64> = (0..150).map(|i| (i % 13) as f64).collect();
    assert_eq!(s1.solve(&b).unwrap(), s2.solve(&b).unwrap());
}

#[test]
fn klu_refactor_replays_and_matches_fresh_factor() {
    let a = circuit_like(150, 99);
    let mut s = KluSolver::factor(&a, &Settings::default()).unwrap();

    s.refactor(&a).unwrap();
    let b0: Vec<f64> = (0..a.n).map(|i| (i % 7) as f64 - 3.0).collect();
    let x0 = s.solve(&b0).unwrap();
    assert!(
        resid(&a, &x0, &b0) <= solve_backward_error(a.n, U64),
        "replay residual {}",
        resid(&a, &x0, &b0)
    );

    let a2 = GeneralCsc::from_triplets(
        a.n,
        &{
            let mut rows = Vec::new();
            for j in 0..a.n {
                for k in a.col_ptr[j]..a.col_ptr[j + 1] {
                    rows.push(a.row_idx[k]);
                }
            }
            rows
        },
        &{
            let mut cols = Vec::new();
            for j in 0..a.n {
                for _ in a.col_ptr[j]..a.col_ptr[j + 1] {
                    cols.push(j);
                }
            }
            cols
        },
        &a.values
            .iter()
            .enumerate()
            .map(|(k, &v)| v * (1.0 + 0.01 * ((k % 17) as f64)))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    s.refactor(&a2).unwrap();
    let b: Vec<f64> = (0..a.n).map(|i| (i % 9) as f64 - 4.0).collect();
    let x = s.solve(&b).unwrap();
    assert!(
        resid(&a2, &x, &b) <= solve_backward_error(a.n, U64),
        "refactor residual {}",
        resid(&a2, &x, &b)
    );
}

fn grid_cd(m: usize) -> (GeneralCsc<f64>, Vec<f64>) {
    let n = m * m;
    let idx = |i: usize, j: usize| i * m + j;
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..m {
        for j in 0..m {
            let p = idx(i, j);
            r.push(p);
            c.push(p);
            v.push(4.0 + 0.01 * (p % 7) as f64);
            let mut off = |q: usize, w: f64| {
                r.push(q);
                c.push(p);
                v.push(w);
            };
            if i > 0 {
                off(idx(i - 1, j), -1.2);
            }
            if i + 1 < m {
                off(idx(i + 1, j), -0.8);
            }
            if j > 0 {
                off(idx(i, j - 1), -1.1);
            }
            if j + 1 < m {
                off(idx(i, j + 1), -0.9);
            }
        }
    }
    let a = GeneralCsc::from_triplets(n, &r, &c, &v).unwrap();
    let b: Vec<f64> = (0..n).map(|i| (i % 5) as f64 - 2.0).collect();
    (a, b)
}

#[test]
fn klu_estimate_bounds_the_symbolic_fill() {
    let settings = Settings::default();
    let (grid, _) = grid_cd(30);
    let g = KluSymbolic::analyze(&grid, &settings).unwrap();
    assert_eq!(g.estimated_factor_nnz(), g.symbolic_factor_nnz());
    let circuit = circuit_like(400, 7);
    let c = KluSymbolic::analyze(&circuit, &settings).unwrap();
    assert!(c.estimated_factor_nnz() >= c.symbolic_factor_nnz());
    let n = 50;
    let (mut r, mut cl, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        r.push(i);
        cl.push(i);
        v.push(4.0);
        if i + 1 < n {
            r.extend([i, i + 1]);
            cl.extend([i + 1, i]);
            v.extend([-1.0, -1.0]);
        }
    }
    let chain = GeneralCsc::from_triplets(n, &r, &cl, &v).unwrap();
    let s = KluSymbolic::analyze(&chain, &settings).unwrap();
    assert_eq!(s.estimated_factor_nnz(), 3 * n - 2);
    assert_eq!(s.estimated_flops(), 2 * (n as u64 - 1));
}

fn chain(n: usize) -> GeneralCsc<f64> {
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        r.push(i);
        c.push(i);
        v.push(4.0 + 0.1 * (i % 3) as f64);
        if i + 1 < n {
            r.extend([i, i + 1]);
            c.extend([i + 1, i]);
            v.extend([-1.0, -0.7]);
        }
    }
    GeneralCsc::from_triplets(n, &r, &c, &v).unwrap()
}

// The parts as the diagonal blocks of one block upper triangular matrix,
// each coupled to the one before it by an entry above the diagonal blocks.
fn stacked(parts: &[GeneralCsc<f64>]) -> GeneralCsc<f64> {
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

// The analysis with one of its orders on every block.
fn forced(sym: &KluSymbolic, second: bool) -> KluSymbolic {
    let mut s = sym.clone();
    if let Some(o) = s.second.take().filter(|_| second) {
        s.pre_row_perm = o.pre_row_perm;
        s.col_perm = o.col_perm;
    }
    s
}

// The analysis of the orders that the factor `f` kept, without a second
// order: its fill is the static fill of the factor's own orders.
fn kept(sym: &KluSymbolic, f: &KluSolver<f64>, a: &GeneralCsc<f64>) -> KluSymbolic {
    let mut k = forced(sym, false);
    if let Some(second) = &sym.second {
        for b in (0..sym.n_blocks()).filter(|&b| second.contested[b]) {
            let (bs, be) = (sym.block_ptr[b], sym.block_ptr[b + 1]);
            if f.factors.col_perm[bs..be] == second.col_perm[bs..be] {
                k.pre_row_perm[bs..be].copy_from_slice(&second.pre_row_perm[bs..be]);
                k.col_perm[bs..be].copy_from_slice(&second.col_perm[bs..be]);
            }
        }
    }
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

// The values and the rows of `L` and `U` and the off-block values of
// block `b`, each by the factor's own column pointers.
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

#[test]
fn klu_contested_blocks_keep_the_order_read_with_fewer_accesses() {
    let s = Settings::default();
    let a = stacked(&[
        grid_cd(40).0,
        chain(30),
        grid_cd(12).0,
        circuit_like(400, 7),
        grid_cd(20).0,
    ]);
    let sym = KluSymbolic::analyze(&a, &s).unwrap();
    let second = sym.second.as_ref().expect("a contested block");
    let f = sym.factor(&a, &s).unwrap();
    let first_f = forced(&sym, false).factor(&a, &s).unwrap();
    let second_f = forced(&sym, true).factor(&a, &s).unwrap();
    let (mut contested, mut other) = (0, 0);
    for b in 0..sym.n_blocks() {
        let (bs, be) = (sym.block_ptr[b], sym.block_ptr[b + 1]);
        let kept = &f.factors.col_perm[bs..be];
        if second.contested[b] {
            assert_ne!(sym.col_perm[bs..be], second.col_perm[bs..be]);
            let (x1, x2) = (block_accesses(&first_f, b), block_accesses(&second_f, b));
            let (expect, like) = match x2 < x1 {
                true => (&second.col_perm[bs..be], &second_f),
                false => (&sym.col_perm[bs..be], &first_f),
            };
            assert_eq!(kept, expect, "block {b}: {x1} and {x2} accesses");
            assert_eq!(block_accesses(&f, b), x1.min(x2), "block {b}");
            assert_eq!(block_bits(&f, b), block_bits(like, b), "block {b}");
            contested += 1;
        } else {
            assert_eq!(kept, &sym.col_perm[bs..be], "block {b}: AMD");
            assert_eq!(block_bits(&f, b), block_bits(&first_f, b), "block {b}");
            other += 1;
        }
    }
    assert!(contested > 0 && other > 0, "{contested} and {other} blocks");
}

#[test]
fn klu_copies_keep_the_order_of_their_factor() {
    let s = Settings::default();
    let a = stacked(&[grid_cd(40).0, chain(30), grid_cd(20).0]);
    let sym = KluSymbolic::analyze(&a, &s).unwrap();
    assert!(sym.second.is_some(), "a contested block");
    let f = sym.factor(&a, &s).unwrap();
    let a2 = GeneralCsc {
        values: (a.values.iter().enumerate())
            .map(|(k, &v)| v * (1.0 + 0.05 * (k % 3) as f64))
            .collect(),
        ..a.clone()
    };
    let (mut g, mut h) = (f.clone(), f.clone());
    g.refactor(&a2).unwrap();
    h.refactor(&a2).unwrap();
    for c in [&g, &h] {
        assert_eq!(c.col_perm(), f.col_perm());
        assert_eq!(c.row_perm(), f.row_perm());
    }
    let b: Vec<f64> = (0..a.n).map(|i| (i % 5) as f64 - 2.0).collect();
    assert_eq!(bits(&g.solve(&b).unwrap()), bits(&h.solve(&b).unwrap()));
}

#[test]
fn klu_kept_orders_do_not_depend_on_the_threads() {
    let s = Settings::default();
    let a = stacked(&[
        grid_cd(24).0,
        chain(40),
        grid_cd(20).0,
        circuit_like(300, 3),
        grid_cd(22).0,
        grid_cd(18).0,
    ]);
    let sym = KluSymbolic::analyze(&a, &s).unwrap();
    assert!(sym.second.is_some(), "a contested block");
    let lent = std::sync::Arc::new(crate::parallel::FreeTestPool::new(4));
    let at = |threads: usize| {
        let run = || {
            let mut f = sym.factor(&a, &s).unwrap();
            let b: Vec<f64> = (0..a.n).map(|i| (i % 5) as f64 - 2.0).collect();
            let x = f.solve(&b).unwrap();
            let a2 = GeneralCsc {
                values: a.values.iter().map(|&v| v * 1.25).collect(),
                ..a.clone()
            };
            f.refactor(&a2).unwrap();
            let y = f.solve(&b).unwrap();
            let blocks: Vec<_> = (0..sym.n_blocks()).map(|b| block_bits(&f, b)).collect();
            (f.col_perm().to_vec(), blocks, bits(&x), bits(&y))
        };
        match threads {
            1 => run(),
            _ => rspool::install(lent.clone(), run),
        }
    };
    let (one, four) = (at(1), at(4));
    assert!(lent.widest() > 1, "the blocks factor side by side");
    assert!(one == four, "1 and 4 threads keep the same orders and bits");
}

#[test]
fn klu_parallel_replays_are_bit_identical_to_sequential() {
    let (a, b) = grid_cd(32);
    let mut s_seq = KluSolver::factor(&a, &Settings::default()).unwrap();
    let mut s_par = KluSolver::factor(&a, &Settings::default()).unwrap();
    assert!(
        matches!(&s_par.factors.plan.blocks[..], [bp] if bp.block == 0),
        "the one block is planned"
    );
    let mut a2 = a.clone();
    for (k, v) in a2.values.iter_mut().enumerate() {
        *v += 1e-3 * ((k % 11) as f64 - 5.0);
    }
    s_seq.refactor(&a2).unwrap();
    let same = |s: &KluSolver<f64>, what: &str| {
        assert_eq!(
            s_seq.factors.l_val, s.factors.l_val,
            "{what}: L values differ"
        );
        assert_eq!(
            s_seq.factors.u_val, s.factors.u_val,
            "{what}: U values differ"
        );
        assert_eq!(s_seq.factors.udiag, s.factors.udiag, "{what}: diag differs");
    };
    let lent: std::sync::Arc<dyn rspool::Pool> =
        std::sync::Arc::new(crate::parallel::FreeTestPool::new(4));
    let mut tried = Vec::new();
    for _ in 0..8 {
        rspool::install(lent.clone(), || s_par.refactor(&a2)).unwrap();
        tried.push(s_par.factors.modes[0]);
        same(&s_par, "as measured");
    }
    assert!(
        tried.contains(&Mode::Levels) && tried.contains(&Mode::Pipelined(4)),
        "free sections offer every way, tried {tried:?}"
    );
    s_par.factors.plan.forced = Some(Mode::Levels);
    for _ in 0..2 {
        rspool::install(lent.clone(), || s_par.refactor(&a2)).unwrap();
        same(&s_par, "level by level");
    }
    s_par.factors.plan.forced = Some(Mode::Pipelined(4));
    for _ in 0..2 {
        crate::test_pool::on(4, || s_par.refactor(&a2)).unwrap();
        same(&s_par, "pipelined");
    }
    rspool::install(lent, || s_par.refactor(&a2)).unwrap();
    same(&s_par, "pipelined on a lent pool");

    let x = s_par.solve(&b).unwrap();
    assert!(
        resid(&a2, &x, &b) <= solve_backward_error(a2.n, U64),
        "parallel refactor solve residual"
    );
}

#[test]
fn klu_refactor_rejects_changed_pattern() {
    let a = circuit_like(60, 5);
    let mut s = KluSolver::factor(&a, &Settings::default()).unwrap();
    let (mut rows, mut cols, vals): (Vec<usize>, Vec<usize>, Vec<f64>) = {
        let mut rr = Vec::new();
        let mut cc = Vec::new();
        let mut vv = Vec::new();
        for j in 0..a.n {
            for k in a.col_ptr[j]..a.col_ptr[j + 1] {
                rr.push(a.row_idx[k]);
                cc.push(j);
                vv.push(a.values[k]);
            }
        }
        (rr, cc, vv)
    };
    let moved = rows.iter().zip(&cols).position(|(&r, &c)| r != c).unwrap();
    rows[moved] = (rows[moved] + 1) % a.n;
    cols[moved] = (cols[moved] + 1) % a.n;
    let a2 = GeneralCsc::from_triplets(a.n, &rows, &cols, &vals).unwrap();
    if a2.nnz() != a.nnz() {
        return;
    }
    assert!(s.refactor(&a2).is_err(), "changed pattern must be rejected");
}

fn resid_t<T: Scalar>(a: &GeneralCsc<T>, x: &[T], b: &[T]) -> f64 {
    resid(&a.transpose(), x, b)
}

#[test]
fn klu_solve_transpose_matches_factored_transpose() {
    let a = circuit_like(200, 42);
    let b: Vec<f64> = (0..200).map(|i| ((i * 3) % 13) as f64 - 6.0).collect();
    let s = KluSolver::factor(&a, &Settings::default()).unwrap();
    assert!(s.n_blocks() >= 2, "bridge structure must be reducible");
    let x = s.solve_transpose(&b).unwrap();
    assert!(
        resid_t(&a, &x, &b) <= solve_backward_error(a.n, U64),
        "residual {}",
        resid_t(&a, &x, &b)
    );
    let st = KluSolver::factor(&a.transpose(), &Settings::default()).unwrap();
    let xr = st.solve(&b).unwrap();
    let diff = x
        .iter()
        .zip(&xr)
        .map(|(&p, &q)| (p - q).abs())
        .fold(0.0, f64::max);
    assert!(
        diff <= solution_gap(&a.transpose(), &x),
        "transpose solve vs factored transpose differ by {diff}"
    );
}

#[test]
fn klu_solve_transpose_complex_plain_not_conjugate() {
    let c = |re, im| Complex::new(re, im);
    let m = 6;
    let n = m * m;
    let (mut rr, mut cc, mut vv) = (Vec::new(), Vec::new(), Vec::new());
    let idx = |a: usize, b: usize| a * m + b;
    for a in 0..m {
        for b in 0..m {
            let p = idx(a, b);
            rr.push(p);
            cc.push(p);
            vv.push(c(0.3, 0.05));
            if b + 1 < m {
                let q = idx(a, b + 1);
                rr.push(p);
                cc.push(q);
                vv.push(c(2.0, 0.3));
                rr.push(q);
                cc.push(p);
                vv.push(c(1.5, -0.2));
            }
            if a + 1 < m {
                let q = idx(a + 1, b);
                rr.push(p);
                cc.push(q);
                vv.push(c(1.8, 0.1));
                rr.push(q);
                cc.push(p);
                vv.push(c(2.2, 0.4));
            }
        }
    }
    let a = GeneralCsc::<Complex<f64>>::from_triplets(n, &rr, &cc, &vv).unwrap();
    let b: Vec<Complex<f64>> = (0..n)
        .map(|i| c((i % 5) as f64 - 2.0, (i % 3) as f64))
        .collect();
    let s = KluSolver::factor(&a, &Settings::default()).unwrap();
    let x = s.solve_transpose(&b).unwrap();
    assert!(
        resid_t(&a, &x, &b) <= solve_backward_error(n, UC64),
        "residual {}",
        resid_t(&a, &x, &b)
    );
    let bc: Vec<Complex<f64>> = b.iter().map(|v| v.conj()).collect();
    let xh: Vec<Complex<f64>> = s
        .solve_transpose(&bc)
        .unwrap()
        .iter()
        .map(|v| v.conj())
        .collect();
    let ah = {
        let t = a.transpose();
        GeneralCsc::<Complex<f64>> {
            n: t.n,
            col_ptr: t.col_ptr.clone(),
            row_idx: t.row_idx.clone(),
            values: t.values.iter().map(|v| v.conj()).collect(),
        }
    };
    assert!(resid(&ah, &xh, &b) <= solve_backward_error(n, UC64));
}

#[test]
fn klu_solve_transpose_singleton_blocks_and_options() {
    let n = 50;
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        r.push(i);
        c.push(i);
        v.push(2.0 + (i % 3) as f64);
        if i + 1 < n {
            r.push(i + 1);
            c.push(i);
            v.push(-1.0);
        }
    }
    let tri = GeneralCsc::<f64>::from_triplets(n, &r, &c, &v).unwrap();
    let s = KluSolver::factor(&tri, &Settings::default()).unwrap();
    assert_eq!(s.n_blocks(), n);
    let b: Vec<f64> = (0..n).map(|i| i as f64 - 7.0).collect();
    let x = s.solve_transpose(&b).unwrap();
    assert!(resid_t(&tri, &x, &b) <= solve_backward_error(n, U64));

    let a = circuit_like(100, 21);
    let b: Vec<f64> = (0..a.n).map(|i| (i % 5) as f64 - 2.0).collect();
    for settings in [
        Settings::default(),
        Settings::default().with_scaling(crate::scaling::ScalingStrategy::Identity),
    ] {
        let s = KluSolver::factor(&a, &settings).unwrap();
        let x = s.solve_transpose(&b).unwrap();
        assert!(
            resid_t(&a, &x, &b) <= solve_backward_error(a.n, U64),
            "settings {settings:?}"
        );
    }
}

#[test]
fn klu_solve_transpose_after_refactor() {
    let a = circuit_like(150, 99);
    let mut s = KluSolver::factor(&a, &Settings::default()).unwrap();
    let a2 = {
        let (mut rows, mut cols) = (Vec::new(), Vec::new());
        for j in 0..a.n {
            for k in a.col_ptr[j]..a.col_ptr[j + 1] {
                rows.push(a.row_idx[k]);
                cols.push(j);
            }
        }
        let vals: Vec<f64> = a
            .values
            .iter()
            .enumerate()
            .map(|(k, &v)| v * (1.0 + 0.01 * ((k % 17) as f64)))
            .collect();
        GeneralCsc::from_triplets(a.n, &rows, &cols, &vals).unwrap()
    };
    s.refactor(&a2).unwrap();
    let b: Vec<f64> = (0..a.n).map(|i| (i % 9) as f64 - 4.0).collect();
    let x = s.solve_transpose(&b).unwrap();
    assert!(
        resid_t(&a2, &x, &b) <= solve_backward_error(a2.n, U64),
        "residual {}",
        resid_t(&a2, &x, &b)
    );
}

#[test]
fn klu_solve_transpose_empty_and_dimension_check() {
    let a = GeneralCsc::<f64>::from_triplets(0, &[], &[], &[]).unwrap();
    let s = KluSolver::factor(&a, &Settings::default()).unwrap();
    assert_eq!(s.solve_transpose(&[]).unwrap(), Vec::<f64>::new());
    let a = circuit_like(20, 1);
    let s = KluSolver::factor(&a, &Settings::default()).unwrap();
    assert!(s.solve_transpose(&[0.0; 19]).is_err());
}

#[test]
fn klu_solve_many_matches_single() {
    let a = circuit_like(80, 3);
    let s = KluSolver::factor(&a, &Settings::default()).unwrap();
    let nrhs = 4;
    let b: Vec<f64> = (0..a.n * nrhs).map(|k| (k % 7) as f64 - 3.0).collect();
    let x = s.solve_many(&b, nrhs).unwrap();
    for col in 0..nrhs {
        let bc: Vec<f64> = (0..a.n).map(|i| b[col * a.n + i]).collect();
        let xc = s.solve(&bc).unwrap();
        for i in 0..a.n {
            assert_eq!(x[col * a.n + i], xc[i], "rhs {col} row {i}");
        }
    }
}

#[test]
fn klu_solve_refined_tightens_residual() {
    let a = circuit_like(120, 11);
    let s = KluSolver::factor(&a, &Settings::default()).unwrap();
    let b: Vec<f64> = (0..a.n).map(|i| ((i * i) % 23) as f64 - 11.0).collect();
    let (x, refined) = s
        .solve_refined(&a, &b, &crate::RefinePolicy::steps(2))
        .unwrap();
    let plain = s
        .solve_refined(&a, &b, &crate::RefinePolicy::steps(0))
        .unwrap()
        .1;
    assert!(refined.omega <= plain.omega);
    assert!(componentwise(&a, &x, &b) <= fixed_refinement(a.n, U64));
}

#[test]
fn klu_empty_matrix() {
    let a = GeneralCsc::<f64>::from_triplets(0, &[], &[], &[]).unwrap();
    let s = KluSolver::factor(&a, &Settings::default()).unwrap();
    assert_eq!(s.solve(&[]).unwrap(), Vec::<f64>::new());
}

#[test]
fn klu_estimate_matches_actual_fill_on_dominant_matrix() {
    let a = circuit_like(150, 33);
    let sym = KluSymbolic::analyze(&a, &Settings::default()).unwrap();
    let s = sym.factor(&a, &Settings::default()).unwrap();
    let est = kept(&sym, &s, &a).estimate_memory::<f64>();
    assert_eq!(est.factor_nnz as usize, s.factor_nnz());
    assert!(sym.symbolic_factor_nnz() >= s.factor_nnz());
    assert!(est.factor_flops > 0);
    assert_eq!(est.critical_path_flops, est.factor_flops);
    assert!(est.transient_peak_bytes >= est.factor_bytes);
}

#[test]
fn klu_diagnostics_phased_vs_oneshot() {
    let a = circuit_like(100, 4);
    let sym = KluSymbolic::analyze(&a, &Settings::default()).unwrap();
    let s0 = sym.factor(&a, &Settings::default()).unwrap();
    assert!(s0.diagnostics().estimate.is_none());
    let _ = sym.estimate_memory::<f64>();
    let s = sym.factor(&a, &Settings::default()).unwrap();
    let d = s.diagnostics();
    assert_eq!(d.threads, 1);
    assert_eq!(d.factor_nnz as usize, s.factor_nnz());
    assert!(d.estimate.is_some());
    assert_eq!(d.factor_bytes, s0.diagnostics().factor_bytes);

    let mut s2 = KluSolver::factor(&a, &Settings::default()).unwrap();
    assert_eq!(s2.diagnostics().factor_nnz, d.factor_nnz);
    s2.refactor(&a).unwrap();
    assert_eq!(s2.diagnostics().factor_nnz, d.factor_nnz);
}

fn cascaded(n: usize, stages: usize, seed: u64) -> GeneralCsc<f64> {
    let mut rng = Rng::new(seed | 1);
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    let stage = n / stages;
    for j in 0..n {
        let s = (j / stage).min(stages - 1);
        let lo = s * stage;
        let hi = if s == stages - 1 { n } else { lo + stage };
        r.push(j);
        c.push(j);
        v.push(6.0 + rng.range(-0.5, 0.5));
        let fwd = lo + (j - lo + 1) % (hi - lo);
        if fwd != j {
            r.push(fwd);
            c.push(j);
            v.push(-1.0 + 0.1 * rng.range(-0.5, 0.5));
            r.push(j);
            c.push(fwd);
            v.push(-1.0 + 0.1 * rng.range(-0.5, 0.5));
        }
        if s > 0 {
            r.push(j - stage);
            c.push(j);
            v.push(0.25 * rng.range(-0.5, 0.5));
        }
    }
    GeneralCsc::from_triplets(n, &r, &c, &v).unwrap()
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
fn klu_parallel_ways_follow_the_cost_of_the_pool() {
    use rspool::{install, Dispatch};
    let on =
        |d: Dispatch| -> std::sync::Arc<dyn rspool::Pool> { std::sync::Arc::new(Costed(4, d)) };
    let a = cascaded(4000, 6, 9);
    let sym = KluSymbolic::analyze(&a, &Settings::default()).unwrap();
    let wide = || sym.parallel_blocks::<f64>();
    assert!(sym.block_ptr().len() > 4);
    assert!(
        install(on(Dispatch::free(4)), wide),
        "free sections: the blocks go wide"
    );
    assert!(
        !install(on(Dispatch::never()), wide),
        "no pool to go wide on"
    );
    assert!(
        !install(on(Dispatch::new(vec![1e12; 5])), wide),
        "sections costing more than the work"
    );

    let (a, _) = grid_cd(32);
    let mut s = KluSolver::factor(&a, &Settings::default()).unwrap();
    for _ in 0..3 {
        install(on(Dispatch::new(vec![1e12; 5])), || s.refactor(&a)).unwrap();
        assert_eq!(
            s.factors.modes[..],
            [Mode::Serial],
            "sections costing more than the work"
        );
    }
    assert!(s.factors.tuned.ways.is_empty(), "no way beats one thread");
    let two: std::sync::Arc<dyn rspool::Pool> = std::sync::Arc::new(Costed(2, Dispatch::free(2)));
    install(two, || s.refactor(&a)).unwrap();
    assert!(
        !s.factors.tuned.ways.is_empty(),
        "on another number of workers the ways are measured anew, and free sections offer them"
    );
}

#[test]
fn klu_parallel_factor_bit_identical() {
    let a = cascaded(4000, 6, 9);
    let sym = KluSymbolic::analyze(&a, &Settings::default()).unwrap();
    let s1 = sym.factor(&a, &Settings::default()).unwrap();
    let lent = std::sync::Arc::new(crate::parallel::FreeTestPool::new(4));
    let s2 = rspool::install(lent.clone(), || sym.factor(&a, &Settings::default())).unwrap();
    assert!(lent.widest() > 1, "the blocks factor side by side");
    assert!(s2.factors.block_ptr.len() > 2, "needs a multi-block case");
    assert_eq!(s1.factors.l_rowidx, s2.factors.l_rowidx);
    assert_eq!(s1.factors.u_rowidx, s2.factors.u_rowidx);
    assert_eq!(s1.factors.row_perm, s2.factors.row_perm);
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&s1.factors.l_val), bits(&s2.factors.l_val));
    assert_eq!(bits(&s1.factors.u_val), bits(&s2.factors.u_val));
    assert_eq!(bits(&s1.factors.udiag), bits(&s2.factors.udiag));
    assert_eq!(s1.factors.scatter_expect, s2.factors.scatter_expect);
    assert_eq!(s1.factors.scatter_target, s2.factors.scatter_target);
    let b: Vec<f64> = (0..a.n).map(|i| (i % 5) as f64 - 2.0).collect();
    let x1 = s1.solve(&b).unwrap();
    let x2 = s2.solve(&b).unwrap();
    assert_eq!(bits(&x1), bits(&x2));

    let a2 = GeneralCsc {
        n: a.n,
        col_ptr: a.col_ptr.clone(),
        row_idx: a.row_idx.clone(),
        values: a.values.iter().map(|&v| v * 1.25).collect(),
    };
    let mut s1 = s1;
    let mut s2 = s2;
    s1.refactor(&a2).unwrap();
    s2.refactor(&a2).unwrap();
    assert_eq!(bits(&s1.factors.l_val), bits(&s2.factors.l_val));
    assert_eq!(bits(&s1.factors.u_val), bits(&s2.factors.u_val));
    assert_eq!(bits(&s1.factors.udiag), bits(&s2.factors.udiag));
    let y1 = s1.solve(&b).unwrap();
    let y2 = s2.solve(&b).unwrap();
    assert_eq!(bits(&y1), bits(&y2));
}

#[test]
fn klu_composes_as_gmres_preconditioner() {
    use crate::numeric::krylov::gmres;
    let a = circuit_like(120, 55);
    let m = KluSolver::factor(&a, &Settings::default()).unwrap();
    let b: Vec<f64> = (0..a.n).map(|i| (i % 7) as f64 - 3.0).collect();
    let settings = crate::KrylovSettings::default()
        .with_tol(1e-12)
        .with_max_iter(5)
        .with_restart(5);
    let res = gmres(&a, &b, &m, &settings, None).unwrap();
    assert!(res.converged);
    assert!(res.iters <= 2, "iterations {}", res.iters);
    let mut ax = vec![0.0; a.n];
    a.matvec(&res.x, &mut ax);
    let mut abs_ax = vec![0.0; a.n];
    a.apply_abs(&res.x, &mut abs_ax);
    let two = |v: &mut dyn Iterator<Item = f64>| v.map(|t| t * t).sum::<f64>().sqrt();
    let r = two(&mut (0..a.n).map(|i| b[i] - ax[i]));
    let abs_norm = two(&mut (0..a.n).map(|i| b[i].abs() + abs_ax[i]));
    let b_norm = two(&mut b.iter().copied());
    assert!(r <= recomputed_residual(settings.tol, b_norm, abs_norm, a.n, a.n, U64));
}

#[test]
fn klu_settings_compose() {
    let s = Settings::default()
        .with_pivot_threshold(1.0)
        .with_scaling(crate::scaling::ScalingStrategy::Identity);
    assert_eq!(s.pivoting.threshold, Some(1.0));
    assert!(!s.row_scaled());
    let a = circuit_like(80, 9);
    let solver = KluSolver::factor(&a, &s).unwrap();
    let b: Vec<f64> = (0..a.n).map(|i| (i % 3) as f64).collect();
    let x = solver.solve(&b).unwrap();
    assert!(resid(&a, &x, &b) <= solve_backward_error(a.n, U64));
}

#[test]
fn exported_factors_reproduce_the_matrix() {
    for (seed, scaling) in [
        (10, crate::scaling::ScalingStrategy::RowMax),
        (20, crate::scaling::ScalingStrategy::Identity),
    ] {
        let a = cascaded(60, 4, seed);
        let s = Settings::default().with_scaling(scaling);
        let solver = KluSolver::factor(&a, &s).unwrap();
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
        assert!((0..l.n).all(|j| l.row_idx[l.col_ptr[j]] == j && l.values[l.col_ptr[j]] == 1.0));
        let n = a.n;
        let mut rng = Rng::new(seed | 99);
        let x: Vec<f64> = (0..n).map(|_| rng.range(-0.5, 0.5)).collect();
        let (mut ux, mut lux, mut fx) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        u.matvec(&x, &mut ux);
        l.matvec(&ux, &mut lux);
        f.matvec(&x, &mut fx);
        let mut xc = vec![0.0; n];
        for (k, &c) in solver.col_perm().iter().enumerate() {
            xc[c] = x[k];
        }
        let mut ax = vec![0.0; n];
        a.matvec(&xc, &mut ax);
        let (mut ux_abs, mut lux_abs, mut fx_abs) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        u.apply_abs(&x, &mut ux_abs);
        l.apply_abs(&ux_abs, &mut lux_abs);
        f.apply_abs(&x, &mut fx_abs);
        let mut ax_abs = vec![0.0; n];
        a.apply_abs(&xc, &mut ax_abs);
        let rs = solver.row_scale();
        for (k, &r) in solver.row_perm().iter().enumerate() {
            let scale = lux_abs[k] + fx_abs[k] + rs[r] * ax_abs[r];
            assert!(
                (lux[k] + fx[k] - rs[r] * ax[r]).abs() <= factor_product(n, U64) * scale,
                "row {k}"
            );
        }
    }
}

#[test]
fn exported_complex_factors_reproduce_the_matrix() {
    use num_complex::Complex;
    type C = Complex<f64>;
    let ar = cascaded(60, 4, 40);
    let a = GeneralCsc::<C> {
        n: ar.n,
        col_ptr: ar.col_ptr.clone(),
        row_idx: ar.row_idx.clone(),
        values: ar
            .values
            .iter()
            .enumerate()
            .map(|(k, &v)| C::new(v, 0.3 * v * ((k % 3) as f64 - 1.0)))
            .collect(),
    };
    let solver = KluSolver::factor(&a, &Settings::default()).unwrap();
    let (l, u, f) = (solver.l_matrix(), solver.u_matrix(), solver.f_matrix());
    let n = a.n;
    let x: Vec<C> = (0..n)
        .map(|i| C::new(i as f64 * 0.1, 1.0 - i as f64 * 0.02))
        .collect();
    let zero = C::new(0.0, 0.0);
    let (mut ux, mut lux, mut fx) = (vec![zero; n], vec![zero; n], vec![zero; n]);
    u.matvec(&x, &mut ux);
    l.matvec(&ux, &mut lux);
    f.matvec(&x, &mut fx);
    let mut xc = vec![zero; n];
    for (k, &c) in solver.col_perm().iter().enumerate() {
        xc[c] = x[k];
    }
    let mut ax = vec![zero; n];
    a.matvec(&xc, &mut ax);
    let (mut ux_abs, mut lux_abs, mut fx_abs) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    u.apply_abs(&x, &mut ux_abs);
    let ux_mag: Vec<C> = ux_abs.iter().map(|&v| C::new(v, 0.0)).collect();
    l.apply_abs(&ux_mag, &mut lux_abs);
    f.apply_abs(&x, &mut fx_abs);
    let mut ax_abs = vec![0.0; n];
    a.apply_abs(&xc, &mut ax_abs);
    let rs = solver.row_scale();
    for (k, &r) in solver.row_perm().iter().enumerate() {
        let scale = lux_abs[k] + fx_abs[k] + rs[r] * ax_abs[r];
        assert!(
            (lux[k] + fx[k] - ax[r] * rs[r]).norm() <= factor_product(n, UC64) * scale,
            "row {k}"
        );
    }
}
