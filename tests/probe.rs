//! A factorization records into the caller's rsprobe context: its phases as
//! scopes, its counts as measures at them, its log lines as events there. A
//! setting the chosen path does not read is a WARN event the record keeps.

use num_complex::Complex64;
use rslab::hmatrix::{H2Matrix, H2Options, HMatrix};
use rslab::{
    cocg, cocr, gmres, AutoSolver, CscMatrix, GeneralCsc, KluSymbolic, KrylovSettings, LdltSolver,
    LdltSymbolic, LuSolver, LuSymbolic, NoPreconditioner, OrderingMethod, Pencil, Preconditioner,
    Settings,
};
use rsprobe::{Buffer, Context, Kind, Level};

pub mod common;
use common::grid::{grid2d_general, grid2d_lower};
use common::hmatrix::GridKernel;

fn grid_lower(k: usize) -> CscMatrix<f64> {
    grid2d_lower(k, 4.5, -1.0)
}

#[test]
fn a_factorization_reports_its_progress_in_percent() {
    let buffer = Buffer::default();
    let ctx = Context::builder()
        .progress_interval(0)
        .sink(buffer.clone())
        .build();
    let a = grid_lower(12);
    {
        let _on = ctx.enter();
        LdltSolver::factor(&a, &Settings::exact()).unwrap();
    }
    let steps = rslab::constants::PROGRESS_STEPS;
    let mut seen = Vec::new();
    buffer.drain(|e, path| {
        if let Kind::Progress { done, total, text } = &e.kind {
            let unnamed_part = text.is_empty();
            if unnamed_part {
                assert_eq!((path, *total), ("factor", steps));
                seen.push(*done);
            }
        }
    });
    assert!(seen.len() > 1 && seen.len() as u64 <= steps, "{seen:?}");
    assert_eq!(seen.iter().max(), Some(&steps));
}

fn analysis_progress(a: &CscMatrix<f64>, opts: &Settings, part: &str) -> Vec<u64> {
    let buffer = Buffer::default();
    let ctx = Context::builder()
        .progress_interval(0)
        .sink(buffer.clone())
        .build();
    {
        let _on = ctx.enter();
        LdltSymbolic::analyze(a, opts).unwrap();
    }
    let steps = rslab::constants::PROGRESS_STEPS;
    let mut seen = Vec::new();
    buffer.drain(|e, path| {
        if let Kind::Progress { done, total, text } = &e.kind {
            if text == part {
                assert_eq!((path, *total), ("analyze", steps));
                seen.push(*done);
            }
        }
    });
    seen
}

#[test]
fn an_analysis_reports_its_ordering_in_percent() {
    let steps = rslab::constants::PROGRESS_STEPS;
    let a = grid_lower(60);
    let mut nd = Settings::default();
    nd.tuning.race.nd_min_n = 0;
    nd.tuning.race.nd_min_work = 0;
    let mut amd = Settings::default();
    amd.ordering.method = OrderingMethod::Amd;
    for (opts, part) in [
        (&nd, "ordering"),
        (&nd, "elimination tree"),
        (&amd, "ordering"),
        (&amd, "elimination tree"),
    ] {
        let seen = analysis_progress(&a, opts, part);
        assert!(
            seen.len() > 1 && seen.len() as u64 <= steps,
            "{part}: {seen:?}"
        );
        assert_eq!(seen.iter().max(), Some(&steps), "{part}");
    }
}

#[test]
fn a_factorization_records_its_phases_counts_and_events() {
    let buffer = Buffer::default();
    let ctx = Context::builder()
        .threshold(Level::INFO)
        .filter("rslab::diagnostics", Level::TRACE)
        .sink(buffer.clone())
        .build();
    let a = grid_lower(12);
    let f = {
        let _on = ctx.enter();
        let opts = Settings::exact().with_pivot_threshold(0.5);
        let f = LdltSolver::factor(&a, &opts).unwrap();
        f.solve(&vec![1.0; a.n]).unwrap();
        f
    };
    let d = f.diagnostics();
    let r = ctx.record();
    let at = |path: &[&str], measure: &str| {
        let node = r.find(path).unwrap_or_else(|| panic!("no scope {path:?}"));
        r.nodes[node as usize].get(measure)
    };
    assert_eq!(at(&["analyze"], "calls"), 1);
    assert_eq!(at(&["analyze"], "nonzeros"), a.row_idx.len() as u64);
    assert_eq!(
        at(&["analyze"], "supernodes"),
        d.decisions.n_supernodes as u64
    );
    assert_eq!(at(&["factor"], "fill"), d.factor_nnz);
    assert_eq!(at(&["factor", "scale"], "calls"), 1);
    assert_eq!(at(&["factor", "solve layout"], "calls"), 1);
    assert_eq!(at(&["solve"], "rhs"), 1);
    assert!(
        r.find(&["solve", "forward"]).is_none(),
        "a DEBUG scope is recorded at INFO"
    );

    let mut events = Vec::new();
    buffer.drain(|e, path| events.push((e.level, path.to_string(), e.kind.clone())));
    let text = |k: &Kind| k.to_string();
    assert!(
        events
            .iter()
            .any(|(l, p, k)| *l == Level::TRACE && p == "factor" && text(k).contains("nnz(L)=")),
        "{events:?}"
    );
    assert!(
        events
            .iter()
            .any(|(l, _, k)| *l == Level::WARN && text(k).contains("pivoting.threshold")),
        "{events:?}"
    );
    assert!(r
        .warnings
        .iter()
        .any(|(e, _)| e.kind.to_string().contains("pivoting.threshold")));
}

#[test]
fn a_factorization_and_its_solves_write_no_line_at_info_and_debug() {
    let tally = rsprobe::Tally::default();
    let ctx = Context::builder()
        .threshold(Level::DEBUG)
        .sink(tally.clone())
        .build();
    let (sym, unsym) = (grid_lower(20), grid_unsym(20));
    let b = vec![1.0; sym.n];
    let (tree, kernel) = GridKernel::new(12, 12, 12, true);
    let hn = tree.n();
    let hb = vec![Complex64::new(1.0, 0.0); hn];
    let mut hy = vec![Complex64::new(0.0, 0.0); hn];
    {
        let _on = ctx.enter();
        let f = LdltSolver::factor(&sym, &Settings::default()).unwrap();
        f.solve(&b).unwrap();

        let lu = LuSolver::factor(&unsym, &Settings::default()).unwrap();
        lu.solve(&b).unwrap();

        let auto = AutoSolver::factor(&unsym, &Settings::default()).unwrap();
        auto.solve(&b).unwrap();

        let s = Settings::default();
        let mut k = KluSymbolic::analyze(&unsym, &s)
            .unwrap()
            .factor(&unsym, &s)
            .unwrap();
        k.refactor(&unsym).unwrap();
        k.solve(&b).unwrap();

        let h = HMatrix::build(&tree, &kernel).unwrap();
        h.product(&hb, &mut hy, 1).unwrap();
        let hlu = h.lu(1e-3, 0.0).unwrap();
        hlu.apply(&hb, &mut hy).unwrap();
        let h2_lu_from_hlu = hlu.into_h2(&tree, &H2Options::new(1e-3)).unwrap();
        h2_lu_from_hlu.apply(&hb, &mut hy).unwrap();

        let h2 = H2Matrix::build(&tree, &kernel, &H2Options::new(1e-4)).unwrap();
        h2.product(&hb, &mut hy, 1).unwrap();
        let h2_lu = h2.lu(1e-3, 0.0).unwrap();
        h2_lu.apply(&hb, &mut hy).unwrap();

        let ks = KrylovSettings::default().with_tol(1e-6).with_max_iter(40);
        gmres(&unsym, &b, &NoPreconditioner, &ks, None).unwrap();
        cocg(&sym, &b, &NoPreconditioner, &ks, None).unwrap();
        cocr(&sym, &b, &NoPreconditioner, &ks, None).unwrap();
    }
    for level in [Level::INFO, Level::DEBUG] {
        assert_eq!(tally.at(level), 0, "{:?}", tally.sites(level));
    }
}

#[test]
fn krylov_hmatrix_metis_dense_and_pencil_record_scopes() {
    let tally = rsprobe::Tally::default();
    let ctx = Context::builder()
        .threshold(Level::DEBUG)
        .sink(tally.clone())
        .build();
    let (sym, unsym) = (grid_lower(20), grid_unsym(12));
    let b_sym = vec![1.0; sym.n];
    let b_unsym = vec![1.0; unsym.n];
    let (tree, kernel) = GridKernel::new(12, 12, 12, true);
    let hn = tree.n();
    let hb = vec![Complex64::new(1.0, 0.0); hn];
    let mut hy = vec![Complex64::new(0.0, 0.0); hn];
    {
        let _on = ctx.enter();

        let nd_opts = Settings::default().with_ordering(OrderingMethod::MetisND);
        LdltSymbolic::analyze(&sym, &nd_opts).unwrap();

        let ks = KrylovSettings::default().with_tol(1e-6).with_max_iter(40);
        let g = gmres(&unsym, &b_unsym, &NoPreconditioner, &ks, None).unwrap();
        assert!(g.iters > 0);
        let cg = cocg(&sym, &b_sym, &NoPreconditioner, &ks, None).unwrap();
        assert!(cg.iters > 0);
        let cr = cocr(&sym, &b_sym, &NoPreconditioner, &ks, None).unwrap();
        assert!(cr.iters > 0);

        let h = HMatrix::build(&tree, &kernel).unwrap();
        h.product(&hb, &mut hy, 1).unwrap();
        let hlu = h.lu(1e-3, 0.0).unwrap();
        hlu.apply(&hb, &mut hy).unwrap();
        let h2_lu_from_hlu = hlu.into_h2(&tree, &H2Options::new(1e-3)).unwrap();
        h2_lu_from_hlu.apply(&hb, &mut hy).unwrap();

        let h2 = H2Matrix::build(&tree, &kernel, &H2Options::new(1e-4)).unwrap();
        h2.product(&hb, &mut hy, 1).unwrap();
        let h2_lu = h2.lu(1e-3, 0.0).unwrap();
        h2_lu.apply(&hb, &mut hy).unwrap();

        let mut packed = [4.0, 1.0, 1.0, 3.0];
        let mut pivots = [0usize; 2];
        let mut out = [0.0; 2];
        let dlu = rslab::dense::DenseLu::factor_in_place(2, &mut packed, &mut pivots).unwrap();
        dlu.solve_into(&[1.0, 2.0], &mut out).unwrap();
        let mut scratch = vec![0.0; rslab::dense::solve_dense_scratch_len(2, 1)];
        rslab::dense::solve_dense_into(
            &[4.0, 1.0, 1.0, 3.0],
            &[1.0, 2.0],
            2,
            &mut out,
            &mut scratch,
        )
        .unwrap();

        let mut pencil =
            Pencil::new(2, (&[0, 1], &[0, 1]), (&[0, 1], &[0, 1]), (&[], &[])).unwrap();
        pencil.update(|a0, a1| {
            a0.copy_from_slice(&[2.0, 3.0]);
            a1.copy_from_slice(&[1.0, 1.0]);
        });
        let mut vals = vec![0.0; pencil.layout().nnz()];
        pencil.fill(2.0, &[], &mut vals);
        let mut y_row = vec![0.0; 2];
        pencil
            .a0_rows()
            .mul_into(pencil.a0(), &[1.0, 2.0], &mut y_row);
    }

    for level in [Level::INFO, Level::DEBUG] {
        assert_eq!(tally.at(level), 0, "{:?}", tally.sites(level));
    }

    let r = ctx.record();
    let has = |path: &[&str]| {
        r.find(path)
            .unwrap_or_else(|| panic!("expected scope {path:?}"))
    };
    let gm = has(&["gmres"]);
    assert!(r.nodes[gm as usize].get("iterations") > 0);
    let bgm = has(&["gmres", "block_gmres"]);
    assert!(r.nodes[bgm as usize].get("matvecs") > 0);

    for name in ["cocg", "cocr"] {
        let id = has(&[name]);
        assert!(r.nodes[id as usize].get("iterations") > 0, "{name}");
        assert!(r.nodes[id as usize].get("matvecs") > 0, "{name}");
    }

    let hb_node = has(&["hmatrix_build"]);
    assert!(r.nodes[hb_node as usize].get("max_rank") > 0);
    has(&["hmatrix_apply"]);
    has(&["hlu"]);
    has(&["hlu_apply"]);

    let h2b_node = has(&["h2_build"]);
    assert!(r.nodes[h2b_node as usize].get("max_rank") > 0);
    has(&["h2_apply"]);
    let h2lu_node = has(&["h2_lu"]);
    assert!(r.nodes[h2lu_node as usize].get("max_rank") > 0);
    has(&["h2_lu_compress"]);
    has(&["h2_lu_apply"]);

    for sub in ["coarsen", "bisect", "refine"] {
        has(&["analyze", "ordering", "nested dissection", sub]);
    }

    for name in [
        "dense_lu_factor",
        "dense_lu_solve",
        "solve_dense",
        "pencil_new",
        "pencil_update",
        "pencil_fill",
        "entry_rows_mul",
    ] {
        has(&[name]);
    }
}

#[test]
fn finer_scopes_open_with_the_threshold() {
    let ctx = Context::builder().threshold(Level::DEBUG).build();
    let a = grid_lower(12);
    {
        let _on = ctx.enter();
        let f = LdltSolver::factor(&a, &Settings::exact()).unwrap();
        f.solve(&vec![1.0; a.n]).unwrap();
    }
    let r = ctx.record();
    for path in [
        &["analyze", "pattern"][..],
        &["analyze", "ordering"],
        &["analyze", "supernodes"],
        &["factor", "tree"],
        &["solve", "forward"],
        &["solve", "backward"],
    ] {
        assert!(r.find(path).is_some(), "no scope {path:?}");
    }
    let tree = r.find(&["factor", "tree"]).unwrap();
    let fronts = r.nodes[tree as usize].get("fronts");
    assert_eq!(fronts, f_supernodes(&a));
}

fn f_supernodes(a: &CscMatrix<f64>) -> u64 {
    let f = LdltSolver::factor(a, &Settings::exact()).unwrap();
    f.diagnostics().decisions.n_supernodes as u64
}

fn grid_unsym(k: usize) -> GeneralCsc<f64> {
    grid2d_general(k, 4.5, -1.3, -0.7, -0.7, -1.3)
}

#[test]
fn klu_runs_on_the_workers_it_is_lent() {
    let width = 2;
    let ctx = Context::builder().threshold(Level::INFO).build();
    let a = grid_unsym(120);
    let s = Settings::default();
    common::on(width, || {
        let _on = ctx.enter();
        let sym = KluSymbolic::analyze(&a, &s).unwrap();
        let mut f = sym.factor(&a, &s).unwrap();
        for _ in 0..3 {
            f.refactor(&a).unwrap();
        }
    });
    let r = ctx.record();
    for phase in ["analyze", "factor", "refactor"] {
        let node = &r.nodes[r.find(&[phase]).unwrap() as usize];
        let (wall, busy) = (node.get("wall") as f64, node.get("busy") as f64);
        assert!(
            busy <= width as f64 * wall,
            "{phase}: busy {busy} ns over wall {wall} ns on {width} threads"
        );
    }
}

#[test]
fn a_budget_of_one_thread_opens_no_section() {
    let ctx = Context::builder().threshold(Level::DEBUG).build();
    let (sym, unsym) = (grid_lower(150), grid_unsym(150));
    let b = vec![1.0; sym.n];
    {
        let _on = ctx.enter();
        let f = LdltSolver::factor(&sym, &Settings::default()).unwrap();
        f.solve(&b).unwrap();
        f.solve(&b).unwrap();
        let s = Settings::default();
        let mut k = KluSymbolic::analyze(&unsym, &s)
            .unwrap()
            .factor(&unsym, &s)
            .unwrap();
        k.refactor(&unsym).unwrap();
        k.solve(&b).unwrap();
    }
    let r = ctx.record();
    for (i, node) in r.nodes.iter().enumerate() {
        let path = r.path(i as u32);
        for measure in ["tasks", "pool", "worker_calls"] {
            assert_eq!(node.get(measure), 0, "{measure} at {path:?}");
        }
        let (sections, width) = (node.get("sections"), node.get("width"));
        assert_eq!(
            width, sections,
            "a section wider than one thread at {path:?}"
        );
    }
}

// https://github.com/milanofthe/rslab/issues/294
#[test]
fn work_below_the_section_threshold_stays_off_the_lent_pool() {
    let wide = std::sync::Arc::new(rspool::Workers::new(16).expect("the workers start"));
    let ambient = Settings::default();
    let one = GeneralCsc::from_triplets(1, &[0], &[0], &[2.0]).unwrap();
    let one_lower = CscMatrix::from_triplets(1, &[0], &[0], &[2.0]).unwrap();
    let run = || {
        let sym = LuSymbolic::analyze(&one, &ambient).unwrap();
        sym.factor(&one, &ambient).unwrap().solve(&[1.0]).unwrap();
        let s = LdltSolver::factor(&one_lower, &ambient).unwrap();
        s.solve(&[1.0]).unwrap();
    };
    let r = rspool::install(wide, || {
        run();
        let ctx = Context::builder().threshold(Level::TRACE).build();
        {
            let _on = ctx.enter();
            run();
        }
        ctx.record_threads()
    });
    for (i, node) in r.nodes.iter().enumerate() {
        let path = r.path(i as u32);
        for measure in ["tasks", "pool", "worker_calls"] {
            assert_eq!(node.get(measure), 0, "{measure} at {path:?}");
        }
    }
}

#[test]
fn the_bands_of_a_pencil_over_twenty_four_decades_reach_the_largest_root() {
    use num_complex::Complex64 as C;
    let real = |rows: [[f64; 5]; 5]| -> Vec<C> {
        rows.iter().flatten().map(|&v| C::new(v, 0.0)).collect()
    };
    let m = real([
        [2.001, -1.0, -1e-3, -1.0, 1.0],
        [-1.0, 1.0, 0.0, 0.0, 0.0],
        [-1e-3, 0.0, 1e-3, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0],
    ]);
    let mut c = [[0.0; 5]; 5];
    (c[1][1], c[2][2], c[3][3]) = (1e12, 1e-3, 1e-12);
    let warnings = Buffer::default();
    let ctx = Context::builder()
        .threshold(Level::WARN)
        .sink(warnings.clone())
        .build();
    {
        let _on = ctx.enter();
        rslab::dense::pencil_roots(&m, &real(c), 5, 1e15, false).unwrap();
    }
    let mut warned = Vec::new();
    warnings.drain(|e, _| warned.push(e.kind.to_string()));
    assert!(
        warned.is_empty(),
        "the shifted pencil is regular at every shift up to 1e15, each of its rows at its own \
         scale, though they span 24 decades: {warned:?}"
    );
}
