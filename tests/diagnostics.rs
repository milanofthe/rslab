//! Every factor path fills its `Diagnostics` (decisions, numeric outcome,
//! solve accumulators), and a setting the chosen path does not read is
//! reported instead of silently ignored.

use rslab::{
    CscMatrix, GeneralCsc, KluSolver, LdltSolver, LuSolver, OrderingMethod, ScalingStrategy,
    Settings,
};

fn grid_lower(k: usize) -> CscMatrix<f64> {
    let n = k * k;
    let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..k {
        for j in 0..k {
            let p = i * k + j;
            rows.push(p);
            cols.push(p);
            vals.push(4.5);
            for (di, dj) in [(1usize, 0usize), (0, 1)] {
                let (ii, jj) = (i + di, j + dj);
                if ii < k && jj < k {
                    let q = ii * k + jj;
                    rows.push(q.max(p));
                    cols.push(q.min(p));
                    vals.push(-1.0);
                }
            }
        }
    }
    CscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap()
}

fn grid_full(k: usize) -> GeneralCsc<f64> {
    let n = k * k;
    let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..k {
        for j in 0..k {
            let p = i * k + j;
            rows.push(p);
            cols.push(p);
            vals.push(4.5);
            for (di, dj) in [(1i64, 0i64), (-1, 0), (0, 1), (0, -1)] {
                let (ii, jj) = (i as i64 + di, j as i64 + dj);
                if ii >= 0 && jj >= 0 && (ii as usize) < k && (jj as usize) < k {
                    rows.push(p);
                    cols.push(ii as usize * k + jj as usize);
                    vals.push(if di + dj > 0 { -1.0 } else { -0.9 });
                }
            }
        }
    }
    GeneralCsc::from_triplets(n, &rows, &cols, &vals).unwrap()
}

#[test]
fn ldlt_diagnostics_are_filled() {
    let a = grid_lower(30);
    let f = LdltSolver::factor(&a, &Settings::exact()).unwrap();
    let b = vec![1.0; a.n];
    let _ = f.solve(&b).unwrap();
    let _ = f.solve_many(&vec![1.0; 2 * a.n], 2).unwrap();
    let d = f.diagnostics();
    assert_eq!(d.n, a.n);
    assert_eq!(d.nnz_a as usize, a.row_idx.len());
    assert!(d.factor_nnz >= d.nnz_a && d.fill_ratio() >= 1.0);
    assert!(d.factor_bytes > 0, "{d}");
    assert_eq!(d.decisions.method, "LeftLooking");
    assert!(!d.decisions.ordering_used.is_empty());
    assert!(d.decisions.n_supernodes > 0 && d.decisions.max_front > 0);
    assert_eq!(d.numeric.inertia, Some((a.n, 0, 0)), "SPD grid");
    assert_eq!(d.numeric.two_by_two, Some(0));
    assert!(d.numeric.min_pivot.is_some_and(|p| p > 0.0 && p <= 1.0));
    assert!(d.numeric.growth.is_some_and(f64::is_finite));
    assert_eq!(d.solves.calls, 2);
    assert_eq!(d.solves.rhs, 3);
    assert!(d.warnings.is_empty(), "{:?}", d.warnings);
    assert!(d.summary().contains("nnz(L)="));
}

#[test]
fn lu_diagnostics_are_filled_on_both_entry_points() {
    let a = grid_full(30);
    let opts = Settings::exact().with_ordering(OrderingMethod::Amd);
    let direct = LuSolver::factor(&a, &opts).unwrap();
    let d = direct.diagnostics();
    assert_eq!(d.n, a.n);
    assert!(d.factor_bytes > 0);
    assert_eq!(d.decisions.ordering_requested, "Amd");
    assert_eq!(d.decisions.ordering_used, "Amd");
    assert_eq!(d.numeric.two_by_two, None);
    assert!(d.numeric.min_pivot.is_some_and(|p| p > 0.0));
    assert_eq!(
        d.numeric.growth, None,
        "the growth is reported by LDL^T alone"
    );
    let _ = direct.solve(&vec![1.0; a.n]).unwrap();
    assert_eq!(direct.diagnostics().solves.calls, 1);
}

#[test]
fn klu_diagnostics_are_filled() {
    let a = grid_full(20);
    let f = KluSolver::factor(&a, &Settings::default()).unwrap();
    let _ = f.solve(&vec![1.0; a.n]).unwrap();
    let d = f.diagnostics();
    assert_eq!(d.n, a.n);
    assert_eq!(d.decisions.method, "Klu");
    assert!(d.factor_bytes > 0);
    assert!(d.numeric.min_pivot.is_some_and(|p| p > 0.0));
    assert_eq!(
        d.numeric.growth, None,
        "the growth is reported by LDL^T alone"
    );
    assert_eq!(d.solves.calls, 1);
}

#[test]
fn min_pivot_is_the_floor_a_singular_pivot_was_lifted_to() {
    let floor = 1e-8;
    let s = Settings::preconditioner(floor);
    let lower = CscMatrix::from_triplets(2, &[0, 1, 1], &[0, 0, 1], &[1.0, 2.0, 4.0]).unwrap();
    let f = LdltSolver::factor(&lower, &s).unwrap();
    assert_eq!(f.n_perturbed(), 1);
    assert_eq!(f.diagnostics().numeric.min_pivot, Some(floor));
    let full =
        GeneralCsc::from_triplets(2, &[0, 1, 0, 1], &[0, 0, 1, 1], &[1.0, 2.0, 2.0, 4.0]).unwrap();
    let f = LuSolver::factor(&full, &s).unwrap();
    assert_eq!(f.n_perturbed(), 1);
    let p = f.diagnostics().numeric.min_pivot.unwrap();
    let reciprocal_rounding = 4.0 * f64::EPSILON * floor;
    assert!(
        (p - floor).abs() <= reciprocal_rounding,
        "LU min pivot {p:e} is not the floor up to the rounding of its reciprocal"
    );
}

#[test]
fn settings_ignored_by_a_path_are_reported() {
    let (sym, full) = (grid_lower(12), grid_full(12));
    let ldlt = Settings::exact().with_pivot_threshold(0.5);
    let w = LdltSolver::factor(&sym, &ldlt)
        .unwrap()
        .diagnostics()
        .warnings;
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(
        w[0].contains("pivoting.threshold"),
        "the LDL^T path does not report the pivot threshold of the LU: {w:?}"
    );
    assert!(
        LuSolver::factor(&full, &ldlt)
            .unwrap()
            .diagnostics()
            .warnings
            .is_empty(),
        "the LU path reports its own pivot threshold"
    );
    let lu = Settings::exact().with_scaling(ScalingStrategy::Mc64Symmetric);
    let w = LuSolver::factor(&full, &lu).unwrap().diagnostics().warnings;
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(
        w[0].contains("scaling"),
        "the LU path does not report the symmetric scaling it has no two-sided form of: {w:?}"
    );
    assert!(
        LdltSolver::factor(&sym, &lu)
            .unwrap()
            .diagnostics()
            .warnings
            .is_empty(),
        "the LDL^T path reports the symmetric scaling it reads"
    );
    let d = Settings::default();
    assert!(
        LuSolver::factor(&full, &d)
            .unwrap()
            .diagnostics()
            .warnings
            .is_empty(),
        "the default settings report an ignored setting"
    );
}
