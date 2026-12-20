//! Tests for nested cluster bases, H2 matrices with hybrid dense/factored
//! couplings, and H2-compressed H-LU preconditioners across all four scalar
//! types and multiple thread counts.

use num_complex::Complex;

use super::{
    cross, BasisWeight, BlockSource, Bound, Bounds, ClusterBasis, ClusterTree, Entries,
    H2ComposePlan, H2Matrix, H2Options, H2Term, HMatrix, Halving, LowRank, SparseMap,
};
use crate::dense::mat::{gemm_conj, Mat};
use crate::dense::tests::{distance, frobenius, on_every_scalar, random, Sample};
use crate::error::RslabError;
use crate::numeric::krylov::{
    gmres, gmres_block, KrylovSettings, LinearOperator, MixedPrecision, Preconditioner,
};
use crate::rng::Rng;
use crate::scalar::Scalar;
use crate::test_constants::LAPACK_THRESHOLD;
use crate::test_pool::on;

const THREADS: [usize; 3] = [2, 4, 7];

struct KernelSource<T> {
    row_pts: Vec<[f64; 3]>,
    col_pts: Vec<[f64; 3]>,
    row_boxes: Vec<Bounds>,
    col_boxes: Vec<Bounds>,
    eta: f64,
    tol: f64,
    diagonal: T,
    wavenumber: f64,
    asymmetric: bool,
}

impl<T: Scalar> KernelSource<T> {
    fn symmetric_grid(
        nx: usize,
        ny: usize,
        leaf: usize,
        eta: f64,
        tol: f64,
        k: f64,
    ) -> (ClusterTree, Self) {
        let mut pts = Vec::with_capacity(nx * ny);
        for iy in 0..ny {
            for ix in 0..nx {
                pts.push([
                    ix as f64 / nx.max(1) as f64,
                    iy as f64 / ny.max(1) as f64,
                    0.0,
                ]);
            }
        }
        let supports: Vec<Bounds> = pts.iter().map(|&p| Bounds::point(p)).collect();
        let tree = ClusterTree::bisected(&supports, leaf, Halving::Median).unwrap();
        let boxes = tree.bounds(|i| supports[i]);
        let src = KernelSource {
            row_pts: pts.clone(),
            col_pts: pts,
            row_boxes: boxes.clone(),
            col_boxes: boxes,
            eta,
            tol,
            diagonal: T::from_real(30.0),
            wavenumber: k,
            asymmetric: false,
        };
        (tree, src)
    }

    fn unsymmetric_grid(
        nx: usize,
        ny: usize,
        leaf: usize,
        eta: f64,
        tol: f64,
        k: f64,
    ) -> (ClusterTree, Self) {
        let (tree, mut src) = Self::symmetric_grid(nx, ny, leaf, eta, tol, k);
        src.asymmetric = true;
        (tree, src)
    }

    fn rectangular_grids(
        n_rows: usize,
        n_cols: usize,
        leaf: usize,
        eta: f64,
        tol: f64,
    ) -> (ClusterTree, ClusterTree, Self) {
        let row_pts: Vec<[f64; 3]> = (0..n_rows)
            .map(|i| [(i as f64 + 0.2) / n_rows as f64, 0.0, 0.0])
            .collect();
        let col_pts: Vec<[f64; 3]> = (0..n_cols)
            .map(|j| [(j as f64 + 0.5) / n_cols as f64, 0.25, 0.0])
            .collect();
        let row_sup: Vec<Bounds> = row_pts.iter().map(|&p| Bounds::point(p)).collect();
        let col_sup: Vec<Bounds> = col_pts.iter().map(|&p| Bounds::point(p)).collect();
        let row_tree = ClusterTree::bisected(&row_sup, leaf, Halving::Median).unwrap();
        let col_tree = ClusterTree::bisected(&col_sup, leaf, Halving::Median).unwrap();
        let row_boxes = row_tree.bounds(|i| row_sup[i]);
        let col_boxes = col_tree.bounds(|i| col_sup[i]);
        let src = KernelSource {
            row_pts,
            col_pts,
            row_boxes,
            col_boxes,
            eta,
            tol,
            diagonal: T::from_real(2.0),
            wavenumber: 1.5,
            asymmetric: true,
        };
        (row_tree, col_tree, src)
    }
}

impl<T: Scalar> Entries<T> for KernelSource<T> {
    fn entry(&self, i: usize, j: usize) -> T {
        let p = self.row_pts[i];
        let q = self.col_pts[j];
        let dx = p[0] - q[0];
        let dy = p[1] - q[1];
        let dz = p[2] - q[2];
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        if r == 0.0 {
            return self.diagonal;
        }
        let inv = 1.0 / (r + 0.05);
        let val = if T::COMPLEX {
            let phase = self.wavenumber * r;
            T::from_parts(inv * phase.cos(), inv * phase.sin())
        } else {
            T::from_real(inv)
        };
        if self.asymmetric {
            let weight = 1.0 + 0.3 * p[0] - 0.2 * q[1];
            val * T::from_real(weight)
        } else {
            val
        }
    }
}

impl<T: Scalar> BlockSource<T> for KernelSource<T> {
    fn admissible(&self, rows: usize, cols: usize) -> bool {
        self.row_boxes[rows].apart(&self.col_boxes[cols], self.eta)
    }

    fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<T>> {
        cross(self, rows, cols, Bound::Relative(self.tol))
    }
}

fn check_basis_orthonormal<T: Sample>(basis: &ClusterBasis<T>) {
    let eps = LAPACK_THRESHOLD * (basis.tree().n().max(1) as f64) * T::UNIT_ROUNDOFF;
    for c in 0..basis.tree().clusters().len() {
        let rank = basis.rank(c);
        if rank == 0 {
            continue;
        }
        let v = basis.expand(c);
        assert_eq!(v.cols(), rank);
        let mut gram = Mat::<T>::zeros(rank, rank);
        gemm_conj(gram.as_mut(), false, v.as_ref().t(), v.as_ref(), T::one());
        let eye = Mat::<T>::identity(rank);
        let err = distance(&gram, &eye);
        assert!(
            err <= eps * (rank as f64).sqrt().max(1.0),
            "cluster {c} basis not orthonormal: ||V^H V - I||_F = {err:.3e} > {eps:.3e}"
        );
    }
}

fn build_unsymmetric_h<T: Sample>(k: f64) -> (f64, ClusterTree, HMatrix<T>) {
    let tol = if T::UNIT_ROUNDOFF > 1e-10 { 1e-3 } else { 1e-4 };
    let (tree, src) = KernelSource::<T>::unsymmetric_grid(16, 16, 16, 1.5, tol * 0.25, k);
    let h = HMatrix::build(&tree, &src).unwrap();
    (tol, tree, h)
}

fn h2_square_and_symmetric<T: Sample>() {
    let (tol, tree, h) = build_unsymmetric_h::<T>(2.0);
    let opts = H2Options::new(tol);
    let h2 = H2Matrix::from_hmatrix(&tree, &h, &opts).unwrap();

    assert!(!h2.is_symmetric());
    assert!(h2.far_count() > 0);
    assert!(h2.near_count() > 0);
    assert_eq!(
        h2.bytes(),
        h2.basis_bytes() + h2.near_bytes() + h2.far_bytes()
    );
    assert_eq!(h2.bytes(), h2.stored() * std::mem::size_of::<T>());
    check_basis_orthonormal(h2.row_basis());
    check_basis_orthonormal(h2.col_basis());

    let n = tree.n();
    let mut rng = Rng::new(41);
    for nrhs in [1usize, 4] {
        let x: Mat<T> = random(n, nrhs, &mut rng);
        let mut y_h = vec![T::zero(); n * nrhs];
        let mut y_h2 = vec![T::zero(); n * nrhs];
        h.apply_block(x.col_major(), &mut y_h, nrhs);
        h2.apply_block(x.col_major(), &mut y_h2, nrhs);
        let yh = Mat::from_col_major(n, nrhs, y_h);
        let yh2 = Mat::from_col_major(n, nrhs, y_h2);
        let rel = distance(&yh, &yh2) / frobenius(&yh);
        assert!(
            rel <= 25.0 * tol,
            "H2 unsymmetric apply_block(s={nrhs}) rel error {rel:.3e} exceeds bound for tol={tol:.1e}"
        );
    }

    let (sym_tree, sym_src) = KernelSource::<T>::symmetric_grid(16, 16, 16, 1.5, tol * 0.25, 2.0);
    let h_sym = HMatrix::build_symmetric(&sym_tree, &sym_src).unwrap();
    let h2_sym = H2Matrix::from_hmatrix(&sym_tree, &h_sym, &opts).unwrap();
    assert!(h2_sym.is_symmetric());
    assert_eq!(h2_sym.basis_bytes(), h2_sym.row_basis().bytes());
    check_basis_orthonormal(h2_sym.row_basis());

    let x: Mat<T> = random(n, 3, &mut rng);
    let mut y_h = vec![T::zero(); n * 3];
    let mut y_h2 = vec![T::zero(); n * 3];
    h_sym.apply_block(x.col_major(), &mut y_h, 3);
    h2_sym.apply_block(x.col_major(), &mut y_h2, 3);
    let yh = Mat::from_col_major(n, 3, y_h);
    let yh2 = Mat::from_col_major(n, 3, y_h2);
    let rel = distance(&yh, &yh2) / frobenius(&yh);
    assert!(
        rel <= 25.0 * tol,
        "H2 symmetric apply_block rel error {rel:.3e} exceeds bound for tol={tol:.1e}"
    );
}

fn h2_rectangular_and_global_weight<T: Sample>() {
    let tol = 1e-3;
    let (row_tree, col_tree, src) =
        KernelSource::<T>::rectangular_grids(128, 112, 16, 1.2, tol * 0.25);
    let h = HMatrix::build_between(&row_tree, &col_tree, &src).unwrap();
    let opts = H2Options::new(tol).with_weight(BasisWeight::Global);
    let h2 = H2Matrix::from_hmatrix_between(&row_tree, &col_tree, &h, &opts).unwrap();
    assert!(h2.far_count() > 0);
    check_basis_orthonormal(h2.row_basis());
    check_basis_orthonormal(h2.col_basis());

    let mut rng = Rng::new(73);
    let x: Mat<T> = random(col_tree.n(), 3, &mut rng);
    let mut y_h = vec![T::zero(); row_tree.n() * 3];
    let mut y_h2 = vec![T::zero(); row_tree.n() * 3];
    h.product(x.col_major(), &mut y_h, 3).unwrap();
    h2.product(x.col_major(), &mut y_h2, 3).unwrap();
    let yh = Mat::from_col_major(row_tree.n(), 3, y_h);
    let yh2 = Mat::from_col_major(row_tree.n(), 3, y_h2);
    let rel = distance(&yh, &yh2) / frobenius(&yh);
    assert!(
        rel <= 25.0 * tol,
        "H2 rectangular product rel error {rel:.3e}"
    );
}

fn h2_lu_preconditioner_and_gmres<T: Sample>() {
    let (tol, tree, h) = build_unsymmetric_h::<T>(2.5);
    let hlu_ref = h.lu(tol * 0.5, 0.0).unwrap();

    let n = tree.n();
    let mut rng = Rng::new(97);
    let r_exact: Mat<T> = random(n, 3, &mut rng);
    let mut z_ref_exact = vec![T::zero(); n * 3];
    hlu_ref
        .apply_block(r_exact.col_major(), &mut z_ref_exact, 3, n)
        .unwrap();
    let h2lu_exact = h
        .lu(tol * 0.5, 0.0)
        .unwrap()
        .into_h2(&tree, &H2Options::new(0.0))
        .unwrap();
    let mut z_h2_exact = vec![T::zero(); n * 3];
    h2lu_exact
        .apply_block(r_exact.col_major(), &mut z_h2_exact, 3, n)
        .unwrap();
    let mr_exact = Mat::from_col_major(n, 3, z_ref_exact);
    let mh_exact = Mat::from_col_major(n, 3, z_h2_exact);
    let exact_rel = distance(&mr_exact, &mh_exact) / frobenius(&mr_exact);
    let round_bound = LAPACK_THRESHOLD * (n as f64) * T::UNIT_ROUNDOFF;
    assert!(
        exact_rel <= round_bound,
        "H2Lu(tol=0) apply_block rel error {exact_rel:.3e} exceeds machine rounding {round_bound:.3e}"
    );

    let hlu_for_h2 = h.lu(tol * 0.5, 0.0).unwrap();
    let opts = H2Options::new(tol);
    let h2lu = hlu_for_h2.into_h2(&tree, &opts).unwrap();

    assert_eq!(
        h2lu.bytes(),
        h2lu.basis_bytes() + h2lu.near_bytes() + h2lu.far_bytes() + h2lu.pivot_bytes()
    );
    assert_eq!(h2lu.bytes(), h2lu.stored() * std::mem::size_of::<T>());
    check_basis_orthonormal(h2lu.l_row_basis());
    check_basis_orthonormal(h2lu.l_col_basis());
    check_basis_orthonormal(h2lu.u_row_basis());
    check_basis_orthonormal(h2lu.u_col_basis());

    for nrhs in [1usize, 5] {
        let r: Mat<T> = random(n, nrhs, &mut rng);
        let mut z_ref = vec![T::zero(); n * nrhs];
        let mut z_h2 = vec![T::zero(); n * nrhs];
        hlu_ref
            .apply_block(r.col_major(), &mut z_ref, nrhs, n)
            .unwrap();
        h2lu.apply_block(r.col_major(), &mut z_h2, nrhs, n).unwrap();
        let mr = Mat::from_col_major(n, nrhs, z_ref);
        let mh = Mat::from_col_major(n, nrhs, z_h2);
        let rel = distance(&mr, &mh) / frobenius(&mr);
        assert!(
            rel <= 50.0 * tol,
            "H2Lu apply_block(s={nrhs}) rel error {rel:.3e} exceeds bound for tol={tol:.1e}"
        );
    }

    let h2_op = H2Matrix::from_hmatrix(&tree, &h, &opts).unwrap();
    let b: Mat<T> = random(n, 1, &mut rng);
    let ktol = if T::UNIT_ROUNDOFF > 1e-10 { 1e-4 } else { 1e-9 };
    let settings = KrylovSettings::default().with_tol(ktol);
    let res = gmres(&h2_op, b.col_major(), &h2lu, &settings, None).unwrap();
    assert!(res.converged, "GMRES with H2Lu did not converge");
    assert!(
        res.iters <= 6,
        "GMRES with H2Lu took {} iterations (expected <= 6)",
        res.iters
    );

    let b_many: Mat<T> = random(n, 3, &mut rng);
    let res_block =
        gmres_block(&h2_op, b_many.col_major(), 3, &h2lu, &settings, None, None).unwrap();
    assert!(
        res_block.converged,
        "block GMRES with H2Lu did not converge"
    );
}

#[test]
fn h2_properties_on_every_scalar() {
    on_every_scalar!(h2_square_and_symmetric);
    on_every_scalar!(h2_rectangular_and_global_weight);
    on_every_scalar!(h2_lu_preconditioner_and_gmres);
}

#[test]
fn h2_thread_determinism_and_mixed_precision() {
    type C = Complex<f64>;
    let (tree, src) = KernelSource::<C>::unsymmetric_grid(14, 14, 12, 1.5, 1e-6, 3.0);
    let h = HMatrix::build(&tree, &src).unwrap();
    let opts = H2Options::new(1e-4);
    let h2 = H2Matrix::from_hmatrix(&tree, &h, &opts).unwrap();
    let h2lu = h.lu(1e-4, 0.0).unwrap().into_h2(&tree, &opts).unwrap();

    let n = tree.n();
    let mut rng = Rng::new(131);
    let x: Mat<C> = random(n, 8, &mut rng);

    let mut y1 = vec![C::zero(); n * 8];
    let mut z1 = vec![C::zero(); n * 8];
    on(1, || {
        h2.apply_block(x.col_major(), &mut y1, 8);
        h2lu.apply_block(x.col_major(), &mut z1, 8, n).unwrap();
    });
    for &t in &THREADS {
        let mut yt = vec![C::zero(); n * 8];
        let mut zt = vec![C::zero(); n * 8];
        on(t, || {
            h2.apply_block(x.col_major(), &mut yt, 8);
            h2lu.apply_block(x.col_major(), &mut zt, 8, n).unwrap();
        });
        assert_eq!(y1, yt, "H2Matrix::apply_block differed on {t} threads");
        assert_eq!(z1, zt, "H2Lu::apply_block differed on {t} threads");
    }

    let round_tol = 1e-3;
    let round_bound = (n as f64).sqrt() * round_tol;
    let h_rounded = h.clone().rounded(round_tol);
    let h_rounded_bytes = h_rounded.bytes();
    assert!(h_rounded_bytes < h.bytes());
    let h2_from_rounded = h_rounded.into_h2(&tree, &opts).unwrap();
    assert!(
        h2_from_rounded.near_bytes() < h2.near_bytes(),
        "rounded HMatrix near leaves ({}) must stay reduced below unrounded ({})",
        h2_from_rounded.near_bytes(),
        h2.near_bytes()
    );
    assert!(
        h2_from_rounded.far_bytes() < h2.far_bytes(),
        "rounded HMatrix far couplings ({}) must stay reduced below unrounded ({})",
        h2_from_rounded.far_bytes(),
        h2.far_bytes()
    );
    let mut y_hr = vec![C::zero(); n * 8];
    h2_from_rounded.apply_block(x.col_major(), &mut y_hr, 8);
    let mr = Mat::from_col_major(n, 8, y1.clone());
    let mhr = Mat::from_col_major(n, 8, y_hr);
    assert!(distance(&mr, &mhr) / frobenius(&mr) <= round_bound);

    let h2_rounded = h2.clone().rounded(round_tol);
    assert!(h2_rounded.bytes() < h2.bytes());
    let mut y_r = vec![C::zero(); n * 8];
    h2_rounded.apply_block(x.col_major(), &mut y_r, 8);
    let m2r = Mat::from_col_major(n, 8, y_r);
    assert!(distance(&mr, &m2r) / frobenius(&mr) <= round_bound);

    let h2lu_demoted = h2lu.demoted();
    assert_eq!(h2lu_demoted.bytes() * 2, h2lu.bytes());
    let h2lu_rounded = h2lu.rounded(round_tol);
    assert!(h2lu_rounded.bytes() < h2lu_demoted.bytes() * 2);
    let mut z_r = vec![C::zero(); n * 8];
    h2lu_rounded
        .apply_block(x.col_major(), &mut z_r, 8, n)
        .unwrap();
    let mz1 = Mat::from_col_major(n, 8, z1.clone());
    let mzr = Mat::from_col_major(n, 8, z_r);
    assert!(distance(&mz1, &mzr) / frobenius(&mz1) <= round_bound);

    let mixed_demoted = MixedPrecision::new(h2lu_demoted);
    let b_d: Mat<C> = random(n, 1, &mut rng);
    let res_d = gmres(
        &h2,
        b_d.col_major(),
        &mixed_demoted,
        &KrylovSettings::default().with_tol(1e-9),
        None,
    )
    .unwrap();
    assert!(
        res_d.converged,
        "MixedPrecision H2Lu::demoted GMRES did not converge"
    );

    let h2_low = h2.demoted();
    assert_eq!(h2_low.stored(), h2.stored());
    assert_eq!(h2_low.bytes() * 2, h2.bytes());

    let h_low = h.demoted();
    let h2lu_low = h_low
        .lu(1e-3, 0.0)
        .unwrap()
        .into_h2(&tree, &H2Options::new(1e-3))
        .unwrap();
    let mixed = MixedPrecision::new(h2lu_low);
    let b: Mat<C> = random(n, 1, &mut rng);
    let res = gmres(
        &h2,
        b.col_major(),
        &mixed,
        &KrylovSettings::default().with_tol(1e-9),
        None,
    )
    .unwrap();
    assert!(res.converged, "MixedPrecision H2Lu GMRES did not converge");
}

#[test]
fn h2_compression_and_hybrid_couplings_on_larger_grid() {
    type C = Complex<f64>;
    let (tree, src) = KernelSource::<C>::symmetric_grid(20, 20, 16, 1.5, 1e-6, 2.0);
    let h = HMatrix::build(&tree, &src).unwrap();
    let h_bytes = h.bytes();
    let h2 = h.into_h2(&tree, &H2Options::new(1e-4)).unwrap();
    assert!(
        h2.bytes() < h_bytes,
        "expected H2 ({}) to compress below HMatrix ({})",
        h2.bytes(),
        h_bytes
    );
    let h_rounded = HMatrix::build(&tree, &src).unwrap().rounded(1e-3);
    let h_rounded_bytes = h_rounded.bytes();
    let h2_rounded = h_rounded.into_h2(&tree, &H2Options::new(1e-4)).unwrap();
    assert!(
        h2_rounded.bytes() < h_rounded_bytes,
        "expected rounded H2 ({}) to stay below rounded HMatrix ({h_rounded_bytes})",
        h2_rounded.bytes()
    );

    let h2_stream = H2Matrix::build_symmetric(&tree, &src, &H2Options::new(1e-4)).unwrap();
    assert!(h2_stream.is_symmetric() && h2_stream.bytes() < h_bytes);
    assert!(h2_stream.product_bytes(4) > 0);
    assert_eq!(h2_stream.product_bytes(0), 0);

    let n = tree.n();
    let diag = h2_stream.diagonal();
    assert_eq!(diag.len(), n);
    let mut e_j = vec![C::zero(); n];
    let mut col_j = vec![C::zero(); n];
    let entry_bound = LAPACK_THRESHOLD * (n as f64) * C::EPSILON;
    for j in [0usize, 17, n / 2, n - 1] {
        e_j.fill(C::zero());
        e_j[j] = C::one();
        h2_stream.apply(&e_j, &mut col_j);
        assert!((diag[j] - col_j[j]).norm() <= entry_bound * col_j[j].norm().max(1.0));
        for i in [0usize, 13, j, n / 3, n - 1] {
            let val = h2_stream.entry(i, j);
            let diff = (val - col_j[i]).norm();
            assert!(
                diff <= entry_bound * col_j[i].norm().max(1.0),
                "H2Matrix::entry({i}, {j}) mismatch: diff={diff:.3e}"
            );
        }
    }
}

fn h2_native_lu_exact_and_approx<T: Sample>() {
    let mut rng = Rng::new(71);
    let aca_tol = T::UNIT_ROUNDOFF.sqrt();
    let h2_tol = T::UNIT_ROUNDOFF.sqrt();
    let opts = H2Options::new(h2_tol);
    let approx_tol = T::UNIT_ROUNDOFF.powf(0.25);

    for (nx, ny, leaf, symmetric) in [
        (10usize, 10usize, 12usize, true),
        (10usize, 10usize, 12usize, false),
        (11usize, 9usize, 10usize, true),
        (11usize, 9usize, 10usize, false),
    ] {
        let (tree, src) = if symmetric {
            KernelSource::<T>::symmetric_grid(nx, ny, leaf, 1.5, aca_tol, 1.2)
        } else {
            KernelSource::<T>::unsymmetric_grid(nx, ny, leaf, 1.5, aca_tol, 1.2)
        };
        let n = tree.n();
        let h2 = if symmetric {
            H2Matrix::build_symmetric(&tree, &src, &opts).unwrap()
        } else {
            H2Matrix::build(&tree, &src, &opts).unwrap()
        };

        let exact_lu = h2.lu(0.0, 0.0).unwrap();
        assert_eq!(exact_lu.raised(), 0);
        assert!(exact_lu.bytes() > 0);
        assert_eq!(
            exact_lu.bytes(),
            exact_lu.basis_bytes()
                + exact_lu.near_bytes()
                + exact_lu.far_bytes()
                + exact_lu.pivot_bytes()
        );

        let nrhs = 4usize;
        let b: Mat<T> = random(n, nrhs, &mut rng);
        let mut x = vec![T::zero(); n * nrhs];
        exact_lu
            .apply_block(b.col_major(), &mut x, nrhs, n)
            .unwrap();
        let mut ax = vec![T::zero(); n * nrhs];
        h2.apply_block(&x, &mut ax, nrhs);
        let m_ax = Mat::from_col_major(n, nrhs, ax);
        let exact_bound = LAPACK_THRESHOLD * (n as f64) * T::EPSILON;
        let rel = distance(&m_ax, &b) / frobenius(&b);
        assert!(
            rel <= exact_bound,
            "native H2Lu exact solve failed (sym={symmetric}, {nx}x{ny}): rel={rel:.3e} > {exact_bound:.3e}"
        );

        let mut x1 = vec![T::zero(); n];
        exact_lu.apply(b.col(0), &mut x1).unwrap();
        let mut ax1 = vec![T::zero(); n];
        h2.apply(&x1, &mut ax1);
        let m_ax1 = Mat::from_col_major(n, 1, ax1);
        let m_b1 = Mat::from_col_major(n, 1, b.col(0).to_vec());
        let rel1 = distance(&m_ax1, &m_b1) / frobenius(&m_b1);
        assert!(rel1 <= exact_bound);

        let approx_lu = h2.lu(approx_tol, 0.0).unwrap();
        let settings = KrylovSettings::default()
            .with_tol(T::UNIT_ROUNDOFF.sqrt())
            .with_max_iter(40);
        let res = gmres(&h2, b.col(0), &approx_lu, &settings, None).unwrap();
        assert!(
            res.converged,
            "native H2Lu approx GMRES did not converge (sym={symmetric}, {nx}x{ny})"
        );
        let blk = gmres_block(&h2, b.col_major(), nrhs, &approx_lu, &settings, None, None).unwrap();
        assert!(
            blk.converged,
            "native H2Lu approx block GMRES did not converge (sym={symmetric}, {nx}x{ny})"
        );
    }
}

#[test]
fn h2_native_lu_exact_and_approx_on_every_scalar() {
    on_every_scalar!(h2_native_lu_exact_and_approx);
}

#[test]
fn h2_native_lu_thread_determinism_into_lu_and_demoted() {
    type C = Complex<f64>;
    let (tree, src) = KernelSource::<C>::symmetric_grid(16, 16, 16, 1.5, 1e-6, 1.8);
    let n = tree.n();
    let opts = H2Options::new(1e-4);
    let h2 = H2Matrix::build_symmetric(&tree, &src, &opts).unwrap();
    let fac = h2.lu(1e-3, 0.0).unwrap();
    let fac_into = h2.clone().into_lu(1e-3, 0.0).unwrap();

    let mut rng = Rng::new(83);
    let x: Mat<C> = random(n, 8, &mut rng);
    let mut z1 = vec![C::zero(); n * 8];
    let mut z_into = vec![C::zero(); n * 8];
    on(1, || {
        fac.apply_block(x.col_major(), &mut z1, 8, n).unwrap();
        fac_into
            .apply_block(x.col_major(), &mut z_into, 8, n)
            .unwrap();
    });
    assert_eq!(z1, z_into);

    for &t in &THREADS {
        let mut zt = vec![C::zero(); n * 8];
        let fac_t = on(t, || h2.lu(1e-3, 0.0).unwrap());
        on(t, || {
            fac_t.apply_block(x.col_major(), &mut zt, 8, n).unwrap();
        });
        assert_eq!(z1, zt, "native H2Lu differed on {t} threads");
    }

    let fac_low = fac.demoted();
    assert_eq!(fac_low.bytes() * 2, fac.bytes());
    let mixed = MixedPrecision::new(fac_low);
    let b: Mat<C> = random(n, 1, &mut rng);
    let res = gmres(
        &h2,
        b.col_major(),
        &mixed,
        &KrylovSettings::default().with_tol(1e-9),
        None,
    )
    .unwrap();
    assert!(res.converged, "MixedPrecision H2Lu::demoted GMRES failed");
}

#[test]
fn h2_native_lu_matched_unsymmetric_and_entry_cache_consistency() {
    type C = Complex<f64>;
    let nx = 14usize;
    let ny = 14usize;
    let n = nx * ny;
    let mut pts = Vec::with_capacity(n);
    for iy in 0..ny {
        for ix in 0..nx {
            pts.push([ix as f64 / nx as f64, iy as f64 / ny as f64, 0.0]);
        }
    }
    let perm: Vec<usize> = (0..n).map(|i| (i * 37 + 19) % n).collect();
    let supports: Vec<Bounds> = pts.iter().map(|&p| Bounds::point(p)).collect();
    let tree = ClusterTree::bisected(&supports, 16, Halving::Median).unwrap();
    let boxes = tree.bounds(|i| supports[i]);

    struct MatchedLike {
        pts: Vec<[f64; 3]>,
        perm: Vec<usize>,
        boxes: Vec<Bounds>,
    }

    impl Entries<C> for MatchedLike {
        fn entry(&self, i: usize, j: usize) -> C {
            let pi = self.pts[self.perm[i]];
            let pj = self.pts[j];
            let dx = pi[0] - pj[0];
            let dy = pi[1] - pj[1];
            let r = (dx * dx + dy * dy).sqrt();
            let near = if i == j { 4.0 } else { 0.0 };
            let phase = 1.5 * r;
            let inv = 1.0 / (r + 0.08);
            let scale = 1.0 + 0.25 * pi[0] - 0.15 * pj[1];
            C::new(near + scale * inv * phase.cos(), scale * inv * phase.sin())
        }
    }

    impl BlockSource<C> for MatchedLike {
        fn admissible(&self, rows: usize, cols: usize) -> bool {
            self.boxes[rows].apart(&self.boxes[cols], 1.5)
        }

        fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<C>> {
            cross(self, rows, cols, Bound::Relative(1e-6))
        }
    }

    let src = MatchedLike { pts, perm, boxes };
    let opts = H2Options::new(1e-6);
    let h2 = H2Matrix::build(&tree, &src, &opts).unwrap();

    let lu_exact = h2.lu(0.0, 0.0).unwrap();
    assert_eq!(lu_exact.raised(), 0);
    let mut rng = Rng::new(97);
    let b: Mat<C> = random(n, 4, &mut rng);
    let mut x = vec![C::zero(); n * 4];
    lu_exact.apply_block(b.col_major(), &mut x, 4, n).unwrap();
    let mut ax = vec![C::zero(); n * 4];
    h2.apply_block(&x, &mut ax, 4);
    let exact_bound = LAPACK_THRESHOLD * (n as f64) * C::EPSILON;
    let rel = distance(&Mat::from_col_major(n, 4, ax), &b) / frobenius(&b);
    assert!(
        rel <= exact_bound,
        "matched-like native H2Lu exact solve rel={rel:.3e} > {exact_bound:.3e}"
    );

    let lu_pc = h2.lu(1e-6, 0.0).unwrap();
    assert_eq!(lu_pc.raised(), 0);
    let res = gmres_block(
        &h2,
        b.col_major(),
        4,
        &lu_pc,
        &KrylovSettings::default().with_tol(1e-9).with_max_iter(15),
        None,
        None,
    )
    .unwrap();
    assert!(
        res.converged,
        "matched-like native H2Lu(1e-6) GMRES did not converge in 15 iters (got {} iters)",
        res.iters
    );

    let entry_bound = LAPACK_THRESHOLD * (n as f64) * C::EPSILON;
    let mut e = vec![C::zero(); n];
    let mut col_vec = vec![C::zero(); n];
    for &j in &[0usize, 11, n / 2, n - 1] {
        e.fill(C::zero());
        e[j] = C::one();
        h2.apply(&e, &mut col_vec);
        for i in 0..n {
            let val = h2.entry(i, j);
            assert!((val - col_vec[i]).norm() <= entry_bound * col_vec[i].norm().max(1.0));
        }
    }
    let round_tol = 1e-3;
    let h2_r = h2.clone().rounded(round_tol);
    let round_bound = (n as f64).sqrt() * round_tol;
    for i in [0usize, 17, n - 1] {
        let mut row_err_sq = 0.0;
        let mut row_ref_sq = 0.0;
        for j in 0..n {
            let a = h2.entry(i, j);
            let b_val = h2_r.entry(i, j);
            row_err_sq += (a - b_val).norm_sqr();
            row_ref_sq += a.norm_sqr();
        }
        assert!(row_err_sq.sqrt() <= round_bound * row_ref_sq.sqrt().max(1.0));
    }
}

#[test]
fn h2_dense_block_matches_entry_across_layouts_and_rounded() {
    type C = Complex<f64>;
    let (nx, ny) = (16usize, 10usize);
    let n = nx * ny;
    let (sym_tree, sym_src) = KernelSource::<C>::symmetric_grid(nx, ny, 16, 1.4, 1e-6, 1.5);
    let (gen_tree, gen_src) = KernelSource::<C>::unsymmetric_grid(nx, ny, 16, 1.4, 1e-6, 1.5);
    let opts = H2Options::new(1e-6);
    let h2_sym = H2Matrix::build_symmetric(&sym_tree, &sym_src, &opts).unwrap();
    let h2_gen = H2Matrix::build(&gen_tree, &gen_src, &opts).unwrap();
    let h2_rnd = h2_gen.clone().rounded(1e-3);

    let permuted_rows: Vec<usize> = (0..45).map(|k| (k * 37 + 11) % n).collect();
    let permuted_cols: Vec<usize> = (0..38).map(|k| (k * 53 + 7) % n).collect();
    let dup_rows = vec![5, 120, 5, 17, 120];
    let single_row = vec![73usize];
    let all_cols: Vec<usize> = (0..n).collect();
    let cases: [(&[usize], &[usize]); 4] = [
        (&permuted_rows, &permuted_cols),
        (&dup_rows, &permuted_cols),
        (&single_row, &all_cols),
        (&all_cols, &single_row),
    ];

    let bound = LAPACK_THRESHOLD * (n as f64) * C::EPSILON;
    for mat in [&h2_sym, &h2_gen, &h2_rnd] {
        for &(rows, cols) in &cases {
            let mut got = vec![C::zero(); rows.len() * cols.len()];
            mat.dense_block(rows, cols, &mut got).unwrap();
            let mut max_err = 0.0_f64;
            let mut max_ref = 1.0_f64;
            for (j, &col) in cols.iter().enumerate() {
                for (i, &row) in rows.iter().enumerate() {
                    let expected = mat.entry(row, col);
                    max_err = max_err.max((got[j * rows.len() + i] - expected).norm());
                    max_ref = max_ref.max(expected.norm());
                }
            }
            assert!(
                max_err <= bound * max_ref,
                "dense_block mismatch: max_err={max_err:.3e} > {:.3e}",
                bound * max_ref
            );
        }
        let mut empty = Vec::new();
        mat.dense_block(&[], &single_row, &mut empty).unwrap();
        assert!(matches!(
            mat.dense_block(&single_row, &permuted_cols, &mut empty),
            Err(RslabError::DimensionMismatch { .. })
        ));
        let mut one = vec![C::zero(); 1];
        assert!(matches!(
            mat.dense_block(&[n], &[0], &mut one),
            Err(RslabError::InvalidInput(_))
        ));
        assert!(matches!(
            mat.dense_block(&[0], &[n], &mut one),
            Err(RslabError::InvalidInput(_))
        ));
    }

    let (row_tree, col_tree, rsrc) = KernelSource::<C>::rectangular_grids(96, 128, 16, 1.5, 1e-6);
    let h2_rect = H2Matrix::build_between(&row_tree, &col_tree, &rsrc, &opts).unwrap();
    let r_rows: Vec<usize> = (0..30).map(|k| (k * 29 + 3) % 96).collect();
    let r_cols: Vec<usize> = (0..40).map(|k| (k * 43 + 5) % 128).collect();
    let mut got = vec![C::zero(); r_rows.len() * r_cols.len()];
    h2_rect.dense_block(&r_rows, &r_cols, &mut got).unwrap();
    for (j, &col) in r_cols.iter().enumerate() {
        for (i, &row) in r_rows.iter().enumerate() {
            let expected = h2_rect.entry(row, col);
            assert!(
                (got[j * r_rows.len() + i] - expected).norm() <= bound * expected.norm().max(1.0)
            );
        }
    }
}

#[test]
fn h2_per_block_error_entries_trait_and_memory_plan() {
    type C = Complex<f64>;
    let tol = 1e-4;
    let (tree, src) = KernelSource::<C>::unsymmetric_grid(16, 12, 16, 1.5, tol, 1.8);
    let h = HMatrix::build(&tree, &src).unwrap();
    let h2 = H2Matrix::from_hmatrix(&tree, &h, &H2Options::new(tol)).unwrap();

    let clusters = tree.clusters();
    let order = tree.order();
    let mut buf_h = Vec::new();
    let mut buf_h2 = Vec::new();
    for ci in 0..clusters.len() {
        if clusters[ci].children.is_some() {
            continue;
        }
        let rows = &order[clusters[ci].start..clusters[ci].start + clusters[ci].len];
        for cj in 0..clusters.len() {
            if clusters[cj].children.is_some() || !src.admissible(ci, cj) {
                continue;
            }
            let cols = &order[clusters[cj].start..clusters[cj].start + clusters[cj].len];
            let len = rows.len() * cols.len();
            buf_h.resize(len, C::zero());
            buf_h2.resize(len, C::zero());
            h.dense(rows, cols, &mut buf_h);
            h2.dense(rows, cols, &mut buf_h2);
            let mut err_sq = 0.0_f64;
            let mut ref_sq = 0.0_f64;
            for (&a, &b) in buf_h.iter().zip(&buf_h2) {
                err_sq += (a - b).norm_sqr();
                ref_sq += a.norm_sqr();
            }
            assert!(
                err_sq.sqrt() <= tol * ref_sq.sqrt().max(1.0),
                "leaf far block ({ci}, {cj}) error {:.3e} exceeded tol {tol:.3e}",
                err_sq.sqrt() / ref_sq.sqrt().max(1.0)
            );
        }
    }

    let (r_ids, c_ids, lr_h) = (0..clusters.len())
        .find_map(|ci| {
            (0..clusters.len()).find_map(|cj| {
                if !src.admissible(ci, cj) {
                    return None;
                }
                let r = &order[clusters[ci].start..clusters[ci].start + clusters[ci].len];
                let c = &order[clusters[cj].start..clusters[cj].start + clusters[cj].len];
                cross(&h, r, c, Bound::Relative(tol)).map(|lr| (r, c, lr))
            })
        })
        .unwrap();
    let lr_h2 = cross(&h2, r_ids, c_ids, Bound::Relative(tol)).unwrap();
    assert!(lr_h.rank() > 0 && lr_h2.rank() > 0);

    let plan = h2.lu_memory_plan(tol, 4).unwrap();
    let native_lu = h2.lu(tol, 0.0).unwrap();
    assert_eq!(plan.analysis_bytes, h2.bytes() as u64);
    assert!(plan.factor_bytes >= native_lu.bytes() as u64);
    assert!(plan.peak_bytes() >= plan.resident_bytes() + plan.solve_bytes);
    assert!(native_lu.apply_bytes(4) > 0);
    assert_eq!(native_lu.apply_bytes(0), 0);

    let hlu = h.lu(tol, 0.0).unwrap();
    let h2lu = hlu.into_h2(&tree, &H2Options::new(tol)).unwrap();
    assert!(h2lu.apply_bytes(4) > 0);
    assert_eq!(h2lu.apply_bytes(0), 0);
}

#[test]
fn h2_native_lu_oscillatory_accuracy_matches_hlu() {
    type C = Complex<f64>;
    let rf_tol = 3e-4;
    let (rf_tree, mut rf_src) = KernelSource::<C>::unsymmetric_grid(16, 16, 16, 1.5, rf_tol, 8.0);
    rf_src.diagonal = C::new(2.5, 0.4);
    let n = rf_tree.n();
    let mut rng = Rng::new(71);
    let rhs: Vec<C> = (0..n).map(|_| C::sample(&mut rng)).collect();
    let settings = KrylovSettings::default().with_tol(1e-8).with_max_iter(60);
    let h_rf = HMatrix::build(&rf_tree, &rf_src).unwrap();
    let hlu_rf = h_rf.lu(rf_tol, 0.0).unwrap();
    let hlu_res = gmres(&h_rf, &rhs, &hlu_rf, &settings, None).unwrap();
    let h2_rf = H2Matrix::from_hmatrix(&rf_tree, &h_rf, &H2Options::new(rf_tol)).unwrap();
    let native_rf = h2_rf.into_lu(rf_tol, 0.0).unwrap();
    let rf_res = gmres(&h_rf, &rhs, &native_rf, &settings, None).unwrap();
    assert!(
        rf_res.converged && rf_res.iters <= hlu_res.iters + 2,
        "oscillatory native H2Lu degraded vs H-LU: native={} iters (rel={:.3e}), hlu={} iters",
        rf_res.iters,
        rf_res.final_res,
        hlu_res.iters
    );
}

#[test]
fn h2_native_lu_is_scale_invariant() {
    struct ScaledSource<'a, S> {
        inner: &'a S,
        scale: f64,
    }
    impl<S: Entries<f64>> Entries<f64> for ScaledSource<'_, S> {
        fn entry(&self, row: usize, col: usize) -> f64 {
            self.scale * self.inner.entry(row, col)
        }
    }
    impl<S: BlockSource<f64>> BlockSource<f64> for ScaledSource<'_, S> {
        fn admissible(&self, rows: usize, cols: usize) -> bool {
            self.inner.admissible(rows, cols)
        }
        fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<f64>> {
            let lr = self.inner.low_rank(rows, cols)?;
            let (u, v) = lr.factors();
            let u_scaled = Mat::from_fn(u.rows(), u.cols(), |i, j| self.scale * u.get(i, j));
            Some(LowRank::from_mats(u_scaled, v.to_mat()))
        }
    }

    let (tree, src) = KernelSource::<f64>::unsymmetric_grid(16, 16, 16, 1.5, 1e-4, 0.0);
    let n = tree.n();
    let mut rng = Rng::new(113);
    let rhs: Mat<f64> = random(n, 1, &mut rng);
    let opts = H2Options::new(1e-4);

    let h2_base = H2Matrix::build(&tree, &src, &opts).unwrap();
    let lu_base = h2_base.lu(1e-4, 0.0).unwrap();
    let mut x_base = vec![0.0; n];
    lu_base.apply(rhs.col_major(), &mut x_base).unwrap();
    let mut r_base = vec![0.0; n];
    h2_base.apply(&x_base, &mut r_base);
    let rel_base = distance(&Mat::from_col_major(n, 1, r_base), &rhs) / frobenius(&rhs);

    for scale in [1e-6, 1e6] {
        let scaled = ScaledSource { inner: &src, scale };
        let h2_s = H2Matrix::build(&tree, &scaled, &opts).unwrap();
        let lu_s = h2_s.lu(1e-4, 0.0).unwrap();
        assert_eq!(
            lu_s.bytes(),
            lu_base.bytes(),
            "native H2Lu storage must be invariant under scalar scaling {scale}"
        );
        let rhs_s = Mat::from_fn(n, 1, |i, _| rhs[(i, 0)] * scale);
        let mut x_s = vec![0.0; n];
        lu_s.apply(rhs_s.col_major(), &mut x_s).unwrap();
        let mut r_s = vec![0.0; n];
        h2_s.apply(&x_s, &mut r_s);
        let rel_s = distance(&Mat::from_col_major(n, 1, r_s), &rhs_s) / frobenius(&rhs_s);
        let scale_bound = LAPACK_THRESHOLD * (n as f64) * f64::EPSILON;
        assert!(
            (rel_s - rel_base).abs() <= scale_bound,
            "scale {scale}: rel_s={rel_s:.3e} diverged from rel_base={rel_base:.3e} (> {scale_bound:.3e})"
        );
    }
}

fn csc_from_triplets_rect<T: Scalar>(
    cols: usize,
    triplets: &[(usize, usize, T)],
) -> (Vec<usize>, Vec<usize>, Vec<T>) {
    let mut by_col: Vec<Vec<(usize, T)>> = (0..cols).map(|_| Vec::new()).collect();
    for &(r, c, v) in triplets {
        by_col[c].push((r, v));
    }
    let mut col_ptr = Vec::with_capacity(cols + 1);
    let mut row_idx = Vec::new();
    let mut values = Vec::new();
    col_ptr.push(0);
    for mut col in by_col {
        col.sort_unstable_by_key(|&(r, _)| r);
        for (r, v) in col {
            row_idx.push(r);
            values.push(v);
        }
        col_ptr.push(row_idx.len());
    }
    (col_ptr, row_idx, values)
}

fn dense_from_h2<T: Scalar>(h2: &H2Matrix<T>) -> Mat<T> {
    let n = h2.n();
    let idx: Vec<usize> = (0..n).collect();
    let mut out = Mat::zeros(n, n);
    h2.dense(&idx, &idx, out.col_major_mut());
    out
}

fn dense_sparse_mul_h2_mul_sparse_t<T: Scalar>(
    scale: T,
    left: SparseMap<'_, T>,
    h2: &H2Matrix<T>,
    right: SparseMap<'_, T>,
) -> Mat<T> {
    let a = dense_from_h2(h2);
    let mut tmp = Mat::zeros(left.rows, a.cols());
    for j in 0..left.cols {
        for k in left.col_ptr[j]..left.col_ptr[j + 1] {
            let r = left.row_idx[k];
            let lv = left.values[k];
            for c in 0..a.cols() {
                tmp[(r, c)] = tmp[(r, c)] + lv * a[(j, c)];
            }
        }
    }
    let mut out = Mat::zeros(left.rows, right.rows);
    for c_src in 0..right.cols {
        for k in right.col_ptr[c_src]..right.col_ptr[c_src + 1] {
            let c_tgt = right.row_idx[k];
            let rv = scale * right.values[k];
            for r_tgt in 0..left.rows {
                out[(r_tgt, c_tgt)] = out[(r_tgt, c_tgt)] + rv * tmp[(r_tgt, c_src)];
            }
        }
    }
    out
}

#[test]
fn h2_compose_matches_explicit_product_with_restricted_cut_matched_and_far_sparse() {
    type C = Complex<f64>;
    let (nx, ny) = (16usize, 16usize);
    let n = nx * ny;
    let mut pts = Vec::with_capacity(n);
    for iy in 0..ny {
        for ix in 0..nx {
            pts.push([ix as f64 / nx as f64, iy as f64 / ny as f64, 0.0]);
        }
    }
    let supports: Vec<Bounds> = pts.iter().map(|&p| Bounds::point(p)).collect();
    let fine_tree = ClusterTree::bisected(&supports, 8, Halving::Median).unwrap();
    let target_tree = fine_tree.cut(16);

    let mut l_local: Vec<Option<usize>> = vec![None; n];
    let mut p_local: Vec<Option<usize>> = vec![None; n];
    let mut l_pts = Vec::new();
    let mut p_pts = Vec::new();
    for i in 0..n {
        if i % 3 != 0 {
            l_local[i] = Some(l_pts.len());
            l_pts.push(pts[i]);
        }
        if i % 2 == 0 {
            p_local[i] = Some(p_pts.len());
            p_pts.push(pts[i]);
        }
    }
    let l_tree = fine_tree.restricted(|u| l_local[u]).unwrap();
    let p_tree = fine_tree.restricted(|u| p_local[u]).unwrap();
    let tol = 1e-6_f64;
    let src_opts = H2Options::new(tol);

    let l_src = KernelSource {
        row_pts: l_pts.clone(),
        col_pts: l_pts.clone(),
        row_boxes: l_tree.bounds(|i| Bounds::point(l_pts[i])),
        col_boxes: l_tree.bounds(|i| Bounds::point(l_pts[i])),
        eta: 1.5,
        tol,
        diagonal: C::new(3.0, 0.25),
        wavenumber: 1.8,
        asymmetric: false,
    };
    let p_src = KernelSource {
        row_pts: p_pts.clone(),
        col_pts: p_pts.clone(),
        row_boxes: p_tree.bounds(|i| Bounds::point(p_pts[i])),
        col_boxes: p_tree.bounds(|i| Bounds::point(p_pts[i])),
        eta: 1.5,
        tol,
        diagonal: C::new(2.0, -0.1),
        wavenumber: 1.2,
        asymmetric: false,
    };
    let h2_l = H2Matrix::build_symmetric(&l_tree, &l_src, &src_opts)
        .unwrap()
        .rounded(tol);
    let h2_p = H2Matrix::build_symmetric(&p_tree, &p_src, &src_opts)
        .unwrap()
        .rounded(tol);

    let mut row_perm: Vec<usize> = (0..n).collect();
    let target_order = target_tree.order();
    row_perm.swap(target_order[0], target_order[n - 1]);
    row_perm.swap(target_order[17], target_order[35]);
    row_perm.swap(target_order[48], target_order[50]);

    let col_boxes = target_tree.bounds(|u| supports[u]);
    let row_boxes = target_tree.bounds(|u| {
        let orig = row_perm.iter().position(|&r| r == u).unwrap_or(u);
        supports[orig]
    });
    let admissible = |rc: usize, cc: usize| row_boxes[rc].apart(&col_boxes[cc], 1.5);

    let mut bl_trips = Vec::new();
    let mut cl_trips = Vec::new();
    for (u, loc) in l_local.iter().enumerate() {
        if let Some(lu) = *loc {
            bl_trips.push((row_perm[u], lu, C::new(1.0, 0.0)));
            cl_trips.push((u, lu, C::new(1.0, 0.0)));
        }
    }
    let mut bp_trips = Vec::new();
    let mut cp_trips = Vec::new();
    for (u, loc) in p_local.iter().enumerate() {
        if let Some(pu) = *loc {
            if pu % 7 == 0 {
                continue;
            }
            bp_trips.push((row_perm[u], pu, C::new(1.0, 0.0)));
            let partner = (u + 1) % n;
            bp_trips.push((row_perm[partner], pu, C::new(-0.5, 0.2)));
            cp_trips.push((u, pu, C::new(1.0, 0.0)));
        }
    }

    let (bl_p, bl_r, bl_v) = csc_from_triplets_rect(l_pts.len(), &bl_trips);
    let (cl_p, cl_r, cl_v) = csc_from_triplets_rect(l_pts.len(), &cl_trips);
    let (bp_p, bp_r, bp_v) = csc_from_triplets_rect(p_pts.len(), &bp_trips);
    let (cp_p, cp_r, cp_v) = csc_from_triplets_rect(p_pts.len(), &cp_trips);

    let bl_map = SparseMap {
        rows: n,
        cols: l_pts.len(),
        col_ptr: &bl_p,
        row_idx: &bl_r,
        values: &bl_v,
    };
    let cl_map = SparseMap {
        rows: n,
        cols: l_pts.len(),
        col_ptr: &cl_p,
        row_idx: &cl_r,
        values: &cl_v,
    };
    let bp_map = SparseMap {
        rows: n,
        cols: p_pts.len(),
        col_ptr: &bp_p,
        row_idx: &bp_r,
        values: &bp_v,
    };
    let cp_map = SparseMap {
        rows: n,
        cols: p_pts.len(),
        col_ptr: &cp_p,
        row_idx: &cp_r,
        values: &cp_v,
    };

    let mut sp_rows = Vec::new();
    let mut sp_cols = Vec::new();
    let mut sp_vals = Vec::new();
    for i in 0..n {
        sp_rows.push(i);
        sp_cols.push(i);
        sp_vals.push(C::new(5.0, -0.3));
    }
    let mut far_pair = None;
    for (rc, r_cl) in target_tree.clusters().iter().enumerate() {
        if r_cl.children.is_some() || r_cl.len == 0 {
            continue;
        }
        for (cc, c_cl) in target_tree.clusters().iter().enumerate() {
            if c_cl.children.is_some() || c_cl.len == 0 {
                continue;
            }
            if admissible(rc, cc) {
                far_pair = Some((target_order[r_cl.start], target_order[c_cl.start]));
                break;
            }
        }
        if far_pair.is_some() {
            break;
        }
    }
    let (far_u0, far_u1) = far_pair.expect("expected at least one admissible target leaf pair");
    sp_rows.push(far_u0);
    sp_cols.push(far_u1);
    sp_vals.push(C::new(0.75, -0.4));
    let sparse = crate::GeneralCsc::from_triplets(n, &sp_rows, &sp_cols, &sp_vals).unwrap();

    let scale_l = C::new(0.0, 2.0);
    let scale_p = C::new(1.5, -0.5);
    let terms = [
        H2Term {
            scale: scale_l,
            matrix: &h2_l,
            left: bl_map,
            right: cl_map,
        },
        H2Term {
            scale: scale_p,
            matrix: &h2_p,
            left: bp_map,
            right: cp_map,
        },
    ];
    let compose_opts = H2Options::with_bound(Bound::Absolute(tol)).with_weight(BasisWeight::Global);

    let plan = H2ComposePlan::prepare(&target_tree, admissible, &terms, Some(&sparse)).unwrap();
    let mem_plan = plan.memory_plan(&compose_opts);
    assert!(mem_plan.analysis_bytes > 0);
    assert!(mem_plan.factor_peak_bytes >= mem_plan.factor_bytes);

    let wrapper_mem = H2Matrix::compose_memory_plan(
        &target_tree,
        admissible,
        &terms,
        Some(&sparse),
        &compose_opts,
    )
    .unwrap();
    assert_eq!(wrapper_mem, mem_plan);

    let composed = plan.compose(&compose_opts).unwrap();
    assert!(!composed.is_symmetric());
    assert!(composed.far_count() > 0);
    assert!(
        mem_plan.factor_bytes >= composed.bytes() as u64,
        "factor_bytes {} must bound composed.bytes() {}",
        mem_plan.factor_bytes,
        composed.bytes()
    );

    let mut exact = dense_sparse_mul_h2_mul_sparse_t(scale_l, bl_map, &h2_l, cl_map);
    let exact_p = dense_sparse_mul_h2_mul_sparse_t(scale_p, bp_map, &h2_p, cp_map);
    for c in 0..n {
        for r in 0..n {
            exact[(r, c)] += exact_p[(r, c)];
        }
    }
    for (c, cols) in sparse.col_ptr.windows(2).enumerate() {
        for k in cols[0]..cols[1] {
            exact[(sparse.row_idx[k], c)] += sparse.values[k];
        }
    }

    let got = dense_from_h2(&composed);
    let err = distance(&got, &exact);
    let err_bound = (n as f64) * tol;
    assert!(
        err <= err_bound,
        "composed error {err:.3e} exceeds absolute bound {err_bound:.3e}"
    );
    assert!((composed.entry(far_u0, far_u1) - exact[(far_u0, far_u1)]).magnitude() <= err_bound);

    let rel_opts = H2Options::with_bound(Bound::Relative(tol)).with_weight(BasisWeight::PerBlock);
    let composed_rel =
        H2Matrix::compose(&target_tree, admissible, &terms, Some(&sparse), &rel_opts).unwrap();
    let rel_err = distance(&dense_from_h2(&composed_rel), &exact) / frobenius(&exact);
    assert!(
        rel_err <= err_bound,
        "composed relative error {rel_err:.3e} exceeds bound {err_bound:.3e}"
    );

    let mut rng = Rng::new(71);
    let rhs: Mat<C> = random(n, 2, &mut rng);
    let lu = composed.clone().into_lu(tol, 0.0).unwrap();
    let mut x = vec![C::zero(); n * 2];
    lu.apply_block(rhs.col_major(), &mut x, 2, n).unwrap();
    let mut ax = vec![C::zero(); n * 2];
    composed.apply_block(&x, &mut ax, 2);
    let rel_res = distance(&Mat::from_col_major(n, 2, ax), &rhs) / frobenius(&rhs);
    let solve_bound = (n as f64) * tol;
    assert!(
        rel_res <= solve_bound,
        "composed into_lu rel_res={rel_res:.3e}"
    );
}

#[test]
fn h2_compose_plan_diagonal_unscaling_and_memory_plan() {
    type C = Complex<f64>;
    let tol = 1e-6_f64;
    let (tree, src) = KernelSource::<C>::unsymmetric_grid(12, 12, 16, 1.5, tol, 1.6);
    let n = tree.n();
    let h2 = H2Matrix::build(&tree, &src, &H2Options::new(tol))
        .unwrap()
        .rounded(tol);
    let admissible = |rc: usize, cc: usize| src.admissible(rc, cc);

    let mut d_left_trips = Vec::with_capacity(n);
    let mut d_right_trips = Vec::with_capacity(n);
    for i in 0..n {
        let exp = ((i % 7) as i32) - 3;
        let dl = C::new(10.0_f64.powi(exp), 0.1 * (i as f64 / n as f64));
        let dr = C::new(10.0_f64.powi(-exp), -0.05);
        d_left_trips.push((i, i, dl));
        d_right_trips.push((i, i, dr));
    }
    let (lp, lr, lv) = csc_from_triplets_rect(n, &d_left_trips);
    let (rp, rr, rv) = csc_from_triplets_rect(n, &d_right_trips);
    let left_map = SparseMap {
        rows: n,
        cols: n,
        col_ptr: &lp,
        row_idx: &lr,
        values: &lv,
    };
    let right_map = SparseMap {
        rows: n,
        cols: n,
        col_ptr: &rp,
        row_idx: &rr,
        values: &rv,
    };
    let scale = C::new(1.25, -0.75);
    let term = H2Term {
        scale,
        matrix: &h2,
        left: left_map,
        right: right_map,
    };
    let exact = dense_sparse_mul_h2_mul_sparse_t(scale, left_map, &h2, right_map);
    let exact_norm = frobenius(&exact);

    for (opts, is_abs) in [
        (
            H2Options::with_bound(Bound::Absolute(tol)).with_weight(BasisWeight::Global),
            true,
        ),
        (
            H2Options::with_bound(Bound::Relative(tol)).with_weight(BasisWeight::PerBlock),
            false,
        ),
    ] {
        let plan = H2ComposePlan::prepare(&tree, admissible, &[term], None).unwrap();
        let mem = plan.memory_plan(&opts);
        assert!(mem.analysis_bytes > 0);
        assert!(mem.factor_peak_bytes >= mem.factor_bytes);
        let composed = plan.compose(&opts).unwrap();
        assert!(
            mem.factor_bytes >= composed.bytes() as u64,
            "factor_bytes {} must bound composed.bytes() {}",
            mem.factor_bytes,
            composed.bytes()
        );
        let err = distance(&dense_from_h2(&composed), &exact);
        let bound = if is_abs {
            (n as f64) * tol
        } else {
            (n as f64) * tol * exact_norm
        };
        assert!(
            err <= bound,
            "diagonal unscaling compose error {err:.3e} exceeds bound {bound:.3e} (is_abs={is_abs})"
        );

        let base_dense = dense_from_h2(&composed);
        for &t in &THREADS {
            let par_dense = on(t, || {
                let p = H2ComposePlan::prepare(&tree, admissible, &[term], None).unwrap();
                dense_from_h2(&p.compose(&opts).unwrap())
            });
            let diff = distance(&par_dense, &base_dense);
            assert!(
                diff <= LAPACK_THRESHOLD * (n as f64) * f64::EPSILON * exact_norm,
                "thread count {t} diverged by {diff:.3e}"
            );
        }
    }
}

#[test]
fn h2_compose_handles_empty_terms_single_term_and_empty_columns() {
    let empty_tree = ClusterTree::new(
        Vec::new(),
        vec![super::Cluster {
            start: 0,
            len: 0,
            children: None,
        }],
    )
    .unwrap();
    let opts =
        H2Options::with_bound(Bound::Absolute(f64::EPSILON)).with_weight(BasisWeight::Global);
    let empty_h2 = H2Matrix::<f64>::compose(&empty_tree, |_, _| false, &[], None, &opts).unwrap();
    assert_eq!(empty_h2.n(), 0);

    let (tree, src) = KernelSource::<f64>::symmetric_grid(8, 8, 16, 1.5, 1e-6, 1.0);
    let n = tree.n();
    let h2_p = H2Matrix::build_symmetric(&tree, &src, &H2Options::new(1e-6)).unwrap();
    let admissible = |rc: usize, cc: usize| src.admissible(rc, cc);

    let zero_only = H2Matrix::<f64>::compose(&tree, admissible, &[], None, &opts).unwrap();
    assert_eq!(frobenius(&dense_from_h2(&zero_only)), 0.0);

    let order = tree.order();
    let sp = crate::GeneralCsc::from_triplets(
        n,
        &[order[0], order[0], order[n - 1]],
        &[order[0], order[n - 1], order[n - 1]],
        &[2.0_f64, -3.5_f64, 4.0_f64],
    )
    .unwrap();
    let sp_only = H2Matrix::compose(&tree, admissible, &[], Some(&sp), &opts).unwrap();
    let sp_dense = dense_from_h2(&sp_only);
    assert!(
        (sp_dense[(order[0], order[n - 1])] - (-3.5_f64)).abs() <= LAPACK_THRESHOLD * f64::EPSILON
    );
    assert!((sp_dense[(order[0], order[0])] - 2.0_f64).abs() <= LAPACK_THRESHOLD * f64::EPSILON);

    let mut left_trips = Vec::new();
    let mut right_trips = Vec::new();
    for j in (0..n).step_by(2) {
        left_trips.push((j, j, 1.0_f64));
        right_trips.push((j, j, 1.0_f64));
    }
    let (lp, lr, lv) = csc_from_triplets_rect(n, &left_trips);
    let (rp, rr, rv) = csc_from_triplets_rect(n, &right_trips);
    let term_p = H2Term {
        scale: 2.5_f64,
        matrix: &h2_p,
        left: SparseMap {
            rows: n,
            cols: n,
            col_ptr: &lp,
            row_idx: &lr,
            values: &lv,
        },
        right: SparseMap {
            rows: n,
            cols: n,
            col_ptr: &rp,
            row_idx: &rr,
            values: &rv,
        },
    };
    let term_zero = H2Term {
        scale: 0.0,
        ..term_p
    };
    let single = H2Matrix::compose(&tree, admissible, &[term_p, term_zero], None, &opts).unwrap();
    let exact = dense_sparse_mul_h2_mul_sparse_t(2.5, term_p.left, &h2_p, term_p.right);
    let err = distance(&dense_from_h2(&single), &exact);
    assert!(err <= LAPACK_THRESHOLD * (n as f64) * f64::EPSILON * frobenius(&exact));

    let bad_map = SparseMap {
        rows: n + 1,
        cols: n,
        col_ptr: &lp,
        row_idx: &lr,
        values: &lv,
    };
    assert!(matches!(
        H2Matrix::compose(
            &tree,
            admissible,
            &[H2Term {
                left: bad_map,
                ..term_p
            }],
            None,
            &opts
        ),
        Err(RslabError::DimensionMismatch { .. })
    ));
}
