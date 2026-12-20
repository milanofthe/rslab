//! Generic H2 benchmark on a 3D Helmholtz single-layer/double-layer surface
//! operator: compares memory, compression time, blockwise apply time, and
//! GMRES convergence between HMatrix/HLu and H2Matrix/H2Lu across leaf sizes.

use std::sync::Arc;
use std::time::Instant;

use num_complex::Complex;
use rslab::hmatrix::{
    cross, BlockSource, Bound, Bounds, ClusterTree, Entries, H2Matrix, H2Options, HMatrix, Halving,
    LowRank,
};
use rslab::{gmres_block, rspool, KrylovSettings, LinearOperator, Preconditioner};

type C = Complex<f64>;

struct SphereHelmholtz {
    pts: Vec<[f64; 3]>,
    normals: Vec<[f64; 3]>,
    boxes: Vec<Bounds>,
    k: f64,
    eta: f64,
    aca_tol: f64,
    symmetric: bool,
}

impl SphereHelmholtz {
    fn new(
        n: usize,
        leaf: usize,
        k: f64,
        eta: f64,
        aca_tol: f64,
        symmetric: bool,
    ) -> Result<(ClusterTree, Self), Box<dyn std::error::Error>> {
        let golden = std::f64::consts::PI * (1.0 + 5.0_f64.sqrt());
        let mut pts = Vec::with_capacity(n);
        let mut normals = Vec::with_capacity(n);
        for i in 0..n {
            let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let r = (1.0 - z * z).max(0.0).sqrt();
            let th = golden * i as f64;
            let nrm = [r * th.cos(), r * th.sin(), z];
            let rad = if symmetric {
                1.0
            } else {
                1.0 + 0.15 * (2.0 * th).cos() * (1.0 - z * z)
            };
            pts.push([nrm[0] * rad, nrm[1] * rad, nrm[2] * rad]);
            normals.push(nrm);
        }
        let supports: Vec<Bounds> = pts.iter().map(|&p| Bounds::point(p)).collect();
        let tree = ClusterTree::bisected(&supports, leaf, Halving::Median)?;
        let boxes = tree.bounds(|i| supports[i]);
        Ok((
            tree,
            SphereHelmholtz {
                pts,
                normals,
                boxes,
                k,
                eta,
                aca_tol,
                symmetric,
            },
        ))
    }
}

impl Entries<C> for SphereHelmholtz {
    fn entry(&self, i: usize, j: usize) -> C {
        if i == j {
            return C::new(0.5, 0.05);
        }
        let p = self.pts[i];
        let q = self.pts[j];
        let dx = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
        let r = (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]).sqrt();
        let inv4pi_r = 1.0 / (4.0 * std::f64::consts::PI * r);
        let phase = self.k * r;
        let g = C::new(inv4pi_r * phase.cos(), inv4pi_r * phase.sin());
        if self.symmetric {
            g
        } else {
            let ni = self.normals[i];
            let dot = dx[0] * ni[0] + dx[1] * ni[1] + dx[2] * ni[2];
            let factor = C::new(-1.0 / r, self.k) * C::new(dot / r, 0.0);
            g * factor
        }
    }
}

impl BlockSource<C> for SphereHelmholtz {
    fn admissible(&self, rows: usize, cols: usize) -> bool {
        self.boxes[rows].apart(&self.boxes[cols], self.eta)
    }

    fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<C>> {
        cross(self, rows, cols, Bound::Relative(self.aca_tol))
    }
}

fn rel_diff(a: &[C], b: &[C]) -> f64 {
    let mut num = 0.0_f64;
    let mut den = 0.0_f64;
    for (x, y) in a.iter().zip(b) {
        let d = *x - *y;
        num += d.norm_sqr();
        den += x.norm_sqr();
    }
    if den == 0.0 {
        0.0
    } else {
        (num / den).sqrt()
    }
}

fn run_case(
    n: usize,
    leaf: usize,
    k: f64,
    h2_tol: f64,
    nrhs: usize,
    symmetric: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let (tree, src) = SphereHelmholtz::new(n, leaf, k, 1.5, 1e-5, symmetric)?;

    let t0 = Instant::now();
    let h = HMatrix::build(&tree, &src)?;
    let t_h_build = t0.elapsed().as_secs_f64() * 1e3;
    let h_bytes = h.bytes();

    let x: Vec<C> = (0..n * nrhs)
        .map(|i| {
            C::new(
                ((i * 37 + 13) % 97) as f64 / 97.0 - 0.5,
                ((i * 53 + 7) % 89) as f64 / 89.0 - 0.5,
            )
        })
        .collect();
    let mut y_h = vec![C::new(0.0, 0.0); n * nrhs];
    h.apply_block(&x, &mut y_h, nrhs);
    let t0 = Instant::now();
    for _ in 0..5 {
        h.apply_block(&x, &mut y_h, nrhs);
    }
    let t_h_apply = t0.elapsed().as_secs_f64() * 1e3 / 5.0;

    let opts = H2Options::new(h2_tol);
    let t0 = Instant::now();
    let h2 = if symmetric {
        H2Matrix::build_symmetric(&tree, &src, &opts)?
    } else {
        H2Matrix::from_hmatrix(&tree, &h, &opts)?
    };
    let t_h2_comp = t0.elapsed().as_secs_f64() * 1e3;
    let mut y_h2 = vec![C::new(0.0, 0.0); n * nrhs];
    h2.apply_block(&x, &mut y_h2, nrhs);
    let t0 = Instant::now();
    for _ in 0..5 {
        h2.apply_block(&x, &mut y_h2, nrhs);
    }
    let t_h2_apply = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
    let op_err = rel_diff(&y_h, &y_h2);

    let t0 = Instant::now();
    let hlu = h.lu(1e-4, 0.0)?;
    let t_hlu = t0.elapsed().as_secs_f64() * 1e3;
    let hlu_bytes = hlu.stored() * std::mem::size_of::<C>();
    let mut z_hlu = vec![C::new(0.0, 0.0); n * nrhs];
    hlu.apply_block(&x, &mut z_hlu, nrhs, n)?;
    let t0 = Instant::now();
    for _ in 0..5 {
        hlu.apply_block(&x, &mut z_hlu, nrhs, n)?;
    }
    let t_hlu_apply = t0.elapsed().as_secs_f64() * 1e3 / 5.0;

    let gmres_settings = KrylovSettings::default().with_tol(1e-8).with_max_iter(60);
    let g_hlu = gmres_block(&h, &x, nrhs, &hlu, &gmres_settings, None, None)?;

    let t0 = Instant::now();
    let h2lu = hlu.into_h2(&tree, &opts)?;
    let t_h2lu_comp = t0.elapsed().as_secs_f64() * 1e3;
    let mut z_h2lu = vec![C::new(0.0, 0.0); n * nrhs];
    h2lu.apply_block(&x, &mut z_h2lu, nrhs, n)?;
    let t0 = Instant::now();
    for _ in 0..5 {
        h2lu.apply_block(&x, &mut z_h2lu, nrhs, n)?;
    }
    let t_h2lu_apply = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
    let lu_err = rel_diff(&z_hlu, &z_h2lu);

    let g_h2lu = gmres_block(&h, &x, nrhs, &h2lu, &gmres_settings, None, None)?;

    let t0 = Instant::now();
    let native = h2.lu(1e-4, 0.0)?;
    let t_native = t0.elapsed().as_secs_f64() * 1e3;
    let mut z_native = vec![C::new(0.0, 0.0); n * nrhs];
    native.apply_block(&x, &mut z_native, nrhs, n)?;
    let t0 = Instant::now();
    for _ in 0..5 {
        native.apply_block(&x, &mut z_native, nrhs, n)?;
    }
    let t_native_apply = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
    let g_native = gmres_block(&h, &x, nrhs, &native, &gmres_settings, None, None)?;

    let t0 = Instant::now();
    let native_loose = h2.lu(1e-2, 0.0)?;
    let t_native_loose = t0.elapsed().as_secs_f64() * 1e3;
    let mut z_native_loose = vec![C::new(0.0, 0.0); n * nrhs];
    native_loose.apply_block(&x, &mut z_native_loose, nrhs, n)?;
    let t0 = Instant::now();
    for _ in 0..5 {
        native_loose.apply_block(&x, &mut z_native_loose, nrhs, n)?;
    }
    let t_native_loose_apply = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
    let g_native_loose = gmres_block(&h, &x, nrhs, &native_loose, &gmres_settings, None, None)?;

    let sample_rows = 32usize.min(n);
    let row_list: Vec<usize> = (0..sample_rows).map(|r| (r * n) / sample_rows).collect();
    let col_list: Vec<usize> = (0..n).collect();
    let mut block_h = vec![C::new(0.0, 0.0); sample_rows * n];
    let mut block_h2 = vec![C::new(0.0, 0.0); sample_rows * n];
    let t0 = Instant::now();
    h.dense_block(&row_list, &col_list, &mut block_h)?;
    let t_h_block = t0.elapsed().as_secs_f64() * 1e3;
    let t0 = Instant::now();
    h2.dense_block(&row_list, &col_list, &mut block_h2)?;
    let t_h2_block = t0.elapsed().as_secs_f64() * 1e3;
    let mut acc_h2 = C::new(0.0, 0.0);
    let t0 = Instant::now();
    for &i in &row_list {
        for j in 0..n {
            acc_h2 += h2.entry(i, j);
        }
    }
    let t_h2_entry = t0.elapsed().as_secs_f64() * 1e3;
    std::hint::black_box((&block_h, &block_h2, acc_h2));

    let sym_tag = if symmetric { "sym" } else { "gen" };
    println!(
        "CASE {sym_tag} n={n} leaf={leaf:3} k={k:.1} | OP H={:.2}MB ({t_h_build:.0}ms, apply {t_h_apply:.2}ms, blk {t_h_block:.1}ms) -> H2={:.2}MB (comp {t_h2_comp:.0}ms, apply {t_h2_apply:.2}ms, blk {t_h2_block:.1}ms, entry {t_h2_entry:.1}ms, err {op_err:.2e}) | HLu={:.2}MB ({t_hlu:.0}ms, apply {t_hlu_apply:.2}ms, {}it) | H2Lu(conv)={:.2}MB (comp {t_h2lu_comp:.0}ms, apply {t_h2lu_apply:.2}ms, err {lu_err:.2e}, {}it) | H2Lu(1e-4)={:.2}MB ({t_native:.0}ms, apply {t_native_apply:.2}ms, {}it) | H2Lu(1e-2)={:.2}MB ({t_native_loose:.0}ms, apply {t_native_loose_apply:.2}ms, {}it)",
        h_bytes as f64 / 1e6,
        h2.bytes() as f64 / 1e6,
        hlu_bytes as f64 / 1e6,
        g_hlu.iters,
        h2lu.bytes() as f64 / 1e6,
        g_h2lu.iters,
        native.bytes() as f64 / 1e6,
        g_native.iters,
        native_loose.bytes() as f64 / 1e6,
        g_native_loose.iters,
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let threads = std::env::var("THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(8);
    let workers = Arc::new(rspool::Workers::new(threads)?);
    rspool::install(workers, || -> Result<(), Box<dyn std::error::Error>> {
        println!("H2 benchmark on {threads} threads, 16 RHS");
        for &symmetric in &[true, false] {
            for &leaf in &[64usize, 32] {
                run_case(4096, leaf, 2.0, 1e-4, 16, symmetric)?;
            }
        }
        run_case(8192, 32, 2.0, 1e-4, 16, true)?;
        Ok(())
    })?;
    Ok(())
}
