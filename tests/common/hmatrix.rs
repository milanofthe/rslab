#![allow(dead_code)]

use num_complex::Complex64;
use rslab::hmatrix::{cross, BlockSource, Bound, Bounds, ClusterTree, Entries, Halving, LowRank};

pub struct GridKernel {
    pts: Vec<[f64; 3]>,
    boxes: Vec<Bounds>,
    asymmetric: bool,
}

impl GridKernel {
    pub fn new(nx: usize, ny: usize, leaf: usize, asymmetric: bool) -> (ClusterTree, Self) {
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
