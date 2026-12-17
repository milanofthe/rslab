//! Swaps of adjacent diagonal blocks of a Schur form, the reordering of
//! the deflation window: two blocks of one by a rotation for both fields
//! (LAPACK `xTREXC`), and for a real `T` a block of two with another block
//! through the small Sylvester equation `T11 X - X T22 = T12` and two
//! reflections (`xLAEXC`), refused where the swapped form would not be
//! similar to the matrix to the rounding of the blocks.

use std::ops::Range;

use crate::constants::{BULGE_ROWS, SWAP_ROWS, SWAP_TEST_ULPS};
use crate::dense::hessenberg::larfg;
use crate::dense::mat::Mat;
use crate::dense::schur::lahqr::{columns, lartg, split_pair};
use crate::scalar::Scalar;

pub(super) fn block_size<T: Scalar>(t: &Mat<T>, i: usize, end: usize) -> usize {
    if !T::COMPLEX && i + 1 < end && t[(i + 1, i)] != T::zero() {
        2
    } else {
        1
    }
}

#[derive(Clone, Copy)]
struct Reflection {
    tau: f64,
    u: [f64; 3],
}

impl Reflection {
    fn new(mut u: [f64; 3], head: usize) -> Reflection {
        let (a, b) = match head {
            0 => (1, 2),
            _ => (0, 1),
        };
        let mut x = [u[a], u[b]];
        let tau = larfg(&mut u[head], &mut x);
        u[a] = x[0];
        u[b] = x[1];
        u[head] = 1.0;
        Reflection { tau, u }
    }

    fn rows<T: Scalar>(&self, h: &mut Mat<T>, k: usize, cols: Range<usize>) {
        let ld = h.rows();
        let data = h.col_major_mut();
        let [u0, u1, u2] = self.u;
        for j in cols {
            let c = &mut data[j * ld + k..j * ld + k + 3];
            let sum = self.tau * (u0 * c[0].real() + u1 * c[1].real() + u2 * c[2].real());
            c[0] = c[0] - T::from_real(sum * u0);
            c[1] = c[1] - T::from_real(sum * u1);
            c[2] = c[2] - T::from_real(sum * u2);
        }
    }

    fn cols<T: Scalar>(&self, h: &mut Mat<T>, k: usize, rows: Range<usize>) {
        let (x0, x1, x2) = columns(h, k, BULGE_ROWS, rows);
        let [u0, u1, u2] = self.u;
        for ((a, b), c) in x0.iter_mut().zip(x1.iter_mut()).zip(x2.iter_mut()) {
            let sum = self.tau * (u0 * a.real() + u1 * b.real() + u2 * c.real());
            *a = *a - T::from_real(sum * u0);
            *b = *b - T::from_real(sum * u1);
            *c = *c - T::from_real(sum * u2);
        }
    }

    fn local(&self, d: &mut [[f64; SWAP_ROWS]; SWAP_ROWS], k: usize, nd: usize) {
        let [u0, u1, u2] = self.u;
        let [r0, r1, r2, ..] = &mut d[k..] else {
            unreachable!()
        };
        for ((a, b), c) in r0[..nd].iter_mut().zip(&mut r1[..nd]).zip(&mut r2[..nd]) {
            let sum = self.tau * (u0 * *a + u1 * *b + u2 * *c);
            *a -= sum * u0;
            *b -= sum * u1;
            *c -= sum * u2;
        }
        for row in d.iter_mut().take(nd) {
            let sum = self.tau * (u0 * row[k] + u1 * row[k + 1] + u2 * row[k + 2]);
            row[k] -= sum * u0;
            row[k + 1] -= sum * u1;
            row[k + 2] -= sum * u2;
        }
    }
}

fn sylvester(d: &[[f64; SWAP_ROWS]; SWAP_ROWS], n1: usize, n2: usize) -> [[f64; 2]; 2] {
    let m = n1 * n2;
    let mut k = [[0.0f64; SWAP_ROWS]; SWAP_ROWS];
    let mut rhs = [0.0f64; SWAP_ROWS];
    for j in 0..n2 {
        for i in 0..n1 {
            let row = i + j * n1;
            rhs[row] = d[i][n1 + j];
            for l in 0..n1 {
                k[row][l + j * n1] += d[i][l];
            }
            for l in 0..n2 {
                k[row][i + l * n1] -= d[n1 + l][n1 + j];
            }
        }
    }
    let largest = k.iter().flatten().fold(0.0f64, |a, &x| a.max(x.abs()));
    let floor = (f64::EPSILON * largest).max(f64::MIN_POSITIVE);
    let mut cols: [usize; SWAP_ROWS] = std::array::from_fn(|c| c);
    for p in 0..m {
        let (mut pr, mut pc, mut best) = (p, p, -1.0);
        for (r, row) in k.iter().enumerate().take(m).skip(p) {
            for c in p..m {
                if row[cols[c]].abs() > best {
                    (pr, pc, best) = (r, c, row[cols[c]].abs());
                }
            }
        }
        k.swap(p, pr);
        rhs.swap(p, pr);
        cols.swap(p, pc);
        if k[p][cols[p]].abs() < floor {
            k[p][cols[p]] = floor;
        }
        for r in p + 1..m {
            let f = k[r][cols[p]] / k[p][cols[p]];
            for c in p..m {
                k[r][cols[c]] -= f * k[p][cols[c]];
            }
            rhs[r] -= f * rhs[p];
        }
    }
    let mut x = [0.0f64; SWAP_ROWS];
    for p in (0..m).rev() {
        let s: f64 = (p + 1..m).map(|c| k[p][cols[c]] * x[cols[c]]).sum();
        x[cols[p]] = (rhs[p] - s) / k[p][cols[p]];
    }
    let mut out = [[0.0; 2]; 2];
    for j in 0..n2 {
        for i in 0..n1 {
            out[i][j] = x[i + j * n1];
        }
    }
    out
}

pub(super) fn swap<T: Scalar>(
    t: &mut Mat<T>,
    v: &mut Mat<T>,
    j: usize,
    n1: usize,
    n2: usize,
) -> bool {
    let n = t.rows();
    let vrows = v.rows();
    if n1 == 1 && n2 == 1 {
        let (t00, t11) = (t[(j, j)], t[(j + 1, j + 1)]);
        let rot = lartg(t[(j, j + 1)], t11 - t00);
        rot.rows(t, j, j + 2..n);
        rot.cols(t, j, 0..j);
        t[(j, j)] = t11;
        t[(j + 1, j + 1)] = t00;
        rot.cols(v, j, 0..vrows);
        return true;
    }
    let nd = n1 + n2;
    let mut d = [[0.0f64; SWAP_ROWS]; SWAP_ROWS];
    for (r, row) in d.iter_mut().enumerate().take(nd) {
        for (c, e) in row.iter_mut().enumerate().take(nd) {
            *e = t[(j + r, j + c)].real();
        }
    }
    let largest = d.iter().flatten().fold(0.0f64, |a, &x| a.max(x.abs()));
    let thresh = (SWAP_TEST_ULPS * f64::EPSILON * largest).max(f64::MIN_POSITIVE / f64::EPSILON);
    let x = sylvester(&d, n1, n2);
    let tiny = |vals: &[f64]| vals.iter().fold(0.0f64, |a, &b| a.max(b.abs())) <= thresh;
    match (n1, n2) {
        (1, 2) => {
            let r = Reflection::new([1.0, x[0][0], x[0][1]], 2);
            let t11 = t[(j, j)].real();
            r.local(&mut d, 0, BULGE_ROWS);
            if !tiny(&[d[2][0], d[2][1], d[2][2] - t11]) {
                return false;
            }
            r.rows(t, j, j..n);
            r.cols(t, j, 0..j + 2);
            t[(j + 2, j)] = T::zero();
            t[(j + 2, j + 1)] = T::zero();
            t[(j + 2, j + 2)] = T::from_real(t11);
            r.cols(v, j, 0..vrows);
        }
        (2, 1) => {
            let r = Reflection::new([-x[0][0], -x[1][0], 1.0], 0);
            let t33 = t[(j + 2, j + 2)].real();
            r.local(&mut d, 0, BULGE_ROWS);
            if !tiny(&[d[1][0], d[2][0], d[0][0] - t33]) {
                return false;
            }
            r.cols(t, j, 0..j + BULGE_ROWS);
            r.rows(t, j, j + 1..n);
            t[(j, j)] = T::from_real(t33);
            t[(j + 1, j)] = T::zero();
            t[(j + 2, j)] = T::zero();
            r.cols(v, j, 0..vrows);
        }
        _ => {
            let r1 = Reflection::new([-x[0][0], -x[1][0], 1.0], 0);
            let temp = -r1.tau * (x[0][1] + r1.u[1] * x[1][1]);
            let r2 = Reflection::new([-temp * r1.u[1] - x[1][1], -temp * r1.u[2], 1.0], 0);
            r1.local(&mut d, 0, SWAP_ROWS);
            r2.local(&mut d, 1, SWAP_ROWS);
            if !tiny(&[d[2][0], d[2][1], d[3][0], d[3][1]]) {
                return false;
            }
            r1.rows(t, j, j..n);
            r1.cols(t, j, 0..j + SWAP_ROWS);
            r2.rows(t, j + 1, j..n);
            r2.cols(t, j + 1, 0..j + SWAP_ROWS);
            for r in 2..SWAP_ROWS {
                t[(j + r, j)] = T::zero();
                t[(j + r, j + 1)] = T::zero();
            }
            r1.cols(v, j, 0..vrows);
            r2.cols(v, j + 1, 0..vrows);
        }
    }
    if n2 == 2 {
        split_pair(t, Some(&mut *v), j, 0, n);
    }
    if n1 == 2 {
        split_pair(t, Some(&mut *v), j + n2, 0, n);
    }
    true
}

pub(super) fn move_up<T: Scalar>(t: &mut Mat<T>, v: &mut Mat<T>, from: usize, to: usize) -> usize {
    let n = t.rows();
    let mut here = from;
    while here > to {
        let size = block_size(t, here, n);
        let above = if here >= 2 && block_size(t, here - 2, n) == 2 {
            2
        } else {
            1
        };
        if !swap(t, v, here - above, above, size) {
            break;
        }
        here -= above;
    }
    here
}

pub(super) fn sort_blocks<T: Scalar>(
    t: &mut Mat<T>,
    v: &mut Mat<T>,
    from: usize,
    limit: usize,
    in_order: impl Fn(&Mat<T>, usize, usize, usize, usize) -> bool,
) {
    let mut end = limit;
    let mut sorted = false;
    while !sorted && end > from {
        sorted = true;
        let mut i = from;
        let mut last_swap = from;
        while i < end {
            let si = block_size(t, i, limit);
            let k = i + si;
            if k >= end {
                break;
            }
            let sk = block_size(t, k, limit);
            if in_order(t, i, si, k, sk) {
                i = k;
            } else if swap(t, v, i, si, sk) {
                sorted = false;
                i += sk;
                last_swap = i;
            } else {
                i = k;
            }
        }
        end = last_swap;
    }
}

fn block_modulus_sq<T: Scalar>(t: &Mat<T>, i: usize, size: usize) -> f64 {
    if size == 1 {
        t[(i, i)].magnitude_sq()
    } else {
        let a = t[(i, i)].real();
        a * a - t[(i, i + 1)].real() * t[(i + 1, i)].real()
    }
}

pub(crate) fn reorder_smallest<T: Scalar>(t: &mut Mat<T>, q: &mut Mat<T>, k: usize) -> usize {
    let n = t.rows();
    if n == 0 || k == 0 {
        return 0;
    }
    sort_blocks(t, q, 0, n, |m, i, si, j, sj| {
        block_modulus_sq(m, i, si) <= block_modulus_sq(m, j, sj)
    });
    let target = k.min(n);
    let mut kept = 0;
    while kept < target {
        let s = block_size(t, kept, n);
        if kept + s > target {
            break;
        }
        kept += s;
    }
    if kept == 0 {
        target
    } else {
        kept
    }
}
