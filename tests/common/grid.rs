pub fn grid(m: usize) -> (Vec<usize>, Vec<usize>) {
    let (mut rows, mut cols) = (Vec::new(), Vec::new());
    for i in 0..m * m {
        rows.push(i);
        cols.push(i);
        for j in [i + 1, i + m] {
            if j < m * m && (j != i + 1 || j % m != 0) {
                rows.extend([i, j]);
                cols.extend([j, i]);
            }
        }
    }
    (rows, cols)
}

pub fn grid2d_lower<T: super::Scalar>(m: usize, diag: T, off: T) -> super::CscMatrix<T> {
    let (rows, cols) = grid(m);
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for (ri, ci) in rows.into_iter().zip(cols) {
        if ri >= ci {
            r.push(ri);
            c.push(ci);
            v.push(if ri == ci { diag } else { off });
        }
    }
    super::CscMatrix::from_triplets(m * m, &r, &c, &v).unwrap()
}

pub fn grid2d_general<T: super::Scalar>(
    m: usize,
    diag: T,
    east: T,
    west: T,
    south: T,
    north: T,
) -> super::GeneralCsc<T> {
    let (rows, cols) = grid(m);
    let vals: Vec<T> = rows
        .iter()
        .zip(&cols)
        .map(|(&r, &c)| match (r as isize) - (c as isize) {
            0 => diag,
            -1 => east,
            1 => west,
            d if d < 0 => south,
            _ => north,
        })
        .collect();
    super::GeneralCsc::from_triplets(m * m, &rows, &cols, &vals).unwrap()
}

pub fn grid2d_shifted(m: usize, shift: f64, lower: bool) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..m * m {
        r.push(i);
        c.push(i);
        v.push(4.5 + (i % 3) as f64 * 0.1 + shift);
        let right = (i % m + 1 < m).then_some(i + 1);
        let down = (i / m + 1 < m).then_some(i + m);
        for j in right.into_iter().chain(down) {
            r.push(j);
            c.push(i);
            v.push(-1.0 - shift * (j % 3) as f64);
            if !lower {
                r.push(i);
                c.push(j);
                v.push(-0.8 + shift);
            }
        }
    }
    (r, c, v)
}

fn grid3d_triplets(
    k: usize,
    diag: f64,
    coef: [(f64, f64); 3],
    lower: bool,
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let idx = |x: usize, y: usize, z: usize| (z * k + y) * k + x;
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for z in 0..k {
        for y in 0..k {
            for x in 0..k {
                let p = idx(x, y, z);
                r.push(p);
                c.push(p);
                v.push(diag);
                for (q, ok, (down, up)) in [
                    (idx((x + 1) % k, y, z), x + 1 < k, coef[0]),
                    (idx(x, (y + 1) % k, z), y + 1 < k, coef[1]),
                    (idx(x, y, (z + 1) % k), z + 1 < k, coef[2]),
                ] {
                    if ok {
                        r.push(q);
                        c.push(p);
                        v.push(down);
                        if !lower {
                            r.push(p);
                            c.push(q);
                            v.push(up);
                        }
                    }
                }
            }
        }
    }
    (r, c, v)
}

pub fn grid3d_lower(k: usize, diag: f64) -> super::CscMatrix<f64> {
    let (r, c, v) = grid3d_triplets(k, diag, [(-1.0, -1.0); 3], true);
    super::CscMatrix::from_triplets(k * k * k, &r, &c, &v).unwrap()
}

pub fn grid3d_conv(k: usize) -> super::GeneralCsc<f64> {
    let coef = [(-1.3, -0.7), (-1.2, -0.8), (-1.1, -0.9)];
    let (r, c, v) = grid3d_triplets(k, 6.0, coef, false);
    super::GeneralCsc::from_triplets(k * k * k, &r, &c, &v).unwrap()
}

pub fn tridiag_lower<T: super::Scalar>(n: usize, diag: T, off: T) -> super::CscMatrix<T> {
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..n {
        r.push(j);
        c.push(j);
        v.push(diag);
        if j + 1 < n {
            r.push(j + 1);
            c.push(j);
            v.push(off);
        }
    }
    super::CscMatrix::from_triplets(n, &r, &c, &v).unwrap()
}

pub fn tridiag_general<T: super::Scalar>(
    n: usize,
    diag: T,
    sub: T,
    sup: T,
) -> super::GeneralCsc<T> {
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..n {
        r.push(i);
        c.push(i);
        v.push(diag);
        if i + 1 < n {
            r.extend([i + 1, i]);
            c.extend([i, i + 1]);
            v.extend([sub, sup]);
        }
    }
    super::GeneralCsc::from_triplets(n, &r, &c, &v).unwrap()
}

pub fn unsymmetric_holes(
    n: usize,
    per_col: usize,
    seed: u64,
    holes: bool,
) -> super::GeneralCsc<f64> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 33
    };
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..n {
        if holes && j % 7 == 0 && j + 1 < n {
            r.extend([j + 1, j]);
            c.extend([j, j + 1]);
            v.extend([4.0, 4.0]);
        } else {
            r.push(j);
            c.push(j);
            v.push(4.0 + (j % 3) as f64);
        }
        for _ in 0..per_col {
            let i = (next() % n as u64) as usize;
            if i != j {
                r.push(i);
                c.push(j);
                v.push(((next() % 200) as f64) / 100.0 - 1.0);
            }
        }
    }
    super::GeneralCsc::from_triplets(n, &r, &c, &v).unwrap()
}

pub fn shifted_scaled_grid(m: usize) -> super::GeneralCsc<f64> {
    let n = m * m;
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for (j, col) in cols.iter_mut().enumerate() {
        let (x, y) = (j % m, j / m);
        let rs = |i: usize| 10f64.powi(((i * 7919) % 13) as i32 - 6);
        let mut push = |i: usize, v: f64| col.push(((i + 17) % n, v * rs(i)));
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
    super::GeneralCsc {
        n,
        col_ptr,
        row_idx,
        values,
    }
}
