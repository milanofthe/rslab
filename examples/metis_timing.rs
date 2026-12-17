//! Time one nested-dissection ordering on regular grids, per option variant.
use rslab_metis::{metis_order_opts, MetisOptions};
use rslab_ordering_core::CscPattern;
use std::time::Instant;

fn grid(dims: &[usize]) -> (Vec<i32>, Vec<i32>) {
    let mut strides = vec![1usize; dims.len()];
    for d in 1..dims.len() {
        strides[d] = strides[d - 1] * dims[d - 1];
    }
    let n: usize = dims.iter().product();
    let (mut cp, mut ri) = (
        Vec::with_capacity(n + 1),
        Vec::with_capacity((2 * dims.len() + 1) * n),
    );
    cp.push(0);
    for j in 0..n {
        for d in (0..dims.len()).rev() {
            if !(j / strides[d]).is_multiple_of(dims[d]) {
                ri.push((j - strides[d]) as i32);
            }
        }
        ri.push(j as i32);
        for d in 0..dims.len() {
            if (j / strides[d]) % dims[d] + 1 < dims[d] {
                ri.push((j + strides[d]) as i32);
            }
        }
        cp.push(ri.len() as i32);
    }
    (cp, ri)
}

fn exact_fill(cp: &[i32], ri: &[i32], perm: &[i32]) -> usize {
    let n = cp.len() - 1;
    let mut inv = vec![0usize; n];
    for (new, &old) in perm.iter().enumerate() {
        inv[old as usize] = new;
    }
    let mut cols: Vec<Vec<usize>> = (0..n)
        .map(|new| {
            let old = perm[new] as usize;
            let mut col: Vec<usize> = ri[cp[old] as usize..cp[old + 1] as usize]
                .iter()
                .map(|&r| inv[r as usize])
                .collect();
            col.sort_unstable();
            col
        })
        .collect();
    let permuted = rslab::CscPattern {
        n,
        col_ptr: std::iter::once(0)
            .chain(cols.iter().scan(0, |at, c| {
                *at += c.len();
                Some(*at)
            }))
            .collect(),
        row_idx: cols.iter_mut().flat_map(|c| c.drain(..)).collect(),
    };
    let etree = rslab::ordering::elimination_tree::EliminationTree::from_pattern(&permuted);
    rslab::symbolic::total_factor_nnz(&rslab::symbolic::column_counts_gnp(&permuted, &etree))
}

fn run(name: &str, cp: &[i32], ri: &[i32], variants: &[(&str, MetisOptions)]) {
    let pat = CscPattern {
        n: cp.len() - 1,
        col_ptr: cp,
        row_idx: ri,
    };
    for (label, opts) in variants {
        let t = Instant::now();
        let (perm, ms) = metis_order_opts(&pat, opts).unwrap();
        let el = t.elapsed().as_secs_f64();
        let fill = exact_fill(cp, ri, &perm);
        println!(
            "{name:>12} {label:>22} {:>8.0} ms  {:>6.2} us/node  nnzL={fill:>10}  seps={} fm_passes={} amd_leafs={}",
            el * 1e3, el * 1e6 / pat.n as f64, ms.n_separator_vertices, ms.n_fm_passes, ms.n_amd_leaf_calls
        );
    }
}

fn main() {
    let d = MetisOptions::default();
    let variants = vec![
        ("seed=1", d.clone()),
        (
            "seed=2",
            MetisOptions {
                seed: 2,
                ..d.clone()
            },
        ),
        (
            "seed=3",
            MetisOptions {
                seed: 3,
                ..d.clone()
            },
        ),
        (
            "fm_passes=2",
            MetisOptions {
                fm_passes: 2,
                ..d.clone()
            },
        ),
        (
            "niparts=1",
            MetisOptions {
                niparts: 1,
                ..d.clone()
            },
        ),
    ];
    let which = std::env::args().nth(1).unwrap_or_else(|| "all".into());
    if which.ends_with(".mtx") {
        let rslab::MtxLoaded::Symmetric(a) =
            rslab::read_mtx_any(std::path::Path::new(&which)).unwrap()
        else {
            panic!("symmetric mtx expected");
        };
        let mut adj: Vec<Vec<i32>> = vec![Vec::new(); a.n];
        for j in 0..a.n {
            for &i in &a.row_idx[a.col_ptr[j]..a.col_ptr[j + 1]] {
                adj[j].push(i as i32);
                if i != j {
                    adj[i].push(j as i32);
                }
            }
        }
        let (mut cp, mut ri) = (vec![0i32], Vec::new());
        for l in &mut adj {
            l.sort_unstable();
            l.dedup();
            ri.extend_from_slice(l);
            cp.push(ri.len() as i32);
        }
        let name = std::path::Path::new(&which)
            .file_stem()
            .unwrap()
            .to_string_lossy();
        let sel = if std::env::var("ALL_VARIANTS").is_ok() {
            &variants[..]
        } else {
            &variants[..1]
        };
        run(&name, &cp, &ri, sel);
        return;
    }
    if which == "all" || which == "2d" {
        let (cp, ri) = grid(&[500, 500]);
        run("grid2d 500", &cp, &ri, &variants);
    }
    if which == "all" || which == "3d" {
        let (cp, ri) = grid(&[40, 40, 40]);
        run("grid3d 40", &cp, &ri, &variants);
    }
    if which == "scaling" {
        for m in [100usize, 200, 400, 800] {
            let (cp, ri) = grid(&[m, m]);
            run(&format!("grid2d {m}"), &cp, &ri, &variants[..1]);
        }
    }
}
