//! Tests for vertex-weighted AMD and AMF on compressed graphs.

use rslab_ordering_core::{
    amd_order_opts, amd_order_weighted, amf_order_opts, amf_order_weighted, CscPattern,
    OrderOptions, OrderingError,
};

#[path = "common/patterns.rs"]
mod patterns;
use patterns::{arrow, csc_from_triples, grid_2d};

fn assert_permutation(perm: &[i32], n: usize) {
    assert_eq!(perm.len(), n);
    let mut seen = vec![false; n];
    for &p in perm {
        assert!(p >= 0 && (p as usize) < n, "out of range index {p}");
        assert!(!seen[p as usize], "duplicate index {p}");
        seen[p as usize] = true;
    }
}

#[test]
fn unit_weights_match_unweighted_bit_identically() {
    let cases = [
        ("arrow_5", 5, arrow(5)),
        ("arrow_200", 200, arrow(200)),
        ("grid_7x7", 49, grid_2d(7, 7)),
        ("grid_6x4", 24, grid_2d(6, 4)),
    ];
    let opts = OrderOptions::default();
    for (name, n, (cp, ri)) in cases {
        let pat = CscPattern::new(n, &cp, &ri).expect("valid CSC");
        let ones = vec![1i32; n];

        let (p_amd, s_amd) = amd_order_opts(&pat, &opts).unwrap();
        let (pw_amd, sw_amd) = amd_order_weighted(&pat, &ones, &opts).unwrap();
        assert_eq!(pw_amd, p_amd, "{name}: AMD perm mismatch");
        assert_eq!(sw_amd, s_amd, "{name}: AMD stats mismatch");

        let (p_amf, s_amf) = amf_order_opts(&pat, &opts).unwrap();
        let (pw_amf, sw_amf) = amf_order_weighted(&pat, &ones, &opts).unwrap();
        assert_eq!(pw_amf, p_amf, "{name}: AMF perm mismatch");
        assert_eq!(sw_amf, s_amf, "{name}: AMF stats mismatch");
    }
}

#[test]
fn weighted_amd_and_amf_avoid_heavy_supernode_fill() {
    let triples = [
        (0, 0),
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 4),
        (5, 5),
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 0),
    ];
    let (cp, ri) = csc_from_triples(6, &triples);
    let pat = CscPattern::new(6, &cp, &ri).unwrap();
    let weights = [1, 1, 1, 10, 1, 10];
    let opts = OrderOptions::default();

    let (perm_amd, _) = amd_order_weighted(&pat, &weights, &opts).unwrap();
    assert_permutation(&perm_amd, 6);
    let pos_b = perm_amd.iter().position(|&v| v == 1).unwrap();
    let pos_a = perm_amd.iter().position(|&v| v == 4).unwrap();
    assert!(
        pos_b < pos_a,
        "weighted AMD must eliminate light-neighborhood vertex 1 before heavy vertex 4: {perm_amd:?}"
    );

    let (perm_amf, _) = amf_order_weighted(&pat, &weights, &opts).unwrap();
    assert_permutation(&perm_amf, 6);
    let pos_b = perm_amf.iter().position(|&v| v == 1).unwrap();
    let pos_a = perm_amf.iter().position(|&v| v == 4).unwrap();
    assert!(
        pos_b < pos_a,
        "weighted AMF must eliminate light-neighborhood vertex 1 before heavy vertex 4: {perm_amf:?}"
    );
}

#[test]
fn weighted_handles_isolated_dense_and_merges() {
    let n = 30usize;
    let mut triples: Vec<(usize, usize)> = (0..n).map(|i| (i, i)).collect();
    for v in 2..n {
        triples.push((1, v));
    }
    for v in 2..n - 1 {
        triples.push((v, v + 1));
    }
    triples.push((3, 5));
    triples.push((4, 6));
    triples.push((9, 11));
    triples.push((10, 12));

    let (cp, ri) = csc_from_triples(n, &triples);
    let pat = CscPattern::new(n, &cp, &ri).unwrap();
    let weights: Vec<i32> = (0..n).map(|i| 1 + (i % 4) as i32).collect();
    let opts = OrderOptions {
        dense_alpha: 2.0,
        ..Default::default()
    };

    let (perm_amd, stats_amd) = amd_order_weighted(&pat, &weights, &opts).unwrap();
    assert_permutation(&perm_amd, n);
    assert!(stats_amd.n_dense_deferred > 0);
    assert_eq!(*perm_amd.last().unwrap(), 1);

    let (perm_amf, stats_amf) = amf_order_weighted(&pat, &weights, &opts).unwrap();
    assert_permutation(&perm_amf, n);
    assert!(stats_amf.n_dense_deferred > 0);
    assert_eq!(*perm_amf.last().unwrap(), 1);
}

fn weighted_fill_and_flops(
    n: usize,
    col_ptr: &[i32],
    row_idx: &[i32],
    weights: &[i32],
    perm: &[i32],
) -> (u64, u64) {
    let n_total: usize = weights.iter().map(|&w| w as usize).sum();
    let mut group_start = vec![0usize; n];
    let mut offset = 0usize;
    for &g in perm {
        group_start[g as usize] = offset;
        offset += weights[g as usize] as usize;
    }
    let mut lower: Vec<Vec<usize>> = vec![Vec::new(); n_total];
    for g in 0..n {
        let g0 = group_start[g];
        let wg = weights[g] as usize;
        for a in 0..wg {
            for b in 0..a {
                lower[g0 + a].push(g0 + b);
            }
        }
        let lo = col_ptr[g] as usize;
        let hi = col_ptr[g + 1] as usize;
        for &h_i32 in &row_idx[lo..hi] {
            let h = h_i32 as usize;
            if h == g {
                continue;
            }
            let h0 = group_start[h];
            if h0 < g0 {
                let wh = weights[h] as usize;
                for a in 0..wg {
                    for b in 0..wh {
                        lower[g0 + a].push(h0 + b);
                    }
                }
            }
        }
    }
    let mut parent = vec![-1i32; n_total];
    let mut ancestor = vec![-1i32; n_total];
    for (i, col) in lower.iter().enumerate() {
        for &j in col {
            let mut jj = j;
            loop {
                let a = ancestor[jj];
                if a == i as i32 {
                    break;
                }
                ancestor[jj] = i as i32;
                if a == -1 {
                    parent[jj] = i as i32;
                    break;
                }
                jj = a as usize;
            }
        }
    }
    let mut cc = vec![1u64; n_total];
    let mut mark = vec![-1i32; n_total];
    for (i, col) in lower.iter().enumerate() {
        mark[i] = i as i32;
        for &j in col {
            let mut jj = j;
            while mark[jj] != i as i32 {
                cc[jj] += 1;
                mark[jj] = i as i32;
                jj = parent[jj] as usize;
            }
        }
    }
    let nnz: u64 = cc.iter().sum();
    let flops: u64 = cc.iter().map(|&c| c * c).sum();
    (nnz, flops)
}

#[test]
fn weighted_grid_varying_dof_counts_valid_and_better_than_unweighted() {
    let m = 12usize;
    let n = m * m;
    let (cp, ri) = grid_2d(m, m);
    let pat = CscPattern::new(n, &cp, &ri).unwrap();
    let weights: Vec<i32> = (0..n)
        .map(|k| {
            let (r, c) = (k / m, k % m);
            if (r + c) % 3 == 0 {
                8
            } else {
                1
            }
        })
        .collect();
    let opts = OrderOptions::default();

    let (p_amd_unw, _) = amd_order_opts(&pat, &opts).unwrap();
    let (p_amd_w, _) = amd_order_weighted(&pat, &weights, &opts).unwrap();
    assert_permutation(&p_amd_w, n);
    let (nnz_unw, flops_unw) = weighted_fill_and_flops(n, &cp, &ri, &weights, &p_amd_unw);
    let (nnz_w, flops_w) = weighted_fill_and_flops(n, &cp, &ri, &weights, &p_amd_w);
    assert!(
        nnz_w < nnz_unw && flops_w < flops_unw,
        "weighted AMD should reduce fill & flops on heterogeneous-DOF grid: \
         weighted=({nnz_w}, {flops_w}) vs unweighted=({nnz_unw}, {flops_unw})"
    );

    let (p_amf_unw, _) = amf_order_opts(&pat, &opts).unwrap();
    let (p_amf_w, _) = amf_order_weighted(&pat, &weights, &opts).unwrap();
    assert_permutation(&p_amf_w, n);
    let (nnz_unw, flops_unw) = weighted_fill_and_flops(n, &cp, &ri, &weights, &p_amf_unw);
    let (nnz_w, flops_w) = weighted_fill_and_flops(n, &cp, &ri, &weights, &p_amf_w);
    assert!(
        nnz_w < nnz_unw && flops_w < flops_unw,
        "weighted AMF should reduce fill & flops on heterogeneous-DOF grid: \
         weighted=({nnz_w}, {flops_w}) vs unweighted=({nnz_unw}, {flops_unw})"
    );
}

#[test]
fn weighted_rejects_invalid_weights() {
    let (cp, ri) = grid_2d(3, 3);
    let pat = CscPattern::new(9, &cp, &ri).unwrap();
    let opts = OrderOptions::default();

    assert_eq!(
        amd_order_weighted(&pat, &[1; 8], &opts),
        Err(OrderingError::MalformedInput)
    );
    assert_eq!(
        amd_order_weighted(&pat, &[1, 1, 0, 1, 1, 1, 1, 1, 1], &opts),
        Err(OrderingError::MalformedInput)
    );
    assert_eq!(
        amf_order_weighted(&pat, &[1, -2, 1, 1, 1, 1, 1, 1, 1], &opts),
        Err(OrderingError::MalformedInput)
    );
    assert_eq!(
        amd_order_weighted(&pat, &[i32::MAX / 2; 9], &opts),
        Err(OrderingError::IndexOverflow)
    );
}
