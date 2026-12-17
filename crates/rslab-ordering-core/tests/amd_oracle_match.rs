//! Oracle match: compare `rslab-amd` output against the pinned
//! SuiteSparse AMD fixtures under `tests/data/amd_oracle/`.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use rslab_ordering_core::{amd_order_opts, CscPattern, OrderOptions};

#[path = "common/patterns.rs"]
mod patterns;
use patterns::{arrow, csc_from_triples, grid_2d};

fn band(n: usize, b: usize) -> (Vec<i32>, Vec<i32>) {
    let mut t = Vec::new();
    for i in 0..n {
        t.push((i, i));
        for k in 1..=b {
            if i + k < n {
                t.push((i, i + k));
            }
        }
    }
    csc_from_triples(n, &t)
}

struct Oracle {
    n: usize,
    ncmpa: u32,
    n_dense: u32,
    ndiv: u64,
    nms_ldl: u64,
    nms_lu: u64,
    perm: Vec<i32>,
}

fn parse_oracle(path: &Path) -> Oracle {
    let text = fs::read_to_string(path).expect("read oracle fixture");
    let map: HashMap<&str, &str> = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim(), v.trim()))
        .collect();
    let n: usize = map["n"].parse().expect("parse n");
    let perm: Vec<i32> = map["perm"]
        .split_whitespace()
        .map(|s| s.parse().expect("parse perm entry"))
        .collect();
    assert_eq!(perm.len(), n, "oracle perm length mismatch in {:?}", path);
    Oracle {
        n,
        ncmpa: map["ncmpa"].parse().expect("parse ncmpa"),
        n_dense: map["n_dense"].parse().expect("parse n_dense"),
        ndiv: map["ndiv"].parse().expect("parse ndiv"),
        nms_ldl: map["nms_ldl"].parse().expect("parse nms_ldl"),
        nms_lu: map["nms_lu"].parse().expect("parse nms_lu"),
        perm,
    }
}

fn oracle_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/amd_oracle")
        .join(format!("{name}.txt"))
}

#[test]
fn amd_matches_suitesparse_oracles() {
    let fixtures = [
        ("diag_4", band(4, 0), false, false),
        ("tridiag_10", band(10, 1), true, false),
        ("arrow_5", arrow(5), false, false),
        ("arrow_200", arrow(200), false, false),
        ("band_20_3", band(20, 3), true, true),
        ("grid_7x7", grid_2d(7, 7), true, true),
        ("amd_demo_24", grid_2d(6, 4), false, false),
    ];
    for (name, (cp, ri), expect_mass, expect_supervar) in fixtures {
        let oracle = parse_oracle(&oracle_path(name));
        let pattern = CscPattern::new(oracle.n, &cp, &ri).expect("valid CSC");
        let (perm, stats) = amd_order_opts(&pattern, &OrderOptions::default()).expect("amd_order");
        assert_eq!(perm, oracle.perm, "{name}: permutation mismatch");
        assert_eq!(stats.ncmpa, oracle.ncmpa, "{name}: ncmpa mismatch");
        assert_eq!(
            stats.n_dense_deferred, oracle.n_dense,
            "{name}: n_dense mismatch"
        );
        assert_eq!(stats.ndiv, oracle.ndiv, "{name}: ndiv mismatch");
        assert_eq!(stats.nms_ldl, oracle.nms_ldl, "{name}: nms_ldl mismatch");
        assert_eq!(stats.nms_lu, oracle.nms_lu, "{name}: nms_lu mismatch");
        if expect_mass {
            assert!(stats.n_mass_elim > 0, "{name}: expected mass elimination");
        }
        if expect_supervar {
            assert!(
                stats.n_supervar_merge > 0,
                "{name}: expected supervariable merge"
            );
        }
    }
}
