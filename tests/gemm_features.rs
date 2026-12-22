//! Guard that rslab's library dependency graph enables runtime SIMD dispatch
//! in `gemm` without relying on dev-dependencies such as `faer`.

use std::process::Command;

#[test]
fn library_normal_deps_enable_gemm_runtime_simd() {
    let manifest = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
    let out = Command::new(env!("CARGO"))
        .args([
            "tree",
            "--color",
            "never",
            "--offline",
            "--manifest-path",
            manifest,
            "--edges",
            "normal",
            "-p",
            "rslab",
            "-f",
            "{p} [{f}]",
        ])
        .output()
        .expect("cargo tree");
    assert!(
        out.status.success(),
        "cargo tree failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let tree = String::from_utf8(out.stdout).expect("utf-8 cargo tree output");
    for crate_name in ["gemm", "gemm-common"] {
        let prefix = format!("{crate_name} v");
        let line = tree
            .lines()
            .find(|l| l.contains(&prefix))
            .unwrap_or_else(|| panic!("missing {crate_name} in normal dependency tree:\n{tree}"));
        let (_, rest) = line
            .split_once('[')
            .unwrap_or_else(|| panic!("missing features in line: {line}"));
        let features: Vec<&str> = rest
            .trim_end_matches(" (*)")
            .trim_end_matches(']')
            .split(',')
            .map(str::trim)
            .collect();
        for required in ["std", "x86-v4"] {
            assert!(
                features.contains(&required),
                "{crate_name} normal deps missing feature `{required}` in `{line}`"
            );
        }
    }
}
