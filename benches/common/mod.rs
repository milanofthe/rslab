//! Shared benchmark helpers for Rust bench targets.

use std::path::Path;
use std::process::ExitStatus;
use std::time::{Duration, Instant};

pub fn env_flag(key: &str) -> bool {
    std::env::var(key).is_ok_and(|v| v == "1")
}

pub fn timed<R>(f: impl FnOnce() -> R) -> (Duration, R) {
    let t = Instant::now();
    let r = f();
    (t.elapsed(), r)
}

pub fn compile_if_stale(
    src: &Path,
    dst: &Path,
    build: impl FnOnce() -> std::io::Result<ExitStatus>,
) -> bool {
    let mtime = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
    let stale = match (mtime(src), mtime(dst)) {
        (Some(s), Some(d)) => s > d,
        _ => true,
    };
    if !stale {
        return true;
    }
    build().map(|s| s.success()).unwrap_or(false)
}

#[cfg(feature = "matgen")]
pub fn circuit_matrix<T: rslab::Scalar>(
    n: usize,
    n_stages: usize,
    seed: u64,
    diag: impl Fn(f64, &mut rslab::matgen::Rng) -> T,
) -> rslab::GeneralCsc<T> {
    let mut rng = rslab::matgen::Rng::new(seed | 1);
    let (mut r, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    let mut colsum = vec![0.0f64; n];
    let stage = n / n_stages;
    for j in 0..n {
        let s = (j / stage).min(n_stages - 1);
        let lo = s * stage;
        let hi = if s == n_stages - 1 { n } else { lo + stage };
        let span = hi - lo;
        for &t in &[1usize, 2, 17] {
            let i = lo + (j - lo + t) % span;
            if i != j {
                let g = 0.5 + rng.range(-0.5, 0.5).abs();
                r.push(i);
                c.push(j);
                v.push(T::from_real(-g));
                colsum[j] += g;
                let g2 = 0.5 + rng.range(-0.5, 0.5).abs();
                r.push(j);
                c.push(i);
                v.push(T::from_real(-g2));
                colsum[i] += g2;
            }
        }
        if s > 0 && (j - lo).is_multiple_of(3) {
            let i = lo - stage + (j - lo) % stage;
            let g = 0.2 + 0.3 * rng.range(-0.5, 0.5).abs();
            r.push(i);
            c.push(j);
            v.push(T::from_real(-g));
            colsum[j] += g;
        }
    }
    for (j, &cs) in colsum.iter().enumerate() {
        r.push(j);
        c.push(j);
        v.push(diag(cs, &mut rng));
    }
    rslab::GeneralCsc::from_triplets(n, &r, &c, &v).expect("circuit_matrix")
}
