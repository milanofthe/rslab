//! The analysis, first factor, refactor and solve of a real Matrix Market
//! matrix on the KLU path, on the supernodal LU path or on the automatic
//! path, on a lent pool of `threads` workers.
//!
//! The analysis and the first factor are timed once, then `--reps` solves
//! after it, as a caller with many right-hand sides runs them. The refactors run on
//! the last factor with two value sets of the pattern in turn, the matrix and
//! a perturbed copy, so that every refactor works on new values: `--reps`
//! refactors first, over which a KLU refactor on a pool tries its ways, then
//! `--reps` timed refactors, each followed by a timed solve. A buffer of
//! `--interleave <MB>` is written before each timed run, as a solver's
//! evaluations evict the caches between its factorizations. One line gives
//! the times (median and fastest of the timed runs), the fill, the memory
//! plan of the analysis against the heap the factor holds, the backward
//! error of the solve after the last refactor, and digests of the bits of
//! the first factor (KLU) or of its solution (LU), of the last refactor
//! (KLU) and of the solution after it. With `--features probe` one more
//! refactor runs in an rsprobe context and its scopes name the way it took.
//!
//! `--describe` instead prints what the analyses predict before any numeric
//! work: the path the automatic route takes, KLU's flops per factor entry
//! (its routing quantity), the fill and flops of both paths, and the share
//! of the supernodal flops in fronts at least 16 and 64 columns wide.
//!
//! `cargo run --release --example klu_refactor -- <file.mtx> [threads] [--path klu|lu|lu0|auto] [--contest] [--reps n] [--interleave MB] [--describe]`
//!
//! `lu` is the LU path with its default threshold, `lu0` with threshold 0,
//! which keeps the diagonal pivot unless it is exactly zero. `auto` is the
//! path that the automatic route selects, analyzed as `AutoSymbolic::analyze`
//! does it. `--contest` sets `Ordering::contest`, with which KLU keeps AMD
//! or AMF per block.
use rslab::{
    AutoSolver, AutoSymbolic, CscLayout, Factorization, GeneralCsc, KluSolver, KluSymbolic,
    LuSolver, LuSymbolic, MemoryPlan, MtxLoaded, RefineOperator, RslabError, Scalar, Settings,
};
use std::sync::Arc;
use std::time::Instant;

#[path = "lent.rs"]
mod lent;
#[path = "../tests/common/residual.rs"]
mod residual;

const PERTURBATION: f64 = 1e-2;
const DESCRIBED_FRONT_WIDTHS: [usize; 2] = [16, 64];

trait Path: Sized {
    type Factor: Factorization<f64>;
    fn analyze(a: &GeneralCsc<f64>, s: &Settings) -> Result<Self, RslabError>;
    fn factor(&self, a: &GeneralCsc<f64>, s: &Settings) -> Result<Self::Factor, RslabError>;
    fn refactor(
        &self,
        a: &GeneralCsc<f64>,
        s: &Settings,
        f: &mut Self::Factor,
    ) -> Result<(), RslabError>;
    fn plan(&self, s: &Settings) -> MemoryPlan;
    fn held(f: &Self::Factor) -> u64;
    fn factor_values_digest(f: &Self::Factor) -> Option<u64>;
}

impl Path for KluSymbolic {
    type Factor = KluSolver<f64>;
    fn analyze(a: &GeneralCsc<f64>, s: &Settings) -> Result<Self, RslabError> {
        KluSymbolic::analyze(a, s)
    }
    fn factor(&self, a: &GeneralCsc<f64>, s: &Settings) -> Result<Self::Factor, RslabError> {
        KluSymbolic::factor(self, a, s)
    }
    fn refactor(
        &self,
        a: &GeneralCsc<f64>,
        _: &Settings,
        f: &mut Self::Factor,
    ) -> Result<(), RslabError> {
        f.refactor(a)
    }
    fn plan(&self, s: &Settings) -> MemoryPlan {
        self.memory_plan::<f64>(s, 1)
    }
    fn held(f: &Self::Factor) -> u64 {
        f.heap_bytes()
    }
    fn factor_values_digest(f: &Self::Factor) -> Option<u64> {
        Some(digest(&[f.l_matrix().values, f.u_matrix().values].concat()))
    }
}

impl Path for LuSymbolic {
    type Factor = LuSolver<f64>;
    fn analyze(a: &GeneralCsc<f64>, s: &Settings) -> Result<Self, RslabError> {
        LuSymbolic::analyze(a, s)
    }
    fn factor(&self, a: &GeneralCsc<f64>, s: &Settings) -> Result<Self::Factor, RslabError> {
        LuSymbolic::factor(self, a, s)
    }
    fn refactor(
        &self,
        a: &GeneralCsc<f64>,
        s: &Settings,
        f: &mut Self::Factor,
    ) -> Result<(), RslabError> {
        LuSymbolic::refactor(self, a, s, f)
    }
    fn plan(&self, s: &Settings) -> MemoryPlan {
        self.memory_plan::<f64>(s, 1)
    }
    fn held(f: &Self::Factor) -> u64 {
        f.heap_bytes()
    }
    fn factor_values_digest(_: &Self::Factor) -> Option<u64> {
        None
    }
}

impl Path for Arc<AutoSymbolic> {
    type Factor = AutoSolver<'static, f64>;
    fn analyze(a: &GeneralCsc<f64>, s: &Settings) -> Result<Self, RslabError> {
        AutoSymbolic::analyze(CscLayout::of(a)?, &a.values, s).map(Arc::new)
    }
    fn factor(&self, a: &GeneralCsc<f64>, s: &Settings) -> Result<Self::Factor, RslabError> {
        let mut f = AutoSolver::new(self.clone());
        f.values_mut().copy_from_slice(&a.values);
        f.refactor(s)?;
        Ok(f)
    }
    fn refactor(
        &self,
        a: &GeneralCsc<f64>,
        s: &Settings,
        f: &mut Self::Factor,
    ) -> Result<(), RslabError> {
        f.values_mut().copy_from_slice(&a.values);
        f.refactor(s).map(|_| ())
    }
    fn plan(&self, s: &Settings) -> MemoryPlan {
        self.memory_plan::<f64>(s, 1).unwrap_or_default()
    }
    fn held(f: &Self::Factor) -> u64 {
        f.heap_bytes()
    }
    fn factor_values_digest(_: &Self::Factor) -> Option<u64> {
        None
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let opt = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
    };
    let reps = opt("--reps").and_then(|v| v.parse().ok()).unwrap_or(20);
    let interleave = opt("--interleave")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let path = opt("--path").map_or("klu", |s| s.as_str());
    let threads = args
        .get(2)
        .filter(|a| !a.starts_with("--"))
        .and_then(|a| a.parse().ok())
        .unwrap_or(0);
    rspool::install(lent::lend(Some(threads)), || {
        let MtxLoaded::General(a) =
            rslab::read_mtx_any(std::path::Path::new(&args[1])).expect("read mtx")
        else {
            panic!("a general matrix");
        };
        let a = GeneralCsc {
            n: a.n,
            col_ptr: a.col_ptr.clone(),
            row_idx: a.row_idx.clone(),
            values: a.values.iter().map(|v| v.re).collect::<Vec<f64>>(),
        };
        if args.iter().any(|a| a == "--describe") {
            return describe(&a);
        }
        let contest = args.iter().any(|a| a == "--contest");
        let settings = Settings::default().with_klu_contest(contest);
        let r = match path {
            "klu" => run::<KluSymbolic>(path, &a, &settings, reps, interleave),
            "lu" => run::<LuSymbolic>(path, &a, &settings, reps, interleave),
            "auto" => run::<Arc<AutoSymbolic>>(path, &a, &settings, reps, interleave),
            "lu0" => {
                let s = settings.clone().with_pivot_threshold(0.0);
                run::<LuSymbolic>(path, &a, &s, reps, interleave)
            }
            p => panic!("unknown path {p}"),
        };
        if let Err(e) = r {
            println!("path={path} threads={} FAILED: {e}", rspool::threads());
        }
    })
}

fn run<P: Path>(
    path: &str,
    a: &GeneralCsc<f64>,
    s: &Settings,
    reps: usize,
    interleave: usize,
) -> Result<(), RslabError> {
    let mut buf = vec![0u8; interleave << 20];
    let mut pollute = || {
        for (i, b) in buf.iter_mut().enumerate().step_by(64) {
            *b = b.wrapping_add(i as u8);
        }
    };
    let mut other = a.clone();
    for (k, v) in other.values.iter_mut().enumerate() {
        *v *= 1.0 + PERTURBATION * (((k * 7) % 13) as f64 / 6.0 - 1.0);
    }
    let sets = [a, &other];
    let b: Vec<f64> = (0..a.n).map(|i| ((i * 7) % 13) as f64 - 6.0).collect();
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;

    pollute();
    let t = Instant::now();
    let sym = P::analyze(a, s)?;
    let t_ana = ms(t);
    let plan = sym.plan(s);
    pollute();
    let t = Instant::now();
    let mut f = sym.factor(a, s)?;
    let t_fac = ms(t);
    let factored = match P::factor_values_digest(&f) {
        Some(bits) => bits,
        None => digest(&f.solve(&b)?),
    };
    let mut tf = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        f.solve(&b)?;
        tf.push(ms(t));
    }
    for i in 0..reps {
        sym.refactor(sets[(i + 1) % 2], s, &mut f)?;
    }
    let (mut tr, mut ts) = (Vec::new(), Vec::new());
    let mut x = Vec::new();
    let mut last = 0;
    for i in 0..reps {
        last = (reps + i + 1) % 2;
        pollute();
        let t = Instant::now();
        sym.refactor(sets[last], s, &mut f)?;
        tr.push(ms(t));
        pollute();
        let t = Instant::now();
        x = f.solve(&b)?;
        ts.push(ms(t));
    }
    let berr = residual::backward_error(sets[last], &x, &b);
    let mb = |v: u64| v as f64 / (1u64 << 20) as f64;
    println!(
        "path={} n={} nnz={} threads={} analyze {:.3} ms  factor {:.3} ms  solves after it {:.3} ms (min {:.3})  refactor {:.3} ms (min {:.3})  solve {:.3} ms (min {:.3})  fill {}  plan factor {:.1} MB peak {:.1} MB  held {:.1} MB  berr {:.1e}",
        path,
        a.n,
        a.nnz(),
        rspool::threads(),
        t_ana,
        t_fac,
        median(&tf),
        min(&tf),
        median(&tr),
        min(&tr),
        median(&ts),
        min(&ts),
        f.factor_nnz(),
        mb(plan.factor_bytes),
        mb(plan.peak_bytes()),
        mb(P::held(&f)),
        berr,
    );
    println!(
        "bits: factor {factored:016x}  refactor {:016x}  solve {:016x}",
        P::factor_values_digest(&f).unwrap_or(0),
        digest(&x),
    );
    #[cfg(feature = "probe")]
    {
        let ctx = rslab::rsprobe::Context::builder()
            .threshold(rslab::rsprobe::Level::DEBUG)
            .build();
        {
            let _on = ctx.enter();
            sym.refactor(sets[(last + 1) % 2], s, &mut f)?;
        }
        let rec = ctx.record();
        let mut seen: Vec<(&str, u64)> = Vec::new();
        let (mut sections, mut width) = (0, 0);
        for (id, node) in rec.nodes.iter().enumerate() {
            let names: Vec<&str> = rec.path(id as u32).iter().map(|site| site.name).collect();
            if !names.contains(&"refactor") {
                continue;
            }
            sections += node.get("sections");
            width += node.get("width");
            if let Some(&name) = names.last() {
                if ["serial block", "levels", "pipelined"].contains(&name) {
                    match seen.iter_mut().find(|e| e.0 == name) {
                        Some(e) => e.1 += node.get("calls"),
                        None => seen.push((name, node.get("calls"))),
                    }
                }
            }
        }
        println!("way: {seen:?}  sections {sections}  width {width}");
    }
    Ok(())
}

fn describe(a: &GeneralCsc<f64>) {
    let s = Settings::default();
    let layout = rslab::CscLayout::of(a).expect("layout");
    let route = rslab::AutoSymbolic::analyze(layout, &a.values, &s).map(|r| {
        if r.is_supernodal() == Some(true) {
            "supernodal"
        } else {
            "klu"
        }
    });
    let klu = KluSymbolic::analyze(a, &s).expect("klu analysis");
    let per_entry = klu.estimated_flops() as f64 / klu.estimated_factor_nnz().max(1) as f64;
    let lu = LuSymbolic::analyze(a, &s).expect("lu analysis");
    let fronts = lu.front_dims();
    let work = |(nc, nr): (usize, usize)| (nr * nr * nc) as f64;
    let total: f64 = fronts.iter().copied().map(work).sum();
    let share = |w: usize| {
        let wide: f64 = fronts.iter().copied().filter(|f| f.0 >= w).map(work).sum();
        wide / total.max(1.0)
    };
    println!(
        "describe n={} nnz={} route {:?}  klu: blocks {} flops/entry {:.1} fill est {} flops est {:.3e}  lu: fill {} flops est {:.3e} matching {} supernodes {} widest {} share >={} {:.3} >={} {:.3}",
        a.n,
        a.nnz(),
        route,
        klu.n_blocks(),
        per_entry,
        klu.estimated_factor_nnz(),
        klu.estimated_flops() as f64,
        lu.symbolic_factor_nnz(),
        lu.estimate_memory::<f64>().factor_flops as f64,
        lu.has_matching(),
        fronts.len(),
        fronts.iter().map(|f| f.0).max().unwrap_or(0),
        DESCRIBED_FRONT_WIDTHS[0],
        share(DESCRIBED_FRONT_WIDTHS[0]),
        DESCRIBED_FRONT_WIDTHS[1],
        share(DESCRIBED_FRONT_WIDTHS[1]),
    );
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn min(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::INFINITY, f64::min)
}

fn digest(v: &[f64]) -> u64 {
    let mut h = std::hash::DefaultHasher::new();
    for x in v {
        std::hash::Hasher::write_u64(&mut h, x.to_bits());
    }
    std::hash::Hasher::finish(&h)
}
