# RSLAB

A sparse direct solver for real and complex matrices in pure Rust: no BLAS,
LAPACK or MKL. Three paths:

- **LDL^T** (Bunch-Kaufman) for symmetric and complex-symmetric matrices,
- **LU** (threshold pivoting) for general unsymmetric matrices,
- **KLU** (block triangular form, per-block Gilbert-Peierls LU) for
  circuit-shaped matrices, with a numeric-only refactor for sweeps.

An automatic path over them factors one pattern for many value sets (Newton
loops, sweeps) in the path its predicted work calls for, refactoring in place.

The five-point Laplacian on a 4 by 4 Dirichlet grid has 64 nonzeros.
The grids show the elimination order for each LDL^T factorization.
Blue squares mark the 40 original positions in the lower triangle, including
the diagonal. Approximate minimum degree (AMD) ordering reduces the fill
in L from 27 to 18 entries (amber circles).

![The unit lower triangular factor L has 67 nonzeros in natural order and 58 in AMD order.](docs/figures/fill.svg)

Generic over `f64`, `f32`, `Complex<f64>` and `Complex<f32>`. The factor is
reproducible for a fixed thread count, memory and flops are estimated from the
analysis before any numeric work, and every factor doubles as a preconditioner
for the built-in Krylov solvers (GMRES, block GMRES, COCG, COCR). For methods
on top of a solver, a block Arnoldi iteration on any operator
(`BlockArnoldi`) and small dense complex linear algebra for its projected
matrices (`rslab::dense`: LU, the Schur form with eigenvectors and shifted
solves).

[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## Install

```toml
[dependencies]
rslab = { git = "https://github.com/milanofthe/rslab", tag = "v1.2.0" }
```

```bash
pip install rslab
```

## Usage

```rust
use rslab::prelude::*;

// Analyze the pattern once (symmetric: lower triangle), factor values many times.
let s = Settings::default();
let sym = LdltSymbolic::analyze(&a, &s)?;
let f = sym.factor(&a, &s)?;
let x = f.solve(&b)?;
let f2 = sym.factor(&a_next, &s)?;                           // same pattern

// Unsymmetric: GeneralCsc with LuSymbolic, or KluSymbolic for circuits.
let mut k = KluSymbolic::analyze(&g, &s)?.factor(&g, &s)?;
k.refactor(&g_next)?;                                        // no pivot search

// A Newton loop: work lent once, then no allocation per solve.
let mut work = SolveWork::new();
k.solve_into(&rhs, &mut dx, &mut work)?;

// The automatic path: entries in assembly order (duplicates sum), KLU for
// sparse work, LDL^T or LU for dense work, each refactored in place.
let sym = AutoSymbolic::new(CscLayout::new(n, &rows, &cols)?)?;
let mut f = sym.factorizer::<f64>();
f.assemble(&entries);
f.refactor(&s)?;
f.solve_into(&rhs, &mut dx, &mut work)?;

// A never-failing factor as a preconditioner.
let m = LdltSolver::factor(&a, &Settings::preconditioner(1e-8))?;
let ks = KrylovSettings::default().with_tol(1e-10);
let res = cocg(&a, &b, &m, &ks, None)?;
let next = cocg(&a_next, &b, &m, &ks, Some(&res.x))?;       // from the last solution
```

```python
import rslab
x = rslab.spsolve(A, b)          # one-shot, on the automatic path
f = rslab.lu(A); x = f.solve(b)  # factor once, solve many
sym = rslab.analyze(A)           # analysis alone, then sym.factor(A_k) per sweep point
```

The [API documentation](https://docs.rs/rslab) covers the settings, threads,
diagnostics, estimates and logging; the Python reference is
[`python/docs/api.md`](python/docs/api.md).

## Performance

Against MKL PARDISO on 28 systems exported from production codes (FEM,
power grids, MoM near field, SuiteSparse circuits), 12 threads each, wall
time relative to PARDISO (below 1 is faster), geomean per class:

| class | factor | refactor | solve | one-shot |
|---|:-:|:-:|:-:|:-:|
| FEM curl-curl (6) | 1.35 | 1.38 | 0.34 | 1.05 |
| power grid (2) | 3.97 | 4.28 | 0.43 | 1.06 |
| MoM near field (7) | 0.95 | 0.90 | 0.37 | 0.74 |
| circuit, KLU path (13) | 4.76 | 1.83 | 0.30 | 1.12 |

One-shot is analysis, factorization and solve. PARDISO runs `pardisoinit`'s
defaults for its matrix type (parallel METIS), per system the faster of its
classic and two-level factorization (`iparm(24)`). On MoM both perturb small
pivots, PARDISO with `iparm(10) = 6` and RSLAB in preconditioner mode at
1e-6.

![wall time per stage](docs/figures/wct_breakdown.png)

Before any numeric work, the memory plan predicts the heap the
factorization will hold and its peak, here against a counting allocator at
12 threads:

![memory plan against the measurement](docs/figures/estimate_accuracy.png)

Reproduce with `python benches/pardiso_corpus.py <corpus>`,
`python benches/memory_peak.py <corpus>` (extension built with the
`alloc-stats` feature) and `python benches/pardiso_corpus_plot.py`.
The corpus itself is rebuilt from pinned commits of the codes it comes from
by `benches/corpus/corpus.py`; `benches/corpus/pool.sh ab A B` measures one
revision against another on it.

## Design

- Left-looking supernodal LDL^T and LU, parallel over the elimination tree in
  a scoped rayon pool (`Threads::Auto` predicts the worker count, capped at 4
  by default), SIMD GEMM updates.
- Orderings: AMD, AMF, RCM and parallel nested dissection, raced on the
  exact fill of each candidate.
- Every tuning constant (race gates, dissection, amalgamation, kernel and
  solve blocking) is a setting, with the tuned value as default.
- Supernodal, tree-parallel solves on the factor's panels.
- KLU: maximum transversal and Tarjan SCC for the block triangular form,
  per-block AMD, Gilbert-Peierls LU; independent blocks factor in parallel.

## License

MIT, Copyright (c) 2026 Milan Rother. RSLAB started from
[feral](https://github.com/jkitchin/feral), Copyright (c) 2026 John Kitchin,
also MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

Consulting, integration and commercial support:
[milanrother.com/consulting](https://milanrother.com/consulting/)
