# rslab Python API reference

Generated from the docstrings of `rslab` 2.0.0 by `tools/gen_api_reference.py`; do not edit by hand.

## Package

RSLAB - a pure-Rust sparse direct solver and preconditioner for NumPy/SciPy.

Four layers wrap the Rust core across `float64`, `float32`, `complex128`,
and `complex64`:

1. `spsolve` - one-shot factor, solve, discard.
2. `auto` / `ldlt` / `lu` / `klu` - reusable factor handles
   (`Auto`, `Ldlt`, `Lu`, `Klu`).
3. `analyze` - symbolic analysis handles (`AutoSymbolic`,
   `LdltSymbolic`, `LuSymbolic`, `KluSymbolic`) for
   factoring many value sets on one sparsity pattern.
4. `gmres` / `gmres_block` / `cocg` / `cocr` - Krylov
   solvers, optionally preconditioned by any factor handle.

Configuration uses `Settings` or the same keyword arguments on the factor
and analysis functions. Worker threads are controlled by `set_threads`.

## One-shot solve

### `spsolve(A, b, *, symmetric: 'bool | None' = None, refine: 'int' = 0, **kwargs)`

One-shot solve of `A x = b` (1-D vector or 2-D `n x nrhs` block).

Uses `auto` by default, or `ldlt` / `lu` when
`symmetric` is `True` / `False`. Runs `refine` iterative refinement
steps and forwards remaining keywords to `Settings`.

## Factor handles

### `auto(A, *, settings: 'Settings | None' = None, **kwargs) -> 'Auto'`

Factor `A` on the automatic path (KLU, supernodal LDL^T, or LU by work and symmetry).

Returns a reusable `Auto` handle with `Auto.backend` and
in-place `Auto.refactor`. Keyword arguments override `settings`.

### `ldlt(A, *, settings: 'Settings | None' = None, **kwargs) -> 'Ldlt'`

Factor a real or complex-symmetric (`A = A^T`) matrix as `P^T A P = L D L^T`.

Reads the lower triangle of `A` (full or triangular input accepted) and
returns a reusable `Ldlt` handle. Keyword arguments override
`settings` (see `Settings`).

### `lu(A, *, settings: 'Settings | None' = None, **kwargs) -> 'Lu'`

Factor a general unsymmetric matrix as `P_r^T A P_c = L U`.

Supernodal left-looking LU with threshold partial pivoting and two-sided
equilibration. Returns a reusable `Lu` handle; keyword arguments
override `settings` (see `Settings`).

### `klu(A, *, settings: 'Settings | None' = None, **kwargs) -> 'Klu'`

Factor a circuit-shaped sparse matrix through the KLU path.

Block triangular form plus per-block AMD-ordered Gilbert-Peierls LU with
fast in-place `Klu.refactor`. Keyword arguments override `settings`.

### class `Auto`

Factor on the automatic path (KLU, LDL^T or LU by predicted work and symmetry),
from `rslab.auto` or `AutoSymbolic.factor`.

**Attributes**

- `backend`: Path taken by the last factorization: ``'dense'``, ``'klu'``, ``'ldlt'`` or ``'lu'``.
- `dtype`: NumPy dtype name of the matrix (``'float64'``, ``'float32'``, ``'complex128'`` or ``'complex64'``).
- `factor_dtype`: NumPy dtype name the factor is stored in (may be lower precision than :attr:`dtype`).
- `factor_nnz`: Stored factor entries (the fill).
- `heap_bytes`: Heap bytes held on the Rust side (factor plus kept matrix copy).
- `n`: Matrix dimension ``n``.
- `n_perturbed`: Statically perturbed pivots (nonzero only in preconditioner mode).

#### `Auto.bind(values, rhs, out)`

Bind C-contiguous `float64` buffers `(values, rhs, out)` for zero-argument
Newton-step calls without per-call conversions or allocations.

Returns a `BoundSolve` whose `__call__()` and `refactor_solve()`
refactor from `values` and solve `A x = rhs` into `out`,
`refactor_solve_transpose()` refactors and solves `A^T x = rhs`, and
`solve()` / `solve_transpose()` reuse the current factor. The
refactor-and-solve methods return `True` on success and `False` on a
zero or non-finite pivot.

#### `Auto.cocg(b, tol=1e-08, maxit=400, x0=None, operator=None)`

Preconditioned COCG for complex-symmetric and real symmetric operators.

#### `Auto.cocr(b, tol=1e-08, maxit=400, x0=None, operator=None)`

Preconditioned COCR for complex-symmetric and real symmetric operators.

#### `Auto.det()`

Determinant `phase * exp(log_abs)` of `log_det`.

#### `Auto.diagnostics()`

Factorization report dictionary (sizes, `decisions`, `numeric`, `solves`, `warnings`, `estimate`, `summary`).

#### `Auto.gmres(b, tol=1e-08, maxit=400, restart=None, x0=None, recycle=None, operator=None)`

Flexible restarted GMRES with this factor as the preconditioner.

#### `Auto.gmres_block(b, tol=1e-08, maxit=400, restart=None, x0=None, operator=None)`

Block GMRES for an `n x nrhs` block with this factor as the preconditioner.

#### `Auto.inverse()`

Dense inverse `A^-1` as an `(n, n)` ndarray.

#### `Auto.log_det()`

Determinant in log form as `(phase, log_abs)` with `det(A) = phase * exp(log_abs)`.

#### `Auto.perturbations()`

Pivots lifted by `preconditioner` as `(rows, cols, deltas)`.

#### `Auto.recycle(k)`

Create a `Recycle` workspace holding up to `k` deflation vectors for `gmres`.

#### `Auto.refactor(data)`

Factor new values on the same pattern in place.

#### `Auto.solve(b, refine=0, target=None, measure='normwise', system='matrix')`

Solve `A x = b` for a 1-D right-hand side `b`, with optional iterative refinement.

#### `Auto.solve_many(b, refine=0, *, target=None, measure='componentwise', system='matrix')`

Solve `A X = B` for a 2-D `n x nrhs` block in one batched pass.

#### `Auto.solve_transpose(b)`

Solve `A^T y = b` (plain transpose) on the same factors.

### class `Ldlt`

Symmetric Bunch-Kaufman factor `P^T A P = L D L^T`, from `rslab.ldlt`
or `LdltSymbolic.factor`.

**Attributes**

- `dtype`: NumPy dtype name of the matrix (``'float64'``, ``'float32'``, ``'complex128'`` or ``'complex64'``).
- `factor_dtype`: NumPy dtype name the factor is stored in (may be lower precision than :attr:`dtype`).
- `factor_nnz`: Stored factor entries (the fill).
- `heap_bytes`: Heap bytes held on the Rust side (factor plus kept matrix copy).
- `inertia`: Inertia ``(n_pos, n_neg, n_zero)`` read off ``D`` (Sylvester's law).
- `n`: Matrix dimension ``n``.
- `n_perturbed`: Statically perturbed pivots (nonzero only in preconditioner mode).

#### `Ldlt.cocg(b, tol=1e-08, maxit=400, x0=None, operator=None)`

Preconditioned COCG for complex-symmetric and real symmetric operators.

#### `Ldlt.cocr(b, tol=1e-08, maxit=400, x0=None, operator=None)`

Preconditioned COCR for complex-symmetric and real symmetric operators.

#### `Ldlt.det()`

Determinant `phase * exp(log_abs)` of `log_det`.

#### `Ldlt.diagnostics()`

Factorization report dictionary (sizes, `decisions`, `numeric`, `solves`, `warnings`, `estimate`, `summary`).

#### `Ldlt.gmres(b, tol=1e-08, maxit=400, restart=None, x0=None, recycle=None, operator=None)`

Flexible restarted GMRES with this factor as the preconditioner.

#### `Ldlt.gmres_block(b, tol=1e-08, maxit=400, restart=None, x0=None, operator=None)`

Block GMRES for an `n x nrhs` block with this factor as the preconditioner.

#### `Ldlt.inverse()`

Dense inverse `A^-1` as an `(n, n)` ndarray.

#### `Ldlt.log_det()`

Determinant in log form as `(phase, log_abs)` with `det(A) = phase * exp(log_abs)`.

#### `Ldlt.perturbations()`

Pivots lifted by `preconditioner` as `(rows, cols, deltas)`.

#### `Ldlt.recycle(k)`

Create a `Recycle` workspace holding up to `k` deflation vectors for `gmres`.

#### `Ldlt.solve(b, refine=0, target=None, measure='normwise', system='matrix')`

Solve `A x = b` for a 1-D right-hand side `b`, with optional iterative refinement.

#### `Ldlt.solve_many(b, refine=0, *, target=None, measure='componentwise', system='matrix')`

Solve `A X = B` for a 2-D `n x nrhs` block in one batched pass.

#### `Ldlt.solve_transpose(b)`

Solve `A^T y = b` (plain transpose) on the same factors.

### class `Lu`

General supernodal LU factor `P_r^T A P_c = L U`, from `rslab.lu`
or `LuSymbolic.factor`.

**Attributes**

- `dtype`: NumPy dtype name of the matrix (``'float64'``, ``'float32'``, ``'complex128'`` or ``'complex64'``).
- `factor_dtype`: NumPy dtype name the factor is stored in (may be lower precision than :attr:`dtype`).
- `factor_nnz`: Stored factor entries (the fill).
- `heap_bytes`: Heap bytes held on the Rust side (factor plus kept matrix copy).
- `n`: Matrix dimension ``n``.
- `n_perturbed`: Statically perturbed pivots (nonzero only in preconditioner mode).

#### `Lu.cocg(b, tol=1e-08, maxit=400, x0=None, operator=None)`

Preconditioned COCG for complex-symmetric and real symmetric operators.

#### `Lu.cocr(b, tol=1e-08, maxit=400, x0=None, operator=None)`

Preconditioned COCR for complex-symmetric and real symmetric operators.

#### `Lu.det()`

Determinant `phase * exp(log_abs)` of `log_det`.

#### `Lu.diagnostics()`

Factorization report dictionary (sizes, `decisions`, `numeric`, `solves`, `warnings`, `estimate`, `summary`).

#### `Lu.gmres(b, tol=1e-08, maxit=400, restart=None, x0=None, recycle=None, operator=None)`

Flexible restarted GMRES with this factor as the preconditioner.

#### `Lu.gmres_block(b, tol=1e-08, maxit=400, restart=None, x0=None, operator=None)`

Block GMRES for an `n x nrhs` block with this factor as the preconditioner.

#### `Lu.inverse()`

Dense inverse `A^-1` as an `(n, n)` ndarray.

#### `Lu.log_det()`

Determinant in log form as `(phase, log_abs)` with `det(A) = phase * exp(log_abs)`.

#### `Lu.perturbations()`

Pivots lifted by `preconditioner` as `(rows, cols, deltas)`.

#### `Lu.recycle(k)`

Create a `Recycle` workspace holding up to `k` deflation vectors for `gmres`.

#### `Lu.solve(b, refine=0, target=None, measure='normwise', system='matrix')`

Solve `A x = b` for a 1-D right-hand side `b`, with optional iterative refinement.

#### `Lu.solve_many(b, refine=0, *, target=None, measure='componentwise', system='matrix')`

Solve `A X = B` for a 2-D `n x nrhs` block in one batched pass.

#### `Lu.solve_transpose(b)`

Solve `A^T y = b` (plain transpose) on the same factors.

### class `Klu`

KLU-path factor (block triangular form plus per-block Gilbert-Peierls LU),
from `rslab.klu` or `KluSymbolic.factor`.

**Attributes**

- `F`: Off-diagonal block entries ``F`` as a SciPy ``csc_matrix``; see :attr:`L`.
- `L`: Unit lower factor ``L`` as a SciPy ``csc_matrix`` satisfying ``(R A)[perm_r][:, perm_c] = L @ U + F``.
- `U`: Upper factor ``U`` as a SciPy ``csc_matrix``; see :attr:`L`.
- `block_ptr`: Diagonal block boundaries (``n_blocks + 1`` entries).
- `dtype`: NumPy dtype name of the matrix (``'float64'``, ``'float32'``, ``'complex128'`` or ``'complex64'``).
- `factor_dtype`: NumPy dtype name the factor is stored in (may be lower precision than :attr:`dtype`).
- `factor_nnz`: Stored factor entries (the fill).
- `heap_bytes`: Heap bytes held on the Rust side (factor plus kept matrix copy).
- `n`: Matrix dimension ``n``.
- `n_blocks`: Number of diagonal blocks of the block triangular form.
- `n_perturbed`: Statically perturbed pivots (nonzero only in preconditioner mode).
- `perm_c`: Column permutation ``perm_c``; see :attr:`L`.
- `perm_r`: Row permutation ``perm_r``; see :attr:`L`.
- `row_scale`: Row scaling factors applied before factorization; see :attr:`L`.

#### `Klu.bind(values, rhs, out)`

Bind C-contiguous `float64` buffers `(values, rhs, out)` for zero-argument
Newton-step calls without per-call conversions or allocations.

Returns a `BoundSolve` whose `__call__()` and `refactor_solve()`
refactor from `values` and solve `A x = rhs` into `out`,
`refactor_solve_transpose()` refactors and solves `A^T x = rhs`, and
`solve()` / `solve_transpose()` reuse the current factor. The
refactor-and-solve methods return `True` on success and `False` on a
zero or non-finite pivot.

#### `Klu.cocg(b, tol=1e-08, maxit=400, x0=None, operator=None)`

Preconditioned COCG for complex-symmetric and real symmetric operators.

#### `Klu.cocr(b, tol=1e-08, maxit=400, x0=None, operator=None)`

Preconditioned COCR for complex-symmetric and real symmetric operators.

#### `Klu.det()`

Determinant `phase * exp(log_abs)` of `log_det`.

#### `Klu.diagnostics()`

Factorization report dictionary (sizes, `decisions`, `numeric`, `solves`, `warnings`, `estimate`, `summary`).

#### `Klu.gmres(b, tol=1e-08, maxit=400, restart=None, x0=None, recycle=None, operator=None)`

Flexible restarted GMRES with this factor as the preconditioner.

#### `Klu.gmres_block(b, tol=1e-08, maxit=400, restart=None, x0=None, operator=None)`

Block GMRES for an `n x nrhs` block with this factor as the preconditioner.

#### `Klu.inverse()`

Dense inverse `A^-1` as an `(n, n)` ndarray.

#### `Klu.log_det()`

Determinant in log form as `(phase, log_abs)` with `det(A) = phase * exp(log_abs)`.

#### `Klu.perturbations()`

Pivots lifted by `preconditioner` as `(rows, cols, deltas)`.

#### `Klu.recycle(k)`

Create a `Recycle` workspace holding up to `k` deflation vectors for `gmres`.

#### `Klu.refactor(data)`

Numeric-only refactorization with new values on the same sparsity pattern.

#### `Klu.solve(b, refine=0, target=None, measure='normwise', system='matrix')`

Solve `A x = b` for a 1-D right-hand side `b`, with optional iterative refinement.

#### `Klu.solve_many(b, refine=0, *, target=None, measure='componentwise', system='matrix')`

Solve `A X = B` for a 2-D `n x nrhs` block in one batched pass.

#### `Klu.solve_transpose(b)`

Solve `A^T y = b` (plain transpose) on the same factors.

## Symbolic analysis

### `analyze(A, path: 'str' = 'auto', *, settings=None, **kwargs)`

Symbolic analysis of `A` for `path` in `{'auto', 'ldlt', 'lu', 'klu'}`.

Returns an analysis handle (`AutoSymbolic`, `LdltSymbolic`,
`LuSymbolic`, or `KluSymbolic`) whose `factor(data)` reuses
the analysis across value sets on the same sparsity pattern.

### class `AutoSymbolic`

Pattern analyzed for the automatic path, from `rslab.analyze` with `path='auto'`.

**Attributes**

- `heap_bytes`: Heap bytes held on the Rust side, including the stored pattern.
- `n`: Matrix dimension ``n``.
- `route`: Path family selected by predicted work: ``'dense'``, ``'klu'`` or ``'supernodal'``.

#### `AutoSymbolic.factor(data)`

Numeric factorization of `data` (SciPy matrix or CSC value array) on the analyzed pattern.

#### `AutoSymbolic.memory_plan(dtype='float64', nrhs=1, settings=None, **kwargs)`

Predicted heap budget for a factorization and solve on the automatic path.

### class `LdltSymbolic`

Analysis of a symmetric pattern for the LDL^T path, from `rslab.analyze` with `path='ldlt'`.

**Attributes**

- `factor_nnz`: Predicted factor entries.
- `front_dims`: ``(columns, rows)`` of every front.
- `heap_bytes`: Heap bytes held on the Rust side, including the stored pattern.
- `level_widths`: Supernodes per tree level, root level first.
- `n`: Matrix dimension ``n``.
- `n_levels`: Levels of the supernodal elimination tree.
- `settings`: Analysis settings used as defaults for :meth:`factor`.

#### `LdltSymbolic.estimate_memory(dtype='float64')`

A-priori memory and work estimate for a factor in `dtype`.

#### `LdltSymbolic.factor(data, settings=None, **kwargs)`

Numeric factorization of new values (SciPy matrix or CSC value array) on the analyzed pattern.

#### `LdltSymbolic.memory_plan(dtype='float64', nrhs=1, settings=None, **kwargs)`

Predicted heap budget (`peak_bytes`, `resident_bytes`, and parts) for a factorization and solve.

### class `LuSymbolic`

Analysis of a general pattern for the supernodal LU path, from `rslab.analyze` with `path='lu'`.

**Attributes**

- `factor_nnz`: Predicted factor entries.
- `front_dims`: ``(columns, rows)`` of every front.
- `heap_bytes`: Heap bytes held on the Rust side, including the stored pattern.
- `level_widths`: Supernodes per tree level, root level first.
- `n`: Matrix dimension ``n``.
- `n_levels`: Levels of the supernodal elimination tree.
- `settings`: Analysis settings used as defaults for :meth:`factor`.

#### `LuSymbolic.estimate_memory(dtype='float64')`

A-priori memory and work estimate for a factor in `dtype`.

#### `LuSymbolic.factor(data, settings=None, **kwargs)`

Numeric factorization of new values (SciPy matrix or CSC value array) on the analyzed pattern.

#### `LuSymbolic.memory_plan(dtype='float64', nrhs=1, settings=None, **kwargs)`

Predicted heap budget (`peak_bytes`, `resident_bytes`, and parts) for a factorization and solve.

### class `KluSymbolic`

Analysis of a general pattern for the KLU path, from `rslab.analyze` with `path='klu'`.

**Attributes**

- `block_ptr`: Block boundaries in the permuted order (``n_blocks + 1`` entries).
- `factor_nnz`: Predicted factor entries.
- `heap_bytes`: Heap bytes held on the Rust side, including the stored pattern.
- `max_block_size`: Dimension of the largest diagonal block.
- `n`: Matrix dimension ``n``.
- `n_blocks`: Number of diagonal blocks of the block triangular form.
- `settings`: Analysis settings used as defaults for :meth:`factor`.

#### `KluSymbolic.estimate_memory(dtype='float64')`

A-priori memory and work estimate for a factor in `dtype`.

#### `KluSymbolic.factor(data, settings=None, **kwargs)`

Numeric factorization of new values (SciPy matrix or CSC value array) on the analyzed pattern.

#### `KluSymbolic.memory_plan(dtype='float64', nrhs=1, settings=None, **kwargs)`

Predicted heap budget (`peak_bytes`, `resident_bytes`, and parts) for a factorization and solve.

## Configuration

### class `Settings`

Settings for KLU, LU, LDL^T and the automatic path.

Construct from keyword arguments and pass as `settings=`, or supply the
same keywords directly to factor and analysis functions. Unknown keywords
raise `TypeError` and invalid values raise `ValueError`.

**Parameters**

- `ordering` ({'auto', 'amd', 'amf', 'metis', 'rcm'}, default 'auto'): Fill-reducing ordering for the supernodal paths.
- `nd_ensemble` (bool, default False): Race multiple nested-dissection seeds on heavy factorizations.
- `klu_contest` (bool, default False): Contest minimum fill against minimum degree per KLU block.
- `pivot_threshold` (float, optional): Threshold partial pivoting in `[0, 1]` (`1e-3` on KLU, `0.1` on LU).
- `delayed_pivots` (bool, default False): Enable delayed pivoting on the LU path.
- `scaling` ({'one_pass', 'inf_norm', 'mc64', 'row_max', 'identity'} or array, optional): Equilibration before factorization (`'row_max'` on KLU, `'one_pass'` on LU/LDL^T).
- `matching` (bool, default True): Enable maximum-product row matching (MC64) on KLU and LU.
- `symmetry_tol` (float, default 0): Relative value-symmetry tolerance for the automatic LDL^T route.
- `preconditioner` (float, optional): Static-pivot floor on equilibrated pivots; lifts smaller pivots instead of failing.
- `force_accept` (bool, default False): Accept tiny pivots in exact mode instead of raising.
- `factor_dtype` (str or dtype, optional): Lower-precision twin for storing the factor (`'float32'` or `'complex64'`).
- `interrupt` (Interrupt, optional): Cancellation flag polled by the numeric phase.
- `serial` (bool, default False): Run factorizations and solves strictly on the calling thread without entering the pool.

#### `Settings.to_dict()`

Settings as a dictionary, one key per keyword argument.

### class `Interrupt`

Caller-owned cancellation flag polled by the numeric phase.

Pass as `interrupt=` to `Settings` or factor functions. Calling
`cancel` stops the running factorization with `RuntimeError`;
`reset` re-arms the flag.

**Attributes**

- `is_set`: ``True`` after :meth:`cancel` until :meth:`reset`.

#### `Interrupt.cancel()`

Request cancellation of factorizations carrying this flag.

#### `Interrupt.reset()`

Clear the flag so later factorizations run to completion.

## Krylov solvers

### `gmres(A, b, M=None, *, tol: 'float' = 1e-08, maxit: 'int' = 400, restart: 'int | None' = None, x0=None, recycle: 'Recycle | None' = None) -> 'KrylovResult'`

Flexible restarted GMRES on `A x = b`, optionally preconditioned by `M`.

Returns a `KrylovResult` unpacking as `(x, converged, iters, final_res, stop)`.

### `gmres_block(A, B, M=None, *, tol: 'float' = 1e-08, maxit: 'int' = 400, restart: 'int | None' = None, x0=None) -> 'KrylovResult'`

Block GMRES on `A X = B` for an `n x nrhs` block, optionally preconditioned by `M`.

### `cocg(A, b, M=None, *, tol: 'float' = 1e-08, maxit: 'int' = 400, x0=None) -> 'KrylovResult'`

Conjugate orthogonal conjugate gradient (COCG) on complex- or real-symmetric `A x = b`.

### `cocr(A, b, M=None, *, tol: 'float' = 1e-08, maxit: 'int' = 400, x0=None) -> 'KrylovResult'`

Conjugate orthogonal conjugate residual (COCR) on complex- or real-symmetric `A x = b`.

### class `KrylovResult`

Outcome of an iterative solve; unpacks as `(x, converged, iters, final_res, stop)`.

**Attributes**

- `converged`
- `final_res`
- `iters`
- `stop`
- `x`

### class `Recycle`

Deflation-subspace carrier for `Ldlt.gmres` / `Lu.gmres` /
`Klu.gmres` / `Auto.gmres`, created by `handle.recycle(k)`.

**Attributes**

- `active`: Deflation vectors currently held.
- `dtype`: Scalar field matching the handle that created this workspace.
- `k`: Target subspace dimension.

#### `Recycle.clear()`

Drop the held vectors so the next solve starts cold.

## Threads and logging

### `set_threads(threads)`

Set the number of worker threads every later call runs on (`0`: one per
logical core). The factors do not depend on it beyond rounding.

### `threads()`

The number of worker threads the calls run on.

### `set_log_level(level)`

Set the log level: `'trace'`, `'debug'`, `'info'`, `'warning'` (default), `'error'`, or `'off'`.

### `log_level()`

Current log level of the solver core in lowercase.

### `set_log_sink(sink)`

Route core log messages to `sink(level, message)` on the calling thread; `None` restores stderr.
