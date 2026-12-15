# rslab Python API reference

Generated from the docstrings of `rslab` 2.0.0 by `tools/gen_api_reference.py`; do not edit by hand.

## Package

RSLAB - a pure-Rust sparse direct solver and preconditioner for NumPy/SciPy.

A thin, allocation-light wrapper over the RSLAB Rust core: a drop-in
alternative to `scipy.sparse.linalg.spsolve` / Intel MKL PARDISO for the
factor-once, solve-many workloads that dominate FEM, method-of-moments, and
circuit-extraction codes. Three factorization paths cover the operator
classes:

**Symmetric** matrices (real, or complex-symmetric `A = A^T`)
are factored by a supernodal Bunch-Kaufman method,

```math
P^T A P = L D L^T,
```
**general unsymmetric** matrices by a supernodal left-looking LU with
threshold partial pivoting,

```math
P_r^T A P_c = L U,
```
and **circuit-shaped** matrices (MNA / SPICE class: extremely sparse,
unsymmetric, near-triangularizable) by a KLU-style path - block triangular
form plus a per-block Gilbert-Peierls LU - whose numeric-only `refactor`
makes fixed-pattern sweeps cheap. The **automatic** path (`auto`)
picks among the three by the work the analysis predicts: KLU for sparse
work, the supernodal `L D L^T` for symmetric values or `L U` for dense
work; `spsolve` and `analyze` take it by default.

The solver is **type-agnostic**: the matrix `dtype` selects the arithmetic
field, so `float64` / `float32` run the real path and `complex128` /
`complex64` the complex path through the *same* call, at half the memory
for the 32-bit fields.

The API has four layers, each a thin step below the previous one:

1. `spsolve` - one-shot factor, solve, discard.
2. `auto` / `ldlt` / `lu` / `klu` - factor once into
   a handle (`Auto`, `Ldlt`, `Lu`, `Klu`), solve
   many.
3. `analyze` - the symbolic analysis alone (`AutoSymbolic`,
   `LdltSymbolic`, `LuSymbolic`, `KluSymbolic`); factor
   many value sets on one pattern.
4. `gmres` / `gmres_block` / `cocg` / `cocr` -
   Krylov solvers, optionally preconditioned by any factor handle.

Configuration is a `Settings` object of every path, or the same
keywords given to the factor functions directly.

**Example**

```python
import numpy as np, scipy.sparse as sp, rslab

A = sp.random(2000, 2000, density=1e-3, format="csc") + sp.eye(2000) * 10
A = A + A.T                       # make it symmetric
b = np.random.rand(2000)
x = rslab.spsolve(A, b)           # one-shot: factor + solve + discard

f = rslab.ldlt(A)                 # factor once ...
x1 = f.solve(b)                   # ... solve many
X  = f.solve_many(np.random.rand(2000, 8))   # 8 right-hand sides at once

sym = rslab.analyze(A, path="ldlt")          # analyze once ...
for scale in (1.0, 2.0, 3.0):
    f = sym.factor(A.data * scale)           # ... factor many value sets
```
**Note**

The numeric factor is **bit-identical regardless of the thread count**; the
worker count affects wall time and transient memory, not the result. Every
call runs on one pool of worker threads, 4 by default (the pareto-optimal
throughput-per-core point on typical sparse factorizations);
`set_threads` sets another count.

**References**

.. [1] Bunch, J. R., & Kaufman, L. (1977). "Some stable methods for calculating
       inertia and solving symmetric linear systems." *Mathematics of
       Computation*, 31(137), 163-179. `10.1090/S0025-5718-1977-0428694-0`
.. [2] Davis, T. A. (2006). *Direct Methods for Sparse Linear Systems*. SIAM.
       `10.1137/1.9780898718881`
.. [3] Davis, T. A., & Palamadai Natarajan, E. (2010). "Algorithm 907: KLU, a
       direct sparse solver for circuit simulation problems." *ACM Transactions
       on Mathematical Software*, 37(3). `10.1145/1824801.1824814`

## One-shot solve

### `spsolve(A, b, *, symmetric: 'bool | None' = None, refine: 'int' = 0, **kwargs)`

One-shot solve of `A x = b` (factor, solve, discard).

Factors on the automatic path (`auto`): KLU for sparse work, the
supernodal `L D L^T` (values symmetric within `1e-12` relative) or
`L U` for dense work and under `preconditioner` or `force_accept`.
Given `Settings` keywords configure the path taken. For repeated
solves against one matrix keep the handle instead (`auto` /
`ldlt` / `lu` / `klu`).

**Parameters**

- `A` (scipy.sparse matrix or array-like): The `n x n` system matrix.
- `b` (ndarray): Right-hand side: a 1-D vector of length `n` or a 2-D `n x nrhs` block. Cast to the factor's dtype automatically.
- `symmetric` (bool, optional): Force the symmetric `L D L^T` path (`True`) or the unsymmetric `L U` path (`False`). When omitted, the automatic path decides.
- `refine` (int, default 0): Steps of iterative refinement against the original matrix, per right-hand side. Meaningful with `preconditioner=...`, where the factor is inexact.
- `**kwargs`: Any `Settings` keyword.

**Returns**

- `ndarray`: The solution, matching the shape of `b`.

**Raises**

- `ValueError`: If `b` is neither 1-D nor 2-D.
- `RuntimeError`: If the (exact-mode) factorization hits a zero pivot; set `preconditioner=...` to use never-fail static pivoting.

**Example**

```python
x = rslab.spsolve(A, b)                          # the automatic path
X = rslab.spsolve(A, np.random.rand(n, 5))       # 5 right-hand sides
x = rslab.spsolve(A, b, preconditioner=1e-8, refine=2)
```

## Factor handles

### `auto(A, *, settings: 'Settings | None' = None, **kwargs) -> 'Auto'`

Factor a matrix on the **automatic** path: the path its work calls for.

KLU's analysis predicts the factorization's flops per factor entry. Below
25 the matrix is sparse work and KLU factors it; above it (large fronts:
meshes, power grids) the supernodal paths do, `L D L^T` when the matrix
is structurally symmetric and its values are symmetric (within the
setting `symmetry_tol`), `L U` otherwise.
`Auto.refactor` factors new values of the same pattern in place, on
the path they take.

**Parameters**

- `A` (scipy.sparse matrix or array-like): The `n x n` system matrix (full, CSC after conversion).
- `settings` (Settings, optional): The settings of every path.
- `**kwargs`: Any `Settings` keyword, overriding `settings`.

**Returns**

- `Auto`: A reusable factor handle with `Auto.backend`, the solve methods, `Auto.refactor`, the Krylov methods and `Auto.diagnostics`.

**Raises**

- `RuntimeError`: If the matrix is structurally or numerically singular.

**Example**

```python
f = rslab.auto(A)                       # KLU, LDL^T or LU
print(f.backend)
x = f.solve(b)
f.refactor(A2.data)                     # same pattern, new values
```

### `ldlt(A, *, settings: 'Settings | None' = None, **kwargs) -> 'Ldlt'`

Factor a **symmetric** matrix as `P^T A P = L D L^T`.

A supernodal Bunch-Kaufman `L D L^T` factorization with a
fill-reducing ordering `P`, for real symmetric (`float64` /
`float32`) and **complex-symmetric** (`complex128` / `complex64`,
i.e. `A = A^T`, *not* Hermitian) matrices; the `dtype`
selects the path. Only the lower triangle is read (extracted
automatically), so `A` may be stored full or triangular.

**Parameters**

- `A` (scipy.sparse matrix or array-like): The symmetric `n x n` system matrix. Converted to CSC and its lower triangle taken; duplicate entries are summed.
- `settings` (Settings, optional): A prepared `Settings` object.
- `**kwargs`: Any `Settings` keyword (`preconditioner`, `force_accept`, `ordering`, `scaling`, `interrupt` ...), overriding `settings`.

**Returns**

- `Ldlt`: A reusable factor handle: `Ldlt.solve`, `Ldlt.solve_many`, the Krylov methods with the factor as preconditioner, and `Ldlt.diagnostics`.

**Raises**

- `RuntimeError`: If a pivot is numerically zero in exact mode (the matrix is rank deficient). Set `preconditioner=...` (recommended) or `force_accept=True` to proceed.
- `ValueError`: On an unsupported dtype, a non-square matrix or an invalid setting.

**Example**

```python
f = rslab.ldlt(A)                       # defaults
f = rslab.ldlt(A, ordering="metis")
f = rslab.ldlt(A, preconditioner=1e-8)  # never-fail static pivoting
x = f.solve(b, refine=2)
print(f.inertia, f.diagnostics()["summary"])
```

### `lu(A, *, settings: 'Settings | None' = None, **kwargs) -> 'Lu'`

Factor a **general** (unsymmetric) matrix as `P_r^T A P_c = L U`.

A supernodal left-looking LU with threshold
partial pivoting and two-sided equilibration, over the same four scalar
fields as `ldlt`. The full matrix is read.

**Parameters**

- `A` (scipy.sparse matrix or array-like): The `n x n` system matrix. Converted to CSC; duplicates summed.
- `settings` (Settings, optional): A prepared `Settings` object.
- `**kwargs`: Any `Settings` keyword, overriding `settings`. `pivot_threshold` (default 0.1) is the threshold-pivoting tolerance of this path; `scaling` is the two-sided equilibration: `'one_pass'` (default), `'inf_norm'` (iterated until every row and column maximum is one) or `'identity'`; a symmetric scaling is reported under `diagnostics()['warnings']`.

**Returns**

- `Lu`: A reusable factor handle (`Lu.solve`, `Lu.solve_many`, Krylov methods, `Lu.diagnostics`).

**Raises**

- `RuntimeError`: On a numerically zero pivot in exact mode.
- `ValueError`: On an unsupported dtype, a non-square matrix or an invalid setting.

**Example**

```python
f = rslab.lu(A)
x = f.solve(b)
r = f.gmres(b, tol=1e-10)               # the factor as preconditioner
x, converged, iters, res, stop = rslab.lu(A, preconditioner=1e-8).gmres(b)
```

### `klu(A, *, settings: 'Settings | None' = None, **kwargs) -> 'Klu'`

Factor a general matrix through the **KLU** path (circuit-shaped systems).

Block triangular form (BTF) plus a per-block AMD-ordered Gilbert-Peierls
left-looking LU with diagonal-preference pivoting, following KLU
(Davis & Palamadai Natarajan 2010). Built for MNA / SPICE matrices:
extremely sparse, unsymmetric, nearly triangular. The
`Klu.refactor` fast path re-factors new values on the same pattern
without symbolic work or pivot search.

**Parameters**

- `A` (scipy.sparse matrix or array-like): The `n x n` system matrix (full, CSC after conversion).
- `settings` (Settings, optional): A prepared `Settings` object.
- `**kwargs`: Any `Settings` keyword (`pivot_threshold`, `scaling`, `matching`, `interrupt`), overriding `settings`.

**Returns**

- `Klu`: A reusable factor handle with `Klu.solve`, `Klu.solve_many`, `Klu.solve_transpose`, `Klu.refactor`, the Krylov methods, `Klu.diagnostics`, and the factors `Klu.L`, `Klu.U`, `Klu.F` with their permutations and scaling.

**Raises**

- `RuntimeError`: If the matrix is structurally singular (no complete matching) or a block hits a numerically zero pivot.

**Example**

```python
f = rslab.klu(A)                        # factor once
x = f.solve(b)
f.refactor(A2.data)                     # same pattern, new values
x2 = f.solve(b)
y = f.solve_transpose(b)                # A^T y = b on the same factors
```

### class `Auto`

A factor on the automatic path, from `rslab.auto` or
`AutoSymbolic.factor`: KLU for sparse work, the supernodal
`L D L^T` for symmetric values or `L U` for dense work, as the
analysis predicts it. `refactor` factors new values of the same
pattern in place on the path they take.

**Attributes**

- `backend`: The path of the last factorization: ``'klu'``, ``'ldlt'`` or ``'lu'``.
- `dtype`: NumPy dtype name of the factor (``'float64'``, ``'float32'``, ``'complex128'`` or ``'complex64'``).
- `factor_dtype`: NumPy dtype name the factor is stored in: :attr:`dtype`, or its lower-precision twin for a mixed-precision factor (``factor_dtype`` setting), which the solves and Krylov methods apply in :attr:`dtype`.
- `factor_nnz`: Stored factor entries (the fill).
- `heap_bytes`: Heap bytes this factor holds on the Rust side: the factor and the copy of the matrix kept for residuals and refinement.
- `n`: Matrix dimension ``n``.
- `n_perturbed`: Statically perturbed pivots (nonzero only in preconditioner mode).

#### `Auto.cocg(b, tol=1e-08, maxit=400, x0=None, operator=None)`

Conjugate orthogonal conjugate gradient (COCG) with this factor
as the preconditioner: the short-recurrence method for
complex-symmetric (`A = A^T`) and real symmetric operators.

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side.
- `tol` (float, default 1e-8): Relative residual target.
- `maxit` (int, default 400): Iteration budget.
- `x0` (ndarray, optional): Initial guess (warm start).
- `operator` (tuple, optional): A different CSC matrix to iterate on, as in `gmres`.

**Returns**

- `KrylovResult`: `x`, `converged`, `iters`, `final_res`, `stop`.

#### `Auto.cocr(b, tol=1e-08, maxit=400, x0=None, operator=None)`

Conjugate orthogonal conjugate residual (COCR) with this factor
as the preconditioner; the minimal-residual sibling of
`cocg` for complex-symmetric operators.

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side.
- `tol` (float, default 1e-8): Relative residual target.
- `maxit` (int, default 400): Iteration budget.
- `x0` (ndarray, optional): Initial guess (warm start).
- `operator` (tuple, optional): A different CSC matrix to iterate on, as in `gmres`.

**Returns**

- `KrylovResult`: `x`, `converged`, `iters`, `final_res`, `stop`.

#### `Auto.det()`

The determinant of `A`, `phase * exp(log_abs)` of
`log_det`: zero or infinite where it under- or overflows.

#### `Auto.diagnostics()`

The factorization report as a dictionary: sizes and
`factor_bytes`, `decisions` (ordering, scaling, method,
supernode counts), `numeric` (perturbed pivots, 2x2 pivots,
inertia), `solves` (accumulated solve calls, right-hand
sides, refinement steps), `warnings` (settings that were
ignored on this path), the a-priori `estimate` and a
one-line `summary`.

#### `Auto.gmres(b, tol=1e-08, maxit=400, restart=None, x0=None, recycle=None, operator=None)`

Flexible restarted GMRES with this factor as the preconditioner.

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side.
- `tol` (float, default 1e-8): Relative residual target `||b - A x|| <= tol * ||b||`.
- `maxit` (int, default 400): Iteration budget.
- `restart` (int, optional): Arnoldi basis size; by default chosen so the basis stays under 1 GiB (between 20 and 80).
- `x0` (ndarray, optional): Initial guess (warm start).
- `recycle` (Recycle, optional): Deflation subspace carried across calls; see `recycle`.
- `operator` (tuple, optional): `(n, indptr, indices, data)` of a different CSC matrix to iterate on, with this factor as the preconditioner (the Python wrapper `rslab.gmres` builds it from a SciPy matrix). By default the factored matrix is the operator.

**Returns**

- `KrylovResult`: `x`, `converged`, `iters`, `final_res`, `stop`; unpacks as a 5-tuple.

#### `Auto.gmres_block(b, tol=1e-08, maxit=400, restart=None, x0=None, operator=None)`

Block GMRES for an `n x nrhs` right-hand side block with this
factor as the preconditioner.

**Parameters**

- `b` (ndarray, shape (n, nrhs)): Right-hand side block.
- `tol` (float, default 1e-8): Relative residual target per column.
- `maxit` (int, default 400): Iteration budget of every column.
- `restart` (int, optional): Block Arnoldi basis size (see `gmres`).
- `x0` (ndarray, shape (n, nrhs), optional): Initial guess.
- `operator` (tuple, optional): A different CSC matrix to iterate on, as in `gmres`.

**Returns**

- `KrylovResult`: `x` of shape `(n, nrhs)`, `converged`, `iters`, `final_res` (one value per column), `stop`.

#### `Auto.inverse()`

The dense inverse `A^-1` from one block solve against the
identity.

**Returns**

- `ndarray, shape (n, n)`:

#### `Auto.log_det()`

The determinant of `A` in log form.

**Returns**

- `tuple`: `(phase, log_abs)` with `det(A) = phase * exp(log_abs)`: `phase` has unit modulus (`+-1` for a real matrix), and the log form neither under- nor overflows. Raises `RuntimeError` for a factor whose pivots the static floor lifted (`n_perturbed > 0`): it belongs to a perturbed matrix.

#### `Auto.perturbations()`

The pivots the `preconditioner` floor lifted: the factor is
the exact factor of `A + E`, returned as `(rows, cols,
deltas)` with `E[rows[k], cols[k]] = deltas[k]` in the
indices of `A`. Empty for an exact factor.

#### `Auto.recycle(k)`

A `Recycle` workspace holding up to `k` deflation
vectors for a sequence of `gmres` calls.

**Parameters**

- `k` (int): Maximum number of deflation vectors kept.

**Returns**

- `Recycle`: The workspace to pass as `recycle=` to `gmres`.

#### `Auto.refactor(data)`

Factor new values on the same pattern, in place.

**Parameters**

- `data` (scipy.sparse matrix or ndarray): The matrix itself (with the factored pattern) or its CSC value array in the factored pattern's order.

**Raises**

- `ValueError`: If the pattern differs or the value count does not match.
- `RuntimeError`: If the matrix is numerically singular.

#### `Auto.solve(b, refine=0, target=None, measure='normwise', system='matrix')`

Solve `A x = b` for one right-hand side.

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side in the factor's dtype.
- `refine` (int, default 0): Steps of iterative refinement against `system`.
- `target` (float, optional): Stop refining once the backward error is below this value (by default all `refine` steps run).
- `measure` ({'normwise', 'componentwise'}, default 'normwise'): The backward-error measure `target` refers to.
- `system` ({'matrix', 'factored'}, default 'matrix'): The system refinement solves: the original matrix `A`, or `A + E`, the matrix the factor is of, `E` the pivots the `preconditioner` floor lifted (the accurate solve of the perturbed system, for the factor used as an operator; the same as `'matrix'` when `n_perturbed` is 0).

#### `Auto.solve_many(b)`

Solve `A X = B` for an `n x nrhs` block in one batched pass.

**Parameters**

- `b` (ndarray, shape (n, nrhs)): Right-hand side block in the factor's dtype.

**Returns**

- `ndarray, shape (n, nrhs)`: The solutions, one column per right-hand side.

#### `Auto.solve_transpose(b)`

Solve `A^T y = b` on the same factors (plain transpose, not the
conjugate transpose; conjugate the right-hand side and the result for
`A^H`).

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side in the factor's dtype.

**Returns**

- `ndarray, shape (n,)`: The solution `y`.

### class `Ldlt`

A symmetric factor `P^T A P = L D L^T` (Bunch-Kaufman), from
`rslab.ldlt` or `LdltSymbolic.factor`.

Holds the supernodal factor, the permutation, the equilibration and a
copy of the original lower triangle (for refinement and as the default
Krylov operator), so the factorization is paid once and amortized over
many solves.

**Attributes**

- `dtype`: NumPy dtype name of the factor (``'float64'``, ``'float32'``, ``'complex128'`` or ``'complex64'``).
- `factor_dtype`: NumPy dtype name the factor is stored in: :attr:`dtype`, or its lower-precision twin for a mixed-precision factor (``factor_dtype`` setting), which the solves and Krylov methods apply in :attr:`dtype`.
- `factor_nnz`: Stored factor entries (the fill).
- `heap_bytes`: Heap bytes this factor holds on the Rust side: the factor and the copy of the matrix kept for residuals and refinement.
- `inertia`: Inertia ``(n_pos, n_neg, n_zero)``: the eigenvalue sign counts of ``A`` read off ``D`` (Sylvester's law).
- `n`: Matrix dimension ``n``.
- `n_perturbed`: Statically perturbed pivots (nonzero only in preconditioner mode).

#### `Ldlt.cocg(b, tol=1e-08, maxit=400, x0=None, operator=None)`

Conjugate orthogonal conjugate gradient (COCG) with this factor
as the preconditioner: the short-recurrence method for
complex-symmetric (`A = A^T`) and real symmetric operators.

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side.
- `tol` (float, default 1e-8): Relative residual target.
- `maxit` (int, default 400): Iteration budget.
- `x0` (ndarray, optional): Initial guess (warm start).
- `operator` (tuple, optional): A different CSC matrix to iterate on, as in `gmres`.

**Returns**

- `KrylovResult`: `x`, `converged`, `iters`, `final_res`, `stop`.

#### `Ldlt.cocr(b, tol=1e-08, maxit=400, x0=None, operator=None)`

Conjugate orthogonal conjugate residual (COCR) with this factor
as the preconditioner; the minimal-residual sibling of
`cocg` for complex-symmetric operators.

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side.
- `tol` (float, default 1e-8): Relative residual target.
- `maxit` (int, default 400): Iteration budget.
- `x0` (ndarray, optional): Initial guess (warm start).
- `operator` (tuple, optional): A different CSC matrix to iterate on, as in `gmres`.

**Returns**

- `KrylovResult`: `x`, `converged`, `iters`, `final_res`, `stop`.

#### `Ldlt.det()`

The determinant of `A`, `phase * exp(log_abs)` of
`log_det`: zero or infinite where it under- or overflows.

#### `Ldlt.diagnostics()`

The factorization report as a dictionary: sizes and
`factor_bytes`, `decisions` (ordering, scaling, method,
supernode counts), `numeric` (perturbed pivots, 2x2 pivots,
inertia), `solves` (accumulated solve calls, right-hand
sides, refinement steps), `warnings` (settings that were
ignored on this path), the a-priori `estimate` and a
one-line `summary`.

#### `Ldlt.gmres(b, tol=1e-08, maxit=400, restart=None, x0=None, recycle=None, operator=None)`

Flexible restarted GMRES with this factor as the preconditioner.

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side.
- `tol` (float, default 1e-8): Relative residual target `||b - A x|| <= tol * ||b||`.
- `maxit` (int, default 400): Iteration budget.
- `restart` (int, optional): Arnoldi basis size; by default chosen so the basis stays under 1 GiB (between 20 and 80).
- `x0` (ndarray, optional): Initial guess (warm start).
- `recycle` (Recycle, optional): Deflation subspace carried across calls; see `recycle`.
- `operator` (tuple, optional): `(n, indptr, indices, data)` of a different CSC matrix to iterate on, with this factor as the preconditioner (the Python wrapper `rslab.gmres` builds it from a SciPy matrix). By default the factored matrix is the operator.

**Returns**

- `KrylovResult`: `x`, `converged`, `iters`, `final_res`, `stop`; unpacks as a 5-tuple.

#### `Ldlt.gmres_block(b, tol=1e-08, maxit=400, restart=None, x0=None, operator=None)`

Block GMRES for an `n x nrhs` right-hand side block with this
factor as the preconditioner.

**Parameters**

- `b` (ndarray, shape (n, nrhs)): Right-hand side block.
- `tol` (float, default 1e-8): Relative residual target per column.
- `maxit` (int, default 400): Iteration budget of every column.
- `restart` (int, optional): Block Arnoldi basis size (see `gmres`).
- `x0` (ndarray, shape (n, nrhs), optional): Initial guess.
- `operator` (tuple, optional): A different CSC matrix to iterate on, as in `gmres`.

**Returns**

- `KrylovResult`: `x` of shape `(n, nrhs)`, `converged`, `iters`, `final_res` (one value per column), `stop`.

#### `Ldlt.inverse()`

The dense inverse `A^-1` from one block solve against the
identity.

**Returns**

- `ndarray, shape (n, n)`:

#### `Ldlt.log_det()`

The determinant of `A` in log form.

**Returns**

- `tuple`: `(phase, log_abs)` with `det(A) = phase * exp(log_abs)`: `phase` has unit modulus (`+-1` for a real matrix), and the log form neither under- nor overflows. Raises `RuntimeError` for a factor whose pivots the static floor lifted (`n_perturbed > 0`): it belongs to a perturbed matrix.

#### `Ldlt.perturbations()`

The pivots the `preconditioner` floor lifted: the factor is
the exact factor of `A + E`, returned as `(rows, cols,
deltas)` with `E[rows[k], cols[k]] = deltas[k]` in the
indices of `A`. Empty for an exact factor.

#### `Ldlt.recycle(k)`

A `Recycle` workspace holding up to `k` deflation
vectors for a sequence of `gmres` calls.

**Parameters**

- `k` (int): Maximum number of deflation vectors kept.

**Returns**

- `Recycle`: The workspace to pass as `recycle=` to `gmres`.

#### `Ldlt.solve(b, refine=0, target=None, measure='normwise', system='matrix')`

Solve `A x = b` for one right-hand side.

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side in the factor's dtype.
- `refine` (int, default 0): Steps of iterative refinement against `system`.
- `target` (float, optional): Stop refining once the backward error is below this value (by default all `refine` steps run).
- `measure` ({'normwise', 'componentwise'}, default 'normwise'): The backward-error measure `target` refers to.
- `system` ({'matrix', 'factored'}, default 'matrix'): The system refinement solves: the original matrix `A`, or `A + E`, the matrix the factor is of, `E` the pivots the `preconditioner` floor lifted (the accurate solve of the perturbed system, for the factor used as an operator; the same as `'matrix'` when `n_perturbed` is 0).

#### `Ldlt.solve_many(b)`

Solve `A X = B` for an `n x nrhs` block in one batched pass.

**Parameters**

- `b` (ndarray, shape (n, nrhs)): Right-hand side block in the factor's dtype.

**Returns**

- `ndarray, shape (n, nrhs)`: The solutions, one column per right-hand side.

#### `Ldlt.solve_transpose(b)`

Solve `A^T y = b` on the same factors (plain transpose, not the
conjugate transpose; conjugate the right-hand side and the result for
`A^H`).

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side in the factor's dtype.

**Returns**

- `ndarray, shape (n,)`: The solution `y`.

### class `Lu`

A general (unsymmetric) factor `P_r^T A P_c = L U` (supernodal
left-looking LU with threshold pivoting), from
`rslab.lu` or `LuSymbolic.factor`.

**Attributes**

- `dtype`: NumPy dtype name of the factor (``'float64'``, ``'float32'``, ``'complex128'`` or ``'complex64'``).
- `factor_dtype`: NumPy dtype name the factor is stored in: :attr:`dtype`, or its lower-precision twin for a mixed-precision factor (``factor_dtype`` setting), which the solves and Krylov methods apply in :attr:`dtype`.
- `factor_nnz`: Stored factor entries (the fill).
- `heap_bytes`: Heap bytes this factor holds on the Rust side: the factor and the copy of the matrix kept for residuals and refinement.
- `n`: Matrix dimension ``n``.
- `n_perturbed`: Statically perturbed pivots (nonzero only in preconditioner mode).

#### `Lu.cocg(b, tol=1e-08, maxit=400, x0=None, operator=None)`

Conjugate orthogonal conjugate gradient (COCG) with this factor
as the preconditioner: the short-recurrence method for
complex-symmetric (`A = A^T`) and real symmetric operators.

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side.
- `tol` (float, default 1e-8): Relative residual target.
- `maxit` (int, default 400): Iteration budget.
- `x0` (ndarray, optional): Initial guess (warm start).
- `operator` (tuple, optional): A different CSC matrix to iterate on, as in `gmres`.

**Returns**

- `KrylovResult`: `x`, `converged`, `iters`, `final_res`, `stop`.

#### `Lu.cocr(b, tol=1e-08, maxit=400, x0=None, operator=None)`

Conjugate orthogonal conjugate residual (COCR) with this factor
as the preconditioner; the minimal-residual sibling of
`cocg` for complex-symmetric operators.

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side.
- `tol` (float, default 1e-8): Relative residual target.
- `maxit` (int, default 400): Iteration budget.
- `x0` (ndarray, optional): Initial guess (warm start).
- `operator` (tuple, optional): A different CSC matrix to iterate on, as in `gmres`.

**Returns**

- `KrylovResult`: `x`, `converged`, `iters`, `final_res`, `stop`.

#### `Lu.det()`

The determinant of `A`, `phase * exp(log_abs)` of
`log_det`: zero or infinite where it under- or overflows.

#### `Lu.diagnostics()`

The factorization report as a dictionary: sizes and
`factor_bytes`, `decisions` (ordering, scaling, method,
supernode counts), `numeric` (perturbed pivots, 2x2 pivots,
inertia), `solves` (accumulated solve calls, right-hand
sides, refinement steps), `warnings` (settings that were
ignored on this path), the a-priori `estimate` and a
one-line `summary`.

#### `Lu.gmres(b, tol=1e-08, maxit=400, restart=None, x0=None, recycle=None, operator=None)`

Flexible restarted GMRES with this factor as the preconditioner.

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side.
- `tol` (float, default 1e-8): Relative residual target `||b - A x|| <= tol * ||b||`.
- `maxit` (int, default 400): Iteration budget.
- `restart` (int, optional): Arnoldi basis size; by default chosen so the basis stays under 1 GiB (between 20 and 80).
- `x0` (ndarray, optional): Initial guess (warm start).
- `recycle` (Recycle, optional): Deflation subspace carried across calls; see `recycle`.
- `operator` (tuple, optional): `(n, indptr, indices, data)` of a different CSC matrix to iterate on, with this factor as the preconditioner (the Python wrapper `rslab.gmres` builds it from a SciPy matrix). By default the factored matrix is the operator.

**Returns**

- `KrylovResult`: `x`, `converged`, `iters`, `final_res`, `stop`; unpacks as a 5-tuple.

#### `Lu.gmres_block(b, tol=1e-08, maxit=400, restart=None, x0=None, operator=None)`

Block GMRES for an `n x nrhs` right-hand side block with this
factor as the preconditioner.

**Parameters**

- `b` (ndarray, shape (n, nrhs)): Right-hand side block.
- `tol` (float, default 1e-8): Relative residual target per column.
- `maxit` (int, default 400): Iteration budget of every column.
- `restart` (int, optional): Block Arnoldi basis size (see `gmres`).
- `x0` (ndarray, shape (n, nrhs), optional): Initial guess.
- `operator` (tuple, optional): A different CSC matrix to iterate on, as in `gmres`.

**Returns**

- `KrylovResult`: `x` of shape `(n, nrhs)`, `converged`, `iters`, `final_res` (one value per column), `stop`.

#### `Lu.inverse()`

The dense inverse `A^-1` from one block solve against the
identity.

**Returns**

- `ndarray, shape (n, n)`:

#### `Lu.log_det()`

The determinant of `A` in log form.

**Returns**

- `tuple`: `(phase, log_abs)` with `det(A) = phase * exp(log_abs)`: `phase` has unit modulus (`+-1` for a real matrix), and the log form neither under- nor overflows. Raises `RuntimeError` for a factor whose pivots the static floor lifted (`n_perturbed > 0`): it belongs to a perturbed matrix.

#### `Lu.perturbations()`

The pivots the `preconditioner` floor lifted: the factor is
the exact factor of `A + E`, returned as `(rows, cols,
deltas)` with `E[rows[k], cols[k]] = deltas[k]` in the
indices of `A`. Empty for an exact factor.

#### `Lu.recycle(k)`

A `Recycle` workspace holding up to `k` deflation
vectors for a sequence of `gmres` calls.

**Parameters**

- `k` (int): Maximum number of deflation vectors kept.

**Returns**

- `Recycle`: The workspace to pass as `recycle=` to `gmres`.

#### `Lu.solve(b, refine=0, target=None, measure='normwise', system='matrix')`

Solve `A x = b` for one right-hand side.

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side in the factor's dtype.
- `refine` (int, default 0): Steps of iterative refinement against `system`.
- `target` (float, optional): Stop refining once the backward error is below this value (by default all `refine` steps run).
- `measure` ({'normwise', 'componentwise'}, default 'normwise'): The backward-error measure `target` refers to.
- `system` ({'matrix', 'factored'}, default 'matrix'): The system refinement solves: the original matrix `A`, or `A + E`, the matrix the factor is of, `E` the pivots the `preconditioner` floor lifted (the accurate solve of the perturbed system, for the factor used as an operator; the same as `'matrix'` when `n_perturbed` is 0).

#### `Lu.solve_many(b)`

Solve `A X = B` for an `n x nrhs` block in one batched pass.

**Parameters**

- `b` (ndarray, shape (n, nrhs)): Right-hand side block in the factor's dtype.

**Returns**

- `ndarray, shape (n, nrhs)`: The solutions, one column per right-hand side.

#### `Lu.solve_transpose(b)`

Solve `A^T y = b` on the same factors (plain transpose, not the
conjugate transpose; conjugate the right-hand side and the result for
`A^H`).

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side in the factor's dtype.

**Returns**

- `ndarray, shape (n,)`: The solution `y`.

### class `Klu`

A KLU-path factor (block triangular form plus per-block Gilbert-Peierls
LU) for circuit-shaped matrices, from `rslab.klu` or
`KluSymbolic.factor`. Supports the numeric-only `refactor`
for fixed-pattern sweeps and `solve_transpose`, and exposes the
factors `L`, `U`, `F` with the permutations
`perm_r`, `perm_c` (as SciPy's `SuperLU`).

**Attributes**

- `F`: The entries ``F`` above the diagonal blocks as a SciPy ``csc_matrix``; see :attr:`L`.
- `L`: The unit lower factor ``L`` as a SciPy ``csc_matrix``. With the row scaling ``R = diag(row_scale)`` and the permutations ``perm_r`` and ``perm_c``, ``(R A)[perm_r][:, perm_c] = L @ U + F``; ``L`` and ``U`` are block diagonal over the blocks ``block_ptr`` of the block triangular form, ``F`` holds the entries above them.
- `U`: The upper factor ``U`` (pivots on the diagonal) as a SciPy ``csc_matrix``; see :attr:`L`.
- `block_ptr`: Boundaries of the diagonal blocks: block ``b`` holds the rows and columns ``block_ptr[b]:block_ptr[b + 1]`` of the factored matrix.
- `dtype`: NumPy dtype name of the factor (``'float64'``, ``'float32'``, ``'complex128'`` or ``'complex64'``).
- `factor_dtype`: NumPy dtype name the factor is stored in: :attr:`dtype`, or its lower-precision twin for a mixed-precision factor (``factor_dtype`` setting), which the solves and Krylov methods apply in :attr:`dtype`.
- `factor_nnz`: Stored factor entries (the fill).
- `heap_bytes`: Heap bytes this factor holds on the Rust side: the factor and the copy of the matrix kept for residuals and refinement.
- `n`: Matrix dimension ``n``.
- `n_blocks`: Number of diagonal blocks of the block triangular form.
- `n_perturbed`: Statically perturbed pivots (nonzero only in preconditioner mode).
- `perm_c`: Column permutation: column ``k`` of the factored matrix is column ``perm_c[k]`` of ``A``; see :attr:`L`.
- `perm_r`: Row permutation: row ``k`` of the factored matrix is row ``perm_r[k]`` of ``A``; see :attr:`L`.
- `row_scale`: Row scaling: row ``i`` of ``A`` is multiplied by ``row_scale[i]`` before the factorization (all ones without scaling); see :attr:`L`.

#### `Klu.cocg(b, tol=1e-08, maxit=400, x0=None, operator=None)`

Conjugate orthogonal conjugate gradient (COCG) with this factor
as the preconditioner: the short-recurrence method for
complex-symmetric (`A = A^T`) and real symmetric operators.

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side.
- `tol` (float, default 1e-8): Relative residual target.
- `maxit` (int, default 400): Iteration budget.
- `x0` (ndarray, optional): Initial guess (warm start).
- `operator` (tuple, optional): A different CSC matrix to iterate on, as in `gmres`.

**Returns**

- `KrylovResult`: `x`, `converged`, `iters`, `final_res`, `stop`.

#### `Klu.cocr(b, tol=1e-08, maxit=400, x0=None, operator=None)`

Conjugate orthogonal conjugate residual (COCR) with this factor
as the preconditioner; the minimal-residual sibling of
`cocg` for complex-symmetric operators.

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side.
- `tol` (float, default 1e-8): Relative residual target.
- `maxit` (int, default 400): Iteration budget.
- `x0` (ndarray, optional): Initial guess (warm start).
- `operator` (tuple, optional): A different CSC matrix to iterate on, as in `gmres`.

**Returns**

- `KrylovResult`: `x`, `converged`, `iters`, `final_res`, `stop`.

#### `Klu.det()`

The determinant of `A`, `phase * exp(log_abs)` of
`log_det`: zero or infinite where it under- or overflows.

#### `Klu.diagnostics()`

The factorization report as a dictionary: sizes and
`factor_bytes`, `decisions` (ordering, scaling, method,
supernode counts), `numeric` (perturbed pivots, 2x2 pivots,
inertia), `solves` (accumulated solve calls, right-hand
sides, refinement steps), `warnings` (settings that were
ignored on this path), the a-priori `estimate` and a
one-line `summary`.

#### `Klu.gmres(b, tol=1e-08, maxit=400, restart=None, x0=None, recycle=None, operator=None)`

Flexible restarted GMRES with this factor as the preconditioner.

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side.
- `tol` (float, default 1e-8): Relative residual target `||b - A x|| <= tol * ||b||`.
- `maxit` (int, default 400): Iteration budget.
- `restart` (int, optional): Arnoldi basis size; by default chosen so the basis stays under 1 GiB (between 20 and 80).
- `x0` (ndarray, optional): Initial guess (warm start).
- `recycle` (Recycle, optional): Deflation subspace carried across calls; see `recycle`.
- `operator` (tuple, optional): `(n, indptr, indices, data)` of a different CSC matrix to iterate on, with this factor as the preconditioner (the Python wrapper `rslab.gmres` builds it from a SciPy matrix). By default the factored matrix is the operator.

**Returns**

- `KrylovResult`: `x`, `converged`, `iters`, `final_res`, `stop`; unpacks as a 5-tuple.

#### `Klu.gmres_block(b, tol=1e-08, maxit=400, restart=None, x0=None, operator=None)`

Block GMRES for an `n x nrhs` right-hand side block with this
factor as the preconditioner.

**Parameters**

- `b` (ndarray, shape (n, nrhs)): Right-hand side block.
- `tol` (float, default 1e-8): Relative residual target per column.
- `maxit` (int, default 400): Iteration budget of every column.
- `restart` (int, optional): Block Arnoldi basis size (see `gmres`).
- `x0` (ndarray, shape (n, nrhs), optional): Initial guess.
- `operator` (tuple, optional): A different CSC matrix to iterate on, as in `gmres`.

**Returns**

- `KrylovResult`: `x` of shape `(n, nrhs)`, `converged`, `iters`, `final_res` (one value per column), `stop`.

#### `Klu.inverse()`

The dense inverse `A^-1` from one block solve against the
identity.

**Returns**

- `ndarray, shape (n, n)`:

#### `Klu.log_det()`

The determinant of `A` in log form.

**Returns**

- `tuple`: `(phase, log_abs)` with `det(A) = phase * exp(log_abs)`: `phase` has unit modulus (`+-1` for a real matrix), and the log form neither under- nor overflows. Raises `RuntimeError` for a factor whose pivots the static floor lifted (`n_perturbed > 0`): it belongs to a perturbed matrix.

#### `Klu.perturbations()`

The pivots the `preconditioner` floor lifted: the factor is
the exact factor of `A + E`, returned as `(rows, cols,
deltas)` with `E[rows[k], cols[k]] = deltas[k]` in the
indices of `A`. Empty for an exact factor.

#### `Klu.recycle(k)`

A `Recycle` workspace holding up to `k` deflation
vectors for a sequence of `gmres` calls.

**Parameters**

- `k` (int): Maximum number of deflation vectors kept.

**Returns**

- `Recycle`: The workspace to pass as `recycle=` to `gmres`.

#### `Klu.refactor(data)`

Numeric-only refactorization with new values on the **same** pattern:
no symbolic work, no pivot search. `data` is either the matrix
itself (any SciPy sparse matrix with the factored pattern; it is
sorted and summed like at analysis time, and the pattern is checked)
or its CSC value array in the factor's dtype, in the order of the
matrix that was factored.
The handle is invalid until a successful `refactor` or a fresh
factor if this raises.

**Parameters**

- `data` (scipy.sparse matrix or ndarray): The matrix with the factored pattern, or its CSC value array.

**Raises**

- `ValueError`: If the pattern differs or the value count does not match.
- `RuntimeError`: If a pivot is numerically zero.

#### `Klu.solve(b, refine=0, target=None, measure='normwise', system='matrix')`

Solve `A x = b` for one right-hand side.

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side in the factor's dtype.
- `refine` (int, default 0): Steps of iterative refinement against `system`.
- `target` (float, optional): Stop refining once the backward error is below this value (by default all `refine` steps run).
- `measure` ({'normwise', 'componentwise'}, default 'normwise'): The backward-error measure `target` refers to.
- `system` ({'matrix', 'factored'}, default 'matrix'): The system refinement solves: the original matrix `A`, or `A + E`, the matrix the factor is of, `E` the pivots the `preconditioner` floor lifted (the accurate solve of the perturbed system, for the factor used as an operator; the same as `'matrix'` when `n_perturbed` is 0).

#### `Klu.solve_many(b)`

Solve `A X = B` for an `n x nrhs` block in one batched pass.

**Parameters**

- `b` (ndarray, shape (n, nrhs)): Right-hand side block in the factor's dtype.

**Returns**

- `ndarray, shape (n, nrhs)`: The solutions, one column per right-hand side.

#### `Klu.solve_transpose(b)`

Solve `A^T y = b` on the same factors (plain transpose, not the
conjugate transpose; conjugate the right-hand side and the result for
`A^H`).

**Parameters**

- `b` (ndarray, shape (n,)): Right-hand side in the factor's dtype.

**Returns**

- `ndarray, shape (n,)`: The solution `y`.

## Symbolic analysis

### `analyze(A, path: 'str' = 'auto', *, settings=None, **kwargs)`

Symbolic analysis of the pattern of `A`: analyze once, factor many.

The analysis (ordering, elimination tree, supernodes; for KLU the block
triangular form) depends only on the sparsity pattern, so a sequence of
matrices with the same pattern (frequency sweeps, Newton iterations,
parameter studies) pays it once and factors each value set through
`symbolic.factor(data)`.

**Parameters**

- `A` (scipy.sparse matrix or array-like): The `n x n` matrix whose pattern (and, for the LU and KLU row matching, values) is analyzed.
- `path` ({'auto', 'ldlt', 'lu', 'klu'}, default 'auto'): The factorization path: `'ldlt'` for symmetric matrices (the lower triangle is analyzed), `'lu'` for general ones, `'klu'` for circuit-shaped ones. `'auto'` is the automatic path (see `auto`): the analysis routes the pattern by its predicted work, and each factorization takes `L D L^T` or `L U` by its values.
- `settings` (Settings, optional): The settings of the analysis (`ordering`, `nd_ensemble`, `klu_contest`, `matching`). Numeric settings given here become the defaults of `factor`.
- `**kwargs`: The same keywords, overriding `settings`.

**Returns**

- `AutoSymbolic or LdltSymbolic or LuSymbolic or KluSymbolic`: The analysis handle: memory estimates and `factor(data)`.

**Example**

```python
sym = rslab.analyze(A, path="lu", ordering="amd")
print(sym.factor_nnz, sym.estimate_memory()["factor_mb"])
for omega in frequencies:
    f = sym.factor((K + 1j * omega * C).data)    # same pattern
    x = f.solve(b)
```
**Note**

`factor(data)` takes the CSC value array in the analyzed pattern's
order, i.e. of a matrix prepared the same way (sorted indices, summed
duplicates). Build the sweep matrices from one pattern to guarantee it.

### class `AutoSymbolic`

A pattern analyzed for the automatic path, from `rslab.analyze`
with `path='auto'`: KLU's analysis predicts the work, and a pattern of
dense work is analyzed for the supernodal paths. Factor any value set on
the same pattern with `factor`; every factor shares the analysis.

**Attributes**

- `heap_bytes`: Heap bytes this analysis holds on the Rust side, the stored pattern included.
- `n`: Matrix dimension ``n``.
- `route`: The path family the pattern's work selected: ``'klu'`` or ``'supernodal'`` (whose factors are ``'ldlt'`` or ``'lu'`` by the values).

#### `AutoSymbolic.factor(data)`

Numeric factorization of `data` on the analyzed pattern.

**Parameters**

- `data` (scipy.sparse matrix or ndarray): The matrix itself (with the analyzed pattern) or its CSC value array in the order of the analysis.

**Returns**

- `Auto`: The factor, sharing this analysis.

**Raises**

- `ValueError`: If the pattern or the value count differs from the analysis.
- `RuntimeError`: If the matrix is numerically singular.

#### `AutoSymbolic.memory_plan(dtype='float64', nrhs=1, settings=None, **kwargs)`

The heap a factorization needs, predicted from the analysis (see
`LuSymbolic.memory_plan`). On the supernodal paths a factor
keeps the `L D L^T` and the `L U` side by side once value sets of
both kinds came, and the plan counts both.

**Parameters**

- `dtype` (str, default 'float64'): The value type the factor will use.
- `nrhs` (int, default 1): Right-hand sides per solve.
- `settings` (Settings, optional): The settings the factorization will run with; the analysis settings by default.
- `**kwargs`: Any settings keyword, overriding `settings`.

### class `LdltSymbolic`

Analysis of a symmetric pattern (ordering, elimination tree, supernodes),
from `rslab.analyze` with `path='ldlt'`. Factor any value set on
the same pattern with `factor`; the analysis is paid once.

**Attributes**

- `factor_nnz`: Predicted factor entries (the fill of ``L``).
- `front_dims`: ``(columns, rows)`` of every front.
- `heap_bytes`: Heap bytes this analysis holds on the Rust side, the stored pattern included.
- `level_widths`: Supernodes per tree level, root level first.
- `n`: Matrix dimension ``n``.
- `n_levels`: Levels of the supernodal elimination tree.
- `settings`: The settings of the analysis; the defaults for :meth:`factor`.

#### `LdltSymbolic.estimate_memory(dtype='float64')`

A-priori memory and work estimate for a factor in the given dtype.

**Parameters**

- `dtype` (str, default 'float64'): The value type the factor will use (`'float64'`, `'complex128'`, `'float32'`, `'complex64'`).

**Returns**

- `dict`: `factor_bytes` / `factor_mb`, `transient_peak_bytes` / `transient_peak_mb` (the peak during the factorization), `factor_flops`, `critical_path_flops`.

#### `LdltSymbolic.factor(data, settings=None, **kwargs)`

Numeric factorization of `data` (the CSC value array of the lower
triangle, in the analyzed pattern's order, in any supported dtype).
Numeric settings (`preconditioner`,
`pivot_threshold`, `scaling` ...) may be overridden per call.
Numeric factorization of new values on the analyzed pattern.

**Parameters**

- `data` (scipy.sparse matrix or ndarray): The matrix itself (any SciPy sparse matrix with the analyzed pattern: its lower triangle is taken, sorted and summed like at analysis time, and the pattern is checked entry by entry), or the CSC value array of that lower triangle in the order of the analysis.
- `settings` (Settings, optional): Numeric settings for this factorization; the analysis settings by default.
- `**kwargs`: Any settings keyword, overriding `settings`.

**Returns**

- `factor handle`: The numeric factor with the solve methods and diagnostics.

**Raises**

- `ValueError`: If the pattern or the value count differs from the analysis.
- `RuntimeError`: If a pivot is numerically zero in exact mode.

#### `LdltSymbolic.memory_plan(dtype='float64', nrhs=1, settings=None, **kwargs)`

The heap a factorization needs, predicted from the analysis before
any numeric work: for a preflight check against the memory available
and for scheduling factorizations side by side.

**Parameters**

- `dtype` (str, default 'float64'): The value type the factor will use.
- `nrhs` (int, default 1): Right-hand sides per solve.
- `settings` (Settings, optional): The settings `factor` will run with; the analysis settings by default.
- `**kwargs`: Any settings keyword, overriding `settings`.

**Returns**

- `dict`: `peak_bytes`, the heap peak from here through a factorization and a solve (the number to compare against the memory available), `resident_bytes`, what stays held while the factor is kept, and their parts: `analysis_bytes`, `analysis_growth_bytes`, `factor_bytes`, `factor_peak_bytes` (above what was live when the factorization began), `solve_bytes` and `kept_bytes` (what the worker threads, and a refactorized factor's scratch, keep for the next factorization), with `threads` (those of `rslab.set_threads`, which the kernels' scratch grows with) and `nrhs`. The copies this binding keeps (the pattern, the matrix in the factor, a solve's right-hand sides) are included; NumPy's own arrays are not.

### class `LuSymbolic`

Analysis of a general pattern for the supernodal LU path, from
`rslab.analyze` with `path='lu'`. Factor any value set on the
same pattern with `factor`.

**Attributes**

- `factor_nnz`: Predicted factor entries, ``nnz(L) + nnz(U)``.
- `front_dims`: ``(columns, rows)`` of every front.
- `heap_bytes`: Heap bytes this analysis holds on the Rust side, the stored pattern included.
- `level_widths`: Supernodes per tree level, root level first.
- `n`: Matrix dimension ``n``.
- `n_levels`: Levels of the supernodal elimination tree.
- `settings`: The settings the analysis adopted; the defaults for :meth:`factor`.

#### `LuSymbolic.estimate_memory(dtype='float64')`

A-priori memory and work estimate for a factor in the given dtype.

**Parameters**

- `dtype` (str, default 'float64'): The value type the factor will use (`'float64'`, `'complex128'`, `'float32'`, `'complex64'`).

**Returns**

- `dict`: `factor_bytes` / `factor_mb`, `transient_peak_bytes` / `transient_peak_mb` (the peak during the factorization), `factor_flops`, `critical_path_flops`.

#### `LuSymbolic.factor(data, settings=None, **kwargs)`

Numeric factorization of `data` (the full CSC value array in the
analyzed pattern's order). Numeric settings may be overridden per call.
Numeric factorization of new values on the analyzed pattern.

**Parameters**

- `data` (scipy.sparse matrix or ndarray): The matrix itself (any SciPy sparse matrix with the analyzed pattern: its matrix is taken, sorted and summed like at analysis time, and the pattern is checked entry by entry), or the CSC value array of that matrix in the order of the analysis.
- `settings` (Settings, optional): Numeric settings for this factorization; the analysis settings by default.
- `**kwargs`: Any settings keyword, overriding `settings`.

**Returns**

- `factor handle`: The numeric factor with the solve methods and diagnostics.

**Raises**

- `ValueError`: If the pattern or the value count differs from the analysis.
- `RuntimeError`: If a pivot is numerically zero in exact mode.

#### `LuSymbolic.memory_plan(dtype='float64', nrhs=1, settings=None, **kwargs)`

The heap a factorization needs, predicted from the analysis before
any numeric work: for a preflight check against the memory available
and for scheduling factorizations side by side.

**Parameters**

- `dtype` (str, default 'float64'): The value type the factor will use.
- `nrhs` (int, default 1): Right-hand sides per solve.
- `settings` (Settings, optional): The settings `factor` will run with; the analysis settings by default.
- `**kwargs`: Any settings keyword, overriding `settings`.

**Returns**

- `dict`: `peak_bytes`, the heap peak from here through a factorization and a solve (the number to compare against the memory available), `resident_bytes`, what stays held while the factor is kept, and their parts: `analysis_bytes`, `analysis_growth_bytes`, `factor_bytes`, `factor_peak_bytes` (above what was live when the factorization began), `solve_bytes` and `kept_bytes` (what the worker threads, and a refactorized factor's scratch, keep for the next factorization), with `threads` (those of `rslab.set_threads`, which the kernels' scratch grows with) and `nrhs`. The copies this binding keeps (the pattern, the matrix in the factor, a solve's right-hand sides) are included; NumPy's own arrays are not.

### class `KluSymbolic`

Analysis of a general pattern for the KLU path (block triangular form,
per-block AMD), from `rslab.analyze` with `path='klu'`. Factor any
value set on the same pattern with `factor`.

**Attributes**

- `block_ptr`: Block boundaries in the permuted order (``n_blocks + 1`` entries).
- `factor_nnz`: Predicted factor entries.
- `heap_bytes`: Heap bytes this analysis holds on the Rust side, the stored pattern included.
- `max_block_size`: Dimension of the largest diagonal block.
- `n`: Matrix dimension ``n``.
- `n_blocks`: Number of diagonal blocks of the block triangular form.
- `settings`: The settings the analysis adopted; the defaults for :meth:`factor`.

#### `KluSymbolic.estimate_memory(dtype='float64')`

A-priori memory and work estimate for a factor in the given dtype.

**Parameters**

- `dtype` (str, default 'float64'): The value type the factor will use (`'float64'`, `'complex128'`, `'float32'`, `'complex64'`).

**Returns**

- `dict`: `factor_bytes` / `factor_mb`, `transient_peak_bytes` / `transient_peak_mb` (the peak during the factorization), `factor_flops`, `critical_path_flops`.

#### `KluSymbolic.factor(data, settings=None, **kwargs)`

Numeric factorization of `data` (the full CSC value array in the
analyzed pattern's order). KLU settings may be overridden per call.
Numeric factorization of new values on the analyzed pattern.

**Parameters**

- `data` (scipy.sparse matrix or ndarray): The matrix itself (any SciPy sparse matrix with the analyzed pattern: its matrix is taken, sorted and summed like at analysis time, and the pattern is checked entry by entry), or the CSC value array of that matrix in the order of the analysis.
- `settings` (Settings, optional): Numeric settings for this factorization; the analysis settings by default.
- `**kwargs`: Any settings keyword, overriding `settings`.

**Returns**

- `factor handle`: The numeric factor with the solve methods and diagnostics.

**Raises**

- `ValueError`: If the pattern or the value count differs from the analysis.
- `RuntimeError`: If a pivot is numerically zero in exact mode.

#### `KluSymbolic.memory_plan(dtype='float64', nrhs=1, settings=None, **kwargs)`

The heap a factorization needs, predicted from the analysis before
any numeric work: for a preflight check against the memory available
and for scheduling factorizations side by side.

**Parameters**

- `dtype` (str, default 'float64'): The value type the factor will use.
- `nrhs` (int, default 1): Right-hand sides per solve.
- `settings` (Settings, optional): The settings `factor` will run with (`parallel` decides the block buffers); the analysis settings by default.
- `**kwargs`: Any settings keyword, overriding `settings`.

**Returns**

- `dict`: `peak_bytes`, the heap peak from here through a factorization and a solve (the number to compare against the memory available), `resident_bytes`, what stays held while the factor is kept, and their parts: `analysis_bytes`, `analysis_growth_bytes`, `factor_bytes`, `factor_peak_bytes` (above what was live when the factorization began), `solve_bytes` and `kept_bytes` (what the worker threads, and a refactorized factor's scratch, keep for the next factorization), with `threads` (those of `rslab.set_threads`, which the kernels' scratch grows with) and `nrhs`. The copies this binding keeps (the pattern, the matrix in the factor, a solve's right-hand sides) are included; NumPy's own arrays are not.

## Configuration

### class `Settings`

Settings of the KLU, LU and LDL^T paths and of the automatic route
between them.

Wraps the core's `Settings`. Construct it from keyword arguments
(`rslab.Settings(ordering="metis", pivot_threshold=0.5)`) and pass it as
`settings=` to the factor and analysis functions, or give the same
keywords to those functions directly. Unknown keywords raise
`TypeError`; invalid values `ValueError`. An option a path does not
read is reported in `diagnostics()['warnings']`. `to_dict` lists
the values.

**Parameters**

- `ordering` ({'auto', 'amd', 'amf', 'metis', 'rcm'}, optional): Fill-reducing ordering of the supernodal paths. `'auto'` (default) races the orderings on the exact size of their factors: minimum degree, minimum fill and the band reducer always, nested dissection on large systems (with a seed ensemble under `nd_ensemble`). An explicit value analyzes with exactly that ordering, `'metis'` being one nested-dissection run. KLU orders each block of its block triangular form by minimum degree (see `klu_contest`). The ordering used is reported in `diagnostics()['decisions']`.
- `nd_ensemble` (bool, default False): Keep the best of several nested-dissection seeds on heavy factorizations: up to a few percent less fill for more dissections in the analysis. Pays over long sweeps that refactor one analysis.
- `klu_contest` (bool, default False): On the KLU path, order every block with minimum fill as well and keep per block the order that the first factorization shows the refactorization to read with fewer memory accesses: a faster refactorization and solve where minimum fill wins, for a second ordering in the analysis and a second factorization of these blocks in the first factorization. Pays over long sweeps that refactor one analysis.
- `pivot_threshold` (float, optional): Threshold partial pivoting of KLU and of the LU path in `[0, 1]`: the diagonal stays the pivot unless it is below `pivot_threshold` times the largest entry of its column (`1.0` is full partial pivoting). `None` (default) takes the path's own, `1e-3` on KLU and `0.1` on LU. The LDL^T path pivots by Bunch-Kaufman.
- `delayed_pivots` (bool, default False): Delayed pivoting of the LU path: a column none of whose fully-summed rows passes the threshold over the whole column moves to the parent front, and the analysis matches rows on every column (MC64). Where the delays would grow the factor past their allowance, the factor is computed without them and a warning says so. `diagnostics()["numeric"]["delayed"]` and `["forced"]` count the delayed pivots and those that failed the threshold and stayed.
- `scaling` ({'one_pass', 'inf_norm', 'mc64', 'row_max', 'identity'} or array, optional): Equilibration before the factorization. `None` (default) takes the path's own, `'row_max'` on KLU and `'one_pass'` on LU and LDL^T. KLU divides every row by its largest entry (`'row_max'`) or does not scale (`'identity'`). LU scales two-sided, `diag(r) A diag(c)`, in one step (`'one_pass'`), iterated until every row and column maximum is one (`'inf_norm'`) or not at all (`'identity'`), and under its row matching by the matching's own scaling. LDL^T scales symmetrically, `diag(s) A diag(s)`, by a named strategy other than `'row_max'` or by a float array `s` of length `n`.
- `matching` (bool, default True): Maximum-product row matching (MC64): on KLU the transversal of the block triangular form, on LU the row permutation where a diagonal entry is negligible.
- `symmetry_tol` (float, default 0): The tolerance of the value-symmetry test with which the automatic route takes LDL^T: `|a_ij - a_ji| <= symmetry_tol * max|a|`.
- `preconditioner` (float, optional): Static-pivot floor of the supernodal paths: a pivot with magnitude below it is lifted to it, so the factorization never fails and produces the factor of a nearby `A + E`. Recover accuracy with `solve(b, refine=k)`, or solve `A + E` itself to working accuracy with `solve(b, refine=k, system='factored')`. The floor applies to the equilibrated matrix (entries of order one): `1e-8` (about `sqrt(eps)`) lifts only pivots that vanish to working precision; a larger floor also lifts genuine small pivots (those of the charge block of a saddle system lie at 1e-8 to 1e-6). `diagnostics()["numeric"]["min_pivot"]` shows the smallest one.
- `force_accept` (bool, default False): In exact mode, accept tiny pivots instead of raising on rank deficiency. Ignored when `preconditioner` is set.
- `factor_dtype` (str or dtype, optional): Store the factor in the lower-precision twin of the matrix's dtype (`'float32'` for float64, `'complex64'` for complex128): half the factor memory, single-precision kernels. The handle keeps the matrix in its own precision, so `solve(b, refine=k)` and the Krylov methods reach its accuracy. LDL^T and LU paths; `None` factors in the matrix's dtype.
- `interrupt` (Interrupt, optional): A cancellation flag polled by the numeric phase.

#### `Settings.to_dict()`

The settings as a plain dictionary, one key per keyword argument.

### class `Interrupt`

A caller-owned cancellation flag for a running factorization.

Pass it as `interrupt=` to `Settings` (or
as a keyword to the factor functions). The numeric phase polls the flag at
supernode and panel boundaries and stops with `RuntimeError("interrupted")`
once `cancel` was called, typically from another thread while the
factorization runs with the GIL released. `reset` re-arms the flag.

**Example**

```python
stop = rslab.Interrupt()
threading.Timer(2.0, stop.cancel).start()      # give up after 2 s
f = rslab.lu(A, interrupt=stop)
```

**Attributes**

- `is_set`: ``True`` once :meth:`cancel` was called and not yet :meth:`reset`.

#### `Interrupt.cancel()`

Request cancellation of the factorization(s) carrying this flag.

#### `Interrupt.reset()`

Clear the flag so later factorizations run to completion again.

## Krylov solvers

### `gmres(A, b, M=None, *, tol: 'float' = 1e-08, maxit: 'int' = 400, restart: 'int | None' = None, x0=None, recycle: 'Recycle | None' = None) -> 'KrylovResult'`

Flexible restarted GMRES on `A x = b`, optionally preconditioned.

**Parameters**

- `A` (scipy.sparse matrix or array-like): The operator (any square matrix; converted to CSC).
- `b` (ndarray, shape (n,)): Right-hand side; cast to the operator's (or preconditioner's) dtype.
- `M` (Ldlt or Lu or Klu, optional): A factor handle used as the preconditioner, e.g. a static-pivoted or low-precision factor of `A` or a factor of a nearby matrix. `None` runs unpreconditioned.
- `tol` (float, default 1e-8): Relative residual target `||b - A x|| <= tol * ||b||`.
- `maxit` (int, default 400): Iteration budget.
- `restart` (int, optional): Arnoldi basis size; by default chosen so the basis stays under 1 GiB (between 20 and 80).
- `x0` (ndarray, optional): Initial guess (warm start).
- `recycle` (Recycle, optional): Deflation subspace carried across calls (needs `M`; create it with `M.recycle(k)`).

**Returns**

- `KrylovResult`: `x`, `converged`, `iters`, `final_res`, `stop`; unpacks as a 5-tuple.

**Example**

```python
M = rslab.lu(A, preconditioner=1e-8)              # static-pivoted factor
x, ok, iters, res, stop = rslab.gmres(A, b, M, tol=1e-10)
r = rslab.gmres(A2, b, M)                         # M reused on a nearby A2
```

### `gmres_block(A, B, M=None, *, tol: 'float' = 1e-08, maxit: 'int' = 400, restart: 'int | None' = None, x0=None) -> 'KrylovResult'`

Block GMRES on `A X = B` for an `n x nrhs` block, optionally preconditioned.

**Parameters**

- `A` (scipy.sparse matrix): The `n x n` operator.
- `B` (ndarray, shape (n, nrhs)): Right-hand side block.
- `M` (factor handle, optional): A factor used as the preconditioner.
- `tol` (float, default 1e-8): Relative residual target per column.
- `maxit` (int, default 400): Iteration budget of every column.
- `restart` (int, optional): Block Arnoldi basis size (see `gmres`).
- `x0` (ndarray, shape (n, nrhs), optional): Initial guess.

**Returns**

- `KrylovResult`: `x` of shape `(n, nrhs)`, `converged`, `iters`, `final_res` (one residual per column), `stop`.

### `cocg(A, b, M=None, *, tol: 'float' = 1e-08, maxit: 'int' = 400, x0=None) -> 'KrylovResult'`

Conjugate orthogonal conjugate gradient (COCG) on `A x = b`.

The short-recurrence Krylov method for **complex-symmetric**
(`A = A^T`) and real symmetric operators: constant
memory, one matrix-vector product per iteration, no restart.

**Parameters**

- `A` (scipy.sparse matrix): The `n x n` operator.
- `b` (ndarray, shape (n,)): Right-hand side.
- `M` (factor handle, optional): A factor (`ldlt`, `lu`, `klu`, typically with static pivoting, in low precision or of a nearby matrix) used as the preconditioner.
- `tol` (float, default 1e-8): Relative residual target `||b - A x|| <= tol * ||b||`.
- `maxit` (int, default 400): Iteration budget.
- `x0` (ndarray, optional): Initial guess (warm start), e.g. the solution at the neighbouring point of a sweep.

**Returns**

- `KrylovResult`: `x`, `converged`, `iters`, `final_res`, `stop`.

### `cocr(A, b, M=None, *, tol: 'float' = 1e-08, maxit: 'int' = 400, x0=None) -> 'KrylovResult'`

Conjugate orthogonal conjugate residual (COCR) on `A x = b`.

The minimal-residual sibling of `cocg` for complex-symmetric
operators (smoother residual history).

**Parameters**

- `A` (scipy.sparse matrix): The `n x n` operator.
- `b` (ndarray, shape (n,)): Right-hand side.
- `M` (factor handle, optional): A factor used as the preconditioner.
- `tol` (float, default 1e-8): Relative residual target.
- `maxit` (int, default 400): Iteration budget.
- `x0` (ndarray, optional): Initial guess (warm start).

**Returns**

- `KrylovResult`: `x`, `converged`, `iters`, `final_res`, `stop`.

### class `KrylovResult`

Outcome of an iterative solve.

**Attributes**

- `x` (ndarray): The iterate (`n` or `n x nrhs`).
- `converged` (bool): Whether the residual target was met.
- `iters` (int): Iterations (matrix-vector products) run.
- `final_res` (float or ndarray): Final relative residual (one value per column for block solves).
- `stop` (str): `'converged'`, `'max_iter'`, `'breakdown'` or `'stalled'`.

- `Unpacks as the 5-tuple `(x, converged, iters, final_res, stop)`.`:

**Attributes**

- `converged`
- `final_res`
- `iters`
- `stop`
- `x`

### class `Recycle`

A deflation-subspace carrier for `Ldlt.gmres` / `Lu.gmres` /
`Klu.gmres` sweeps, created by `handle.recycle(k)`.

Holds up to `k` recycle vectors across calls (harvested Ritz vectors of
the preconditioned operator), so a sequence of related solves converges in
fewer iterations than cold or warm starts.

**Attributes**

- `k` (int): Target subspace dimension.
- `active` (int): Vectors currently held.
- `dtype` (str): Scalar field, matching the handle that created it.

**Attributes**

- `active`
- `dtype`
- `k`

#### `Recycle.clear()`

Drop the held vectors (the next solve starts cold).

## Threads and logging

### `set_threads(threads)`

Set the number of worker threads every later call runs on (`0`: one per
logical core). The factors do not depend on it beyond rounding.

### `threads()`

The number of worker threads the calls run on.

### `set_log_level(level)`

Set the log level of the solver core.

**Parameters**

- `level` (str): `'trace'`, `'debug'`, `'info'`, `'warning'` (default), `'error'` or `'off'`.

**Returns**

- `None`:

### `log_level()`

The current log level of the solver core.

**Returns**

- `str`: The level name in lowercase.

### `set_log_sink(sink)`

Route the core's log messages to `sink(level, message)` instead of
stderr; `None` restores stderr. The sink receives the lowercase level
name and the message, prefixed with the solver phase it was emitted in
(`factor: ...`), so a `logging.Logger` fits directly::

    log = logging.getLogger("rslab")
    rslab.set_log_sink(lambda level, msg: log.log(logging.getLevelName(level.upper()), msg))

The sink is called on the calling thread once the call into the solver
returns.

**Parameters**

- `sink` (callable or None): `sink(level, message)`; `None` restores stderr.

**Returns**

- `None`:
