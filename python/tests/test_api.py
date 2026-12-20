"""The configuration objects, symbolic reuse, Krylov entry points and logging."""

import inspect
import logging

import numpy as np
import pytest
import scipy.sparse as sp

import rslab
from constants import U64, solve_backward_error
from residuals import backward_error, krylov_bound, residual_norm, unit_roundoff


def _spd(n, seed=0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    A = sp.random(n, n, density=0.02, format="csc", random_state=rng)
    A = (A + A.T) + sp.eye(n) * n
    return A.astype(dtype).tocsc()


def _general(n, seed=1, dtype=np.float64):
    rng = np.random.default_rng(seed)
    A = sp.random(n, n, density=0.02, format="csc", random_state=rng) + sp.eye(n) * n
    return A.astype(dtype).tocsc()


def _circuit(n, seed=2):
    rng = np.random.default_rng(seed)
    d = sp.diags([rng.uniform(1, 2, n)], [0])
    off = sp.random(n, n, density=3.0 / n, format="csc", random_state=rng) * 0.1
    return (d + off).tocsc()


def test_settings_roundtrip_and_repr():
    floor = 1e-4
    s = rslab.Settings(ordering="metis", preconditioner=floor, pivot_threshold=0.5)
    d = s.to_dict()
    assert d["ordering"] == "metis"
    assert d["preconditioner"] == floor
    assert d["pivot_threshold"] == 0.5
    assert "Settings(" in repr(s) and "ordering='metis'" in repr(s)
    assert rslab.Settings().to_dict()["ordering"] == "auto"


def test_lu_matching_setting():
    assert rslab.Settings().to_dict()["matching"] is True
    assert rslab.Settings(matching=False).to_dict()["matching"] is False
    A = _general(200)
    assert rslab.lu(A).diagnostics()["decisions"]["scaling"] == "TwoSidedRowCol"
    P = sp.eye(200, format="csc")[np.r_[1, 0, 2:200]]
    B = (P @ A).tocsc()
    assert rslab.lu(B).diagnostics()["decisions"]["scaling"] == "Mc64RowMatching"
    assert rslab.lu(B, matching=False).diagnostics()["decisions"]["scaling"] == "TwoSidedRowCol"


def test_lu_equilibration_setting():
    rng = np.random.default_rng(3)
    A = _general(400)
    r, c = 10.0 ** rng.integers(-6, 7, 400), 10.0 ** rng.integers(-6, 7, 400)
    S = (sp.diags(r) @ A @ sp.diags(c)).tocsc()
    b = S @ np.ones(400)
    one = rslab.lu(S, preconditioner=1e-6, matching=False)
    it = rslab.lu(S, preconditioner=1e-6, matching=False, scaling="inf_norm")
    assert one.diagnostics()["decisions"]["scaling"] == "TwoSidedRowCol"
    assert it.diagnostics()["decisions"]["scaling"] == "TwoSidedRuiz"
    assert not it.diagnostics()["warnings"]
    assert it.n_perturbed <= one.n_perturbed
    bound = solve_backward_error(400, U64)
    assert backward_error(S, it.solve(b), b) <= bound
    x = it.solve(b, refine=1)
    omega = np.max(np.abs(S @ x - b) / (abs(S) @ np.abs(x) + np.abs(b)))
    assert omega <= bound
    assert rslab.lu(S, scaling="identity").diagnostics()["decisions"]["scaling"] == "Identity"
    assert rslab.lu(S, scaling="mc64").diagnostics()["warnings"]


def test_klu_matching_setting():
    A = _circuit(300)
    f1 = rslab.klu(A)
    f0 = rslab.klu(A, matching=False)
    assert f1.n == f0.n
    b = np.ones(300)
    bound = solve_backward_error(300, U64)
    assert backward_error(A, f1.solve(b), b) <= bound and backward_error(A, f0.solve(b), b) <= bound


def test_settings_reject_unknown_and_invalid():
    with pytest.raises(TypeError):
        rslab.Settings(threds=2)
    with pytest.raises(ValueError):
        rslab.Settings(ordering="banana")
    with pytest.raises(TypeError):
        rslab.ldlt(_spd(50), no_such_option=1)


def test_settings_object_and_kwargs_compose():
    A = _spd(200)
    s = rslab.Settings(ordering="amd")
    f1 = rslab.ldlt(A, settings=s)
    f2 = rslab.ldlt(A, settings=s, ordering="rcm")
    assert f1.diagnostics()["decisions"]["ordering_used"].lower().startswith("amd")
    assert f2.diagnostics()["decisions"]["ordering_used"].lower().startswith("rcm")
    b = np.arange(200, dtype=float)
    assert backward_error(A, f2.solve(b), b) <= solve_backward_error(200, U64)


def test_klu_settings():
    s = rslab.Settings(pivot_threshold=0.5, scaling="identity")
    f = rslab.klu(_circuit(300), settings=s)
    assert f.n == 300
    assert f.diagnostics()["decisions"]["scaling"] == "Identity"
    assert not f.diagnostics()["warnings"]
    assert rslab.klu(_circuit(300), ordering="amd").diagnostics()["warnings"]


def test_interrupt_cancels_factorization():
    stop = rslab.Interrupt()
    assert not stop.is_set
    stop.cancel()
    assert stop.is_set
    with pytest.raises(RuntimeError):
        rslab.lu(_general(400), interrupt=stop)
    stop.reset()
    assert rslab.lu(_general(400), interrupt=stop).n == 400


@pytest.mark.parametrize("path", ["ldlt", "lu", "klu"])
def test_analyze_then_factor_sweep(path):
    n = 300
    A = {"ldlt": _spd(n), "lu": _general(n), "klu": _circuit(n)}[path]
    sym = rslab.analyze(A, path=path)
    assert sym.n == n
    assert sym.factor_nnz > 0
    est = sym.estimate_memory()
    assert est["factor_bytes"] > 0 and est["factor_mb"] >= 0
    plan = sym.memory_plan("complex128", nrhs=4)
    assert plan["nrhs"] == 4
    assert plan["peak_bytes"] >= plan["resident_bytes"] >= plan["factor_bytes"] > 0
    if path != "klu":
        assert sym.memory_plan()["threads"] == rslab.threads()
        assert sym.memory_plan("complex64")["factor_bytes"] < plan["factor_bytes"]
    if path != "klu":
        assert sym.n_levels >= 1
        assert len(sym.level_widths) == sym.n_levels
        assert len(sym.front_dims) >= 1
    else:
        assert sym.n_blocks >= 1 and len(sym.block_ptr) == sym.n_blocks + 1
    prepared = rslab._lower_csc(A) if path == "ldlt" else rslab._full_csc(A)
    b = np.arange(n, dtype=float)
    for scale in (1.0, 2.5):
        f = sym.factor(prepared.data * scale)
        assert backward_error(A * scale, f.solve(b), b) <= solve_backward_error(n, U64)
    f = sym.factor(prepared.data, preconditioner=1e-12) if path != "klu" else sym.factor(prepared.data, pivot_threshold=1.0)
    assert backward_error(A, f.solve(b), b) <= solve_backward_error(n, U64)


def _grid(m, dtype=np.float64):
    t = sp.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(m, m))
    s = sp.diags([-1.0, -1.0], [-1, 1], shape=(m, m))
    return (sp.kron(sp.eye(m), t) + sp.kron(s, sp.eye(m))).astype(dtype).tocsc()


def test_analyze_auto_routes_by_work():
    small = rslab.analyze(_spd(80))
    assert isinstance(small, rslab.AutoSymbolic) and small.route == "klu"
    assert "AutoSymbolic(" in repr(small)
    A = _grid(100)
    big = rslab.analyze(A)
    assert big.route == "supernodal"
    assert big.memory_plan()["factor_bytes"] > 0 and big.heap_bytes > 0
    b = np.ones(A.shape[0])
    f = big.factor(A)
    assert f.backend == "ldlt"
    assert backward_error(A, f.solve(b), b) <= solve_backward_error(A.shape[0], U64)
    A2 = A.tolil()
    A2[0, 1] = -0.5
    A2 = A2.tocsc()
    f.refactor(A2)
    assert f.backend == "lu"
    assert backward_error(A2, f.solve(b), b) <= solve_backward_error(A.shape[0], U64)


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.complex128, np.complex64])
def test_auto_factor_every_field(dtype):
    assert rslab.auto(_general(200, dtype=dtype)).backend == "lu"
    A = _circuit(200).astype(dtype).tocsc()
    f = rslab.auto(A)
    assert f.backend == "klu" and f.dtype == np.dtype(dtype).name
    b = np.arange(200).astype(dtype)
    bound = solve_backward_error(200, unit_roundoff(dtype))
    assert backward_error(A, f.solve(b), b) <= bound
    assert backward_error(A.T, f.solve_transpose(b), b) <= bound
    assert backward_error(A, f.solve_many(np.stack([b, 2 * b], axis=1))[:, 1], 2 * b) <= bound
    assert "Auto(" in repr(f) and f.diagnostics()["solves"]["rhs"] == 4


def test_auto_symmetry_tolerance():
    asymmetry = 1e-14
    A = _grid(100).tolil()
    A[0, 1] = A[0, 1] * (1 + asymmetry)
    A = A.tocsc()
    assert rslab.auto(A).backend == "lu"
    relaxed = rslab.auto(A, symmetry_tol=2 * asymmetry)
    assert relaxed.backend == "ldlt"


def test_spsolve_takes_the_automatic_path():
    A = _grid(100)
    b = np.ones(A.shape[0])
    assert backward_error(A, rslab.spsolve(A, b), b) <= solve_backward_error(A.shape[0], U64)
    G = _general(150)
    assert backward_error(G, rslab.spsolve(G, np.ones(150)), np.ones(150)) <= solve_backward_error(150, U64)
    x = rslab.spsolve(G, np.ones(150), preconditioner=1e-8, refine=2)
    assert backward_error(G, x, np.ones(150)) <= solve_backward_error(150, U64)


def test_symbolic_rejects_wrong_nnz():
    sym = rslab.analyze(_general(100), path="lu")
    with pytest.raises(ValueError):
        sym.factor(np.ones(3))


def test_symbolic_settings_carry_explicit_ordering():
    sym = rslab.analyze(_spd(200), path="ldlt", ordering="rcm")
    assert sym.settings.to_dict()["ordering"] == "rcm"
    f = sym.factor(rslab._lower_csc(_spd(200)).data)
    assert f.diagnostics()["decisions"]["ordering_used"].lower().startswith("rcm")


def test_krylov_result_unpacks_and_has_attributes():
    A = _general(200)
    b = np.ones(200)
    tol = 1e-10
    r = rslab.gmres(A, b, tol=tol, maxit=2000)
    x, ok, iters, res, stop = r
    assert ok and stop == "converged" and iters == r.iters
    assert len(r) == 5 and r[-1] == "converged"
    assert residual_norm(A, r.x, b) <= krylov_bound(A, r.x, b, tol)
    assert "KrylovResult(" in repr(r)


def test_gmres_preconditioned_by_other_factor():
    A = _general(300)
    A2 = A + sp.eye(300) * 0.5
    M = rslab.lu(A)
    b = np.ones(300)
    tol = 1e-10
    r = rslab.gmres(A2, b, M, tol=tol)
    assert r.converged and residual_norm(A2, r.x, b) <= krylov_bound(A2, r.x, b, tol)
    R = rslab.gmres_block(A2, np.column_stack([b, 2 * b]), M, tol=tol)
    assert R.converged and R.x.shape == (300, 2)
    assert residual_norm(A2, R.x[:, 1], 2 * b) <= krylov_bound(A2, R.x[:, 1], 2 * b, tol)
    rec = M.recycle(4)
    r2 = rslab.gmres(A2, b, M, tol=tol, recycle=rec)
    assert r2.converged


@pytest.mark.parametrize("solver", [rslab.cocg, rslab.cocr])
def test_cocg_cocr_complex_symmetric(solver):
    n = 200
    K = _spd(n).astype(np.complex128)
    A = (K + 1j * 0.3 * sp.eye(n)).tocsc()
    b = np.ones(n, dtype=np.complex128)
    tol = 1e-10
    r = solver(A, b, tol=tol, maxit=5000)
    assert r.converged
    assert residual_norm(A, r.x, b) <= krylov_bound(A, r.x, b, tol)
    M = rslab.ldlt(A, preconditioner=1e-8)
    r2 = solver(A, b, M, tol=tol, maxit=5000)
    assert r2.converged and r2.iters <= r.iters
    for warm in (solver(A, b, tol=tol, x0=r.x), solver(A, b, M, tol=tol, x0=r.x)):
        assert warm.converged and warm.iters == 0 and np.array_equal(warm.x, r.x)


def test_handle_krylov_methods_accept_operator_override():
    A = _spd(150)
    f = rslab.ldlt(A)
    A2 = rslab._full_csc(A + sp.eye(150) * 0.1)
    b = np.ones(150)
    tol = 1e-10
    operator = rslab._parts(A2)
    r = f.cocg(b, tol=tol, operator=operator)
    assert r.converged and residual_norm(A2, r.x, b) <= krylov_bound(A2, r.x, b, tol)


def test_diagnostics_report_counts():
    A = _spd(300)
    f = rslab.ldlt(A)
    f.solve(np.ones(300))
    d = f.diagnostics()
    assert d["factor_bytes"] > 0 and d["solves"] == {"calls": 1, "rhs": 1, "refine_steps": 0}
    assert "nnz(L)=" in d["summary"]


def test_solve_refine_target_and_measure():
    A = _spd(200)
    f = rslab.ldlt(A, preconditioner=1e-2)
    b = np.arange(200, dtype=float)
    target = 1e-14
    x = f.solve(b, refine=10, target=target, measure="componentwise")
    componentwise = np.max(np.abs(A @ x - b) / (abs(A) @ np.abs(x) + np.abs(b)))
    assert componentwise <= target
    with pytest.raises(ValueError):
        f.solve(b, refine=1, measure="sideways")


def _floored_saddle(m=10, n2=24):
    n1 = m * m
    t = []
    for j in range(n1):
        x, y = j % m, j // m
        t.append((j, j, 4.0 + 0.3j))
        if x > 0:
            t.append((j - 1, j, -1.2 + 0.1j))
        if x + 1 < m:
            t.append((j + 1, j, -0.8))
        if y > 0:
            t.append((j - m, j, -1.2 + 0.1j))
        if y + 1 < m:
            t.append((j + m, j, -0.8))
    for c in range(n2):
        i, j = (4 * (c - 1) if c % 3 == 2 else 4 * c), n1 + c
        t += [(i, j, 1.0), (i + 1, j, -1.0), (j, i, 1.0), (j, i + 1, -1.0)]
    r, c, v = zip(*t)
    n = n1 + n2
    return sp.csc_matrix((np.array(v, dtype=complex), (r, c)), shape=(n, n))


def test_solve_refine_factored_system():
    A = _floored_saddle()
    f = rslab.lu(A, preconditioner=1e-2)
    rows, cols, deltas = f.perturbations()
    assert len(deltas) == f.n_perturbed > 0
    E = sp.csc_matrix((deltas, (rows, cols)), shape=A.shape)
    b = np.arange(A.shape[0]) + 1j
    x = f.solve(b, refine=3, system="factored")
    bound = solve_backward_error(A.shape[0], U64)
    assert backward_error(A + E, x, b) <= bound
    assert backward_error(A, x, b) > bound
    with pytest.raises(ValueError):
        f.solve(b, refine=1, system="sideways")


def test_log_sink_and_level():
    seen = []
    rslab.set_log_sink(lambda level, msg: seen.append((level, msg)))
    old = rslab.log_level()
    try:
        rslab.set_log_level("trace")
        assert rslab.log_level() == "trace"
        rslab.lu(_general(200))
        assert seen, "no log messages reached the sink at trace level"
        assert all(lvl in ("trace", "debug", "info", "warning", "error") for lvl, _ in seen)
        assert any(msg.startswith("factor  ") for _, msg in seen), seen
    finally:
        rslab.set_log_level(old)
        rslab.set_log_sink(None)
    with pytest.raises(ValueError):
        rslab.set_log_level("loud")


def test_python_logging_bridge():
    log = logging.getLogger("rslab-test")
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    log.addHandler(handler)
    log.setLevel(logging.DEBUG)
    rslab.set_log_sink(
        lambda level, msg: log.log(getattr(logging, level.upper(), logging.DEBUG), msg)
    )
    old = rslab.log_level()
    try:
        rslab.set_log_level("trace")
        rslab.klu(_circuit(300))
    finally:
        rslab.set_log_level(old)
        rslab.set_log_sink(None)
        log.removeHandler(handler)
    assert records


def test_solve_and_solve_many_share_default_measure():
    for cls in (rslab.Ldlt, rslab.Lu, rslab.Klu, rslab.Auto):
        s_def = inspect.signature(cls.solve).parameters["measure"].default
        m_def = inspect.signature(cls.solve_many).parameters["measure"].default
        assert s_def == m_def == "componentwise"


def test_unpreconditioned_gmres_honors_recycle():
    A = _grid(12)
    b = np.arange(1, A.shape[0] + 1, dtype=np.float64)
    tol = 1e-10
    rec = rslab.Recycle(4)
    assert rec.k == 4 and rec.active == 0 and rec.dtype == "float64"
    r = rslab.gmres(A, b, tol=tol, maxit=2000, restart=10, recycle=rec)
    assert r.converged and residual_norm(A, r.x, b) <= krylov_bound(A, r.x, b, tol)
    assert rec.active > 0
    with pytest.raises(ValueError):
        rslab.gmres(A, b, tol=tol, recycle=rslab.Recycle(4, "complex128"))


def test_klu_and_auto_reject_mismatched_factor_dtype():
    A = _circuit(60)
    assert rslab.klu(A, factor_dtype="float64").factor_dtype == "float64"
    assert rslab.auto(A, factor_dtype="float64").factor_dtype == "float64"
    with pytest.raises(ValueError):
        rslab.klu(A, factor_dtype="float32")
    with pytest.raises(ValueError):
        rslab.analyze(A, path="klu").factor(A, factor_dtype="float32")
    with pytest.raises(ValueError):
        rslab.auto(A, factor_dtype="float32")
    with pytest.raises(ValueError):
        rslab.analyze(A, path="auto", factor_dtype="float32").factor(A)


def test_symbolic_factor_and_refactor_accept_the_matrix():
    import numpy as np
    import scipy.sparse as sp

    n = 40
    rng = np.random.default_rng(3)
    A = sp.random(n, n, density=0.15, random_state=rng, format="csc") + 10.0 * sp.eye(n, format="csc")
    S = (A + A.T).tocsc()
    b = rng.standard_normal(n)
    sym = rslab.analyze(S, "ldlt")
    f = sym.factor(S)
    bound = solve_backward_error(n, U64)
    assert backward_error(S, f.solve(b), b) <= bound
    S2 = (S * 2.0).tocsc()
    f2 = sym.factor(S2)
    assert backward_error(S2, f2.solve(b), b) <= bound
    f3 = sym.factor(sp.tril(S2).tocsc().data)
    assert np.allclose(f3.solve(b), f2.solve(b))
    G = A.tocsc()
    lu = rslab.analyze(G, "lu").factor(G)
    assert backward_error(G, lu.solve(b), b) <= bound
    k = rslab.klu(G)
    G2 = (G * 3.0).tocsc()
    k.refactor(G2)
    assert backward_error(G2, k.solve(b), b) <= bound
    D = (G + sp.eye(n, k=1, format="csc")).tocsc()
    with pytest.raises(ValueError):
        rslab.analyze(G, "lu").factor(D)


@pytest.mark.parametrize("path", ["ldlt", "lu", "klu", "auto"])
@pytest.mark.parametrize("index", ["int32", "int64"])
def test_symbolic_factor_reads_the_matrix_as_its_values(path, index):
    import numpy as np
    import scipy.sparse as sp

    n = 60
    rng = np.random.default_rng(5)
    A = sp.random(n, n, density=0.1, random_state=rng, format="csc") + 10.0 * sp.eye(n, format="csc")
    S = (A + A.T).tocsc()
    S.indptr, S.indices = S.indptr.astype(index), S.indices.astype(index)
    b = rng.standard_normal(n)
    sym = rslab.analyze(S, path)
    prepared = rslab._lower_csc(S) if path == "ldlt" else rslab._full_csc(S)
    x = sym.factor(prepared.data).solve(b)
    assert np.array_equal(sym.factor(S).solve(b), x)
    indptr, indices, values = [0], [], []
    for j in range(n):
        rows = S.indices[S.indptr[j]:S.indptr[j + 1]][::-1]
        vals = S.data[S.indptr[j]:S.indptr[j + 1]][::-1].copy()
        vals[0] /= 2.0
        indices += [*rows, rows[0]]
        values += [*vals, vals[0]]
        indptr.append(len(indices))
    U = sp.csc_matrix((np.array(values), np.array(indices), np.array(indptr)), shape=S.shape)
    U.indptr, U.indices = U.indptr.astype(index), U.indices.astype(index)
    assert not U.has_canonical_format
    kept = (U.indptr.copy(), U.indices.copy(), U.data.copy())
    assert np.allclose(sym.factor(U).solve(b), x)
    assert all(np.array_equal(a, k) for a, k in zip((U.indptr, U.indices, U.data), kept))
    D = (S + sp.eye(n, k=-1, format="csc")).tocsc()
    with pytest.raises(ValueError):
        sym.factor(D)


def test_every_setting_round_trips():
    """Every Settings keyword is accepted and reported by to_dict."""
    tol = 1e-9
    s = rslab.Settings(
        preconditioner=1e-6,
        ordering="amf",
        scaling="mc64",
        pivot_threshold=0.5,
        delayed_pivots=True,
        matching=False,
        nd_ensemble=True,
        symmetry_tol=tol,
    )
    d = s.to_dict()
    assert d["ordering"] == "amf" and d["scaling"] == "mc64"
    assert d["pivot_threshold"] == 0.5 and d["delayed_pivots"] is True
    assert d["nd_ensemble"] is True and d["matching"] is False and d["symmetry_tol"] == tol
    assert rslab.Settings().to_dict()["pivot_threshold"] is None
    assert rslab.Settings().to_dict()["scaling"] is None
    assert rslab.Settings(scaling=np.ones(3)).to_dict()["scaling"] == "external"
    assert rslab.Settings(scaling="row_max").to_dict()["scaling"] == "row_max"
    for removed in ("no_such_option", "nemin", "btf", "row_scaling", "parallel"):
        with pytest.raises(TypeError):
            rslab.Settings(**{removed: 1})


@pytest.mark.parametrize("path", ["ldlt", "lu", "klu"])
def test_solve_transpose_on_every_handle(path):
    A = {"ldlt": _spd(300), "lu": _general(300), "klu": _circuit(300)}[path]
    f = getattr(rslab, path)(A)
    b = np.arange(300, dtype=float)
    y = f.solve_transpose(b)
    assert backward_error(A.T, y, b) <= solve_backward_error(300, U64)
    B = np.stack([b, b[::-1]], axis=1)
    X = f.solve_many(B)
    assert np.allclose(X[:, 0], f.solve(b)) and np.allclose(X[:, 1], f.solve(b[::-1]))


@pytest.mark.parametrize("path", ["ldlt", "lu"])
@pytest.mark.parametrize("dtype, low", [(np.float64, "float32"), (np.complex128, "complex64")])
def test_mixed_precision_factor(path, dtype, low):
    n = 400
    A = (_spd(n) if path == "ldlt" else _general(n)).astype(dtype)
    b = np.arange(n, dtype=dtype) + 1
    full = getattr(rslab, path)(A)
    f = getattr(rslab, path)(A, factor_dtype=low)
    assert f.dtype == np.dtype(dtype).name and f.factor_dtype == low
    assert f.heap_bytes < full.heap_bytes

    x = f.solve(b)
    single = unit_roundoff(np.dtype(low))
    assert x.dtype == dtype and backward_error(A, x, b) <= solve_backward_error(n, single) + single
    assert backward_error(A, f.solve(b, refine=5), b) <= solve_backward_error(n, U64)
    tol = 1e-12
    xg = f.gmres(b, tol=tol).x
    assert residual_norm(A, xg, b) <= krylov_bound(A, xg, b, tol)
    sym = rslab.analyze(A, path=path)
    assert sym.factor(A, factor_dtype=low).factor_dtype == low
    with pytest.raises(ValueError):
        getattr(rslab, path)(_spd(n).astype(np.float32), factor_dtype="complex64")


def test_krylov_defaults_are_the_core_constants():
    """The Python Krylov defaults are the core's, exported by the extension."""
    import inspect

    ext = rslab._rslab
    funcs = [rslab.gmres, rslab.gmres_block, rslab.cocg, rslab.cocr]
    funcs += [ext.gmres_plain, ext.gmres_block_plain, ext.cocg_plain, ext.cocr_plain]
    for cls in (rslab.Ldlt, rslab.Lu, rslab.Klu, rslab.Auto):
        funcs += [cls.gmres, cls.gmres_block, cls.cocg, cls.cocr]
    for f in funcs:
        p = inspect.signature(f).parameters
        assert p["tol"].default == ext.KRYLOV_TOL, f.__qualname__
        assert p["maxit"].default == ext.KRYLOV_MAX_ITER, f.__qualname__


def test_set_threads():
    before = rslab.threads()
    A = _spd(300)
    b = np.arange(300, dtype=float)
    xs = []
    for n in (1, 3):
        rslab.set_threads(n)
        assert rslab.threads() == n
        xs.append(rslab.ldlt(A).solve(b))
    rslab.set_threads(before)
    for x in xs:
        assert backward_error(A, x, b) <= solve_backward_error(300, U64)


def _oscillator(n, seed=11):
    rng = np.random.default_rng(seed)
    d = sp.diags([rng.uniform(3.0, 5.0, n)], [0])
    off = sp.random(n, n, density=min(1.0, 3.0 / n), format="csc", random_state=rng) * 0.2
    return (d + off).tocsc()


def test_settings_serial_and_auto_dense_route():
    assert rslab.Settings().to_dict()["serial"] is False
    assert rslab.Settings(serial=True).to_dict()["serial"] is True

    A_small = _oscillator(8)
    sym = rslab.analyze(A_small, serial=True)
    assert isinstance(sym, rslab.AutoSymbolic) and sym.route == "dense"
    f = sym.factor(A_small)
    assert f.backend == "dense"
    b = np.arange(1, 9, dtype=np.float64)
    bound = solve_backward_error(8, U64)
    assert backward_error(A_small, f.solve(b), b) <= bound
    assert backward_error(A_small.T, f.solve_transpose(b), b) <= bound


@pytest.mark.parametrize("factory,n,expected_backend", [
    (rslab.klu, 2, None),
    (rslab.klu, 30, None),
    (rslab.auto, 2, "dense"),
    (rslab.auto, 8, "dense"),
    (rslab.auto, 30, "klu"),
])
def test_bound_solve_1d_and_2d_and_pivot_recovery(factory, n, expected_backend):
    rng = np.random.default_rng(11 + n)
    A = _oscillator(n, seed=11 + n)
    f = factory(A, serial=True)
    if expected_backend is not None:
        assert f.backend == expected_backend
    bound = solve_backward_error(n, U64)

    vals = A.data.copy()
    rhs = rng.standard_normal(n)
    out = np.empty(n, dtype=np.float64)
    step = f.bind(vals, rhs, out)
    assert step.n == n and step.nrhs == 1 and "BoundSolve(" in repr(step)

    assert step() is True
    assert backward_error(A, out, rhs) <= bound

    vals[:] = A.data * 2.5
    A2 = sp.csc_matrix((vals.copy(), A.indices.copy(), A.indptr.copy()), shape=A.shape)
    assert step.refactor_solve() is True
    assert backward_error(A2, out, rhs) <= bound
    assert step.refactor_solve_transpose() is True
    assert backward_error(A2.T, out, rhs) <= bound

    rhs2 = rng.standard_normal(n)
    rhs[:] = rhs2
    step.solve()
    assert backward_error(A2, out, rhs2) <= bound
    step.solve_transpose()
    assert backward_error(A2.T, out, rhs2) <= bound

    vals[:] = 0.0
    assert step.refactor_solve() is False
    vals[:] = np.nan
    assert step.refactor_solve_transpose() is False
    vals[:] = A.data
    assert step.refactor_solve() is True
    assert backward_error(A, out, rhs2) <= bound

    alias = rhs.copy()
    alias_step = f.bind(memoryview(vals), memoryview(alias), memoryview(alias))
    assert alias_step.refactor_solve() is True
    assert backward_error(A, alias, rhs2) <= bound

    nrhs = 3
    rhs_m = np.ascontiguousarray(rng.standard_normal((n, nrhs)))
    out_m = np.empty((n, nrhs), dtype=np.float64)
    step_m = f.bind(vals, rhs_m, out_m)
    assert step_m.nrhs == nrhs
    assert step_m.refactor_solve() is True
    for c in range(nrhs):
        assert backward_error(A, out_m[:, c], rhs_m[:, c]) <= bound
    assert step_m.refactor_solve_transpose() is True
    for c in range(nrhs):
        assert backward_error(A.T, out_m[:, c], rhs_m[:, c]) <= bound
    step_m.solve()
    for c in range(nrhs):
        assert backward_error(A, out_m[:, c], rhs_m[:, c]) <= bound
    step_m.solve_transpose()
    for c in range(nrhs):
        assert backward_error(A.T, out_m[:, c], rhs_m[:, c]) <= bound


def test_bound_solve_validation_errors():
    A = _circuit(6)
    f = rslab.auto(A, serial=True)
    vals = A.data.copy()
    rhs = np.ones(6, dtype=np.float64)
    out = np.empty(6, dtype=np.float64)

    with pytest.raises(ValueError):
        f.bind(vals[:-1], rhs, out)
    with pytest.raises(ValueError):
        f.bind(vals, rhs[:-1], out)
    with pytest.raises(ValueError):
        f.bind(vals, rhs, np.empty((6, 2), dtype=np.float64))
    with pytest.raises((TypeError, ValueError)):
        f.bind(vals.astype(np.float32), rhs, out)
    ro = np.empty(6, dtype=np.float64)
    ro.setflags(write=False)
    with pytest.raises(ValueError):
        f.bind(vals, rhs, ro)
    f_non_contig = np.empty((6, 2), dtype=np.float64, order="F")
    with pytest.raises(ValueError):
        f.bind(vals, f_non_contig, np.empty((6, 2), dtype=np.float64))

    f32 = rslab.auto(A.astype(np.float32), serial=True)
    with pytest.raises(ValueError):
        f32.bind(vals, rhs, out)
