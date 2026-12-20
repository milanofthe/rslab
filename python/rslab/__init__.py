"""RSLAB - a pure-Rust sparse direct solver and preconditioner for NumPy/SciPy.

Four layers wrap the Rust core across ``float64``, ``float32``, ``complex128``,
and ``complex64``:

1. :func:`spsolve` - one-shot factor, solve, discard.
2. :func:`auto` / :func:`ldlt` / :func:`lu` / :func:`klu` - reusable factor handles
   (:class:`Auto`, :class:`Ldlt`, :class:`Lu`, :class:`Klu`).
3. :func:`analyze` - symbolic analysis handles (:class:`AutoSymbolic`,
   :class:`LdltSymbolic`, :class:`LuSymbolic`, :class:`KluSymbolic`) for
   factoring many value sets on one sparsity pattern.
4. :func:`gmres` / :func:`gmres_block` / :func:`cocg` / :func:`cocr` - Krylov
   solvers, optionally preconditioned by any factor handle.

Configuration uses :class:`Settings` or the same keyword arguments on the factor
and analysis functions. Worker threads are controlled by :func:`set_threads`.
"""

from __future__ import annotations

import numpy as np

from . import _rslab
from ._rslab import (
    Auto,
    AutoSymbolic,
    BoundSolve,
    Interrupt,
    Klu,
    KluSymbolic,
    KrylovResult,
    Ldlt,
    LdltSymbolic,
    Lu,
    LuSymbolic,
    Recycle,
    Settings,
    log_level,
    set_log_level,
    set_log_sink,
    set_threads,
    threads,
)

__all__ = [
    "spsolve",
    "auto",
    "ldlt",
    "lu",
    "klu",
    "Auto",
    "Ldlt",
    "Lu",
    "Klu",
    "BoundSolve",
    "analyze",
    "AutoSymbolic",
    "LdltSymbolic",
    "LuSymbolic",
    "KluSymbolic",
    "Settings",
    "Interrupt",
    "gmres",
    "gmres_block",
    "cocg",
    "cocr",
    "KrylovResult",
    "Recycle",
    "set_threads",
    "threads",
    "set_log_level",
    "log_level",
    "set_log_sink",
]

__version__ = _rslab.__version__

_SUPPORTED_DTYPES = (np.float64, np.float32, np.complex128, np.complex64)
_ANALYZERS = {
    "auto": _rslab.analyze_auto,
    "ldlt": _rslab.analyze_ldlt,
    "lu": _rslab.analyze_lu,
    "klu": _rslab.analyze_klu,
}


def _require_scipy():
    try:
        import scipy.sparse as sp
    except ImportError as exc:  # pragma: no cover - import guard
        raise ImportError(
            "rslab needs SciPy for its sparse-matrix input; `pip install scipy`"
        ) from exc
    return sp


def _normalize_dtype(data: np.ndarray) -> np.ndarray:
    if data.dtype.type in _SUPPORTED_DTYPES:
        return data
    return data.astype(np.complex128 if np.iscomplexobj(data) else np.float64)


# https://github.com/milanofthe/rslab/issues/292
def _lower_csc(A):
    sp = _require_scipy()
    A = sp.csc_matrix(A)
    n = A.shape[0]
    if n == A.shape[1] and A.has_canonical_format:
        indptr, indices, data = _rslab.lower_triangle(n, A.indptr, A.indices, A.data)
        L = sp.csc_matrix((data, indices, indptr), shape=A.shape)
        L.has_canonical_format = True
        return L
    L = sp.tril(A).tocsc()
    L.sum_duplicates()
    L.sort_indices()
    return L


def _full_csc(A):
    sp = _require_scipy()
    A = sp.csc_matrix(A)
    if not A.has_canonical_format:
        A = A.copy()
        A.sum_duplicates()
    return A


def _parts(M):
    n = M.shape[0]
    if M.shape[1] != n:
        raise ValueError(f"matrix must be square, got {M.shape}")
    return (
        n,
        np.ascontiguousarray(M.indptr),
        np.ascontiguousarray(M.indices),
        np.ascontiguousarray(_normalize_dtype(M.data)),
    )


def _csc_parts(A, path: str):
    return _parts(_lower_csc(A) if path == "ldlt" else _full_csc(A))


def _match_dtype(arr, dtype) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.dtype(dtype))


def _krylov(method: str, A, b, M, **options) -> KrylovResult:
    n, indptr, indices, data = _csc_parts(A, "lu")
    if M is None:
        return getattr(_rslab, method + "_plain")(
            n, indptr, indices, data, _match_dtype(b, data.dtype), **options
        )
    op = (n, indptr, indices, _match_dtype(data, M.dtype))
    return getattr(M, method)(_match_dtype(b, M.dtype), operator=op, **options)


def ldlt(A, *, settings: Settings | None = None, **kwargs) -> Ldlt:
    """Factor a real or complex-symmetric (``A = A^T``) matrix as ``P^T A P = L D L^T``.

    Reads the lower triangle of ``A`` (full or triangular input accepted) and
    returns a reusable :class:`Ldlt` handle. Keyword arguments override
    ``settings`` (see :class:`Settings`).
    """
    return _rslab.ldlt_factor(*_csc_parts(A, "ldlt"), settings=settings, **kwargs)


def lu(A, *, settings: Settings | None = None, **kwargs) -> Lu:
    """Factor a general unsymmetric matrix as ``P_r^T A P_c = L U``.

    Supernodal left-looking LU with threshold partial pivoting and two-sided
    equilibration. Returns a reusable :class:`Lu` handle; keyword arguments
    override ``settings`` (see :class:`Settings`).
    """
    return _rslab.lu_factor(*_csc_parts(A, "lu"), settings=settings, **kwargs)


def klu(A, *, settings: Settings | None = None, **kwargs) -> Klu:
    """Factor a circuit-shaped sparse matrix through the KLU path.

    Block triangular form plus per-block AMD-ordered Gilbert-Peierls LU with
    fast in-place :meth:`Klu.refactor`. Keyword arguments override ``settings``.
    """
    return _rslab.klu_factor(*_csc_parts(A, "klu"), settings=settings, **kwargs)


def auto(A, *, settings: Settings | None = None, **kwargs) -> Auto:
    """Factor ``A`` on the automatic path (KLU, supernodal LDL^T, or LU by work and symmetry).

    Returns a reusable :class:`Auto` handle with :attr:`Auto.backend` and
    in-place :meth:`Auto.refactor`. Keyword arguments override ``settings``.
    """
    return _rslab.auto_factor(*_csc_parts(A, "auto"), settings=settings, **kwargs)


def analyze(A, path: str = "auto", *, settings=None, **kwargs):
    """Symbolic analysis of ``A`` for ``path`` in ``{'auto', 'ldlt', 'lu', 'klu'}``.

    Returns an analysis handle (:class:`AutoSymbolic`, :class:`LdltSymbolic`,
    :class:`LuSymbolic`, or :class:`KluSymbolic`) whose ``factor(data)`` reuses
    the analysis across value sets on the same sparsity pattern.
    """
    fn = _ANALYZERS.get(path)
    if fn is None:
        raise ValueError(f"path must be 'auto', 'ldlt', 'lu' or 'klu', got {path!r}")
    return fn(*_csc_parts(A, path), settings=settings, **kwargs)


def gmres(
    A,
    b,
    M=None,
    *,
    tol: float = _rslab.KRYLOV_TOL,
    maxit: int = _rslab.KRYLOV_MAX_ITER,
    restart: int | None = None,
    x0=None,
    recycle: Recycle | None = None,
) -> KrylovResult:
    """Flexible restarted GMRES on ``A x = b``, optionally preconditioned by ``M``.

    Returns a :class:`KrylovResult` unpacking as ``(x, converged, iters, final_res, stop)``.
    """
    return _krylov(
        "gmres", A, b, M, tol=tol, maxit=maxit, restart=restart, x0=x0, recycle=recycle
    )


def gmres_block(
    A,
    B,
    M=None,
    *,
    tol: float = _rslab.KRYLOV_TOL,
    maxit: int = _rslab.KRYLOV_MAX_ITER,
    restart: int | None = None,
    x0=None,
) -> KrylovResult:
    """Block GMRES on ``A X = B`` for an ``n x nrhs`` block, optionally preconditioned by ``M``."""
    return _krylov("gmres_block", A, B, M, tol=tol, maxit=maxit, restart=restart, x0=x0)


def cocg(
    A,
    b,
    M=None,
    *,
    tol: float = _rslab.KRYLOV_TOL,
    maxit: int = _rslab.KRYLOV_MAX_ITER,
    x0=None,
) -> KrylovResult:
    """Conjugate orthogonal conjugate gradient (COCG) on complex- or real-symmetric ``A x = b``."""
    return _krylov("cocg", A, b, M, tol=tol, maxit=maxit, x0=x0)


def cocr(
    A,
    b,
    M=None,
    *,
    tol: float = _rslab.KRYLOV_TOL,
    maxit: int = _rslab.KRYLOV_MAX_ITER,
    x0=None,
) -> KrylovResult:
    """Conjugate orthogonal conjugate residual (COCR) on complex- or real-symmetric ``A x = b``."""
    return _krylov("cocr", A, b, M, tol=tol, maxit=maxit, x0=x0)


def spsolve(A, b, *, symmetric: bool | None = None, refine: int = 0, **kwargs):
    """One-shot solve of ``A x = b`` (1-D vector or 2-D ``n x nrhs`` block).

    Uses :func:`auto` by default, or :func:`ldlt` / :func:`lu` when
    ``symmetric`` is ``True`` / ``False``. Runs ``refine`` iterative refinement
    steps and forwards remaining keywords to :class:`Settings`.
    """
    factory = auto if symmetric is None else (ldlt if symmetric else lu)
    f = factory(A, **kwargs)
    rhs = _match_dtype(b, f.dtype)
    if rhs.ndim == 1:
        return f.solve(rhs, refine)
    if rhs.ndim == 2:
        return f.solve_many(rhs, refine)
    raise ValueError("b must be 1-D (vector) or 2-D (n x nrhs block)")
