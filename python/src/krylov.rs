//! Krylov solvers: shared implementations behind factor-handle methods and
//! unpreconditioned module functions.

use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use rslab::constants::{KRYLOV_MAX_ITER, KRYLOV_TOL};
use rslab::{
    cocg as cocg_core, cocr as cocr_core, gmres as gmres_core, gmres_block as gmres_block_core,
    gmres_recycled as gmres_recycled_core, KrylovResult, KrylovSettings, LinearOperator,
    NoPreconditioner, Preconditioner, RslabError,
};

use crate::common::{array1, array2, block, map_err, vector, with_dtype, Pattern};
use crate::constants::KRYLOV_RESULT_FIELDS;
use crate::factor::{Field, PyRecycle};

type PyVal<'a, 'py> = &'a Bound<'py, PyAny>;
pub type Operator<'py> = (
    usize,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
);

pub enum KrylovMethod<'py> {
    Gmres(Option<Bound<'py, PyRecycle>>),
    GmresBlock,
    Cocg,
    Cocr,
}

/// Outcome of an iterative solve; unpacks as ``(x, converged, iters, final_res, stop)``.
#[pyclass(name = "KrylovResult", module = "rslab")]
pub struct PyKrylovResult {
    #[pyo3(get)]
    pub x: PyObject,
    #[pyo3(get)]
    pub converged: bool,
    #[pyo3(get)]
    pub iters: usize,
    #[pyo3(get)]
    pub final_res: PyObject,
    #[pyo3(get)]
    pub stop: String,
}

impl PyKrylovResult {
    fn fields(&self, py: Python<'_>) -> [PyObject; KRYLOV_RESULT_FIELDS] {
        [
            self.x.clone_ref(py),
            self.converged.into_py(py),
            self.iters.into_py(py),
            self.final_res.clone_ref(py),
            self.stop.clone().into_py(py),
        ]
    }
}

#[pymethods]
impl PyKrylovResult {
    fn __len__(&self) -> usize {
        KRYLOV_RESULT_FIELDS
    }

    fn __getitem__(&self, py: Python<'_>, i: isize) -> PyResult<PyObject> {
        let idx = if i < 0 {
            i + KRYLOV_RESULT_FIELDS as isize
        } else {
            i
        };
        let u = usize::try_from(idx)
            .map_err(|_| PyIndexError::new_err("KrylovResult index out of range"))?;
        self.fields(py)
            .into_iter()
            .nth(u)
            .ok_or_else(|| PyIndexError::new_err("KrylovResult index out of range"))
    }

    fn __iter__(&self, py: Python<'_>) -> PyResult<PyObject> {
        let t = pyo3::types::PyTuple::new_bound(py, self.fields(py));
        Ok(t.as_any().iter()?.into_any().unbind())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "KrylovResult(converged={}, iters={}, final_res={}, stop='{}')",
            if self.converged { "True" } else { "False" },
            self.iters,
            self.final_res.bind(py).repr()?,
            self.stop
        ))
    }
}

fn make_result(
    py: Python<'_>,
    x: PyObject,
    converged: bool,
    iters: usize,
    final_res: PyObject,
    stop: &str,
) -> PyResult<PyObject> {
    Ok(Py::new(
        py,
        PyKrylovResult {
            x,
            converged,
            iters,
            final_res,
            stop: stop.to_string(),
        },
    )?
    .into_any())
}

fn single<T: Field>(py: Python<'_>, r: KrylovResult<T>) -> PyResult<PyObject> {
    make_result(
        py,
        array1(py, r.x),
        r.converged,
        r.iters,
        r.final_res.into_py(py),
        r.stop.as_str(),
    )
}

pub fn settings(tol: f64, maxit: usize, restart: Option<usize>) -> KrylovSettings {
    KrylovSettings {
        tol,
        max_iter: maxit,
        restart,
        ..Default::default()
    }
}

type Recurrence<A, T, M> =
    fn(&A, &[T], &M, &KrylovSettings, Option<&[T]>) -> Result<KrylovResult<T>, RslabError>;

fn run_single<
    T: Field,
    A: LinearOperator<T> + Sync + ?Sized,
    M: Preconditioner<T> + Sync + ?Sized,
>(
    py: Python<'_>,
    op: &A,
    pc: &M,
    b: PyVal<'_, '_>,
    s: &KrylovSettings,
    x0: Option<PyVal<'_, '_>>,
    method: Recurrence<A, T, M>,
) -> PyResult<PyObject> {
    let rhs = vector::<T>(b, "rhs")?;
    let x0v = x0.map(|g| vector::<T>(g, "x0")).transpose()?;
    let r = crate::logging::run(py, || method(op, &rhs, pc, s, x0v.as_deref())).map_err(map_err)?;
    single(py, r)
}

pub fn run<T: Field, M: Preconditioner<T> + Sync + ?Sized>(
    py: Python<'_>,
    op: &(dyn LinearOperator<T> + Sync),
    pc: &M,
    b: PyVal<'_, '_>,
    s: &KrylovSettings,
    x0: Option<PyVal<'_, '_>>,
    method: KrylovMethod<'_>,
) -> PyResult<PyObject> {
    match method {
        KrylovMethod::Gmres(None) => run_single(py, op, pc, b, s, x0, gmres_core),
        KrylovMethod::Cocg => run_single(py, op, pc, b, s, x0, cocg_core),
        KrylovMethod::Cocr => run_single(py, op, pc, b, s, x0, cocr_core),
        KrylovMethod::Gmres(Some(rc)) => {
            let rhs = vector::<T>(b, "rhs")?;
            let x0v = x0.map(|g| vector::<T>(g, "x0")).transpose()?;
            let rc = rc.borrow();
            let mut guard = rc.inner.borrow_mut();
            let handle = guard
                .as_any_mut()
                .downcast_mut::<rslab::Recycle<T>>()
                .ok_or_else(|| {
                    PyValueError::new_err("recycle dtype does not match the solver dtype")
                })?;
            let r = crate::logging::run(py, || {
                gmres_recycled_core(op, &rhs, pc, s, x0v.as_deref(), handle)
            })
            .map_err(map_err)?;
            single(py, r)
        }
        KrylovMethod::GmresBlock => {
            let (n, nrhs, cm) = block::<T>(b, "rhs")?;
            let x0v = match x0 {
                Some(g) => {
                    let (gn, gs, gcm) = block::<T>(g, "x0")?;
                    if gn != n || gs != nrhs {
                        return Err(PyValueError::new_err("x0 shape must match B (n x nrhs)"));
                    }
                    Some(gcm)
                }
                None => None,
            };
            let r = crate::logging::run(py, || {
                gmres_block_core(op, &cm, nrhs, pc, s, x0v.as_deref(), None)
            })
            .map_err(map_err)?;
            make_result(
                py,
                array2(py, &r.x, n, nrhs)?,
                r.converged,
                r.iters,
                array1(py, r.final_res),
                r.stop.as_str(),
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn plain(
    py: Python<'_>,
    n: usize,
    indptr: PyVal<'_, '_>,
    indices: PyVal<'_, '_>,
    data: PyVal<'_, '_>,
    b: PyVal<'_, '_>,
    tol: f64,
    maxit: usize,
    restart: Option<usize>,
    x0: Option<Bound<'_, PyAny>>,
    method: KrylovMethod<'_>,
) -> PyResult<PyObject> {
    let pat = Pattern::from_any(n, indptr, indices)?;
    let s = settings(tol, maxit, restart);
    with_dtype!(data, |T| {
        let a = pat.operator::<T>(vector(data, "data")?)?;
        run::<T, _>(py, &a, &NoPreconditioner, b, &s, x0.as_ref(), method)
    })
}

/// Unpreconditioned flexible GMRES on the CSC matrix ``(n, indptr, indices, data)``.
#[pyfunction]
#[pyo3(
    signature = (n, indptr, indices, data, b, tol = KRYLOV_TOL, maxit = KRYLOV_MAX_ITER, restart = None, x0 = None, recycle = None),
    text_signature = "(n, indptr, indices, data, b, tol=1e-8, maxit=400, restart=None, x0=None, recycle=None)"
)]
#[allow(clippy::too_many_arguments)]
pub fn gmres_plain(
    py: Python<'_>,
    n: usize,
    indptr: PyVal<'_, '_>,
    indices: PyVal<'_, '_>,
    data: PyVal<'_, '_>,
    b: PyVal<'_, '_>,
    tol: f64,
    maxit: usize,
    restart: Option<usize>,
    x0: Option<Bound<'_, PyAny>>,
    recycle: Option<Bound<'_, PyRecycle>>,
) -> PyResult<PyObject> {
    plain(
        py,
        n,
        indptr,
        indices,
        data,
        b,
        tol,
        maxit,
        restart,
        x0,
        KrylovMethod::Gmres(recycle),
    )
}

/// Unpreconditioned block GMRES on the CSC matrix ``(n, indptr, indices, data)``.
#[pyfunction]
#[pyo3(
    signature = (n, indptr, indices, data, b, tol = KRYLOV_TOL, maxit = KRYLOV_MAX_ITER, restart = None, x0 = None),
    text_signature = "(n, indptr, indices, data, b, tol=1e-8, maxit=400, restart=None, x0=None)"
)]
#[allow(clippy::too_many_arguments)]
pub fn gmres_block_plain(
    py: Python<'_>,
    n: usize,
    indptr: PyVal<'_, '_>,
    indices: PyVal<'_, '_>,
    data: PyVal<'_, '_>,
    b: PyVal<'_, '_>,
    tol: f64,
    maxit: usize,
    restart: Option<usize>,
    x0: Option<Bound<'_, PyAny>>,
) -> PyResult<PyObject> {
    plain(
        py,
        n,
        indptr,
        indices,
        data,
        b,
        tol,
        maxit,
        restart,
        x0,
        KrylovMethod::GmresBlock,
    )
}

/// Unpreconditioned COCG on the CSC matrix ``(n, indptr, indices, data)``.
#[pyfunction]
#[pyo3(
    signature = (n, indptr, indices, data, b, tol = KRYLOV_TOL, maxit = KRYLOV_MAX_ITER, x0 = None),
    text_signature = "(n, indptr, indices, data, b, tol=1e-8, maxit=400, x0=None)"
)]
#[allow(clippy::too_many_arguments)]
pub fn cocg_plain(
    py: Python<'_>,
    n: usize,
    indptr: PyVal<'_, '_>,
    indices: PyVal<'_, '_>,
    data: PyVal<'_, '_>,
    b: PyVal<'_, '_>,
    tol: f64,
    maxit: usize,
    x0: Option<Bound<'_, PyAny>>,
) -> PyResult<PyObject> {
    plain(
        py,
        n,
        indptr,
        indices,
        data,
        b,
        tol,
        maxit,
        None,
        x0,
        KrylovMethod::Cocg,
    )
}

/// Unpreconditioned COCR on the CSC matrix ``(n, indptr, indices, data)``.
#[pyfunction]
#[pyo3(
    signature = (n, indptr, indices, data, b, tol = KRYLOV_TOL, maxit = KRYLOV_MAX_ITER, x0 = None),
    text_signature = "(n, indptr, indices, data, b, tol=1e-8, maxit=400, x0=None)"
)]
#[allow(clippy::too_many_arguments)]
pub fn cocr_plain(
    py: Python<'_>,
    n: usize,
    indptr: PyVal<'_, '_>,
    indices: PyVal<'_, '_>,
    data: PyVal<'_, '_>,
    b: PyVal<'_, '_>,
    tol: f64,
    maxit: usize,
    x0: Option<Bound<'_, PyAny>>,
) -> PyResult<PyObject> {
    plain(
        py,
        n,
        indptr,
        indices,
        data,
        b,
        tol,
        maxit,
        None,
        x0,
        KrylovMethod::Cocr,
    )
}
