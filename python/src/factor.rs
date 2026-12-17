//! Factor handles `Ldlt`, `Lu`, `Klu`, and `Auto`: one generic `Pair` over
//! `Factorization`, exposed through the shared `FactorBase` PyO3 base class.

use std::any::Any;
use std::cell::RefCell;
use std::marker::PhantomData;

use numpy::Element;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::PyClass;
use rslab::constants::{KRYLOV_MAX_ITER, KRYLOV_TOL};
use rslab::{
    BackwardError, CscMatrix, Factorization, GeneralCsc, KluSolver, KrylovSettings, LdltSolver,
    LinearOperator, LuSolver, MixedPrecision, Recycle, RecycleScalar, RefineOperator, RefinePolicy,
    RefineSystem, RslabError, Scalar, Settings,
};

use crate::common::{
    array1, array2, block, csc_bytes, csc_matrix, diagnostics_dict, heavy, index_array, map_err,
    scalar, vector, Pattern, Release, Values, C32, C64,
};
use crate::krylov::{self, KrylovMethod, Operator};

type PyVal<'a, 'py> = &'a Bound<'py, PyAny>;

pub trait Field: Scalar + Element + RecycleScalar + Default + Send + Sync + 'static {
    const DTYPE: &'static str;
    const LOW_DTYPE: Option<&'static str>;
}

impl Field for f64 {
    const DTYPE: &'static str = "float64";
    const LOW_DTYPE: Option<&'static str> = Some("float32");
}
impl Field for f32 {
    const DTYPE: &'static str = "float32";
    const LOW_DTYPE: Option<&'static str> = None;
}
impl Field for C64 {
    const DTYPE: &'static str = "complex128";
    const LOW_DTYPE: Option<&'static str> = Some("complex64");
}
impl Field for C32 {
    const DTYPE: &'static str = "complex64";
    const LOW_DTYPE: Option<&'static str> = None;
}

pub trait RecycleOps: Send {
    fn info(&self) -> (usize, usize, &'static str);
    fn clear(&mut self);
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

impl<T: Field> RecycleOps for Recycle<T> {
    fn info(&self) -> (usize, usize, &'static str) {
        (self.dim(), self.active(), T::DTYPE)
    }
    fn clear(&mut self) {
        self.clear();
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Deflation-subspace carrier for :meth:`Ldlt.gmres` / :meth:`Lu.gmres` /
/// :meth:`Klu.gmres` / :meth:`Auto.gmres`, created by ``handle.recycle(k)``.
#[pyclass(name = "Recycle", module = "rslab")]
pub struct PyRecycle {
    pub inner: RefCell<Box<dyn RecycleOps>>,
}

#[pymethods]
impl PyRecycle {
    /// Target subspace dimension.
    #[getter]
    fn k(&self) -> usize {
        self.inner.borrow().info().0
    }
    /// Deflation vectors currently held.
    #[getter]
    fn active(&self) -> usize {
        self.inner.borrow().info().1
    }
    /// Scalar field matching the handle that created this workspace.
    #[getter]
    fn dtype(&self) -> &'static str {
        self.inner.borrow().info().2
    }
    /// Drop the held vectors so the next solve starts cold.
    fn clear(&self) {
        self.inner.borrow_mut().clear();
    }
    fn __repr__(&self) -> String {
        let (k, active, dtype) = self.inner.borrow().info();
        format!("Recycle(k={k}, active={active}, dtype='{dtype}')")
    }
}

pub type AutoFactor<T> = rslab::AutoSolver<'static, T>;

pub trait OwnedCsc<T: Scalar>: LinearOperator<T> + RefineOperator<T> + Send + Sync {
    type Demoted: Send + Sync;
    fn storage_bytes(&self) -> u64;
    fn demote_matrix(&self) -> Self::Demoted;
}

impl<T: Scalar> OwnedCsc<T> for CscMatrix<T> {
    type Demoted = CscMatrix<T::Low>;
    fn storage_bytes(&self) -> u64 {
        csc_bytes(&self.col_ptr, &self.row_idx, &self.values)
    }
    fn demote_matrix(&self) -> CscMatrix<T::Low> {
        self.demoted()
    }
}

impl<T: Scalar> OwnedCsc<T> for GeneralCsc<T> {
    type Demoted = GeneralCsc<T::Low>;
    fn storage_bytes(&self) -> u64 {
        csc_bytes(&self.col_ptr, &self.row_idx, &self.values)
    }
    fn demote_matrix(&self) -> GeneralCsc<T::Low> {
        self.demoted()
    }
}

pub trait FactorMeta<T: Field>: Factorization<T> + Send + Sync {
    fn solver_bytes(&self) -> u64;
    fn factor_dtype(&self) -> &'static str {
        T::DTYPE
    }
}

impl<T: Field> FactorMeta<T> for LdltSolver<T> {
    fn solver_bytes(&self) -> u64 {
        self.heap_bytes()
    }
}
impl<T: Field> FactorMeta<T> for LuSolver<T> {
    fn solver_bytes(&self) -> u64 {
        self.heap_bytes()
    }
}
impl<T: Field> FactorMeta<T> for KluSolver<T> {
    fn solver_bytes(&self) -> u64 {
        self.heap_bytes()
    }
}
impl<T: Field> FactorMeta<T> for AutoFactor<T> {
    fn solver_bytes(&self) -> u64 {
        self.heap_bytes()
    }
}
impl<T: Field, S: FactorMeta<T::Low>> FactorMeta<T> for MixedPrecision<S>
where
    T::Low: Field,
{
    fn solver_bytes(&self) -> u64 {
        self.inner().solver_bytes()
    }
    fn factor_dtype(&self) -> &'static str {
        <T::Low as Field>::DTYPE
    }
}

pub trait MatrixRef<T: Field, S>: Send + Sync {
    type Op: LinearOperator<T> + RefineOperator<T> + Send + Sync;
    fn as_op<'a>(&'a self, solver: &'a S) -> &'a Self::Op;
    fn extra_bytes(&self) -> u64;
}

impl<T: Field, S> MatrixRef<T, S> for CscMatrix<T> {
    type Op = Self;
    fn as_op<'a>(&'a self, _: &'a S) -> &'a Self {
        self
    }
    fn extra_bytes(&self) -> u64 {
        self.storage_bytes()
    }
}

impl<T: Field, S> MatrixRef<T, S> for GeneralCsc<T> {
    type Op = Self;
    fn as_op<'a>(&'a self, _: &'a S) -> &'a Self {
        self
    }
    fn extra_bytes(&self) -> u64 {
        self.storage_bytes()
    }
}

impl<T: Field> MatrixRef<T, AutoFactor<T>> for Settings {
    type Op = GeneralCsc<T>;
    fn as_op<'a>(&'a self, solver: &'a AutoFactor<T>) -> &'a GeneralCsc<T> {
        AutoFactor::matrix(solver)
    }
    fn extra_bytes(&self) -> u64 {
        0
    }
}

pub struct Pair<T: Field, S, M> {
    pub s: S,
    pub a: M,
    _t: PhantomData<T>,
    _release: Release,
}

impl<T: Field, S, M> Pair<T, S, M> {
    pub fn new(s: S, a: M) -> Self {
        Self {
            s,
            a,
            _t: PhantomData,
            _release: Release,
        }
    }
}

fn no_twin(dtype: &str, asked: &str, twin: Option<&str>) -> PyErr {
    let hint = match twin {
        Some(t) => format!("'{dtype}' or '{t}'"),
        None => format!("'{dtype}' (it has no lower-precision twin)"),
    };
    PyValueError::new_err(format!(
        "factor_dtype '{asked}' does not fit a {dtype} matrix: use {hint}"
    ))
}

pub fn factor_maybe_mixed<T, M, Full, Low, Out>(
    py: Python<'_>,
    a: M,
    factor_dtype: Option<&str>,
    factor_full: impl FnOnce(&M) -> Result<Full, RslabError> + Send,
    factor_low: impl FnOnce(&M::Demoted) -> Result<Low, RslabError> + Send,
    wrap_full: impl FnOnce(Python<'_>, Pair<T, Full, M>) -> PyResult<Out>,
    wrap_mixed: impl FnOnce(Python<'_>, Pair<T, MixedPrecision<Low>, M>) -> PyResult<Out>,
) -> PyResult<Out>
where
    T: Field,
    T::Low: Field,
    M: OwnedCsc<T>,
    Full: FactorMeta<T>,
    Low: FactorMeta<T::Low>,
{
    if factor_dtype.is_none() || factor_dtype == Some(T::DTYPE) {
        let s = heavy(py, || factor_full(&a)).map_err(map_err)?;
        return wrap_full(py, Pair::new(s, a));
    }
    let asked = factor_dtype.unwrap();
    if T::LOW_DTYPE == Some(asked) {
        let demoted = a.demote_matrix();
        let s = heavy(py, || factor_low(&demoted)).map_err(map_err)?;
        return wrap_mixed(py, Pair::new(MixedPrecision::new(s), a));
    }
    Err(no_twin(T::DTYPE, asked, T::LOW_DTYPE))
}

fn refine_policy(
    refine: usize,
    target: Option<f64>,
    measure: &str,
    system: &str,
) -> PyResult<RefinePolicy> {
    let measure = match measure {
        "normwise" => BackwardError::Normwise,
        "componentwise" => BackwardError::Componentwise,
        other => {
            return Err(PyValueError::new_err(format!(
                "measure must be 'normwise' or 'componentwise', got '{other}'"
            )))
        }
    };
    let system = match system {
        "matrix" => RefineSystem::Matrix,
        "factored" => RefineSystem::Factored,
        other => {
            return Err(PyValueError::new_err(format!(
                "system must be 'matrix' or 'factored', got '{other}'"
            )))
        }
    };
    Ok(RefinePolicy {
        max_steps: refine,
        target: target.unwrap_or(0.0),
        measure,
        system,
    })
}

pub struct FactorStats {
    n: usize,
    factor_nnz: usize,
    n_perturbed: usize,
    held_bytes: u64,
    dtype: &'static str,
    factor_dtype: &'static str,
}

pub trait FactorOps: Send + Sync {
    fn stats(&self) -> FactorStats;
    fn perturbations(&self, py: Python<'_>) -> PyObject;
    fn diagnostics(&self, py: Python<'_>) -> PyResult<PyObject>;
    #[allow(clippy::too_many_arguments)]
    fn solve_rhs(
        &self,
        py: Python<'_>,
        b: PyVal<'_, '_>,
        many: bool,
        refine: usize,
        target: Option<f64>,
        measure: &str,
        system: &str,
    ) -> PyResult<PyObject>;
    fn solve_transpose(&self, py: Python<'_>, b: PyVal<'_, '_>) -> PyResult<PyObject>;
    fn log_det(&self, py: Python<'_>) -> PyResult<(PyObject, f64)>;
    fn det(&self, py: Python<'_>) -> PyResult<PyObject>;
    fn inverse(&self, py: Python<'_>) -> PyResult<PyObject>;
    #[allow(clippy::too_many_arguments)]
    fn krylov_solve(
        &self,
        py: Python<'_>,
        b: PyVal<'_, '_>,
        s: &KrylovSettings,
        x0: Option<PyVal<'_, '_>>,
        operator: Option<Operator<'_>>,
        method: KrylovMethod<'_>,
    ) -> PyResult<PyObject>;
    fn recycle(&self, k: usize) -> PyRecycle;
}

impl<T: Field, S: FactorMeta<T>, M: MatrixRef<T, S>> FactorOps for Pair<T, S, M> {
    fn stats(&self) -> FactorStats {
        FactorStats {
            n: Factorization::<T>::n(&self.s),
            factor_nnz: Factorization::<T>::factor_nnz(&self.s),
            n_perturbed: Factorization::<T>::n_perturbed(&self.s),
            held_bytes: self.s.solver_bytes() + self.a.extra_bytes(),
            dtype: T::DTYPE,
            factor_dtype: FactorMeta::<T>::factor_dtype(&self.s),
        }
    }

    fn perturbations(&self, py: Python<'_>) -> PyObject {
        let floors = Factorization::<T>::perturbations(&self.s);
        let rows: Vec<usize> = floors.iter().map(|f| f.row).collect();
        let cols: Vec<usize> = floors.iter().map(|f| f.col).collect();
        let deltas: Vec<T> = floors.iter().map(|f| f.delta).collect();
        (
            index_array(py, &rows),
            index_array(py, &cols),
            array1(py, deltas),
        )
            .into_py(py)
    }

    fn diagnostics(&self, py: Python<'_>) -> PyResult<PyObject> {
        diagnostics_dict(py, &Factorization::<T>::diagnostics(&self.s))
    }

    fn solve_rhs(
        &self,
        py: Python<'_>,
        b: PyVal<'_, '_>,
        many: bool,
        refine: usize,
        target: Option<f64>,
        measure: &str,
        system: &str,
    ) -> PyResult<PyObject> {
        let policy = refine_policy(refine, target, measure, system)?;
        let a = self.a.as_op(&self.s);
        if many {
            let (n, nrhs, cm) = block::<T>(b, "rhs")?;
            let x = crate::logging::run(py, || {
                if policy.max_steps > 0 {
                    self.s
                        .solve_refined_many(a, &cm, nrhs, &policy)
                        .map(|(x, _)| x)
                } else {
                    self.s.solve_many(&cm, nrhs)
                }
            })
            .map_err(map_err)?;
            array2(py, &x, n, nrhs)
        } else {
            let bvec = vector::<T>(b, "rhs")?;
            let x = crate::logging::run(py, || {
                if policy.max_steps > 0 {
                    self.s.solve_refined(a, &bvec, &policy).map(|(x, _)| x)
                } else {
                    self.s.solve(&bvec)
                }
            })
            .map_err(map_err)?;
            Ok(array1(py, x))
        }
    }

    fn solve_transpose(&self, py: Python<'_>, b: PyVal<'_, '_>) -> PyResult<PyObject> {
        let bvec = vector::<T>(b, "rhs")?;
        let x = crate::logging::run(py, || self.s.solve_transpose(&bvec)).map_err(map_err)?;
        Ok(array1(py, x))
    }

    fn log_det(&self, py: Python<'_>) -> PyResult<(PyObject, f64)> {
        let (phase, log_abs) = Factorization::<T>::log_det(&self.s).map_err(map_err)?;
        Ok((scalar(py, phase)?, log_abs))
    }

    fn det(&self, py: Python<'_>) -> PyResult<PyObject> {
        scalar(py, Factorization::<T>::det(&self.s).map_err(map_err)?)
    }

    fn inverse(&self, py: Python<'_>) -> PyResult<PyObject> {
        let n = Factorization::<T>::n(&self.s);
        let x =
            crate::logging::run(py, || Factorization::<T>::inverse(&self.s)).map_err(map_err)?;
        array2(py, &x, n, n)
    }

    fn krylov_solve(
        &self,
        py: Python<'_>,
        b: PyVal<'_, '_>,
        s: &KrylovSettings,
        x0: Option<PyVal<'_, '_>>,
        operator: Option<Operator<'_>>,
        method: KrylovMethod<'_>,
    ) -> PyResult<PyObject> {
        let ext = match operator {
            None => None,
            Some((n, indptr, indices, data)) => {
                let pat = Pattern::from_any(n, &indptr, &indices)?;
                Some(pat.operator(vector::<T>(&data, "operator data")?)?)
            }
        };
        let op: &(dyn LinearOperator<T> + Sync) = match &ext {
            Some(g) => g,
            None => self.a.as_op(&self.s),
        };
        krylov::run(py, op, &self.s, b, s, x0, method)
    }

    fn recycle(&self, k: usize) -> PyRecycle {
        PyRecycle {
            inner: RefCell::new(Box::new(Recycle::<T>::new(k))),
        }
    }
}

pub trait LdltOps: FactorOps {
    fn inertia(&self) -> (usize, usize, usize);
}

impl<T: Field> LdltOps for Pair<T, LdltSolver<T>, CscMatrix<T>> {
    fn inertia(&self) -> (usize, usize, usize) {
        let i = self.s.inertia();
        (i.positive, i.negative, i.zero)
    }
}

impl<T: Field> LdltOps for Pair<T, MixedPrecision<LdltSolver<T::Low>>, CscMatrix<T>>
where
    T::Low: Field,
{
    fn inertia(&self) -> (usize, usize, usize) {
        let i = self.s.inner().inertia();
        (i.positive, i.negative, i.zero)
    }
}

pub trait KluOps: FactorOps {
    fn n_blocks(&self) -> usize;
    fn l_factor(&self, py: Python<'_>) -> PyResult<PyObject>;
    fn u_factor(&self, py: Python<'_>) -> PyResult<PyObject>;
    fn f_part(&self, py: Python<'_>) -> PyResult<PyObject>;
    fn perm_r(&self, py: Python<'_>) -> PyObject;
    fn perm_c(&self, py: Python<'_>) -> PyObject;
    fn block_ptr(&self, py: Python<'_>) -> PyObject;
    fn row_scale(&self, py: Python<'_>) -> PyObject;
    fn refactor(&mut self, py: Python<'_>, data: PyVal<'_, '_>) -> PyResult<()>;
}

impl<T: Field> KluOps for Pair<T, KluSolver<T>, GeneralCsc<T>> {
    fn n_blocks(&self) -> usize {
        self.s.n_blocks()
    }
    fn l_factor(&self, py: Python<'_>) -> PyResult<PyObject> {
        csc_matrix(py, &self.s.l_matrix())
    }
    fn u_factor(&self, py: Python<'_>) -> PyResult<PyObject> {
        csc_matrix(py, &self.s.u_matrix())
    }
    fn f_part(&self, py: Python<'_>) -> PyResult<PyObject> {
        csc_matrix(py, &self.s.f_matrix())
    }
    fn perm_r(&self, py: Python<'_>) -> PyObject {
        index_array(py, self.s.row_perm())
    }
    fn perm_c(&self, py: Python<'_>) -> PyObject {
        index_array(py, self.s.col_perm())
    }
    fn block_ptr(&self, py: Python<'_>) -> PyObject {
        index_array(py, self.s.block_ptr())
    }
    fn row_scale(&self, py: Python<'_>) -> PyObject {
        array1(py, self.s.row_scale().to_vec())
    }
    fn refactor(&mut self, py: Python<'_>, data: PyVal<'_, '_>) -> PyResult<()> {
        let d = Values::of(py, data, &self.a.col_ptr, &self.a.row_idx, false)?
            .read_exact::<T>(self.a.values.len(), "the factored pattern")?;
        self.a.values.copy_from_slice(&d);
        let (s, a) = (&mut self.s, &self.a);
        crate::logging::run(py, || s.refactor(a)).map_err(map_err)
    }
}

pub trait AutoOps: FactorOps {
    fn backend(&self) -> &'static str;
    fn refactor(&mut self, py: Python<'_>, data: PyVal<'_, '_>) -> PyResult<()>;
}

impl<T: Field> AutoOps for Pair<T, AutoFactor<T>, Settings> {
    fn backend(&self) -> &'static str {
        match self.s.backend() {
            Some(rslab::AutoBackend::Klu) => "klu",
            Some(rslab::AutoBackend::Ldlt) => "ldlt",
            Some(rslab::AutoBackend::Lu) => "lu",
            None => "none",
        }
    }
    fn refactor(&mut self, py: Python<'_>, data: PyVal<'_, '_>) -> PyResult<()> {
        let a = self.s.matrix();
        let d = Values::of(py, data, &a.col_ptr, &a.row_idx, false)?
            .read_exact::<T>(a.values.len(), "the factored pattern")?;
        self.s.values_mut().copy_from_slice(&d);
        let (s, settings) = (&mut self.s, &self.a);
        crate::logging::run(py, || s.refactor(settings)).map_err(map_err)?;
        Ok(())
    }
}

enum FactorInner {
    Ldlt(Box<dyn LdltOps>),
    Lu(Box<dyn FactorOps>),
    Klu(Box<dyn KluOps>),
    Auto(Box<dyn AutoOps>),
}

#[pyclass(name = "_Factor", module = "rslab", subclass)]
pub struct FactorBase {
    inner: FactorInner,
}

fn make_handle<Sub: PyClass<BaseType = FactorBase>>(
    py: Python<'_>,
    inner: FactorInner,
    sub: Sub,
) -> PyResult<Py<Sub>> {
    Py::new(
        py,
        PyClassInitializer::from(FactorBase { inner }).add_subclass(sub),
    )
}

impl FactorBase {
    fn ops(&self) -> &dyn FactorOps {
        match &self.inner {
            FactorInner::Ldlt(p) => p.as_ref(),
            FactorInner::Lu(p) => p.as_ref(),
            FactorInner::Klu(p) => p.as_ref(),
            FactorInner::Auto(p) => p.as_ref(),
        }
    }

    fn as_ldlt(&self) -> &dyn LdltOps {
        match &self.inner {
            FactorInner::Ldlt(p) => p.as_ref(),
            _ => unreachable!(),
        }
    }
    fn as_klu(&self) -> &dyn KluOps {
        match &self.inner {
            FactorInner::Klu(p) => p.as_ref(),
            _ => unreachable!(),
        }
    }
    fn as_klu_mut(&mut self) -> &mut dyn KluOps {
        match &mut self.inner {
            FactorInner::Klu(p) => p.as_mut(),
            _ => unreachable!(),
        }
    }
    fn as_auto(&self) -> &dyn AutoOps {
        match &self.inner {
            FactorInner::Auto(p) => p.as_ref(),
            _ => unreachable!(),
        }
    }
    fn as_auto_mut(&mut self) -> &mut dyn AutoOps {
        match &mut self.inner {
            FactorInner::Auto(p) => p.as_mut(),
            _ => unreachable!(),
        }
    }

    fn repr_mixed(&self, name: &str) -> String {
        let s = self.ops().stats();
        format!(
            "{name}(n={}, factor_nnz={}, dtype='{}', factor_dtype='{}')",
            s.n, s.factor_nnz, s.dtype, s.factor_dtype
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_krylov(
        &self,
        py: Python<'_>,
        b: PyVal<'_, '_>,
        tol: f64,
        maxit: usize,
        restart: Option<usize>,
        x0: Option<Bound<'_, PyAny>>,
        operator: Option<Operator<'_>>,
        method: KrylovMethod<'_>,
    ) -> PyResult<PyObject> {
        self.ops().krylov_solve(
            py,
            b,
            &krylov::settings(tol, maxit, restart),
            x0.as_ref(),
            operator,
            method,
        )
    }
}

#[pymethods]
impl FactorBase {
    /// Matrix dimension ``n``.
    #[getter]
    fn n(&self) -> usize {
        self.ops().stats().n
    }

    /// Stored factor entries (the fill).
    #[getter]
    fn factor_nnz(&self) -> usize {
        self.ops().stats().factor_nnz
    }

    /// Statically perturbed pivots (nonzero only in preconditioner mode).
    #[getter]
    fn n_perturbed(&self) -> usize {
        self.ops().stats().n_perturbed
    }

    /// Pivots lifted by ``preconditioner`` as ``(rows, cols, deltas)``.
    fn perturbations(&self, py: Python<'_>) -> PyObject {
        self.ops().perturbations(py)
    }

    /// Heap bytes held on the Rust side (factor plus kept matrix copy).
    #[getter]
    fn heap_bytes(&self) -> u64 {
        self.ops().stats().held_bytes
    }

    /// NumPy dtype name of the matrix (``'float64'``, ``'float32'``, ``'complex128'`` or ``'complex64'``).
    #[getter]
    fn dtype(&self) -> &'static str {
        self.ops().stats().dtype
    }

    /// NumPy dtype name the factor is stored in (may be lower precision than :attr:`dtype`).
    #[getter]
    fn factor_dtype(&self) -> &'static str {
        self.ops().stats().factor_dtype
    }

    /// Factorization report dictionary (sizes, ``decisions``, ``numeric``, ``solves``, ``warnings``, ``estimate``, ``summary``).
    fn diagnostics(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.ops().diagnostics(py)
    }

    /// Solve ``A x = b`` for a 1-D right-hand side ``b``, with optional iterative refinement.
    #[pyo3(signature = (b, refine = 0, target = None, measure = "normwise", system = "matrix"))]
    fn solve(
        &self,
        py: Python<'_>,
        b: PyVal<'_, '_>,
        refine: usize,
        target: Option<f64>,
        measure: &str,
        system: &str,
    ) -> PyResult<PyObject> {
        self.ops()
            .solve_rhs(py, b, false, refine, target, measure, system)
    }

    /// Solve ``A^T y = b`` (plain transpose) on the same factors.
    fn solve_transpose(&self, py: Python<'_>, b: PyVal<'_, '_>) -> PyResult<PyObject> {
        self.ops().solve_transpose(py, b)
    }

    /// Solve ``A X = B`` for a 2-D ``n x nrhs`` block in one batched pass.
    #[pyo3(signature = (b, refine = 0, *, target = None, measure = "componentwise", system = "matrix"))]
    fn solve_many(
        &self,
        py: Python<'_>,
        b: PyVal<'_, '_>,
        refine: usize,
        target: Option<f64>,
        measure: &str,
        system: &str,
    ) -> PyResult<PyObject> {
        self.ops()
            .solve_rhs(py, b, true, refine, target, measure, system)
    }

    /// Determinant in log form as ``(phase, log_abs)`` with ``det(A) = phase * exp(log_abs)``.
    fn log_det(&self, py: Python<'_>) -> PyResult<(PyObject, f64)> {
        self.ops().log_det(py)
    }

    /// Determinant ``phase * exp(log_abs)`` of :meth:`log_det`.
    fn det(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.ops().det(py)
    }

    /// Dense inverse ``A^-1`` as an ``(n, n)`` ndarray.
    fn inverse(&self, py: Python<'_>) -> PyResult<PyObject> {
        self.ops().inverse(py)
    }

    /// Flexible restarted GMRES with this factor as the preconditioner.
    #[pyo3(
        signature = (b, tol = KRYLOV_TOL, maxit = KRYLOV_MAX_ITER, restart = None, x0 = None, recycle = None, operator = None),
        text_signature = "($self, b, tol=1e-8, maxit=400, restart=None, x0=None, recycle=None, operator=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn gmres(
        &self,
        py: Python<'_>,
        b: PyVal<'_, '_>,
        tol: f64,
        maxit: usize,
        restart: Option<usize>,
        x0: Option<Bound<'_, PyAny>>,
        recycle: Option<Bound<'_, PyRecycle>>,
        operator: Option<Operator<'_>>,
    ) -> PyResult<PyObject> {
        self.run_krylov(
            py,
            b,
            tol,
            maxit,
            restart,
            x0,
            operator,
            KrylovMethod::Gmres(recycle),
        )
    }

    /// Block GMRES for an ``n x nrhs`` block with this factor as the preconditioner.
    #[pyo3(
        signature = (b, tol = KRYLOV_TOL, maxit = KRYLOV_MAX_ITER, restart = None, x0 = None, operator = None),
        text_signature = "($self, b, tol=1e-8, maxit=400, restart=None, x0=None, operator=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn gmres_block(
        &self,
        py: Python<'_>,
        b: PyVal<'_, '_>,
        tol: f64,
        maxit: usize,
        restart: Option<usize>,
        x0: Option<Bound<'_, PyAny>>,
        operator: Option<Operator<'_>>,
    ) -> PyResult<PyObject> {
        self.run_krylov(
            py,
            b,
            tol,
            maxit,
            restart,
            x0,
            operator,
            KrylovMethod::GmresBlock,
        )
    }

    /// Preconditioned COCG for complex-symmetric and real symmetric operators.
    #[pyo3(
        signature = (b, tol = KRYLOV_TOL, maxit = KRYLOV_MAX_ITER, x0 = None, operator = None),
        text_signature = "($self, b, tol=1e-8, maxit=400, x0=None, operator=None)"
    )]
    fn cocg(
        &self,
        py: Python<'_>,
        b: PyVal<'_, '_>,
        tol: f64,
        maxit: usize,
        x0: Option<Bound<'_, PyAny>>,
        operator: Option<Operator<'_>>,
    ) -> PyResult<PyObject> {
        self.run_krylov(py, b, tol, maxit, None, x0, operator, KrylovMethod::Cocg)
    }

    /// Preconditioned COCR for complex-symmetric and real symmetric operators.
    #[pyo3(
        signature = (b, tol = KRYLOV_TOL, maxit = KRYLOV_MAX_ITER, x0 = None, operator = None),
        text_signature = "($self, b, tol=1e-8, maxit=400, x0=None, operator=None)"
    )]
    fn cocr(
        &self,
        py: Python<'_>,
        b: PyVal<'_, '_>,
        tol: f64,
        maxit: usize,
        x0: Option<Bound<'_, PyAny>>,
        operator: Option<Operator<'_>>,
    ) -> PyResult<PyObject> {
        self.run_krylov(py, b, tol, maxit, None, x0, operator, KrylovMethod::Cocr)
    }

    /// Create a :class:`Recycle` workspace holding up to ``k`` deflation vectors for :meth:`gmres`.
    fn recycle(&self, k: usize) -> PyRecycle {
        self.ops().recycle(k)
    }
}

/// Symmetric Bunch-Kaufman factor ``P^T A P = L D L^T``, from :func:`rslab.ldlt`
/// or :meth:`LdltSymbolic.factor`.
#[pyclass(extends = FactorBase, module = "rslab")]
pub struct Ldlt;

impl Ldlt {
    pub fn new(py: Python<'_>, ops: impl LdltOps + 'static) -> PyResult<Py<Self>> {
        make_handle(py, FactorInner::Ldlt(Box::new(ops)), Self)
    }
}

#[pymethods]
impl Ldlt {
    /// Inertia ``(n_pos, n_neg, n_zero)`` read off ``D`` (Sylvester's law).
    #[getter]
    fn inertia(slf: PyRef<'_, Self>) -> (usize, usize, usize) {
        slf.as_super().as_ldlt().inertia()
    }
    fn __repr__(slf: PyRef<'_, Self>) -> String {
        slf.as_super().repr_mixed("Ldlt")
    }
}

/// General supernodal LU factor ``P_r^T A P_c = L U``, from :func:`rslab.lu`
/// or :meth:`LuSymbolic.factor`.
#[pyclass(extends = FactorBase, module = "rslab")]
pub struct Lu;

impl Lu {
    pub fn new(py: Python<'_>, ops: impl FactorOps + 'static) -> PyResult<Py<Self>> {
        make_handle(py, FactorInner::Lu(Box::new(ops)), Self)
    }
}

#[pymethods]
impl Lu {
    fn __repr__(slf: PyRef<'_, Self>) -> String {
        slf.as_super().repr_mixed("Lu")
    }
}

/// KLU-path factor (block triangular form plus per-block Gilbert-Peierls LU),
/// from :func:`rslab.klu` or :meth:`KluSymbolic.factor`.
#[pyclass(extends = FactorBase, module = "rslab")]
pub struct Klu;

impl Klu {
    pub fn new(py: Python<'_>, ops: impl KluOps + 'static) -> PyResult<Py<Self>> {
        make_handle(py, FactorInner::Klu(Box::new(ops)), Self)
    }
}

#[pymethods]
impl Klu {
    /// Number of diagonal blocks of the block triangular form.
    #[getter]
    fn n_blocks(slf: PyRef<'_, Self>) -> usize {
        slf.as_super().as_klu().n_blocks()
    }
    /// Unit lower factor ``L`` as a SciPy ``csc_matrix`` satisfying ``(R A)[perm_r][:, perm_c] = L @ U + F``.
    #[getter(L)]
    fn l_factor(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyObject> {
        slf.as_super().as_klu().l_factor(py)
    }
    /// Upper factor ``U`` as a SciPy ``csc_matrix``; see :attr:`L`.
    #[getter(U)]
    fn u_factor(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyObject> {
        slf.as_super().as_klu().u_factor(py)
    }
    /// Off-diagonal block entries ``F`` as a SciPy ``csc_matrix``; see :attr:`L`.
    #[getter(F)]
    fn f_part(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<PyObject> {
        slf.as_super().as_klu().f_part(py)
    }
    /// Row permutation ``perm_r``; see :attr:`L`.
    #[getter]
    fn perm_r(slf: PyRef<'_, Self>, py: Python<'_>) -> PyObject {
        slf.as_super().as_klu().perm_r(py)
    }
    /// Column permutation ``perm_c``; see :attr:`L`.
    #[getter]
    fn perm_c(slf: PyRef<'_, Self>, py: Python<'_>) -> PyObject {
        slf.as_super().as_klu().perm_c(py)
    }
    /// Diagonal block boundaries (``n_blocks + 1`` entries).
    #[getter]
    fn block_ptr(slf: PyRef<'_, Self>, py: Python<'_>) -> PyObject {
        slf.as_super().as_klu().block_ptr(py)
    }
    /// Row scaling factors applied before factorization; see :attr:`L`.
    #[getter]
    fn row_scale(slf: PyRef<'_, Self>, py: Python<'_>) -> PyObject {
        slf.as_super().as_klu().row_scale(py)
    }
    /// Numeric-only refactorization with new values on the same sparsity pattern.
    fn refactor(mut slf: PyRefMut<'_, Self>, py: Python<'_>, data: PyVal<'_, '_>) -> PyResult<()> {
        slf.as_super().as_klu_mut().refactor(py, data)
    }
    fn __repr__(slf: PyRef<'_, Self>) -> String {
        let base = slf.as_super();
        let s = base.ops().stats();
        format!(
            "Klu(n={}, factor_nnz={}, n_blocks={}, dtype='{}')",
            s.n,
            s.factor_nnz,
            base.as_klu().n_blocks(),
            s.dtype
        )
    }
}

/// Factor on the automatic path (KLU, LDL^T or LU by predicted work and symmetry),
/// from :func:`rslab.auto` or :meth:`AutoSymbolic.factor`.
#[pyclass(extends = FactorBase, module = "rslab")]
pub struct Auto;

impl Auto {
    pub fn new(py: Python<'_>, ops: impl AutoOps + 'static) -> PyResult<Py<Self>> {
        make_handle(py, FactorInner::Auto(Box::new(ops)), Self)
    }
}

#[pymethods]
impl Auto {
    /// Path taken by the last factorization: ``'klu'``, ``'ldlt'`` or ``'lu'``.
    #[getter]
    fn backend(slf: PyRef<'_, Self>) -> &'static str {
        slf.as_super().as_auto().backend()
    }
    /// Factor new values on the same pattern in place.
    fn refactor(mut slf: PyRefMut<'_, Self>, py: Python<'_>, data: PyVal<'_, '_>) -> PyResult<()> {
        slf.as_super().as_auto_mut().refactor(py, data)
    }
    fn __repr__(slf: PyRef<'_, Self>) -> String {
        let base = slf.as_super();
        let s = base.ops().stats();
        format!(
            "Auto(n={}, backend='{}', factor_nnz={}, dtype='{}')",
            s.n,
            base.as_auto().backend(),
            s.factor_nnz,
            s.dtype
        )
    }
}
