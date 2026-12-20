//! Symbolic analysis handles and one-shot factor functions.

use std::sync::Arc;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3::PyClass;
use rslab::{
    CscLayout, CscMatrix, GeneralCsc, KluSymbolic, LdltSolver, LdltSymbolic, LuSolver, LuSymbolic,
    MemoryEstimate, MemoryPlan, MixedPrecision, RslabError, Settings,
};

use crate::common::{
    csc_bytes, heavy, map_err, memory_estimate_dict, memory_plan_dict, vector, with_dtype,
    with_dtype_name, Pattern, Values,
};
use crate::factor::{
    factor_maybe_mixed, reject_mixed_factor_dtype, Auto, FactorMeta, Field, Klu, Ldlt, Lu,
    OwnedCsc, Pair,
};
use crate::settings::{settings_from, PySettings};

type PyVal<'a, 'py> = &'a Bound<'py, PyAny>;
type MixedPair<T, S, M> = Pair<T, MixedPrecision<S>, M>;

trait Analysis: Sized + Send + Sync {
    type Matrix<T: Field>: Sync;
    type Factor: PyClass;
    const LOWER: bool;
    fn matrix<T: Field>(p: &Pattern, values: Vec<T>) -> PyResult<Self::Matrix<T>>;
    fn into_matrix<T: Field>(p: Pattern, values: Vec<T>) -> PyResult<Self::Matrix<T>>;
    fn analyze_matrix<T: Field>(a: &Self::Matrix<T>, opts: &Settings) -> Result<Self, RslabError>;
    fn factor_matrix<T: Field>(
        &self,
        py: Python<'_>,
        a: Self::Matrix<T>,
        opts: &Settings,
        st: &PySettings,
    ) -> PyResult<Py<Self::Factor>>
    where
        T::Low: Field;
    fn one_shot<T: Field>(
        py: Python<'_>,
        a: Self::Matrix<T>,
        opts: &Settings,
        st: &PySettings,
    ) -> PyResult<Py<Self::Factor>>
    where
        T::Low: Field;
    fn n(&self) -> usize;
    fn factor_nnz(&self) -> usize;
    fn estimate<T: Field>(&self) -> MemoryEstimate;
    fn plan<T: Field>(&self, opts: &Settings, nrhs: usize) -> MemoryPlan;
    fn bytes(&self) -> u64;
}

trait SupernodalFactor: Analysis {
    type Solver<T: Field>: FactorMeta<T>;
    fn factor_typed<T: Field>(
        &self,
        a: &Self::Matrix<T>,
        opts: &Settings,
    ) -> Result<Self::Solver<T>, RslabError>;
    fn wrap_full<T: Field>(
        py: Python<'_>,
        p: Pair<T, Self::Solver<T>, Self::Matrix<T>>,
    ) -> PyResult<Py<Self::Factor>>;
    fn wrap_mixed<T: Field>(
        py: Python<'_>,
        p: MixedPair<T, Self::Solver<T::Low>, Self::Matrix<T>>,
    ) -> PyResult<Py<Self::Factor>>
    where
        T::Low: Field;
}

fn factor_supernodal<S: SupernodalFactor, T: Field>(
    sym: Option<&S>,
    py: Python<'_>,
    a: S::Matrix<T>,
    opts: &Settings,
    st: &PySettings,
) -> PyResult<Py<S::Factor>>
where
    T::Low: Field,
    S::Matrix<T>: OwnedCsc<T, Demoted = S::Matrix<T::Low>>,
{
    factor_maybe_mixed(
        py,
        a,
        st.factor_dtype.as_deref(),
        |m| match sym {
            Some(s) => s.factor_typed(m, opts),
            None => S::analyze_matrix(m, opts)?.factor_typed(m, opts),
        },
        |m| match sym {
            Some(s) => s.factor_typed(m, opts),
            None => S::analyze_matrix(m, opts)?.factor_typed(m, opts),
        },
        S::wrap_full,
        S::wrap_mixed,
    )
}

trait SupernodalTree {
    fn n_levels(&self) -> usize;
    fn level_widths(&self) -> Vec<usize>;
    fn front_dims(&self) -> Vec<(usize, usize)>;
}

impl Analysis for LdltSymbolic {
    type Matrix<T: Field> = CscMatrix<T>;
    type Factor = Ldlt;
    const LOWER: bool = true;
    fn matrix<T: Field>(p: &Pattern, values: Vec<T>) -> PyResult<CscMatrix<T>> {
        p.csc(values)
    }
    fn into_matrix<T: Field>(p: Pattern, values: Vec<T>) -> PyResult<CscMatrix<T>> {
        p.into_csc(values)
    }
    fn analyze_matrix<T: Field>(a: &CscMatrix<T>, opts: &Settings) -> Result<Self, RslabError> {
        Self::analyze(a, opts)
    }
    fn factor_matrix<T: Field>(
        &self,
        py: Python<'_>,
        a: CscMatrix<T>,
        opts: &Settings,
        st: &PySettings,
    ) -> PyResult<Py<Ldlt>>
    where
        T::Low: Field,
    {
        factor_supernodal(Some(self), py, a, opts, st)
    }
    fn one_shot<T: Field>(
        py: Python<'_>,
        a: CscMatrix<T>,
        opts: &Settings,
        st: &PySettings,
    ) -> PyResult<Py<Ldlt>>
    where
        T::Low: Field,
    {
        factor_supernodal::<Self, T>(None, py, a, opts, st)
    }
    fn n(&self) -> usize {
        self.n()
    }
    fn factor_nnz(&self) -> usize {
        self.symbolic_factor_nnz()
    }
    fn estimate<T: Field>(&self) -> MemoryEstimate {
        self.estimate_memory::<T>()
    }
    fn plan<T: Field>(&self, opts: &Settings, nrhs: usize) -> MemoryPlan {
        self.memory_plan::<T>(opts, nrhs)
    }
    fn bytes(&self) -> u64 {
        self.heap_bytes()
    }
}

impl SupernodalFactor for LdltSymbolic {
    type Solver<T: Field> = LdltSolver<T>;
    fn factor_typed<T: Field>(
        &self,
        a: &CscMatrix<T>,
        opts: &Settings,
    ) -> Result<LdltSolver<T>, RslabError> {
        self.factor(a, opts)
    }
    fn wrap_full<T: Field>(
        py: Python<'_>,
        p: Pair<T, LdltSolver<T>, CscMatrix<T>>,
    ) -> PyResult<Py<Ldlt>> {
        Ldlt::new(py, p)
    }
    fn wrap_mixed<T: Field>(
        py: Python<'_>,
        p: MixedPair<T, LdltSolver<T::Low>, CscMatrix<T>>,
    ) -> PyResult<Py<Ldlt>>
    where
        T::Low: Field,
    {
        Ldlt::new(py, p)
    }
}

impl SupernodalTree for LdltSymbolic {
    fn n_levels(&self) -> usize {
        self.n_levels()
    }
    fn level_widths(&self) -> Vec<usize> {
        self.level_widths()
    }
    fn front_dims(&self) -> Vec<(usize, usize)> {
        self.front_dims()
    }
}

impl Analysis for LuSymbolic {
    type Matrix<T: Field> = GeneralCsc<T>;
    type Factor = Lu;
    const LOWER: bool = false;
    fn matrix<T: Field>(p: &Pattern, values: Vec<T>) -> PyResult<GeneralCsc<T>> {
        p.general(values)
    }
    fn into_matrix<T: Field>(p: Pattern, values: Vec<T>) -> PyResult<GeneralCsc<T>> {
        p.into_general(values)
    }
    fn analyze_matrix<T: Field>(a: &GeneralCsc<T>, opts: &Settings) -> Result<Self, RslabError> {
        Self::analyze(a, opts)
    }
    fn factor_matrix<T: Field>(
        &self,
        py: Python<'_>,
        a: GeneralCsc<T>,
        opts: &Settings,
        st: &PySettings,
    ) -> PyResult<Py<Lu>>
    where
        T::Low: Field,
    {
        factor_supernodal(Some(self), py, a, opts, st)
    }
    fn one_shot<T: Field>(
        py: Python<'_>,
        a: GeneralCsc<T>,
        opts: &Settings,
        st: &PySettings,
    ) -> PyResult<Py<Lu>>
    where
        T::Low: Field,
    {
        factor_supernodal::<Self, T>(None, py, a, opts, st)
    }
    fn n(&self) -> usize {
        self.n()
    }
    fn factor_nnz(&self) -> usize {
        self.symbolic_factor_nnz()
    }
    fn estimate<T: Field>(&self) -> MemoryEstimate {
        self.estimate_memory::<T>()
    }
    fn plan<T: Field>(&self, opts: &Settings, nrhs: usize) -> MemoryPlan {
        self.memory_plan::<T>(opts, nrhs)
    }
    fn bytes(&self) -> u64 {
        self.heap_bytes()
    }
}

impl SupernodalFactor for LuSymbolic {
    type Solver<T: Field> = LuSolver<T>;
    fn factor_typed<T: Field>(
        &self,
        a: &GeneralCsc<T>,
        opts: &Settings,
    ) -> Result<LuSolver<T>, RslabError> {
        self.factor(a, opts)
    }
    fn wrap_full<T: Field>(
        py: Python<'_>,
        p: Pair<T, LuSolver<T>, GeneralCsc<T>>,
    ) -> PyResult<Py<Lu>> {
        Lu::new(py, p)
    }
    fn wrap_mixed<T: Field>(
        py: Python<'_>,
        p: MixedPair<T, LuSolver<T::Low>, GeneralCsc<T>>,
    ) -> PyResult<Py<Lu>>
    where
        T::Low: Field,
    {
        Lu::new(py, p)
    }
}

impl SupernodalTree for LuSymbolic {
    fn n_levels(&self) -> usize {
        self.n_levels()
    }
    fn level_widths(&self) -> Vec<usize> {
        self.level_widths()
    }
    fn front_dims(&self) -> Vec<(usize, usize)> {
        self.front_dims()
    }
}

impl Analysis for KluSymbolic {
    type Matrix<T: Field> = GeneralCsc<T>;
    type Factor = Klu;
    const LOWER: bool = false;
    fn matrix<T: Field>(p: &Pattern, values: Vec<T>) -> PyResult<GeneralCsc<T>> {
        p.general(values)
    }
    fn into_matrix<T: Field>(p: Pattern, values: Vec<T>) -> PyResult<GeneralCsc<T>> {
        p.into_general(values)
    }
    fn analyze_matrix<T: Field>(a: &GeneralCsc<T>, opts: &Settings) -> Result<Self, RslabError> {
        Self::analyze(a, opts)
    }
    fn factor_matrix<T: Field>(
        &self,
        py: Python<'_>,
        a: GeneralCsc<T>,
        opts: &Settings,
        st: &PySettings,
    ) -> PyResult<Py<Klu>>
    where
        T::Low: Field,
    {
        factor_klu(Some(self), py, a, opts, st)
    }
    fn one_shot<T: Field>(
        py: Python<'_>,
        a: GeneralCsc<T>,
        opts: &Settings,
        st: &PySettings,
    ) -> PyResult<Py<Klu>>
    where
        T::Low: Field,
    {
        factor_klu(None, py, a, opts, st)
    }
    fn n(&self) -> usize {
        self.n()
    }
    fn factor_nnz(&self) -> usize {
        self.symbolic_factor_nnz()
    }
    fn estimate<T: Field>(&self) -> MemoryEstimate {
        self.estimate_memory::<T>()
    }
    fn plan<T: Field>(&self, opts: &Settings, nrhs: usize) -> MemoryPlan {
        self.memory_plan::<T>(opts, nrhs)
    }
    fn bytes(&self) -> u64 {
        self.heap_bytes()
    }
}

fn factor_klu<T: Field>(
    sym: Option<&KluSymbolic>,
    py: Python<'_>,
    a: GeneralCsc<T>,
    opts: &Settings,
    st: &PySettings,
) -> PyResult<Py<Klu>>
where
    T::Low: Field,
{
    reject_mixed_factor_dtype::<T>(st.factor_dtype.as_deref(), "klu")?;
    let s = heavy(py, || match sym {
        Some(sym) => sym.factor(&a, opts),
        None => KluSymbolic::analyze(&a, opts)?.factor(&a, opts),
    })
    .map_err(map_err)?;
    Klu::new(py, Pair::new(s, a))
}

struct Analyzed<S: Analysis> {
    sym: S,
    pattern: Pattern,
    settings: PySettings,
}

trait CscBuild: Sized {
    fn build<T: Field>(
        py: Python<'_>,
        pattern: Pattern,
        values: Vec<T>,
        st: PySettings,
    ) -> PyResult<Self>
    where
        T::Low: Field;
}

fn from_csc<B: CscBuild>(
    py: Python<'_>,
    n: usize,
    indptr: PyVal<'_, '_>,
    indices: PyVal<'_, '_>,
    data: PyVal<'_, '_>,
    settings: Option<PySettings>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<B> {
    let st = settings_from(settings, kwargs)?;
    let pattern = Pattern::from_any(n, indptr, indices)?;
    with_dtype!(data, |T| {
        let values = vector::<T>(data, "data")?;
        B::build(py, pattern, values, st)
    })
}

impl<S: Analysis> CscBuild for Analyzed<S> {
    fn build<T: Field>(
        py: Python<'_>,
        pattern: Pattern,
        values: Vec<T>,
        st: PySettings,
    ) -> PyResult<Self>
    where
        T::Low: Field,
    {
        let a = S::matrix::<T>(&pattern, values)?;
        let opts = st.resolved();
        let sym = heavy(py, || S::analyze_matrix(&a, &opts)).map_err(map_err)?;
        Ok(Self {
            sym,
            pattern,
            settings: st,
        })
    }
}

impl<S: Analysis> Analyzed<S> {
    fn factor(
        &self,
        py: Python<'_>,
        data: PyVal<'_, '_>,
        settings: Option<PySettings>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Py<S::Factor>> {
        let st = settings_from(
            Some(settings.unwrap_or_else(|| self.settings.clone())),
            kwargs,
        )?;
        let opts = st.resolved();
        let p = &self.pattern;
        let values = Values::of(py, data, &p.col_ptr, &p.row_idx, S::LOWER)?;
        with_dtype!(values.data(), |T| {
            let a = S::matrix::<T>(p, values.read()?)?;
            self.sym.factor_matrix(py, a, &opts, &st)
        })
    }
}

struct OneShot<S: Analysis>(Py<S::Factor>);

impl<S: Analysis> CscBuild for OneShot<S> {
    fn build<T: Field>(
        py: Python<'_>,
        pattern: Pattern,
        values: Vec<T>,
        st: PySettings,
    ) -> PyResult<Self>
    where
        T::Low: Field,
    {
        let opts = st.resolved();
        let a = S::into_matrix::<T>(pattern, values)?;
        Ok(Self(S::one_shot::<T>(py, a, &opts, &st)?))
    }
}

fn factor_one_shot<S: Analysis>(
    py: Python<'_>,
    n: usize,
    indptr: PyVal<'_, '_>,
    indices: PyVal<'_, '_>,
    data: PyVal<'_, '_>,
    settings: Option<PySettings>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<S::Factor>> {
    Ok(from_csc::<OneShot<S>>(py, n, indptr, indices, data, settings, kwargs)?.0)
}

struct SymbolicStats {
    n: usize,
    factor_nnz: usize,
    heap_bytes: u64,
    settings: PySettings,
}

trait SymbolicOps: Send + Sync {
    fn stats(&self) -> SymbolicStats;
    fn estimate_memory(&self, py: Python<'_>, dtype: &str) -> PyResult<PyObject>;
    fn memory_plan(
        &self,
        py: Python<'_>,
        dtype: &str,
        nrhs: usize,
        settings: Option<PySettings>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyObject>;
    fn factor_py(
        &self,
        py: Python<'_>,
        data: PyVal<'_, '_>,
        settings: Option<PySettings>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyObject>;
}

impl<S: Analysis> SymbolicOps for Analyzed<S> {
    fn stats(&self) -> SymbolicStats {
        let p = &self.pattern;
        SymbolicStats {
            n: self.sym.n(),
            factor_nnz: self.sym.factor_nnz(),
            heap_bytes: self.sym.bytes() + csc_bytes(&p.col_ptr, &p.row_idx, &Vec::<u8>::new()),
            settings: self.settings.clone(),
        }
    }
    fn estimate_memory(&self, py: Python<'_>, dtype: &str) -> PyResult<PyObject> {
        let e = with_dtype_name!(dtype, |T| self.sym.estimate::<T>())?;
        memory_estimate_dict(py, &e)
    }
    fn memory_plan(
        &self,
        py: Python<'_>,
        dtype: &str,
        nrhs: usize,
        settings: Option<PySettings>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyObject> {
        let st = settings_from(
            Some(settings.unwrap_or_else(|| self.settings.clone())),
            kwargs,
        )?;
        let (sym, opts) = (&self.sym, st.resolved());
        let (plan, vb) = with_dtype_name!(dtype, |T| (
            heavy(py, || sym.plan::<T>(&opts, nrhs)),
            std::mem::size_of::<T>()
        ))?;
        memory_plan_dict(py, plan, self.pattern.n, Some(&self.pattern), vb)
    }
    fn factor_py(
        &self,
        py: Python<'_>,
        data: PyVal<'_, '_>,
        settings: Option<PySettings>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyObject> {
        Ok(self.factor(py, data, settings, kwargs)?.into_any())
    }
}

enum SymbolicInner {
    Ldlt(Box<Analyzed<LdltSymbolic>>),
    Lu(Box<Analyzed<LuSymbolic>>),
    Klu(Box<Analyzed<KluSymbolic>>),
}

#[pyclass(name = "_Symbolic", module = "rslab", subclass)]
pub struct PySymbolicBase {
    inner: SymbolicInner,
}

impl PySymbolicBase {
    fn ops(&self) -> &dyn SymbolicOps {
        match &self.inner {
            SymbolicInner::Ldlt(a) => a.as_ref(),
            SymbolicInner::Lu(a) => a.as_ref(),
            SymbolicInner::Klu(a) => a.as_ref(),
        }
    }
    fn as_tree(&self) -> &dyn SupernodalTree {
        match &self.inner {
            SymbolicInner::Ldlt(a) => &a.sym,
            SymbolicInner::Lu(a) => &a.sym,
            SymbolicInner::Klu(_) => unreachable!(),
        }
    }
    fn as_klu(&self) -> &KluSymbolic {
        match &self.inner {
            SymbolicInner::Klu(a) => &a.sym,
            _ => unreachable!(),
        }
    }
    fn repr_supernodal(&self, name: &str) -> String {
        let s = self.ops().stats();
        format!(
            "{name}(n={}, factor_nnz={}, n_levels={})",
            s.n,
            s.factor_nnz,
            self.as_tree().n_levels()
        )
    }
}

#[pymethods]
impl PySymbolicBase {
    /// Matrix dimension ``n``.
    #[getter]
    fn n(&self) -> usize {
        self.ops().stats().n
    }
    /// Predicted factor entries.
    #[getter]
    fn factor_nnz(&self) -> usize {
        self.ops().stats().factor_nnz
    }
    /// Heap bytes held on the Rust side, including the stored pattern.
    #[getter]
    fn heap_bytes(&self) -> u64 {
        self.ops().stats().heap_bytes
    }
    /// Analysis settings used as defaults for :meth:`factor`.
    #[getter]
    fn settings(&self) -> PySettings {
        self.ops().stats().settings
    }
    /// A-priori memory and work estimate for a factor in ``dtype``.
    #[pyo3(signature = (dtype = "float64"))]
    fn estimate_memory(&self, py: Python<'_>, dtype: &str) -> PyResult<PyObject> {
        self.ops().estimate_memory(py, dtype)
    }
    /// Predicted heap budget (``peak_bytes``, ``resident_bytes``, and parts) for a factorization and solve.
    #[pyo3(signature = (dtype = "float64", nrhs = 1, settings = None, **kwargs))]
    fn memory_plan(
        &self,
        py: Python<'_>,
        dtype: &str,
        nrhs: usize,
        settings: Option<PySettings>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyObject> {
        self.ops().memory_plan(py, dtype, nrhs, settings, kwargs)
    }
    /// Numeric factorization of new values (SciPy matrix or CSC value array) on the analyzed pattern.
    #[pyo3(signature = (data, settings = None, **kwargs))]
    fn factor(
        &self,
        py: Python<'_>,
        data: PyVal<'_, '_>,
        settings: Option<PySettings>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyObject> {
        self.ops().factor_py(py, data, settings, kwargs)
    }
}

#[pyclass(name = "_SupernodalSymbolic", module = "rslab", extends = PySymbolicBase, subclass)]
pub struct PySupernodalSymbolic;

#[pymethods]
impl PySupernodalSymbolic {
    /// Levels of the supernodal elimination tree.
    #[getter]
    fn n_levels(slf: PyRef<'_, Self>) -> usize {
        slf.as_super().as_tree().n_levels()
    }
    /// Supernodes per tree level, root level first.
    #[getter]
    fn level_widths(slf: PyRef<'_, Self>) -> Vec<usize> {
        slf.as_super().as_tree().level_widths()
    }
    /// ``(columns, rows)`` of every front.
    #[getter]
    fn front_dims(slf: PyRef<'_, Self>) -> Vec<(usize, usize)> {
        slf.as_super().as_tree().front_dims()
    }
}

/// Analysis of a symmetric pattern for the LDL^T path, from :func:`rslab.analyze` with ``path='ldlt'``.
#[pyclass(name = "LdltSymbolic", module = "rslab", extends = PySupernodalSymbolic)]
pub struct PyLdltSymbolic;

#[pymethods]
impl PyLdltSymbolic {
    fn __repr__(slf: PyRef<'_, Self>) -> String {
        slf.into_super().as_super().repr_supernodal("LdltSymbolic")
    }
}

/// Analysis of a general pattern for the supernodal LU path, from :func:`rslab.analyze` with ``path='lu'``.
#[pyclass(name = "LuSymbolic", module = "rslab", extends = PySupernodalSymbolic)]
pub struct PyLuSymbolic;

#[pymethods]
impl PyLuSymbolic {
    fn __repr__(slf: PyRef<'_, Self>) -> String {
        slf.into_super().as_super().repr_supernodal("LuSymbolic")
    }
}

/// Analysis of a general pattern for the KLU path, from :func:`rslab.analyze` with ``path='klu'``.
#[pyclass(name = "KluSymbolic", module = "rslab", extends = PySymbolicBase)]
pub struct PyKluSymbolic;

#[pymethods]
impl PyKluSymbolic {
    /// Number of diagonal blocks of the block triangular form.
    #[getter]
    fn n_blocks(slf: PyRef<'_, Self>) -> usize {
        slf.as_super().as_klu().n_blocks()
    }
    /// Dimension of the largest diagonal block.
    #[getter]
    fn max_block_size(slf: PyRef<'_, Self>) -> usize {
        slf.as_super().as_klu().max_block_size()
    }
    /// Block boundaries in the permuted order (``n_blocks + 1`` entries).
    #[getter]
    fn block_ptr(slf: PyRef<'_, Self>) -> Vec<usize> {
        slf.as_super().as_klu().block_ptr().to_vec()
    }
    fn __repr__(slf: PyRef<'_, Self>) -> String {
        let base = slf.as_super();
        let s = base.ops().stats();
        format!(
            "KluSymbolic(n={}, n_blocks={}, factor_nnz={})",
            s.n,
            base.as_klu().n_blocks(),
            s.factor_nnz
        )
    }
}

/// Pattern analyzed for the automatic path, from :func:`rslab.analyze` with ``path='auto'``.
#[pyclass(name = "AutoSymbolic", module = "rslab")]
pub struct PyAutoSymbolic {
    sym: Arc<rslab::AutoSymbolic>,
    settings: PySettings,
}

impl CscBuild for PyAutoSymbolic {
    fn build<T: Field>(
        py: Python<'_>,
        pattern: Pattern,
        values: Vec<T>,
        st: PySettings,
    ) -> PyResult<Self>
    where
        T::Low: Field,
    {
        let a = pattern.into_general::<T>(values)?;
        let opts = st.resolved();
        let sym = heavy(py, || {
            rslab::AutoSymbolic::analyze(CscLayout::of(&a)?, &a.values, &opts)
        })
        .map_err(map_err)?;
        Ok(Self {
            sym: Arc::new(sym),
            settings: st,
        })
    }
}

impl CscBuild for Py<Auto> {
    fn build<T: Field>(
        py: Python<'_>,
        pattern: Pattern,
        values: Vec<T>,
        st: PySettings,
    ) -> PyResult<Self>
    where
        T::Low: Field,
    {
        reject_mixed_factor_dtype::<T>(st.factor_dtype.as_deref(), "auto")?;
        let a = pattern.into_general::<T>(values)?;
        let opts = st.resolved();
        let s = heavy(py, || rslab::AutoSolver::<T>::factor(&a, &opts)).map_err(map_err)?;
        Auto::new(py, Pair::new(s, opts))
    }
}

#[pymethods]
impl PyAutoSymbolic {
    /// Matrix dimension ``n``.
    #[getter]
    fn n(&self) -> usize {
        self.sym.n()
    }
    /// Path family selected by predicted work: ``'dense'``, ``'klu'`` or ``'supernodal'``.
    #[getter]
    fn route(&self) -> &'static str {
        if self.sym.is_dense() == Some(true) {
            "dense"
        } else if self.sym.is_supernodal() == Some(true) {
            "supernodal"
        } else {
            "klu"
        }
    }
    /// Heap bytes held on the Rust side, including the stored pattern.
    #[getter]
    fn heap_bytes(&self) -> u64 {
        self.sym.heap_bytes()
    }
    /// Predicted heap budget for a factorization and solve on the automatic path.
    #[pyo3(signature = (dtype = "float64", nrhs = 1, settings = None, **kwargs))]
    fn memory_plan(
        &self,
        py: Python<'_>,
        dtype: &str,
        nrhs: usize,
        settings: Option<PySettings>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyObject> {
        let st = settings_from(
            Some(settings.unwrap_or_else(|| self.settings.clone())),
            kwargs,
        )?;
        let opts = st.resolved();
        let (plan, vb) = with_dtype_name!(dtype, |T| (
            heavy(py, || self.sym.memory_plan::<T>(&opts, nrhs)),
            std::mem::size_of::<T>()
        ))?;
        let plan =
            plan.ok_or_else(|| PyRuntimeError::new_err("the pattern is not analyzed yet"))?;
        memory_plan_dict(py, plan, self.sym.n(), None, vb)
    }
    /// Numeric factorization of ``data`` (SciPy matrix or CSC value array) on the analyzed pattern.
    fn factor(&self, py: Python<'_>, data: PyVal<'_, '_>) -> PyResult<Py<Auto>> {
        let layout = self.sym.layout();
        let values = Values::of(py, data, layout.col_ptr(), layout.row_idx(), false)?;
        with_dtype!(values.data(), |T| {
            reject_mixed_factor_dtype::<T>(self.settings.factor_dtype.as_deref(), "auto")?;
            let d = values.read_exact::<T>(layout.nnz(), "the pattern")?;
            let mut s = rslab::AutoSolver::<T>::new(self.sym.clone());
            s.values_mut().copy_from_slice(&d);
            let opts = self.settings.resolved();
            heavy(py, || s.refactor(&opts)).map_err(map_err)?;
            Auto::new(py, Pair::new(s, opts))
        })
    }
    fn __repr__(&self) -> String {
        format!("AutoSymbolic(n={}, route='{}')", self.n(), self.route())
    }
}

fn new_supernodal<S: Analysis, Sub: PyClass<BaseType = PySupernodalSymbolic>>(
    py: Python<'_>,
    a: Analyzed<S>,
    wrap: fn(Box<Analyzed<S>>) -> SymbolicInner,
    sub: Sub,
) -> PyResult<Py<Sub>> {
    Py::new(
        py,
        PyClassInitializer::from(PySymbolicBase {
            inner: wrap(Box::new(a)),
        })
        .add_subclass(PySupernodalSymbolic)
        .add_subclass(sub),
    )
}

impl CscBuild for Py<PyLdltSymbolic> {
    fn build<T: Field>(
        py: Python<'_>,
        pattern: Pattern,
        values: Vec<T>,
        st: PySettings,
    ) -> PyResult<Self>
    where
        T::Low: Field,
    {
        new_supernodal(
            py,
            Analyzed::build(py, pattern, values, st)?,
            SymbolicInner::Ldlt,
            PyLdltSymbolic,
        )
    }
}

impl CscBuild for Py<PyLuSymbolic> {
    fn build<T: Field>(
        py: Python<'_>,
        pattern: Pattern,
        values: Vec<T>,
        st: PySettings,
    ) -> PyResult<Self>
    where
        T::Low: Field,
    {
        new_supernodal(
            py,
            Analyzed::build(py, pattern, values, st)?,
            SymbolicInner::Lu,
            PyLuSymbolic,
        )
    }
}

impl CscBuild for Py<PyKluSymbolic> {
    fn build<T: Field>(
        py: Python<'_>,
        pattern: Pattern,
        values: Vec<T>,
        st: PySettings,
    ) -> PyResult<Self>
    where
        T::Low: Field,
    {
        let a = Box::new(Analyzed::build(py, pattern, values, st)?);
        Py::new(
            py,
            PyClassInitializer::from(PySymbolicBase {
                inner: SymbolicInner::Klu(a),
            })
            .add_subclass(PyKluSymbolic),
        )
    }
}

/// Analyze the lower-triangle CSC pattern ``(n, indptr, indices, data)`` for the LDL^T path.
#[pyfunction]
#[pyo3(signature = (n, indptr, indices, data, settings = None, **kwargs))]
pub fn analyze_ldlt(
    py: Python<'_>,
    n: usize,
    indptr: PyVal<'_, '_>,
    indices: PyVal<'_, '_>,
    data: PyVal<'_, '_>,
    settings: Option<PySettings>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyLdltSymbolic>> {
    from_csc(py, n, indptr, indices, data, settings, kwargs)
}

/// Analyze and factor on the LDL^T path in one step.
#[pyfunction]
#[pyo3(signature = (n, indptr, indices, data, settings = None, **kwargs))]
pub fn ldlt_factor(
    py: Python<'_>,
    n: usize,
    indptr: PyVal<'_, '_>,
    indices: PyVal<'_, '_>,
    data: PyVal<'_, '_>,
    settings: Option<PySettings>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<Ldlt>> {
    factor_one_shot::<LdltSymbolic>(py, n, indptr, indices, data, settings, kwargs)
}

/// Analyze the CSC pattern ``(n, indptr, indices, data)`` for the LU path.
#[pyfunction]
#[pyo3(signature = (n, indptr, indices, data, settings = None, **kwargs))]
pub fn analyze_lu(
    py: Python<'_>,
    n: usize,
    indptr: PyVal<'_, '_>,
    indices: PyVal<'_, '_>,
    data: PyVal<'_, '_>,
    settings: Option<PySettings>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyLuSymbolic>> {
    from_csc(py, n, indptr, indices, data, settings, kwargs)
}

/// Analyze and factor on the LU path in one step.
#[pyfunction]
#[pyo3(signature = (n, indptr, indices, data, settings = None, **kwargs))]
pub fn lu_factor(
    py: Python<'_>,
    n: usize,
    indptr: PyVal<'_, '_>,
    indices: PyVal<'_, '_>,
    data: PyVal<'_, '_>,
    settings: Option<PySettings>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<Lu>> {
    factor_one_shot::<LuSymbolic>(py, n, indptr, indices, data, settings, kwargs)
}

/// Analyze the CSC pattern ``(n, indptr, indices, data)`` for the KLU path.
#[pyfunction]
#[pyo3(signature = (n, indptr, indices, data, settings = None, **kwargs))]
pub fn analyze_klu(
    py: Python<'_>,
    n: usize,
    indptr: PyVal<'_, '_>,
    indices: PyVal<'_, '_>,
    data: PyVal<'_, '_>,
    settings: Option<PySettings>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyKluSymbolic>> {
    from_csc(py, n, indptr, indices, data, settings, kwargs)
}

/// Analyze and factor on the KLU path in one step.
#[pyfunction]
#[pyo3(signature = (n, indptr, indices, data, settings = None, **kwargs))]
pub fn klu_factor(
    py: Python<'_>,
    n: usize,
    indptr: PyVal<'_, '_>,
    indices: PyVal<'_, '_>,
    data: PyVal<'_, '_>,
    settings: Option<PySettings>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<Klu>> {
    factor_one_shot::<KluSymbolic>(py, n, indptr, indices, data, settings, kwargs)
}

/// Analyze the CSC pattern ``(n, indptr, indices, data)`` for the automatic path.
#[pyfunction]
#[pyo3(signature = (n, indptr, indices, data, settings = None, **kwargs))]
pub fn analyze_auto(
    py: Python<'_>,
    n: usize,
    indptr: PyVal<'_, '_>,
    indices: PyVal<'_, '_>,
    data: PyVal<'_, '_>,
    settings: Option<PySettings>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyAutoSymbolic> {
    from_csc(py, n, indptr, indices, data, settings, kwargs)
}

/// One-shot factorization of ``(n, indptr, indices, data)`` on the automatic path.
#[pyfunction]
#[pyo3(signature = (n, indptr, indices, data, settings = None, **kwargs))]
pub fn auto_factor(
    py: Python<'_>,
    n: usize,
    indptr: PyVal<'_, '_>,
    indices: PyVal<'_, '_>,
    data: PyVal<'_, '_>,
    settings: Option<PySettings>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<Auto>> {
    from_csc(py, n, indptr, indices, data, settings, kwargs)
}
