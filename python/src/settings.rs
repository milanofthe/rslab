//! Factorization settings as Python objects: `Settings` (wrapping the
//! core's `Settings` of every path), and the `Interrupt` cancellation flag
//! it can carry.
//!
//! Every setting is a keyword argument of the constructor; the same keywords
//! are accepted by the factor functions (`rslab.ldlt(A, ordering="metis")`),
//! which build a `Settings` from them. Parsing strings into the core enums
//! happens here and nowhere else.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rslab::{OrderingMethod, ScalingStrategy, Settings, ZeroPivotAction};

/// A caller-owned cancellation flag for a running factorization.
///
/// Pass it as ``interrupt=`` to :class:`Settings` (or
/// as a keyword to the factor functions). The numeric phase polls the flag at
/// supernode and panel boundaries and stops with ``RuntimeError("interrupted")``
/// once :meth:`cancel` was called, typically from another thread while the
/// factorization runs with the GIL released. :meth:`reset` re-arms the flag.
///
/// Example
/// -------
/// .. code-block:: python
///
///     stop = rslab.Interrupt()
///     threading.Timer(2.0, stop.cancel).start()      # give up after 2 s
///     f = rslab.lu(A, interrupt=stop)
#[pyclass(name = "Interrupt", module = "rslab")]
#[derive(Clone)]
pub struct PyInterrupt {
    pub flag: Arc<AtomicBool>,
}

#[pymethods]
impl PyInterrupt {
    #[new]
    fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Request cancellation of the factorization(s) carrying this flag.
    fn cancel(&self) {
        self.flag.store(true, Ordering::Relaxed);
    }

    /// Clear the flag so later factorizations run to completion again.
    fn reset(&self) {
        self.flag.store(false, Ordering::Relaxed);
    }

    /// ``True`` once :meth:`cancel` was called and not yet :meth:`reset`.
    #[getter]
    fn is_set(&self) -> bool {
        self.flag.load(Ordering::Relaxed)
    }

    fn __repr__(&self) -> String {
        format!("Interrupt(is_set={})", self.is_set())
    }
}

fn bad(key: &str, expected: &str, got: &Bound<'_, PyAny>) -> PyErr {
    PyValueError::new_err(format!("{key} must be {expected}, got {got:?}"))
}

fn lower(key: &str, v: &Bound<'_, PyAny>) -> PyResult<String> {
    v.extract::<String>()
        .map(|s| s.to_ascii_lowercase())
        .map_err(|_| bad(key, "a string", v))
}

pub fn parse_ordering(s: &str) -> PyResult<OrderingMethod> {
    Ok(match s {
        "auto" => OrderingMethod::Auto,
        "amd" => OrderingMethod::Amd,
        "amf" => OrderingMethod::Amf,
        "metis" | "metisnd" | "metis_nd" | "nd" => OrderingMethod::MetisND,
        "rcm" => OrderingMethod::Rcm,
        other => {
            return Err(PyValueError::new_err(format!(
                "ordering must be 'auto', 'amd', 'amf', 'metis' or 'rcm', got '{other}'"
            )))
        }
    })
}

fn ordering_name(o: &OrderingMethod) -> &'static str {
    match o {
        OrderingMethod::Auto => "auto",
        OrderingMethod::Amd => "amd",
        OrderingMethod::Amf => "amf",
        OrderingMethod::MetisND => "metis",
        OrderingMethod::Rcm => "rcm",
    }
}

pub fn parse_scaling(s: &str) -> PyResult<ScalingStrategy> {
    Ok(match s {
        "inf_norm" | "infnorm" | "ruiz" => ScalingStrategy::InfNorm,
        "one_pass" | "one_pass_inf_norm" | "default" => ScalingStrategy::OnePassInfNorm,
        "mc64" | "mc64_symmetric" => ScalingStrategy::Mc64Symmetric,
        "row_max" | "rowmax" => ScalingStrategy::RowMax,
        "identity" | "none" | "off" => ScalingStrategy::Identity,
        other => {
            return Err(PyValueError::new_err(format!(
                "scaling must be 'inf_norm', 'one_pass', 'mc64', 'row_max' or 'identity', got \
                 '{other}'"
            )))
        }
    })
}

fn scaling_name(s: &ScalingStrategy) -> &'static str {
    match s {
        ScalingStrategy::InfNorm => "inf_norm",
        ScalingStrategy::OnePassInfNorm => "one_pass",
        ScalingStrategy::Mc64Symmetric => "mc64",
        ScalingStrategy::RowMax => "row_max",
        ScalingStrategy::Identity => "identity",
        ScalingStrategy::External(_) => "external",
    }
}

/// Settings of the KLU, LU and LDL^T paths and of the automatic route
/// between them.
///
/// Wraps the core's ``Settings``. Construct it from keyword arguments
/// (``rslab.Settings(ordering="metis", pivot_threshold=0.5)``) and pass it as
/// ``settings=`` to the factor and analysis functions, or give the same
/// keywords to those functions directly. Unknown keywords raise
/// ``TypeError``; invalid values ``ValueError``. An option a path does not
/// read is reported in ``diagnostics()['warnings']``. :meth:`to_dict` lists
/// the values.
///
/// Parameters
/// ----------
/// ordering : {'auto', 'amd', 'amf', 'metis', 'rcm'}, optional
///     Fill-reducing ordering of the supernodal paths. ``'auto'`` (default)
///     races the orderings on the exact size of their factors: minimum
///     degree, minimum fill and the band reducer always, nested dissection
///     on large systems (with a seed ensemble under ``nd_ensemble``). An
///     explicit value analyzes with exactly that ordering, ``'metis'`` being
///     one nested-dissection run. KLU orders each block of its block
///     triangular form by minimum degree (see ``klu_contest``). The ordering
///     used is reported in ``diagnostics()['decisions']``.
/// nd_ensemble : bool, default False
///     Keep the best of several nested-dissection seeds on heavy
///     factorizations: up to a few percent less fill for more dissections in
///     the analysis. Pays over long sweeps that refactor one analysis.
/// klu_contest : bool, default False
///     On the KLU path, order every block with minimum fill as well and keep
///     per block the order that the first factorization shows the
///     refactorization to read with fewer memory accesses: a faster
///     refactorization and solve where minimum fill wins, for a second
///     ordering in the analysis and a second factorization of these blocks
///     in the first factorization. Pays over long sweeps that refactor one
///     analysis.
/// pivot_threshold : float, optional
///     Threshold partial pivoting of KLU and of the LU path in ``[0, 1]``:
///     the diagonal stays the pivot unless it is below ``pivot_threshold``
///     times the largest entry of its column (``1.0`` is full partial
///     pivoting). ``None`` (default) takes the path's own, ``1e-3`` on KLU
///     and ``0.1`` on LU. The LDL^T path pivots by Bunch-Kaufman.
/// delayed_pivots : bool, default False
///     Delayed pivoting of the LU path: a column none of whose fully-summed
///     rows passes the threshold over the whole column moves to the parent
///     front, and the analysis matches rows on every column (MC64). Where
///     the delays would grow the factor past their allowance, the factor is
///     computed without them and a warning says so.
///     ``diagnostics()["numeric"]["delayed"]`` and ``["forced"]`` count the
///     delayed pivots and those that failed the threshold and stayed.
/// scaling : {'one_pass', 'inf_norm', 'mc64', 'row_max', 'identity'} or array, optional
///     Equilibration before the factorization. ``None`` (default) takes the
///     path's own, ``'row_max'`` on KLU and ``'one_pass'`` on LU and LDL^T.
///     KLU divides every row by its largest entry (``'row_max'``) or does
///     not scale (``'identity'``). LU scales two-sided, ``diag(r) A
///     diag(c)``, in one step (``'one_pass'``), iterated until every row and
///     column maximum is one (``'inf_norm'``) or not at all
///     (``'identity'``), and under its row matching by the matching's own
///     scaling. LDL^T scales symmetrically, ``diag(s) A diag(s)``, by a
///     named strategy other than ``'row_max'`` or by a float array ``s`` of
///     length ``n``.
/// matching : bool, default True
///     Maximum-product row matching (MC64): on KLU the transversal of the
///     block triangular form, on LU the row permutation where a diagonal
///     entry is negligible.
/// symmetry_tol : float, default 0
///     The tolerance of the value-symmetry test with which the automatic
///     route takes LDL^T: ``|a_ij - a_ji| <= symmetry_tol * max|a|``.
/// preconditioner : float, optional
///     Static-pivot floor of the supernodal paths: a pivot with magnitude
///     below it is lifted to it, so the factorization never fails and
///     produces the factor of a nearby ``A + E``. Recover accuracy with
///     ``solve(b, refine=k)``, or solve ``A + E`` itself to working accuracy
///     with ``solve(b, refine=k, system='factored')``. The floor applies to
///     the equilibrated matrix (entries of order one): ``1e-8`` (about
///     ``sqrt(eps)``) lifts only pivots that vanish to working precision; a
///     larger floor also lifts genuine small pivots (those of the charge
///     block of a saddle system lie at 1e-8 to 1e-6).
///     ``diagnostics()["numeric"]["min_pivot"]`` shows the smallest one.
/// force_accept : bool, default False
///     In exact mode, accept tiny pivots instead of raising on rank
///     deficiency. Ignored when ``preconditioner`` is set.
/// factor_dtype : str or dtype, optional
///     Store the factor in the lower-precision twin of the matrix's dtype
///     (``'float32'`` for float64, ``'complex64'`` for complex128): half the
///     factor memory, single-precision kernels. The handle keeps the matrix
///     in its own precision, so ``solve(b, refine=k)`` and the Krylov
///     methods reach its accuracy. LDL^T and LU paths; ``None`` factors in
///     the matrix's dtype.
/// interrupt : Interrupt, optional
///     A cancellation flag polled by the numeric phase.
#[pyclass(name = "Settings", module = "rslab")]
#[derive(Clone, Default)]
pub struct PySettings {
    pub inner: Settings,
    preconditioner: Option<f64>,
    force_accept: bool,
    interrupt: Option<PyInterrupt>,
    /// The field the factor is stored in, when not the matrix's own.
    pub factor_dtype: Option<String>,
}

impl PySettings {
    fn apply(&mut self, key: &str, v: &Bound<'_, PyAny>) -> PyResult<()> {
        let flag = |v: &Bound<'_, PyAny>| v.extract::<bool>().map_err(|_| bad(key, "a bool", v));
        let float = |v: &Bound<'_, PyAny>| v.extract::<f64>().map_err(|_| bad(key, "a float", v));
        let o = &mut self.inner;
        match key {
            "ordering" => o.ordering.method = parse_ordering(&lower(key, v)?)?,
            "nd_ensemble" => o.ordering.ensemble = flag(v)?,
            "klu_contest" => o.ordering.contest = flag(v)?,
            "pivot_threshold" => o.pivoting.threshold = Some(float(v)?.clamp(0.0, 1.0)),
            "delayed_pivots" => o.pivoting.delayed = flag(v)?,
            "matching" => o.matching = flag(v)?,
            "symmetry_tol" => o.symmetry_tol = float(v)?,
            "preconditioner" => {
                let floor = float(v)?;
                self.preconditioner = Some(floor);
                o.pivoting.on_zero_pivot = ZeroPivotAction::PerturbToEps { abs_floor: floor };
            }
            "force_accept" => self.force_accept = flag(v)?,
            "factor_dtype" => {
                let name: String = v
                    .py()
                    .import_bound("numpy")?
                    .call_method1("dtype", (v,))
                    .and_then(|d| d.getattr("name"))
                    .and_then(|n| n.extract())
                    .map_err(|_| bad(key, "a dtype ('float32', 'complex64', ...)", v))?;
                crate::common::scalar_kind(&name)?;
                self.factor_dtype = Some(name);
            }
            "scaling" => {
                o.scaling = Some(if let Ok(name) = v.extract::<String>() {
                    parse_scaling(&name.to_lowercase())?
                } else if let Ok(arr) = v.extract::<numpy::PyReadonlyArray1<f64>>() {
                    ScalingStrategy::External(arr.as_slice()?.to_vec())
                } else {
                    return Err(bad(key, "a scaling name or a float array of length n", v));
                });
            }
            "interrupt" => {
                let flag: PyInterrupt =
                    v.extract().map_err(|_| bad(key, "an rslab.Interrupt", v))?;
                o.interrupt = Some(flag.flag.clone());
                self.interrupt = Some(flag);
            }
            other => {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "unknown setting '{other}'"
                )))
            }
        }
        Ok(())
    }

    /// The core settings with the exact-mode pivot policy resolved.
    pub fn resolved(&self) -> Settings {
        let mut o = self.inner.clone();
        if self.force_accept && self.preconditioner.is_none() {
            o.pivoting.on_zero_pivot = ZeroPivotAction::ForceAccept;
        }
        o
    }
}

#[pymethods]
impl PySettings {
    /// Build from a keyword dictionary; `None` values keep the default.
    #[new]
    #[pyo3(signature = (**kwargs))]
    pub fn from_kwargs(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut s = Self::default();
        if let Some(kw) = kwargs {
            for (k, v) in kw.iter() {
                let key: String = k.extract()?;
                if !v.is_none() {
                    s.apply(&key, &v)?;
                }
            }
        }
        Ok(s)
    }

    /// The settings as a plain dictionary, one key per keyword argument.
    fn to_dict(&self, py: Python<'_>) -> PyResult<PyObject> {
        let o = &self.inner;
        let d = PyDict::new_bound(py);
        d.set_item("ordering", ordering_name(&o.ordering.method))?;
        d.set_item("nd_ensemble", o.ordering.ensemble)?;
        d.set_item("klu_contest", o.ordering.contest)?;
        d.set_item("pivot_threshold", o.pivoting.threshold)?;
        d.set_item("delayed_pivots", o.pivoting.delayed)?;
        d.set_item("scaling", o.scaling.as_ref().map(scaling_name))?;
        d.set_item("matching", o.matching)?;
        d.set_item("symmetry_tol", o.symmetry_tol)?;
        d.set_item("preconditioner", self.preconditioner)?;
        d.set_item("force_accept", self.force_accept)?;
        d.set_item("factor_dtype", self.factor_dtype.as_deref())?;
        d.set_item("interrupt", self.interrupt.clone().map(|i| i.into_py(py)))?;
        Ok(d.into_any().unbind())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        repr(py, "Settings", self.to_dict(py)?)
    }
}

fn repr(py: Python<'_>, name: &str, dict: PyObject) -> PyResult<String> {
    let d = dict.bind(py).downcast::<PyDict>()?;
    let mut parts = Vec::new();
    for (k, v) in d.iter() {
        parts.push(format!("{}={}", k.extract::<String>()?, v.repr()?));
    }
    Ok(format!("{name}({})", parts.join(", ")))
}

/// Resolve `settings=` plus keyword overrides into one `Settings`.
pub fn settings_from(
    settings: Option<PySettings>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySettings> {
    let mut s = settings.unwrap_or_default();
    if let Some(kw) = kwargs {
        for (k, v) in kw.iter() {
            let key: String = k.extract()?;
            if !v.is_none() {
                s.apply(&key, &v)?;
            }
        }
    }
    Ok(s)
}
