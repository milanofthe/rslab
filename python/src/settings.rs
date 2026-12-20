//! Factorization settings as Python objects: `Settings` and `Interrupt`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rslab::{OrderingMethod, ScalingStrategy, Settings, ZeroPivotAction};

/// Caller-owned cancellation flag polled by the numeric phase.
///
/// Pass as ``interrupt=`` to :class:`Settings` or factor functions. Calling
/// :meth:`cancel` stops the running factorization with ``RuntimeError``;
/// :meth:`reset` re-arms the flag.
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

    /// Request cancellation of factorizations carrying this flag.
    fn cancel(&self) {
        self.flag.store(true, Ordering::Relaxed);
    }

    /// Clear the flag so later factorizations run to completion.
    fn reset(&self) {
        self.flag.store(false, Ordering::Relaxed);
    }

    /// ``True`` after :meth:`cancel` until :meth:`reset`.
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

fn parse_ordering(s: &str) -> PyResult<OrderingMethod> {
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

fn parse_scaling(s: &str) -> PyResult<ScalingStrategy> {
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

/// Settings for KLU, LU, LDL^T and the automatic path.
///
/// Construct from keyword arguments and pass as ``settings=``, or supply the
/// same keywords directly to factor and analysis functions. Unknown keywords
/// raise ``TypeError`` and invalid values raise ``ValueError``.
///
/// Parameters
/// ----------
/// ordering : {'auto', 'amd', 'amf', 'metis', 'rcm'}, default 'auto'
///     Fill-reducing ordering for the supernodal paths.
/// nd_ensemble : bool, default False
///     Race multiple nested-dissection seeds on heavy factorizations.
/// klu_contest : bool, default False
///     Contest minimum fill against minimum degree per KLU block.
/// pivot_threshold : float, optional
///     Threshold partial pivoting in ``[0, 1]`` (``1e-3`` on KLU, ``0.1`` on LU).
/// delayed_pivots : bool, default False
///     Enable delayed pivoting on the LU path.
/// scaling : {'one_pass', 'inf_norm', 'mc64', 'row_max', 'identity'} or array, optional
///     Equilibration before factorization (``'row_max'`` on KLU, ``'one_pass'`` on LU/LDL^T).
/// matching : bool, default True
///     Enable maximum-product row matching (MC64) on KLU and LU.
/// symmetry_tol : float, default 0
///     Relative value-symmetry tolerance for the automatic LDL^T route.
/// preconditioner : float, optional
///     Static-pivot floor on equilibrated pivots; lifts smaller pivots instead of failing.
/// force_accept : bool, default False
///     Accept tiny pivots in exact mode instead of raising.
/// factor_dtype : str or dtype, optional
///     Lower-precision twin for storing an LDL^T or LU factor (``'float32'`` or ``'complex64'``).
/// interrupt : Interrupt, optional
///     Cancellation flag polled by the numeric phase.
/// serial : bool, default False
///     Run factorizations and solves strictly on the calling thread without entering the pool.
#[pyclass(name = "Settings", module = "rslab")]
#[derive(Clone, Default)]
pub struct PySettings {
    pub inner: Settings,
    preconditioner: Option<f64>,
    force_accept: bool,
    interrupt: Option<PyInterrupt>,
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
            "serial" => o.serial = flag(v)?,
            other => return Err(PyTypeError::new_err(format!("unknown setting '{other}'"))),
        }
        Ok(())
    }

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
    /// Build from keyword arguments; ``None`` values keep the default.
    #[new]
    #[pyo3(signature = (**kwargs))]
    pub fn from_kwargs(kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        settings_from(None, kwargs)
    }

    /// Settings as a dictionary, one key per keyword argument.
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
        d.set_item("serial", o.serial)?;
        Ok(d.into_any().unbind())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let dict = self.to_dict(py)?;
        let d = dict.bind(py).downcast::<PyDict>()?;
        let mut parts = Vec::new();
        for (k, v) in d.iter() {
            parts.push(format!("{}={}", k.extract::<String>()?, v.repr()?));
        }
        Ok(format!("Settings({})", parts.join(", ")))
    }
}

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
