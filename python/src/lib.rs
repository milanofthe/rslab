//! `rslab._rslab`: the compiled extension behind the `rslab` Python package.
//!
//! The module is organised by concern: `settings` (the configuration
//! objects), `symbolic` (analysis handles and the one-shot factor functions),
//! `factor` (the `Ldlt` / `Lu` / `Klu` / `Auto` handles), `krylov` (iterative solvers)
//! and `logging`. The Python package `rslab/__init__.py` adds the SciPy-facing
//! wrappers (matrix conversion, `spsolve`).

#![allow(clippy::useless_conversion)]

mod common;
mod constants;
mod factor;
mod krylov;
mod logging;
mod settings;
mod symbolic;
mod threads;

use pyo3::prelude::*;

#[pymodule]
fn _rslab(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("KRYLOV_TOL", rslab::constants::KRYLOV_TOL)?;
    m.add("KRYLOV_MAX_ITER", rslab::constants::KRYLOV_MAX_ITER)?;
    m.add_class::<settings::PySettings>()?;
    m.add_class::<settings::PyInterrupt>()?;
    m.add_class::<factor::Ldlt>()?;
    m.add_class::<factor::Lu>()?;
    m.add_class::<factor::Klu>()?;
    m.add_class::<factor::Auto>()?;
    m.add_class::<factor::BoundSolve>()?;
    m.add_class::<factor::PyRecycle>()?;
    m.add_class::<symbolic::PyLdltSymbolic>()?;
    m.add_class::<symbolic::PyLuSymbolic>()?;
    m.add_class::<symbolic::PyKluSymbolic>()?;
    m.add_class::<symbolic::PyAutoSymbolic>()?;
    m.add_class::<krylov::PyKrylovResult>()?;
    m.add_function(wrap_pyfunction!(symbolic::ldlt_factor, m)?)?;
    m.add_function(wrap_pyfunction!(symbolic::lu_factor, m)?)?;
    m.add_function(wrap_pyfunction!(symbolic::klu_factor, m)?)?;
    m.add_function(wrap_pyfunction!(symbolic::auto_factor, m)?)?;
    m.add_function(wrap_pyfunction!(symbolic::analyze_ldlt, m)?)?;
    m.add_function(wrap_pyfunction!(symbolic::analyze_lu, m)?)?;
    m.add_function(wrap_pyfunction!(symbolic::analyze_klu, m)?)?;
    m.add_function(wrap_pyfunction!(symbolic::analyze_auto, m)?)?;
    m.add_function(wrap_pyfunction!(common::lower_triangle, m)?)?;
    m.add_function(wrap_pyfunction!(krylov::gmres_plain, m)?)?;
    m.add_function(wrap_pyfunction!(krylov::gmres_block_plain, m)?)?;
    m.add_function(wrap_pyfunction!(krylov::cocg_plain, m)?)?;
    m.add_function(wrap_pyfunction!(krylov::cocr_plain, m)?)?;
    threads::init()?;
    m.add_function(wrap_pyfunction!(threads::set_threads, m)?)?;
    m.add_function(wrap_pyfunction!(threads::threads, m)?)?;
    m.add_function(wrap_pyfunction!(logging::set_log_level, m)?)?;
    m.add_function(wrap_pyfunction!(logging::log_level, m)?)?;
    m.add_function(wrap_pyfunction!(logging::set_log_sink, m)?)?;
    #[cfg(feature = "alloc-stats")]
    {
        m.add_function(wrap_pyfunction!(_alloc_stats, m)?)?;
        m.add_function(wrap_pyfunction!(_reset_alloc_peak, m)?)?;
    }
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

// https://github.com/milanofthe/rslab/issues/292
#[cfg(not(feature = "alloc-stats"))]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(feature = "alloc-stats")]
#[global_allocator]
static GLOBAL: rslab::rsprobe::Heap<mimalloc::MiMalloc> =
    rslab::rsprobe::Heap::track(mimalloc::MiMalloc);

/// `(live, peak)` bytes of the Rust heap (feature `alloc-stats` only).
#[cfg(feature = "alloc-stats")]
#[pyfunction]
fn _alloc_stats() -> (usize, usize) {
    (GLOBAL.live(), GLOBAL.peak())
}

/// Restarts the peak at the current live bytes (feature `alloc-stats` only).
#[cfg(feature = "alloc-stats")]
#[pyfunction]
fn _reset_alloc_peak() {
    GLOBAL.reset_peak();
}
