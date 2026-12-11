//! The workers every call of the bindings runs on: the pool the process
//! holds ([`rslab::rspool::held`]), lent to the core around each call
//! ([`crate::logging::run`]), with [`DEFAULT_THREADS`] workers from the
//! import of the module on unless another library of the process held one
//! first.

use std::sync::Arc;

use pyo3::prelude::*;
use rslab::rspool::{Pool, Serial};

use crate::constants::DEFAULT_THREADS;

pub fn init() -> PyResult<()> {
    rslab::rspool::held(DEFAULT_THREADS)?;
    Ok(())
}

pub fn held() -> Arc<dyn Pool> {
    rslab::rspool::held(DEFAULT_THREADS).unwrap_or_else(|_| Arc::new(Serial))
}

/// Set the number of worker threads every later call runs on (``0``: one per
/// logical core). The factors do not depend on it beyond rounding.
#[pyfunction]
pub fn set_threads(threads: usize) -> PyResult<()> {
    Ok(rslab::rspool::hold(threads)?)
}

/// The number of worker threads the calls run on.
#[pyfunction]
pub fn threads() -> usize {
    held().threads()
}
