//! The workers every call of the bindings runs on: one pool for the process,
//! lent to the core around each call ([`crate::logging::run`]), with
//! [`DEFAULT_THREADS`] workers from the import of the module on.

use std::sync::{Arc, Mutex};

use pyo3::prelude::*;
use rslab::parallel::{Pool, Serial, Workers};

use crate::constants::DEFAULT_THREADS;

static POOL: Mutex<Option<(usize, Arc<dyn Pool>)>> = Mutex::new(None);

fn build(threads: usize) -> PyResult<(usize, Arc<dyn Pool>)> {
    let n = match threads {
        0 => std::thread::available_parallelism().map_or(1, |p| p.get()),
        n => n,
    };
    let pool: Arc<dyn Pool> = match n {
        1 => Arc::new(Serial),
        n => Arc::new(Workers::new(n)?),
    };
    Ok((n, pool))
}

pub fn init() -> PyResult<()> {
    let mut held = POOL.lock().unwrap_or_else(|e| e.into_inner());
    if held.is_none() {
        *held = Some(build(DEFAULT_THREADS)?);
    }
    Ok(())
}

pub fn held() -> Arc<dyn Pool> {
    let held = POOL.lock().unwrap_or_else(|e| e.into_inner());
    held.as_ref()
        .map_or_else(|| Arc::new(Serial) as Arc<dyn Pool>, |(_, p)| p.clone())
}

/// Set the number of worker threads every later call runs on (``0``: one per
/// logical core). The factors do not depend on it beyond rounding.
#[pyfunction]
pub fn set_threads(threads: usize) -> PyResult<()> {
    let built = build(threads)?;
    *POOL.lock().unwrap_or_else(|e| e.into_inner()) = Some(built);
    Ok(())
}

/// The number of worker threads the calls run on.
#[pyfunction]
pub fn threads() -> usize {
    held().threads()
}
