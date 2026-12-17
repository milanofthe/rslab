//! Core log events from Python: threshold, sink, and GIL-free execution context.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rslab::rsprobe::{Buffer, Context, Level};
use std::sync::{Arc, Mutex};

struct State {
    level: Option<Level>,
    sink: Option<PyObject>,
    ctx: Option<Arc<Context>>,
    buffer: Buffer,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let s = guard.get_or_insert_with(|| State {
        level: Some(Level::WARN),
        sink: None,
        ctx: None,
        buffer: Buffer::default(),
    });
    f(s)
}

fn parse(name: &str) -> Option<Option<Level>> {
    Some(match name.trim().to_ascii_lowercase().as_str() {
        "trace" => Some(Level::TRACE),
        "debug" => Some(Level::DEBUG),
        "info" => Some(Level::INFO),
        "warning" | "warn" => Some(Level::WARN),
        "error" => Some(Level::ERROR),
        "off" | "none" => None,
        _ => return None,
    })
}

fn name(level: Option<Level>) -> &'static str {
    match level {
        None => "off",
        Some(Level::WARN) => "warning",
        Some(l) => l.name(),
    }
}

pub fn run<R: Send>(py: Python<'_>, f: impl Send + FnOnce() -> R) -> R {
    let (ctx, buffer) = state(|s| {
        if s.ctx.is_none() {
            if let Some(level) = s.level {
                let ctx = Context::builder()
                    .threshold(level)
                    .sink(s.buffer.clone())
                    .build();
                s.ctx = Some(Arc::new(ctx));
            }
        }
        (s.ctx.clone(), s.buffer.clone())
    });
    let pool = crate::threads::held();
    let out = py.allow_threads(|| {
        rslab::rspool::install(pool, || {
            let _on = ctx.as_ref().map(|c| c.enter());
            f()
        })
    });
    let sink = state(|s| s.sink.as_ref().map(|f| f.clone_ref(py)));
    buffer.drain(|event, path| match &sink {
        Some(f) => {
            let level = name(Some(event.level));
            if let Err(e) = f.call1(py, (level, event.text(&path).to_string())) {
                e.print(py);
            }
        }
        None => eprintln!("rslab {}", event.line(&path)),
    });
    out
}

/// Set the log level: ``'trace'``, ``'debug'``, ``'info'``, ``'warning'`` (default), ``'error'``, or ``'off'``.
#[pyfunction]
pub fn set_log_level(level: &str) -> PyResult<()> {
    let Some(l) = parse(level) else {
        return Err(PyValueError::new_err(format!(
            "level must be 'trace', 'debug', 'info', 'warning', 'error' or 'off', got '{level}'"
        )));
    };
    state(|s| {
        s.level = l;
        s.ctx = None;
    });
    Ok(())
}

/// Current log level of the solver core in lowercase.
#[pyfunction]
pub fn log_level() -> String {
    state(|s| name(s.level).to_string())
}

/// Route core log messages to ``sink(level, message)`` on the calling thread; ``None`` restores stderr.
#[pyfunction]
#[pyo3(signature = (sink))]
pub fn set_log_sink(sink: Option<PyObject>) {
    state(|s| s.sink = sink);
}
