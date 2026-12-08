//! The pool an example runs on: `threads` workers lent to rslab (without a
//! count, the `THREADS` of the environment), the calling thread alone for one.

use std::sync::Arc;

use rslab::parallel::{Pool, Serial, Workers};

pub fn lend(threads: Option<usize>) -> Arc<dyn Pool> {
    let from_env = || std::env::var("THREADS").ok().and_then(|s| s.parse().ok());
    match threads.or_else(from_env).unwrap_or(1) {
        0 | 1 => Arc::new(Serial),
        t => Arc::new(Workers::new(t).expect("the workers start")),
    }
}
