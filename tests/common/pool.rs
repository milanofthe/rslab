//! `f()` with a pool of `threads` workers lent (on the calling thread alone
//! for one): the thread count a test runs a path on.

pub fn on<R>(threads: usize, f: impl FnOnce() -> R) -> R {
    if threads < 2 {
        return f();
    }
    let workers = rspool::Workers::new(threads).expect("the workers start");
    rspool::install(std::sync::Arc::new(workers), f)
}
