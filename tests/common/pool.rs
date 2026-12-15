//! `f()` with a pool of `threads` workers lent (on the calling thread alone
//! for one): the thread count a test runs a path on. The pool reports its
//! sections as free, so that every parallel way that the structure allows
//! is offered and tried.

pub fn on<R>(threads: usize, f: impl FnOnce() -> R) -> R {
    if threads < 2 {
        return f();
    }
    let workers = rspool::Workers::new(threads).expect("the workers start");
    rspool::install(std::sync::Arc::new(Free(workers)), f)
}

struct Free(rspool::Workers);

impl rspool::Pool for Free {
    fn threads(&self) -> usize {
        rspool::Pool::threads(&self.0)
    }
    fn run(&self, n: usize, f: &rspool::Piece<'_>) {
        rspool::Pool::run(&self.0, n, f)
    }
    fn run_width(&self, n: usize, width: usize, f: &rspool::Piece<'_>) {
        rspool::Pool::run_width(&self.0, n, width, f)
    }
    fn dispatch(&self) -> rspool::Dispatch {
        rspool::Dispatch::free(rspool::Pool::threads(&self.0))
    }
    fn join(&self, a: &mut (dyn FnMut() + Send), b: &mut (dyn FnMut() + Send)) {
        rspool::Pool::join(&self.0, a, b)
    }
    fn scope<'s>(&self, width: usize, body: &mut (dyn FnMut(&dyn rspool::Spawn<'s>) + Send)) {
        rspool::Pool::scope(&self.0, width, body)
    }
}
