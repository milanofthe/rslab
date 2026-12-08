//! The workers every parallel path of rslab runs on, and how wide a section
//! goes on them: [`rspool`]'s, whose items are re-exported here.
//!
//! The workers are the ones a host lends ([`install`]): every parallel section
//! of the analyses, factorizations and solves called inside runs on them.
//! Where nothing is lent, everything runs on the calling thread. A host that
//! lends the same workers to other libraries (a model's evaluations between
//! the factorizations) has one set of threads and one cost model for all of
//! them.
//!
//! A section runs on as many threads as its work is worth, one included: its
//! work in ns (a count of work at a constant [`Rate`]) against what a section
//! costs the pool on `k` threads (its [`Dispatch`]). Every helper here decides
//! so ([`Work::go`] at [`Here`]). Every result is the same however a section
//! runs: no section's arithmetic depends on how its pieces are scheduled or on
//! how many threads run them.
//!
//! Tasks that wait for each other run as a `Graph`: each task once all
//! the tasks before it have run, in the order of their numbers on one
//! thread. The chain of tasks that takes longest at given costs bounds the
//! time of the graph on any number of threads. Items that the tasks of a
//! graph read and write in the order of its edges are held as `Ordered`:
//! read without a lock, and written by the one task that holds no other
//! use of the item beside it.

pub use rspool::{
    as_piece, chunks_mut, current, dispatch, enter, held, hold, install, install_lent, is_lent,
    join, kept, map, map_init, map_owned, ranges, scope, share_of, threads, width, Disjoint,
    Dispatch, Go, Here, Lent, Piece, Place, Pool, Rate, Serial, Spawn, Task, Work, Workers,
};

use crate::constants::COMPLEX_OPS;

#[derive(Debug)]
pub(crate) struct PerScalar<X> {
    real: X,
    complex: X,
    real32: X,
    complex32: X,
}

pub(crate) type ScalarRates = PerScalar<Rate>;

impl PerScalar<Rate> {
    pub(crate) const fn new(prior: f32) -> Self {
        PerScalar {
            real: Rate::new(prior),
            complex: Rate::new(prior * COMPLEX_OPS),
            real32: Rate::new(prior),
            complex32: Rate::new(prior * COMPLEX_OPS),
        }
    }
}

impl<X> PerScalar<X> {
    pub(crate) fn of<T: crate::scalar::Scalar>(&self) -> &X {
        let parts = if T::COMPLEX { 2 } else { 1 };
        let single = std::mem::size_of::<T>() < parts * std::mem::size_of::<f64>();
        match (T::COMPLEX, single) {
            (false, false) => &self.real,
            (true, false) => &self.complex,
            (false, true) => &self.real32,
            (true, true) => &self.complex32,
        }
    }
}

pub(crate) fn run_width(n: usize, k: usize, f: &Piece<'_>) {
    Here::run_width(n, k, f)
}

pub(crate) fn each(n: usize, work: Work<'_>, f: impl Fn(usize) + Sync + Send) {
    match work.go::<Here>(n) {
        Go::Wide(k) => run_width(n, k, &f),
        _ => (0..n).for_each(&f),
    }
}

pub(crate) fn zip_mut<A: Sync, S: Send>(
    items: &[A],
    scratch: &mut [S],
    work: Work<'_>,
    f: impl Fn(usize, &A, &mut S) + Sync + Send,
) {
    let n = items.len().min(scratch.len());
    chunks_mut::<Here, _>(&mut scratch[..n], 1, work, |i0, part| {
        for (j, s) in part.iter_mut().enumerate() {
            f(i0 + j, &items[i0 + j], s);
        }
    });
}

pub(crate) fn for_each_owned<A: Send>(items: Vec<A>, work: Work<'_>, f: impl Fn(A) + Sync) {
    map_owned::<Here, A, ()>(items, work, f);
}

pub(crate) fn any(n: usize, work: Work<'_>, f: impl Fn(usize) -> bool + Sync + Send) -> bool {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    let found = AtomicBool::new(false);
    ranges::<Here>(n, work, |r| {
        for i in r {
            if found.load(Relaxed) {
                return;
            }
            if f(i) {
                found.store(true, Relaxed);
                return;
            }
        }
    });
    found.into_inner()
}

pub(crate) struct Ordered<T>(Vec<std::cell::UnsafeCell<T>>);

// SAFETY: an item is written only through `Ordered::write`, whose caller
// keeps every other use of the item away for as long as it writes.
unsafe impl<T: Send + Sync> Sync for Ordered<T> {}

impl<T> Ordered<T> {
    pub(crate) fn new(items: Vec<T>) -> Self {
        Ordered(items.into_iter().map(std::cell::UnsafeCell::new).collect())
    }

    pub(crate) fn read(&self, at: usize) -> &T {
        // SAFETY: a mutable borrow of the item lives only under the
        // contract of `write`, which excludes this one.
        unsafe { &*self.0[at].get() }
    }

    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn write(&self, at: usize) -> &mut T {
        // SAFETY: the caller holds the only use of the item.
        unsafe { &mut *self.0[at].get() }
    }

    pub(crate) fn into_inner(self) -> Vec<T> {
        self.0.into_iter().map(|item| item.into_inner()).collect()
    }
}

pub(crate) struct Graph {
    before: Vec<u32>,
    starts: Vec<usize>,
    after: Vec<u32>,
}

impl Graph {
    pub(crate) fn new(tasks: usize, edges: &[(u32, u32)]) -> Self {
        let mut before = vec![0u32; tasks];
        let mut starts = vec![0usize; tasks + 1];
        for &(first, then) in edges {
            assert!(first < then, "task {then} waits for the earlier {first}");
            before[then as usize] += 1;
            starts[first as usize + 1] += 1;
        }
        for task in 0..tasks {
            starts[task + 1] += starts[task];
        }
        let mut free = starts.clone();
        let mut after = vec![0u32; edges.len()];
        for &(first, then) in edges {
            after[free[first as usize]] = then;
            free[first as usize] += 1;
        }
        Graph {
            before,
            starts,
            after,
        }
    }

    pub(crate) fn longest(&self, cost: &[u64]) -> Vec<usize> {
        let tasks = self.before.len();
        let mut start = vec![0u64; tasks];
        let mut from = vec![usize::MAX; tasks];
        for at in 0..tasks {
            let end = start[at] + cost[at];
            for &next in &self.after[self.starts[at]..self.starts[at + 1]] {
                if end > start[next as usize] {
                    start[next as usize] = end;
                    from[next as usize] = at;
                }
            }
        }
        let last = (0..tasks).max_by_key(|&at| start[at] + cost[at]);
        let mut chain: Vec<usize> =
            std::iter::successors(last, |&at| (from[at] != usize::MAX).then_some(from[at]))
                .collect();
        chain.reverse();
        chain
    }

    pub(crate) fn run(&self, task: &(dyn Fn(usize) + Sync)) {
        use std::sync::atomic::{AtomicU32, Ordering};
        fn go<'s>(
            scope: &dyn Spawn<'s>,
            graph: &'s Graph,
            open: &'s [AtomicU32],
            task: &'s (dyn Fn(usize) + Sync),
            at: usize,
        ) {
            task(at);
            for &next in &graph.after[graph.starts[at]..graph.starts[at + 1]] {
                if open[next as usize].fetch_sub(1, Ordering::AcqRel) == 1 {
                    scope.spawn(Box::new(move |sc: &dyn Spawn<'_>| {
                        go(sc, graph, open, task, next as usize)
                    }));
                }
            }
        }
        let tasks = self.before.len();
        if threads() == 1 {
            return (0..tasks).for_each(task);
        }
        let open: Vec<AtomicU32> = self.before.iter().map(|&n| AtomicU32::new(n)).collect();
        let open = &open[..];
        scope(Work::ns(f64::INFINITY), |sc| {
            for at in (0..tasks).filter(|&at| self.before[at] == 0) {
                sc.spawn(Box::new(move |sc: &dyn Spawn<'_>| {
                    go(sc, self, open, task, at)
                }));
            }
        });
    }
}

#[cfg(test)]
pub(crate) struct FreeTestPool {
    threads: usize,
    widest: std::sync::atomic::AtomicUsize,
}

#[cfg(test)]
impl FreeTestPool {
    pub(crate) fn new(threads: usize) -> Self {
        FreeTestPool {
            threads,
            widest: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    pub(crate) fn widest(&self) -> usize {
        self.widest.load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[cfg(test)]
impl Pool for FreeTestPool {
    fn threads(&self) -> usize {
        self.threads
    }
    fn dispatch(&self) -> Dispatch {
        Dispatch::free(self.threads)
    }
    fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        use std::sync::atomic::Ordering::Relaxed;
        self.widest.fetch_max(n, Relaxed);
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..self.threads.min(n) {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i >= n {
                        break;
                    }
                    f(i);
                });
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_graph_runs_each_task_once_after_those_before_it() {
        let edges = [(0, 2), (1, 2), (2, 3), (2, 4), (3, 5), (4, 5), (1, 6)];
        let graph = Graph::new(7, &edges);
        for threads in [1, 4] {
            let pool = std::sync::Arc::new(FreeTestPool::new(threads));
            let ran = std::sync::Mutex::new(Vec::new());
            install(pool, || {
                graph.run(&|task| ran.lock().unwrap().push(task as u32))
            });
            let ran = ran.into_inner().unwrap();
            let at = |task: u32| ran.iter().position(|&t| t == task).unwrap();
            let mut sorted = ran.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..7).collect::<Vec<u32>>(), "{threads} threads");
            for (first, then) in edges {
                assert!(at(first) < at(then), "{threads} threads: {ran:?}");
            }
        }
        let cost = [5, 1, 1, 7, 2, 1, 20];
        assert_eq!(graph.longest(&cost), [1, 6]);
        assert_eq!(graph.longest(&[5, 1, 1, 7, 2, 1, 1]), [0, 2, 3, 5]);
    }

    #[test]
    fn scalar_rates_price_complex_work_higher() {
        let s = ScalarRates::new(1.0);
        assert_eq!(s.of::<f64>().ns_per_op(), 1.0);
        assert_eq!(
            s.of::<num_complex::Complex<f64>>().ns_per_op(),
            COMPLEX_OPS as f64
        );
    }
}
