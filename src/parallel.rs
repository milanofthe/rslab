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

pub use rspool::{
    as_piece, chunks_mut, current, dispatch, enter, install, install_lent, is_lent, join, kept,
    map, map_init, map_owned, ranges, scope, share_of, threads, width, Disjoint, Dispatch, Go,
    Here, Lent, Piece, Place, Pool, Rate, Serial, Spawn, Task, Work, Workers,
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
    fn scalar_rates_price_complex_work_higher() {
        let s = ScalarRates::new(1.0);
        assert_eq!(s.of::<f64>().ns_per_op(), 1.0);
        assert_eq!(
            s.of::<num_complex::Complex<f64>>().ns_per_op(),
            COMPLEX_OPS as f64
        );
    }
}
