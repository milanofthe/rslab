//! What rslab adds to [`rspool`], whose workers every parallel path of rslab
//! runs on and which decides how wide a section goes on them.
//!
//! The workers are the ones a host lends ([`rspool::install`]): every
//! parallel section of the analyses, factorizations and solves called inside
//! runs on them.
//! Where nothing is lent, everything runs on the calling thread. A host that
//! lends the same workers to other libraries (a model's evaluations between
//! the factorizations) has one set of threads and one cost model for all of
//! them.
//!
//! A section runs on as many threads as its work is worth, one included: its
//! work in ns (a count of work at a constant [`Rate`]) against what a section
//! costs the pool on `k` threads (its [`rspool::Dispatch`]). Every helper
//! here decides so ([`Work::width`]). Every result is the same however a section
//! runs: no section's arithmetic depends on how its pieces are scheduled or on
//! how many threads run them.
//!
//! Work that repeats on the same structure (a KLU refactor, a triangular
//! sweep of a supernodal solve) runs one of a few ways, on the calling
//! thread or on the pool, and each way is timed. The first run on a given
//! number of threads is on the calling thread. Its time, at the pool's
//! section cost, bounds what each parallel way can reach, and the ways whose
//! bound is not below it are left out. The others run once each, and from
//! then on the one with the shortest time runs. A run that is faster than
//! the time of its way sets it, and a slower run raises it by a small share
//! ([`WAY_TIME_RISE`](crate::constants::WAY_TIME_RISE)), so that a single
//! slow run changes nothing and a way that stays slower is replaced.
//!
//! Tasks that wait for each other run as a `Graph`: each task once all
//! the tasks before it have run, in the order of their numbers on one
//! thread. The chain of tasks that takes longest at given costs bounds the
//! time of the graph on any number of threads. Items that the tasks of a
//! graph read and write in the order of its edges are held as `Ordered`:
//! read without a lock, and written by the one task that holds no other
//! use of the item beside it.

use rspool::{chunks_mut, map_owned, ranges, scope, threads, Disjoint, Rate, Spawn, Work};

use crate::constants::{COMPLEX_OPS, SOLVE_RHS_TILE, TRSM_ROWS, WAY_TIME_RISE};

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

pub(crate) static SCAN_RATE: ScalarRates = ScalarRates::new(crate::constants::SCAN_NS_PER_ENTRY);

pub(crate) fn gather_columns<T: crate::scalar::Scalar>(
    x: &[T],
    order: &[usize],
    transform: impl Fn(usize, T) -> T + Sync,
) -> Vec<T> {
    let mut out = vec![T::zero(); x.len()];
    gather_columns_into(x, order, &mut out, transform);
    out
}

pub(crate) fn par_columns_into<T: crate::scalar::Scalar>(
    src: &[T],
    dst: &mut [T],
    n: usize,
    f: impl Fn(&[T], &mut [T]) + Sync,
) {
    debug_assert_eq!(src.len(), dst.len());
    if n == 0 || dst.is_empty() {
        return;
    }
    let work = Work::of(dst.len() as f64, SCAN_RATE.of::<T>());
    chunks_mut(dst, n, work, |first, part| {
        for (c, column) in (first..).zip(part.chunks_exact_mut(n)) {
            f(&src[c * n..(c + 1) * n], column);
        }
    });
}

#[inline]
fn gather_strip<
    S: crate::scalar::Scalar,
    D: crate::scalar::Scalar,
    const W: usize,
    const ADD: bool,
>(
    x: &[S],
    order: &[usize],
    out: &Disjoint<'_, D>,
    n: usize,
    c0: usize,
    rows: std::ops::Range<usize>,
    transform: &(impl Fn(usize, usize, S) -> D + Sync),
) {
    let ord = &order[rows.clone()];
    let x_cols: [&[S]; W] = std::array::from_fn(|k| &x[(c0 + k) * n..(c0 + k + 1) * n]);
    // SAFETY: columns `c0..c0 + W` and `rows` are disjoint across all
    // strips, row tiles, and lanes `k` in `0..W`.
    let mut dst_cols: [&mut [D]; W] = std::array::from_fn(|k| unsafe {
        let base = (c0 + k) * n;
        out.range(base + rows.start..base + rows.end)
    });
    for dst in &dst_cols {
        assert_eq!(dst.len(), ord.len());
    }
    let r0 = rows.start;
    for (i, &row) in ord.iter().enumerate() {
        let dst_row = r0 + i;
        for (dst, src) in dst_cols.iter_mut().zip(&x_cols) {
            let val = transform(dst_row, row, src[row]);
            dst[i] = if ADD { dst[i] + val } else { val };
        }
    }
}

fn gather_columns_mode<S: crate::scalar::Scalar, D: crate::scalar::Scalar, const ADD: bool>(
    x: &[S],
    order: &[usize],
    out: &mut [D],
    transform: impl Fn(usize, usize, S) -> D + Sync,
) {
    debug_assert_eq!(x.len(), out.len());
    let n = order.len();
    if n == 0 || out.is_empty() {
        return;
    }
    debug_assert!(out.len().is_multiple_of(n));
    let cols = out.len() / n;
    if cols == 0 {
        return;
    }
    let col_strips = cols.div_ceil(SOLVE_RHS_TILE);
    let row_tiles = n.div_ceil(TRSM_ROWS);
    let total_tiles = col_strips * row_tiles;
    let work = Work::of(out.len() as f64, SCAN_RATE.of::<S>());
    let out = Disjoint::new(out);
    ranges(total_tiles, work, |r| {
        let mut tile = r.start;
        while tile < r.end {
            let strip = tile / row_tiles;
            let rt_start = tile % row_tiles;
            let strip_end = (strip + 1) * row_tiles;
            let rt_end_tile = r.end.min(strip_end);
            let rt_end = rt_end_tile - strip * row_tiles;

            let c0 = strip * SOLVE_RHS_TILE;
            let c1 = (c0 + SOLVE_RHS_TILE).min(cols);
            let r0 = rt_start * TRSM_ROWS;
            let r1 = (rt_end * TRSM_ROWS).min(n);
            let rows = r0..r1;

            match c1 - c0 {
                SOLVE_RHS_TILE => {
                    gather_strip::<S, D, SOLVE_RHS_TILE, ADD>(
                        x, order, &out, n, c0, rows, &transform,
                    );
                }
                1 => gather_strip::<S, D, 1, ADD>(x, order, &out, n, c0, rows, &transform),
                2 => gather_strip::<S, D, 2, ADD>(x, order, &out, n, c0, rows, &transform),
                3 => gather_strip::<S, D, 3, ADD>(x, order, &out, n, c0, rows, &transform),
                _ => {
                    for c in c0..c1 {
                        gather_strip::<S, D, 1, ADD>(
                            x,
                            order,
                            &out,
                            n,
                            c,
                            rows.clone(),
                            &transform,
                        );
                    }
                }
            }
            tile = rt_end_tile;
        }
    });
}

pub(crate) fn gather_columns_indexed<S: crate::scalar::Scalar, D: crate::scalar::Scalar>(
    x: &[S],
    order: &[usize],
    out: &mut [D],
    add: bool,
    transform: impl Fn(usize, usize, S) -> D + Sync,
) {
    if add {
        gather_columns_mode::<S, D, true>(x, order, out, transform);
    } else {
        gather_columns_mode::<S, D, false>(x, order, out, transform);
    }
}

pub(crate) fn gather_columns_into<S: crate::scalar::Scalar, D: crate::scalar::Scalar>(
    x: &[S],
    order: &[usize],
    out: &mut [D],
    transform: impl Fn(usize, S) -> D + Sync,
) {
    gather_columns_mode::<S, D, false>(x, order, out, |_, row, val| transform(row, val));
}

pub(crate) fn scatter_columns_into<T: crate::scalar::Scalar>(
    src: &[T],
    order: &[usize],
    dst: &mut [T],
) {
    par_columns_into(src, dst, order.len(), |col, column| {
        for (p, &unknown) in order.iter().enumerate() {
            column[unknown] = col[p];
        }
    });
}

pub(crate) struct Scratch<X>(std::sync::Mutex<X>);

impl<X: Default> Default for Scratch<X> {
    fn default() -> Self {
        Scratch(std::sync::Mutex::new(X::default()))
    }
}

impl<X: Default> Clone for Scratch<X> {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl<X> std::fmt::Debug for Scratch<X> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Scratch(..)")
    }
}

impl<X: Default> Scratch<X> {
    pub(crate) fn with<R>(&self, f: impl FnOnce(&mut X) -> R) -> R {
        if let Ok(mut guard) = self.0.try_lock() {
            f(&mut guard)
        } else {
            let mut local = X::default();
            f(&mut local)
        }
    }
}

pub(crate) fn zip_mut<A: Sync, S: Send>(
    items: &[A],
    scratch: &mut [S],
    work: Work<'_>,
    f: impl Fn(usize, &A, &mut S) + Sync + Send,
) {
    let n = items.len().min(scratch.len());
    chunks_mut(&mut scratch[..n], 1, work, |i0, part| {
        for (j, s) in part.iter_mut().enumerate() {
            f(i0 + j, &items[i0 + j], s);
        }
    });
}

pub(crate) fn for_each_owned<A: Send>(items: Vec<A>, work: Work<'_>, f: impl Fn(A) + Sync) {
    map_owned::<A, ()>(items, work, f);
}

pub(crate) fn any(n: usize, work: Work<'_>, f: impl Fn(usize) -> bool + Sync + Send) -> bool {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    let found = AtomicBool::new(false);
    ranges(n, work, |r| {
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

    pub(crate) fn len(&self) -> usize {
        self.0.len()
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
    #[cfg(test)]
    pub(crate) fn new(tasks: usize, edges: &[(u32, u32)]) -> Self {
        let weights = vec![1u64; tasks];
        Self::new_weighted(tasks, edges, &weights)
    }

    pub(crate) fn new_weighted(tasks: usize, edges: &[(u32, u32)], weights: &[u64]) -> Self {
        assert_eq!(weights.len(), tasks, "one weight per task");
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
        let mut depth_to_sink = vec![0u64; tasks];
        for at in (0..tasks).rev() {
            let mut max_child = 0u64;
            for &next in &after[starts[at]..starts[at + 1]] {
                max_child = max_child.max(depth_to_sink[next as usize]);
            }
            depth_to_sink[at] = weights[at].max(1).saturating_add(max_child);
            after[starts[at]..starts[at + 1]].sort_unstable_by(|&a, &b| {
                depth_to_sink[b as usize]
                    .cmp(&depth_to_sink[a as usize])
                    .then_with(|| a.cmp(&b))
            });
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
            mut at: usize,
        ) {
            loop {
                task(at);
                let mut inline = None;
                for &next in &graph.after[graph.starts[at]..graph.starts[at + 1]] {
                    if open[next as usize].fetch_sub(1, Ordering::AcqRel) == 1 {
                        if inline.is_none() {
                            inline = Some(next as usize);
                        } else {
                            scope.spawn(Box::new(move |sc: &dyn Spawn<'_>| {
                                go(sc, graph, open, task, next as usize)
                            }));
                        }
                    }
                }
                match inline {
                    Some(next) => at = next,
                    None => break,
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

const UNTRIED: u64 = u64::MAX;

#[derive(Debug, Clone, Default)]
pub(crate) struct Fastest {
    threads: usize,
    ns: Vec<u64>,
}

impl Fastest {
    pub(crate) fn next(&mut self, threads: usize) -> usize {
        if self.threads != threads || self.ns.is_empty() {
            self.threads = threads;
            self.ns.clear();
            self.ns.push(UNTRIED);
        }
        match self.ns.iter().position(|&t| t == UNTRIED) {
            Some(way) => way,
            None => (0..self.ns.len()).min_by_key(|&w| self.ns[w]).unwrap_or(0),
        }
    }

    pub(crate) fn record(&mut self, way: usize, ns: u64) -> Option<u64> {
        let first = way == 0 && self.ns.first() == Some(&UNTRIED);
        if let Some(t) = self.ns.get_mut(way) {
            *t = match *t {
                UNTRIED => ns,
                seen => ns.min(seen + seen / WAY_TIME_RISE),
            };
        }
        first.then_some(ns)
    }

    pub(crate) fn offer(&mut self, ways: usize) {
        self.ns.resize(1 + ways, UNTRIED);
    }

    #[cfg(test)]
    pub(crate) fn ways(&self) -> usize {
        self.ns.len()
    }
}

pub(crate) type Cont<'s> = Box<dyn FnOnce(&dyn Spawn<'s>) + Send + 's>;

pub(crate) fn cont<'s>(f: impl FnOnce(&dyn Spawn<'s>) + Send + 's) -> Cont<'s> {
    Box::new(f)
}

pub(crate) fn spawn<'s>(sc: &dyn Spawn<'s>, f: impl FnOnce(&dyn Spawn<'s>) + Send + 's) {
    sc.spawn(Box::new(f));
}

pub(crate) struct JoinLatch<'s> {
    remaining: std::sync::atomic::AtomicUsize,
    then: std::sync::Mutex<Option<Cont<'s>>>,
}

impl<'s> JoinLatch<'s> {
    pub(crate) fn new(count: usize, then: Cont<'s>) -> std::sync::Arc<Self> {
        std::sync::Arc::new(JoinLatch {
            remaining: std::sync::atomic::AtomicUsize::new(count),
            then: std::sync::Mutex::new(Some(then)),
        })
    }

    pub(crate) fn arrive(&self, sc: &dyn Spawn<'s>) {
        if self
            .remaining
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel)
            == 1
        {
            let then = self.then.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(then) = then {
                then(sc);
            }
        }
    }
}

pub(crate) struct ErrorSlot<E> {
    failed: std::sync::atomic::AtomicBool,
    error: std::sync::Mutex<Option<E>>,
}

impl<E> ErrorSlot<E> {
    pub(crate) fn new() -> Self {
        ErrorSlot {
            failed: std::sync::atomic::AtomicBool::new(false),
            error: std::sync::Mutex::new(None),
        }
    }

    pub(crate) fn is_failed(&self) -> bool {
        self.failed.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(crate) fn record(&self, err: E) {
        self.failed
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert(err);
    }

    pub(crate) fn finish(self) -> Result<(), E> {
        self.error
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .map_or(Ok(()), Err)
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
impl rspool::Pool for FreeTestPool {
    fn threads(&self) -> usize {
        self.threads
    }
    fn dispatch(&self) -> rspool::Dispatch {
        rspool::Dispatch::free(self.threads)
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
            rspool::install(pool, || {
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
    fn weighted_graph_runs_in_topological_order_and_prioritizes_heavier_branch() {
        let edges = [(0, 1), (0, 2), (2, 3), (3, 4), (1, 5), (4, 5)];
        let unit = Graph::new(6, &edges);
        let weighted = Graph::new_weighted(6, &edges, &[0, 1000, 1, 1, 1, 0]);

        assert_eq!(&unit.after[unit.starts[0]..unit.starts[1]], &[2, 1]);
        assert_eq!(
            &weighted.after[weighted.starts[0]..weighted.starts[1]],
            &[1, 2]
        );

        for threads in [1, 4] {
            let pool = std::sync::Arc::new(FreeTestPool::new(threads));
            let ran = std::sync::Mutex::new(Vec::new());
            rspool::install(pool, || {
                weighted.run(&|task| ran.lock().unwrap().push(task as u32));
            });
            let ran = ran.into_inner().unwrap();
            let at = |task: u32| ran.iter().position(|&t| t == task).unwrap();
            let mut sorted = ran.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..6).collect::<Vec<u32>>(), "{threads} threads");
            for (first, then) in edges {
                assert!(at(first) < at(then), "{threads} threads: {ran:?}");
            }
        }

        let extreme = Graph::new_weighted(3, &[(0, 1), (0, 2)], &[1, u64::MAX, 10]);
        assert_eq!(
            &extreme.after[extreme.starts[0]..extreme.starts[1]],
            &[1, 2]
        );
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

    #[test]
    fn a_way_that_stays_slower_is_replaced_and_a_single_slow_run_is_not() {
        let mut f = Fastest::default();
        assert_eq!(f.next(4), 0);
        assert_eq!(f.record(0, 1000), Some(1000));
        f.offer(1);
        assert_eq!(f.next(4), 1);
        f.record(1, 600);
        assert_eq!(f.next(4), 1, "the faster way runs");
        f.record(1, 5000);
        assert_eq!(f.next(4), 1, "one slow run changes nothing");
        f.record(1, 600);
        let runs = (0..64)
            .position(|_| {
                f.record(1, 2000);
                f.next(4) == 0
            })
            .expect("the way that stays slower is replaced");
        assert!(runs > 1, "replaced after {runs} slow runs");
        assert_eq!(f.next(2), 0, "another number of threads measures anew");
    }

    #[test]
    fn gather_columns_into_parallelizes_sub_column_and_is_bit_identical() {
        for &(n, cols) in &[
            (1, 1),
            (17, 3),
            (256, 4),
            (257, 5),
            (600, 1),
            (600, 7),
            (1024, 13),
        ] {
            let order: Vec<usize> = (0..n).map(|i| (i * 7 + 3) % n).collect();
            let x: Vec<f64> = (0..n * cols).map(|k| (k as f64) * 0.25 - 1.5).collect();
            let mut expected = vec![0.0f64; n * cols];
            for c in 0..cols {
                for (i, &row) in order.iter().enumerate() {
                    expected[c * n + i] = x[c * n + row] * ((row + 1) as f64);
                }
            }
            for threads in [1, 4] {
                let pool = std::sync::Arc::new(FreeTestPool::new(threads));
                let mut out = vec![0.0f64; n * cols];
                rspool::install(pool.clone(), || {
                    gather_columns_into(&x, &order, &mut out, |row, v| v * ((row + 1) as f64));
                });
                assert_eq!(out, expected, "n={n}, cols={cols}, threads={threads}");
                if threads == 4 && n >= 2 * TRSM_ROWS && cols == 1 {
                    assert!(
                        pool.widest() > 1,
                        "expected sub-column parallelism for n={n}, cols={cols}"
                    );
                }
            }
        }
    }

    #[test]
    fn gather_columns_into_converts_between_scalar_types() {
        use crate::scalar::Scalar;

        let n = 300;
        let cols = 5;
        let order: Vec<usize> = (0..n).map(|i| (i * 11 + 5) % n).collect();
        let x: Vec<f64> = (0..n * cols).map(|k| (k as f64) * 0.125 - 3.0).collect();
        let mut expected_low = vec![0.0f32; n * cols];
        let mut expected_high = vec![0.0f64; n * cols];
        for c in 0..cols {
            for (i, &row) in order.iter().enumerate() {
                expected_low[c * n + i] = x[c * n + row].demote();
            }
            for (i, &row) in order.iter().enumerate() {
                expected_high[c * n + i] = f64::promote(expected_low[c * n + row]);
            }
        }
        for threads in [1, 4] {
            let pool = std::sync::Arc::new(FreeTestPool::new(threads));
            let mut low = vec![0.0f32; n * cols];
            let mut high = vec![0.0f64; n * cols];
            rspool::install(pool, || {
                gather_columns_into(&x, &order, &mut low, |_, v| v.demote());
                gather_columns_into(&low, &order, &mut high, |_, v| f64::promote(v));
            });
            assert_eq!(low, expected_low, "demote threads={threads}");
            assert_eq!(high, expected_high, "promote threads={threads}");
        }
    }
}
