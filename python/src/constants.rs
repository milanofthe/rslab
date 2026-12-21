//! The numbers of the Python bindings. The solver's own (including the
//! Krylov defaults the bindings expose as `KRYLOV_TOL` and
//! `KRYLOV_MAX_ITER`) are `rslab::constants`.

/// Fields of a `KrylovResult` when unpacked as a tuple: `x`, `converged`,
/// `iters`, `final_res`, `stop` (fields).
/// Used by: `PyKrylovResult::__len__`, `PyKrylovResult::__getitem__`.
/// Why: the documented 5-tuple of the Krylov functions.
/// Contract: format (the Python API).
pub const KRYLOV_RESULT_FIELDS: usize = 5;

/// Itemsizes of the four scalar fields, which name them in the dtype
/// dispatch (bytes).
/// Used by: `common::scalar_kind`, `with_dtype_name!`.
/// Why: the types' sizes; `complex64` and `float64` share 8 bytes and are
/// told apart by the complex flag.
/// Contract: format.
pub const F64_BYTES: usize = std::mem::size_of::<f64>();

/// See [`F64_BYTES`].
pub const F32_BYTES: usize = std::mem::size_of::<f32>();

/// See [`F64_BYTES`] (`complex128`).
pub const C64_BYTES: usize = std::mem::size_of::<num_complex::Complex<f64>>();

/// See [`F64_BYTES`] (`complex64`).
pub const C32_BYTES: usize = std::mem::size_of::<num_complex::Complex<f32>>();

/// Worker threads of the pool the bindings lend to the core until
/// `rslab.set_threads` sets another count (threads).
/// Used by: `threads::held`.
/// Why: the strong-scaling efficiency knee of the factorizations is at about
/// 4 to 6 threads, so 4 is the best throughput per core and leaves room for
/// concurrent solves.
/// Contract: timing (the results do not depend on the thread count beyond
/// rounding).
pub const DEFAULT_THREADS: usize = 4;

/// Factor entries from which a bound solve releases the GIL and lends the
/// worker pool; below this threshold the refactorization and solve run
/// directly on the calling thread (entries).
/// Used by: `factor::BoundSolve`.
/// Why: releasing and retaking the GIL plus installing the pool costs about
/// 1 us, which outweighs small Newton steps up to a few hundred unknowns.
/// Contract: timing.
pub const BOUND_DETACH_NNZ: usize = 4096;
