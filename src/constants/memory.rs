//! Memory accounting: what scratch is kept, and the fixed terms of the
//! memory plan.

/// The most heap one scratch object keeps between the kernels that borrow it;
/// larger ones are freed when given back (bytes).
/// Used by: `supernodal::store`, `memory::pooled_bytes`.
/// Why: small factorizations (Newton loops up to some thousand unknowns)
/// keep all their scratch and refactor without allocating; on large ones a
/// node that needs more allocates its own, which its flops dwarf, and what
/// the pools and threads hold on to stays bounded by the worker count.
/// Contract: timing (memory only).
pub const SCRATCH_KEEP: u64 = 256 << 10;

/// Heap every factorization allocates besides its data: the diagnostics and
/// log records, the thread pool's registry and the per-call small vectors
/// (bytes).
/// Used by: the memory plans of the LDL^T, LU and KLU paths.
/// Why: a flat allowance; these allocations do not grow with the matrix.
/// Contract: estimate.
pub const BOOKKEEPING: u64 = 512 << 10;

/// Nodes one worker can have in flight: a worker waiting inside a parallel
/// product of its node runs other ready work meanwhile (`rspool`'s work
/// stealing), which can be another node (nodes).
/// Used by: `memory::worker_bytes`, `memory::pooled_bytes`, the heaviest
/// node set of the memory plan, the objects a shelf of
/// `supernodal::store::ScratchPool` keeps.
/// Why: one node of its own plus one stolen while it waits.
/// Contract: estimate.
pub const NODES_PER_WORKER: usize = 2;

/// The packing slab the GEMM crate keeps per worker (bytes).
/// Used by: `memory::worker_bytes`.
/// Why: an allowance for the `gemm` crate's thread-local packing buffer.
/// Contract: estimate.
pub const GEMM_SLAB: usize = 1 << 20;

/// The first capacity of a `Vec` of small elements filled by pushes
/// (entries).
/// Used by: `memory::pushed`, the KLU block buffers' growth model.
/// Why: the standard library's minimum non-zero capacity for elements of
/// at most 1 KiB.
/// Contract: estimate.
pub const VEC_MIN_CAP: usize = 4;

/// Scratch pools of an LDL^T factorization: the panel kernel's, the
/// deep-row replay's, the `cmod`'s and the arena's (pools).
/// Used by: `LdltSymbolic::memory_plan`.
/// Why: one per pooled scratch type.
/// Contract: estimate.
pub const LDLT_SCRATCH_POOLS: usize = 4;

/// Scratch pools of an LU factorization: the node kernel's, the tiled
/// `cmod`'s and the arena's (pools).
/// Used by: `LuSymbolic::memory_plan`.
/// Why: one per pooled scratch type.
/// Contract: estimate.
pub const LU_SCRATCH_POOLS: usize = 3;

/// Arrays of a KLU factor: `L`, `U` and the off-block entries `F`, each
/// with its column pointers (arrays).
/// Used by: `KluSymbolic::symbolic_fill_uncached`, `KluSymbolic::memory_plan`.
/// Why: the factor's structure.
/// Contract: estimate.
pub const KLU_FACTOR_ARRAYS: usize = 3;

/// The KLU drivers reserve `L` at this many times the input entries
/// (times).
/// Used by: `klu::factor` (`BlockOut::reset`, the sequential driver), and
/// the memory plan's model of them.
/// Why: tuned default; a block that outgrows it doubles the capacity.
/// Contract: timing (capacity only).
pub const KLU_L_RESERVE: usize = 4;

/// ... `U` at this many times (times).
/// Used by: as [`KLU_L_RESERVE`].
/// Why: as [`KLU_L_RESERVE`].
/// Contract: timing.
pub const KLU_U_RESERVE: usize = 2;

/// ... and the off-block entries at the input entries divided by this (1).
/// Used by: as [`KLU_L_RESERVE`].
/// Why: off-block entries are a small share on circuit matrices.
/// Contract: timing.
pub const KLU_F_RESERVE_DIV: usize = 4;
