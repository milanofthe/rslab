//! Parallel granularity: the gates from which a loop runs on the pool.
//! Every value here changes time only; the results do not depend on the
//! thread count.

/// Inverse of the share of its time by which the time of a way rises at
/// most in one run that is slower than it.
/// Used by: `parallel::Fastest::record` (the ways of a KLU refactor and of
/// a supernodal sweep).
/// Why: noise from other work on the machine only adds to a time, so a way
/// keeps the shortest time it ran in, and a single slow run moves it by a
/// sixteenth at most. A way that stays slower, such as a level-by-level
/// refactor with a worker that other work keeps from running, reaches its
/// new time after about eleven runs at twice its old one, and the next
/// fastest way takes over (rslab#290).
/// Contract: timing.
pub const WAY_TIME_RISE: u64 = 16;

/// Units a supernode's update is cut into per worker (units per worker).
/// Used by: `supernodal::unit_share` (the units of the updates in
/// `lu::node` and `ldlt::node`).
/// Why: a few units per worker balance uneven units while each keeps the
/// GEMM kernel's rate. The cut sets the products a unit computes, so it is
/// a function of the thread count and the node, not of the measured
/// section cost the loops of `crate::parallel` are cut by: a thread count
/// reproduces its bits.
/// Contract: bits per thread count, and timing.
pub const UPDATE_UNITS_PER_WORKER: usize = 4;

/// Fewest rows or columns per piece of a GEMM split on the lent pool.
/// Used by: `dense::gemm_backend::gemm`.
/// Why: narrower blocks lose the GEMM kernel's rate.
/// Contract: keep pieces wider than one to avoid a switch to GEMV and
/// its different rounding. Larger minima affect timing.
pub const GEMM_PIECE_MIN_COLS: usize = 16;

/// What a complex multiply-add costs against a real one, the factor
/// between the real and the complex cost of every rate (1).
/// Used by: `parallel::ScalarRates`.
/// Why: four real multiply-adds make one complex one.
/// Contract: timing.
pub const COMPLEX_OPS: f32 = 4.0;

/// ns per multiply-add of a dense product (`m n k` of a GEMM).
/// Used by: `lu::node`, `ldlt::node` (the descendants' updates).
/// Why: a SIMD kernel's rate with its packing.
/// Machine: an estimate, not measured at run time.
/// Contract: timing.
pub const GEMM_NS_PER_FLOP: f32 = 0.05;

/// Most scalars in the factors of a diagonal block of a hierarchical LU
/// that takes its right-hand sides in groups of columns (scalars).
/// Used by: `hmatrix::lu` (the solves with a block of right-hand sides).
/// Why: the factors of such a block stay in the caches while the groups
/// pass over them one after the other or side by side, so the groups do
/// not multiply the memory traffic. A larger block is swept as one, with
/// its off-diagonal coupling products scheduled across slabs.
/// Machine: measured on a 64-core Ryzen Threadripper 9980X (`examples/hmatrix_bench`
/// `64 4 64 1e-4`, 16384 unknowns, complex `f64`, 16 right-hand sides).
/// Lowering the group cap from 1e6 to 1.28e5 scalars moves mid-tree coupling
/// blocks onto slab schedules and cuts `solve_s` from 25.6 ms at 4 threads
/// to 17.7 ms at 16 threads and 15.7 ms at 48 threads (63.2 ms to 26.7 ms
/// for 64 right-hand sides).
/// Contract: timing (the groups do not depend on the thread count).
pub const SWEEP_GROUP_SCALARS: usize = 128_000;

/// Columns of a group of right-hand sides in such a block (columns).
/// Used by: `hmatrix::lu`.
/// Why: a group keeps the rate of a product with several columns, and a
/// block of right-hand sides gives several groups to run side by side.
/// Machine: measured on a 64-core Ryzen Threadripper 9980X (16128 unknowns,
/// complex `f64`, 10 solves) across group widths 1, 2, 4 and 8: width 2
/// yields 8 groups for 16 right-hand sides and 32 groups for 64, matching
/// width 1 at 16 to 48 threads while keeping single-thread and 64-RHS
/// throughput high.
/// Contract: bits (the products of a group depend on its width), not on
/// the thread count.
pub const SWEEP_GROUP_COLS: usize = 2;

/// Columns per fixed-width group when splitting a wide leaf triangular solve
/// across workers during hierarchical elimination (columns).
/// Used by: `hmatrix::lu`, `hmatrix::ldlt`.
/// Why: a group of 16 columns keeps GEMM and triangular-solve kernels at full
/// SIMD width while exposing column-level parallelism across large pivot
/// subtrees during `Op::Solve`. The group width is fixed and does not depend
/// on the thread count, so every thread count produces identical bits.
/// Contract: timing (the column groups do not depend on the thread count).
pub const SOLVE_LEAF_COL_GROUP: usize = 16;

/// Minimum target column count required to split a leaf triangular solve into
/// [`SOLVE_LEAF_COL_GROUP`]-column groups during hierarchical elimination
/// (columns).
/// Used by: `hmatrix::lu`, `hmatrix::ldlt`.
/// Why: targets with at least 32 columns form at least two groups of
/// [`SOLVE_LEAF_COL_GROUP`] columns, so splitting amortizes pool dispatch cost
/// on large pivot subtrees without fragmenting narrow low-rank blocks.
/// Contract: timing (the split threshold does not depend on the thread count).
pub const SOLVE_LEAF_COL_MIN: usize = 32;

/// Maximum incoming `Op::Product` operations accumulated sequentially into one
/// leaf spot of the static binary reduction tree before splitting across two
/// parallel sub-spots combined by `Op::Combine` (1).
/// Used by: `hmatrix::plan`.
/// Why: grouping up to four products per reduction leaf keeps low-fan-in spots
/// untouched in L1 cache and cuts temporary `Sum` spots and `Graph::run`
/// spawns on high-fan-in spots while still shortening `K`-deep chains
/// (`K = 16..150`) to `4 + ceil(log2(K / 4))` depth.
/// Machine: measured on a 64-core AMD Ryzen Threadripper 9980X (`64x8`,
/// `128x4`, `128x8`, `PA180b` and `PA180s`).
/// Contract: rounding (static binary reduction tree shape, independent of the
/// thread count).
pub const REDUCTION_LEAF_PRODUCTS: usize = 4;

/// Minimum row slabs targeted for a coupling schedule of a hierarchical
/// triangular solve (1).
/// Used by: `hmatrix::product`.
/// Why: 64 is a power of two that divides 1, 2, 4, 8, 16, 32 and 64 threads
/// evenly without leaving 16 of 64 cores idle on large coupling blocks, while
/// leaving [`PRODUCT_SLABS_MIN`] unchanged for standalone `HMatrix` products.
/// Machine: measured on a 64-core AMD Ryzen Threadripper 9980X (`128x8`
/// complex `f32` `HLdlt`, 64 and 96 right-hand sides).
/// Contract: rounding (slab cut boundaries for coupling schedules), not on
/// the thread count.
pub const COUPLING_SLABS_MIN: usize = 64;

/// Minimum right-hand-side columns per panel when splitting a coupling
/// schedule with fewer than [`COUPLING_SLABS_MIN`] row slabs across columns
/// (columns).
/// Used by: `hmatrix::product`.
/// Why: coupling blocks with fewer than 64 row slabs are L2/L3-resident
/// (under 2 MiB) and otherwise leave 32 to 56 of 64 cores idle; splitting
/// across column panels of at least 4 columns saturates all 64 cores in one
/// parallel section while keeping SIMD GEMM width efficient.
/// Machine: measured on a 64-core AMD Ryzen Threadripper 9980X (`128x4` and
/// `128x8` complex `f32` `HLdlt`, 16, 64 and 96 right-hand sides).
/// Contract: timing (each column is independent of the panel split and of
/// the thread count).
pub const COUPLING_PANEL_MIN_COLS: usize = 4;

/// Minimum number of right-hand-side columns to parallelize the diagonal
/// pass of `FactorBlocks::apply_passes` across columns instead of diagonal
/// leaves (columns).
/// Used by: `hmatrix::lu`.
/// Why: at 32 or more right-hand sides, column-parallel execution gives
/// contiguous L1/L2 streaming with zero cross-core false sharing across
/// unaligned leaf row counts, whereas fewer right-hand sides keep full
/// thread width by splitting across diagonal leaves.
/// Machine: measured on a 64-core AMD Ryzen Threadripper 9980X.
/// Contract: timing (does not depend on the thread count).
pub const DIAG_COL_PARALLEL_MIN_COLS: usize = 32;

/// Minimum scalar-column work (`stored * cols`) for which an off-diagonal
/// coupling block of an H-LU solve dispatches through its prebuilt slab
/// schedule instead of direct serial block recursion (scalars).
/// Used by: `hmatrix::lu`.
/// Why: for single right-hand sides (`cols = 1`), small mid-tree coupling
/// blocks cost less to recurse directly than to project and slab-schedule,
/// whereas multi-RHS blocks multiply `stored` by `cols` and keep full slab
/// parallelism down to [`SWEEP_GROUP_SCALARS`].
/// Machine: measured on a 64-core Ryzen Threadripper 9980X (16128 unknowns,
/// complex `f64`, 10 solves): gating at 5e5 scalars cuts single-RHS
/// 1-thread solve time from 298 ms to 235 ms without affecting 16-RHS or
/// 64-RHS solves.
/// Contract: rounding (slab cut and projection order against block recursion).
pub const COUPLING_SCHEDULE_MIN_SCALARS: usize = 500_000;

/// ns per entry of a pass over a pattern or a vector (a scan, a copy, a
/// transpose, a fill, a comparison), in ns per entry.
/// Used by: the analysis passes (`scaling::mc64`,
/// `scaling::twosided`, `lu::solver`, `symbolic::supervariables`), the
/// splice of a KLU factor, the Krylov reductions.
/// Why: a streamed entry and a random access.
/// Machine: an estimate, not measured at run time.
/// Contract: timing.
pub const SCAN_NS_PER_ENTRY: f32 = 1.0;

/// ns per entry of a pass that sorts, hashes or takes a logarithm per
/// entry, in ns per entry.
/// Used by: `scaling::mc64`, `lu::solver`, `symbolic::supervariables`.
/// Why: a comparison sort's few passes, a hash, a `ln`.
/// Machine: an estimate, not measured at run time.
/// Contract: timing.
pub const SORT_NS_PER_ENTRY: f32 = 10.0;

/// ns per entry of the symmetrized pattern a fill-reducing ordering takes
/// (ns per entry).
/// Used by: `symbolic::race` (whether the candidates run side by side).
/// Why: a minimum-degree ordering's quotient-graph updates.
/// Machine: an estimate, not measured at run time.
/// Contract: timing.
pub const ORDER_NS_PER_ENTRY: f32 = 50.0;

/// ns per adjacency entry of a coarse-graph contraction, from which a level
/// contracts in parallel blocks (ns per entry).
/// Used by: `symbolic::ordering_graph` (`MetisOptions::parallel_min_edges`
/// left unset).
/// Why: a hash-merge of the matched vertices' adjacencies.
/// Machine: a prior; the section cost it is set against is measured.
/// Contract: timing.
pub const CONTRACT_NS_PER_ENTRY: f32 = 10.0;

/// Entries per chunk of the parallel zero fill of a new factor (entries).
/// Used by: `supernodal::panel::PanelArena::zero_slot`.
/// Why: the factor is often hundreds of MB (41 ms serial on a 465 MB
/// factor); 64k entries per chunk keep the scheduling overhead negligible.
/// Contract: timing.
pub const ZERO_FILL_CHUNK: usize = 1 << 16;

/// A spinning KLU replay worker yields its thread once every this many
/// spins plus one, a power of two minus one used as a mask (spins).
/// Used by: `KluSolver::refactor` (pipelined replay wait).
/// Why: rarely enough not to slow a short wait, often enough not to starve
/// the worker it waits for on an oversubscribed machine.
/// Contract: timing.
pub const SPIN_YIELD_MASK: u32 = 0x3FF;

/// Scalars of the blocks that one slab of the product of a hierarchical
/// matrix reads (scalars). The output is cut into slabs of this work, each
/// written by one task.
/// Used by: `hmatrix::product`.
/// Why: the slabs follow from the matrix alone and from no thread count,
/// so the product has the same bits on any machine. Smaller slabs balance
/// the tasks better at the end of a pass and cut more blocks of low rank
/// into pieces, each of which is a product of its own.
/// Machine: measured on a machine of 32 hardware threads in single
/// precision. A product of a matrix of 567 M scalars (147456 unknowns) with
/// 64 vectors on 16 threads takes 0.48 s with slabs of 24 M scalars, 0.35 s
/// with 12 M, 0.31 s with 6 M and 0.30 s with 3 M. A product of a matrix
/// of 118 M scalars (36864 unknowns) with one vector on 4 threads takes
/// 0.022 s with slabs of 5 M scalars, 0.024 s with 2.5 M and 0.028 s with
/// 1.2 M.
/// Contract: rounding (the order of the sums of a product).
pub const PRODUCT_SLAB_SCALARS: usize = 5_000_000;

/// Slabs that the product of a hierarchical matrix cuts its output into at
/// the least (1).
/// Used by: `hmatrix::product`.
/// Why: a matrix of fewer scalars than this many slabs of
/// [`PRODUCT_SLAB_SCALARS`] would be written by fewer tasks than the
/// machine has threads.
/// Machine: measured on 16 threads with 32 vectors on symmetric matrices of
/// a method-of-moments operator with leaves of 32, rounded to single
/// precision. A product of 15 M scalars (24901 unknowns) takes 0.025 s in
/// 3 slabs and 0.014 s in 48, and one of 56 M scalars (82710 unknowns)
/// takes 0.062 s in 11 slabs and 0.054 s in 48. A matrix of 118 M scalars
/// takes the same time in 24, 48 and 96 slabs with 64 vectors.
/// Contract: rounding (the order of the sums of a product).
pub const PRODUCT_SLABS_MIN: usize = 48;
