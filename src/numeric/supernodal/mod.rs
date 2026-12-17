//! The supernodal machinery shared by the LDL^T and LU factorizations: the
//! left-looking schedule and its dependency-count scheduler, the per-node
//! cmod plan, the panel storage the factors live in, and the tree-parallel
//! triangular solves.

pub(crate) mod analysis;
mod forest;
mod input;
mod node;
pub(crate) mod panel;
mod schedule;
pub(crate) mod solve;
mod store;

pub(crate) use forest::{ll_forest, node_overhead as forest_node_overhead};
pub(crate) use input::{Input, InputProgram};
pub(crate) use node::{
    accept_pivot, accumulate_row_weights, cut, cut_2d, gather_panel_cols, gemm_outer,
    index_landing, merge_updaters, run_part_chunks, schur_tile_dims, schur_tiles,
    static_pivot_floor, unit_row_range, unit_share, CmodPlan, FactorCtx, Gloc, Span,
};
pub(crate) use schedule::{emit_refcount_offsets, Li, LlSchedule};
pub(crate) use store::{Cells, PanelPtr, ScratchPool};
