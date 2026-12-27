//! Krylov iteration for complex-symmetric systems, preconditioned by an RSLAB
//! factorization.
//!
//! The target use is **3D EM FEM / MOM**: large complex-symmetric `A = A^T`
//! (PARDISO `mtype 6`) systems solved iteratively, with a robust, memory-light
//! RSLAB factorization (static-pivoted, optionally `f32`) as the
//! preconditioner. The iterative method of choice for `A = A^T` is **COCG**
//! (Conjugate Orthogonal Conjugate Gradient, van der Vorst & Melissen 1990):
//! structurally CG, but every inner product is the *unconjugated* bilinear
//! form `x^T y = sum x_i y_i` - the correct geometry for a complex-symmetric (not
//! Hermitian) operator. For `T = f64` it reduces exactly to preconditioned CG.
//!
//! The [`Preconditioner`] trait decouples the iteration from the factorization
//! precision: an `f64` factor applies directly; an `f32` factor (memory-halved)
//! down-/up-casts inside `apply`, while the iteration itself always runs in the
//! working precision `T`.
//!
//! ## Orthogonalization (GMRES paths)
//!
//! - **[`gmres`] and [`gmres_block`] ([`BlockGmres`]):** *classical* Gram-Schmidt
//!   with an unconditional second pass, delayed to the next step (**DCGS2**,
//!   Bielich, Langou, Thomas, Swirydowicz, Yamazaki, Boman, Parallel Computing
//!   2022). Single-RHS [`gmres`] delegates to [`gmres_block`] with `s = 1`, so
//!   both share the same thread-parallel, thread-count deterministic, SIMD-blocked
//!   orthogonalization.
//! - **Recycled [`gmres_recycled`]:** *modified* Gram-Schmidt against the
//!   recycled and Arnoldi bases with a conditional DGKS second pass triggered
//!   when one sweep cancels more than `1/sqrt2` of `||w||`.

use super::simd;

mod arnoldi;
mod block;
mod cg;
mod closures;
mod gmres;
mod operator;
mod recycle;
mod result;
mod settings;
#[cfg(test)]
mod tests;
mod util;
#[cfg(test)]
mod warmstart_tests;

pub use arnoldi::BlockArnoldi;
pub use block::{gmres_block, BlockGmres, GmresInfo, GmresWork};
pub use cg::{cocg, cocr};
pub use closures::{FnOperator, FnPreconditioner};
pub use gmres::gmres;
#[doc(hidden)]
pub use operator::ApplyMode;
pub use operator::{
    Factorization, LinearOperator, LowPrecisionLu, LowPrecisionPreconditioner, MixedPrecision,
    NoPreconditioner, Preconditioner,
};
pub use recycle::{gmres_recycled, Recycle, RecycleScalar};
pub use result::{BlockKrylovResult, BlockProgress, KrylovResult, StepProgress, StopReason};
pub use settings::{BasisSwitch, BlockBasis, KrylovSettings, KrylovTuning};
