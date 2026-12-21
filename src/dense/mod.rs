//! Dense linear algebra: [`lu_solve`] and [`eigen`] for the projected
//! matrices of Krylov methods, the [`Schur`] form of a real or complex matrix
//! and its [`eigenvalues`] (with eigenvectors and shifted solves for a
//! complex one). Real or complex matrices of any shape: the triangle of
//! the QR factorization [`qr_triangle`], [`least_squares`], the [`svd`], and
//! strided matrix products ([`gemm()`], [`gemm_conj`] on [`MatRef`] and
//! [`MatMut`]). The raw GEMM dispatcher (`gemm_backend`) is internal.

pub(crate) mod batch_lu;
pub(crate) mod eig;
pub(crate) mod gemm_backend;
mod general;
pub(crate) mod hessenberg;
pub(crate) mod ldlt;
pub(crate) mod lu;
pub(crate) mod mat;
#[cfg(test)]
pub(crate) mod matrix;
pub(crate) mod qr;
mod roots;
pub(crate) mod schur;
mod small;
pub(crate) mod svd;
#[cfg(test)]
pub(crate) mod tests;

pub use batch_lu::{solve_batch_into, solve_batch_scratch_len};
pub use general::{least_squares, qr_triangle, svd, Svd};
pub use lu::{solve_dense_into, solve_dense_many_into, solve_dense_scratch_len, DenseLu};
pub use mat::{gemm, gemm_conj, MatMut, MatRef};
pub use roots::{log_abs_det, pencil_roots, PencilRoot};
pub use small::{eigen, eigenvalues, lu_solve, Eigen, Schur};
