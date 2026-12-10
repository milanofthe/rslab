//! Small dense complex linear algebra for the projected matrices of Krylov
//! methods: [`lu_solve`], the [`Schur`] form with eigenvectors and shifted
//! solves, [`eigen`]. Real or complex matrices of any shape: the triangle of
//! the QR factorization [`qr_triangle`], [`least_squares`] and the [`svd`].
//! The dense kernels of the factorizations (`gemm_backend`) are internal.

pub(crate) mod eig;
pub(crate) mod gemm_backend;
mod general;
pub(crate) mod lu;
pub(crate) mod mat;
#[cfg(test)]
pub(crate) mod matrix;
pub(crate) mod qr;
mod roots;
mod small;
pub(crate) mod svd;
#[cfg(test)]
pub(crate) mod tests;

pub use general::{least_squares, qr_triangle, svd, Svd};
pub use roots::{log_abs_det, pencil_roots, PencilRoot};
pub use small::{eigen, lu_solve, Eigen, Schur};
