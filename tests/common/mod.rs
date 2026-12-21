pub mod constants;
pub mod grid;
pub mod hmatrix;
pub mod pool;
pub mod residual;

pub use pool::on;
pub use residual::backward_error;
pub use rslab::{CscMatrix, GeneralCsc, RefineOperator, Scalar};
