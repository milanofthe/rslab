//! General (unsymmetric) sparse matrix operations on [`GeneralCsc`].
//!
//! [`CscMatrix`](crate::sparse::csc::CscMatrix) stores only the lower triangle
//! of a symmetric matrix, while [`GeneralCsc`] stores the full matrix with
//! both triangles and distinct `A_ij != A_ji`. Both are aliases of
//! [`Csc`](crate::sparse::csc::Csc).

use crate::scalar::Scalar;

pub use crate::sparse::csc::GeneralCsc;

impl<T: Scalar> GeneralCsc<T> {
    /// General matrix-vector product `y = A x` (no symmetry).
    pub fn matvec(&self, x: &[T], y: &mut [T]) {
        for v in y.iter_mut() {
            *v = T::zero();
        }
        for (j, w) in self.col_ptr.windows(2).enumerate() {
            let xj = x[j];
            for k in w[0]..w[1] {
                let i = self.row_idx[k];
                y[i] = y[i] + self.values[k] * xj;
            }
        }
    }

    /// The transpose `A^T` (also general CSC). Column `i` of `A^T` is row `i` of
    /// `A`.
    pub fn transpose(&self) -> Self {
        let n = self.n;
        let nnz = self.nnz();
        let mut counts = vec![0usize; n];
        for &i in &self.row_idx {
            counts[i] += 1;
        }
        let mut col_ptr = vec![0usize; n + 1];
        for j in 0..n {
            col_ptr[j + 1] = col_ptr[j] + counts[j];
        }
        let mut row_idx = vec![0usize; nnz];
        let mut values = vec![T::zero(); nnz];
        let mut next = col_ptr[..n].to_vec();
        for j in 0..n {
            for k in self.col_ptr[j]..self.col_ptr[j + 1] {
                let i = self.row_idx[k];
                let pos = next[i];
                next[i] += 1;
                row_idx[pos] = j;
                values[pos] = self.values[k];
            }
        }
        Self {
            n,
            col_ptr,
            row_idx,
            values,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canonical() -> GeneralCsc<f64> {
        GeneralCsc::from_triplets(
            3,
            &[0, 2, 1, 0, 2],
            &[0, 0, 1, 2, 2],
            &[1.0, 2.0, 3.0, 4.0, 5.0],
        )
        .unwrap()
    }

    #[test]
    fn validate_accepts_canonical() {
        assert!(canonical().validate().is_ok());
    }

    #[test]
    fn validate_rejects_nonzero_col_ptr_start() {
        let m = GeneralCsc::<f64> {
            n: 2,
            col_ptr: vec![1, 1, 2],
            row_idx: vec![0, 1],
            values: vec![1.0, 1.0],
        };
        let msg = format!("{}", m.validate().unwrap_err());
        assert!(msg.contains("col_ptr[0]"), "got: {msg}");
    }

    #[test]
    fn validate_rejects_non_monotone_col_ptr() {
        let m = GeneralCsc::<f64> {
            n: 3,
            col_ptr: vec![0, 2, 1, 2],
            row_idx: vec![0, 2],
            values: vec![1.0, 1.0],
        };
        let msg = format!("{}", m.validate().unwrap_err());
        assert!(msg.contains("monoton"), "got: {msg}");
    }

    #[test]
    fn validate_rejects_duplicate_rows() {
        let m = GeneralCsc::<f64> {
            n: 2,
            col_ptr: vec![0, 2, 3],
            row_idx: vec![0, 0, 1],
            values: vec![1.0, 2.0, 3.0],
        };
        let msg = format!("{}", m.validate().unwrap_err());
        assert!(msg.contains("strictly increasing"), "got: {msg}");
    }

    #[test]
    fn validate_rejects_unsorted_rows() {
        let m = GeneralCsc::<f64> {
            n: 2,
            col_ptr: vec![0, 2, 3],
            row_idx: vec![1, 0, 1],
            values: vec![1.0, 2.0, 3.0],
        };
        let msg = format!("{}", m.validate().unwrap_err());
        assert!(msg.contains("strictly increasing"), "got: {msg}");
    }

    #[test]
    fn validate_rejects_out_of_bounds_row() {
        let m = GeneralCsc::<f64> {
            n: 2,
            col_ptr: vec![0, 1, 2],
            row_idx: vec![0, 2],
            values: vec![1.0, 1.0],
        };
        let msg = format!("{}", m.validate().unwrap_err());
        assert!(msg.contains("out of bounds"), "got: {msg}");
    }
}
