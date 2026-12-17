//! General (unsymmetric) sparse matrix in CSC form.
//!
//! [`CscMatrix`](crate::sparse::csc::CscMatrix) stores only the lower triangle
//! of a *symmetric* matrix. The unsymmetric LU path
//! ([`crate::numeric::lu`]) needs the **full** matrix with both
//! triangles and genuinely distinct `A_ij != A_ji`; this type provides that.

use crate::error::RslabError;
use crate::scalar::Scalar;
use crate::sparse::layout::CscLayout;
use crate::sparse::{demote_parts, validate_csc};

/// A general sparse matrix in compressed-sparse-column form. Every stored entry
/// is kept as given (no symmetry assumption). Column `j` occupies
/// `col_ptr[j]..col_ptr[j+1]` of `row_idx`/`values`, sorted by row with
/// duplicates summed.
#[derive(Debug, Clone)]
pub struct GeneralCsc<T> {
    pub n: usize,
    pub col_ptr: Vec<usize>,
    pub row_idx: Vec<usize>,
    pub values: Vec<T>,
}

impl<T: Scalar> GeneralCsc<T> {
    /// This matrix in the lower-precision field (same pattern), the input of
    /// a [`MixedPrecision`](crate::MixedPrecision) factor.
    pub fn demoted(&self) -> GeneralCsc<T::Low> {
        demote_parts(self.n, &self.col_ptr, &self.row_idx, &self.values)
    }

    /// Build from `(row, col, value)` triplets. Indices are 0-based; duplicates
    /// are summed in entry order; rows within a column are sorted. For many
    /// value sets on one pattern, build the [`CscLayout`] once and
    /// [`scatter`](CscLayout::scatter) into it.
    pub fn from_triplets(
        n: usize,
        rows: &[usize],
        cols: &[usize],
        vals: &[T],
    ) -> Result<Self, RslabError> {
        if rows.len() != cols.len() || cols.len() != vals.len() {
            return Err(RslabError::InvalidInput(
                "GeneralCsc::from_triplets: rows/cols/vals length mismatch".to_string(),
            ));
        }
        Ok(CscLayout::new(n, rows, cols)?.assemble(vals))
    }

    /// The dense `n x n` matrix `a` in row-major order (`a[i * n + j]` is
    /// entry `(i, j)`), its exact zeros left out of the pattern.
    pub fn from_dense_row_major(n: usize, a: &[T]) -> Result<Self, RslabError> {
        Self::from_dense_row_major_with(n, a, |_| 0, "GeneralCsc")
    }

    pub(crate) fn from_dense_row_major_with(
        n: usize,
        a: &[T],
        first_row: impl Fn(usize) -> usize,
        ty: &str,
    ) -> Result<Self, RslabError> {
        if a.len() != n * n {
            return Err(RslabError::InvalidInput(format!(
                "{ty}::from_dense_row_major: {} entries for n = {n}",
                a.len()
            )));
        }
        let mut m = GeneralCsc {
            n,
            col_ptr: Vec::with_capacity(n + 1),
            row_idx: Vec::new(),
            values: Vec::new(),
        };
        m.col_ptr.push(0);
        for j in 0..n {
            for i in first_row(j)..n {
                let v = a[i * n + j];
                if v != T::zero() {
                    m.row_idx.push(i);
                    m.values.push(v);
                }
            }
            m.col_ptr.push(m.values.len());
        }
        Ok(m)
    }

    /// Number of stored nonzeros.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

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

    /// Validate structural invariants - the full canonical-form contract the
    /// numeric paths rely on, mirroring the X6-hardened
    /// [`CscMatrix::validate`](crate::sparse::csc::CscMatrix::validate):
    /// lengths, `col_ptr[0] == 0`, monotone `col_ptr`, in-bounds rows, and
    /// **strictly increasing** row indices per column (which implies both
    /// sortedness and duplicate-freeness).
    ///
    /// The strict-increase check is load-bearing for correctness, not just
    /// hygiene: the KLU factorization scatters column values by *assignment*
    /// (`x[pre] = v`), so a duplicate row entry would silently overwrite its
    /// partner instead of summing, a wrong factor with no error, while
    /// [`matvec`](Self::matvec) sums duplicates. `from_triplets` always
    /// produces the canonical form; this guards hand-constructed matrices
    /// (the fields are `pub`).
    pub fn validate(&self) -> Result<(), RslabError> {
        validate_csc(
            self.n,
            &self.col_ptr,
            &self.row_idx,
            self.values.len(),
            false,
            "GeneralCsc",
        )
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
