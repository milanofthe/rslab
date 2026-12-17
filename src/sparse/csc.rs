use crate::error::RslabError;
use crate::scalar::Scalar;
use crate::sparse::general::GeneralCsc;
use crate::sparse::layout::CscLayout;
use crate::sparse::pattern::symmetric_pattern_usize;
use crate::sparse::{demote_parts, validate_csc};

pub use crate::sparse::pattern::{symmetric_pattern, CscPattern, PatternIndex};

/// Compressed Sparse Column (CSC) matrix storage for symmetric matrices.
///
/// Only the lower triangle is stored. `col_ptr[j]..col_ptr[j+1]` gives the
/// range of entries in column j. Row indices within each column are sorted
/// in ascending order.
///
/// Generic over the scalar field `T` (defaulting to `f64`): `T = f64` is the
/// real symmetric path, `T = Complex<f64>` the complex-symmetric (PARDISO
/// `mtype 6`) path. The sparsity structure (`col_ptr`/`row_idx`) is
/// scalar-agnostic; only `values` carries the field.
#[derive(Debug, Clone)]
pub struct CscMatrix<T = f64> {
    pub n: usize,
    pub col_ptr: Vec<usize>,
    pub row_idx: Vec<usize>,
    pub values: Vec<T>,
}

impl<T: Scalar> CscMatrix<T> {
    fn from_raw<U>(g: GeneralCsc<U>) -> CscMatrix<U> {
        CscMatrix {
            n: g.n,
            col_ptr: g.col_ptr,
            row_idx: g.row_idx,
            values: g.values,
        }
    }

    /// This matrix in the lower-precision field (same pattern), the input of
    /// a [`MixedPrecision`](crate::MixedPrecision) factor.
    pub fn demoted(&self) -> CscMatrix<T::Low> {
        Self::from_raw(demote_parts(
            self.n,
            &self.col_ptr,
            &self.row_idx,
            &self.values,
        ))
    }

    /// Number of stored nonzeros (lower triangle only).
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// The lower triangle of the dense symmetric `n x n` matrix `a` in
    /// row-major order (`a[i * n + j]` is entry `(i, j)`, the upper triangle
    /// is not read), its exact zeros left out of the pattern.
    pub fn from_dense_row_major(n: usize, a: &[T]) -> Result<Self, RslabError> {
        Ok(Self::from_raw(GeneralCsc::from_dense_row_major_with(
            n,
            a,
            |j| j,
            "CscMatrix",
        )?))
    }

    /// Build a CSC matrix from coordinate (triplet) format.
    ///
    /// Entries must be lower-triangle (row >= col). Duplicate entries are summed.
    /// Row indices within each column are sorted.
    pub fn from_triplets(
        n: usize,
        rows: &[usize],
        cols: &[usize],
        vals: &[T],
    ) -> Result<Self, RslabError> {
        if rows.len() != cols.len() || cols.len() != vals.len() {
            return Err(RslabError::InvalidInput(
                "triplet arrays must have equal length".to_string(),
            ));
        }

        for (k, (&r, &c)) in rows.iter().zip(cols).enumerate() {
            if r >= n || c >= n {
                return Err(RslabError::InvalidInput(format!(
                    "triplet {k} ({r}, {c}) out of bounds for n={n}"
                )));
            }
            if r < c {
                return Err(RslabError::InvalidInput(format!(
                    "triplet {k} ({r}, {c}) is upper-triangle; \
                     CscMatrix stores only the lower triangle (row >= col)"
                )));
            }
        }
        Ok(Self::from_raw(
            CscLayout::new(n, rows, cols)?.assemble(vals),
        ))
    }

    /// Validate the CSC structure.
    pub fn validate(&self) -> Result<(), RslabError> {
        validate_csc(
            self.n,
            &self.col_ptr,
            &self.row_idx,
            self.values.len(),
            true,
            "CscMatrix",
        )
    }

    /// Expand the lower-triangle CSC to a full symmetric sparsity pattern
    /// (see the free function `symmetric_pattern`).
    pub fn symmetric_pattern(&self) -> CscPattern {
        symmetric_pattern_usize(self.n, &self.col_ptr, &self.row_idx)
    }

    /// Symmetric matrix-vector product: y = A * x.
    ///
    /// Uses only the stored lower triangle; implicitly applies symmetry.
    pub fn symv(&self, x: &[T], y: &mut [T]) {
        for yi in y.iter_mut().take(self.n) {
            *yi = T::zero();
        }
        for j in 0..self.n {
            let xj = x[j];
            let mut acc = T::zero();
            for k in self.col_ptr[j]..self.col_ptr[j + 1] {
                let i = self.row_idx[k];
                let v = self.values[k];
                y[i] = y[i] + v * xj;
                if i != j {
                    acc = acc + v * x[i];
                }
            }
            y[j] = y[j] + acc;
        }
    }

    #[cfg(test)]
    pub(crate) fn to_dense(&self) -> crate::dense::matrix::SymmetricMatrix<T> {
        let mut buf = vec![T::zero(); self.n * self.n];
        for j in 0..self.n {
            let col = j * self.n;
            for k in self.col_ptr[j]..self.col_ptr[j + 1] {
                let i = self.row_idx[k];
                debug_assert!(i >= j);
                buf[col + i] = self.values[k];
            }
        }
        crate::dense::matrix::SymmetricMatrix {
            n: self.n,
            data: buf,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_constants::{gamma, U64};

    fn sample_3x3() -> CscMatrix {
        CscMatrix::from_triplets(
            3,
            &[0, 1, 1, 2, 2],
            &[0, 0, 1, 1, 2],
            &[2.0, -1.0, 3.0, -1.0, 4.0],
        )
        .unwrap()
    }

    #[test]
    fn test_from_triplets_basic() {
        let m = sample_3x3();
        assert_eq!(m.n, 3);
        assert_eq!(m.nnz(), 5);
        m.validate().unwrap();
    }

    #[test]
    fn test_from_triplets_duplicate_summing() {
        let m = CscMatrix::from_triplets(2, &[0, 0, 1], &[0, 0, 1], &[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(m.nnz(), 2);
        assert_eq!(m.values[0], 3.0);
        assert_eq!(m.values[1], 3.0);
    }

    #[test]
    fn test_symmetric_pattern() {
        let m = sample_3x3();
        let pat = m.symmetric_pattern();
        assert_eq!(pat.n, 3);
        assert_eq!(pat.col_ptr[3], 7);

        assert_eq!(&pat.row_idx[pat.col_ptr[0]..pat.col_ptr[1]], &[0, 1]);
        assert_eq!(&pat.row_idx[pat.col_ptr[1]..pat.col_ptr[2]], &[0, 1, 2]);
        assert_eq!(&pat.row_idx[pat.col_ptr[2]..pat.col_ptr[3]], &[1, 2]);
    }

    #[test]
    fn test_symv() {
        let m = sample_3x3();
        let x = [1.0, 2.0, 3.0];
        let mut y = [0.0; 3];
        m.symv(&x, &mut y);
        assert_eq!(y, [0.0, 2.0, 10.0]);
    }

    #[test]
    fn test_to_dense_roundtrip() {
        let m = sample_3x3();
        let dense = m.to_dense();
        assert_eq!(dense.get(0, 0), 2.0);
        assert_eq!(dense.get(1, 0), -1.0);
        assert_eq!(dense.get(0, 1), -1.0);
        assert_eq!(dense.get(1, 1), 3.0);
        assert_eq!(dense.get(2, 1), -1.0);
        assert_eq!(dense.get(1, 2), -1.0);
        assert_eq!(dense.get(2, 2), 4.0);
        assert_eq!(dense.get(2, 0), 0.0);
    }

    #[test]
    fn test_validate_rejects_bad_input() {
        let mut m = sample_3x3();
        m.row_idx[0] = 5;
        assert!(m.validate().is_err());
    }

    #[test]
    fn test_from_triplets_rejects_upper_triangle() {
        let lower = CscMatrix::from_triplets(2, &[0, 1, 1], &[0, 0, 1], &[2.0, 1.0, 2.0]).unwrap();
        lower.validate().unwrap();

        let err = CscMatrix::from_triplets(2, &[0, 0, 1], &[0, 1, 1], &[2.0, 1.0, 2.0])
            .expect_err("upper-triangle triplet must be rejected");
        let msg = format!("{}", err);
        assert!(
            msg.contains("upper-triangle"),
            "error should mention upper-triangle, got: {}",
            msg
        );
    }

    #[test]
    fn test_validate_rejects_upper_triangle_row() {
        let mut m = sample_3x3();
        m.row_idx[2] = 0;
        let err = m
            .validate()
            .expect_err("validate must reject upper-triangle row");
        let msg = format!("{}", err);
        assert!(
            msg.contains("upper-triangle"),
            "error should mention upper-triangle, got: {}",
            msg
        );
    }

    #[test]
    fn complex_storage_symv_and_dense() {
        use num_complex::Complex;
        let c = |re, im| Complex::new(re, im);
        let m: CscMatrix<Complex<f64>> = CscMatrix::from_triplets(
            2,
            &[0, 1, 1],
            &[0, 0, 1],
            &[c(1.0, 1.0), c(2.0, 0.0), c(3.0, -1.0)],
        )
        .unwrap();
        m.validate().unwrap();
        assert_eq!(m.nnz(), 3);

        let x = [c(1.0, 0.0), c(0.0, 1.0)];
        let mut y = [c(0.0, 0.0); 2];
        m.symv(&x, &mut y);
        assert_eq!(y[0], c(1.0, 3.0));
        assert_eq!(y[1], c(3.0, 3.0));

        let dense = m.to_dense();
        assert_eq!(dense.get(0, 0), c(1.0, 1.0));
        assert_eq!(dense.get(1, 0), c(2.0, 0.0));
        assert_eq!(dense.get(0, 1), c(2.0, 0.0));
        assert_eq!(dense.get(1, 1), c(3.0, -1.0));
    }

    #[test]
    fn test_diagonal_matrix() {
        let m: CscMatrix =
            CscMatrix::from_triplets(3, &[0, 1, 2], &[0, 1, 2], &[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(m.nnz(), 3);
        let pat = m.symmetric_pattern();
        assert_eq!(pat.col_ptr[3], 3);
    }

    #[test]
    fn test_empty_matrix() {
        let m: CscMatrix = CscMatrix::from_triplets(3, &[], &[], &[]).unwrap();
        assert_eq!(m.nnz(), 0);
        m.validate().unwrap();
        let pat = m.symmetric_pattern();
        assert_eq!(pat.col_ptr[3], 0);
    }

    #[test]
    fn test_kkt_structure() {
        let m: CscMatrix<f64> = CscMatrix::from_triplets(
            3,
            &[0, 1, 2, 2, 2],
            &[0, 1, 0, 1, 2],
            &[2.0, 3.0, 1.0, 1.0, -1e-8],
        )
        .unwrap();
        assert_eq!(m.nnz(), 5);
        m.validate().unwrap();

        let x = [1.0, 1.0, 1.0];
        let mut y = [0.0; 3];
        m.symv(&x, &mut y);
        assert_eq!(y[0], 3.0);
        assert_eq!(y[1], 4.0);
        let small = m.values[m.col_ptr[2]];
        assert!((y[2] - (2.0 + small)).abs() <= gamma(2, U64) * (2.0 - small));
    }

    #[test]
    fn validate_rejects_non_monotone_col_ptr() {
        let m = CscMatrix {
            n: 3,
            col_ptr: vec![0, 2, 1, 2],
            row_idx: vec![0, 2],
            values: vec![1.0, 1.0],
        };
        let err = m
            .validate()
            .expect_err("non-monotone col_ptr must be rejected (X6)");
        let msg = format!("{}", err);
        assert!(
            msg.contains("col_ptr") && msg.contains("monoton"),
            "error should mention non-monotone col_ptr, got: {}",
            msg
        );
    }

    #[test]
    fn validate_rejects_nonzero_col_ptr_start() {
        let m = CscMatrix {
            n: 2,
            col_ptr: vec![1, 1, 2],
            row_idx: vec![0, 1],
            values: vec![1.0, 1.0],
        };
        let err = m
            .validate()
            .expect_err("a col_ptr that does not start at 0 must be rejected (X6)");
        let msg = format!("{}", err);
        assert!(
            msg.contains("col_ptr[0]"),
            "error should mention col_ptr[0], got: {}",
            msg
        );
    }
}
