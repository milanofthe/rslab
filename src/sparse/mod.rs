pub mod csc;
pub mod general;
pub mod layout;
pub mod pattern;
pub mod rhs;

use crate::error::RslabError;
use crate::scalar::Scalar;
use general::GeneralCsc;

pub(crate) fn validate_csc(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    values_len: usize,
    lower_only: bool,
    ty: &str,
) -> Result<(), RslabError> {
    if col_ptr.len() != n + 1 {
        return Err(RslabError::InvalidInput(format!(
            "{ty}: col_ptr length {} != n+1={}",
            col_ptr.len(),
            n + 1
        )));
    }
    if row_idx.len() != values_len {
        return Err(RslabError::InvalidInput(format!(
            "{ty}: row_idx and values length mismatch"
        )));
    }
    if col_ptr[0] != 0 {
        return Err(RslabError::InvalidInput(format!(
            "{ty}: col_ptr[0] must be 0, got {}",
            col_ptr[0]
        )));
    }
    if col_ptr[n] != row_idx.len() {
        return Err(RslabError::InvalidInput(format!("{ty}: col_ptr[n] != nnz")));
    }
    for j in 0..n {
        if col_ptr[j + 1] < col_ptr[j] {
            return Err(RslabError::InvalidInput(format!(
                "{ty}: col_ptr not monotonically non-decreasing at column {j} ({} > {})",
                col_ptr[j],
                col_ptr[j + 1]
            )));
        }
    }
    for j in 0..n {
        let (start, end) = (col_ptr[j], col_ptr[j + 1]);
        for k in start..end {
            let r = row_idx[k];
            if r >= n {
                return Err(RslabError::InvalidInput(format!(
                    "{ty}: row index {r} out of bounds in column {j}"
                )));
            }
            if lower_only && r < j {
                return Err(RslabError::InvalidInput(format!(
                    "{ty}: row index {r} in column {j} is upper-triangle; \
                     CscMatrix stores only the lower triangle (row >= col)"
                )));
            }
            if k > start && r <= row_idx[k - 1] {
                return Err(RslabError::InvalidInput(format!(
                    "{ty}: row indices not strictly increasing in column {j} \
                     ({} then {r}); sort and sum duplicates (see from_triplets)",
                    row_idx[k - 1]
                )));
            }
        }
    }
    Ok(())
}

pub(crate) fn demote_parts<T: Scalar>(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[T],
) -> GeneralCsc<T::Low> {
    GeneralCsc {
        n,
        col_ptr: col_ptr.to_vec(),
        row_idx: row_idx.to_vec(),
        values: values.iter().map(|&v| v.demote()).collect(),
    }
}
