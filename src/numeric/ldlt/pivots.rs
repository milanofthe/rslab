//! The block diagonal and the pivot permutation of a sparse LDL^T factor.

use crate::refine::PivotFloor;
use crate::scalar::Scalar;

#[derive(Debug, Clone)]
pub(crate) struct LdltPivots<T> {
    pub n: usize,
    /// Diagonal of the block-diagonal `D`, length `n`.
    pub d_diag: Vec<T>,
    /// Sub-diagonal of `D`, length `n`: `d_subdiag[k]` is the `(k+1, k)`
    /// entry of a 2x2 block starting at column `k`, zero elsewhere.
    pub d_subdiag: Vec<T>,
    /// Precomputed diagonal of `D^{-1}`, length `n`. For a 1x1 pivot at `k`
    /// this holds `1 / d_diag[k]`; for a 2x2 block at `(k, k+1)` it holds
    /// `(d22 / det, d11 / det)`.
    pub d_inv_diag: Vec<T>,
    /// Precomputed sub-diagonal of `D^{-1}`, length `n`: `-d21 / det` at the
    /// start of each 2x2 block, zero elsewhere.
    pub d_inv_subdiag: Vec<T>,
    /// True if any 1x1 pivot or 2x2 determinant was zero (so a solve must
    /// report `NumericallyRankDeficient`).
    pub singular: bool,
    /// `true` at the first column of each 2x2 pivot block.
    pub two_by_two: Vec<bool>,
    /// `perm[e]` is the original index eliminated at position `e`.
    pub perm: Vec<usize>,
    /// Parent of every supernode (`usize::MAX` for a root).
    pub supernode_parent: Vec<usize>,
    /// The pivot floors: the factor is of `A + E`, these the entries of `E`
    /// (on the diagonal; a lifted 2x2 block is two).
    pub floors: Vec<PivotFloor<T>>,
    /// Inertia of the factored matrix (advisory for complex symmetric).
    pub inertia: crate::inertia::Inertia,
}

impl<T: Scalar> LdltPivots<T> {
    pub(crate) fn inv_of(
        d_diag: &[T],
        d_subdiag: &[T],
        two_by_two: &[bool],
    ) -> (Vec<T>, Vec<T>, bool) {
        let n = d_diag.len();
        let mut inv_diag = vec![T::zero(); n];
        let mut inv_sub = vec![T::zero(); n];
        let mut singular = false;
        let mut k = 0;
        while k < n {
            if two_by_two[k] {
                let (d11, d21, d22) = (d_diag[k], d_subdiag[k], d_diag[k + 1]);
                let det = d11 * d22 - d21 * d21;
                if det == T::zero() {
                    singular = true;
                } else {
                    let detinv = det.recip();
                    inv_diag[k] = d22 * detinv;
                    inv_diag[k + 1] = d11 * detinv;
                    inv_sub[k] = (T::zero() - d21) * detinv;
                }
                k += 2;
            } else {
                let d = d_diag[k];
                if d == T::zero() {
                    singular = true;
                } else {
                    inv_diag[k] = d.recip();
                }
                k += 1;
            }
        }
        (inv_diag, inv_sub, singular)
    }
}

impl<T> LdltPivots<T> {
    pub(crate) fn heap_bytes(&self) -> u64 {
        use crate::memory::vec_bytes;
        vec_bytes(&self.d_diag)
            + vec_bytes(&self.d_subdiag)
            + vec_bytes(&self.d_inv_diag)
            + vec_bytes(&self.d_inv_subdiag)
            + vec_bytes(&self.two_by_two)
            + vec_bytes(&self.perm)
            + vec_bytes(&self.supernode_parent)
            + vec_bytes(&self.floors)
    }
}
