//! The maximum-product transversal of a general matrix with its scalings,
//! and the preconditioner of a matrix from the factors of its matched form.

use super::mc64::{compute_matching_general, unsymmetric_scaling, Mc64Cache};
use crate::error::RslabError;
use crate::numeric::krylov::Preconditioner;
use crate::parallel::{gather_columns, ScalarRates};
use crate::scalar::Scalar;
use crate::sparse::general::GeneralCsc;

/// The maximum-product transversal of a square matrix `A` (Duff and Koster,
/// On algorithms for permuting large entries to the diagonal of a sparse
/// matrix, SIAM J. Matrix Anal. Appl. 22, 2001): one row for every column
/// and no row for two columns, such that the product of the magnitudes of
/// the matched entries is the largest that any such assignment has, with the
/// row scaling `r` and the column scaling `c` of its dual variables.
///
/// The matched form `B` of `A` has the entries
/// `B[k][j] = r[row_of(k)] * A[row_of(k)][j] * c[j]`, so that row `k` of
/// `B` is the scaled row of `A` that is matched to column `k`. Every
/// diagonal entry of `B` has magnitude one, and no entry of `B` is larger.
/// A factorization that pivots within a part of the matrix alone (the
/// sparse LU of this crate within a supernode, the hierarchical LU within a
/// diagonal leaf) factors this form where the large entries of `A` lie off
/// its diagonal, as they do in saddle-point systems.
///
/// A caller that holds `A` as an operator forms `B` entry by entry from
/// [`row_of`](Self::row_of) and [`scale`](Self::scale), and compresses the
/// blocks of `B` itself: a block of `A` that is compressed to a tolerance
/// and scaled afterwards is not accurate to that tolerance, because the
/// scales differ from row to row.
///
/// ```
/// # fn main() -> Result<(), rslab::RslabError> {
/// use rslab::{GeneralCsc, Transversal};
/// let a = GeneralCsc::from_triplets(2, &[1, 0, 1], &[0, 1, 1], &[4.0, 2.0, 1.0])?;
/// let transversal = Transversal::of(&a)?;
/// assert_eq!((transversal.row_of(0), transversal.row_of(1)), (1, 0));
/// assert!((transversal.scale(0, 0) * 4.0 - 1.0).abs() < 1e-12);
/// # Ok(()) }
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Transversal {
    pub(crate) row_of: Vec<usize>,
    pub(crate) row_scale: Vec<f64>,
    pub(crate) col_scale: Vec<f64>,
}

impl Transversal {
    /// The transversal of `a`. A matrix that holds a part of the entries of
    /// an operator gives a transversal of the operator, which is the
    /// maximum-product one where the part holds the large entries.
    ///
    /// Fails with [`RslabError::StructurallySingular`] where no assignment
    /// matches every column to a row with an entry in it.
    pub fn of<T: Scalar>(a: &GeneralCsc<T>) -> Result<Self, RslabError> {
        Self::complete(compute_matching_general(a)?).map_err(|_| RslabError::StructurallySingular)
    }

    pub(crate) fn complete(cache: Mc64Cache) -> Result<Self, usize> {
        if cache.n_matched < cache.perm.len() {
            return Err(cache.n_matched);
        }
        let (row_scale, col_scale) = unsymmetric_scaling(&cache);
        Ok(Transversal {
            row_of: cache.perm,
            row_scale,
            col_scale,
        })
    }

    /// The order of the matrix.
    pub fn n(&self) -> usize {
        self.row_of.len()
    }

    /// The row of the matrix that is matched to column `col`: row `col` of
    /// the matched form.
    pub fn row_of(&self, col: usize) -> usize {
        self.row_of[col]
    }

    /// The factor of the entry in row `k` and column `j` of the matched
    /// form: `r[row_of(k)] * c[j]`, the product of
    /// [`row_scale`](Self::row_scale) and [`col_scale`](Self::col_scale).
    pub fn scale(&self, k: usize, j: usize) -> f64 {
        self.row_scale(k) * self.col_scale(j)
    }

    /// The factor of row `k` of the matched form, `r[row_of(k)]`: what
    /// scales the rows of a factor of a block of the matched form.
    pub fn row_scale(&self, k: usize) -> f64 {
        self.row_scale[self.row_of[k]]
    }

    /// The factor of column `j` of the matched form, `c[j]`.
    pub fn col_scale(&self, j: usize) -> f64 {
        self.col_scale[j]
    }

    pub(crate) fn row_map(&self) -> Vec<usize> {
        let mut map = vec![0usize; self.row_of.len()];
        for (k, &row) in self.row_of.iter().enumerate() {
            map[row] = k;
        }
        map
    }

    /// The preconditioner of the matrix from `factors` of its matched form,
    /// an exact factorization or an approximate one.
    pub fn around<F>(self, factors: F) -> Matched<F> {
        Matched {
            transversal: self,
            factors,
        }
    }
}

/// A [`Preconditioner`] of a matrix `A` from the factors of its matched
/// form `B = P D_r A D_c` ([`Transversal::around`]):
/// `A^-1 b = D_c B^-1 (P D_r b)`.
#[derive(Clone, Debug)]
pub struct Matched<F> {
    transversal: Transversal,
    factors: F,
}

impl<F> Matched<F> {
    /// The transversal of the matrix.
    pub fn transversal(&self) -> &Transversal {
        &self.transversal
    }

    /// The factors of the matched form.
    pub fn factors(&self) -> &F {
        &self.factors
    }
}

impl<T: Scalar, F: Preconditioner<T>> Preconditioner<T> for Matched<F> {
    fn apply(&self, r: &[T], z: &mut [T]) -> Result<(), RslabError> {
        self.apply_block(r, z, 1, self.transversal.n())
    }

    fn apply_block(&self, r: &[T], z: &mut [T], s: usize, n: usize) -> Result<(), RslabError> {
        let Transversal {
            row_of,
            row_scale,
            col_scale,
        } = &self.transversal;
        for (got, expected) in [(n, row_of.len()), (r.len(), n * s), (z.len(), n * s)] {
            if got != expected {
                return Err(RslabError::DimensionMismatch { expected, got });
            }
        }
        if n == 0 {
            return Ok(());
        }
        let matched = gather_columns(r, row_of, |row, entry| entry * T::from_real(row_scale[row]));
        self.factors.apply_block(&matched, z, s, n)?;
        static RATE: ScalarRates = ScalarRates::new(crate::constants::SCAN_NS_PER_ENTRY);
        let work = rspool::Work::of(z.len() as f64, RATE.of::<T>());
        rspool::chunks_mut(z, n, work, |_, part| {
            for column in part.chunks_mut(n) {
                for (entry, &scale) in column.iter_mut().zip(col_scale) {
                    *entry = *entry * T::from_real(scale);
                }
            }
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::test_constants::scaled_by_duals;

    #[test]
    fn the_matched_form_has_a_unit_diagonal_and_no_larger_entry() {
        let (n, decades) = (40, 6.0);
        let mut rng = Rng::new(71);
        let (mut rows, mut cols, mut values) = (Vec::new(), Vec::new(), Vec::new());
        for j in 0..n {
            for below in [1, 5, 12] {
                rows.push((j + below) % n);
                cols.push(j);
                let sign = if rng.range(-0.5, 0.5) < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                values.push(sign * 10f64.powf(decades * rng.range(-0.5, 0.5)));
            }
        }
        let a = GeneralCsc::from_triplets(n, &rows, &cols, &values).expect("triplets in range");
        let transversal = Transversal::of(&a).expect("a shifted diagonal of entries");
        let mut row_taken = vec![false; n];
        let row_map = transversal.row_map();
        for j in 0..n {
            assert!(!std::mem::replace(
                &mut row_taken[transversal.row_of(j)],
                true
            ));
            let column = a.col_ptr[j]..a.col_ptr[j + 1];
            let top = a.values[column.clone()]
                .iter()
                .fold(f64::NEG_INFINITY, |top, v| top.max(v.abs().ln()));
            for e in column {
                let (k, entry) = (row_map[a.row_idx[e]], a.values[e].abs());
                let scaled = entry * transversal.scale(k, j);
                let bound = scaled_by_duals(
                    entry,
                    transversal.row_scale[a.row_idx[e]],
                    transversal.col_scale[j],
                    top,
                );
                assert!(scaled <= 1.0 + bound, "entry ({k}, {j}) of {scaled}");
                assert!(
                    k != j || scaled >= 1.0 - bound,
                    "diagonal entry {j} of {scaled}"
                );
            }
        }
    }

    #[test]
    fn a_matrix_without_a_transversal_is_reported() {
        let a =
            GeneralCsc::from_triplets(2, &[0, 0], &[0, 1], &[1.0, 2.0]).expect("triplets in range");
        assert!(matches!(
            Transversal::of(&a),
            Err(RslabError::StructurallySingular)
        ));
    }
}
