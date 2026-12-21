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

    /// Symmetric equilibration `s[i] = sqrt(r[i] * c[i])` (Duff and Pralet, 2005)
    /// from the dual variables of a symmetric matrix's transversal.
    pub fn symmetric_scale(&self) -> Vec<f64> {
        self.row_scale
            .iter()
            .zip(&self.col_scale)
            .map(|(&r, &c)| (r * c).sqrt())
            .collect()
    }

    /// Decomposition of the matching permutation into groups of size one and two
    /// for [`crate::hmatrix::ClusterTree::bisected_in_groups`]. Every 1-cycle
    /// becomes a singleton, every 2-cycle becomes a pair, and longer cycles are
    /// split into adjacent pairs with a trailing singleton when odd.
    pub fn cycle_groups(&self) -> Vec<Vec<usize>> {
        let n = self.row_of.len();
        let mut visited = vec![false; n];
        let mut groups = Vec::with_capacity(n);
        for start in 0..n {
            if visited[start] {
                continue;
            }
            let mut cycle = Vec::new();
            let mut cur = start;
            while !visited[cur] {
                visited[cur] = true;
                cycle.push(cur);
                cur = self.row_of[cur];
            }
            for pair in cycle.chunks(2) {
                groups.push(pair.to_vec());
            }
        }
        groups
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

fn check_block_dims(
    n: usize,
    s: usize,
    r_len: usize,
    z_len: usize,
    expected: usize,
) -> Result<(), RslabError> {
    for (got, want) in [(n, expected), (r_len, n * s), (z_len, n * s)] {
        if got != want {
            return Err(RslabError::DimensionMismatch {
                expected: want,
                got,
            });
        }
    }
    Ok(())
}

fn scale_columns<T: Scalar>(data: &mut [T], n: usize, scale: &[f64]) {
    static RATE: ScalarRates = ScalarRates::new(crate::constants::SCAN_NS_PER_ENTRY);
    let work = rspool::Work::of(data.len() as f64, RATE.of::<T>());
    rspool::chunks_mut(data, n, work, |_, part| {
        for column in part.chunks_mut(n) {
            for (entry, &s) in column.iter_mut().zip(scale) {
                *entry = *entry * T::from_real(s);
            }
        }
    });
}

/// A [`Preconditioner`] of a symmetric matrix `A` from the factors of its
/// symmetrically scaled form `B = D A D` (`D = diag(scale)`):
/// `A^-1 b = D B^-1 (D b)`.
#[derive(Clone, Debug)]
pub struct SymmetricScaled<F> {
    scale: Vec<f64>,
    factors: F,
    scratch: crate::parallel::Scratch<Option<Box<dyn std::any::Any + Send>>>,
}

impl<F> SymmetricScaled<F> {
    /// Wrap `factors` of `D A D` with `scale = diag(D)` so it acts as a
    /// preconditioner of `A`.
    pub fn new(scale: Vec<f64>, factors: F) -> Self {
        SymmetricScaled {
            scale,
            factors,
            scratch: crate::parallel::Scratch::default(),
        }
    }

    /// The diagonal scaling vector `D`.
    pub fn scale(&self) -> &[f64] {
        &self.scale
    }

    /// The factors of the scaled form `D A D`.
    pub fn factors(&self) -> &F {
        &self.factors
    }
}

impl<T: Scalar, F: Preconditioner<T>> Preconditioner<T> for SymmetricScaled<F> {
    fn apply(&self, r: &[T], z: &mut [T]) -> Result<(), RslabError> {
        self.apply_block(r, z, 1, self.scale.len())
    }

    fn apply_block(&self, r: &[T], z: &mut [T], s: usize, n: usize) -> Result<(), RslabError> {
        check_block_dims(n, s, r.len(), z.len(), self.scale.len())?;
        if n == 0 || s == 0 {
            return Ok(());
        }
        self.scratch.with(|slot| {
            let mut vec = slot
                .take()
                .and_then(|b| b.downcast::<Vec<T>>().ok())
                .map(|b| *b)
                .unwrap_or_default();
            let len = n * s;
            if vec.len() < len {
                vec.resize(len, T::zero());
            }
            let scaled = &mut vec[..len];
            let scale = &self.scale;
            static RATE: ScalarRates = ScalarRates::new(crate::constants::SCAN_NS_PER_ENTRY);
            let work = rspool::Work::of(len as f64, RATE.of::<T>());
            rspool::chunks_mut(scaled, n, work, |first, part| {
                for (c, column) in (first..).zip(part.chunks_exact_mut(n)) {
                    let src = &r[c * n..(c + 1) * n];
                    for ((dst, &val), &sc) in column.iter_mut().zip(src).zip(scale) {
                        *dst = val * T::from_real(sc);
                    }
                }
            });
            let res = self.factors.apply_block(scaled, z, s, n);
            *slot = Some(Box::new(vec));
            res?;
            scale_columns(z, n, &self.scale);
            Ok(())
        })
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
        check_block_dims(n, s, r.len(), z.len(), row_of.len())?;
        if n == 0 {
            return Ok(());
        }
        let matched = gather_columns(r, row_of, |row, entry| entry * T::from_real(row_scale[row]));
        self.factors.apply_block(&matched, z, s, n)?;
        scale_columns(z, n, col_scale);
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
    fn symmetric_scale_and_cycle_groups_equilibrate_symmetric_saddle() {
        use crate::test_constants::U64;
        let rows = [0, 0, 1, 2, 2, 3];
        let cols = [0, 2, 3, 0, 2, 1];
        let vals = [1e-6_f64, 1e2, 1e-3, 1e2, 1e-4, 1e-3];
        let a = GeneralCsc::from_triplets(4, &rows, &cols, &vals).expect("valid triplets");
        let tr = Transversal::of(&a).expect("non-singular symmetric saddle");
        let s = tr.symmetric_scale();
        let tol = 64.0 * U64;
        for ((&i, &j), &v) in rows.iter().zip(&cols).zip(&vals) {
            assert!(
                (s[i] * v * s[j]).abs() <= 1.0 + tol,
                "scaled ({i}, {j}) = {}",
                s[i] * v * s[j]
            );
        }
        let groups = tr.cycle_groups();
        let mut seen = vec![false; 4];
        for g in &groups {
            assert!(g.len() == 1 || g.len() == 2);
            for &u in g {
                assert!(!std::mem::replace(&mut seen[u], true));
            }
        }
        assert!(seen.into_iter().all(|v| v));
        let pc = SymmetricScaled::new(s.clone(), crate::NoPreconditioner);
        let r = [1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -3.0];
        let mut z = [0.0; 8];
        pc.apply_block(&r, &mut z, 2, 4).expect("apply_block");
        for col in 0..2 {
            for i in 0..4 {
                let want = r[col * 4 + i] * s[i] * s[i];
                assert!((z[col * 4 + i] - want).abs() <= tol * want.abs().max(1.0));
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
