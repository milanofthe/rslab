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

    /// Accumulate `z <- z + D B^-1 (D r)` for `s` column-major right-hand
    /// sides of length `n`.
    ///
    /// When the wrapped factors support fused scaling and permutation (such as
    /// [`HLdlt`](crate::hmatrix::HLdlt), [`HLu`](crate::hmatrix::HLu), or a
    /// [`MixedPrecision`](crate::MixedPrecision) wrapper around them), the
    /// scaling, precision conversion, permutation, and accumulation run without
    /// allocating an intermediate full-precision buffer.
    pub fn apply_block_add<T: Scalar>(
        &self,
        r: &[T],
        z: &mut [T],
        s: usize,
        n: usize,
    ) -> Result<(), RslabError>
    where
        F: Preconditioner<T>,
    {
        self.apply_block_mode(r, z, s, n, true)
    }

    fn apply_block_mode<T: Scalar>(
        &self,
        r: &[T],
        z: &mut [T],
        s: usize,
        n: usize,
        add: bool,
    ) -> Result<(), RslabError>
    where
        F: Preconditioner<T>,
    {
        check_block_dims(n, s, r.len(), z.len(), self.scale.len())?;
        if n == 0 || s == 0 {
            return Ok(());
        }
        let mode = crate::ApplyMode {
            scale: Some(&self.scale),
            add,
        };
        if let Some(res) = self.factors.apply_block_scaled((r, z), (s, n), mode) {
            return res;
        }
        self.scratch.with(|slot| {
            let mut vec = slot
                .take()
                .and_then(|b| b.downcast::<Vec<T>>().ok())
                .map(|b| *b)
                .unwrap_or_default();
            let len = n * s;
            let need = if add { 2 * len } else { len };
            if vec.len() < need {
                vec.resize(need, T::zero());
            }
            let scale = &self.scale;
            static RATE: ScalarRates = ScalarRates::new(crate::constants::SCAN_NS_PER_ENTRY);
            let work = rspool::Work::of(len as f64, RATE.of::<T>());
            let (scaled, rest) = vec[..need].split_at_mut(len);
            rspool::chunks_mut(scaled, n, work, |first, part| {
                for (c, column) in (first..).zip(part.chunks_exact_mut(n)) {
                    let src = &r[c * n..(c + 1) * n];
                    for ((dst, &val), &sc) in column.iter_mut().zip(src).zip(scale) {
                        *dst = val * T::from_real(sc);
                    }
                }
            });
            let res = if add {
                let r_solve = self.factors.apply_block(scaled, rest, s, n);
                if r_solve.is_ok() {
                    let out_ref: &[T] = rest;
                    rspool::chunks_mut(&mut z[..len], n, work, |first, part| {
                        for (c, column) in (first..).zip(part.chunks_exact_mut(n)) {
                            let src = &out_ref[c * n..(c + 1) * n];
                            for ((dst, &val), &sc) in column.iter_mut().zip(src).zip(scale) {
                                *dst = *dst + val * T::from_real(sc);
                            }
                        }
                    });
                }
                r_solve
            } else {
                let r_solve = self.factors.apply_block(scaled, z, s, n);
                if r_solve.is_ok() {
                    scale_columns(z, n, &self.scale);
                }
                r_solve
            };
            *slot = Some(Box::new(vec));
            res
        })
    }
}

impl<T: Scalar, F: Preconditioner<T>> Preconditioner<T> for SymmetricScaled<F> {
    fn apply(&self, r: &[T], z: &mut [T]) -> Result<(), RslabError> {
        self.apply_block(r, z, 1, self.scale.len())
    }

    fn apply_block(&self, r: &[T], z: &mut [T], s: usize, n: usize) -> Result<(), RslabError> {
        self.apply_block_mode(r, z, s, n, false)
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
    fn symmetric_scaled_fuses_hldlt_overwrite_and_add_without_scratch() {
        use crate::hmatrix::{
            cross, BlockSource, Bound, Bounds, ClusterTree, Entries, HMatrix, Halving, LowRank,
        };
        use crate::MixedPrecision;
        use num_complex::Complex;
        type C64 = Complex<f64>;
        type C32 = Complex<f32>;

        struct K {
            pts: Vec<[f64; 3]>,
            boxes: Vec<Bounds>,
        }
        impl Entries<C64> for K {
            fn entry(&self, i: usize, j: usize) -> C64 {
                if i == j {
                    return C64::new(6.0, 0.5);
                }
                let d = Bounds::point(self.pts[i]).gap(&Bounds::point(self.pts[j]));
                C64::from_polar(1.0 / (d + 0.1), -1.5 * d)
            }
        }
        impl BlockSource<C64> for K {
            fn admissible(&self, r: usize, c: usize) -> bool {
                r != c && self.boxes[r].apart(&self.boxes[c], 1.5)
            }
            fn low_rank(&self, rows: &[usize], cols: &[usize]) -> Option<LowRank<C64>> {
                cross(self, rows, cols, Bound::Relative(1e-6))
            }
        }

        let mut pts = Vec::new();
        for iy in 0..8 {
            for ix in 0..8 {
                pts.push([ix as f64 * 0.1, iy as f64 * 0.1, 0.0]);
            }
        }
        let n = pts.len();
        let supports: Vec<_> = pts.iter().map(|&p| Bounds::point(p)).collect();
        let tree = ClusterTree::bisected(&supports, 16, Halving::Median).unwrap();
        let boxes = tree.bounds(|u| supports[u]);
        let h = HMatrix::<C64>::build_symmetric(&tree, &K { pts, boxes }).unwrap();
        let f64_ldlt = h.ldlt(1e-6, 1e-12).unwrap();
        let f32_ldlt = h.demoted().into_ldlt(1e-6, 1e-12).unwrap();

        let scale: Vec<f64> = (0..n).map(|i| 0.25 + 0.03 * (i % 7) as f64).collect();
        let s = 5usize;
        let r: Vec<C64> = (0..n * s)
            .map(|k| C64::new((k as f64 * 0.3).sin(), (k as f64 * 0.17).cos()))
            .collect();
        let init: Vec<C64> = (0..n * s)
            .map(|k| C64::new((k as f64 * 0.2).cos(), -(k as f64 * 0.13).sin()))
            .collect();

        let low_in: Vec<C32> = (0..n * s).map(|k| (r[k] * scale[k % n]).demote()).collect();
        let mut low_out = vec![C32::zero(); n * s];
        f32_ldlt.apply_block(&low_in, &mut low_out, s, n).unwrap();
        let ref_over: Vec<C64> = (0..n * s)
            .map(|k| C64::promote(low_out[k]) * scale[k % n])
            .collect();
        let ref_add: Vec<C64> = init.iter().zip(&ref_over).map(|(&a, &b)| a + b).collect();

        let fused_mp = SymmetricScaled::new(scale.clone(), MixedPrecision::new(f32_ldlt));
        let mut z_over = vec![C64::new(99.0, -99.0); n * s];
        fused_mp.apply_block(&r, &mut z_over, s, n).unwrap();
        assert_eq!(z_over, ref_over);

        let mut z_add = init.clone();
        fused_mp.apply_block_add(&r, &mut z_add, s, n).unwrap();
        assert_eq!(z_add, ref_add);
        assert!(fused_mp.scratch.with(|slot| slot.is_none()));

        let fused_f64 = SymmetricScaled::new(scale.clone(), f64_ldlt);
        let mut z64_over = vec![C64::zero(); n * s];
        fused_f64.apply_block(&r, &mut z64_over, s, n).unwrap();
        let mut z64_add = init.clone();
        fused_f64.apply_block_add(&r, &mut z64_add, s, n).unwrap();
        for ((&a, &b), &c) in init.iter().zip(&z64_over).zip(&z64_add) {
            assert_eq!(a + b, c);
        }
        assert!(fused_f64.scratch.with(|slot| slot.is_none()));

        let fallback = SymmetricScaled::new(scale, crate::NoPreconditioner);
        let mut z_fb = init.clone();
        fallback.apply_block_add(&r, &mut z_fb, s, n).unwrap();
        for k in 0..n * s {
            let d = fallback.scale()[k % n];
            let want = init[k] + r[k] * d * d;
            assert!(
                (z_fb[k] - want).norm() <= 64.0 * crate::test_constants::U64 * want.norm().max(1.0)
            );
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
