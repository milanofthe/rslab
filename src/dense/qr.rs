//! The QR factorization of a dense matrix by Householder reflections, held
//! as its reflectors ([`Qr`]): `A = Q R` of an `m x k` matrix, `Q` of `r`
//! orthonormal columns ([`Qr::q_times`] is its product with a matrix) and `R` an `r x k` upper triangle
//! ([`Qr::r`]) whose diagonal is complex for a complex matrix. A reflector
//! `w` is held at the norm `sqrt(2)`, so that `I - w w^H` reflects, and a
//! factor that the scalar cannot hold is taken as two that it can, so no
//! step depends on the scale of the matrix.
//!
//! [`Qr::of`] takes all `r = min(m, k)` steps in the order of the columns.
//! [`Qr::pivoted`] takes the column of the largest remaining norm in each
//! step and ends once the Frobenius norm of what remains is at most a
//! [`Bound`], which is a tolerance times the largest column norm of the
//! matrix or a number of its own, or at the rounding of the matrix. Its `R` is in the order of the columns of the
//! matrix, so `Q R` is the matrix up to that remainder
//! ([`Qr::remainder`]). [`Qr::least_squares`] minimizes `|A x - b|` with
//! `Q^H b` and the triangle in the order of the pivots, zero at the columns
//! past the rank.
//!
//! The norms of the remaining columns are updated from step to step and
//! computed anew where the update has lost half of its digits (Drmac and
//! Bujanovic 2008, as in LAPACK `xGEQP3`).
//! <https://github.com/milanofthe/rslab/issues/311>

use crate::dense::mat::{gemm, gemm_conj, norm, Mat, MatMut, MatRef};
use crate::scalar::Scalar;

/// The singular values that a truncation or a cross approximation drops: those at most `tol`
/// times the largest of the block (`Relative(tol)`), or at most a bound on the scale of the
/// entries (`Absolute(bound)`), the same for every block of a matrix.
#[derive(Clone, Copy, Debug)]
pub enum Bound {
    Relative(f64),
    Absolute(f64),
}

impl Bound {
    pub(crate) fn at(self, largest: f64) -> f64 {
        match self {
            Bound::Relative(tol) => tol * largest,
            Bound::Absolute(bound) => bound,
        }
    }

    pub(crate) fn halved(self) -> Self {
        match self {
            Bound::Relative(tol) => Bound::Relative(tol / 2.0),
            Bound::Absolute(bound) => Bound::Absolute(bound / 2.0),
        }
    }
}

pub(crate) struct Qr<T> {
    reduced: Mat<T>,
    reflects: Vec<bool>,
    diagonal: Vec<T>,
    order: Vec<usize>,
    remainder: f64,
}

fn reflect<T: Scalar>(w: MatRef<'_, T>, x: MatMut<'_, T>, scratch: &mut Mat<T>) {
    if x.cols() == 0 {
        return;
    }
    let mut w_h_x = scratch.as_mut().sub(0, 1, 0, x.cols());
    gemm_conj(w_h_x.rb_mut(), false, w.t(), x.rb(), T::one());
    gemm(x, true, w, w_h_x.rb(), -T::one());
}

fn times<T: Scalar>(x: T, factor: f64) -> T {
    let root = factor.sqrt();
    x * T::from_real(root) * T::from_real(factor / root)
}

fn swap_cols<T: Scalar>(a: &mut Mat<T>, i: usize, j: usize) {
    if i != j {
        let (x, y) = a.two_cols_mut(i.min(j), i.max(j));
        x.swap_with_slice(y);
    }
}

impl<T: Scalar> Qr<T> {
    pub(crate) fn of(a: Mat<T>) -> Self {
        Self::reduce(a, None)
    }

    pub(crate) fn pivoted(a: Mat<T>, bound: Bound) -> Self {
        Self::reduce(a, Some(bound))
    }

    fn reduce(mut reduced: Mat<T>, pivoting: Option<Bound>) -> Self {
        let (m, k) = (reduced.rows(), reduced.cols());
        let mut order: Vec<usize> = (0..k).collect();
        let mut partial = Vec::new();
        let floor = pivoting.map(|bound| {
            partial.extend((0..k).map(|c| norm(reduced.col(c))));
            let largest = partial.iter().copied().fold(0.0, f64::max);
            bound.at(largest).max(T::EPSILON * norm(&partial))
        });
        let mut reference = partial.clone();
        let mut scratch = Mat::zeros(1, k.saturating_sub(1));
        let mut reflects = Vec::with_capacity(m.min(k));
        let mut diagonal = Vec::with_capacity(m.min(k));
        for j in 0..m.min(k) {
            if let Some(floor) = floor {
                if norm(&partial[j..]) <= floor {
                    break;
                }
                let pivot = (j..k).fold(j, |p, c| if partial[c] > partial[p] { c } else { p });
                swap_cols(&mut reduced, j, pivot);
                order.swap(j, pivot);
                partial.swap(j, pivot);
                reference.swap(j, pivot);
            }
            let x = &mut reduced.col_mut(j)[j..];
            let length = norm(x);
            let head = x[0].magnitude();
            let phase = if head > 0.0 {
                times(x[0], 1.0 / head)
            } else {
                T::one()
            };
            let on_diagonal = -(phase * T::from_real(length));
            if length > 0.0 {
                x[0] = x[0] - on_diagonal;
                let to_norm_sqrt_two = 1.0 / (length * (length + head)).sqrt();
                x.iter_mut()
                    .for_each(|entry| *entry = times(*entry, to_norm_sqrt_two));
            }
            reflects.push(length > 0.0);
            diagonal.push(on_diagonal);
            if length > 0.0 {
                let (left, right) = reduced.as_mut().split_cols(j + 1);
                reflect(
                    left.rb().sub(j, m - j, j, 1),
                    right.sub(j, m - j, 0, k - j - 1),
                    &mut scratch,
                );
            }
            if floor.is_none() {
                continue;
            }
            for c in j + 1..k {
                if partial[c] == 0.0 {
                    continue;
                }
                let share = (reduced[(j, c)].magnitude() / partial[c]).min(1.0);
                let remaining = (1.0 - share) * (1.0 + share);
                let kept = partial[c] / reference[c];
                if remaining * kept * kept <= T::EPSILON.sqrt() {
                    partial[c] = norm(&reduced.col(c)[j + 1..]);
                    reference[c] = partial[c];
                } else {
                    partial[c] *= remaining.sqrt();
                }
            }
        }
        let rank = reflects.len();
        let remainder = match floor {
            Some(_) => norm(
                &(rank..k)
                    .map(|c| norm(&reduced.col(c)[rank..]))
                    .collect::<Vec<f64>>(),
            ),
            None => 0.0,
        };
        Qr {
            reduced,
            reflects,
            diagonal,
            order,
            remainder,
        }
    }

    pub(crate) fn rank(&self) -> usize {
        self.reflects.len()
    }

    pub(crate) fn remainder(&self) -> f64 {
        self.remainder
    }

    pub(crate) fn r(&self) -> Mat<T> {
        let mut upper = Mat::zeros(self.rank(), self.reduced.cols());
        for (c, &column) in self.order.iter().enumerate() {
            for i in 0..self.rank().min(c + 1) {
                upper[(i, column)] = if i == c {
                    self.diagonal[i]
                } else {
                    self.reduced[(i, c)]
                };
            }
        }
        upper
    }

    pub(crate) fn least_squares(&self, b: MatRef<'_, T>) -> Mat<T> {
        let (m, k, rank) = (self.reduced.rows(), self.reduced.cols(), self.rank());
        assert_eq!(b.rows(), m, "a row for each row of the matrix");
        let mut z = b.to_mat();
        let mut scratch = Mat::zeros(1, b.cols());
        for j in (0..rank).filter(|&j| self.reflects[j]) {
            reflect(
                self.reduced.as_ref().sub(j, m - j, j, 1),
                z.as_mut().sub(j, m - j, 0, b.cols()),
                &mut scratch,
            );
        }
        let mut x = Mat::zeros(k, b.cols());
        for c in 0..b.cols() {
            for i in (0..rank).rev() {
                let rest =
                    (i + 1..rank).fold(z[(i, c)], |sum, l| sum - self.reduced[(i, l)] * z[(l, c)]);
                z[(i, c)] = rest / self.diagonal[i];
                x[(self.order[i], c)] = z[(i, c)];
            }
        }
        x
    }

    pub(crate) fn q_times(&self, x: MatRef<'_, T>) -> Mat<T> {
        assert_eq!(x.rows(), self.rank(), "a row for each column of Q");
        let m = self.reduced.rows();
        let mut product = Mat::from_fn(m, x.cols(), |i, c| {
            if i < x.rows() {
                x.get(i, c)
            } else {
                T::zero()
            }
        });
        let mut scratch = Mat::zeros(1, x.cols());
        for j in (0..self.rank()).rev().filter(|&j| self.reflects[j]) {
            reflect(
                self.reduced.as_ref().sub(j, m - j, j, 1),
                product.as_mut().sub(j, m - j, 0, x.cols()),
                &mut scratch,
            );
        }
        product
    }
}
