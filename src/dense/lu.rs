//! The LU factorization of a dense square matrix with partial pivoting,
//! `P A = L U`, and the solves with it: [`Lu::solve`] for `A x = b` and
//! [`Lu::solve_transposed`] for `A^T x = b`, each on a block of right-hand
//! sides in place, and the factors one by one for a caller that holds the
//! matrix as a diagonal block of a larger factorization ([`Lu::forward`] is
//! `L^-1 P`, [`Lu::backward`] is `U^-1`, [`Lu::backward_transposed`] is
//! `U^-T`).
//!
//! The factorization and the triangular solves split their matrix in two
//! halves joined by a product on the GEMM entry, down to
//! [`DENSE_LU_BLOCK`] columns, where they run as scalar loops.
//! A solve with an upper triangle is the solve with the lower triangle that
//! its rows and columns make in reverse.
//! `L` is unit lower triangular and shares the storage of `U`. Row `k` was exchanged
//! with row `swaps[k]` in step `k`. A pivot that is not finite ends the
//! factorization. A pivot whose magnitude is at most the caller's floor ends
//! it as well ([`Lu::factor`]), or is raised to the floor in its own
//! direction ([`Lu::factor_raising`]), which gives the factors of a matrix
//! perturbed in that pivot.
//! <https://github.com/milanofthe/rslab/issues/311>

use crate::constants::DENSE_LU_BLOCK;
use crate::dense::mat::{gemm, Mat, MatMut, MatRef};
use crate::scalar::Scalar;

pub(crate) struct Lu<T> {
    packed: Mat<T>,
    swaps: Vec<usize>,
}

struct Small {
    floor: f64,
    raise: bool,
    raised: usize,
}

impl Small {
    fn pivot<T: Scalar>(&mut self, diagonal: T) -> Option<T> {
        let magnitude = diagonal.magnitude();
        if !diagonal.is_finite() {
            return None;
        }
        if magnitude > self.floor {
            return Some(diagonal);
        }
        if !self.raise || self.floor == 0.0 {
            return None;
        }
        self.raised += 1;
        Some(if magnitude > 0.0 {
            diagonal * T::from_real(self.floor / magnitude)
        } else {
            T::from_real(self.floor)
        })
    }
}

fn exchange<T: Scalar>(x: &mut MatMut<'_, T>, i: usize, j: usize) {
    if i != j {
        for c in 0..x.cols() {
            let (a, b) = (x.get(i, c), x.get(j, c));
            x.set(i, c, b);
            x.set(j, c, a);
        }
    }
}

fn swap_rows<T: Scalar>(mut x: MatMut<'_, T>, swaps: &[usize], backwards: bool) {
    if backwards {
        (0..swaps.len())
            .rev()
            .for_each(|k| exchange(&mut x, k, swaps[k]));
    } else {
        (0..swaps.len()).for_each(|k| exchange(&mut x, k, swaps[k]));
    }
}

fn reduce_columns<T: Scalar>(mut a: MatMut<'_, T>, swaps: &mut [usize], small: &mut Small) -> bool {
    let (m, n) = (a.rows(), a.cols());
    for (k, swap) in swaps.iter_mut().enumerate() {
        let mut pivot = k;
        for i in k + 1..m {
            if a.get(i, k).magnitude_sq() > a.get(pivot, k).magnitude_sq() {
                pivot = i;
            }
        }
        *swap = pivot;
        exchange(&mut a, k, pivot);
        let Some(diagonal) = small.pivot(a.get(k, k)) else {
            return false;
        };
        a.set(k, k, diagonal);
        let inv = diagonal.recip();
        if inv.is_finite() {
            for i in k + 1..m {
                a.set(i, k, a.get(i, k) * inv);
            }
        } else {
            for i in k + 1..m {
                a.set(i, k, a.get(i, k) / diagonal);
            }
        }
        for j in k + 1..n {
            let above = a.get(k, j);
            for i in k + 1..m {
                a.set(i, j, a.get(i, j) - a.get(i, k) * above);
            }
        }
    }
    true
}

fn reduce<T: Scalar>(a: MatMut<'_, T>, swaps: &mut [usize], small: &mut Small) -> bool {
    let n = a.cols();
    if n <= DENSE_LU_BLOCK {
        return reduce_columns(a, swaps, small);
    }
    let first = n / 2;
    let (mut left, mut right) = a.split_cols(first);
    if !reduce(left.rb_mut(), &mut swaps[..first], small) {
        return false;
    }
    swap_rows(right.rb_mut(), &swaps[..first], false);
    let (l11, l21) = left.rb().split_rows(first);
    let (mut a12, mut a22) = right.split_rows(first);
    lower(l11, true, a12.rb_mut());
    gemm(a22.rb_mut(), true, l21, a12.rb(), -T::one());
    if !reduce(a22, &mut swaps[first..], small) {
        return false;
    }
    let (_, l21) = left.split_rows(first);
    swap_rows(l21, &swaps[first..], false);
    swaps[first..].iter_mut().for_each(|s| *s += first);
    true
}

fn lower<T: Scalar>(l: MatRef<'_, T>, unit: bool, mut x: MatMut<'_, T>) {
    let n = l.rows();
    if n <= DENSE_LU_BLOCK {
        let mut column = [T::zero(); DENSE_LU_BLOCK];
        let column = &mut column[..n];
        for c in 0..x.cols() {
            for (i, entry) in column.iter_mut().enumerate() {
                *entry = x.get(i, c);
            }
            for k in 0..n {
                let value = if unit {
                    column[k]
                } else {
                    column[k] / l.get(k, k)
                };
                x.set(k, c, value);
                for (i, entry) in column.iter_mut().enumerate().skip(k + 1) {
                    *entry = *entry - l.get(i, k) * value;
                }
            }
        }
        return;
    }
    let first = n / 2;
    let (mut x0, mut x1) = x.split_rows(first);
    lower(l.sub(0, first, 0, first), unit, x0.rb_mut());
    gemm(
        x1.rb_mut(),
        true,
        l.sub(first, n - first, 0, first),
        x0.rb(),
        -T::one(),
    );
    lower(l.sub(first, n - first, first, n - first), unit, x1);
}

fn upper<T: Scalar>(u: MatRef<'_, T>, unit: bool, x: MatMut<'_, T>) {
    lower(u.reversed(), unit, x.rows_reversed());
}

impl<T: Scalar> Lu<T> {
    fn reduced(mut a: Mat<T>, mut small: Small) -> Option<(Self, usize)> {
        assert_eq!(a.rows(), a.cols(), "the LU of a square matrix");
        let mut swaps = vec![0; a.rows()];
        reduce(a.as_mut(), &mut swaps, &mut small)
            .then_some((Lu { packed: a, swaps }, small.raised))
    }

    pub(crate) fn factor(a: Mat<T>, floor: f64) -> Option<Self> {
        let ends = Small {
            floor,
            raise: false,
            raised: 0,
        };
        Self::reduced(a, ends).map(|(lu, _)| lu)
    }

    pub(crate) fn factor_raising(a: Mat<T>, floor: f64) -> Option<(Self, usize)> {
        let raises = Small {
            floor,
            raise: true,
            raised: 0,
        };
        Self::reduced(a, raises)
    }

    pub(crate) fn n(&self) -> usize {
        self.swaps.len()
    }

    pub(crate) fn forward(&self, mut x: MatMut<'_, T>) {
        swap_rows(x.rb_mut(), &self.swaps, false);
        lower(self.packed.as_ref(), true, x);
    }

    pub(crate) fn backward(&self, x: MatMut<'_, T>) {
        upper(self.packed.as_ref(), false, x);
    }

    pub(crate) fn backward_transposed(&self, x: MatMut<'_, T>) {
        lower(self.packed.as_ref().t(), false, x);
    }

    pub(crate) fn solve(&self, mut x: MatMut<'_, T>) {
        self.forward(x.rb_mut());
        self.backward(x);
    }

    pub(crate) fn solve_transposed(&self, mut x: MatMut<'_, T>) {
        self.backward_transposed(x.rb_mut());
        upper(self.packed.as_ref().t(), true, x.rb_mut());
        swap_rows(x, &self.swaps, true);
    }
}
