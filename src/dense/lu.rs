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
//! [`DENSE_LU_BLOCK`] columns, where they run as scalar loops. `L` is unit
//! lower triangular and shares the storage of `U`; row `k` was exchanged
//! with row `swaps[k]` in step `k`. A pivot whose magnitude is at most the
//! caller's floor, or that is not finite, ends the factorization.
//! <https://github.com/milanofthe/rslab/issues/311>

use crate::constants::DENSE_LU_BLOCK;
use crate::dense::mat::{gemm, Mat, MatMut, MatRef};
use crate::scalar::Scalar;

pub(crate) struct Lu<T> {
    packed: Mat<T>,
    swaps: Vec<usize>,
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

fn reduce_columns<T: Scalar>(mut a: MatMut<'_, T>, swaps: &mut [usize], floor: f64) -> bool {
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
        let diagonal = a.get(k, k);
        if !(diagonal.magnitude() > floor && diagonal.is_finite()) {
            return false;
        }
        for i in k + 1..m {
            a.set(i, k, a.get(i, k) / diagonal);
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

fn reduce<T: Scalar>(a: MatMut<'_, T>, swaps: &mut [usize], floor: f64) -> bool {
    let n = a.cols();
    if n <= DENSE_LU_BLOCK {
        return reduce_columns(a, swaps, floor);
    }
    let first = n / 2;
    let (mut left, mut right) = a.split_cols(first);
    if !reduce(left.rb_mut(), &mut swaps[..first], floor) {
        return false;
    }
    swap_rows(right.rb_mut(), &swaps[..first], false);
    let (l11, l21) = left.rb().split_rows(first);
    let (mut a12, mut a22) = right.split_rows(first);
    lower(l11, true, a12.rb_mut());
    gemm(a22.rb_mut(), true, l21, a12.rb(), -T::one());
    if !reduce(a22, &mut swaps[first..], floor) {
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
        for c in 0..x.cols() {
            for i in 0..n {
                let rest = (0..i).fold(x.get(i, c), |s, k| s - l.get(i, k) * x.get(k, c));
                x.set(i, c, if unit { rest } else { rest / l.get(i, i) });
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

fn upper<T: Scalar>(u: MatRef<'_, T>, unit: bool, mut x: MatMut<'_, T>) {
    let n = u.rows();
    if n <= DENSE_LU_BLOCK {
        for c in 0..x.cols() {
            for i in (0..n).rev() {
                let rest = (i + 1..n).fold(x.get(i, c), |s, k| s - u.get(i, k) * x.get(k, c));
                x.set(i, c, if unit { rest } else { rest / u.get(i, i) });
            }
        }
        return;
    }
    let first = n / 2;
    let (mut x0, mut x1) = x.split_rows(first);
    upper(u.sub(first, n - first, first, n - first), unit, x1.rb_mut());
    gemm(
        x0.rb_mut(),
        true,
        u.sub(0, first, first, n - first),
        x1.rb(),
        -T::one(),
    );
    upper(u.sub(0, first, 0, first), unit, x0);
}

impl<T: Scalar> Lu<T> {
    pub(crate) fn factor(mut a: Mat<T>, floor: f64) -> Option<Self> {
        assert_eq!(a.rows(), a.cols(), "the LU of a square matrix");
        let mut swaps = vec![0; a.rows()];
        reduce(a.as_mut(), &mut swaps, floor).then_some(Lu { packed: a, swaps })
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
