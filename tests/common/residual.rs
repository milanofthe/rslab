//! The normwise backward error `||A x - b|| / (||A|| ||x|| + ||b||)` of a
//! solution `x` of `A x = b`, in the infinity norm.

pub fn backward_error<T: super::Scalar>(a: &dyn super::RefineOperator<T>, x: &[T], b: &[T]) -> f64 {
    let n = b.len();
    let mut ax = vec![T::zero(); n];
    a.apply(x, &mut ax);
    let mut rows = vec![0.0; n];
    a.apply_abs(&vec![T::one(); n], &mut rows);
    let inf = |v: &[T]| v.iter().map(|z| z.magnitude()).fold(0.0, f64::max);
    let r = ax
        .iter()
        .zip(b)
        .map(|(&p, &q)| (p - q).magnitude())
        .fold(0.0, f64::max);
    r / (rows.iter().copied().fold(0.0, f64::max) * inf(x) + inf(b))
}
