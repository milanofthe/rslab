pub(crate) mod btf;
pub mod elimination_tree;
pub mod postorder;

pub(crate) fn inverse(order: &[usize]) -> Vec<usize> {
    inverse_as(order, |position| position)
}

pub(crate) fn inverse_as<I: Copy + Default>(order: &[usize], index: impl Fn(usize) -> I) -> Vec<I> {
    let mut at = vec![I::default(); order.len()];
    for (position, &unknown) in order.iter().enumerate() {
        at[unknown] = index(position);
    }
    at
}
