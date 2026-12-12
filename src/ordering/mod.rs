pub(crate) mod btf;
pub mod elimination_tree;
pub mod postorder;

pub(crate) fn inverse(order: &[usize]) -> Vec<usize> {
    let mut at = vec![0; order.len()];
    for (position, &unknown) in order.iter().enumerate() {
        at[unknown] = position;
    }
    at
}
