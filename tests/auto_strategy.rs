//! `AmalgamationStrategy::Auto` dispatch tests.

#![allow(clippy::assertions_on_constants, clippy::needless_range_loop)]
use rslab::ordering::elimination_tree::EliminationTree;
use rslab::symbolic::{pick_amalgamation_strategy, AmalgamationStrategy};

fn path_etree(n: usize) -> EliminationTree {
    let parent = (1..n)
        .map(Some)
        .chain(std::iter::once(None).take(usize::from(n > 0)))
        .collect();
    EliminationTree { parent, n }
}

fn binary_tree_etree(depth: usize) -> EliminationTree {
    let n = (1usize << (depth + 1)) - 1;
    let mut new_label = vec![0usize; n];
    let mut counter = 0usize;
    fn visit(i: usize, n: usize, new_label: &mut [usize], counter: &mut usize) {
        for ch in [2 * i + 1, 2 * i + 2] {
            if ch < n {
                visit(ch, n, new_label, counter);
            }
        }
        new_label[i] = *counter;
        *counter += 1;
    }
    visit(0, n, &mut new_label, &mut counter);

    let mut parent = vec![None; n];
    for i in 0..n {
        for ch in [2 * i + 1, 2 * i + 2] {
            if ch < n {
                parent[new_label[ch]] = Some(new_label[i]);
            }
        }
    }
    assert!(parent
        .iter()
        .enumerate()
        .all(|(j, p)| p.is_none_or(|p| p > j)));
    EliminationTree { parent, n }
}

#[test]
fn auto_amalgamation_dispatches_by_tree_shape() {
    let mut near_path = path_etree(100);
    near_path.parent.push(Some(50));
    near_path.n = 101;
    assert!(1.0 / 99.0 < rslab::constants::PATH_LIKE_FRACTION);

    for (label, etree) in [
        (
            "empty",
            EliminationTree {
                parent: vec![],
                n: 0,
            },
        ),
        (
            "leaf-only",
            EliminationTree {
                parent: vec![None; 10],
                n: 10,
            },
        ),
        ("short path", path_etree(5)),
        ("long path", path_etree(100)),
        ("near path", near_path),
    ] {
        assert_eq!(
            pick_amalgamation_strategy(&etree),
            AmalgamationStrategy::Adjacency,
            "{label} must dispatch Adjacency"
        );
    }

    assert!(rslab::constants::PATH_LIKE_FRACTION <= 1.0);
    let fan = EliminationTree {
        parent: (0..19).map(|_| Some(19)).chain([None]).collect(),
        n: 20,
    };
    let btree = binary_tree_etree(5);
    assert_eq!(btree.n, 63);
    for (label, etree) in [("binary tree", btree), ("fan at root", fan)] {
        assert_eq!(
            pick_amalgamation_strategy(&etree),
            AmalgamationStrategy::Renumber,
            "{label} must dispatch Renumber"
        );
    }
}
