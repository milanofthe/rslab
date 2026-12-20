use crate::constants::{
    PATH_LIKE_FRACTION, RELAX_MIN_N, ROOT_CAP_FRACTION, ROOT_CAP_MAX, ROOT_CAP_MIN_N,
};
use crate::numeric::settings::Amalgamation;
use crate::ordering::elimination_tree::EliminationTree;

/// Relaxed (fill-tolerant) amalgamation thresholds. See
/// [`Amalgamation::relax`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RelaxAmalgamation {
    /// Cap on the merged supernode width (eliminated columns).
    pub max_width: usize,
    /// Maximum explicit-zero rows a single relaxed merge may introduce.
    pub max_extra_rows: usize,
}

/// Fronts up to 256 columns wide, at most 64 explicit-zero rows per merge.
impl Default for RelaxAmalgamation {
    fn default() -> Self {
        Self {
            max_width: crate::constants::RELAX_MAX_WIDTH,
            max_extra_rows: crate::constants::RELAX_MAX_EXTRA_ROWS,
        }
    }
}

/// How the amalgamation reaches the children it wants to merge.
///
/// A merged supernode must hold consecutive columns. In a postordered tree
/// only one child of a parent sits next to it, so a parent with several
/// children can absorb at most one of them.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum AmalgamationStrategy {
    /// Merge only children that are already adjacent.
    Adjacency,
    /// Predict the merges, then postorder the tree again with the children
    /// to be merged next to their parents, so every predicted merge can
    /// happen (SSIDS's renumbering). Wins on bushy trees; on path-like trees
    /// it over-merges.
    Renumber,
    /// `Adjacency` for path-like trees, `Renumber` for bushy ones (see
    /// [`pick_amalgamation_strategy`]).
    #[default]
    Auto,
}

/// A supernode: consecutive columns with nested row structures, factored as
/// one dense panel.
#[derive(Debug, Clone)]
pub struct Supernode {
    /// First of the supernode's columns (in the analysis numbering).
    pub first_col: usize,
    /// Number of columns.
    pub ncol: usize,
    /// Rows of the panel: the columns themselves and the rows below.
    pub nrow: usize,
    /// Child supernodes.
    pub children: Vec<usize>,
}

impl Supernode {
    /// Rows below the supernode's own columns.
    #[inline]
    pub fn contrib_nrow(&self) -> usize {
        self.nrow - self.ncol
    }
}

/// Resolve [`AmalgamationStrategy::Auto`] from the tree's shape: `Adjacency`
/// for a path-like tree (fewer than [`PATH_LIKE_FRACTION`] of the internal
/// nodes with several children; measured trees sat at 0.002 where
/// `Renumber` loses and from 0.20 up where it wins), else `Renumber`.
pub fn pick_amalgamation_strategy(etree: &EliminationTree) -> AmalgamationStrategy {
    let n = etree.n;
    if n == 0 {
        return AmalgamationStrategy::Adjacency;
    }
    let mut child_count = vec![0usize; n];
    for &p in &etree.parent {
        if let Some(par) = p {
            child_count[par] += 1;
        }
    }
    let n_internal = child_count.iter().filter(|&&c| c > 0).count();
    if n_internal == 0 {
        return AmalgamationStrategy::Adjacency;
    }
    let n_multi_child = child_count.iter().filter(|&&c| c >= 2).count();
    if (n_multi_child as f64) < PATH_LIKE_FRACTION * n_internal as f64 {
        AmalgamationStrategy::Adjacency
    } else {
        AmalgamationStrategy::Renumber
    }
}

/// Detect fundamental supernodes and apply amalgamation.
///
/// A fundamental supernode is a maximal set of consecutive columns j, j+1, ..., j+k
/// where each column's row structure is identical (the same set of row indices,
/// minus the column being eliminated). See `find_fundamental_supernodes` for
/// the detection conditions.
///
/// After detecting fundamental supernodes, amalgamation merges an adjacent
/// child into its parent using the SSIDS merge rule:
/// 1. Trivial chain: parent has exactly 1 column AND the parent's column count
///    is the child's last column count minus one (same row structure minus
///    the eliminated column).
/// 2. Size-based: both parent AND child have < nemin columns.
///
/// On larger problems `params.relax` adds relaxed merges (from
/// `relax_min_n` unknowns) and a width cap keeps the root supernode from
/// growing too wide (from 1024 unknowns).
///
/// Returns supernodes in postorder (children before parents).
pub fn find_supernodes(
    etree: &EliminationTree,
    col_counts: &[usize],
    params: &Amalgamation,
) -> Vec<Supernode> {
    let n = etree.n;
    if n == 0 {
        return Vec::new();
    }

    let relax = effective_relax(n, params);
    let root_cap = root_width_cap(n);

    let fund = find_fundamental_supernodes(etree, col_counts);
    let snode_starts = fund.snode_starts;
    let mut snode_ncols = fund.snode_ncols;
    let snode_parent = fund.snode_parent;
    let n_snodes = snode_starts.len();

    let mut merged_into = vec![None::<usize>; n_snodes];
    let mut snode_first_col: Vec<usize> = snode_starts;

    // https://github.com/milanofthe/rslab/issues/291
    let mut snode_nrow: Vec<usize> = (0..n_snodes)
        .map(|s| col_counts[snode_first_col[s]].max(snode_ncols[s]))
        .collect();

    let reverse = matches!(params.strategy, AmalgamationStrategy::Renumber);
    for step in 0..n_snodes {
        let s = if reverse { n_snodes - 1 - step } else { step };
        let Some(p) = snode_parent[s] else {
            continue;
        };
        if merged_into[s].is_some() {
            continue;
        }

        let root_s = s;
        let root_p = find_root(p, &mut merged_into);
        if root_s == root_p {
            continue;
        }

        let s_first = snode_first_col[root_s];
        let child_ncol = snode_ncols[root_s];
        let p_first = snode_first_col[root_p];
        // https://github.com/milanofthe/rslab/issues/291
        if s_first + child_ncol != p_first {
            continue;
        }

        let parent_ncol = snode_ncols[root_p];
        let candidate = MergeCandidate {
            child_ncol,
            parent_ncol,
            child_nrow: snode_nrow[root_s],
            parent_nrow: snode_nrow[root_p],
            child_last_count: col_counts[s_first + child_ncol - 1],
            parent_first_count: col_counts[p_first],
            parent_is_root: snode_parent[root_p].is_none(),
        };

        if should_merge(candidate, params.nemin, relax, root_cap) {
            merged_into[root_s] = Some(root_p);
            debug_assert!(s_first < p_first);
            snode_ncols[root_p] = child_ncol + parent_ncol;
            snode_first_col[root_p] = s_first;
            snode_nrow[root_p] += child_ncol;
        }
    }

    let mut final_snodes: Vec<Supernode> = Vec::new();
    let mut new_snode_id = vec![0usize; n_snodes];

    for s in 0..n_snodes {
        if merged_into[s].is_some() {
            continue;
        }

        let first_col = snode_first_col[s];
        let ncol = snode_ncols[s];
        let nrow = snode_nrow[s].max(ncol);

        new_snode_id[s] = final_snodes.len();

        final_snodes.push(Supernode {
            first_col,
            ncol,
            nrow,
            children: Vec::new(),
        });
    }

    for s in 0..n_snodes {
        if merged_into[s].is_some() {
            continue;
        }
        if let Some(p) = snode_parent[s] {
            let root_p = find_root(p, &mut merged_into);
            if root_p != s {
                let new_child = new_snode_id[s];
                let new_parent = new_snode_id[root_p];
                final_snodes[new_parent].children.push(new_child);
            }
        }
    }

    final_snodes
}

struct MergeCandidate {
    child_ncol: usize,
    parent_ncol: usize,
    child_nrow: usize,
    parent_nrow: usize,
    child_last_count: usize,
    parent_first_count: usize,
    parent_is_root: bool,
}

fn effective_relax(n: usize, params: &Amalgamation) -> Option<RelaxAmalgamation> {
    if n >= RELAX_MIN_N {
        params.relax
    } else {
        None
    }
}

fn root_width_cap(n: usize) -> usize {
    if n >= ROOT_CAP_MIN_N {
        ((n as f64 * ROOT_CAP_FRACTION) as usize).min(ROOT_CAP_MAX)
    } else {
        usize::MAX
    }
}

fn should_merge(
    c: MergeCandidate,
    nemin: usize,
    relax: Option<RelaxAmalgamation>,
    root_cap: usize,
) -> bool {
    let merged_ncol = c.child_ncol + c.parent_ncol;
    if c.parent_is_root && merged_ncol > root_cap {
        return false;
    }
    let trivial_chain = c.parent_ncol == 1 && c.parent_first_count + 1 == c.child_last_count;
    let size_based = c.child_ncol < nemin && c.parent_ncol < nemin;
    let relaxed = relax.is_some_and(|r| {
        let extra = (c.parent_nrow + c.child_ncol).saturating_sub(c.child_nrow);
        merged_ncol <= r.max_width && extra <= r.max_extra_rows
    });
    trivial_chain || size_based || relaxed
}

fn find_root(s: usize, merged_into: &mut [Option<usize>]) -> usize {
    let mut root = s;
    while let Some(parent) = merged_into[root] {
        root = parent;
    }
    let mut node = s;
    while let Some(parent) = merged_into[node] {
        if parent == root {
            break;
        }
        merged_into[node] = Some(root);
        node = parent;
    }
    root
}

pub(crate) struct FundamentalSupernodes {
    pub(crate) snode_starts: Vec<usize>,
    pub(crate) snode_ncols: Vec<usize>,
    pub(crate) snode_parent: Vec<Option<usize>>,
}

pub(crate) fn find_fundamental_supernodes(
    etree: &EliminationTree,
    col_counts: &[usize],
) -> FundamentalSupernodes {
    let n = etree.n;
    if n == 0 {
        return FundamentalSupernodes {
            snode_starts: Vec::new(),
            snode_ncols: Vec::new(),
            snode_parent: Vec::new(),
        };
    }

    let mut snode_id = vec![0usize; n];
    let mut snode_starts: Vec<usize> = Vec::new();

    let mut n_children = vec![0usize; n];
    for &p in etree.parent.iter().flatten() {
        n_children[p] += 1;
    }

    snode_starts.push(0);
    snode_id[0] = 0;
    for j in 1..n {
        let same_snode = etree.parent[j - 1] == Some(j)
            && col_counts[j] + 1 == col_counts[j - 1]
            && n_children[j] == 1;
        if same_snode {
            snode_id[j] = snode_id[j - 1];
        } else {
            snode_id[j] = snode_starts.len();
            snode_starts.push(j);
        }
    }

    let n_snodes = snode_starts.len();
    let mut snode_ncols = vec![0usize; n_snodes];
    let mut snode_parent: Vec<Option<usize>> = vec![None; n_snodes];
    for j in 0..n {
        snode_ncols[snode_id[j]] += 1;
    }
    for s in 0..n_snodes {
        let last_col = snode_starts[s] + snode_ncols[s] - 1;
        if let Some(p) = etree.parent[last_col] {
            snode_parent[s] = Some(snode_id[p]);
        }
    }

    FundamentalSupernodes {
        snode_starts,
        snode_ncols,
        snode_parent,
    }
}

pub(crate) fn predict_merges(
    etree: &EliminationTree,
    col_counts: &[usize],
    params: &Amalgamation,
) -> Vec<bool> {
    let n = etree.n;
    let mut bias = vec![false; n];
    if n == 0 {
        return bias;
    }
    let fund = find_fundamental_supernodes(etree, col_counts);
    let n_snodes = fund.snode_starts.len();
    let relax = effective_relax(n, params);
    let root_cap = root_width_cap(n);

    for s in 0..n_snodes {
        let p = match fund.snode_parent[s] {
            Some(p) => p,
            None => continue,
        };
        let child_ncol = fund.snode_ncols[s];
        let parent_ncol = fund.snode_ncols[p];

        let s_first = fund.snode_starts[s];
        let p_first = fund.snode_starts[p];
        let candidate = MergeCandidate {
            child_ncol,
            parent_ncol,
            child_nrow: col_counts[s_first].max(child_ncol),
            parent_nrow: col_counts[p_first].max(parent_ncol),
            child_last_count: col_counts[s_first + child_ncol - 1],
            parent_first_count: col_counts[p_first],
            parent_is_root: fund.snode_parent[p].is_none(),
        };

        if should_merge(candidate, params.nemin, relax, root_cap) {
            for b in bias.iter_mut().skip(s_first).take(child_ncol) {
                *b = true;
            }
        }
    }

    bias
}

/// Parent of every supernode in the assembly tree (`usize::MAX` for a root),
/// renumbered over the supernodes for which `kept` holds (an empty supernode
/// contributes no factor columns; its children attach to the nearest kept
/// ancestor). The result is indexed by the kept supernodes in order.
pub fn supernode_parents(supernodes: &[Supernode], kept: &[bool]) -> Vec<usize> {
    let ns = supernodes.len();
    let mut parent = vec![usize::MAX; ns];
    for (s, sn) in supernodes.iter().enumerate() {
        for &c in &sn.children {
            parent[c] = s;
        }
    }
    let mut new_index = vec![usize::MAX; ns];
    let mut next = 0;
    for s in 0..ns {
        if kept[s] {
            new_index[s] = next;
            next += 1;
        }
    }
    let mut out = Vec::with_capacity(next);
    for s in 0..ns {
        if !kept[s] {
            continue;
        }
        let mut p = parent[s];
        while p != usize::MAX && !kept[p] {
            p = parent[p];
        }
        out.push(if p == usize::MAX {
            usize::MAX
        } else {
            new_index[p]
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sparse::csc::CscMatrix;
    use crate::symbolic::column_counts::column_counts;

    #[test]
    fn test_supernodes_tridiagonal() {
        let m =
            CscMatrix::from_triplets(4, &[0, 1, 1, 2, 2, 3, 3], &[0, 0, 1, 1, 2, 2, 3], &[1.0; 7])
                .unwrap();
        let pat = m.symmetric_pattern();
        let etree = EliminationTree::from_pattern(&pat);
        let counts = column_counts(&pat, &etree);

        let params = Amalgamation {
            nemin: 1,
            ..Default::default()
        };
        let snodes = find_supernodes(&etree, &counts, &params);
        assert_eq!(snodes.len(), 3);

        let total_cols: usize = snodes.iter().map(|s| s.ncol).sum();
        assert_eq!(total_cols, 4);
    }

    #[test]
    fn test_supernodes_tridiagonal_amalgamated() {
        let m =
            CscMatrix::from_triplets(4, &[0, 1, 1, 2, 2, 3, 3], &[0, 0, 1, 1, 2, 2, 3], &[1.0; 7])
                .unwrap();
        let pat = m.symmetric_pattern();
        let etree = EliminationTree::from_pattern(&pat);
        let counts = column_counts(&pat, &etree);

        let params = Amalgamation {
            nemin: 32,
            ..Default::default()
        };
        let snodes = find_supernodes(&etree, &counts, &params);

        let total_cols: usize = snodes.iter().map(|s| s.ncol).sum();
        assert_eq!(total_cols, 4);
        assert_eq!(snodes.len(), 1);
    }

    #[test]
    fn test_supernodes_dense() {
        let m = CscMatrix::from_triplets(3, &[0, 1, 2, 1, 2, 2], &[0, 0, 0, 1, 1, 2], &[1.0; 6])
            .unwrap();
        let pat = m.symmetric_pattern();
        let etree = EliminationTree::from_pattern(&pat);
        let counts = column_counts(&pat, &etree);

        let params = Amalgamation {
            nemin: 1,
            ..Default::default()
        };
        let snodes = find_supernodes(&etree, &counts, &params);

        assert_eq!(snodes.len(), 1);
        assert_eq!(snodes[0].ncol, 3);
        assert_eq!(snodes[0].nrow, 3);
        assert_eq!(snodes[0].contrib_nrow(), 0);
    }

    #[test]
    fn test_supernodes_block_diagonal() {
        let m = CscMatrix::from_triplets(4, &[0, 1, 1, 2, 3, 3], &[0, 0, 1, 2, 2, 3], &[1.0; 6])
            .unwrap();
        let pat = m.symmetric_pattern();
        let etree = EliminationTree::from_pattern(&pat);
        let counts = column_counts(&pat, &etree);

        let params = Amalgamation {
            nemin: 1,
            ..Default::default()
        };
        let snodes = find_supernodes(&etree, &counts, &params);

        assert_eq!(snodes.len(), 2);
        assert_eq!(snodes[0].ncol, 2);
        assert_eq!(snodes[1].ncol, 2);
    }

    #[test]
    fn test_supernodes_diagonal_no_amalg() {
        let m = CscMatrix::from_triplets(4, &[0, 1, 2, 3], &[0, 1, 2, 3], &[1.0; 4]).unwrap();
        let pat = m.symmetric_pattern();
        let etree = EliminationTree::from_pattern(&pat);
        let counts = column_counts(&pat, &etree);

        let params = Amalgamation {
            nemin: 1,
            ..Default::default()
        };
        let snodes = find_supernodes(&etree, &counts, &params);

        assert_eq!(snodes.len(), 4);
    }

    #[test]
    fn test_supernodes_total_columns() {
        let m = CscMatrix::from_triplets(
            5,
            &[0, 1, 2, 3, 4, 1, 2, 3, 4],
            &[0, 0, 0, 0, 0, 1, 2, 3, 4],
            &[1.0; 9],
        )
        .unwrap();
        let pat = m.symmetric_pattern();
        let etree = EliminationTree::from_pattern(&pat);
        let counts = column_counts(&pat, &etree);

        for nemin in [1, 5, 32] {
            let params = Amalgamation {
                nemin,
                ..Default::default()
            };
            let snodes = find_supernodes(&etree, &counts, &params);
            let total: usize = snodes.iter().map(|s| s.ncol).sum();
            assert_eq!(total, 5, "nemin={}: total columns {} != 5", nemin, total);
        }
    }

    #[test]
    fn test_supernode_children_valid() {
        let m = CscMatrix::from_triplets(
            5,
            &[0, 1, 2, 3, 4, 1, 2, 3, 4],
            &[0, 0, 0, 0, 0, 1, 2, 3, 4],
            &[1.0; 9],
        )
        .unwrap();
        let pat = m.symmetric_pattern();
        let etree = EliminationTree::from_pattern(&pat);
        let counts = column_counts(&pat, &etree);

        let params = Amalgamation {
            nemin: 1,
            ..Default::default()
        };
        let snodes = find_supernodes(&etree, &counts, &params);

        for (i, s) in snodes.iter().enumerate() {
            for &child in &s.children {
                assert!(child < snodes.len(), "invalid child index");
                assert!(
                    child < i,
                    "child {} should come before parent {} in postorder",
                    child,
                    i
                );
            }
        }
    }

    #[test]
    fn relaxed_amalgamation_bounds_added_zero_rows() {
        let n = RELAX_MIN_N;
        let mut parent = vec![None; n];
        for j in 0..n - 1 {
            parent[j] = Some(j + 1);
        }
        let etree = EliminationTree { n, parent };
        let mut counts = vec![2usize; n];
        counts[n - 1] = 1;
        let p = 20;
        for k in 0..12 {
            counts[p + k] = 12 - k;
        }
        for c in &mut counts[p + 12..n - 1] {
            *c = 2;
        }
        let tight = Amalgamation {
            nemin: 1,
            relax: Some(RelaxAmalgamation {
                max_width: 64,
                max_extra_rows: 5,
            }),
            strategy: AmalgamationStrategy::Adjacency,
        };
        let loose = Amalgamation {
            nemin: 1,
            relax: Some(RelaxAmalgamation {
                max_width: 64,
                max_extra_rows: 15,
            }),
            strategy: AmalgamationStrategy::Adjacency,
        };
        let s_tight = find_supernodes(&etree, &counts, &tight);
        let s_loose = find_supernodes(&etree, &counts, &loose);
        let owner = |snodes: &[Supernode], col: usize| {
            snodes
                .iter()
                .position(|s| col >= s.first_col && col < s.first_col + s.ncol)
                .unwrap()
        };
        assert_ne!(
            owner(&s_tight, p - 1),
            owner(&s_tight, p),
            "10 added zero rows must not merge under max_extra_rows = 5"
        );
        assert_eq!(
            owner(&s_loose, p - 1),
            owner(&s_loose, p),
            "10 added zero rows must merge under max_extra_rows = 15"
        );
    }

    #[test]
    fn find_root_compresses_deep_chain() {
        let n = 4096;
        let mut merged_into: Vec<Option<usize>> =
            (0..n).map(|i| (i + 1 < n).then_some(i + 1)).collect();
        assert_eq!(find_root(0, &mut merged_into), n - 1);
        for (i, &p) in merged_into[..n - 1].iter().enumerate() {
            assert_eq!(p, Some(n - 1), "node {i} was not compressed");
        }
        assert_eq!(merged_into[n - 1], None);
    }

    #[test]
    fn deep_chain_amalgamation_preserves_children_and_columns() {
        let m = 256;
        let n = 2 * m;
        let mut parent = vec![None; n];
        for i in 0..m {
            parent[i] = Some(m + i);
            if i + 1 < m {
                parent[m + i] = Some(m + i + 1);
            }
        }
        let mut counts = vec![2usize; n];
        counts[n - 1] = 1;
        let etree = EliminationTree { n, parent };
        let params = Amalgamation {
            nemin: m + 1,
            relax: None,
            strategy: AmalgamationStrategy::Adjacency,
        };
        let snodes = find_supernodes(&etree, &counts, &params);
        assert_eq!(snodes.len(), m + 1);
        assert_eq!(snodes.iter().map(|s| s.ncol).sum::<usize>(), n);
        assert_eq!(snodes[m].first_col, m);
        assert_eq!(snodes[m].ncol, m);
        assert_eq!(snodes[m].children, (0..m).collect::<Vec<usize>>());
    }

    #[test]
    fn predict_merges_aligns_with_relax_root_cap_and_strategy() {
        let n = RELAX_MIN_N;
        let mut parent = vec![None; n];
        for j in 0..n - 1 {
            parent[j] = Some(j + 1);
        }
        let etree = EliminationTree { n, parent };
        let mut counts = vec![2usize; n];
        counts[n - 1] = 1;
        let p = 20;
        for k in 0..12 {
            counts[p + k] = 12 - k;
        }
        let tight = Amalgamation {
            nemin: 1,
            relax: Some(RelaxAmalgamation {
                max_width: 64,
                max_extra_rows: 5,
            }),
            strategy: AmalgamationStrategy::Renumber,
        };
        let loose = Amalgamation {
            nemin: 1,
            relax: Some(RelaxAmalgamation {
                max_width: 64,
                max_extra_rows: 15,
            }),
            strategy: AmalgamationStrategy::Renumber,
        };
        let none = Amalgamation {
            nemin: 1,
            relax: None,
            strategy: AmalgamationStrategy::Renumber,
        };
        assert!(!predict_merges(&etree, &counts, &tight)[p - 1]);
        assert!(predict_merges(&etree, &counts, &loose)[p - 1]);
        assert!(!predict_merges(&etree, &counts, &none)[p - 1]);

        let cap_n = ROOT_CAP_MIN_N;
        let root_w = 40;
        let child_w = 20;
        let root_start = cap_n - root_w;
        let child_start = root_start - child_w;
        let mut cap_parent = vec![None; cap_n];
        for j in 0..cap_n - 1 {
            cap_parent[j] = Some(j + 1);
        }
        cap_parent[0] = Some(root_start);
        let cap_etree = EliminationTree {
            n: cap_n,
            parent: cap_parent,
        };
        let mut cap_counts = vec![2usize; cap_n];
        for k in 0..root_w {
            cap_counts[root_start + k] = root_w - k;
        }
        for k in 0..child_w {
            cap_counts[child_start + k] = child_w + root_w - k;
        }
        let cap_params = Amalgamation {
            nemin: root_w + child_w + 1,
            relax: None,
            strategy: AmalgamationStrategy::Renumber,
        };
        assert!(!predict_merges(&cap_etree, &cap_counts, &cap_params)[child_start]);
        let cap_snodes = find_supernodes(&cap_etree, &cap_counts, &cap_params);
        let root_sn = cap_snodes.last().unwrap();
        assert_eq!(root_sn.first_col, root_start);
        assert_eq!(root_sn.ncol, root_w);

        let mut chain_counts = vec![2usize; n];
        chain_counts[n - 1] = 1;
        let relax = Some(RelaxAmalgamation {
            max_width: 30,
            max_extra_rows: 2,
        });
        let s_adj = find_supernodes(
            &etree,
            &chain_counts,
            &Amalgamation {
                nemin: 1,
                relax,
                strategy: AmalgamationStrategy::Adjacency,
            },
        );
        let s_renum = find_supernodes(
            &etree,
            &chain_counts,
            &Amalgamation {
                nemin: 1,
                relax,
                strategy: AmalgamationStrategy::Renumber,
            },
        );
        assert_eq!(s_adj[0].ncol, 30);
        assert_eq!(s_renum[0].ncol, 3);
    }
}
