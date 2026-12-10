//! The cluster tree a hierarchical matrix is built on.

use crate::error::RslabError;

/// A cluster of a [`ClusterTree`]: the `len` positions from `start` in the
/// order of the tree, and its two halves as indices into the clusters of
/// the tree, or `None` for a leaf.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cluster {
    pub start: usize,
    pub len: usize,
    pub children: Option<(usize, usize)>,
}

/// A binary tree of clusters over `n` unknowns. The unknowns are put in an
/// order in which every cluster is a range of positions, and a cluster that
/// is no leaf is the range of its first half followed by the range of its
/// second half. How the unknowns are grouped (by their positions in space,
/// as a rule) is the caller's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterTree {
    order: Vec<usize>,
    clusters: Vec<Cluster>,
}

impl ClusterTree {
    /// The tree of `clusters` over the unknowns in `order`: `order[p]` is
    /// the unknown at position `p`, and `clusters[0]` is the root. A cluster
    /// stands before its halves in `clusters`.
    ///
    /// The tree over no unknowns is the root alone, an empty cluster.
    ///
    /// Fails with [`RslabError::InvalidInput`] unless `order` is a
    /// permutation of `0..n`, the root covers all positions,
    /// every other cluster is a half of exactly one cluster, and the halves
    /// of a cluster are not empty and cover it in sequence.
    pub fn new(order: Vec<usize>, clusters: Vec<Cluster>) -> Result<Self, RslabError> {
        let n = order.len();
        let mut placed = vec![false; n];
        for &unknown in &order {
            if unknown >= n || std::mem::replace(&mut placed[unknown], true) {
                return Err(RslabError::InvalidInput(format!(
                    "the order is no permutation of 0..{n}: {unknown} is out of range or repeated"
                )));
            }
        }
        if clusters.first().map(|root| (root.start, root.len)) != Some((0, n)) {
            return Err(RslabError::InvalidInput(format!(
                "the first cluster is not the root over the {n} positions"
            )));
        }
        let mut is_a_half = vec![false; clusters.len()];
        for (at, cluster) in clusters.iter().enumerate() {
            let Some((first, second)) = cluster.children else {
                continue;
            };
            let after = |k: usize| k > at && k < clusters.len();
            if !after(first) || !after(second) || first == second {
                return Err(RslabError::InvalidInput(format!(
                    "the halves of cluster {at} do not stand after it: {first} and {second}"
                )));
            }
            let (a, b) = (clusters[first], clusters[second]);
            let in_sequence = a.start == cluster.start
                && b.start == a.start + a.len
                && a.len + b.len == cluster.len
                && a.len > 0
                && b.len > 0;
            if !in_sequence || is_a_half[first] || is_a_half[second] {
                return Err(RslabError::InvalidInput(format!(
                    "the halves {first} and {second} do not cover cluster {at} in sequence, or are halves already"
                )));
            }
            (is_a_half[first], is_a_half[second]) = (true, true);
        }
        if let Some(loose) = is_a_half.iter().skip(1).position(|&half| !half) {
            return Err(RslabError::InvalidInput(format!(
                "cluster {} is the half of no cluster",
                loose + 1
            )));
        }
        Ok(ClusterTree { order, clusters })
    }

    /// The unknowns.
    pub fn n(&self) -> usize {
        self.order.len()
    }

    /// The unknown at every position.
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    /// The clusters, the root first.
    pub fn clusters(&self) -> &[Cluster] {
        &self.clusters
    }

    /// The unknowns of a cluster, in the order of the tree.
    pub fn unknowns(&self, cluster: usize) -> &[usize] {
        let c = self.clusters[cluster];
        &self.order[c.start..c.start + c.len]
    }

    /// The tree of the unknowns that `local` keeps, numbered as `local`
    /// numbers them: every cluster holds the kept unknowns of its cluster in
    /// this tree, a cluster that keeps none is dropped, and a cluster whose
    /// halves keep unknowns of one half alone is that half. The blocks of
    /// two clusters of the restriction are parts of the blocks of their
    /// clusters in this tree, so that a matrix of a part of the unknowns
    /// lines up with a matrix of all of them.
    ///
    /// Fails with [`RslabError::InvalidInput`] unless `local` numbers the
    /// kept unknowns `0..m`, each once.
    pub fn restricted(&self, local: impl Fn(usize) -> Option<usize>) -> Result<Self, RslabError> {
        let kept: Vec<Option<usize>> = self.order.iter().map(|&unknown| local(unknown)).collect();
        let mut before = vec![0; kept.len() + 1];
        for (at, k) in kept.iter().enumerate() {
            before[at + 1] = before[at] + usize::from(k.is_some());
        }
        let count = |c: &Cluster| before[c.start + c.len] - before[c.start];
        let mut out = (Vec::new(), Vec::new());
        if count(&self.clusters[0]) == 0 {
            out.1.push(Cluster {
                start: 0,
                len: 0,
                children: None,
            });
        } else {
            self.keep(0, &count, &kept, &mut out);
        }
        ClusterTree::new(out.0, out.1)
    }

    fn keep(
        &self,
        at: usize,
        count: &impl Fn(&Cluster) -> usize,
        kept: &[Option<usize>],
        out: &mut (Vec<usize>, Vec<Cluster>),
    ) -> usize {
        let c = self.clusters[at];
        if let Some((first, second)) = c.children {
            match (count(&self.clusters[first]), count(&self.clusters[second])) {
                (_, 0) => return self.keep(first, count, kept, out),
                (0, _) => return self.keep(second, count, kept, out),
                _ => {}
            }
            let me = out.1.len();
            out.1.push(Cluster {
                start: out.0.len(),
                len: count(&c),
                children: None,
            });
            let halves = (
                self.keep(first, count, kept, out),
                self.keep(second, count, kept, out),
            );
            out.1[me].children = Some(halves);
            return me;
        }
        let me = out.1.len();
        out.1.push(Cluster {
            start: out.0.len(),
            len: count(&c),
            children: None,
        });
        out.0
            .extend(kept[c.start..c.start + c.len].iter().flatten());
        me
    }

    /// The tree whose leaves are the clusters of this tree of at most `leaf`
    /// unknowns, in the order of this tree, with the same clusters above
    /// them, so that the blocks of a matrix on the cut tree are unions of
    /// the blocks of a matrix on this one.
    pub fn cut(&self, leaf: usize) -> Self {
        fn copy(tree: &ClusterTree, at: usize, leaf: usize, out: &mut Vec<Cluster>) -> usize {
            let c = tree.clusters[at];
            let me = out.len();
            out.push(Cluster {
                children: None,
                ..c
            });
            if let Some((first, second)) = c.children.filter(|_| c.len > leaf) {
                let halves = (copy(tree, first, leaf, out), copy(tree, second, leaf, out));
                out[me].children = Some(halves);
            }
            me
        }
        let mut clusters = Vec::new();
        copy(self, 0, leaf, &mut clusters);
        ClusterTree {
            order: self.order.clone(),
            clusters,
        }
    }
}
