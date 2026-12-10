//! Cluster trees from the geometry of the unknowns: the box of a support,
//! the bisection of the unknowns into a [`ClusterTree`], the boxes of its
//! clusters, and the condition under which two clusters lie apart.
//! <https://github.com/milanofthe/rslab/issues/341>

use crate::error::RslabError;

use super::tree::{Cluster, ClusterTree};

/// An axis-aligned box in space: the extent of the support of an unknown,
/// or of the supports of a cluster.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    min: [f64; 3],
    max: [f64; 3],
}

impl Bounds {
    const NONE: Bounds = Bounds {
        min: [f64::INFINITY, f64::INFINITY, f64::INFINITY],
        max: [f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY],
    };

    fn around(boxes: impl Iterator<Item = Bounds>) -> Bounds {
        boxes.fold(Bounds::NONE, Bounds::joined)
    }

    /// The box between two corners, each coordinate from the smaller to the
    /// larger of the two.
    pub fn new(a: [f64; 3], b: [f64; 3]) -> Self {
        Bounds {
            min: std::array::from_fn(|k| a[k].min(b[k])),
            max: std::array::from_fn(|k| a[k].max(b[k])),
        }
    }

    /// The box of a single point.
    pub fn point(at: [f64; 3]) -> Self {
        Bounds { min: at, max: at }
    }

    /// The corner with the smallest coordinates.
    pub fn min(&self) -> [f64; 3] {
        self.min
    }

    /// The corner with the largest coordinates.
    pub fn max(&self) -> [f64; 3] {
        self.max
    }

    /// The centre of the box.
    pub fn centre(&self) -> [f64; 3] {
        std::array::from_fn(|k| 0.5 * (self.min[k] + self.max[k]))
    }

    /// The smallest box that holds this box and `other`.
    pub fn joined(self, other: Bounds) -> Bounds {
        Bounds {
            min: std::array::from_fn(|k| self.min[k].min(other.min[k])),
            max: std::array::from_fn(|k| self.max[k].max(other.max[k])),
        }
    }

    /// The length of the diagonal of the box.
    pub fn diameter(&self) -> f64 {
        length(|k| self.max[k] - self.min[k])
    }

    /// The distance between this box and `other`, zero where they touch or
    /// overlap.
    pub fn gap(&self, other: &Bounds) -> f64 {
        length(|k| {
            (self.min[k] - other.max[k])
                .max(other.min[k] - self.max[k])
                .max(0.0)
        })
    }

    /// Whether this box and `other` lie apart by the standard admissibility
    /// condition: they do not touch, and the smaller of the two diameters is
    /// at most `eta` times their gap. A block of two clusters whose boxes
    /// lie apart is taken as a block of low rank, and a larger `eta` takes
    /// more blocks as such at a higher rank.
    pub fn apart(&self, other: &Bounds, eta: f64) -> bool {
        let gap = self.gap(other);
        gap > 0.0 && self.diameter().min(other.diameter()) <= eta * gap
    }
}

fn length(side: impl Fn(usize) -> f64) -> f64 {
    let sides: [f64; 3] = std::array::from_fn(side);
    sides.iter().map(|side| side * side).sum::<f64>().sqrt()
}

/// Where the bisection halves a cluster along the longest side of the box
/// of its centres.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Halving {
    /// At the median, so that the two halves hold the same number of
    /// unknowns up to one group. The tree is balanced on any geometry.
    Median,
    /// At the middle of the side, so that the two halves have boxes of the
    /// same extent. Where one half would be empty, the cluster is halved at
    /// the median.
    Middle,
}

struct Bisection<'a, G> {
    groups: &'a [G],
    centres: Vec<[f64; 3]>,
    leaf: usize,
    halving: Halving,
}

impl<G: AsRef<[usize]>> Bisection<'_, G> {
    fn size(&self, items: &[usize]) -> usize {
        items.iter().map(|&g| self.groups[g].as_ref().len()).sum()
    }

    fn cut(&self, items: &mut [usize], len: usize) -> usize {
        let centres = &self.centres;
        let around = Bounds::around(items.iter().map(|&g| Bounds::point(centres[g])));
        let sides: [f64; 3] = std::array::from_fn(|k| around.max[k] - around.min[k]);
        let longer = |best: usize, k: usize| if sides[k] > sides[best] { k } else { best };
        let axis = (0..sides.len()).fold(0, longer);
        items.sort_by(|&a, &b| centres[a][axis].total_cmp(&centres[b][axis]));
        let inside = |cut: usize| (1..items.len()).contains(&cut);
        let middle = around.centre()[axis];
        let at_middle = items.partition_point(|&g| centres[g][axis] < middle);
        if self.halving == Halving::Middle && inside(at_middle) {
            return at_middle;
        }
        let mut before = 0;
        let reaches_half = |&g: &usize| {
            before += self.groups[g].as_ref().len();
            2 * before >= len
        };
        let at_median = items
            .iter()
            .position(reaches_half)
            .map_or(1, |last| last + 1);
        at_median.clamp(1, items.len() - 1)
    }

    fn halve(&self, items: &mut [usize], out: &mut (Vec<usize>, Vec<Cluster>)) -> usize {
        let (at, start, len) = (out.1.len(), out.0.len(), self.size(items));
        out.1.push(Cluster {
            start,
            len,
            children: None,
        });
        if len <= self.leaf.max(1) || items.len() == 1 {
            for &g in items.iter() {
                out.0.extend_from_slice(self.groups[g].as_ref());
            }
        } else {
            let cut = self.cut(items, len);
            let (first, second) = items.split_at_mut(cut);
            let halves = (self.halve(first, out), self.halve(second, out));
            out.1[at].children = Some(halves);
        }
        at
    }

    fn apart(
        &self,
        parts: &[std::ops::Range<usize>],
        out: &mut (Vec<usize>, Vec<Cluster>),
    ) -> usize {
        if let [part] = parts {
            let mut items: Vec<usize> = part.clone().collect();
            return self.halve(&mut items, out);
        }
        let (at, start) = (out.1.len(), out.0.len());
        out.1.push(Cluster {
            start,
            len: 0,
            children: None,
        });
        let (first, second) = parts.split_at(parts.len() / 2);
        let halves = (self.apart(first, out), self.apart(second, out));
        out.1[at].len = out.0.len() - start;
        out.1[at].children = Some(halves);
        at
    }
}

fn bisected<G: AsRef<[usize]>>(
    supports: &[Bounds],
    parts: &[&[G]],
    leaf: usize,
    halving: Halving,
) -> Result<ClusterTree, RslabError> {
    let n = supports.len();
    let groups: Vec<&G> = parts.iter().flat_map(|part| part.iter()).collect();
    let members = || {
        groups
            .iter()
            .flat_map(|group| group.as_ref().iter().copied())
    };
    if let Some(outside) = members().find(|&unknown| unknown >= n) {
        return Err(RslabError::InvalidInput(format!(
            "a group holds unknown {outside} of {n}"
        )));
    }
    let mut held = vec![false; n];
    if members().any(|unknown| std::mem::replace(&mut held[unknown], true)) || held.contains(&false)
    {
        return Err(RslabError::InvalidInput(format!(
            "the groups do not hold each of the {n} unknowns once"
        )));
    }
    if groups.iter().any(|group| group.as_ref().is_empty()) {
        return Err(RslabError::InvalidInput("a group holds no unknown".into()));
    }
    let parts: Vec<&[G]> = parts
        .iter()
        .copied()
        .filter(|part| !part.is_empty())
        .collect();
    if parts.is_empty() {
        return ClusterTree::new(
            Vec::new(),
            vec![Cluster {
                start: 0,
                len: 0,
                children: None,
            }],
        );
    }
    let centres = groups
        .iter()
        .map(|group| {
            Bounds::around(group.as_ref().iter().map(|&unknown| supports[unknown])).centre()
        })
        .collect();
    let mut first = 0;
    let ranges: Vec<std::ops::Range<usize>> = parts
        .iter()
        .map(|part| {
            first += part.len();
            first - part.len()..first
        })
        .collect();
    let bisection = Bisection {
        groups: &groups,
        centres,
        leaf,
        halving,
    };
    let mut out = (Vec::with_capacity(n), Vec::new());
    bisection.apart(&ranges, &mut out);
    ClusterTree::new(out.0, out.1)
}

impl ClusterTree {
    /// The tree over the unknowns with the given `supports`, by bisection: a
    /// cluster of more than `leaf` unknowns is halved along the longest side
    /// of the box of the centres of its supports, at the place `halving`
    /// names.
    ///
    /// The tree over no unknowns is one empty cluster.
    pub fn bisected(
        supports: &[Bounds],
        leaf: usize,
        halving: Halving,
    ) -> Result<Self, RslabError> {
        let singles: Vec<[usize; 1]> = (0..supports.len()).map(|unknown| [unknown]).collect();
        bisected(supports, &[&singles], leaf, halving)
    }

    /// The tree of [`ClusterTree::bisected`] in which the unknowns of a
    /// group stay in one leaf, for unknowns that a block must hold together.
    /// A group counts with the centre of the box of its supports, and a
    /// group of more than `leaf` unknowns is a leaf of its own.
    ///
    /// Fails with [`RslabError::InvalidInput`] unless every unknown is in
    /// exactly one group.
    pub fn bisected_in_groups(
        supports: &[Bounds],
        groups: &[Vec<usize>],
        leaf: usize,
        halving: Halving,
    ) -> Result<Self, RslabError> {
        bisected(supports, &[groups], leaf, halving)
    }

    /// The tree of [`ClusterTree::bisected_in_groups`] over unknowns in
    /// parts, each a list of groups, in which no cluster below the root
    /// holds unknowns of two parts: the top of the tree halves the list of
    /// the parts until a cluster holds one part, which is then bisected on
    /// its own. A block of two such clusters lies within one part or
    /// between two, for an operator whose parts differ in kind or in scale,
    /// or that couples two parts alone.
    ///
    /// A part without groups adds nothing to the tree.
    ///
    /// Fails with [`RslabError::InvalidInput`] unless every unknown is in
    /// exactly one group.
    pub fn bisected_in_parts(
        supports: &[Bounds],
        parts: &[&[Vec<usize>]],
        leaf: usize,
        halving: Halving,
    ) -> Result<Self, RslabError> {
        bisected(supports, parts, leaf, halving)
    }

    /// The box of every cluster, as the box around the supports of its
    /// unknowns. `support` gives the box of an unknown, which need not be
    /// the one the tree was built from: the rows of a block can have other
    /// supports than its columns.
    pub fn bounds(&self, support: impl Fn(usize) -> Bounds) -> Vec<Bounds> {
        let clusters = self.clusters();
        let mut bounds = vec![Bounds::NONE; clusters.len()];
        for at in (0..clusters.len()).rev() {
            bounds[at] = match clusters[at].children {
                Some((first, second)) => bounds[first].joined(bounds[second]),
                None => Bounds::around(self.unknowns(at).iter().map(|&unknown| support(unknown))),
            };
        }
        bounds
    }
}
