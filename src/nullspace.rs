//! The null space of a sparse matrix whose entries are known within a bound,
//! by an elimination that carries each entry's bound to first order and
//! decides the rank there: an entry within its bound is zero.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

use crate::constants::LU_PIVOT_THRESHOLD;

/// A value and a bound on its error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounded {
    pub val: f64,
    pub err: f64,
}

impl Bounded {
    /// A value without error.
    pub fn exact(val: f64) -> Self {
        Bounded { val, err: 0.0 }
    }

    /// Whether the value is within its bound of zero.
    pub fn negligible(self) -> bool {
        self.val.abs().partial_cmp(&self.err) != Some(std::cmp::Ordering::Greater)
    }

    /// The product, its bound to first order plus the rounding of the
    /// product itself.
    pub fn product(self, other: Bounded) -> Bounded {
        let val = self.val * other.val;
        Bounded {
            val,
            err: self.val.abs() * other.err + other.val.abs() * self.err + f64::EPSILON * val.abs(),
        }
    }

    /// Adds `other`, the bounds summed with the rounding of the sum.
    pub fn add(&mut self, other: Bounded) {
        self.val += other.val;
        self.err += other.err + f64::EPSILON * self.val.abs();
    }
}

#[derive(Clone, Copy)]
struct Entry {
    col: usize,
    v: Bounded,
}

/// A basis of the null space: `vectors[i]` is the sparse vector that is one
/// at the free column `free[i]`, zero at the other free columns, and solves
/// the eliminated rows at the pivot columns, each entry with its bound.
pub struct NullSpace {
    pub free: Vec<usize>,
    pub vectors: Vec<Vec<(usize, Bounded)>>,
}

/// The null space of the `nrows x ncols` matrix of `entries` (row, column,
/// value; repeated positions add). The elimination takes the column with the
/// fewest live entries next and, among the rows within `LU_PIVOT_THRESHOLD`
/// of its largest entry, the shortest as the pivot; an entry that its
/// update leaves within its bound of zero is dropped, and a column left
/// without entries is free.
pub fn null_space(nrows: usize, ncols: usize, entries: &[(usize, usize, Bounded)]) -> NullSpace {
    let mut rows: Vec<BTreeMap<usize, Bounded>> = vec![BTreeMap::new(); nrows];
    for &(r, c, v) in entries {
        rows[r].entry(c).and_modify(|k| k.add(v)).or_insert(v);
    }
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); ncols];
    let mut count = vec![0usize; ncols];
    for (r, row) in rows.iter_mut().enumerate() {
        row.retain(|_, v| !v.negligible());
        for &c in row.keys() {
            col_rows[c].push(r);
            count[c] += 1;
        }
    }
    let mut row_live = vec![true; nrows];
    let mut col_live = vec![true; ncols];
    let mut heap: BinaryHeap<Reverse<(usize, usize)>> =
        (0..ncols).map(|c| Reverse((count[c], c))).collect();
    let mut pivots: Vec<(usize, Vec<Entry>)> = Vec::new();
    let mut free = Vec::new();
    let mut changed = Vec::new();
    while let Some(Reverse((n, c))) = heap.pop() {
        if !col_live[c] || n != count[c] {
            continue;
        }
        let mut live: Vec<usize> = std::mem::take(&mut col_rows[c]);
        live.retain(|&r| row_live[r] && rows[r].contains_key(&c));
        live.sort_unstable();
        live.dedup();
        col_live[c] = false;
        if live.is_empty() {
            free.push(c);
            continue;
        }
        let mag = |r: usize| rows[r].get(&c).map_or(0.0, |v| v.val.abs());
        let largest = live.iter().map(|&r| mag(r)).fold(0.0, f64::max);
        let pr = (live.iter().copied())
            .filter(|&r| mag(r) >= LU_PIVOT_THRESHOLD * largest)
            .min_by_key(|&r| rows[r].len())
            .unwrap_or(live[0]);
        row_live[pr] = false;
        let prow: Vec<Entry> = (std::mem::take(&mut rows[pr]).into_iter())
            .map(|(col, v)| Entry { col, v })
            .collect();
        for e in &prow {
            count[e.col] -= 1;
            changed.push(e.col);
        }
        let p = prow
            .iter()
            .find(|e| e.col == c)
            .map_or(Bounded::exact(1.0), |e| e.v);
        for &i in live.iter().filter(|&&i| i != pr) {
            let row = &mut rows[i];
            let Some(a) = row.remove(&c) else {
                continue;
            };
            let l = Bounded {
                val: a.val / p.val,
                err: (a.val / p.val).abs()
                    * (a.err / a.val.abs() + p.err / p.val.abs() + f64::EPSILON),
            };
            for e in prow.iter().filter(|e| e.col != c) {
                let lu = l.product(e.v);
                let update = Bounded {
                    val: -lu.val,
                    err: lu.err,
                };
                match row.get_mut(&e.col) {
                    Some(v) => {
                        v.add(update);
                        if v.negligible() {
                            row.remove(&e.col);
                            count[e.col] -= 1;
                            changed.push(e.col);
                        }
                    }
                    None if !update.negligible() => {
                        row.insert(e.col, update);
                        col_rows[e.col].push(i);
                        count[e.col] += 1;
                        changed.push(e.col);
                    }
                    None => {}
                }
            }
        }
        changed.sort_unstable();
        changed.dedup();
        for &k in changed.iter().filter(|&&k| col_live[k]) {
            heap.push(Reverse((count[k], k)));
        }
        changed.clear();
        pivots.push((c, prow));
    }
    free.extend((0..ncols).filter(|&c| col_live[c]));
    free.sort_unstable();
    let mut ucol: Vec<Vec<usize>> = vec![Vec::new(); ncols];
    for (k, (c, row)) in pivots.iter().enumerate() {
        for e in row.iter().filter(|e| e.col != *c) {
            ucol[e.col].push(k);
        }
    }
    let mut y = vec![Bounded::exact(0.0); ncols];
    let mut seen = vec![false; pivots.len()];
    let vectors = (free.iter())
        .map(|&j| {
            let mut reached = Vec::new();
            let mut stack = vec![j];
            while let Some(col) = stack.pop() {
                for &k in &ucol[col] {
                    if !seen[k] {
                        seen[k] = true;
                        reached.push(k);
                        stack.push(pivots[k].0);
                    }
                }
            }
            reached.sort_unstable_by(|a, b| b.cmp(a));
            y[j] = Bounded::exact(1.0);
            for &k in &reached {
                seen[k] = false;
                let (c, row) = &pivots[k];
                let mut sum = Bounded::exact(0.0);
                let mut diag = Bounded::exact(1.0);
                for e in row {
                    match e.col == *c {
                        true => diag = e.v,
                        false => sum.add(e.v.product(y[e.col])),
                    }
                }
                let val = -sum.val / diag.val;
                y[*c] = Bounded {
                    val,
                    err: (sum.err + val.abs() * diag.err) / diag.val.abs()
                        + f64::EPSILON * val.abs(),
                };
            }
            let mut v: Vec<(usize, Bounded)> = std::iter::once(j)
                .chain(reached.iter().map(|&k| pivots[k].0))
                .filter_map(|c| {
                    let b = std::mem::replace(&mut y[c], Bounded::exact(0.0));
                    (b.val != 0.0).then_some((c, b))
                })
                .collect();
            v.sort_unstable_by_key(|e| e.0);
            v
        })
        .collect();
    NullSpace { free, vectors }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_constants::{gamma, U64};

    #[test]
    fn cancelled_entry_clears_error_bound_before_next_free_column() {
        let entries = [
            (0, 0, Bounded::exact(1.0)),
            (0, 1, Bounded::exact(1.0)),
            (0, 4, Bounded::exact(1.0)),
            (1, 1, Bounded::exact(1.0)),
            (1, 2, Bounded::exact(1.0)),
            (
                1,
                3,
                Bounded {
                    val: 1.0,
                    err: 1e-3,
                },
            ),
            (2, 2, Bounded::exact(1.0)),
            (2, 3, Bounded::exact(1.0)),
        ];
        let ns = null_space(3, 5, &entries);
        assert_eq!(ns.free, [3, 4]);
        let v_for_col4 = &ns.vectors[1];
        let b0 = v_for_col4
            .iter()
            .find(|&&(c, _)| c == 0)
            .expect("pivot column 0 is nonzero for free column 4")
            .1;
        assert_eq!(b0.val, -1.0);
        assert!(
            b0.err <= gamma(8, U64),
            "stale error bound leaked from previous free column: {:.3e}",
            b0.err
        );
    }
}
