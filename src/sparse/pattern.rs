//! Symmetric sparsity patterns in compressed-sparse-column form.

/// Symmetric sparsity pattern (full, not just lower triangle).
/// Used for AMD ordering and elimination tree construction. The indices are
/// `usize`, or on the pattern an analysis orders the `i32` of the ordering
/// crates: half the bytes, and handed to them as it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CscPattern<I = usize> {
    pub n: usize,
    pub col_ptr: Vec<I>,
    pub row_idx: Vec<I>,
}

/// An index type of a [`CscPattern`].
pub trait PatternIndex: Copy + Ord + Send + Sync {
    /// The largest index the type holds.
    const MAX: usize;
    /// `i`, checked against [`MAX`](Self::MAX) by the caller.
    fn of(i: usize) -> Self;
    fn get(self) -> usize;
}

impl PatternIndex for usize {
    const MAX: usize = usize::MAX;
    #[inline]
    fn of(i: usize) -> Self {
        i
    }
    #[inline]
    fn get(self) -> usize {
        self
    }
}

impl PatternIndex for i32 {
    const MAX: usize = i32::MAX as usize;
    #[inline]
    fn of(i: usize) -> Self {
        i as i32
    }
    #[inline]
    fn get(self) -> usize {
        self as usize
    }
}

impl<I: PatternIndex> CscPattern<I> {
    #[inline]
    pub(crate) fn col(&self, j: usize) -> &[I] {
        &self.row_idx[self.col_ptr[j].get()..self.col_ptr[j + 1].get()]
    }
}

/// The full symmetric pattern of a lower triangle (`col_ptr`, `row_idx`):
/// both `(i, j)` and `(j, i)` for every off-diagonal entry, rows sorted
/// within each column, with indices of type `I`; `None` where they do not
/// fit it.
///
/// Column `c` is the transposed entries above the diagonal followed by `c`'s
/// own lower column. Walking the columns in order delivers the transposed
/// entries of every column in ascending order and the lower columns are
/// sorted already, so no column is sorted.
pub fn symmetric_pattern<I: PatternIndex>(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
) -> Option<CscPattern<I>> {
    let counts = symmetric_counts(n, col_ptr, row_idx);
    if n > I::MAX || counts.total > I::MAX {
        return None;
    }
    Some(symmetric_fill(n, col_ptr, row_idx, counts))
}

pub(crate) fn symmetric_pattern_usize(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
) -> CscPattern {
    symmetric_fill(n, col_ptr, row_idx, symmetric_counts(n, col_ptr, row_idx))
}

enum ColumnCounts {
    Lower { above: Vec<usize> },
    Unsorted { col_counts: Vec<usize> },
}

struct SymmetricCounts {
    columns: ColumnCounts,
    total: usize,
}

fn symmetric_counts(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> SymmetricCounts {
    let mut above = vec![0usize; n];
    for j in 0..n {
        let mut prev = None;
        for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            if i < j || prev.is_some_and(|p| i <= p) {
                return unsorted_counts(n, col_ptr, row_idx, above);
            }
            prev = Some(i);
            if i != j {
                above[i] += 1;
            }
        }
    }
    SymmetricCounts {
        total: row_idx.len() + above.iter().sum::<usize>(),
        columns: ColumnCounts::Lower { above },
    }
}

fn unsorted_counts(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    mut col_counts: Vec<usize>,
) -> SymmetricCounts {
    col_counts.fill(0);
    for j in 0..n {
        for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            col_counts[j] += 1;
            if i != j {
                col_counts[i] += 1;
            }
        }
    }
    SymmetricCounts {
        total: col_counts.iter().sum::<usize>(),
        columns: ColumnCounts::Unsorted { col_counts },
    }
}

fn alloc_pattern<I: PatternIndex>(
    n: usize,
    total: usize,
    col_len: impl Fn(usize) -> usize,
) -> (Vec<I>, Vec<usize>, Vec<I>) {
    let mut out_ptr = Vec::with_capacity(n + 1);
    let mut next = Vec::with_capacity(n);
    out_ptr.push(I::of(0));
    for c in 0..n {
        let at = out_ptr[c].get();
        next.push(at);
        out_ptr.push(I::of(at + col_len(c)));
    }
    (out_ptr, next, vec![I::of(0); total])
}

fn symmetric_fill<I: PatternIndex>(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    counts: SymmetricCounts,
) -> CscPattern<I> {
    let (mut out_ptr, mut next, mut out_idx) = match counts.columns {
        ColumnCounts::Lower { above } => {
            let (out_ptr, mut next, mut out_idx) = alloc_pattern::<I>(n, counts.total, |c| {
                above[c] + (col_ptr[c + 1] - col_ptr[c])
            });
            for j in 0..n {
                let own = &row_idx[col_ptr[j]..col_ptr[j + 1]];
                let at = out_ptr[j].get() + above[j];
                for (d, &i) in out_idx[at..at + own.len()].iter_mut().zip(own) {
                    *d = I::of(i);
                }
                for &i in own {
                    if i != j {
                        out_idx[next[i]] = I::of(j);
                        next[i] += 1;
                    }
                }
            }
            return CscPattern {
                n,
                col_ptr: out_ptr,
                row_idx: out_idx,
            };
        }
        ColumnCounts::Unsorted { col_counts } => alloc_pattern(n, counts.total, |c| col_counts[c]),
    };
    for j in 0..n {
        for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            out_idx[next[j]] = I::of(i);
            next[j] += 1;
            if i != j {
                out_idx[next[i]] = I::of(j);
                next[i] += 1;
            }
        }
    }
    let mut write = 0usize;
    for j in 0..n {
        let start = out_ptr[j].get();
        let end = out_ptr[j + 1].get();
        out_ptr[j] = I::of(write);
        out_idx[start..end].sort_unstable();
        let mut prev = None;
        for k in start..end {
            let r = out_idx[k];
            if prev != Some(r) {
                out_idx[write] = r;
                write += 1;
                prev = Some(r);
            }
        }
    }
    out_ptr[n] = I::of(write);
    out_idx.truncate(write);
    CscPattern {
        n,
        col_ptr: out_ptr,
        row_idx: out_idx,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetric_pattern_sorts_and_deduplicates_full_and_mixed_inputs() {
        let col_ptr = [0, 2, 5, 7];
        let row_idx = [0, 1, 0, 1, 2, 1, 2];
        let pat_usize: CscPattern<usize> = symmetric_pattern(3, &col_ptr, &row_idx).unwrap();
        assert_eq!(pat_usize.col_ptr, vec![0, 2, 5, 7]);
        assert_eq!(pat_usize.row_idx, vec![0, 1, 0, 1, 2, 1, 2]);

        let pat_i32: CscPattern<i32> = symmetric_pattern(3, &col_ptr, &row_idx).unwrap();
        assert_eq!(pat_i32.col_ptr, vec![0, 2, 5, 7]);
        assert_eq!(pat_i32.row_idx, vec![0, 1, 0, 1, 2, 1, 2]);

        let mixed_ptr = [0, 2, 4, 7];
        let mixed_idx = [0, 2, 0, 1, 0, 1, 2];
        let mixed: CscPattern<usize> = symmetric_pattern(3, &mixed_ptr, &mixed_idx).unwrap();
        assert_eq!(mixed.col_ptr, vec![0, 3, 6, 9]);
        assert_eq!(mixed.row_idx, vec![0, 1, 2, 0, 1, 2, 0, 1, 2]);

        let dup_ptr = [0, 4, 5, 6];
        let dup_idx = [2, 1, 1, 0, 1, 2];
        let dedup: CscPattern<usize> = symmetric_pattern(3, &dup_ptr, &dup_idx).unwrap();
        assert_eq!(dedup.col_ptr, vec![0, 3, 5, 7]);
        assert_eq!(dedup.row_idx, vec![0, 1, 2, 0, 1, 0, 2]);
    }
}
