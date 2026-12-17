//! Symmetric sparsity patterns in compressed-sparse-column form.

/// Symmetric sparsity pattern (full, not just lower triangle).
/// Used for AMD ordering and elimination tree construction. The indices are
/// `usize`, or on the pattern an analysis orders the `i32` of the ordering
/// crates: half the bytes, and handed to them as it is.
#[derive(Debug, Clone)]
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
        for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            if i < j {
                return unsorted_counts(n, col_ptr, row_idx, above);
            }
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

fn symmetric_fill<I: PatternIndex>(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    counts: SymmetricCounts,
) -> CscPattern<I> {
    match counts.columns {
        ColumnCounts::Lower { above } => {
            let mut out_ptr = Vec::with_capacity(n + 1);
            let mut next = Vec::with_capacity(n);
            out_ptr.push(I::of(0));
            for c in 0..n {
                let at = out_ptr[c].get();
                next.push(at);
                out_ptr.push(I::of(at + above[c] + (col_ptr[c + 1] - col_ptr[c])));
            }
            let mut out_idx = vec![I::of(0); counts.total];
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
            CscPattern {
                n,
                col_ptr: out_ptr,
                row_idx: out_idx,
            }
        }
        ColumnCounts::Unsorted { col_counts } => {
            let mut pat_col_ptr = Vec::with_capacity(n + 1);
            let mut offsets = Vec::with_capacity(n);
            pat_col_ptr.push(I::of(0));
            for j in 0..n {
                let at = pat_col_ptr[j].get();
                offsets.push(at);
                pat_col_ptr.push(I::of(at + col_counts[j]));
            }
            let mut pat_row_idx = vec![I::of(0); counts.total];
            for j in 0..n {
                for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
                    pat_row_idx[offsets[j]] = I::of(i);
                    offsets[j] += 1;
                    if i != j {
                        pat_row_idx[offsets[i]] = I::of(j);
                        offsets[i] += 1;
                    }
                }
            }
            for j in 0..n {
                let start = pat_col_ptr[j].get();
                let end = pat_col_ptr[j + 1].get();
                pat_row_idx[start..end].sort_unstable();
            }
            CscPattern {
                n,
                col_ptr: pat_col_ptr,
                row_idx: pat_row_idx,
            }
        }
    }
}
