//! Maximum matchings of square sparsity patterns and the column-surplus part
//! of their Dulmage-Mendelsohn decomposition.

use crate::ordering::btf::hk_transversal;

const UNMATCHED: usize = usize::MAX;

/// A maximum matching of an `n x n` sparsity pattern: pairs of a column and a
/// row that holds a structural entry in it, no column and no row in two pairs,
/// as many pairs as any matching of the pattern has (Hopcroft-Karp, the same
/// pass that gives the KLU path its zero-free diagonal).
#[derive(Clone, Debug)]
pub struct Matching {
    row_of_col: Vec<usize>,
    col_of_row: Vec<usize>,
    size: usize,
}

impl Matching {
    /// The maximum matching of the pattern in compressed columns: the rows of
    /// column `j` are `row_idx[col_ptr[j]..col_ptr[j + 1]]`.
    pub fn maximum(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> Matching {
        let (row_of_col, size) = hk_transversal(n, col_ptr, row_idx, true);
        let mut col_of_row = vec![UNMATCHED; n];
        for (j, &r) in row_of_col.iter().enumerate() {
            if r != UNMATCHED {
                col_of_row[r] = j;
            }
        }
        Matching {
            row_of_col,
            col_of_row,
            size,
        }
    }

    /// The number of pairs, the structural rank of the pattern.
    pub fn size(&self) -> usize {
        self.size
    }

    /// The row matched to column `col`, `None` for an unmatched column.
    pub fn row_of(&self, col: usize) -> Option<usize> {
        Some(self.row_of_col[col]).filter(|&r| r != UNMATCHED)
    }

    /// The column matched to row `row`, `None` for an unmatched row.
    pub fn col_of(&self, row: usize) -> Option<usize> {
        Some(self.col_of_row[row]).filter(|&c| c != UNMATCHED)
    }

    /// The columns of the horizontal block of the coarse Dulmage-Mendelsohn
    /// decomposition of the same pattern, the part with more columns than
    /// rows: the unmatched columns and every column an alternating path
    /// reaches from one (an entry to a row, the row's matched column). The set
    /// is the same for every maximum matching (Pothen and Fan, Computing the
    /// block triangular form of a sparse matrix, ACM TOMS 16, 1990, Sec. 2).
    pub fn surplus_columns(&self, col_ptr: &[usize], row_idx: &[usize]) -> Vec<bool> {
        let n = self.row_of_col.len();
        let mut surplus = vec![false; n];
        let mut stack: Vec<usize> = (0..n)
            .filter(|&j| self.row_of_col[j] == UNMATCHED)
            .collect();
        for &j in &stack {
            surplus[j] = true;
        }
        while let Some(j) = stack.pop() {
            for &r in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
                let k = self.col_of_row[r];
                if k != UNMATCHED && !surplus[k] {
                    surplus[k] = true;
                    stack.push(k);
                }
            }
        }
        surplus
    }
}
