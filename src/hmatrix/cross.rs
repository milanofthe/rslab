//! The adaptive cross approximation of an admissible block from its
//! entries: the factors of the block from a few of its rows and columns,
//! each chosen at the largest entry of what the factors do not explain yet
//! (partial pivoting). The rule that ends it looks at one row and one
//! column alone, so it is checked on sampled entries before the factors are
//! taken. <https://github.com/milanofthe/rslab/issues/341>

use crate::constants::{
    CROSS_CHECK_ENTRIES, CROSS_CHECK_MISFIT, CROSS_FIRST_ROWS, CROSS_PROBE_ENTRIES,
};
use crate::dense::qr::Bound;
use crate::numeric::simd::{axpy, dotc, norm2};
use crate::rng::Rng;
use crate::scalar::Scalar;

use super::low_rank::LowRank;
use super::matrix::Entries;

struct Factors<T> {
    m: usize,
    n: usize,
    u: Vec<T>,
    v: Vec<T>,
}

impl<T: Scalar> Factors<T> {
    fn rank(&self) -> usize {
        self.v.len() / self.n
    }

    fn entry(&self, i: usize, j: usize) -> T {
        let terms = (0..self.rank()).map(|t| self.u[t * self.m + i] * self.v[t * self.n + j]);
        terms.fold(T::zero(), |sum, term| sum + term)
    }

    fn norm_with(&self, column: &[T], row: &[T]) -> f64 {
        let mixed = (0..self.rank()).map(|t| {
            let (u, v) = (
                &self.u[t * self.m..(t + 1) * self.m],
                &self.v[t * self.n..(t + 1) * self.n],
            );
            2.0 * (dotc(u, column) * dotc(v, row)).real()
        });
        mixed.sum::<f64>() + squares(column) * squares(row)
    }
}

fn squares<T: Scalar>(x: &[T]) -> f64 {
    let n = norm2(x);
    n * n
}

fn without<T: Scalar>(line: &mut [T], along: &[T], weights: impl Iterator<Item = T>) {
    for (part, weight) in along.chunks_exact(line.len()).zip(weights) {
        if weight != T::zero() {
            axpy(part, -weight, line);
        }
    }
}

fn largest_unused<T: Scalar>(line: &[T], used: &[bool]) -> Option<usize> {
    let open = (0..line.len()).filter(|&at| !used[at] && line[at].magnitude_sq() > 0.0);
    open.max_by(|&a, &b| line[a].magnitude_sq().total_cmp(&line[b].magnitude_sq()))
}

fn shuffle_prefix(items: &mut [usize], count: usize, pick: &mut Rng) {
    let take = count.min(items.len());
    for k in 0..take {
        let at = k + pick.below(items.len() - k);
        items.swap(k, at);
    }
}

fn first_rows(m: usize) -> Vec<usize> {
    let last = CROSS_FIRST_ROWS - 1;
    let mut rows: Vec<usize> = (0..=last).map(|k| k * (m - 1) / last).collect();
    rows.dedup();
    rows
}

struct Block<'a, S: ?Sized> {
    source: &'a S,
    rows: &'a [usize],
    cols: &'a [usize],
    bound: Bound,
}

impl<S: ?Sized> Block<'_, S> {
    fn limit_sq(&self, norm_sq: f64) -> f64 {
        self.bound.at(norm_sq.sqrt()).powi(2)
    }

    fn row<T: Scalar>(&self, i: usize) -> Vec<T>
    where
        S: Entries<T>,
    {
        let mut row = vec![T::zero(); self.cols.len()];
        self.source.row(self.rows[i], self.cols, &mut row);
        row
    }

    fn misfit<T: Scalar>(&self, factors: &Factors<T>, i: usize, j: usize) -> (f64, f64)
    where
        S: Entries<T>,
    {
        let entry = self.source.entry(self.rows[i], self.cols[j]);
        (
            entry.magnitude_sq(),
            (entry - factors.entry(i, j)).magnitude_sq(),
        )
    }

    fn first_row<T: Scalar>(&self) -> (usize, Vec<T>)
    where
        S: Entries<T>,
    {
        let mut best = (0, Vec::new(), 0.0);
        for candidate in first_rows(self.rows.len()) {
            let row = self.row(candidate);
            let largest = row
                .iter()
                .map(|entry| entry.magnitude_sq())
                .fold(0.0, f64::max);
            if largest > best.2 || best.1.is_empty() {
                best = (candidate, row, largest);
            }
            if best.2 > 0.0 {
                break;
            }
        }
        (best.0, best.1)
    }

    fn unexplained<T: Scalar>(
        &self,
        factors: &Factors<T>,
        used_rows: &[bool],
        used_cols: &[bool],
        norm_sq: f64,
    ) -> Option<usize>
    where
        S: Entries<T>,
    {
        let (m, n) = (factors.m, factors.n);
        let mut open_rows: Vec<usize> = (0..m).filter(|&i| !used_rows[i]).collect();
        let mut open_cols: Vec<usize> = (0..n).filter(|&j| !used_cols[j]).collect();
        let (mr, nc) = (open_rows.len(), open_cols.len());
        if mr == 0 || nc == 0 {
            return None;
        }
        let roundoff_sq = T::EPSILON * T::EPSILON * norm_sq;
        let limit_sq = self.limit_sq(norm_sq).max(roundoff_sq);
        let (mut worst, mut estimate) = ((0, 0.0), 0.0);
        if mr.saturating_mul(nc) <= CROSS_PROBE_ENTRIES {
            let row_ids: Vec<usize> = open_rows.iter().map(|&i| self.rows[i]).collect();
            let col_ids: Vec<usize> = open_cols.iter().map(|&j| self.cols[j]).collect();
            let mut sampled = vec![T::zero(); mr * nc];
            self.source.dense(&row_ids, &col_ids, &mut sampled);
            for (ri, &i) in open_rows.iter().enumerate() {
                let (mut row_sum, mut row_max) = (0.0, 0.0f64);
                for (cj, &j) in open_cols.iter().enumerate() {
                    let entry = sampled[cj * mr + ri];
                    let res = (entry - factors.entry(i, j)).magnitude_sq();
                    row_sum += res;
                    row_max = row_max.max(res);
                }
                estimate += row_sum;
                if row_max > roundoff_sq && row_sum > worst.1 {
                    worst = (i, row_sum);
                }
            }
        } else {
            let used = m - mr;
            let mut pick = Rng::new((m * n + factors.rank() + used) as u64);
            shuffle_prefix(&mut open_cols, CROSS_PROBE_ENTRIES, &mut pick);
            if mr <= CROSS_PROBE_ENTRIES {
                let base = CROSS_PROBE_ENTRIES / mr;
                let extra = CROSS_PROBE_ENTRIES % mr;
                shuffle_prefix(&mut open_rows, extra, &mut pick);
                let mut cursor = 0;
                let mut col_idx = Vec::with_capacity(base + 1);
                let mut col_ids = Vec::with_capacity(base + 1);
                let mut row_buf = vec![T::zero(); base + 1];
                for (idx, &i) in open_rows.iter().enumerate() {
                    let count = base + usize::from(idx < extra);
                    col_idx.clear();
                    col_ids.clear();
                    for _ in 0..count {
                        let j = open_cols[cursor];
                        cursor += 1;
                        if cursor == nc {
                            cursor = 0;
                        }
                        col_idx.push(j);
                        col_ids.push(self.cols[j]);
                    }
                    self.source
                        .row(self.rows[i], &col_ids, &mut row_buf[..count]);
                    let (mut row_sum, mut row_max) = (0.0, 0.0f64);
                    for (&j, &entry) in col_idx.iter().zip(&row_buf[..count]) {
                        let res = (entry - factors.entry(i, j)).magnitude_sq();
                        row_sum += res;
                        row_max = row_max.max(res);
                    }
                    let row_est = (nc as f64 / count as f64) * row_sum;
                    estimate += row_est;
                    if row_max > roundoff_sq && row_est > worst.1 {
                        worst = (i, row_est);
                    }
                }
            } else {
                shuffle_prefix(&mut open_rows, CROSS_PROBE_ENTRIES, &mut pick);
                let mut sum = 0.0;
                for s in 0..CROSS_PROBE_ENTRIES {
                    let (i, j) = (open_rows[s], open_cols[s % nc]);
                    let (_, residual) = self.misfit(factors, i, j);
                    sum += residual;
                    if residual > roundoff_sq && residual > worst.1 {
                        worst = (i, residual);
                    }
                }
                estimate = (mr as f64) * (nc as f64) * sum / CROSS_PROBE_ENTRIES as f64;
            }
        }
        (worst.1 > 0.0 && estimate > limit_sq).then_some(worst.0)
    }

    fn follows<T: Scalar>(&self, factors: &Factors<T>) -> bool
    where
        S: Entries<T>,
    {
        let (m, n) = (factors.m, factors.n);
        let mut pick = Rng::new((m + n) as u64);
        let (mut entry, mut residual) = (0.0f64, 0.0f64);
        for _ in 0..CROSS_CHECK_ENTRIES.min(m * n) {
            let (i, j) = (pick.below(m), pick.below(n));
            let (sampled, misfit) = self.misfit(factors, i, j);
            (entry, residual) = (entry.max(sampled), residual.max(misfit));
        }
        residual <= CROSS_CHECK_MISFIT * CROSS_CHECK_MISFIT * entry
    }

    fn crossed<T: Scalar>(
        &self,
        (start, mut first): (usize, Option<Vec<T>>),
        cap: usize,
    ) -> (Factors<T>, bool)
    where
        S: Entries<T>,
    {
        let (m, n) = (self.rows.len(), self.cols.len());
        let mut factors = Factors {
            m,
            n,
            u: Vec::new(),
            v: Vec::new(),
        };
        let (mut used_rows, mut used_cols) = (vec![false; m], vec![false; n]);
        let (mut norm_sq, mut i) = (0.0, start);
        while factors.rank() < cap {
            used_rows[i] = true;
            let mut row = first.take().unwrap_or_else(|| self.row(i));
            let weights = (0..factors.rank()).map(|t| factors.u[t * m + i]);
            without(&mut row, &factors.v, weights);
            let Some(j) = largest_unused(&row, &used_cols) else {
                if used_cols.iter().all(|&used| used) {
                    return (factors, true);
                }
                match used_rows.iter().position(|&used| !used) {
                    Some(next) => i = next,
                    None => return (factors, true),
                }
                continue;
            };
            let roundoff_sq = T::EPSILON * T::EPSILON * norm_sq;
            if row[j].magnitude_sq() <= roundoff_sq {
                let Some(worst) = self.unexplained(&factors, &used_rows, &used_cols, norm_sq)
                else {
                    return (factors, true);
                };
                i = worst;
                continue;
            }
            used_cols[j] = true;
            let mut column = vec![T::zero(); m];
            self.source.col(self.cols[j], self.rows, &mut column);
            let weights = (0..factors.rank()).map(|t| factors.v[t * n + j]);
            without(&mut column, &factors.u, weights);
            let pivot = row[j].recip();
            column.iter_mut().for_each(|entry| *entry = *entry * pivot);
            let term_sq = squares(&column) * squares(&row);
            norm_sq = (norm_sq + factors.norm_with(&column, &row)).max(0.0);
            let next = largest_unused(&column, &used_rows);
            factors.u.extend_from_slice(&column);
            factors.v.extend_from_slice(&row);
            let small = term_sq <= self.limit_sq(norm_sq);
            i = match next.filter(|_| !small) {
                Some(next) => next,
                None => match self.unexplained(&factors, &used_rows, &used_cols, norm_sq) {
                    Some(worst) => worst,
                    None => return (factors, true),
                },
            };
        }
        (factors, false)
    }
}

/// The factors of the block of the unknowns `rows x cols` of `source` by an
/// adaptive cross approximation with partial pivoting, to the bound `bound`
/// (relative to the block in the Frobenius norm, or absolute), or `None` where the
/// block does not compress: where its rank reaches the one at which the
/// factors hold as many scalars as the block.
///
/// The approximation reads whole rows and columns
/// ([`Entries::row`], [`Entries::col`]) and single entries. It targets half of
/// `bound` during pivoting, checks entries drawn from unused rows and columns
/// whenever a term falls below that half-bound, and continues from the worst
/// row if the estimated residual exceeds it. Factors of rank zero or one are
/// compared with entries of the whole block before they are taken, and another
/// first row is tried where they do not follow it. The converged factors are
/// recompressed in the Frobenius norm to the remaining half of `bound`. An
/// absolute bound drops a block whose Frobenius norm lies below half of it to
/// rank zero.
///
/// This is what [`BlockSource::low_rank`](super::BlockSource::low_rank) of a source that knows its
/// entries alone returns.
pub fn cross<T: Scalar, S: Entries<T> + ?Sized>(
    source: &S,
    rows: &[usize],
    cols: &[usize],
    bound: Bound,
) -> Option<LowRank<T>> {
    let (m, n) = (rows.len(), cols.len());
    let cap = (m * n).checked_div(m + n)?.min(m.min(n));
    if cap == 0 {
        return None;
    }
    let half = bound.halved();
    let block = Block {
        source,
        rows,
        cols,
        bound: half,
    };
    let (start, first) = block.first_row();
    let (mut factors, mut converged) = block.crossed((start, Some(first)), cap);
    if factors.rank() <= 1 && !block.follows(&factors) {
        let others = first_rows(m).into_iter().filter(|&other| other != start);
        let retried = others.map(|other| block.crossed((other, None), cap));
        (factors, converged) = retried.into_iter().find(|retry| block.follows(&retry.0))?;
    }
    if !converged {
        return None;
    }
    let rank = factors.rank();
    let mut crossed = LowRank::new(m, n, rank, factors.u, factors.v).ok()?;
    crossed.truncate_frobenius(half).ok()?;
    Some(crossed)
}
