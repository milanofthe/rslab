//! The product of a hierarchical matrix (or an off-diagonal coupling block of
//! an H-LU factor) with vectors as a schedule over the output. The rows are
//! cut into slabs whose blocks hold about the same number of scalars, at least
//! a fixed number of them, every slab is written by one task, and a task
//! applies the leaves that reach into its slab in a fixed order, so the
//! product has the same bits on any number of threads. A block of low rank
//! that reaches into several slabs is projected onto its column factor once,
//! ahead of the slabs. A symmetric matrix holds the blocks on and above its
//! diagonal, and a block above the diagonal is applied a second time,
//! transposed. A block that is held in the lower precision is widened part by
//! part as it is applied.
//! <https://github.com/milanofthe/rslab/issues/341>

use crate::constants::{
    COUPLING_PANEL_MIN_COLS, COUPLING_SLABS_MIN, DENSE_LU_BLOCK, PRODUCT_SLABS_MIN,
    PRODUCT_SLAB_SCALARS,
};
use crate::dense::mat::{gemm, DisjointMat, MatMut, MatRef};
use crate::parallel::Scratch;
use crate::scalar::Scalar;
use rspool::{ranges_init, Disjoint, Work};

use super::low_rank::with_scalar_scratch;
use super::matrix::{Held, Leaf, APPLY_RATE};

#[derive(Clone, Copy, Debug)]
pub(super) struct Place {
    pub(super) row: usize,
    pub(super) col: usize,
}

#[derive(Clone, Copy, Debug)]
struct Apply {
    leaf: usize,
    transposed: bool,
}

#[derive(Clone, Debug)]
struct Slab {
    start: usize,
    len: usize,
    applies: Vec<(Apply, Option<usize>)>,
}

#[derive(Clone, Debug)]
pub(super) struct Schedule {
    row_origin: usize,
    col_origin: usize,
    slabs: Vec<Slab>,
    ahead: Vec<Apply>,
    ahead_at: Vec<usize>,
    work: f64,
    work_ahead: f64,
    col_split: bool,
}

#[derive(Clone, Copy)]
pub(super) enum Part {
    Entries(usize, usize),
    Left(usize, usize),
    Right,
}

pub(super) trait Entry<T: Scalar>: Sync {
    fn rows(&self) -> usize;
    fn cols(&self) -> usize;
    fn stored(&self) -> usize;
    fn rank(&self) -> usize;
    fn factored(&self) -> bool;
    fn lent<'s>(
        &'s self,
        transposed: bool,
        of: Part,
        wide: &'s mut Vec<T>,
    ) -> Option<MatRef<'s, T>>;
}

impl<T: Scalar> Entry<T> for Held<T> {
    fn rows(&self) -> usize {
        Held::rows(self)
    }

    fn cols(&self) -> usize {
        Held::cols(self)
    }

    fn stored(&self) -> usize {
        Held::stored(self)
    }

    fn rank(&self) -> usize {
        Held::rank(self)
    }

    fn factored(&self) -> bool {
        Held::factored(self)
    }

    fn lent<'s>(
        &'s self,
        transposed: bool,
        of: Part,
        wide: &'s mut Vec<T>,
    ) -> Option<MatRef<'s, T>> {
        match self {
            Held::Full(leaf) => part(leaf, transposed, of).map(|(view, turn)| turned(view, turn)),
            Held::Low(leaf) => {
                let (low, turn) = part(leaf, transposed, of)?;
                widen(low, wide);
                Some(turned(
                    MatRef::from_col_major(wide, low.rows(), low.cols()),
                    turn,
                ))
            }
        }
    }
}

impl<T: Scalar> Entry<T> for Leaf<T> {
    fn rows(&self) -> usize {
        Leaf::rows(self)
    }

    fn cols(&self) -> usize {
        Leaf::cols(self)
    }

    fn stored(&self) -> usize {
        Leaf::stored(self)
    }

    fn rank(&self) -> usize {
        Leaf::rank(self)
    }

    fn factored(&self) -> bool {
        matches!(self, Leaf::LowRank(_))
    }

    fn lent<'s>(
        &'s self,
        transposed: bool,
        of: Part,
        _wide: &'s mut Vec<T>,
    ) -> Option<MatRef<'s, T>> {
        part(self, transposed, of).map(|(view, turn)| turned(view, turn))
    }
}

struct Blocks<'a, L> {
    row_origin: usize,
    col_origin: usize,
    places: &'a [Place],
    leaves: &'a [L],
}

fn rows<S: Scalar>(of: MatRef<'_, S>, within: usize, len: usize) -> MatRef<'_, S> {
    of.sub(within, len, 0, of.cols())
}

fn cols<S: Scalar>(of: MatRef<'_, S>, within: usize, len: usize) -> MatRef<'_, S> {
    of.sub(0, of.rows(), within, len)
}

fn turned<S: Scalar>(view: MatRef<'_, S>, turn: bool) -> MatRef<'_, S> {
    if turn {
        view.t()
    } else {
        view
    }
}

fn part<S: Scalar>(leaf: &Leaf<S>, transposed: bool, part: Part) -> Option<(MatRef<'_, S>, bool)> {
    Some(match (leaf, part) {
        (Leaf::Dense(entries), Part::Entries(within, len)) if transposed => {
            (cols(entries.as_ref(), within, len), true)
        }
        (Leaf::Dense(entries), Part::Entries(within, len)) => {
            (rows(entries.as_ref(), within, len), false)
        }
        (Leaf::LowRank(block), Part::Left(within, len)) if transposed => {
            (rows(block.factors().1, within, len), false)
        }
        (Leaf::LowRank(block), Part::Left(within, len)) => {
            (rows(block.factors().0, within, len), false)
        }
        (Leaf::LowRank(block), Part::Right) if transposed => (block.factors().0, false),
        (Leaf::LowRank(block), Part::Right) => (block.factors().1, false),
        _ => return None,
    })
}

fn widen<T: Scalar>(low: MatRef<'_, T::Low>, wide: &mut Vec<T>) {
    wide.clear();
    for j in 0..low.cols() {
        match low.col(j) {
            Some(column) => wide.extend(column.iter().map(|&entry| T::promote(entry))),
            None => wide.extend((0..low.rows()).map(|i| T::promote(low.get(i, j)))),
        }
    }
}

impl<L> Blocks<'_, L> {
    fn span<T: Scalar>(&self, apply: Apply, is_source: bool) -> (usize, usize)
    where
        L: Entry<T>,
    {
        let (place, leaf) = (self.places[apply.leaf], &self.leaves[apply.leaf]);
        let origin = if is_source {
            self.col_origin
        } else {
            self.row_origin
        };
        if apply.transposed ^ is_source {
            (place.col - origin, leaf.cols())
        } else {
            (place.row - origin, leaf.rows())
        }
    }

    fn onto<T: Scalar>(&self, apply: Apply) -> (usize, usize)
    where
        L: Entry<T>,
    {
        self.span(apply, false)
    }

    fn from<T: Scalar>(&self, apply: Apply) -> (usize, usize)
    where
        L: Entry<T>,
    {
        self.span(apply, true)
    }

    fn project<T: Scalar>(&self, apply: Apply, x: MatRef<'_, T>, wide: &mut Vec<T>, inner: &mut [T])
    where
        L: Entry<T>,
    {
        let (rank, columns) = (self.leaves[apply.leaf].rank(), x.cols());
        if rank == 0 {
            inner.fill(T::zero());
            return;
        }
        if let Some(right) = self.leaves[apply.leaf].lent(apply.transposed, Part::Right, wide) {
            let (start, len) = self.from(apply);
            let onto = MatMut::from_col_major(inner, rank, columns);
            gemm(
                onto,
                false,
                right.t(),
                x.sub(start, len, 0, columns),
                T::one(),
            );
        } else {
            inner.fill(T::zero());
        }
    }

    fn apply_add<T: Scalar>(
        &self,
        (apply, alpha): (Apply, T),
        (within, len): (usize, usize),
        projection: Option<MatRef<'_, T>>,
        x: MatRef<'_, T>,
        onto: MatMut<'_, T>,
        wide: &mut Vec<T>,
    ) where
        L: Entry<T>,
    {
        if let Some(entries) =
            self.leaves[apply.leaf].lent(apply.transposed, Part::Entries(within, len), wide)
        {
            let (start, columns) = self.from(apply);
            gemm(
                onto,
                true,
                entries,
                x.sub(start, columns, 0, x.cols()),
                alpha,
            );
            return;
        }
        let rank = self.leaves[apply.leaf].rank();
        if rank == 0 || x.cols() == 0 {
            return;
        }
        if let Some(held) = projection {
            if let Some(left) =
                self.leaves[apply.leaf].lent(apply.transposed, Part::Left(within, len), wide)
            {
                gemm(onto, true, left, held, alpha);
            }
            return;
        }
        let need = rank * x.cols();
        with_scalar_scratch(need, |inner| {
            self.project(apply, x, wide, inner);
            let held = MatRef::from_col_major(inner, rank, x.cols());
            if let Some(left) =
                self.leaves[apply.leaf].lent(apply.transposed, Part::Left(within, len), wide)
            {
                gemm(onto, true, left, held, alpha);
            }
        });
    }
}

fn panel_count(primary: usize, columns: usize, col_split: bool) -> usize {
    if !col_split
        || primary == 0
        || primary >= COUPLING_SLABS_MIN
        || columns < 2 * COUPLING_PANEL_MIN_COLS
    {
        return 1;
    }
    (COUPLING_SLABS_MIN / primary)
        .min(columns / COUPLING_PANEL_MIN_COLS)
        .max(1)
}

fn col_panel(columns: usize, n_panels: usize, panel: usize) -> (usize, usize) {
    let base = columns / n_panels;
    let extra = columns % n_panels;
    let start = panel * base + panel.min(extra);
    let len = base + usize::from(panel < extra);
    (start, len)
}

fn cuts(
    rows: usize,
    spans: impl Iterator<Item = (usize, usize, f64)>,
    slabs_min: usize,
) -> Vec<usize> {
    let (mut slope, mut starts, mut total) = (vec![0.0; rows + 1], vec![false; rows], 0.0);
    for (start, len, work) in spans.filter(|&(_, len, _)| len > 0) {
        slope[start] += work / len as f64;
        slope[start + len] -= work / len as f64;
        starts[start] = true;
        total += work;
    }
    if total == 0.0 {
        return vec![0, rows];
    }
    let of_a_slab = (total / slabs_min as f64).min(PRODUCT_SLAB_SCALARS as f64);
    let share = |slab: usize| slab as f64 * of_a_slab;
    let fine = starts.iter().filter(|&&s| s).count() < slabs_min;
    let (mut cuts, mut done, mut rate, mut next) = (vec![0], 0.0, 0.0, 1);
    for row in 0..rows {
        let can_cut = if fine {
            let last = *cuts.last().unwrap_or(&0);
            (starts[row] || (row - last >= DENSE_LU_BLOCK && row.is_multiple_of(DENSE_LU_BLOCK)))
                && rows - row >= DENSE_LU_BLOCK
        } else {
            starts[row]
        };
        if can_cut && done > share(next) {
            cuts.push(row);
            while done > share(next) {
                next += 1;
            }
        }
        rate += slope[row];
        done += rate;
    }
    cuts.push(rows);
    cuts
}

impl Schedule {
    pub(super) fn new<T: Scalar, L: Entry<T>>(
        rows: usize,
        places: &[Place],
        leaves: &[L],
        mirrored: bool,
    ) -> Self {
        let direct = (0..leaves.len()).map(|leaf| Apply {
            leaf,
            transposed: false,
        });
        let above = |leaf: &usize| mirrored && places[*leaf].row != places[*leaf].col;
        let mirror = (0..leaves.len()).filter(above).map(|leaf| Apply {
            leaf,
            transposed: true,
        });
        Self::build(
            rows,
            (0, 0),
            places,
            leaves,
            direct.chain(mirror),
            PRODUCT_SLABS_MIN,
            false,
        )
    }

    pub(super) fn for_leaves<T: Scalar, L: Entry<T>>(
        rows: usize,
        origin: (usize, usize),
        places: &[Place],
        leaves: &[L],
        subset: &[usize],
        transposed: bool,
    ) -> Self {
        let applies = subset.iter().map(|&leaf| Apply { leaf, transposed });
        Self::build(
            rows,
            origin,
            places,
            leaves,
            applies,
            COUPLING_SLABS_MIN,
            true,
        )
    }

    fn build<T: Scalar, L: Entry<T>>(
        rows: usize,
        (row_origin, col_origin): (usize, usize),
        places: &[Place],
        leaves: &[L],
        applies: impl Iterator<Item = Apply>,
        slabs_min: usize,
        col_split: bool,
    ) -> Self {
        let blocks = Blocks {
            row_origin,
            col_origin,
            places,
            leaves,
        };
        let applies: Vec<Apply> = applies
            .filter(|&apply| blocks.onto::<T>(apply).1 > 0 && leaves[apply.leaf].stored() > 0)
            .collect();
        let stored = |apply: &Apply| leaves[apply.leaf].stored() as f64;
        let span = |apply: &Apply| {
            let (start, len) = blocks.onto::<T>(*apply);
            (start, len, stored(apply))
        };
        let cuts = cuts(rows, applies.iter().map(span), slabs_min);
        let slab = |ends: &[usize]| Slab {
            start: ends[0],
            len: ends[1] - ends[0],
            applies: Vec::new(),
        };
        let mut slabs: Vec<Slab> = cuts.windows(2).map(slab).collect();
        let (mut ahead, mut ahead_work, mut work, mut work_ahead) =
            (Vec::new(), Vec::new(), 0.0, 0.0);
        for apply in applies {
            let (start, len) = blocks.onto::<T>(apply);
            let first = cuts.partition_point(|&cut| cut <= start) - 1;
            let last = cuts.partition_point(|&cut| cut < start + len) - 1;
            let projected = (first < last && leaves[apply.leaf].factored()).then(|| {
                let w = leaves[apply.leaf].rank() * blocks.from::<T>(apply).1;
                work_ahead += w as f64;
                ahead.push(apply);
                ahead_work.push(w);
                ahead.len() - 1
            });
            work += stored(&apply);
            for slab in &mut slabs[first..=last] {
                slab.applies.push((apply, projected));
            }
        }
        if ahead.len() > 1 {
            let mut order: Vec<usize> = (0..ahead.len()).collect();
            order.sort_by(|&a, &b| ahead_work[b].cmp(&ahead_work[a]));
            let mut remap = vec![0; ahead.len()];
            for (new_idx, &old_idx) in order.iter().enumerate() {
                remap[old_idx] = new_idx;
            }
            ahead = order.into_iter().map(|idx| ahead[idx]).collect();
            for slab in &mut slabs {
                for (_, cut) in &mut slab.applies {
                    if let Some(old) = cut {
                        *old = remap[*old];
                    }
                }
            }
        }
        let work = (work - work_ahead).max(0.0);
        let ranks = ahead.iter().map(|apply: &Apply| leaves[apply.leaf].rank());
        let ahead_at = std::iter::once(0)
            .chain(ranks.scan(0, |before, rank| {
                *before += rank;
                Some(*before)
            }))
            .collect();
        Schedule {
            row_origin,
            col_origin,
            slabs,
            ahead,
            ahead_at,
            work,
            work_ahead,
            col_split,
        }
    }

    pub(super) fn slabs_len(&self) -> usize {
        self.slabs.len()
    }

    pub(super) fn ahead(&self) -> usize {
        self.ahead_at[self.ahead.len()]
    }

    pub(super) fn apply_add<T: Scalar, L: Entry<T>>(
        &self,
        places: &[Place],
        leaves: &[L],
        alpha: T,
        x: MatRef<'_, T>,
        y: MatMut<'_, T>,
    ) {
        self.apply_add_core(places, leaves, alpha, x, y, None);
    }

    pub(super) fn apply_add_in<T: Scalar, L: Entry<T>>(
        &self,
        places: &[Place],
        leaves: &[L],
        alpha: T,
        x: MatRef<'_, T>,
        y: MatMut<'_, T>,
        ahead_scratch: &Scratch<Vec<T>>,
    ) {
        self.apply_add_core(places, leaves, alpha, x, y, Some(ahead_scratch));
    }

    fn apply_add_core<T: Scalar, L: Entry<T>>(
        &self,
        places: &[Place],
        leaves: &[L],
        alpha: T,
        x: MatRef<'_, T>,
        y: MatMut<'_, T>,
        ahead_scratch: Option<&Scratch<Vec<T>>>,
    ) {
        let blocks = Blocks {
            row_origin: self.row_origin,
            col_origin: self.col_origin,
            places,
            leaves,
        };
        let columns = x.cols();
        if self.ahead.is_empty() {
            self.apply_slabs(&blocks, alpha, x, y, &[]);
            return;
        }
        let need = self.ahead() * columns;
        let run_ahead = |held: &mut [T]| {
            let n_ahead = self.ahead.len();
            let n_panels = panel_count(n_ahead, columns, self.col_split);
            let total_tasks = n_ahead * n_panels;
            let flops = self.work_ahead * columns as f64;
            let held_disjoint = Disjoint::new(held);
            ranges_init(
                total_tasks,
                Work::of(flops, APPLY_RATE.of::<T>()),
                Vec::<T>::new,
                |wide, range| {
                    for task in range {
                        let ahead_idx = task / n_panels;
                        let panel = task % n_panels;
                        let (col_start, col_len) = col_panel(columns, n_panels, panel);
                        let from = self.ahead_at[ahead_idx];
                        let rank = self.ahead_at[ahead_idx + 1] - from;
                        let offset = from * columns + col_start * rank;
                        let len = rank * col_len;
                        // SAFETY: The offsets in `ahead_at` partition `held` across `ahead_idx`,
                        // and `col_panel` partitions `0..columns` across `panel` in column-major
                        // `(rank, columns)` order, so each `(ahead_idx, panel)` owns a disjoint
                        // slice of `held`.
                        let dst = unsafe { held_disjoint.range(offset..offset + len) };
                        let x_sub = cols(x, col_start, col_len);
                        blocks.project(self.ahead[ahead_idx], x_sub, wide, dst);
                    }
                },
            );
        };
        if let Some(scratch) = ahead_scratch {
            scratch.with(|buf| {
                if buf.len() < need {
                    buf.resize(need, T::zero());
                }
                let held = &mut buf[..need];
                run_ahead(held);
                self.apply_slabs(&blocks, alpha, x, y, held);
            });
        } else {
            let mut held = vec![T::zero(); need];
            run_ahead(&mut held);
            self.apply_slabs(&blocks, alpha, x, y, &held);
        }
    }

    fn apply_slabs<T: Scalar, L: Entry<T>>(
        &self,
        blocks: &Blocks<'_, L>,
        alpha: T,
        x: MatRef<'_, T>,
        y: MatMut<'_, T>,
        held: &[T],
    ) {
        let columns = x.cols();
        let rate = APPLY_RATE.of::<T>();
        let flops = self.work * columns as f64;
        let n_slabs = self.slabs.len();
        let n_panels = panel_count(n_slabs, columns, self.col_split);
        let total_tasks = n_slabs * n_panels;
        let y_disjoint = DisjointMat::new(y);
        ranges_init(
            total_tasks,
            Work::of(flops, rate),
            Vec::<T>::new,
            |wide, range| {
                for task in range {
                    let slab_idx = task / n_panels;
                    let panel = task % n_panels;
                    let slab = &self.slabs[slab_idx];
                    let (col_start, col_len) = col_panel(columns, n_panels, panel);
                    // SAFETY: The slabs in `self.slabs` partition rows `0..y.rows()`, and
                    // `col_panel` partitions columns `0..columns`, so each `(slab_idx, panel)`
                    // owns a disjoint rectangle of `y`.
                    let output =
                        unsafe { y_disjoint.sub_mut(slab.start, slab.len, col_start, col_len) };
                    let x_sub = cols(x, col_start, col_len);
                    self.apply_slab(
                        (blocks, slab),
                        alpha,
                        x_sub,
                        output,
                        (held, columns, col_start, col_len),
                        wide,
                    );
                }
            },
        );
    }

    fn apply_slab<T: Scalar, L: Entry<T>>(
        &self,
        (blocks, slab): (&Blocks<'_, L>, &Slab),
        alpha: T,
        x: MatRef<'_, T>,
        mut output: MatMut<'_, T>,
        (held, total_columns, col_start, col_len): (&[T], usize, usize, usize),
        wide: &mut Vec<T>,
    ) {
        for &(apply, cut) in &slab.applies {
            let (start, len) = blocks.onto::<T>(apply);
            let (lo, hi) = (
                start.max(slab.start),
                (start + len).min(slab.start + slab.len),
            );
            let onto = output.rb_mut().sub(lo - slab.start, hi - lo, 0, col_len);
            let proj = cut.map(|at| {
                let (from, rank) = (self.ahead_at[at], self.ahead_at[at + 1] - self.ahead_at[at]);
                MatRef::from_col_major(
                    &held[from * total_columns..][..rank * total_columns],
                    rank,
                    total_columns,
                )
                .sub(0, rank, col_start, col_len)
            });
            blocks.apply_add((apply, alpha), (lo - start, hi - lo), proj, x, onto, wide);
        }
    }
}
