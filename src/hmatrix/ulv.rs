//! Native strong-admissibility H2-ULV factorization of an [`H2Matrix`].
//!
//! At each level from the deepest clusters up to the root, each cluster basis
//! is completed to a unitary Householder rotation that splits the local space
//! into skeleton degrees of freedom (which carry all far-field interactions)
//! and redundant degrees of freedom (which vanish in every far-field block).
//! Independent sets of redundant blocks are eliminated in parallel via dense
//! LU pivots against their near-field neighbors, and surviving skeleton blocks
//! merge into parent clusters up to a single dense root factorization.
//!
//! When `tol == 0.0`, every Schur fill-in block is retained so the
//! factorization solves the `H2Matrix` system to rounding accuracy. When
//! `tol > 0.0`, skeleton-to-skeleton fill-in is retained into parent blocks
//! and ancestor far-field couplings, while non-near redundant fill-in below
//! `tol` times the local diagonal scale is omitted so the near-field graph
//! stays sparse.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::constants::{BOOKKEEPING, LU_PIVOT_THRESHOLD, SWEEP_GROUP_COLS};
use crate::dense::lu::Lu;
use crate::dense::mat::{gemm, gemm_conj, norm, Mat, MatMut, MatRef};
use crate::dense::qr::{Qr, Reflectors};
use crate::dense::svd::dense_svd;
use crate::error::RslabError;
use crate::memory::MemoryPlan;
use crate::numeric::krylov::Preconditioner;
use crate::scalar::Scalar;
use rspool::{chunks_mut, map, threads, Work};

use super::basis::{BasisNode, ClusterBasis};
use super::coupling::{cluster_map, FarBlock};
use super::h2_matrix::{H2Matrix, H2UlvParts};
use super::matrix::{Held, Leaf, APPLY_RATE};
use super::product::Place;
use super::tree::ClusterTree;

type BlockMap<T> = BTreeMap<(usize, usize), Mat<T>>;
type SubRotations<T> = Vec<Option<(usize, Reflectors<T>)>>;
type FarIndex = HashMap<(usize, usize), (usize, bool)>;
type FarByLevel = Vec<Vec<(usize, usize)>>;

struct ClusterRotation<T> {
    row_q: Reflectors<T>,
    row_r: Mat<T>,
    col_part: Option<(Reflectors<T>, Mat<T>)>,
    s_row: usize,
    s_col: usize,
    d: usize,
}

struct WaveSlot<T> {
    input: Option<WaveInput<T>>,
    output: Option<WaveOutput<T>>,
}

struct TreeInfo {
    depth: Vec<usize>,
    parent: Vec<usize>,
    is_left: Vec<bool>,
    levels: Vec<Vec<usize>>,
    max_depth: usize,
}

impl TreeInfo {
    fn of(tree: &ClusterTree) -> Self {
        let clusters = tree.clusters();
        let nc = clusters.len();
        let mut depth = vec![0usize; nc];
        let mut parent = vec![0usize; nc];
        let mut is_left = vec![false; nc];
        let mut max_depth = 0usize;
        for (c, info) in clusters.iter().enumerate() {
            if let Some((c0, c1)) = info.children {
                let d = depth[c] + 1;
                depth[c0] = d;
                depth[c1] = d;
                parent[c0] = c;
                parent[c1] = c;
                is_left[c0] = true;
                is_left[c1] = false;
                max_depth = max_depth.max(d);
            }
        }
        let mut levels: Vec<Vec<usize>> = (0..=max_depth).map(|_| Vec::new()).collect();
        for (c, &d) in depth.iter().enumerate() {
            levels[d].push(c);
        }
        TreeInfo {
            depth,
            parent,
            is_left,
            levels,
            max_depth,
        }
    }
}

struct ElimStep<T> {
    cluster: usize,
    s_row: usize,
    s_col: usize,
    pivot: Lu<T>,
    u_self: Mat<T>,
    u_nbrs: Vec<(usize, Mat<T>)>,
    l_self: Option<Mat<T>>,
    l_nbrs: Option<Vec<(usize, Mat<T>)>>,
}

impl<T: Scalar> ElimStep<T> {
    fn stored(&self) -> usize {
        let piv = self.pivot.n() * self.pivot.n();
        let u = self.u_self.rows() * self.u_self.cols()
            + self
                .u_nbrs
                .iter()
                .map(|(_, m)| m.rows() * m.cols())
                .sum::<usize>();
        let l = self.l_self.as_ref().map_or(0, |m| m.rows() * m.cols())
            + self.l_nbrs.as_ref().map_or(0, |v| {
                v.iter().map(|(_, m)| m.rows() * m.cols()).sum::<usize>()
            });
        piv + u + l
    }

    fn demoted(&self) -> ElimStep<T::Low> {
        ElimStep {
            cluster: self.cluster,
            s_row: self.s_row,
            s_col: self.s_col,
            pivot: self.pivot.demoted(),
            u_self: self.u_self.demoted(),
            u_nbrs: self.u_nbrs.iter().map(|(j, m)| (*j, m.demoted())).collect(),
            l_self: self.l_self.as_ref().map(Mat::demoted),
            l_nbrs: self
                .l_nbrs
                .as_ref()
                .map(|v| v.iter().map(|(i, m)| (*i, m.demoted())).collect()),
        }
    }
}

struct LevelFactor<T> {
    clusters: Vec<usize>,
    row_q: Vec<Reflectors<T>>,
    row_sub_q: SubRotations<T>,
    col_q: Option<Vec<Reflectors<T>>>,
    col_sub_q: Option<SubRotations<T>>,
    waves: Vec<Vec<ElimStep<T>>>,
    merges: Vec<(usize, usize, usize, usize, usize, usize, usize)>,
}

impl<T: Scalar> LevelFactor<T> {
    fn rotation_stored(&self) -> usize {
        let r: usize = self.row_q.iter().map(Reflectors::stored).sum();
        let rs: usize = self
            .row_sub_q
            .iter()
            .flatten()
            .map(|(_, q)| q.stored())
            .sum();
        let c: usize = self
            .col_q
            .as_ref()
            .map_or(0, |qs| qs.iter().map(Reflectors::stored).sum());
        let cs: usize = self
            .col_sub_q
            .as_ref()
            .map_or(0, |qs| qs.iter().flatten().map(|(_, q)| q.stored()).sum());
        r + rs + c + cs
    }

    fn elim_stored(&self) -> usize {
        self.waves
            .iter()
            .flat_map(|w| w.iter())
            .map(ElimStep::stored)
            .sum()
    }

    fn demoted(&self) -> LevelFactor<T::Low> {
        LevelFactor {
            clusters: self.clusters.clone(),
            row_q: self.row_q.iter().map(Reflectors::demoted).collect(),
            row_sub_q: self
                .row_sub_q
                .iter()
                .map(|o| o.as_ref().map(|(off, q)| (*off, q.demoted())))
                .collect(),
            col_q: self
                .col_q
                .as_ref()
                .map(|qs| qs.iter().map(Reflectors::demoted).collect()),
            col_sub_q: self.col_sub_q.as_ref().map(|qs| {
                qs.iter()
                    .map(|o| o.as_ref().map(|(off, q)| (*off, q.demoted())))
                    .collect()
            }),
            waves: self
                .waves
                .iter()
                .map(|w| w.iter().map(ElimStep::demoted).collect())
                .collect(),
            merges: self.merges.clone(),
        }
    }
}

/// Native strong-admissibility H2-ULV factorization of a square or symmetric
/// [`H2Matrix`].
///
/// Implements [`Preconditioner`] directly from the H2 representation without
/// constructing an intermediate H1 matrix or H-LU factor.
pub struct H2Ulv<T: Scalar> {
    order: Vec<usize>,
    symmetric: bool,
    leaves: Vec<(usize, usize, usize)>,
    cluster_rows: Vec<usize>,
    cluster_cols: Vec<usize>,
    levels: Vec<LevelFactor<T>>,
    root_lu: Lu<T>,
    raised: usize,
}

impl<T: Scalar> H2Ulv<T> {
    /// Dimension of the factored operator.
    pub fn n(&self) -> usize {
        self.order.len()
    }

    /// Number of diagonal pivots raised to the floor during factorization.
    pub fn raised(&self) -> usize {
        self.raised
    }

    /// Scalars stored across unitary rotations, elimination factors, and the
    /// dense root LU factorization.
    pub fn stored(&self) -> usize {
        let rot: usize = self.levels.iter().map(LevelFactor::rotation_stored).sum();
        let elim: usize = self.levels.iter().map(LevelFactor::elim_stored).sum();
        rot + elim + self.root_lu.n() * self.root_lu.n()
    }

    /// Bytes occupied by unitary Householder rotations.
    pub fn rotation_bytes(&self) -> usize {
        self.levels
            .iter()
            .map(LevelFactor::rotation_stored)
            .sum::<usize>()
            * std::mem::size_of::<T>()
    }

    /// Bytes occupied by local elimination pivots and neighbor multipliers.
    pub fn factor_bytes(&self) -> usize {
        let elim: usize = self.levels.iter().map(LevelFactor::elim_stored).sum();
        (elim + self.root_lu.n() * self.root_lu.n()) * std::mem::size_of::<T>()
    }

    /// Total bytes occupied by all stored scalars in the factorization.
    pub fn bytes(&self) -> usize {
        self.rotation_bytes() + self.factor_bytes()
    }

    /// Bytes that [`Preconditioner::apply_block`] allocates transiently for
    /// `s` right-hand sides beside the factorization on the active thread pool.
    pub fn apply_bytes(&self, s: usize) -> usize {
        if s == 0 || self.order.is_empty() {
            return 0;
        }
        let group = SWEEP_GROUP_COLS;
        let width = s.min(group);
        let active_groups = s.div_ceil(group).min(threads().max(1));
        let sum_rows: usize = self.cluster_rows.iter().sum();
        let sum_cols: usize = self.cluster_cols.iter().sum();
        let max_d = self
            .levels
            .iter()
            .flat_map(|l| l.waves.iter())
            .flat_map(|w| w.iter())
            .map(|step| step.pivot.n())
            .max()
            .unwrap_or(0);
        active_groups * (sum_rows + sum_cols + max_d) * width * std::mem::size_of::<T>()
    }

    /// Demotes the entire factorization to `T::Low` for
    /// [`MixedPrecision`](crate::MixedPrecision).
    pub fn demoted(&self) -> H2Ulv<T::Low> {
        H2Ulv {
            order: self.order.clone(),
            symmetric: self.symmetric,
            leaves: self.leaves.clone(),
            cluster_rows: self.cluster_rows.clone(),
            cluster_cols: self.cluster_cols.clone(),
            levels: self.levels.iter().map(LevelFactor::demoted).collect(),
            root_lu: self.root_lu.demoted(),
            raised: self.raised,
        }
    }

    fn apply_columns(&self, x: &[T], y: &mut [T], cols: usize) {
        let n = self.order.len();
        if n == 0 || cols == 0 {
            return;
        }
        let nc = self.cluster_rows.len();
        let mut b_buf: Vec<Mat<T>> = (0..nc).map(|_| Mat::zeros(0, 0)).collect();
        for &(c, start, len) in &self.leaves {
            let mut block = Mat::zeros(len, cols);
            for col in 0..cols {
                let src = &x[col * n..(col + 1) * n];
                let dst = block.col_mut(col);
                for (r, slot) in dst.iter_mut().enumerate() {
                    *slot = src[self.order[start + r]];
                }
            }
            b_buf[c] = block;
        }

        let max_d = self
            .levels
            .iter()
            .flat_map(|l| l.waves.iter())
            .flat_map(|w| w.iter())
            .map(|s| s.pivot.n())
            .max()
            .unwrap_or(0);
        let mut r_scratch = vec![T::zero(); max_d * cols];

        for level in &self.levels {
            for (idx, &c) in level.clusters.iter().enumerate() {
                level.row_q[idx].apply_qh(&mut b_buf[c]);
                if let Some((off, sub_q)) = &level.row_sub_q[idx] {
                    apply_sub_rev_qh(*off, sub_q, &mut b_buf[c]);
                }
            }
            for wave in &level.waves {
                for step in wave {
                    let t = step.cluster;
                    let s_row = step.s_row;
                    let mut b_r =
                        load_redundant(&b_buf[t], s_row, step.pivot.n(), cols, &mut r_scratch);
                    if self.symmetric {
                        if s_row > 0 {
                            gemm(
                                b_buf[t].as_mut().sub(0, s_row, 0, cols),
                                true,
                                step.u_self.as_ref().t(),
                                b_r.rb(),
                                -T::one(),
                            );
                        }
                        for (j, u_tj) in &step.u_nbrs {
                            let rows_j = u_tj.cols();
                            gemm(
                                b_buf[*j].as_mut().sub(0, rows_j, 0, cols),
                                true,
                                u_tj.as_ref().t(),
                                b_r.rb(),
                                -T::one(),
                            );
                        }
                        step.pivot.solve(b_r.rb_mut());
                        write_rows(&mut b_buf[t], s_row, b_r.rb());
                    } else {
                        step.pivot.solve(b_r.rb_mut());
                        write_rows(&mut b_buf[t], s_row, b_r.rb());
                        if let Some(l_self) = &step.l_self {
                            if s_row > 0 {
                                gemm(
                                    b_buf[t].as_mut().sub(0, s_row, 0, cols),
                                    true,
                                    l_self.as_ref(),
                                    b_r.rb(),
                                    -T::one(),
                                );
                            }
                        }
                        if let Some(l_nbrs) = &step.l_nbrs {
                            for (i, l_it) in l_nbrs {
                                let rows_i = l_it.rows();
                                gemm(
                                    b_buf[*i].as_mut().sub(0, rows_i, 0, cols),
                                    true,
                                    l_it.as_ref(),
                                    b_r.rb(),
                                    -T::one(),
                                );
                            }
                        }
                    }
                }
            }
            for &(p, c0, c1, sr0, sr1, _, _) in &level.merges {
                let mut parent = Mat::zeros(sr0 + sr1, cols);
                if sr0 > 0 {
                    write_rows(&mut parent, 0, b_buf[c0].as_ref().sub(0, sr0, 0, cols));
                }
                if sr1 > 0 {
                    write_rows(&mut parent, sr0, b_buf[c1].as_ref().sub(0, sr1, 0, cols));
                }
                b_buf[p] = parent;
            }
        }

        let mut x_root = b_buf[0].clone();
        self.root_lu.solve(x_root.as_mut());
        let mut x_buf: Vec<Mat<T>> = (0..nc).map(|_| Mat::zeros(0, 0)).collect();
        x_buf[0] = x_root;

        for level in self.levels.iter().rev() {
            for &(p, c0, c1, sr0, sr1, sc0, sc1) in &level.merges {
                x_buf[c0] = unpack_child(
                    x_buf[p].as_ref(),
                    0,
                    sc0,
                    &b_buf[c0],
                    sr0,
                    self.cluster_cols[c0] - sc0,
                );
                x_buf[c1] = unpack_child(
                    x_buf[p].as_ref(),
                    sc0,
                    sc1,
                    &b_buf[c1],
                    sr1,
                    self.cluster_cols[c1] - sc1,
                );
            }
            for wave in level.waves.iter().rev() {
                for step in wave {
                    let t = step.cluster;
                    let s_col = step.s_col;
                    let mut x_r =
                        load_redundant(&x_buf[t], s_col, step.pivot.n(), cols, &mut r_scratch);
                    if s_col > 0 {
                        gemm(
                            x_r.rb_mut(),
                            true,
                            step.u_self.as_ref(),
                            x_buf[t].as_ref().sub(0, s_col, 0, cols),
                            -T::one(),
                        );
                    }
                    for (j, u_tj) in &step.u_nbrs {
                        let cols_j = u_tj.cols();
                        gemm(
                            x_r.rb_mut(),
                            true,
                            u_tj.as_ref(),
                            x_buf[*j].as_ref().sub(0, cols_j, 0, cols),
                            -T::one(),
                        );
                    }
                    write_rows(&mut x_buf[t], s_col, x_r.rb());
                }
            }
            let col_qs = level.col_q.as_ref().unwrap_or(&level.row_q);
            for (idx, &c) in level.clusters.iter().enumerate() {
                if let Some(sub_qs) = &level.col_sub_q {
                    if let Some((off, sub_q)) = &sub_qs[idx] {
                        apply_sub_rev_conj_q(*off, sub_q, &mut x_buf[c]);
                    }
                }
                col_qs[idx].apply_conj_q(&mut x_buf[c]);
            }
        }

        for &(c, start, len) in &self.leaves {
            let block = &x_buf[c];
            for col in 0..cols {
                let src = block.col(col);
                let dst = &mut y[col * n..(col + 1) * n];
                for (r, &val) in src.iter().take(len).enumerate() {
                    dst[self.order[start + r]] = val;
                }
            }
        }
    }
}

impl<T: Scalar> Preconditioner<T> for H2Ulv<T> {
    fn apply(&self, r: &[T], z: &mut [T]) -> Result<(), RslabError> {
        let n = self.order.len();
        if r.len() != n {
            return Err(RslabError::DimensionMismatch {
                expected: n,
                got: r.len(),
            });
        }
        if z.len() != n {
            return Err(RslabError::DimensionMismatch {
                expected: n,
                got: z.len(),
            });
        }
        self.apply_columns(r, z, 1);
        Ok(())
    }

    fn apply_block(&self, r: &[T], z: &mut [T], s: usize, n: usize) -> Result<(), RslabError> {
        if n != self.order.len() {
            return Err(RslabError::DimensionMismatch {
                expected: self.order.len(),
                got: n,
            });
        }
        if s == 0 {
            return Ok(());
        }
        if r.len() != n * s {
            return Err(RslabError::DimensionMismatch {
                expected: n * s,
                got: r.len(),
            });
        }
        if z.len() != n * s {
            return Err(RslabError::DimensionMismatch {
                expected: n * s,
                got: z.len(),
            });
        }
        let group = SWEEP_GROUP_COLS;
        if s <= group {
            self.apply_columns(r, z, s);
            return Ok(());
        }
        let work = Work::of((self.stored() * s) as f64, APPLY_RATE.of::<T>());
        let chunk_elems = n * group;
        chunks_mut(z, chunk_elems, work, |first_chunk, dst_slice| {
            let mut col = first_chunk * group;
            for dst in dst_slice.chunks_mut(chunk_elems) {
                let width = dst.len() / n;
                let src = &r[col * n..(col + width) * n];
                self.apply_columns(src, dst, width);
                col += width;
            }
        });
        Ok(())
    }
}

fn load_redundant<'a, T: Scalar>(
    src: &Mat<T>,
    row_start: usize,
    d: usize,
    cols: usize,
    scratch: &'a mut [T],
) -> MatMut<'a, T> {
    let mut dst = MatMut::from_col_major(&mut scratch[..d * cols], d, cols);
    for j in 0..cols {
        for i in 0..d {
            dst.set(i, j, src[(row_start + i, j)]);
        }
    }
    dst
}

fn write_rows<T: Scalar>(dst: &mut Mat<T>, row_start: usize, src: MatRef<'_, T>) {
    for j in 0..src.cols() {
        let dst_col = dst.col_mut(j);
        for i in 0..src.rows() {
            dst_col[row_start + i] = src.get(i, j);
        }
    }
}

fn copy_sub<T: Scalar>(
    src: MatRef<'_, T>,
    r0: usize,
    rows: usize,
    c0: usize,
    cols: usize,
) -> Mat<T> {
    Mat::from_fn(rows, cols, |i, j| src.get(r0 + i, c0 + j))
}

fn transpose_mat<T: Scalar>(src: MatRef<'_, T>) -> Mat<T> {
    Mat::from_fn(src.cols(), src.rows(), |i, j| src.get(j, i))
}

fn apply_right_conj_q<T: Scalar>(mat: &mut Mat<T>, q: &Reflectors<T>) {
    if q.stored() == 0 || mat.rows() == 0 || mat.cols() == 0 {
        return;
    }
    let mut t = transpose_mat(mat.as_ref());
    q.apply_qh(&mut t);
    *mat = transpose_mat(t.as_ref());
}

fn unpack_child<T: Scalar>(
    parent: MatRef<'_, T>,
    parent_off: usize,
    sc: usize,
    b_child: &Mat<T>,
    sr: usize,
    d: usize,
) -> Mat<T> {
    let cols = parent.cols();
    let mut out = Mat::zeros(sc + d, cols);
    if sc > 0 {
        write_rows(&mut out, 0, parent.sub(parent_off, sc, 0, cols));
    }
    if d > 0 {
        write_rows(&mut out, sc, b_child.as_ref().sub(sr, d, 0, cols));
    }
    out
}

fn apply_sub_rev<T: Scalar>(offset: usize, q: &Reflectors<T>, mat: &mut Mat<T>, forward: bool) {
    let rows = mat.rows();
    let cols = mat.cols();
    if offset >= rows || cols == 0 || q.stored() == 0 {
        return;
    }
    let len = rows - offset;
    let mut sub = Mat::from_fn(len, cols, |i, j| mat[(rows - 1 - i, j)]);
    if forward {
        q.apply_qh(&mut sub);
    } else {
        q.apply_conj_q(&mut sub);
    }
    for j in 0..cols {
        let col = mat.col_mut(j);
        for i in 0..len {
            col[rows - 1 - i] = sub[(i, j)];
        }
    }
}

fn apply_sub_rev_qh<T: Scalar>(offset: usize, q: &Reflectors<T>, mat: &mut Mat<T>) {
    apply_sub_rev(offset, q, mat, true);
}

fn apply_sub_rev_conj_q<T: Scalar>(offset: usize, q: &Reflectors<T>, mat: &mut Mat<T>) {
    apply_sub_rev(offset, q, mat, false);
}

fn apply_right_sub_rev_conj_q<T: Scalar>(offset: usize, q: &Reflectors<T>, mat: &mut Mat<T>) {
    if offset >= mat.cols() || mat.rows() == 0 || q.stored() == 0 {
        return;
    }
    let mut t = transpose_mat(mat.as_ref());
    apply_sub_rev_qh(offset, q, &mut t);
    *mat = transpose_mat(t.as_ref());
}

fn add_sub_into<T: Scalar>(
    dst: &mut Mat<T>,
    r0: usize,
    c0: usize,
    src: MatRef<'_, T>,
    transposed: bool,
) {
    if transposed {
        for j in 0..src.rows() {
            let col = dst.col_mut(c0 + j);
            for i in 0..src.cols() {
                col[r0 + i] = col[r0 + i] + src.get(j, i);
            }
        }
    } else {
        for j in 0..src.cols() {
            let col = dst.col_mut(c0 + j);
            for i in 0..src.rows() {
                col[r0 + i] = col[r0 + i] + src.get(i, j);
            }
        }
    }
}

fn add_into_active<T: Scalar>(
    map: &mut BlockMap<T>,
    (pr, pc): (usize, usize),
    (ro, co): (usize, usize),
    dims: (&[usize], &[usize]),
    src: MatRef<'_, T>,
    symmetric: bool,
    mirror_diag_off: bool,
) {
    if src.rows() == 0 || src.cols() == 0 {
        return;
    }
    if symmetric && pr > pc {
        let entry = map
            .entry((pc, pr))
            .or_insert_with(|| Mat::zeros(dims.0[pc], dims.1[pr]));
        add_sub_into(entry, co, ro, src, true);
        return;
    }
    let entry = map
        .entry((pr, pc))
        .or_insert_with(|| Mat::zeros(dims.0[pr], dims.1[pc]));
    add_sub_into(entry, ro, co, src, false);
    if symmetric && pr == pc && mirror_diag_off {
        add_sub_into(entry, co, ro, src, true);
    }
}

fn held_to_dense<T: Scalar>(held: &Held<T>) -> Mat<T> {
    match held {
        Held::Full(Leaf::Dense(m)) => m.clone(),
        Held::Low(Leaf::Dense(m)) => Mat::from_fn(m.rows(), m.cols(), |i, j| T::promote(m[(i, j)])),
        Held::Full(Leaf::LowRank(lr)) => {
            let (u, v) = lr.factors();
            let mut out = Mat::zeros(lr.rows(), lr.cols());
            if lr.rank() > 0 {
                gemm(out.as_mut(), false, u, v.t(), T::one());
            }
            out
        }
        Held::Low(Leaf::LowRank(lr)) => {
            let (u, v) = lr.factors();
            let uw = Mat::from_fn(u.rows(), u.cols(), |i, j| T::promote(u.get(i, j)));
            let vw = Mat::from_fn(v.rows(), v.cols(), |i, j| T::promote(v.get(i, j)));
            let mut out = Mat::zeros(lr.rows(), lr.cols());
            if lr.rank() > 0 {
                gemm(out.as_mut(), false, uw.as_ref(), vw.as_ref().t(), T::one());
            }
            out
        }
    }
}

fn held_into_dense<T: Scalar>(held: Held<T>) -> Mat<T> {
    match held {
        Held::Full(Leaf::Dense(m)) => m,
        other => held_to_dense(&other),
    }
}

enum FarSource<'a, T: Scalar> {
    Borrowed(&'a [FarBlock<T>]),
    Owned(Vec<Option<FarBlock<T>>>),
}

impl<T: Scalar> FarSource<'_, T> {
    fn len(&self) -> usize {
        match self {
            FarSource::Borrowed(slice) => slice.len(),
            FarSource::Owned(vec) => vec.len(),
        }
    }

    fn coords(&self, idx: usize) -> (usize, usize) {
        match self {
            FarSource::Borrowed(slice) => (slice[idx].row, slice[idx].col),
            FarSource::Owned(vec) => vec[idx].as_ref().map_or((0, 0), |b| (b.row, b.col)),
        }
    }

    fn take_dense(&mut self, idx: usize) -> Mat<T> {
        match self {
            FarSource::Borrowed(slice) => held_to_dense(&slice[idx].coupling),
            FarSource::Owned(vec) => match vec[idx].take() {
                Some(block) => held_into_dense(block.coupling),
                None => Mat::zeros(0, 0),
            },
        }
    }
}

fn collect_block_leaves(
    tree: &ClusterTree,
    span_to_cluster: &HashMap<(usize, usize), usize>,
    place: Place,
    shape: (usize, usize),
    r_leaves: &mut Vec<(usize, usize, usize)>,
    c_leaves: &mut Vec<(usize, usize, usize)>,
) -> (usize, usize) {
    let r_cl = span_to_cluster[&(place.row, shape.0)];
    let c_cl = span_to_cluster[&(place.col, shape.1)];
    r_leaves.clear();
    c_leaves.clear();
    collect_descendant_leaves(tree, r_cl, place.row, r_leaves);
    collect_descendant_leaves(tree, c_cl, place.col, c_leaves);
    (r_cl, c_cl)
}

fn build_initial_active<T: Scalar>(
    tree: &ClusterTree,
    symmetric: bool,
    near: impl Iterator<Item = (Place, Mat<T>)>,
) -> BlockMap<T> {
    let mut active: BlockMap<T> = BTreeMap::new();
    if tree.n() == 0 {
        return active;
    }
    let clusters = tree.clusters();
    let nc = clusters.len();
    let span_to_cluster = cluster_map(tree);
    let mut cur_rows = vec![0usize; nc];
    let mut cur_cols = vec![0usize; nc];
    for (c, cl) in clusters.iter().enumerate() {
        if cl.children.is_none() {
            cur_rows[c] = cl.len;
            cur_cols[c] = cl.len;
        }
    }
    let mut r_leaves = Vec::new();
    let mut c_leaves = Vec::new();
    for (place, dense) in near {
        let (r_cl, c_cl) = collect_block_leaves(
            tree,
            &span_to_cluster,
            place,
            (dense.rows(), dense.cols()),
            &mut r_leaves,
            &mut c_leaves,
        );
        if r_leaves.len() == 1 && c_leaves.len() == 1 {
            let (rl, _, _) = r_leaves[0];
            let (cl, _, _) = c_leaves[0];
            if !(symmetric && rl > cl) && !active.contains_key(&(rl, cl)) {
                active.insert((rl, cl), dense);
                continue;
            }
        }
        let same_diag = symmetric && r_cl == c_cl;
        for &(rl, r_off, r_len) in &r_leaves {
            for &(cl, c_off, c_len) in &c_leaves {
                if same_diag && rl > cl {
                    continue;
                }
                let sub = dense.as_ref().sub(r_off, r_len, c_off, c_len);
                add_into_active(
                    &mut active,
                    (rl, cl),
                    (0, 0),
                    (&cur_rows, &cur_cols),
                    sub,
                    symmetric,
                    false,
                );
            }
        }
    }
    active
}

fn collect_descendant_leaves(
    tree: &ClusterTree,
    cluster: usize,
    origin: usize,
    out: &mut Vec<(usize, usize, usize)>,
) {
    let info = tree.clusters()[cluster];
    match info.children {
        None => out.push((cluster, info.start - origin, info.len)),
        Some((c0, c1)) => {
            collect_descendant_leaves(tree, c0, origin, out);
            collect_descendant_leaves(tree, c1, origin, out);
        }
    }
}

fn pad_basis_rows<T: Scalar>(mat: &mut Mat<T>, new_rows: usize) {
    if mat.rows() >= new_rows {
        return;
    }
    let cols = mat.cols();
    let mut padded = Mat::zeros(new_rows, cols);
    if mat.rows() > 0 && cols > 0 {
        write_rows(&mut padded, 0, mat.as_ref());
    }
    *mat = padded;
}

struct SubAlign<T> {
    s_row: usize,
    s_col: usize,
    row_sub: Option<(usize, Reflectors<T>)>,
    col_sub: Option<(usize, Reflectors<T>)>,
}

fn align_unsymmetric_redundant<T: Scalar>(
    diag: &Mat<T>,
    k_r: usize,
    k_c: usize,
    floor: f64,
) -> Result<SubAlign<T>, RslabError> {
    let (m, n) = (diag.rows(), diag.cols());
    let r_m = m.saturating_sub(k_r);
    let r_n = n.saturating_sub(k_c);
    if r_m == 0 || r_n == 0 {
        return Ok(SubAlign {
            s_row: m,
            s_col: n,
            row_sub: None,
            col_sub: None,
        });
    }
    let m_red = copy_sub(diag.as_ref(), k_r, r_m, k_c, r_n);
    let svd = dense_svd(m_red.as_ref())?;
    let r = svd.s.len();

    let mut g_col = vec![0.0_f64; r];
    if k_r > 0 && r > 0 {
        let mut prod = Mat::zeros(k_r, r);
        gemm(
            prod.as_mut(),
            false,
            diag.as_ref().sub(0, k_r, k_c, r_n),
            svd.v.as_ref(),
            T::one(),
        );
        for (j, slot) in g_col.iter_mut().enumerate() {
            *slot = norm(prod.col(j));
        }
    }

    let mut g_row = vec![0.0_f64; r];
    if k_c > 0 && r > 0 {
        let mut prod = Mat::zeros(r, k_c);
        gemm_conj(
            prod.as_mut(),
            false,
            svd.u.as_ref().t(),
            diag.as_ref().sub(k_r, r_m, 0, k_c),
            T::one(),
        );
        for (i, slot) in g_row.iter_mut().enumerate() {
            let mut sum_sq = 0.0_f64;
            for j in 0..k_c {
                sum_sq += prod[(i, j)].magnitude_sq();
            }
            *slot = sum_sq.sqrt();
        }
    }

    let keep: Vec<usize> = (0..r)
        .filter(|&j| {
            let s = svd.s[j];
            let g = g_col[j].max(g_row[j]);
            s > 0.0 && s > floor && s >= LU_PIVOT_THRESHOLD * g
        })
        .collect();
    let d_good = keep.len();
    let s_row = m - d_good;
    let s_col = n - d_good;
    if d_good == 0 || (d_good == r_m && d_good == r_n) {
        return Ok(SubAlign {
            s_row,
            s_col,
            row_sub: None,
            col_sub: None,
        });
    }
    let row_sub = if r_m > d_good {
        let rev_u = Mat::from_fn(r_m, d_good, |i, j| svd.u[(r_m - 1 - i, keep[j])]);
        Some((k_r, Qr::of(rev_u).into_reflectors()))
    } else {
        None
    };
    let col_sub = if r_n > d_good {
        let rev_vc = Mat::from_fn(r_n, d_good, |i, j| svd.v[(r_n - 1 - i, keep[j])].conj());
        Some((k_c, Qr::of(rev_vc).into_reflectors()))
    } else {
        None
    };
    Ok(SubAlign {
        s_row,
        s_col,
        row_sub,
        col_sub,
    })
}

fn build_cluster_basis_matrix<T: Scalar>(
    basis: &ClusterBasis<T>,
    cluster: usize,
    r_prev: &[Mat<T>],
    cur_dim: usize,
) -> Mat<T> {
    match basis.node(cluster) {
        BasisNode::Leaf(v) => v.clone(),
        BasisNode::Transfer {
            matrix,
            left_rank,
            right_rank,
        } => {
            let k_p = matrix.cols();
            if k_p == 0 {
                return Mat::zeros(cur_dim, 0);
            }
            let Some((c0, c1)) = basis.tree().clusters()[cluster].children else {
                return Mat::zeros(cur_dim, k_p);
            };
            let (e0, e1) = matrix.as_ref().split_rows(*left_rank);
            let s0 = r_prev[c0].rows();
            let s1 = r_prev[c1].rows();
            let mut out = Mat::zeros(s0 + s1, k_p);
            if *left_rank > 0 && s0 > 0 {
                gemm(
                    out.as_mut().sub(0, s0, 0, k_p),
                    false,
                    r_prev[c0].as_ref(),
                    e0,
                    T::one(),
                );
            }
            if *right_rank > 0 && s1 > 0 {
                gemm(
                    out.as_mut().sub(s0, s1, 0, k_p),
                    false,
                    r_prev[c1].as_ref(),
                    e1,
                    T::one(),
                );
            }
            out
        }
    }
}

fn rotate_cluster_basis<T: Scalar>(
    b_mat: Mat<T>,
    s_keep: usize,
    eliminate: bool,
) -> (Reflectors<T>, Mat<T>) {
    let m = b_mat.rows();
    let k = b_mat.cols();
    if !eliminate {
        return (Reflectors::identity(m), b_mat);
    }
    if k == 0 {
        return (Reflectors::identity(m), Mat::zeros(s_keep, 0));
    }
    let qr = Qr::of(b_mat);
    let r_small = qr.r();
    let mut r_full = Mat::zeros(s_keep, k);
    write_rows(&mut r_full, 0, r_small.as_ref());
    (qr.into_reflectors(), r_full)
}

fn redundant_remainder_norm<T: Scalar>(f: &Mat<T>, s_r: usize, s_c: usize) -> f64 {
    let (rows, cols) = (f.rows(), f.cols());
    if s_r >= rows && s_c >= cols {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    for j in 0..cols {
        let col = f.col(j);
        let r_start = if j < s_c { s_r } else { 0 };
        for val in &col[r_start..rows] {
            sum_sq += val.magnitude_sq();
        }
    }
    sum_sq.sqrt()
}

fn build_adjacency(
    nc: usize,
    pairs: impl Iterator<Item = (usize, usize)>,
    symmetric: bool,
) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let mut row_nbrs: Vec<Vec<usize>> = (0..nc).map(|_| Vec::new()).collect();
    let mut col_nbrs: Vec<Vec<usize>> = (0..nc).map(|_| Vec::new()).collect();
    for (r, c) in pairs {
        if r == c {
            continue;
        }
        row_nbrs[r].push(c);
        col_nbrs[c].push(r);
        if symmetric {
            row_nbrs[c].push(r);
            col_nbrs[r].push(c);
        }
    }
    for list in row_nbrs.iter_mut().chain(col_nbrs.iter_mut()) {
        list.sort_unstable();
        list.dedup();
    }
    (row_nbrs, col_nbrs)
}

fn next_independent_wave(
    remaining: &[usize],
    row_nbrs: &[Vec<usize>],
    col_nbrs: &[Vec<usize>],
    nc: usize,
) -> Vec<usize> {
    let mut ordered: Vec<usize> = remaining.to_vec();
    ordered.sort_unstable_by_key(|&t| (row_nbrs[t].len() + col_nbrs[t].len(), t));
    let mut claimed = vec![false; nc];
    let mut wave = Vec::new();
    for t in ordered {
        let conflict = claimed[t]
            || row_nbrs[t].iter().any(|&j| claimed[j])
            || col_nbrs[t].iter().any(|&i| claimed[i]);
        if !conflict {
            wave.push(t);
            claimed[t] = true;
            for &j in &row_nbrs[t] {
                claimed[j] = true;
            }
            for &i in &col_nbrs[t] {
                claimed[i] = true;
            }
        }
    }
    wave
}

fn take_next_wave(
    nc: usize,
    edges: impl Iterator<Item = (usize, usize)>,
    symmetric: bool,
    remaining: &mut Vec<usize>,
) -> (Vec<usize>, Vec<Vec<usize>>, Vec<Vec<usize>>) {
    let (row_nbrs, col_nbrs) = build_adjacency(nc, edges, symmetric);
    let wave_ids = next_independent_wave(remaining, &row_nbrs, &col_nbrs, nc);
    let mut in_wave = vec![false; nc];
    for &t in &wave_ids {
        in_wave[t] = true;
    }
    remaining.retain(|&c| !in_wave[c]);
    (wave_ids, row_nbrs, col_nbrs)
}

struct WaveInput<T> {
    cluster: usize,
    s_row: usize,
    s_col: usize,
    d: usize,
    pivot: Lu<T>,
    diag_block: Mat<T>,
    row_blocks: Vec<(usize, Mat<T>)>,
    col_blocks: Vec<(usize, Mat<T>)>,
    existing_pairs: Vec<(usize, usize, Mat<T>)>,
    diag_scales: HashMap<usize, f64>,
    target_keep: HashMap<usize, (usize, usize)>,
}

struct WaveOutput<T> {
    step: ElimStep<T>,
    updated_blocks: Vec<(usize, usize, Mat<T>)>,
    deferred_ss: Vec<(usize, usize, Mat<T>)>,
}

fn find_far_ancestor(
    info: &TreeInfo,
    far_index: &FarIndex,
    symmetric: bool,
    mut a: usize,
    mut b: usize,
) -> Option<(usize, usize)> {
    loop {
        let lookup = if symmetric && a > b { (b, a) } else { (a, b) };
        if far_index.contains_key(&lookup) {
            return Some(lookup);
        }
        if a == 0 && b == 0 {
            return None;
        }
        if info.depth[a] >= info.depth[b] && a != 0 {
            a = info.parent[a];
        } else if b != 0 {
            b = info.parent[b];
        }
    }
}

fn index_far_blocks(
    info: &TreeInfo,
    symmetric: bool,
    len: usize,
    coords: impl Fn(usize) -> (usize, usize),
) -> (FarByLevel, FarIndex) {
    let mut far_by_level: FarByLevel = (0..=info.max_depth).map(|_| Vec::new()).collect();
    let mut far_index: FarIndex = HashMap::with_capacity(len);
    for idx in 0..len {
        let (row, col) = coords(idx);
        let (r, c, flipped) = if symmetric && row > col {
            (col, row, true)
        } else {
            (row, col, false)
        };
        let lvl = info.depth[r].max(info.depth[c]);
        far_by_level[lvl].push((r, c));
        far_index.insert((r, c), (idx, flipped));
    }
    (far_by_level, far_index)
}

struct RowSchurBucket<T> {
    row: usize,
    l_it: Mat<T>,
    existing: Vec<(usize, Mat<T>)>,
    new_dense: Vec<(usize, Mat<T>)>,
    deferred: Vec<(usize, Mat<T>)>,
}

fn update_row_schur<T: Scalar>(
    bucket: &mut RowSchurBucket<T>,
    u_list: &[(usize, &Mat<T>)],
    diag_scales: &HashMap<usize, f64>,
    target_keep: &HashMap<usize, (usize, usize)>,
    (info, far_index): (&TreeInfo, &FarIndex),
    symmetric: bool,
    tol: f64,
) {
    let i = bucket.row;
    if bucket.l_it.rows() == 0 {
        return;
    }
    let scale_i = diag_scales.get(&i).copied().unwrap_or(0.0);
    let s_r_i = target_keep
        .get(&i)
        .map_or(bucket.l_it.rows(), |&(sr, _)| sr);
    for &(j, u_tj) in u_list {
        if u_tj.cols() == 0 || (symmetric && i > j) {
            continue;
        }
        if let Ok(pos) = bucket.existing.binary_search_by_key(&j, |&(c, _)| c) {
            gemm(
                bucket.existing[pos].1.as_mut(),
                true,
                bucket.l_it.as_ref(),
                u_tj.as_ref(),
                -T::one(),
            );
        } else if tol > 0.0 && find_far_ancestor(info, far_index, symmetric, i, j).is_some() {
            let sr = s_r_i.min(bucket.l_it.rows());
            let sc = target_keep
                .get(&j)
                .map_or(u_tj.cols(), |&(_, sc)| sc)
                .min(u_tj.cols());
            if sr > 0 && sc > 0 {
                let mut fill_ss = Mat::zeros(sr, sc);
                gemm(
                    fill_ss.as_mut(),
                    false,
                    bucket.l_it.as_ref().sub(0, sr, 0, bucket.l_it.cols()),
                    u_tj.as_ref().sub(0, u_tj.rows(), 0, sc),
                    -T::one(),
                );
                bucket.deferred.push((j, fill_ss));
            }
        } else {
            let mut fill = Mat::zeros(bucket.l_it.rows(), u_tj.cols());
            gemm(
                fill.as_mut(),
                false,
                bucket.l_it.as_ref(),
                u_tj.as_ref(),
                -T::one(),
            );
            let s_c_j = target_keep.get(&j).map_or(fill.cols(), |&(_, sc)| sc);
            let keep_dense = if tol == 0.0 {
                true
            } else {
                let red_norm = redundant_remainder_norm(&fill, s_r_i, s_c_j);
                let scale = (scale_i * diag_scales.get(&j).copied().unwrap_or(0.0)).sqrt();
                red_norm > 0.0 && red_norm > tol * scale
            };
            if keep_dense {
                bucket.new_dense.push((j, fill));
            } else {
                let sr = s_r_i.min(fill.rows());
                let sc = s_c_j.min(fill.cols());
                if sr > 0 && sc > 0 {
                    bucket
                        .deferred
                        .push((j, copy_sub(fill.as_ref(), 0, sr, 0, sc)));
                }
            }
        }
    }
}

fn eliminate_one_cluster<T: Scalar>(
    input: WaveInput<T>,
    (info, far_index): (&TreeInfo, &FarIndex),
    (symmetric, parallel_rows): (bool, bool),
    tol: f64,
) -> WaveOutput<T> {
    let t = input.cluster;
    let (s_row, s_col, d) = (input.s_row, input.s_col, input.d);
    let pivot = input.pivot;

    let mut total_u_cols = s_col;
    for (_, b) in &input.row_blocks {
        total_u_cols += b.cols();
    }
    let mut rhs_all = Mat::zeros(d, total_u_cols);
    let mut offset = 0usize;
    if s_col > 0 {
        let a_rs = copy_sub(input.diag_block.as_ref(), s_row, d, 0, s_col);
        for c in 0..s_col {
            rhs_all.col_mut(offset + c).copy_from_slice(a_rs.col(c));
        }
        offset += s_col;
    }
    for (_, b) in &input.row_blocks {
        for c in 0..b.cols() {
            rhs_all.col_mut(offset + c).copy_from_slice(b.col(c));
        }
        offset += b.cols();
    }

    let mut l_list: Vec<(usize, Mat<T>)> = Vec::with_capacity(1 + input.col_blocks.len());
    if s_row > 0 {
        let l_tt = if symmetric {
            transpose_mat(rhs_all.as_ref().sub(0, d, 0, s_col))
        } else {
            copy_sub(input.diag_block.as_ref(), 0, s_row, s_col, d)
        };
        l_list.push((t, l_tt));
    }
    if symmetric {
        let mut off = s_col;
        for (j, b) in &input.row_blocks {
            let l_jt = transpose_mat(rhs_all.as_ref().sub(0, d, off, b.cols()));
            l_list.push((*j, l_jt));
            off += b.cols();
        }
    } else {
        l_list.extend(input.col_blocks);
    }

    pivot.solve(rhs_all.as_mut());
    let u_self = copy_sub(rhs_all.as_ref(), 0, d, 0, s_col);
    let mut u_nbrs: Vec<(usize, Mat<T>)> = Vec::with_capacity(input.row_blocks.len());
    let mut off = s_col;
    for (j, b) in &input.row_blocks {
        let w = b.cols();
        u_nbrs.push((*j, copy_sub(rhs_all.as_ref(), 0, d, off, w)));
        off += w;
    }

    let diag_ss = copy_sub(input.diag_block.as_ref(), 0, s_row, 0, s_col);
    let mut row_to_bucket: HashMap<usize, usize> = HashMap::with_capacity(l_list.len());
    let mut buckets: Vec<RowSchurBucket<T>> = Vec::with_capacity(l_list.len());
    for (row, l_it) in l_list {
        row_to_bucket.insert(row, buckets.len());
        buckets.push(RowSchurBucket {
            row,
            l_it,
            existing: Vec::new(),
            new_dense: Vec::new(),
            deferred: Vec::new(),
        });
    }
    let mut updated_blocks: Vec<(usize, usize, Mat<T>)> = Vec::new();
    for (r, c, m) in input.existing_pairs {
        if let Some(&b_idx) = row_to_bucket.get(&r) {
            buckets[b_idx].existing.push((c, m));
        } else {
            updated_blocks.push((r, c, m));
        }
    }
    if let Some(&b_idx) = row_to_bucket.get(&t) {
        buckets[b_idx].existing.push((t, diag_ss));
    } else {
        updated_blocks.push((t, t, diag_ss));
    }
    for bucket in &mut buckets {
        bucket.existing.sort_unstable_by_key(|&(c, _)| c);
    }

    let mut u_list: Vec<(usize, &Mat<T>)> = Vec::with_capacity(1 + u_nbrs.len());
    if s_col > 0 {
        u_list.push((t, &u_self));
    }
    for (j, u_tj) in &u_nbrs {
        u_list.push((*j, u_tj));
    }

    if parallel_rows && buckets.len() > 1 {
        let total_l_rows: usize = buckets.iter().map(|b| b.l_it.rows()).sum();
        let total_u_cols: usize = u_list.iter().map(|(_, u)| u.cols()).sum();
        let flops = (total_l_rows * total_u_cols * d.max(1)) as f64;
        let work = Work::of(flops, APPLY_RATE.of::<T>());
        let diag_scales = &input.diag_scales;
        let target_keep = &input.target_keep;
        chunks_mut(&mut buckets, 1, work, |_, part| {
            for bucket in part.iter_mut() {
                update_row_schur(
                    bucket,
                    &u_list,
                    diag_scales,
                    target_keep,
                    (info, far_index),
                    symmetric,
                    tol,
                );
            }
        });
    } else {
        for bucket in &mut buckets {
            update_row_schur(
                bucket,
                &u_list,
                &input.diag_scales,
                &input.target_keep,
                (info, far_index),
                symmetric,
                tol,
            );
        }
    }

    let mut l_self = None;
    let mut l_nbrs = (!symmetric).then(|| Vec::with_capacity(buckets.len()));
    let mut deferred_ss = Vec::new();
    for bucket in buckets {
        let r = bucket.row;
        for (c, m) in bucket.existing {
            updated_blocks.push((r, c, m));
        }
        for (c, m) in bucket.new_dense {
            updated_blocks.push((r, c, m));
        }
        for (c, m) in bucket.deferred {
            deferred_ss.push((r, c, m));
        }
        if !symmetric {
            if r == t {
                l_self = Some(bucket.l_it);
            } else if let Some(nbrs) = &mut l_nbrs {
                nbrs.push((r, bucket.l_it));
            }
        }
    }
    if !symmetric && l_self.is_none() {
        l_self = Some(Mat::zeros(0, d));
    }

    WaveOutput {
        step: ElimStep {
            cluster: t,
            s_row,
            s_col,
            pivot,
            u_self,
            u_nbrs,
            l_self,
            l_nbrs,
        },
        updated_blocks,
        deferred_ss,
    }
}

fn apply_basis_projection<T: Scalar>(
    basis_mat: MatRef<'_, T>,
    block: MatRef<'_, T>,
    from_left: bool,
) -> Mat<T> {
    let k = basis_mat.cols();
    if k == 0 || block.rows() == 0 || block.cols() == 0 {
        return if from_left {
            Mat::zeros(k, block.cols())
        } else {
            Mat::zeros(block.rows(), k)
        };
    }
    if from_left {
        let mut out = Mat::zeros(k, block.cols());
        gemm_conj(out.as_mut(), false, basis_mat.t(), block, T::one());
        out
    } else {
        let mut out = Mat::zeros(block.rows(), k);
        let conj_b = Mat::from_fn(basis_mat.rows(), k, |i, j| basis_mat.get(i, j).conj());
        gemm(out.as_mut(), false, block, conj_b.as_ref(), T::one());
        out
    }
}

fn project_to_basis<T: Scalar>(
    r_mat: &Mat<T>,
    basis: &ClusterBasis<T>,
    cluster: usize,
    rotated: bool,
    block: MatRef<'_, T>,
    from_left: bool,
) -> Mat<T> {
    let proj_mat = if rotated {
        r_mat.as_ref()
    } else if let BasisNode::Leaf(v) = basis.node(cluster) {
        v.as_ref()
    } else {
        return Mat::zeros(0, 0);
    };
    apply_basis_projection(proj_mat, block, from_left)
}

fn lift_one_step<T: Scalar>(
    basis: &ClusterBasis<T>,
    parent: usize,
    is_left: bool,
    cur: MatRef<'_, T>,
    from_left: bool,
) -> Mat<T> {
    let BasisNode::Transfer {
        matrix, left_rank, ..
    } = basis.node(parent)
    else {
        return Mat::zeros(0, 0);
    };
    let (e0, e1) = matrix.as_ref().split_rows(*left_rank);
    let e = if is_left { e0 } else { e1 };
    apply_basis_projection(e, cur, from_left)
}

fn for_each_active_par<T: Scalar>(
    active: &mut BlockMap<T>,
    work: Work,
    f: impl Fn(usize, usize, &mut Mat<T>) + Sync,
) {
    let mut refs: Vec<((usize, usize), &mut Mat<T>)> =
        active.iter_mut().map(|(&k, v)| (k, v)).collect();
    chunks_mut(&mut refs, 1, work, |_, part| {
        for ((r, c), mat) in part.iter_mut() {
            f(*r, *c, mat);
        }
    });
}

fn validate_lu_inputs<T: Scalar>(
    row_basis: &ClusterBasis<T>,
    col_basis: &ClusterBasis<T>,
    tol: f64,
    floor: f64,
) -> Result<(), RslabError> {
    if row_basis.tree() != col_basis.tree() {
        return Err(RslabError::InvalidInput(
            "H2Matrix::lu requires a square matrix on a single cluster tree".to_string(),
        ));
    }
    if !tol.is_finite() || tol < 0.0 {
        return Err(RslabError::InvalidInput(format!(
            "H2Matrix::lu tolerance must be finite and non-negative, got {tol}"
        )));
    }
    if !floor.is_finite() || floor < 0.0 {
        return Err(RslabError::InvalidInput(format!(
            "H2Matrix::lu pivot floor must be finite and non-negative, got {floor}"
        )));
    }
    Ok(())
}

fn factor_ulv<T: Scalar>(
    row_basis: &ClusterBasis<T>,
    col_basis: &ClusterBasis<T>,
    symmetric: bool,
    mut active: BlockMap<T>,
    mut far_source: FarSource<'_, T>,
    tol: f64,
    floor: f64,
) -> Result<H2Ulv<T>, RslabError> {
    let tree = row_basis.tree();
    let clusters = tree.clusters();
    let nc = clusters.len();
    let n = tree.n();
    let info = TreeInfo::of(tree);

    let leaves: Vec<(usize, usize, usize)> = clusters
        .iter()
        .enumerate()
        .filter_map(|(c, cl)| cl.children.is_none().then_some((c, cl.start, cl.len)))
        .collect();

    if n == 0 {
        let root_lu =
            Lu::factor(Mat::zeros(0, 0), floor).ok_or(RslabError::NumericallyRankDeficient)?;
        return Ok(H2Ulv {
            order: Vec::new(),
            symmetric,
            leaves,
            cluster_rows: vec![0; nc],
            cluster_cols: vec![0; nc],
            levels: Vec::new(),
            root_lu,
            raised: 0,
        });
    }

    let mut cur_rows = vec![0usize; nc];
    let mut cur_cols = vec![0usize; nc];
    for &(c, _, len) in &leaves {
        cur_rows[c] = len;
        cur_cols[c] = len;
    }

    let (far_by_level, far_index) = index_far_blocks(&info, symmetric, far_source.len(), |idx| {
        far_source.coords(idx)
    });
    let mut far_updates: HashMap<(usize, usize), Mat<T>> = HashMap::new();

    let mut r_row: Vec<Mat<T>> = (0..nc).map(|_| Mat::zeros(0, 0)).collect();
    let mut r_col: Vec<Mat<T>> = if symmetric {
        Vec::new()
    } else {
        (0..nc).map(|_| Mat::zeros(0, 0)).collect()
    };
    let mut s_row = vec![0usize; nc];
    let mut s_col = vec![0usize; nc];
    let mut cluster_rows = vec![0usize; nc];
    let mut cluster_cols = vec![0usize; nc];
    for &(c, _, len) in &leaves {
        cluster_rows[c] = len;
        cluster_cols[c] = len;
    }

    let mut level_factors: Vec<LevelFactor<T>> = Vec::with_capacity(info.max_depth);
    let mut total_raised = 0usize;

    for ell in (1..=info.max_depth).rev() {
        let elim = &info.levels[ell];
        let rot_results: Vec<ClusterRotation<T>> =
            map(elim.len(), Work::ns(f64::INFINITY), |idx| {
                let c = elim[idx];
                let m_c = cur_rows[c];
                let n_c = cur_cols[c];
                let k_r = row_basis.rank(c);
                let k_c = col_basis.rank(c);
                let d_c = m_c.saturating_sub(k_r).min(n_c.saturating_sub(k_c));
                let sr = m_c - d_c;
                let sc = n_c - d_c;
                let b_r = build_cluster_basis_matrix(row_basis, c, &r_row, m_c);
                let (row_q, row_r) = rotate_cluster_basis(b_r, sr, d_c > 0);
                let col_part = if symmetric {
                    None
                } else {
                    let b_c = build_cluster_basis_matrix(col_basis, c, &r_col, n_c);
                    Some(rotate_cluster_basis(b_c, sc, d_c > 0))
                };
                ClusterRotation {
                    row_q,
                    row_r,
                    col_part,
                    s_row: sr,
                    s_col: sc,
                    d: d_c,
                }
            });

        if ell < info.max_depth {
            for &child in &info.levels[ell + 1] {
                r_row[child] = Mat::zeros(0, 0);
                if !symmetric {
                    r_col[child] = Mat::zeros(0, 0);
                }
            }
        }

        let mut row_q_lvl: Vec<Reflectors<T>> = Vec::with_capacity(elim.len());
        let mut col_q_lvl: Option<Vec<Reflectors<T>>> =
            (!symmetric).then(|| Vec::with_capacity(elim.len()));
        let mut pos_in_level: HashMap<usize, usize> = HashMap::with_capacity(elim.len());
        let mut remaining: Vec<usize> = Vec::with_capacity(elim.len());
        for (idx, (&c, rot)) in elim.iter().zip(rot_results).enumerate() {
            pos_in_level.insert(c, idx);
            row_q_lvl.push(rot.row_q);
            r_row[c] = rot.row_r;
            if let (Some(col_qs), Some((qr_c, rm_c))) = (&mut col_q_lvl, rot.col_part) {
                col_qs.push(qr_c);
                r_col[c] = rm_c;
            }
            s_row[c] = rot.s_row;
            s_col[c] = rot.s_col;
            if rot.d > 0 {
                remaining.push(c);
            }
        }

        let col_q_ref = col_q_lvl.as_deref().unwrap_or(&row_q_lvl);
        let rot_flops: f64 = active.values().map(|m| (m.rows() * m.cols()) as f64).sum();
        let work = Work::of(rot_flops, APPLY_RATE.of::<T>());
        for_each_active_par(&mut active, work, |r, c, mat| {
            if let Some(&r_idx) = pos_in_level.get(&r) {
                row_q_lvl[r_idx].apply_qh(mat);
            }
            if let Some(&c_idx) = pos_in_level.get(&c) {
                apply_right_conj_q(mat, &col_q_ref[c_idx]);
            }
        });

        let mut row_sub_q_lvl: SubRotations<T> = vec![None; elim.len()];
        let mut col_sub_q_lvl: Option<SubRotations<T>> =
            (!symmetric).then(|| vec![None; elim.len()]);
        if !symmetric {
            let diag_refs: Vec<Option<&Mat<T>>> =
                elim.iter().map(|&c| active.get(&(c, c))).collect();
            let aligns: Vec<Result<SubAlign<T>, RslabError>> =
                map(elim.len(), Work::ns(f64::INFINITY), |idx| {
                    let c = elim[idx];
                    if cur_rows[c] <= s_row[c] {
                        return Ok(SubAlign {
                            s_row: cur_rows[c],
                            s_col: cur_cols[c],
                            row_sub: None,
                            col_sub: None,
                        });
                    }
                    let Some(diag) = diag_refs[idx] else {
                        return Ok(SubAlign {
                            s_row: cur_rows[c],
                            s_col: cur_cols[c],
                            row_sub: None,
                            col_sub: None,
                        });
                    };
                    align_unsymmetric_redundant(diag, row_basis.rank(c), col_basis.rank(c), floor)
                });
            let mut any_sub = false;
            remaining.clear();
            for (idx, (&c, res)) in elim.iter().zip(aligns).enumerate() {
                let align = res?;
                s_row[c] = align.s_row;
                s_col[c] = align.s_col;
                pad_basis_rows(&mut r_row[c], align.s_row);
                pad_basis_rows(&mut r_col[c], align.s_col);
                if align.row_sub.is_some() || align.col_sub.is_some() {
                    any_sub = true;
                }
                row_sub_q_lvl[idx] = align.row_sub;
                if let Some(cs) = &mut col_sub_q_lvl {
                    cs[idx] = align.col_sub;
                }
                if cur_rows[c] > align.s_row {
                    remaining.push(c);
                }
            }
            if any_sub {
                let col_sub_ref = col_sub_q_lvl.as_deref();
                for_each_active_par(&mut active, work, |r, c, mat| {
                    if let Some(&r_idx) = pos_in_level.get(&r) {
                        if let Some((off, sub_q)) = &row_sub_q_lvl[r_idx] {
                            apply_sub_rev_qh(*off, sub_q, mat);
                        }
                    }
                    if let (Some(&c_idx), Some(cs)) = (pos_in_level.get(&c), col_sub_ref) {
                        if let Some((off, sub_q)) = &cs[c_idx] {
                            apply_right_sub_rev_conj_q(*off, sub_q, mat);
                        }
                    }
                });
            }
        }

        let mut diag_scales: HashMap<usize, f64> = HashMap::new();
        for (&(r, c), mat) in &active {
            if r == c {
                diag_scales.insert(r, norm(mat.col_major()));
            }
        }

        let mut waves: Vec<Vec<ElimStep<T>>> = Vec::new();
        let mut deferred_map: BlockMap<T> = BTreeMap::new();

        let use_parallel_rows = threads() > 1;
        while !remaining.is_empty() {
            let (wave_ids, row_nbrs, col_nbrs) =
                take_next_wave(nc, active.keys().copied(), symmetric, &mut remaining);

            let mut wave_inputs: Vec<WaveInput<T>> = Vec::with_capacity(wave_ids.len());
            for &t in &wave_ids {
                let sr = s_row[t];
                let sc = s_col[t];
                let d = cur_rows[t] - sr;
                let a_rr = match active.get(&(t, t)) {
                    Some(diag) => copy_sub(diag.as_ref(), sr, d, sc, d),
                    None => Mat::zeros(d, d),
                };
                let pivot = match Lu::factor_raising(a_rr, floor) {
                    Some((lu, 0)) => lu,
                    _ => {
                        s_row[t] = cur_rows[t];
                        s_col[t] = cur_cols[t];
                        pad_basis_rows(&mut r_row[t], cur_rows[t]);
                        if !symmetric {
                            pad_basis_rows(&mut r_col[t], cur_cols[t]);
                        }
                        continue;
                    }
                };
                let diag_block = active
                    .remove(&(t, t))
                    .unwrap_or_else(|| Mat::zeros(cur_rows[t], cur_cols[t]));
                let r_nbrs = &row_nbrs[t];
                let c_nbrs = &col_nbrs[t];

                let mut row_blocks = Vec::with_capacity(r_nbrs.len());
                let mut col_blocks = Vec::with_capacity(if symmetric { 0 } else { c_nbrs.len() });
                let mut existing_pairs = Vec::new();
                let mut local_scales = HashMap::new();
                let mut target_keep = HashMap::new();
                local_scales.insert(t, diag_scales.get(&t).copied().unwrap_or(0.0));
                target_keep.insert(t, (sr, sc));
                for &nbr in r_nbrs.iter().chain(c_nbrs.iter()) {
                    local_scales.insert(nbr, diag_scales.get(&nbr).copied().unwrap_or(0.0));
                    let keep = if info.depth[nbr] == ell {
                        (s_row[nbr], s_col[nbr])
                    } else {
                        (cur_rows[nbr], cur_cols[nbr])
                    };
                    target_keep.insert(nbr, keep);
                }

                for &j in r_nbrs {
                    if symmetric && j < t {
                        if let Some(m) = active.remove(&(j, t)) {
                            let a_tr = transpose_mat(m.as_ref().sub(0, m.rows(), sc, d));
                            row_blocks.push((j, a_tr));
                            existing_pairs.push((j, t, copy_sub(m.as_ref(), 0, m.rows(), 0, sc)));
                        }
                    } else if let Some(m) = active.remove(&(t, j)) {
                        let a_tr = copy_sub(m.as_ref(), sr, d, 0, m.cols());
                        row_blocks.push((j, a_tr));
                        existing_pairs.push((t, j, copy_sub(m.as_ref(), 0, sr, 0, m.cols())));
                    }
                }

                if !symmetric {
                    for &i in c_nbrs {
                        if let Some(m) = active.remove(&(i, t)) {
                            let a_it = copy_sub(m.as_ref(), 0, m.rows(), sc, d);
                            col_blocks.push((i, a_it));
                            existing_pairs.push((i, t, copy_sub(m.as_ref(), 0, m.rows(), 0, sc)));
                        }
                    }
                }

                for &i in c_nbrs {
                    for &j in r_nbrs {
                        if symmetric && i > j {
                            continue;
                        }
                        if let Some(m) = active.remove(&(i, j)) {
                            existing_pairs.push((i, j, m));
                        }
                    }
                }

                wave_inputs.push(WaveInput {
                    cluster: t,
                    s_row: sr,
                    s_col: sc,
                    d,
                    pivot,
                    diag_block,
                    row_blocks,
                    col_blocks,
                    existing_pairs,
                    diag_scales: local_scales,
                    target_keep,
                });
            }

            let results: Vec<WaveOutput<T>> = if wave_inputs.len() <= 1 {
                wave_inputs
                    .into_iter()
                    .map(|inp| {
                        eliminate_one_cluster(
                            inp,
                            (&info, &far_index),
                            (symmetric, use_parallel_rows),
                            tol,
                        )
                    })
                    .collect()
            } else {
                let mut out_slots: Vec<WaveSlot<T>> = wave_inputs
                    .into_iter()
                    .map(|input| WaveSlot {
                        input: Some(input),
                        output: None,
                    })
                    .collect();
                chunks_mut(&mut out_slots, 1, Work::ns(f64::INFINITY), |_, part| {
                    for slot in part.iter_mut() {
                        if let Some(item) = slot.input.take() {
                            slot.output = Some(eliminate_one_cluster(
                                item,
                                (&info, &far_index),
                                (symmetric, false),
                                tol,
                            ));
                        }
                    }
                });
                out_slots.into_iter().filter_map(|s| s.output).collect()
            };

            let mut wave_steps = Vec::with_capacity(results.len());
            for out in results {
                let t = out.step.cluster;
                cur_rows[t] = s_row[t];
                cur_cols[t] = s_col[t];
                for (r, c, m) in out.updated_blocks {
                    active.insert((r, c), m);
                }
                for (i, j, mat) in out.deferred_ss {
                    let (key, transposed) = if symmetric && i > j {
                        ((j, i), true)
                    } else {
                        ((i, j), false)
                    };
                    match deferred_map.get_mut(&key) {
                        Some(existing) => add_sub_into(existing, 0, 0, mat.as_ref(), transposed),
                        None => {
                            let block = if transposed {
                                transpose_mat(mat.as_ref())
                            } else {
                                mat
                            };
                            deferred_map.insert(key, block);
                        }
                    }
                }
                wave_steps.push(out.step);
            }
            if !wave_steps.is_empty() {
                waves.push(wave_steps);
            }
        }

        let mut merges = Vec::new();
        for &p in &info.levels[ell - 1] {
            if let Some((c0, c1)) = clusters[p].children {
                let (sr0, sr1) = (s_row[c0], s_row[c1]);
                let (sc0, sc1) = (s_col[c0], s_col[c1]);
                cur_rows[p] = sr0 + sr1;
                cur_cols[p] = sc0 + sc1;
                cluster_rows[p] = cur_rows[p];
                cluster_cols[p] = cur_cols[p];
                merges.push((p, c0, c1, sr0, sr1, sc0, sc1));
            }
        }

        let up_pos = |c: usize| -> (usize, usize, usize) {
            if info.depth[c] == ell {
                let p = info.parent[c];
                let Some((c0, _)) = clusters[p].children else {
                    return (p, 0, 0);
                };
                if info.is_left[c] {
                    (p, 0, 0)
                } else {
                    (p, s_row[c0], s_col[c0])
                }
            } else {
                (c, 0, 0)
            }
        };

        let mut next_active: BlockMap<T> = BTreeMap::new();
        while let Some(((r, c), mat)) = active.pop_first() {
            let (pr, ro, _) = up_pos(r);
            let (pc, _, co) = up_pos(c);
            add_into_active(
                &mut next_active,
                (pr, pc),
                (ro, co),
                (&cur_rows, &cur_cols),
                mat.as_ref(),
                symmetric,
                r != c,
            );
        }

        for &(r, c) in &far_by_level[ell] {
            let Some(&(far_idx, flipped)) = far_index.get(&(r, c)) else {
                continue;
            };
            let mut s_mat = far_source.take_dense(far_idx);
            if flipped {
                s_mat = transpose_mat(s_mat.as_ref());
            }
            if let Some(delta) = far_updates.remove(&(r, c)) {
                add_sub_into(&mut s_mat, 0, 0, delta.as_ref(), false);
            }
            if s_mat.rows() == 0 || s_mat.cols() == 0 {
                continue;
            }
            let left_mat = if info.depth[r] == ell {
                r_row[r].as_ref()
            } else if let BasisNode::Leaf(v) = row_basis.node(r) {
                v.as_ref()
            } else {
                continue;
            };
            let right_mat = if info.depth[c] == ell {
                if symmetric {
                    r_row[c].as_ref()
                } else {
                    r_col[c].as_ref()
                }
            } else if let BasisNode::Leaf(v) = col_basis.node(c) {
                v.as_ref()
            } else {
                continue;
            };
            if left_mat.rows() == 0 || right_mat.rows() == 0 {
                continue;
            }
            let mut tmp = Mat::zeros(left_mat.rows(), s_mat.cols());
            gemm(tmp.as_mut(), false, left_mat, s_mat.as_ref(), T::one());
            let mut dense = Mat::zeros(left_mat.rows(), right_mat.rows());
            gemm(dense.as_mut(), false, tmp.as_ref(), right_mat.t(), T::one());
            let (pr, ro, _) = up_pos(r);
            let (pc, _, co) = up_pos(c);
            add_into_active(
                &mut next_active,
                (pr, pc),
                (ro, co),
                (&cur_rows, &cur_cols),
                dense.as_ref(),
                symmetric,
                r != c,
            );
        }

        while let Some(((i, j), f_ss)) = deferred_map.pop_first() {
            let (pr, ro, _) = up_pos(i);
            let (pc, _, co) = up_pos(j);
            let key = if symmetric && pr > pc {
                (pc, pr)
            } else {
                (pr, pc)
            };
            let has_far = !next_active.contains_key(&key)
                && find_far_ancestor(&info, &far_index, symmetric, pr, pc).is_some();
            if !has_far {
                add_into_active(
                    &mut next_active,
                    (pr, pc),
                    (ro, co),
                    (&cur_rows, &cur_cols),
                    f_ss.as_ref(),
                    symmetric,
                    i != j,
                );
            } else {
                let f_norm = norm(f_ss.col_major());
                let scale = (diag_scales.get(&i).copied().unwrap_or(0.0)
                    * diag_scales.get(&j).copied().unwrap_or(0.0))
                .sqrt();
                let r_rot = info.depth[i] == ell;
                let c_rot = info.depth[j] == ell;
                let mut cur = project_to_basis(&r_row[i], row_basis, i, r_rot, f_ss.as_ref(), true);
                let col_r = if symmetric { &r_row[j] } else { &r_col[j] };
                cur = project_to_basis(col_r, col_basis, j, c_rot, cur.as_ref(), false);
                let mut a = i;
                let mut b = j;
                let mut projected = false;
                loop {
                    if info.depth[a].max(info.depth[b]) < ell {
                        let lookup = if symmetric && a > b { (b, a) } else { (a, b) };
                        if far_index.contains_key(&lookup) {
                            let proj_norm = norm(cur.col_major());
                            let proj_err =
                                (f_norm * f_norm - proj_norm * proj_norm).max(0.0).sqrt();
                            if proj_err <= tol * scale {
                                let to_add = if symmetric && a > b {
                                    transpose_mat(cur.as_ref())
                                } else {
                                    cur
                                };
                                let entry = far_updates
                                    .entry(lookup)
                                    .or_insert_with(|| Mat::zeros(to_add.rows(), to_add.cols()));
                                add_sub_into(entry, 0, 0, to_add.as_ref(), false);
                                projected = true;
                            }
                            break;
                        }
                    }
                    if a == 0 && b == 0 {
                        break;
                    }
                    if info.depth[a] >= info.depth[b] && a != 0 {
                        let pa = info.parent[a];
                        cur = lift_one_step(row_basis, pa, info.is_left[a], cur.as_ref(), true);
                        a = pa;
                    } else if b != 0 {
                        let pb = info.parent[b];
                        cur = lift_one_step(col_basis, pb, info.is_left[b], cur.as_ref(), false);
                        b = pb;
                    }
                }
                if !projected {
                    add_into_active(
                        &mut next_active,
                        (pr, pc),
                        (ro, co),
                        (&cur_rows, &cur_cols),
                        f_ss.as_ref(),
                        symmetric,
                        i != j,
                    );
                }
            }
        }

        active = next_active;
        level_factors.push(LevelFactor {
            clusters: elim.clone(),
            row_q: row_q_lvl,
            row_sub_q: row_sub_q_lvl,
            col_q: col_q_lvl,
            col_sub_q: col_sub_q_lvl,
            waves,
            merges,
        });
    }

    let m0 = if info.max_depth == 0 { n } else { cur_rows[0] };
    let n0 = if info.max_depth == 0 { n } else { cur_cols[0] };
    cluster_rows[0] = m0;
    cluster_cols[0] = n0;
    let mut root_mat = active.remove(&(0, 0)).unwrap_or_else(|| Mat::zeros(m0, n0));
    for &(r, c) in &far_by_level[0] {
        if let Some(&(far_idx, flipped)) = far_index.get(&(r, c)) {
            let mut s_mat = far_source.take_dense(far_idx);
            if flipped {
                s_mat = transpose_mat(s_mat.as_ref());
            }
            if let Some(delta) = far_updates.remove(&(r, c)) {
                add_sub_into(&mut s_mat, 0, 0, delta.as_ref(), false);
            }
            if let (BasisNode::Leaf(vr), BasisNode::Leaf(vc)) =
                (row_basis.node(0), col_basis.node(0))
            {
                let mut tmp = Mat::zeros(vr.rows(), s_mat.cols());
                gemm(tmp.as_mut(), false, vr.as_ref(), s_mat.as_ref(), T::one());
                gemm(
                    root_mat.as_mut(),
                    true,
                    tmp.as_ref(),
                    vc.as_ref().t(),
                    T::one(),
                );
            }
        }
    }
    let Some((root_lu, root_raised)) = Lu::factor_raising(root_mat, floor) else {
        return Err(RslabError::NumericallyRankDeficient);
    };
    total_raised += root_raised;

    Ok(H2Ulv {
        order: tree.order().to_vec(),
        symmetric,
        leaves,
        cluster_rows,
        cluster_cols,
        levels: level_factors,
        root_lu,
        raised: total_raised,
    })
}

impl<T: Scalar> H2Matrix<T> {
    /// Factors this square or symmetric [`H2Matrix`] directly using a native
    /// strong-admissibility H2-ULV factorization.
    ///
    /// When `tol == 0.0`, every Schur fill-in block is retained so the factor
    /// solves `A x = b` to rounding accuracy. When `tol > 0.0`, skeleton
    /// fill-in is kept while redundant non-near fill-in below `tol` times the
    /// local diagonal scale is dropped. Pivots below `floor` are raised to
    /// `floor` (pass `0.0` to reject zero pivots).
    ///
    /// Fails with [`RslabError::InvalidInput`] if `self` is rectangular or
    /// `tol` is negative or non-finite, and with
    /// [`RslabError::NumericallyRankDeficient`] if a pivot is singular.
    pub fn lu(&self, tol: f64, floor: f64) -> Result<H2Ulv<T>, RslabError> {
        let row_basis = self.row_basis();
        let col_basis = self.col_basis();
        validate_lu_inputs(row_basis, col_basis, tol, floor)?;
        let symmetric = self.is_symmetric() && !self.has_distinct_col_basis();
        let (near_places, near_leaves) = self.near_blocks();
        let active = build_initial_active(
            row_basis.tree(),
            symmetric,
            near_places
                .iter()
                .zip(near_leaves)
                .map(|(&place, held)| (place, held_to_dense(held))),
        );
        factor_ulv(
            row_basis,
            col_basis,
            symmetric,
            active,
            FarSource::Borrowed(self.far_blocks()),
            tol,
            floor,
        )
    }

    /// Estimates the heap memory needed to factor this [`H2Matrix`] with
    /// [`lu`](Self::lu) at truncation tolerance `tol` and apply the resulting
    /// [`H2Ulv`] to `nrhs` right-hand sides, using a symbolic dry run over the
    /// cluster tree and strong-admissibility block graph without performing
    /// numeric factorization.
    ///
    /// Fails with [`RslabError::InvalidInput`] if `self` is rectangular or
    /// `tol` is negative or non-finite.
    pub fn lu_memory_plan(&self, tol: f64, nrhs: usize) -> Result<MemoryPlan, RslabError> {
        let row_basis = self.row_basis();
        let col_basis = self.col_basis();
        validate_lu_inputs(row_basis, col_basis, tol, 0.0)?;
        let tree = row_basis.tree();
        let clusters = tree.clusters();
        let nc = clusters.len();
        let n = tree.n();
        let scalar_bytes = std::mem::size_of::<T>() as u64;
        let active_threads = threads().max(1);
        if n == 0 {
            return Ok(MemoryPlan {
                threads: active_threads,
                nrhs,
                analysis_bytes: self.bytes() as u64,
                analysis_growth_bytes: 0,
                factor_bytes: 0,
                factor_peak_bytes: BOOKKEEPING,
                solve_bytes: 0,
                kept_bytes: 0,
            });
        }

        let symmetric = self.is_symmetric() && !self.has_distinct_col_basis();
        let info = TreeInfo::of(tree);
        let span_to_cluster = cluster_map(tree);
        let mut cur_rows = vec![0usize; nc];
        let mut cur_cols = vec![0usize; nc];
        let mut cluster_rows = vec![0usize; nc];
        let mut cluster_cols = vec![0usize; nc];
        for (c, cl) in clusters.iter().enumerate() {
            if cl.children.is_none() {
                cur_rows[c] = cl.len;
                cur_cols[c] = cl.len;
                cluster_rows[c] = cl.len;
                cluster_cols[c] = cl.len;
            }
        }

        let mut active_graph: BTreeSet<(usize, usize)> = BTreeSet::new();
        let (near_places, near_leaves) = self.near_blocks();
        let mut r_leaves = Vec::new();
        let mut c_leaves = Vec::new();
        for (&place, held) in near_places.iter().zip(near_leaves) {
            collect_block_leaves(
                tree,
                &span_to_cluster,
                place,
                (held.rows(), held.cols()),
                &mut r_leaves,
                &mut c_leaves,
            );
            for &(rl, _, _) in &r_leaves {
                for &(cl, _, _) in &c_leaves {
                    let key = if symmetric && rl > cl {
                        (cl, rl)
                    } else {
                        (rl, cl)
                    };
                    active_graph.insert(key);
                }
            }
        }

        let far_blocks = self.far_blocks();
        let (far_by_level, far_index) =
            index_far_blocks(&info, symmetric, far_blocks.len(), |idx| {
                (far_blocks[idx].row, far_blocks[idx].col)
            });

        let mut s_row = cur_rows.clone();
        let mut s_col = cur_cols.clone();
        let mut factor_scalars = 0u64;
        let mut peak_scalars = 0u64;
        let mut far_upd_scalars = 0u64;
        let mut far_upd_set: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut max_d = 0usize;

        let graph_scalars = |graph: &BTreeSet<(usize, usize)>, r: &[usize], c: &[usize]| -> u64 {
            graph
                .iter()
                .map(|&(i, j)| (r[i] as u64) * (c[j] as u64))
                .sum()
        };

        for ell in (1..=info.max_depth).rev() {
            let elim = &info.levels[ell];
            let mut remaining = Vec::with_capacity(elim.len());
            let mut r_level_scalars = 0u64;
            for &c in elim {
                let m_c = cur_rows[c];
                let n_c = cur_cols[c];
                let k_r = row_basis.rank(c);
                let k_c = col_basis.rank(c);
                let d_c = m_c.saturating_sub(k_r).min(n_c.saturating_sub(k_c));
                s_row[c] = m_c - d_c;
                s_col[c] = n_c - d_c;
                if d_c > 0 {
                    remaining.push(c);
                    max_d = max_d.max(d_c);
                    let kr_eff = k_r.min(m_c) as u64;
                    factor_scalars += (m_c as u64) * kr_eff + kr_eff;
                    if !symmetric {
                        let kc_eff = k_c.min(n_c) as u64;
                        factor_scalars += (n_c as u64) * kc_eff + kc_eff;
                        factor_scalars += 2 * ((d_c as u64) * (d_c as u64) + d_c as u64);
                    }
                }
                r_level_scalars += (s_row[c] as u64) * (k_r as u64);
                if !symmetric {
                    r_level_scalars += (s_col[c] as u64) * (k_c as u64);
                }
            }

            let mut deferred_graph: BTreeSet<(usize, usize)> = BTreeSet::new();
            while !remaining.is_empty() {
                let (wave_ids, row_nbrs, col_nbrs) =
                    take_next_wave(nc, active_graph.iter().copied(), symmetric, &mut remaining);

                let mut wave_scratch = 0u64;
                for &t in &wave_ids {
                    let sr = s_row[t];
                    let sc = s_col[t];
                    let d = cur_rows[t] - sr;
                    let u_cols: usize =
                        sc + row_nbrs[t].iter().map(|&j| cur_cols[j]).sum::<usize>();
                    let l_rows: usize =
                        sr + col_nbrs[t].iter().map(|&i| cur_rows[i]).sum::<usize>();
                    let u_scalars = (d as u64) * (u_cols as u64);
                    let l_scalars = if symmetric {
                        0
                    } else {
                        (d as u64) * (l_rows as u64)
                    };
                    factor_scalars += (d as u64) * (d as u64) + u_scalars + l_scalars;
                    wave_scratch += 2 * u_scalars + l_scalars;

                    for &i in &col_nbrs[t] {
                        for &j in &row_nbrs[t] {
                            if symmetric && i > j {
                                continue;
                            }
                            if active_graph.contains(&(i, j)) {
                                continue;
                            }
                            if tol == 0.0
                                || find_far_ancestor(&info, &far_index, symmetric, i, j).is_none()
                            {
                                active_graph.insert((i, j));
                            } else {
                                deferred_graph.insert((i, j));
                            }
                        }
                    }
                    cur_rows[t] = sr;
                    cur_cols[t] = sc;
                }
                let act_sc = graph_scalars(&active_graph, &cur_rows, &cur_cols);
                let def_sc = graph_scalars(&deferred_graph, &s_row, &s_col);
                peak_scalars = peak_scalars.max(
                    factor_scalars
                        + act_sc
                        + def_sc
                        + far_upd_scalars
                        + wave_scratch
                        + r_level_scalars,
                );
            }

            for &p in &info.levels[ell - 1] {
                if let Some((c0, c1)) = clusters[p].children {
                    cur_rows[p] = s_row[c0] + s_row[c1];
                    cur_cols[p] = s_col[c0] + s_col[c1];
                    s_row[p] = cur_rows[p];
                    s_col[p] = cur_cols[p];
                    cluster_rows[p] = cur_rows[p];
                    cluster_cols[p] = cur_cols[p];
                }
            }
            let up = |c: usize| -> usize {
                if info.depth[c] == ell {
                    info.parent[c]
                } else {
                    c
                }
            };
            let act_pre = graph_scalars(&active_graph, &cur_rows, &cur_cols);
            let mut next_graph: BTreeSet<(usize, usize)> = BTreeSet::new();
            for &(r, c) in &active_graph {
                let (pr, pc) = (up(r), up(c));
                next_graph.insert(if symmetric && pr > pc {
                    (pc, pr)
                } else {
                    (pr, pc)
                });
            }
            for &(r, c) in &far_by_level[ell] {
                let (pr, pc) = (up(r), up(c));
                next_graph.insert(if symmetric && pr > pc {
                    (pc, pr)
                } else {
                    (pr, pc)
                });
                if far_upd_set.remove(&(r, c)) {
                    let kr = row_basis.rank(r) as u64;
                    let kc = col_basis.rank(c) as u64;
                    far_upd_scalars = far_upd_scalars.saturating_sub(kr * kc);
                }
            }
            let def_sc = graph_scalars(&deferred_graph, &s_row, &s_col);
            for (i, j) in deferred_graph {
                let (pr, pc) = (up(i), up(j));
                let key = if symmetric && pr > pc {
                    (pc, pr)
                } else {
                    (pr, pc)
                };
                if !next_graph.contains(&key) {
                    if let Some(lookup) = find_far_ancestor(&info, &far_index, symmetric, pr, pc) {
                        if far_upd_set.insert(lookup) {
                            far_upd_scalars += (row_basis.rank(lookup.0) as u64)
                                * (col_basis.rank(lookup.1) as u64);
                        }
                    }
                }
                next_graph.insert(key);
            }
            let next_sc = graph_scalars(&next_graph, &cur_rows, &cur_cols);
            peak_scalars = peak_scalars.max(
                factor_scalars + act_pre + next_sc + def_sc + far_upd_scalars + r_level_scalars,
            );
            active_graph = next_graph;
        }

        let m0 = if info.max_depth == 0 { n } else { cur_rows[0] };
        let n0 = if info.max_depth == 0 { n } else { cur_cols[0] };
        cluster_rows[0] = m0;
        cluster_cols[0] = n0;
        let root_scalars = (m0 as u64) * (n0 as u64);
        factor_scalars += root_scalars;
        peak_scalars = peak_scalars.max(factor_scalars + root_scalars);

        let group = SWEEP_GROUP_COLS;
        let solve_bytes = if nrhs == 0 {
            0
        } else {
            let width = nrhs.min(group) as u64;
            let active_groups = nrhs.div_ceil(group).min(active_threads) as u64;
            let sum_rows: u64 = cluster_rows.iter().map(|&v| v as u64).sum();
            let sum_cols: u64 = cluster_cols.iter().map(|&v| v as u64).sum();
            let work_scalars = active_groups * (sum_rows + sum_cols + max_d as u64) * width;
            (work_scalars + 2 * (n as u64) * (nrhs as u64)) * scalar_bytes
        };

        Ok(MemoryPlan {
            threads: active_threads,
            nrhs,
            analysis_bytes: self.bytes() as u64,
            analysis_growth_bytes: 0,
            factor_bytes: factor_scalars * scalar_bytes,
            factor_peak_bytes: peak_scalars * scalar_bytes + BOOKKEEPING,
            solve_bytes,
            kept_bytes: 0,
        })
    }

    /// Consumes this square or symmetric [`H2Matrix`] and factors it directly
    /// with a native H2-ULV factorization, moving near-field dense leaves into
    /// the active set and releasing far-field couplings as each level merges.
    pub fn into_lu(self, tol: f64, floor: f64) -> Result<H2Ulv<T>, RslabError> {
        validate_lu_inputs(self.row_basis(), self.col_basis(), tol, floor)?;
        let H2UlvParts {
            row_basis,
            col_basis,
            mirrored,
            near_places,
            near_leaves,
            far,
        } = self.into_ulv_parts();
        let symmetric = mirrored && col_basis.is_none();
        let active = build_initial_active(
            row_basis.tree(),
            symmetric,
            near_places
                .into_iter()
                .zip(near_leaves)
                .map(|(place, held)| (place, held_into_dense(held))),
        );
        let col_ref = col_basis.as_ref().unwrap_or(&row_basis);
        let far_source = FarSource::Owned(far.into_iter().map(Some).collect());
        factor_ulv(
            &row_basis, col_ref, symmetric, active, far_source, tol, floor,
        )
    }
}
