//! The one GEMM entry of the numeric kernels.
//!
//! Every trailing update goes through [`gemm`], which has the signature and
//! semantics of the `gemm` crate (`dst := alpha * dst + beta * lhs * rhs`,
//! arbitrary strides): the pure-Rust SIMD kernels, the same on every
//! platform, so a factorization is bit-identical wherever it runs.

use crate::constants::GEMM_PIECE_MIN_COLS;
use crate::scalar::Scalar;

static GEMM_RATE: crate::parallel::ScalarRates =
    crate::parallel::ScalarRates::new(crate::constants::GEMM_NS_PER_FLOP);

#[inline]
pub(crate) fn gemm_work<T: Scalar>(flops: f64) -> rspool::Work<'static> {
    rspool::Work::of(flops, GEMM_RATE.of::<T>())
}

/// See the module docs; the arguments are those of `gemm::gemm`.
///
/// # Safety
/// The pointers and strides must describe valid, non-overlapping matrices
/// of the given sizes (the contract of `gemm::gemm`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn gemm<T: Scalar>(
    m: usize,
    n: usize,
    k: usize,
    dst: *mut T,
    dst_cs: isize,
    dst_rs: isize,
    read_dst: bool,
    lhs: *const T,
    lhs_cs: isize,
    lhs_rs: isize,
    rhs: *const T,
    rhs_cs: isize,
    rhs_rs: isize,
    alpha: T,
    beta: T,
    conj_dst: bool,
    conj_lhs: bool,
    conj_rhs: bool,
    mode: gemm::Parallelism,
) {
    let parallel = !matches!(mode, gemm::Parallelism::None) && rspool::threads() > 1;
    let one = gemm::Parallelism::Rayon(1);
    if parallel {
        let per = GEMM_PIECE_MIN_COLS;
        let work = gemm_work::<T>((m as f64) * (n as f64) * (k as f64));
        let (dst, lhs, rhs) = (Ptr(dst), Ptr(lhs as *mut T), Ptr(rhs as *mut T));
        if n >= m && n >= 2 {
            let blocks = n.div_ceil(per);
            if work.width(blocks) > 1 {
                rspool::ranges(blocks, work, |r| {
                    let (j0, j1) = (r.start * per, (r.end * per).min(n));
                    // SAFETY: the blocks write disjoint columns of `dst`, within
                    // the caller's bounds.
                    unsafe {
                        T::gemm(
                            m,
                            j1 - j0,
                            k,
                            dst.get().offset(j0 as isize * dst_cs),
                            dst_cs,
                            dst_rs,
                            read_dst,
                            lhs.get(),
                            lhs_cs,
                            lhs_rs,
                            rhs.get().offset(j0 as isize * rhs_cs),
                            rhs_cs,
                            rhs_rs,
                            alpha,
                            beta,
                            conj_dst,
                            conj_lhs,
                            conj_rhs,
                            one,
                        )
                    }
                });
                return;
            }
        } else if m >= 2 {
            let blocks = m.div_ceil(per);
            if work.width(blocks) > 1 {
                rspool::ranges(blocks, work, |r| {
                    let (i0, i1) = (r.start * per, (r.end * per).min(m));
                    // SAFETY: the blocks write disjoint rows of `dst`, within
                    // the caller's bounds.
                    unsafe {
                        T::gemm(
                            i1 - i0,
                            n,
                            k,
                            dst.get().offset(i0 as isize * dst_rs),
                            dst_cs,
                            dst_rs,
                            read_dst,
                            lhs.get().offset(i0 as isize * lhs_rs),
                            lhs_cs,
                            lhs_rs,
                            rhs.get(),
                            rhs_cs,
                            rhs_rs,
                            alpha,
                            beta,
                            conj_dst,
                            conj_lhs,
                            conj_rhs,
                            one,
                        )
                    }
                });
                return;
            }
        }
        return T::gemm(
            m,
            n,
            k,
            dst.get(),
            dst_cs,
            dst_rs,
            read_dst,
            lhs.get(),
            lhs_cs,
            lhs_rs,
            rhs.get(),
            rhs_cs,
            rhs_rs,
            alpha,
            beta,
            conj_dst,
            conj_lhs,
            conj_rhs,
            one,
        );
    }
    T::gemm(
        m, n, k, dst, dst_cs, dst_rs, read_dst, lhs, lhs_cs, lhs_rs, rhs, rhs_cs, rhs_rs, alpha,
        beta, conj_dst, conj_lhs, conj_rhs, mode,
    )
}

#[derive(Clone, Copy)]
struct Ptr<T>(*mut T);
// SAFETY: each worker writes disjoint columns or rows of `dst` and only reads
// `lhs` and `rhs`.
unsafe impl<T: Send> Send for Ptr<T> {}
unsafe impl<T: Sync> Sync for Ptr<T> {}
impl<T> Ptr<T> {
    #[inline]
    fn get(self) -> *mut T {
        self.0
    }
}
