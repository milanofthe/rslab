//! Tolerances and budgets of the dense routines: the dense LU, the Schur
//! form and its QR iteration (`dense::schur`) behind [`crate::dense`] and
//! GMRES recycling (GCRO-DR), and the harmonic-Ritz extraction. For
//! GCRO-DR they only shape the recycle subspace, which accelerates
//! convergence, and the outer GMRES residual test stays authoritative; for
//! [`crate::dense`] a QR that does not converge within the budget is an error.

/// A positive floor for magnitudes that are divided by, compared
/// relatively or taken the logarithm of, so a zero never divides and no
/// logarithm is infinite (1).
/// Used by: `dense::Schur`'s eigenvectors (the floor of a back substitution's denominator),
/// `krylov::recycle::combine_ritz_real` (Ritz value magnitude),
/// `matgen::Rng::normal` (the uniform sample under the Box-Muller logarithm).
/// Why: far below any meaningful magnitude, far above the subnormals.
/// Contract: results (only where a magnitude would be zero).
pub const TINY: f64 = 1e-300;

/// A pivot of the dense LU below this times `||A||inf` (at least 1) counts
/// as singular (1).
/// Used by: `dense::eig::lu`, `dense::lu_solve`, `dense::Schur::solve_shifted`.
/// Why: about 45 units of double roundoff; GCRO-DR then skips the recycle
/// update, `crate::dense` reports the matrix singular, instead of dividing by
/// about 0.
/// Contract: results (whether a recycle update happens, where a dense solve
/// fails).
pub const DENSE_SINGULAR_TOL: f64 = 1e-14;

/// QR iterations the Schur form may spend per row of the active block, at
/// least ten rows: the budget of the double-shift iteration for each block
/// it deflates and of the multishift iteration for all (iterations).
/// Used by: `dense::schur::lahqr::lahqr`, `dense::schur::multishift`
/// (`dense::Schur::new` and `dense::eigenvalues` fail with `NotConverged`
/// beyond it).
/// Why: LAPACK's `ITMAX = 30 * max(10, nh)`.
/// Contract: results (only where the QR iteration does not converge).
pub const QR_ITER_PER_DIM: usize = 30;

/// QR iterations without a deflation after which an exceptional shift
/// replaces the Wilkinson shift, and every as many again (iterations): it
/// breaks the cycles a fixed shift strategy can fall into (a cyclic
/// permutation's QR does not move).
/// Used by: `dense::schur::lahqr::lahqr`.
/// Why: LAPACK's `xLAHQR` (`KEXSH = 10`).
/// Contract: results (only where 10 steps pass without a deflation).
pub const QR_EXCEPTIONAL_PERIOD: usize = 10;

/// The exceptional shifts: those of the block `[[a, k s], [s, a]]` with `a`
/// the corner entry plus this times `s`, the magnitude of the subdiagonal
/// next to it, and `k` [`QR_EXCEPTIONAL_SKEW`] (1).
/// Used by: `dense::schur::lahqr`, `dense::schur::multishift`.
/// Why: LAPACK's `xLAHQR` and `xLAQR0` (`DAT1 = WILK1 = 3/4`).
/// Contract: results (only where exceptional shifts are taken).
pub const QR_EXCEPTIONAL_SHIFT: f64 = 0.75;

/// The `k` of the block of [`QR_EXCEPTIONAL_SHIFT`] (1).
/// Used by: `dense::schur::lahqr`, `dense::schur::multishift`.
/// Why: LAPACK's `xLAHQR` and `xLAQR0` (`DAT2 = WILK2 = -0.4375`).
/// Contract: results (only where exceptional shifts are taken).
pub const QR_EXCEPTIONAL_SKEW: f64 = -0.4375;

/// The 4 of the discriminant `b^2 - 4 a c` of a quadratic `a x^2 + b x + c`
/// (1).
/// Used by: `ldlt::solver` (the discriminant `fro^2 - 4 det^2` of
/// `sigma^4 - fro sigma^2 + det^2 = 0`, whose roots are the squared singular
/// values of a 2x2 pivot block of `D`, for the smallest pivot in the
/// diagnostics).
/// Why: the quadratic formula.
/// Contract: definition.
pub const DISCRIMINANT_FACTOR: f64 = 4.0;

/// Relative perturbation of the shift of the inverse iteration, so the
/// shifted matrix is not exactly singular at a converged eigenvalue (1, of
/// the largest entry magnitude, at least 1).
/// Used by: `dense::eig::inverse_iteration`.
/// Why: well above roundoff, well below the eigenvalue separation that
/// matters for the recycle space.
/// Contract: results.
pub const INVERSE_ITERATION_SHIFT: f64 = 1e-10;

/// A harmonic-Ritz value with `|Im| <= RITZ_REAL_TOL * |theta|` counts as
/// real and contributes one real vector (1).
/// Used by: `krylov::recycle::combine_ritz_real`.
/// Why: tuned default, well above the eigenvalue routine's roundoff.
/// Contract: results.
pub const RITZ_REAL_TOL: f64 = 1e-8;

/// A recycle direction whose norm falls below this fraction of its norm
/// before orthogonalization is rank-deficient and dropped (1).
/// Used by: `krylov::recycle::orthonormalize_columns`,
/// `krylov::recycle::orthonormalize_recycle`.
/// Why: about 4500 units of double roundoff: what is left is cancellation.
/// Contract: results.
pub const RECYCLE_RANK_TOL: f64 = 1e-12;

/// The range of `|mu|` one band of a pencil's shift-and-invert reduction
/// resolves (`dense::pencil_roots`): a root whose `mu` is at least this
/// fraction of the band's largest has vectors within about
/// `u / PENCIL_BAND_RANGE` (`u` the unit roundoff), its Rayleigh quotient
/// within about the square of that relative to the root, and the next band's
/// shift is placed past the roots within it.
pub const PENCIL_BAND_RANGE: f64 = 1e-9;
/// The ratio of the two radii, the largest finite root and this times it,
/// between which the slope of `ln|det(M + s N)|` in `ln s` on the positive
/// real axis counts a pencil's finite roots: the determinant is `c prod (s -
/// s_i)`, so a root of modulus at most a tenth of the inner radius adds
/// between `ln(9) / ln(10)` and `ln(101 / 9) / ln(10)`, within 0.05 of one,
/// and a root ten times past the outer radius within 0.05 of nothing. On
/// the positive real axis because the roots of a stable pencil lie left of
/// it.
pub const PENCIL_COUNT_SPAN: f64 = 10.0;
/// A matrix's balancing rescales a row and column only where it shrinks
/// their norms below this fraction (LAPACK's `gebal` takes 0.95).
pub const BALANCE_GAIN: f64 = 0.95;
/// The moves, as multiples of the larger of the shift and the pencil's own
/// rate `|M| / |N|`, a pencil's reduction makes off a shift the pencil is
/// singular at: incommensurate, so a root at one is not at the next.
pub const PENCIL_SHIFTS: [f64; 3] = [1.0, -std::f64::consts::SQRT_2, std::f64::consts::E];
/// The most reductions (bands, and moves off a singular shift) a pencil's
/// roots are found in. Each band resolves about `1 / PENCIL_BAND_RANGE`
/// times the distance to the root nearest its shift, so a few cover every
/// decade up to the largest finite root.
pub const PENCIL_BANDS_MAX: usize = 12;
