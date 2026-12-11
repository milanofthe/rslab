//! The random number generator of rslab: xorshift64*, small and
//! reproducible from a seed on every platform, so generated matrices,
//! the samples of the cross approximation and the inputs of the tests
//! come out the same everywhere.

/// Xorshift64* from a seed.
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    /// Distinct seeds give distinct sequences: the state is the seed's
    /// SplitMix64 hash, a bijection, with the one zero state moved.
    pub fn new(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        Rng(if z == 0 { 0x9E37_79B9_7F4A_7C15 } else { z })
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `0..n` (`n > 0`), without the bias of a plain modulo.
    pub fn below(&mut self, n: usize) -> usize {
        let n = n as u64;
        let zone = u64::MAX - u64::MAX % n;
        loop {
            let r = self.next_u64();
            if r < zone {
                return (r % n) as usize;
            }
        }
    }
}

#[cfg(any(test, feature = "matgen"))]
impl Rng {
    /// Uniform in `[0, 1)`.
    #[inline]
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in `[lo, hi)`.
    #[inline]
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    /// Standard normal via Box-Muller (one of the pair).
    #[inline]
    pub fn normal(&mut self) -> f64 {
        let u1 = (self.unit()).max(crate::constants::TINY);
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

#[cfg(test)]
pub(crate) fn complex(len: usize, seed: u64) -> Vec<num_complex::Complex<f64>> {
    let mut r = Rng::new(seed);
    (0..len)
        .map(|_| num_complex::Complex::new(r.range(-0.5, 0.5), r.range(-0.5, 0.5)))
        .collect()
}
