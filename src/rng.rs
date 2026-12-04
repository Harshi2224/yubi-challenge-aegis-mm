//! Deterministic cross-platform PRNG (`Xoshiro256++`) and statistical samplers.
//!
//! Using an explicit seeded PRNG guarantees exact bit-for-bit reproducibility
//! across OSes and container builds without relying on external RNG crates.

use std::f64::consts::TAU;

/// SplitMix64 state expander for seeding Xoshiro256++.
#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Fast, high-quality 256-bit PRNG (`Xoshiro256++`).
#[derive(Debug, Clone)]
pub struct DeterministicRng {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl DeterministicRng {
    /// Constructs a deterministic generator from any 64-bit seed.
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = seed ^ 0xA5A5_5A5A_1234_5678;
        let s = [
            splitmix64(&mut sm),
            splitmix64(&mut sm),
            splitmix64(&mut sm),
            splitmix64(&mut sm),
        ];
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Generates a uniformly distributed `u64`.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Generates a uniform `f64` in `(0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        // 53-bit precision mantissa shifted away from exact 0.0
        let v = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        v.clamp(1e-15, 1.0 - 1e-15)
    }

    /// Bernoulli trial with probability `p`.
    #[inline]
    pub fn bernoulli(&mut self, p: f64) -> bool {
        self.next_f64() < p.clamp(0.0, 1.0)
    }

    /// Uniform integer in `[low, high]` inclusive.
    #[inline]
    pub fn gen_range_i64(&mut self, low: i64, high: i64) -> i64 {
        if low >= high {
            return low;
        }
        let span = (high - low) as u64 + 1;
        let val = self.next_u64() % span;
        low + val as i64
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    #[inline]
    pub fn next_normal(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Poisson count with mean `lambda`. Uses Knuth for small `lambda`, normal approx for large.
    #[inline]
    pub fn next_poisson(&mut self, lambda: f64) -> u64 {
        if lambda <= 0.0 {
            return 0;
        }
        if lambda < 25.0 {
            let l = (-lambda).exp();
            let mut k = 0u64;
            let mut p = 1.0;
            loop {
                k += 1;
                p *= self.next_f64();
                if p <= l {
                    return k - 1;
                }
            }
        } else {
            let z = self.next_normal();
            (lambda + lambda.sqrt() * z).round().max(0.0) as u64
        }
    }
}
