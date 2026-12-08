//! Pure-Rust NumPy-compatible `SeedSequence` and `PCG64` (`np.random.default_rng`)
//! matching NumPy 1.26+/2.x bit-for-bit.

use std::collections::HashSet;

// ============================================================================
// SeedSequence (NumPy pool mixing)
// ============================================================================

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;
const POOL_SIZE: usize = 4;

#[inline]
fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut v = value ^ *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*hash_const);
    v ^= v >> XSHIFT;
    v
}

#[inline]
fn mix(x: u32, y: u32) -> u32 {
    let mut result = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    result ^= result >> XSHIFT;
    result
}

/// NumPy-compatible `SeedSequence` (pool size 4).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeedSequence {
    pool: [u32; POOL_SIZE],
}

impl SeedSequence {
    /// Construct a `SeedSequence` from a single non-negative 64-bit integer seed,
    /// matching `np.random.SeedSequence(seed)`.
    pub fn new(seed: u64) -> Self {
        if seed <= u32::MAX as u64 {
            Self::from_entropy_u32(&[seed as u32])
        } else {
            Self::from_entropy_u32(&[seed as u32, (seed >> 32) as u32])
        }
    }

    /// Construct a `SeedSequence` from a slice of 32-bit entropy words,
    /// matching `np.random.SeedSequence(entropy_words)`.
    pub fn from_entropy_u32(entropy: &[u32]) -> Self {
        let mut pool = [0u32; POOL_SIZE];
        let mut hash_const = INIT_A;

        for (i, slot) in pool.iter_mut().enumerate() {
            let e = entropy.get(i).copied().unwrap_or(0);
            *slot = hashmix(e, &mut hash_const);
        }

        // Mix all bits together so later bits can affect earlier bits
        for i_src in 0..POOL_SIZE {
            for i_dst in 0..POOL_SIZE {
                if i_src != i_dst {
                    let h = hashmix(pool[i_src], &mut hash_const);
                    pool[i_dst] = mix(pool[i_dst], h);
                }
            }
        }

        // Mix any remaining entropy beyond the pool size
        for &e in entropy.iter().skip(POOL_SIZE) {
            for dst in &mut pool {
                let h = hashmix(e, &mut hash_const);
                *dst = mix(*dst, h);
            }
        }

        Self { pool }
    }

    /// Generate `n_words` 32-bit state words, matching `SeedSequence.generate_state(n_words, dtype=np.uint32)`.
    pub fn generate_state_u32(&self, n_words: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(n_words);
        let mut hash_const = INIT_B;
        for i in 0..n_words {
            let mut data_val = self.pool[i % POOL_SIZE];
            data_val ^= hash_const;
            hash_const = hash_const.wrapping_mul(MULT_B);
            data_val = data_val.wrapping_mul(hash_const);
            data_val ^= data_val >> XSHIFT;
            out.push(data_val);
        }
        out
    }

    /// Generate `n_words` 64-bit state words, matching `SeedSequence.generate_state(n_words, dtype=np.uint64)`.
    pub fn generate_state_u64(&self, n_words: usize) -> Vec<u64> {
        let u32s = self.generate_state_u32(n_words * 2);
        u32s.as_chunks::<2>()
            .0
            .iter()
            .map(|c| (c[0] as u64) | ((c[1] as u64) << 32))
            .collect()
    }
}

// ============================================================================
// PCG64 (XSL-RR 128-bit state + 128-bit increment) + NumPy Generator methods
// ============================================================================

const PCG_DEFAULT_MULTIPLIER_128: u128 =
    (2549297995355413924u128 << 64) | 4865540595714422341u128;

/// Pure-Rust NumPy-compatible `PCG64` generator matching `np.random.default_rng(seed)`.
#[derive(Clone, Debug)]
pub struct NumpyPcg64 {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl NumpyPcg64 {
    /// Create a generator matching `np.random.default_rng(seed)`.
    pub fn from_seed(seed: u64) -> Self {
        Self::from_seed_sequence(&SeedSequence::new(seed))
    }

    /// Create a generator from a `SeedSequence` (exact `pcg_setseq_128_srandom_r`).
    pub fn from_seed_sequence(ss: &SeedSequence) -> Self {
        let w = ss.generate_state_u64(4);
        let initstate = ((w[0] as u128) << 64) | (w[1] as u128);
        let initseq = ((w[2] as u128) << 64) | (w[3] as u128);

        let mut rng = Self {
            state: 0,
            inc: (initseq << 1) | 1,
            has_uint32: false,
            uinteger: 0,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    #[inline]
    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(PCG_DEFAULT_MULTIPLIER_128)
            .wrapping_add(self.inc);
    }

    /// Advance state and emit the next 64-bit unsigned integer (`pcg64_next64`).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let x = ((self.state >> 64) ^ self.state) as u64;
        let rot = (self.state >> 122) as u32;
        x.rotate_right(rot)
    }

    /// Emit the next 32-bit unsigned integer using NumPy's `has_uint32`/`uinteger` buffer (`pcg64_next32`).
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        next as u32
    }

    /// Uniform double in `[0.0, 1.0)` matching `next_double` / `Generator.random()`.
    #[inline]
    pub fn next_double(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    /// Uniform double in `[lo, hi)` matching `Generator.uniform(lo, hi)`.
    #[inline]
    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_double()
    }

    /// Exact NumPy Lemire `random_bounded_uint64(off, rng)` with inclusive range `[off, off + rng]`.
    #[inline]
    pub fn bounded_u64(&mut self, off: u64, rng: u64) -> u64 {
        if rng == 0 {
            return off;
        }
        if rng <= u32::MAX as u64 {
            if rng == u32::MAX as u64 {
                return off.wrapping_add(self.next_u32() as u64);
            }
            let rng_plus1 = (rng as u32) + 1;
            let mut m = (self.next_u32() as u64) * (rng_plus1 as u64);
            let mut l = m as u32;
            if l < rng_plus1 {
                let t = rng_plus1.wrapping_neg() % rng_plus1;
                while l < t {
                    m = (self.next_u32() as u64) * (rng_plus1 as u64);
                    l = m as u32;
                }
            }
            return off.wrapping_add(m >> 32);
        }
        if rng == u64::MAX {
            return off.wrapping_add(self.next_u64());
        }
        let rng_plus1 = rng + 1;
        let mut m = (self.next_u64() as u128) * (rng_plus1 as u128);
        let mut l = m as u64;
        if l < rng_plus1 {
            let t = rng_plus1.wrapping_neg() % rng_plus1;
            while l < t {
                m = (self.next_u64() as u128) * (rng_plus1 as u128);
                l = m as u64;
            }
        }
        off.wrapping_add((m >> 64) as u64)
    }

    /// Exact NumPy bitmask-rejection `random_interval(max_val)` in `[0, max_val]` (used by `permutation`).
    #[inline]
    pub fn random_interval(&mut self, max_val: u64) -> u64 {
        if max_val == 0 {
            return 0;
        }
        let mut mask = max_val;
        mask |= mask >> 1;
        mask |= mask >> 2;
        mask |= mask >> 4;
        mask |= mask >> 8;
        mask |= mask >> 16;
        mask |= mask >> 32;

        if max_val <= u32::MAX as u64 {
            let mask32 = mask as u32;
            let max32 = max_val as u32;
            loop {
                let val = self.next_u32() & mask32;
                if val <= max32 {
                    return val as u64;
                }
            }
        } else {
            loop {
                let val = self.next_u64() & mask;
                if val <= max_val {
                    return val;
                }
            }
        }
    }

    /// Draw an integer in `0..high`, matching `Generator.integers(high)` for `high > 0`.
    #[inline]
    pub fn integers(&mut self, high: usize) -> usize {
        assert!(high > 0, "NumpyPcg64::integers: high must be > 0");
        self.bounded_u64(0, (high - 1) as u64) as usize
    }

    /// Random permutation of `0..n`, matching `Generator.permutation(n)`.
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut arr: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = self.random_interval(i as u64) as usize;
            arr.swap(i, j);
        }
        arr
    }

    /// Draw `k` unique indices from `0..n` without replacement (shuffled),
    /// matching `Generator.choice(n, size=k, replace=False)` bit-for-bit.
    pub fn choice_no_replace(&mut self, n: usize, k: usize) -> Vec<usize> {
        assert!(
            k <= n,
            "NumpyPcg64::choice_no_replace: k ({}) exceeds n ({})",
            k,
            n
        );
        if k == 0 {
            return Vec::new();
        }
        // NumPy _generator.pyx switches between Floyd's algorithm (+ shuffle) and
        // partial Fisher-Yates from the back when `pop_size > 10000 and size > pop_size // 50`.
        if n > 10_000 && k > n / 50 {
            let mut arr: Vec<usize> = (0..n).collect();
            for i in ((n - k)..n).rev() {
                let j = self.bounded_u64(0, i as u64) as usize;
                arr.swap(i, j);
            }
            arr[n - k..].to_vec()
        } else {
            let mut seen = HashSet::with_capacity(k * 2);
            let mut out = Vec::with_capacity(k);
            for j in (n - k)..n {
                let mut t = self.bounded_u64(0, j as u64) as usize;
                if !seen.insert(t) {
                    t = j;
                    seen.insert(t);
                }
                out.push(t);
            }
            for i in (1..k).rev() {
                let j = self.bounded_u64(0, i as u64) as usize;
                out.swap(i, j);
            }
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_seed_sequence_exact_numpy() {
        let ss0 = SeedSequence::new(0);
        assert_eq!(
            ss0.generate_state_u32(4),
            vec![2968811710, 3677149159, 745650761, 2884920346]
        );
        assert_eq!(
            ss0.generate_state_u64(2),
            vec![0xdb2cd7e7b0f478be, 0xabf4641a2c71ba49]
        );

        let ss1013 = SeedSequence::new(1013);
        assert_eq!(
            ss1013.generate_state_u32(4),
            vec![2570719455, 1101271253, 901318231, 2634399218]
        );
        assert_eq!(
            ss1013.generate_state_u64(2),
            vec![0x41a410d5993a10df, 0x9d05bdf235b90657]
        );
    }

    #[test]
    fn test_pcg64_raw_state_and_u64_exact_numpy() {
        let mut r0 = NumpyPcg64::from_seed(0);
        assert_eq!(r0.state, 35399562948360463058890781895381311971u128);
        assert_eq!(r0.inc, 87136372517582989555478159403783844777u128);
        assert_eq!(r0.next_u64(), 0xa30febcfd9c2825f);
        assert_eq!(r0.next_u64(), 0x4510bdf882d9d721);
        assert_eq!(r0.next_u64(), 0x0a7d3da94ecde8b8);
        assert_eq!(r0.next_u64(), 0x043b27b61342f01d);

        let mut r1013 = NumpyPcg64::from_seed(1013);
        assert_eq!(r1013.state, 64796924807797017493214165552082272861u128);
        assert_eq!(r1013.inc, 56286383781653464389927538260182756999u128);
        assert_eq!(r1013.next_u64(), 0xcb63e34024ce68b7);
        assert_eq!(r1013.next_u64(), 0x1437ffa7777fad85);
        assert_eq!(r1013.next_u64(), 0xac336b41f5d9875b);
        assert_eq!(r1013.next_u64(), 0x7293d985ee4b36f6);
    }

    #[test]
    fn test_permutation_exact_numpy() {
        let mut rng = NumpyPcg64::from_seed(0);
        let perm = rng.permutation(1639);
        assert_eq!(perm.len(), 1639);
        assert_eq!(
            &perm[..20],
            &[
                292, 443, 1168, 1085, 1610, 1322, 786, 1487, 226, 1588, 1407, 548, 1020, 865, 281,
                1555, 77, 1012, 1319, 478
            ]
        );
    }

    #[test]
    fn test_choice_no_replace_exact_numpy() {
        // Large partial Fisher-Yates branch: n > 10000 && k > n / 50
        let mut r1 = NumpyPcg64::from_seed(0);
        let c1 = r1.choice_no_replace(50000, 2500);
        assert_eq!(c1.len(), 2500);
        assert_eq!(
            &c1[..20],
            &[
                1209, 45832, 3572, 37851, 46695, 8602, 1929, 14125, 16724, 37222, 19801, 545,
                25251, 37407, 31290, 49528, 20158, 17633, 48899, 47517
            ]
        );

        // Floyd + shuffle branch (small k)
        let mut r2 = NumpyPcg64::from_seed(0);
        let c2 = r2.choice_no_replace(5974, 64);
        assert_eq!(c2.len(), 64);
        assert_eq!(
            &c2[..20],
            &[
                5017, 3980, 4111, 2287, 199, 4542, 5947, 1820, 5028, 131, 3747, 31, 1533, 1782,
                3319, 5851, 2514, 3845, 445, 2399
            ]
        );

        // Floyd + shuffle branch (medium k)
        let mut r3 = NumpyPcg64::from_seed(0);
        let c3 = r3.choice_no_replace(1774, 150);
        assert_eq!(c3.len(), 150);
        assert_eq!(
            &c3[..20],
            &[
                1333, 1431, 1414, 8, 706, 434, 36, 523, 350, 1761, 4, 260, 1537, 85, 453, 1382,
                498, 1415, 13, 717
            ]
        );

        // Floyd + shuffle branch (k close to n, n <= 10000)
        let mut r4 = NumpyPcg64::from_seed(0);
        let c4 = r4.choice_no_replace(20, 15);
        assert_eq!(c4, vec![2, 4, 15, 18, 3, 14, 5, 0, 9, 7, 19, 11, 12, 13, 10]);

        // Threshold boundary checks: (10050, 201) -> Floyd, (10050, 202) -> PFY
        let mut r5 = NumpyPcg64::from_seed(0);
        assert_eq!(&r5.choice_no_replace(10050, 201)[..5], &[7570, 3988, 9711, 1196, 9002]);
        let mut r6 = NumpyPcg64::from_seed(0);
        assert_eq!(&r6.choice_no_replace(10050, 202)[..5], &[4727, 9956, 8101, 3781, 8768]);
        let mut r7 = NumpyPcg64::from_seed(0);
        assert_eq!(&r7.choice_no_replace(10001, 10001)[..5], &[676, 9968, 2323, 9370, 8460]);
    }

    #[test]
    fn test_integers_and_uniform_exact_numpy() {
        let mut rng = NumpyPcg64::from_seed(1013);
        assert_eq!(rng.integers(2), 0);
        let u = rng.uniform(0.6, 1.0);
        assert_eq!(u.to_bits(), 0.6315917886297024_f64.to_bits());

        let mut fresh = NumpyPcg64::from_seed(1013);
        let u_fresh = fresh.uniform(0.6, 1.0);
        assert_eq!(u_fresh.to_bits(), 0.9177971661224751_f64.to_bits());

        // Check multiple consecutive integers(high) including > u32::MAX
        let mut r_big = NumpyPcg64::from_seed(1013);
        let vals: Vec<u64> = (0..5)
            .map(|_| r_big.bounded_u64(0, 1_000_000_000_000 - 1))
            .collect();
        assert_eq!(
            vals,
            vec![
                794492915306,
                78979471574,
                672659591296,
                447568507383,
                712113493737
            ]
        );
    }
}
