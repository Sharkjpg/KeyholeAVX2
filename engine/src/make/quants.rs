//! The packings `make` writes, each ported step for step from the code that wrote the reference files,
//! so that the same f32 operations in the same order give the same bits: llama.cpp's ggml-quants.c
//! (tag b12675) for Q4_0 and IQ4_NL, and numpy's float32 arithmetic (lab/gguf_retype.py) for Q8_0 and
//! F16 from BF16. ggml-base is built for plain x86-64, without fused multiply-adds, and Rust neither
//! fuses nor reorders f32 operations, so each step here rounds as the C code's step does. The vector
//! paths of IQ4_NL compute the same lanes with the same operations, one lane a trial, and give the
//! same bits as the plain one (the tests check it).

use crate::lora::f16_bits;
use crate::simd::{simd, Simd};
use std::arch::x86_64::*;

/// IQ4_NL's 16 levels (ggml-common.h, kvalues_iq4nl).
pub const IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// The levels as f32 (quantize_row_iq4_nl_impl's fval).
const FVAL: [f32; 16] = {
    let mut f = [0f32; 16];
    let mut k = 0;
    while k < 16 {
        f[k] = IQ4NL[k] as f32;
        k += 1;
    }
    f
};

/// The midpoints between neighbouring levels, 0.5f * (values[k] + values[k + 1]) as
/// quantize_row_iq4_nl_impl computes them (each exact in f32), and a 16th that no search reaches.
const MID: [f32; 16] = {
    let mut m = [f32::INFINITY; 16];
    let mut k = 0;
    while k < 15 {
        m[k] = 0.5 * ((IQ4NL[k] as i32 + IQ4NL[k + 1] as i32) as f32);
        k += 1;
    }
    m
};

/// The numerators of the trial reciprocals: (itry + values[0]) for itry = -7..=7 in lanes 1 to 15
/// (lane 0 is 1 / d, set apart).
const NUMER: [f32; 16] = [1.0, -134.0, -133.0, -132.0, -131.0, -130.0, -129.0, -128.0, -127.0, -126.0, -125.0, -124.0, -123.0, -122.0, -121.0, -120.0];

/// ggml-quants.c's GROUP_MAX_EPS: a block whose weights are all smaller gets the scale 0.
const GROUP_MAX_EPS: f32 = 1e-15;

/// f16 bits to f32, exactly, as ggml-impl.h's ggml_compute_fp16_to_fp32 gives them.
pub fn f16_to_f32(h: u16) -> f32 {
    let (exp, frac) = ((h >> 10 & 31) as u32, (h & 1023) as u32);
    let magnitude = match exp {
        0 => frac as f32 / 16_777_216.0, // a subnormal: frac * 2^-24, exact
        31 => f32::from_bits(0x7f80_0000 | frac << 13),
        _ => f32::from_bits((exp + 112) << 23 | frac << 13),
    };
    f32::from_bits(magnitude.to_bits() | (h as u32 & 0x8000) << 16)
}

/// The 32 weights of a Q8_0 block, as ggml-quants.c's dequantize_row_q8_0 gives them: each code times
/// the f16 scale, a product f32 holds exactly.
pub fn q8_0_weights(block: &[u8]) -> [f32; 32] {
    let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
    std::array::from_fn(|j| block[2 + j] as i8 as f32 * d)
}

/// 32 BF16 weights as f32, exactly.
pub fn bf16_weights(raw: &[u8]) -> [f32; 32] {
    std::array::from_fn(|j| f32::from_bits((u16::from_le_bytes([raw[2 * j], raw[2 * j + 1]]) as u32) << 16))
}

/// 32 weights into a Q4_0 block, after ggml-quants.c's quantize_row_q4_0_ref (tag b12675): the weight
/// of largest magnitude (the first of equals) gives d = max / -8, stored as f16; each code is
/// (int8)(x * (1 / d) + 8.5), at most 15; weight j in the low nibble of byte j, weight 16 + j in its
/// high nibble. A block of zeros gets d = -0.
pub fn q4_0(x: &[f32; 32], out: &mut [u8]) {
    let (mut amax, mut max) = (0f32, 0f32);
    for &v in x {
        if amax < v.abs() {
            amax = v.abs();
            max = v;
        }
    }
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    out[..2].copy_from_slice(&f16_bits(d).to_le_bytes());
    for j in 0..16 {
        let lo = ((x[j] * id + 8.5) as i8).min(15) as u8;
        let hi = ((x[16 + j] * id + 8.5) as i8).min(15) as u8;
        out[2 + j] = lo | hi << 4;
    }
}

/// The index of the level nearest x, as ggml-quants.c's best_index_iq4nl (tag b12675) finds it: 15
/// less the number of midpoints above x (a NaN is above none, and gets 15).
pub fn best_index(x: f32) -> usize {
    let mut l = 15;
    for &m in &MID[..15] {
        l -= (x < m) as usize;
    }
    l
}

/// The largest magnitude among the weights, and the weight that has it (the first of equals).
fn amax_max(x: &[f32; 32]) -> (f32, f32) {
    let (mut amax, mut max) = (0f32, 0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    (amax, max)
}

/// The 16 trial reciprocals of quantize_row_iq4_nl_impl with ntry 7: lane 0 is 1 / d with
/// d = -max / values[0], lanes 1 to 15 are (itry + values[0]) / max for itry = -7..=7.
fn trials(max: f32) -> [f32; 16] {
    let d = -max / -127.0;
    std::array::from_fn(|t| if t == 0 { 1.0 / d } else { NUMER[t] / max })
}

/// The scale of the best trial: lane 0's d = sqx / sq2 (0 where sq2 is not above 0), replaced by a
/// later lane's sqx / sq2 where sq2 > 0 and sqx * sqx > best * sq2, in order of the lanes.
fn choose(sqx: &[f32; 16], sq2: &[f32; 16]) -> f32 {
    let mut d = if sq2[0] > 0.0 { sqx[0] / sq2[0] } else { 0.0 };
    let mut best = d * sqx[0];
    for t in 1..16 {
        if sq2[t] > 0.0 && sqx[t] * sqx[t] > best * sq2[t] {
            d = sqx[t] / sq2[t];
            best = d * sqx[t];
        }
    }
    d
}

/// 32 weights into an IQ4_NL block, after ggml-quants.c's quantize_iq4_nl without an importance matrix
/// (tag b12675), which calls quantize_row_iq4_nl_impl with a super-block of one block of 32, no
/// quant_weights (each weight's weight is x * x) and ntry 7. Sixteen trial scales (lanes); for each,
/// sums over the weights in order of w * q * x and w * q * q, q the level nearest x times the trial's
/// reciprocal; the best trial's scale is stored as f16, and the levels are found again with the f32
/// reciprocal of that scale. Weight j's level goes in the low nibble of byte j, weight 16 + j's in its
/// high nibble.
pub fn iq4_nl(x: &[f32; 32], out: &mut [u8]) {
    let (amax, max) = amax_max(x);
    let scale = if amax < GROUP_MAX_EPS {
        0.0
    } else {
        let idt = trials(max);
        let (mut sqx, mut sq2) = ([0f32; 16], [0f32; 16]);
        for &xj in x {
            let w = xj * xj;
            for t in 0..16 {
                let q = FVAL[best_index(idt[t] * xj)];
                sqx[t] += w * q * xj;
                sq2[t] += w * q * q;
            }
        }
        choose(&sqx, &sq2)
    };
    out[..2].copy_from_slice(&f16_bits(scale).to_le_bytes());
    let id = if scale != 0.0 { 1.0 / scale } else { 0.0 };
    for j in 0..16 {
        out[2 + j] = best_index(id * x[j]) as u8 | (best_index(id * x[16 + j]) as u8) << 4;
    }
}

/// Q8_0 blocks (34 bytes each) into IQ4_NL blocks (18 bytes each), on the fastest path this CPU has.
pub fn iq4_nl_from_q8_0(input: &[u8], out: &mut [u8]) {
    match simd() {
        Simd::Avx512 => unsafe { iq4_nl_blocks_avx512(input, out) },
        Simd::Avx2 => unsafe { iq4_nl_blocks_avx2(input, out) },
        Simd::Scalar => {
            for (block, o) in input.chunks_exact(34).zip(out.chunks_exact_mut(18)) {
                iq4_nl(&q8_0_weights(block), o);
            }
        }
    }
}

#[target_feature(enable = "avx512f")]
unsafe fn iq4_nl_blocks_avx512(input: &[u8], out: &mut [u8]) {
    for (block, o) in input.chunks_exact(34).zip(out.chunks_exact_mut(18)) {
        iq4_nl_avx512(&q8_0_weights(block), o);
    }
}

#[target_feature(enable = "avx2")]
unsafe fn iq4_nl_blocks_avx2(input: &[u8], out: &mut [u8]) {
    for (block, o) in input.chunks_exact(34).zip(out.chunks_exact_mut(18)) {
        iq4_nl_avx2(&q8_0_weights(block), o);
    }
}

/// best_index for 16 values at once: the midpoints are ascending, so "x < mid[k]" is false for the
/// first p of them and true for the rest (false for all where x is a NaN), and best_index is p. A
/// search of four steps finds p: each step takes `step` more where x is not below the midpoint it
/// probes.
#[target_feature(enable = "avx512f")]
unsafe fn index16(v: __m512, mid: __m512) -> __m512i {
    let mut p = _mm512_setzero_si512();
    for step in [8, 4, 2, 1] {
        let m = _mm512_permutexvar_ps(_mm512_add_epi32(p, _mm512_set1_epi32(step - 1)), mid);
        let not_below = _mm512_cmp_ps_mask::<_CMP_NLT_UQ>(v, m);
        p = _mm512_mask_add_epi32(p, not_below, p, _mm512_set1_epi32(step));
    }
    p
}

/// `iq4_nl` with the 16 trials in the lanes of one AVX-512 register.
#[target_feature(enable = "avx512f")]
pub unsafe fn iq4_nl_avx512(x: &[f32; 32], out: &mut [u8]) {
    let (amax, max) = amax_max(x);
    let mid = _mm512_loadu_ps(MID.as_ptr());
    let scale = if amax < GROUP_MAX_EPS {
        0.0
    } else {
        let d = -max / -127.0;
        let idt = _mm512_mask_blend_ps(1, _mm512_div_ps(_mm512_loadu_ps(NUMER.as_ptr()), _mm512_set1_ps(max)), _mm512_set1_ps(1.0 / d));
        let fval = _mm512_loadu_ps(FVAL.as_ptr());
        let (mut sqx, mut sq2) = (_mm512_setzero_ps(), _mm512_setzero_ps());
        for &xj in x {
            let xv = _mm512_set1_ps(xj);
            let w = _mm512_set1_ps(xj * xj);
            let q = _mm512_permutexvar_ps(index16(_mm512_mul_ps(idt, xv), mid), fval);
            let wq = _mm512_mul_ps(w, q);
            sqx = _mm512_add_ps(sqx, _mm512_mul_ps(wq, xv));
            sq2 = _mm512_add_ps(sq2, _mm512_mul_ps(wq, q));
        }
        let (mut a, mut b) = ([0f32; 16], [0f32; 16]);
        _mm512_storeu_ps(a.as_mut_ptr(), sqx);
        _mm512_storeu_ps(b.as_mut_ptr(), sq2);
        choose(&a, &b)
    };
    out[..2].copy_from_slice(&f16_bits(scale).to_le_bytes());
    let id = _mm512_set1_ps(if scale != 0.0 { 1.0 / scale } else { 0.0 });
    let lo = index16(_mm512_mul_ps(id, _mm512_loadu_ps(x.as_ptr())), mid);
    let hi = index16(_mm512_mul_ps(id, _mm512_loadu_ps(x.as_ptr().add(16))), mid);
    let bytes = _mm512_cvtepi32_epi8(_mm512_or_si512(lo, _mm512_slli_epi32::<4>(hi)));
    _mm_storeu_si128(out.as_mut_ptr().add(2) as *mut __m128i, bytes);
}

/// best_index for 8 values at once, by the same search as `index16`. The first step decides which
/// half of the midpoints a value's later probes fall in (`hi`), so that each probe is one of two
/// 8-wide permutes, chosen by `hi`. Returns the indices and `hi` (set where an index is 8 or more).
#[target_feature(enable = "avx2")]
unsafe fn index8(v: __m256, mid_lo: __m256, mid_hi: __m256) -> (__m256i, __m256) {
    let hi = _mm256_cmp_ps::<_CMP_NLT_UQ>(v, _mm256_set1_ps(MID[7]));
    let mut p = _mm256_and_si256(_mm256_castps_si256(hi), _mm256_set1_epi32(8));
    for step in [4, 2, 1] {
        let probe = _mm256_add_epi32(p, _mm256_set1_epi32(step - 1));
        let m = _mm256_blendv_ps(_mm256_permutevar8x32_ps(mid_lo, probe), _mm256_permutevar8x32_ps(mid_hi, probe), hi);
        let not_below = _mm256_cmp_ps::<_CMP_NLT_UQ>(v, m);
        p = _mm256_add_epi32(p, _mm256_and_si256(_mm256_castps_si256(not_below), _mm256_set1_epi32(step)));
    }
    (p, hi)
}

/// `iq4_nl` with the 16 trials in the lanes of two AVX2 registers.
#[target_feature(enable = "avx2")]
pub unsafe fn iq4_nl_avx2(x: &[f32; 32], out: &mut [u8]) {
    let (amax, max) = amax_max(x);
    let (mid_lo, mid_hi) = (_mm256_loadu_ps(MID.as_ptr()), _mm256_loadu_ps(MID.as_ptr().add(8)));
    let scale = if amax < GROUP_MAX_EPS {
        0.0
    } else {
        let d = -max / -127.0;
        let m = _mm256_set1_ps(max);
        let idt = [
            _mm256_blend_ps::<1>(_mm256_div_ps(_mm256_loadu_ps(NUMER.as_ptr()), m), _mm256_set1_ps(1.0 / d)),
            _mm256_div_ps(_mm256_loadu_ps(NUMER.as_ptr().add(8)), m),
        ];
        let (f_lo, f_hi) = (_mm256_loadu_ps(FVAL.as_ptr()), _mm256_loadu_ps(FVAL.as_ptr().add(8)));
        let (mut sqx, mut sq2) = ([_mm256_setzero_ps(); 2], [_mm256_setzero_ps(); 2]);
        for &xj in x {
            let xv = _mm256_set1_ps(xj);
            let w = _mm256_set1_ps(xj * xj);
            for h in 0..2 {
                let (p, hi) = index8(_mm256_mul_ps(idt[h], xv), mid_lo, mid_hi);
                let q = _mm256_blendv_ps(_mm256_permutevar8x32_ps(f_lo, p), _mm256_permutevar8x32_ps(f_hi, p), hi);
                let wq = _mm256_mul_ps(w, q);
                sqx[h] = _mm256_add_ps(sqx[h], _mm256_mul_ps(wq, xv));
                sq2[h] = _mm256_add_ps(sq2[h], _mm256_mul_ps(wq, q));
            }
        }
        let (mut a, mut b) = ([0f32; 16], [0f32; 16]);
        for h in 0..2 {
            _mm256_storeu_ps(a.as_mut_ptr().add(8 * h), sqx[h]);
            _mm256_storeu_ps(b.as_mut_ptr().add(8 * h), sq2[h]);
        }
        choose(&a, &b)
    };
    out[..2].copy_from_slice(&f16_bits(scale).to_le_bytes());
    let id = _mm256_set1_ps(if scale != 0.0 { 1.0 / scale } else { 0.0 });
    let mut l = [0i32; 32];
    for g in 0..4 {
        let (p, _) = index8(_mm256_mul_ps(id, _mm256_loadu_ps(x.as_ptr().add(8 * g))), mid_lo, mid_hi);
        _mm256_storeu_si256(l.as_mut_ptr().add(8 * g) as *mut __m256i, p);
    }
    for j in 0..16 {
        out[2 + j] = l[j] as u8 | (l[16 + j] as u8) << 4;
    }
}

/// 32 weights into a Q8_0 block as lab/gguf_retype.py's q8_0 rounds them with numpy in float32 (the
/// way gguf-py's converter does): d = amax / 127, stored as f16 (to the nearest, ties to even);
/// inv = 1 / d, or 0 where d is 0; each code sign(v) * floor(|v| + 0.5) with v = x * inv, the sum
/// |v| + 0.5 itself rounded to f32. ggml's quantize_row_q8_0_ref takes roundf(v) instead, which differs
/// where that sum rounds up to the next integer (|v| = 0.49999997 gives 1 here, 0 there).
pub fn q8_0_numpy(x: &[f32; 32], out: &mut [u8]) {
    // numpy's max: a NaN anywhere makes it NaN.
    let amax = x.iter().fold(0f32, |m, v| if m.is_nan() || v.is_nan() { f32::NAN } else { m.max(v.abs()) });
    let d = amax / 127.0;
    let inv = if d == 0.0 { 0.0 } else { 1.0 / d };
    out[..2].copy_from_slice(&f16_bits(d).to_le_bytes());
    for (q, &w) in out[2..34].iter_mut().zip(x) {
        let v = w * inv;
        let r = (v.abs() + 0.5).floor();
        let signed = if v > 0.0 {
            r
        } else if v < 0.0 {
            -r
        } else {
            0.0 * v // numpy's sign: 0 for a zero, NaN for a NaN
        };
        *q = signed as i8 as u8;
    }
}

/// BF16 weights into F16, as numpy's astype(float16) rounds them (to the nearest, ties to even, as
/// ggml's ggml_compute_fp32_to_fp16).
pub fn f16_from_bf16(input: &[u8], out: &mut [u8]) {
    for (i, o) in input.chunks_exact(2).zip(out.chunks_exact_mut(2)) {
        let x = f32::from_bits((u16::from_le_bytes([i[0], i[1]]) as u32) << 16);
        o.copy_from_slice(&f16_bits(x).to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A seeded generator of test weights (xorshift64*).
    struct Noise(u64);

    impl Noise {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        /// A float in [-1, 1).
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        }

        /// A block of one of several kinds: plain noise, heavy tails, levels times a scale (ties at
        /// the midpoints), repeated values, a lone spike, tiny or huge magnitudes, zeros of both signs.
        fn block(&mut self) -> [f32; 32] {
            let kind = self.next() % 9;
            let scale = f32::from_bits(((self.next() % 60) as u32 + 97) << 23); // 2^-30 .. 2^29
            let mut x: [f32; 32] = std::array::from_fn(|_| self.unit() * scale);
            match kind {
                1 => x.iter_mut().for_each(|v| *v = *v * *v * *v * 8.0),
                2 => {
                    let s = scale / 127.0;
                    for v in &mut x {
                        let k = (self.next() % 31) as usize;
                        // A level or a midpoint, times the block's scale.
                        *v = if k < 16 { FVAL[k] * s } else { MID[k - 16] * s };
                    }
                }
                3 => {
                    let v = x[0];
                    x.iter_mut().for_each(|w| *w = if self.next() % 2 == 0 { v } else { -v });
                }
                4 => {
                    let spike = x[3];
                    x = [0.0; 32];
                    x[(self.next() % 32) as usize] = spike;
                }
                5 => x.iter_mut().for_each(|v| *v *= 1e-16),
                6 => x.iter_mut().for_each(|v| *v = if self.next() % 3 == 0 { -0.0 } else { *v }),
                7 => x = [0.0; 32],
                8 => x.iter_mut().for_each(|v| *v = (*v * 1000.0).round() / 1000.0 * 127.0),
                _ => {}
            }
            x
        }
    }

    #[test]
    fn the_midpoints_are_ggmls() {
        assert_eq!(MID[..15], [-115.5, -93.5, -74.0, -57.0, -42.0, -28.5, -16.0, -4.5, 7.0, 19.0, 31.5, 45.5, 61.0, 79.0, 101.0]);
        assert_eq!(FVAL, IQ4NL.map(|v| v as f32));
        for t in 1..16 {
            assert_eq!(NUMER[t], (t as i32 - 1 - 7 + IQ4NL[0] as i32) as f32);
        }
    }

    /// f32 to f16 to the nearest, ties to even, with integers only: the reference f16_bits must equal.
    fn f16_by_integers(f: f32) -> u16 {
        let w = f.to_bits();
        let sign = (w >> 16 & 0x8000) as u16;
        let (exp, frac) = ((w >> 23 & 255) as i32, w & 0x7f_ffff);
        if exp == 255 {
            return sign | if frac != 0 { 0x7e00 } else { 0x7c00 };
        }
        // The magnitude as m * 2^e with m an integer: m = 1.frac (24 bits) for a normal f32.
        let (m, e) = if exp == 0 { (frac as u64, -149) } else { ((frac | 0x80_0000) as u64, exp - 150) };
        if m == 0 {
            return sign;
        }
        // f16's step at this magnitude: 2^-24 below 2^-14, else 2^(exponent - 10).
        let top = 63 - m.leading_zeros() as i32 + e; // the exponent of the leading bit
        let step = if top < -14 { -24 } else { top - 10 };
        let shift = step - e; // bits of m below f16's step
        let q = if shift <= 0 {
            m << -shift
        } else if shift >= 40 {
            0
        } else {
            let (q, rest, half) = (m >> shift, m & ((1 << shift) - 1), 1u64 << (shift - 1));
            q + (rest > half || (rest == half && q & 1 == 1)) as u64
        };
        // q counts f16 steps. Below 2^-14 it is the code itself (1024 being the smallest normal);
        // above, q is in [1024, 2048] and the exponent field (step + 25) holds its leading bit.
        let code = if step == -24 { q } else { (((step + 25) as u64) << 10) + q - 1024 };
        sign | code.min(0x7c00) as u16
    }

    #[test]
    fn f16_bits_rounds_to_the_nearest_even() {
        // Every BF16 value (the F16 tensors' inputs), and a sweep across all f32 patterns.
        for h in 0..=u16::MAX {
            let f = f32::from_bits((h as u32) << 16);
            assert_eq!(f16_bits(f), f16_by_integers(f), "{f:e} ({h:#06x})");
        }
        let mut w = 0u32;
        loop {
            let f = f32::from_bits(w);
            if !f.is_nan() {
                assert_eq!(f16_bits(f), f16_by_integers(f), "{f:e} ({w:#010x})");
            }
            match w.checked_add(251) {
                Some(next) => w = next,
                None => break,
            }
        }
        // Ties: 1 + 2^-11 lies halfway between 1 and 1 + 2^-10, and goes to 1 (even).
        assert_eq!(f16_bits(1.0 + 1.0 / 2048.0), 0x3c00);
        assert_eq!(f16_bits(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(f16_bits(65520.0), 0x7c00); // halfway between 65504 and 65536: to infinity
        assert_eq!(f16_bits(-0.0), 0x8000);
    }

    #[test]
    fn f16_to_f32_is_exact() {
        for h in 0..=u16::MAX {
            let f = f16_to_f32(h);
            if f.is_nan() {
                assert!(h & 0x7c00 == 0x7c00 && h & 0x3ff != 0);
            } else {
                assert_eq!(f16_bits(f), h, "{h:#06x}");
            }
        }
    }

    #[test]
    fn q4_0_follows_ggml() {
        let mut out = [0u8; 18];
        // Zeros: d = 0 / -8 = -0, every code 8.
        q4_0(&[0.0; 32], &mut out);
        assert_eq!(out[..2], [0x00, 0x80]);
        assert!(out[2..].iter().all(|&b| b == 0x88));
        // The largest weight negative: d = -8 / -8 = 1; -8 -> 0, 1 -> 9, 7 -> 15.
        let mut x = [0f32; 32];
        (x[0], x[1], x[16], x[17]) = (-8.0, 1.0, 7.0, -0.4);
        q4_0(&x, &mut out);
        assert_eq!(f16_to_f32(u16::from_le_bytes([out[0], out[1]])), 1.0);
        assert_eq!((out[2], out[3], out[4]), (0x0f << 4, 9 | 8 << 4, 0x88));
        // Positive: d = -1, so 8 -> 0 and -8 -> 16.5, clamped to 15.
        x = [0.0; 32];
        (x[0], x[1]) = (8.0, -8.0);
        q4_0(&x, &mut out);
        assert_eq!(out[..4], [0x00, 0xbc, 0x80, 0x8f]);
        // Equal magnitudes: the first one gives the sign of d.
        x = [0.0; 32];
        (x[5], x[9]) = (3.0, -3.0);
        q4_0(&x, &mut out);
        assert_eq!(f16_to_f32(u16::from_le_bytes([out[0], out[1]])), -0.375);
        (x[5], x[9]) = (-3.0, 3.0);
        q4_0(&x, &mut out);
        assert_eq!(f16_to_f32(u16::from_le_bytes([out[0], out[1]])), 0.375);
    }

    #[test]
    fn iq4_nl_follows_ggml() {
        let mut out = [0u8; 18];
        // Zeros, and weights below GROUP_MAX_EPS: scale 0, every weight at level 8 (0 times anything).
        for x in [[0.0f32; 32], [9e-16; 32], [-0.0; 32]] {
            iq4_nl(&x, &mut out);
            assert_eq!(out[..2], [0, 0]);
            assert!(out[2..].iter().all(|&b| b == 0x88));
        }
        // Weights that are levels times 0.01: the search finds codes j % 16 and a scale near 0.01.
        let x: [f32; 32] = std::array::from_fn(|j| FVAL[j % 16] * 0.01);
        iq4_nl(&x, &mut out);
        let d = f16_to_f32(u16::from_le_bytes([out[0], out[1]]));
        assert!((d - 0.01).abs() < 1e-5, "{d}");
        for j in 0..16 {
            assert_eq!(out[2 + j], j as u8 | (j as u8) << 4);
        }
        // The same weights negated (the largest one now positive): the levels are not symmetric, so the
        // codes differ, but each weight comes back within half the widest gap between levels (24).
        let neg = x.map(|v| -v);
        iq4_nl(&neg, &mut out);
        let d = f16_to_f32(u16::from_le_bytes([out[0], out[1]]));
        for j in 0..32 {
            let code = if j < 16 { out[2 + j] & 15 } else { out[2 + j - 16] >> 4 };
            assert!((FVAL[code as usize] * d - neg[j]).abs() <= 12.5 * d.abs(), "{j}");
        }
        // The index search at the midpoints and either side of them, and at the ends.
        for k in 0..15 {
            let m = MID[k];
            assert_eq!(best_index(m), k + 1);
            assert_eq!(best_index(f32::from_bits(if m > 0.0 { m.to_bits() - 1 } else { m.to_bits() + 1 })), k);
        }
        assert_eq!((best_index(f32::NEG_INFINITY), best_index(f32::INFINITY), best_index(f32::NAN)), (0, 15, 15));
        assert_eq!((best_index(0.0), best_index(-0.0)), (8, 8));
    }

    #[test]
    fn the_vector_paths_give_the_plain_paths_bits() {
        let (avx512, avx2) = (is_x86_feature_detected!("avx512f"), is_x86_feature_detected!("avx2"));
        let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
        let (mut plain, mut fast) = ([0u8; 18], [0u8; 18]);
        for i in 0..200_000 {
            let mut x = noise.block();
            if i % 1000 == 0 {
                x[(i / 1000) % 32] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MIN_POSITIVE / 4.0][(i / 1000) % 4];
            }
            iq4_nl(&x, &mut plain);
            if avx512 {
                unsafe { iq4_nl_avx512(&x, &mut fast) };
                assert_eq!(plain, fast, "AVX-512, block {i}: {x:?}");
            }
            if avx2 {
                unsafe { iq4_nl_avx2(&x, &mut fast) };
                assert_eq!(plain, fast, "AVX2, block {i}: {x:?}");
            }
        }
    }

    #[test]
    fn q8_0_rounds_as_numpy() {
        let mut out = [0u8; 34];
        // 0.49999997 + 0.5 rounds to 1 in f32, so the code is 1 where roundf would give 0; halves go
        // away from zero.
        let mut x = [0f32; 32];
        (x[0], x[1], x[2], x[3], x[4]) = (127.0, 0.49999997, 2.5, -2.5, -0.49999997);
        q8_0_numpy(&x, &mut out);
        assert_eq!(out[..2], 0x3c00u16.to_le_bytes()); // d = 1
        assert_eq!(out[2..7].iter().map(|&b| b as i8).collect::<Vec<_>>(), [127, 1, 3, -3, -1]);
        assert_eq!(0.49999997f32.round(), 0.0);
        // Zeros: d = 0 and every code 0.
        q8_0_numpy(&[0.0; 32], &mut out);
        assert!(out.iter().all(|&b| b == 0));
        // The largest weight negative: d = |max| / 127 > 0, and it codes as -127.
        x = [0.0; 32];
        (x[7], x[8]) = (-3.0, 1.0);
        q8_0_numpy(&x, &mut out);
        assert_eq!(f16_to_f32(u16::from_le_bytes([out[0], out[1]])), f16_to_f32(f16_bits(3.0 / 127.0)));
        assert_eq!((out[9] as i8, out[10] as i8), (-127, 42));
    }

    #[test]
    fn f16_from_bf16_rounds_to_the_nearest_even() {
        // BF16 1 + 2^-7 is exact in f16. Below 2^-14 f16's step is 2^-24: 0.75 steps (BF16 0x3340) go to
        // 1 step, and the ties 1.5 steps (0x33c0) and 2.5 steps (0x3420) both go to 2 steps (even).
        let input: Vec<u8> = [0x3f81u16, 0x3340, 0x33c0, 0x3420, 0xbf80, 0x7f80].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut out = [0u8; 12];
        f16_from_bf16(&input, &mut out);
        let got: Vec<u16> = out.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        assert_eq!(got, [0x3c08, 0x0001, 0x0002, 0x0002, 0xbc00, 0x7c00]);
    }
}
