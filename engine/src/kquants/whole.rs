//! The experts of a long piece read in 16 bits, on the CPU: weights and inputs multiplied as whole numbers of 16 bits (KEYHOLE_READ16=1, the layers
//! that such a read rounds; qwen4/batch.rs `cpu_layer`).
//!
//! **The arithmetic is not the engine's** (kquants.rs, "The order of operations"), as mma/rounded.rs's on the GPU is not. A K-quant's weight is a whole
//! number, its code times its sub-block's scale and at most 4,096 in size, times its block's d; Q4_K's and Q5_K's have a minimum less, the same for
//! the 32 weights of a sub-block. Here that whole number stays whole, and of an input each run of 256 numbers is rounded to whole numbers of up to 32,767
//! times a factor of the run's own (`lay`), an error of at most a 65,534th of the run's largest number. The products of a block's 256 weights then add up exactly in 32 bits:
//! at most 4,096 x 32,767 x 16 a lane. Only a block's sums go into f32, by d times the run's factor. A core multiplies two such pairs in the lane where an f32 has one
//! (vpdpwssd, or vpmaddwd and an addition), and an input is half its size in the core's cache.
//!
//! Q4_K's and Q5_K's codes are taken from their middle, 8 or 16, so that the whole numbers stay small and their errors with them; what that
//! leaves for a sub-block, d x scale x middle - dmin x minimum, multiplies the sum of its 32 inputs as they are.
//!
//! Any number of vectors and rows taken together gives the same bits, as whole sums do not depend on their order and a row's blocks go into its 16 partial sums one
//! after another. The AVX-512 path and the AVX2 one add other weights in a lane, so that their last bits differ.
//!
//! In a core's cache a block of 256 weights and a vector take, with one, two, three and five vectors at once, 41, 24, 21 and 18 cycles in Q5_K and 31, 20, 17 and 15 in IQ4_XS, where the
//! products in f32 take 88, 56, 42 and 33, and 48, 39, 28 and 27 (`kbench kqwhole`, a Ryzen 7 7800X3D).

use super::*;

/// The largest whole number an input is rounded to.
const MOST: f32 = 32767.0;

/// Whether the products here take a packing.
pub(crate) fn takes(kq: Kq) -> bool {
    Kq::DENSE.contains(&kq)
}

/// 32 whole numbers in a line of the cache: a load of a vector that crosses into the next line takes two.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Line(#[allow(dead_code)] [i16; 32]);

/// The order of an input's whole numbers: that in which a packing's codes come apart (`Whole::half`, `Whole::quarter`), by the packing and the path.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Order {
    path: Option<Simd>,
    kind: u8, // 0: Q4_K's and Q5_K's; 1: Q6_K's; 2: IQ4_XS's
}

/// The packing's order on this CPU.
pub fn order(kq: Kq) -> Order {
    order_on(kq, simd())
}

fn order_on(kq: Kq, path: Simd) -> Order {
    let kind = match kq {
        Kq::Q6k => 1,
        Kq::Iq4xs => 2,
        _ => 0,
    };
    Order { path: Some(path), kind }
}

impl Order {
    /// [place]: the number of a run of 128 that lies there. A vector of codes as bytes gives its even bytes' products and its odd ones', the low nibbles'
    /// before the high ones'; a vector is 64 bytes, or 32 on AVX2.
    fn places(self) -> [u8; 128] {
        let bytes = if self.path == Some(Simd::Avx512) { 64 } else { 32 };
        std::array::from_fn(|at| {
            let (vector, within) = (at / (2 * bytes), at % (2 * bytes));
            let (high, odd) = (within / bytes, within % bytes / (bytes / 2));
            let byte = vector * bytes + 2 * (within % (bytes / 2)) + odd; // of the run's 64
            (match self.kind {
                0 => byte / 32 * 64 + 32 * high + byte % 32,
                1 => 64 * high + byte,
                _ => byte / 16 * 32 + 16 * high + byte % 16,
            }) as u8
        })
    }
}

/// Rows of inputs as the products take them.
#[derive(Default)]
pub struct Laid {
    cols: usize,
    order: Order,
    whole: Vec<Line>, // [row][cols]
    factor: Vec<f32>, // [row][run of 256]
    sums: Vec<f32>,   // [row][run of 32]: the sum of its numbers as they are
}

/// One row of them.
#[derive(Clone, Copy)]
pub struct Input {
    whole: *const i16,
    factor: *const f32,
    sums: *const f32,
}

impl Default for Input {
    fn default() -> Input {
        Input { whole: std::ptr::null(), factor: std::ptr::null(), sums: std::ptr::null() }
    }
}

impl Laid {
    /// Room for `rows` rows of `cols` numbers, a multiple of 256, in `order`.
    pub fn room(&mut self, rows: usize, cols: usize, order: Order) {
        assert!(cols.is_multiple_of(256), "{cols} numbers are not runs of 256");
        (self.cols, self.order) = (cols, order);
        self.whole.resize(self.whole.len().max(rows * cols / 32), Line([0; 32]));
        self.factor.resize(self.factor.len().max(rows * cols / 256), 0.0);
        self.sums.resize(self.sums.len().max(rows * cols / 32), 0.0);
    }

    /// Lays row `r`. Safety: no other thread reads or writes that row meanwhile, and the CPU has AVX2 and FMA.
    pub unsafe fn lay(&self, r: usize, x: &[f32]) {
        let c = self.cols;
        assert!(x.len() == c && (r + 1) * c <= 32 * self.whole.len(), "a row of {c} numbers");
        lay(x.as_ptr(), c / 256, &self.order.places(), (self.whole.as_ptr() as *mut i16).add(r * c), self.factor.as_ptr().add(r * c / 256) as *mut f32, self.sums.as_ptr().add(r * c / 32) as *mut f32);
    }

    pub fn row(&self, r: usize) -> Input {
        let c = self.cols;
        assert!((r + 1) * c <= 32 * self.whole.len());
        // Safety: inside the three.
        unsafe { Input { whole: (self.whole.as_ptr() as *const i16).add(r * c), factor: self.factor.as_ptr().add(r * c / 256), sums: self.sums.as_ptr().add(r * c / 32) } }
    }
}

/// `runs` runs of 256 numbers as whole numbers, each 128 of them at `places`, each run's factor and the sums of its eight 32.
#[target_feature(enable = "avx2,fma")]
unsafe fn lay(x: *const f32, runs: usize, places: &[u8; 128], whole: *mut i16, factor: *mut f32, sums: *mut f32) {
    let sign = _mm256_set1_ps(-0.0);
    for b in 0..runs {
        let (x, whole) = (x.add(256 * b), whole.add(256 * b));
        let mut most = [_mm256_setzero_ps(); 4];
        for i in 0..32 {
            most[i % 4] = _mm256_max_ps(most[i % 4], _mm256_andnot_ps(sign, _mm256_loadu_ps(x.add(8 * i))));
        }
        let most = _mm256_max_ps(_mm256_max_ps(most[0], most[1]), _mm256_max_ps(most[2], most[3]));
        let most = _mm_max_ps(_mm256_castps256_ps128(most), _mm256_extractf128_ps::<1>(most));
        let most = _mm_max_ps(most, _mm_movehl_ps(most, most));
        let most = _mm_cvtss_f32(_mm_max_ss(most, _mm_shuffle_ps::<0b01>(most, most)));
        // A run of nothing but zeros, or of numbers whose quotient f32 has not, is zeros.
        let (to, back) = if most > 1e-30 { (MOST / most, most / MOST) } else { (0.0, 0.0) };
        *factor.add(b) = back;
        let to = _mm256_set1_ps(to);
        let (mut of, mut plain) = ([_mm256_setzero_ps(); 8], [0i16; 256]);
        for (s, of) in of.iter_mut().enumerate() {
            let at = x.add(32 * s);
            let v = [_mm256_loadu_ps(at), _mm256_loadu_ps(at.add(8)), _mm256_loadu_ps(at.add(16)), _mm256_loadu_ps(at.add(24))];
            for half in 0..2 {
                let (a, b) = (_mm256_cvtps_epi32(_mm256_mul_ps(v[2 * half], to)), _mm256_cvtps_epi32(_mm256_mul_ps(v[2 * half + 1], to)));
                _mm256_storeu_si256(plain.as_mut_ptr().add(32 * s + 16 * half) as *mut __m256i, _mm256_permute4x64_epi64::<0xd8>(_mm256_packs_epi32(a, b)));
            }
            *of = _mm256_add_ps(_mm256_add_ps(v[0], v[1]), _mm256_add_ps(v[2], v[3]));
        }
        for half in 0..2 {
            for (i, &at) in places.iter().enumerate() {
                *whole.add(128 * half + i) = *plain.get_unchecked(128 * half + at as usize);
            }
        }
        // Each of the eight added up within itself, all at once.
        let low = _mm256_hadd_ps(_mm256_hadd_ps(of[0], of[1]), _mm256_hadd_ps(of[2], of[3]));
        let high = _mm256_hadd_ps(_mm256_hadd_ps(of[4], of[5]), _mm256_hadd_ps(of[6], of[7]));
        let eight = _mm256_add_ps(_mm256_permute2f128_ps::<0x20>(low, high), _mm256_permute2f128_ps::<0x31>(low, high));
        _mm256_storeu_ps(sums.add(8 * b), eight);
    }
}

/// What a block's header gives: d, the scales of its sub-blocks as whole numbers times 128, and with a minimum what each of the eight multiplies its inputs' sum by.
#[derive(Clone, Copy)]
struct Head {
    d: f32,
    scales: __m256i,
    less: __m256,
}

/// A packing's weights as whole numbers. A vector of codes stays a vector of signed bytes; its even bytes and its odd ones, each moved to the top of its 16 bits, are
/// multiplied by the scale times 128, of which vpmulhrsw keeps what lies above 15 bits, code times scale, exactly (`both`). So no byte is widened, which only two of a
/// core's four vector units do. What comes out is in that order, and the inputs are laid in it (`Order`).
trait Whole {
    const BYTES: usize;
    /// Whether they have a minimum (`Head::less`).
    const LESS: bool;
    /// Safety: p points to a block, and the CPU has AVX2, FMA and F16C.
    unsafe fn head(p: *const u8) -> Head;
    /// Of half H of the block, 128 weights: the low nibbles' codes and the high ones', and the scales of each. Safety: as `head`, and the CPU has AVX-512 F and BW.
    unsafe fn half<const H: usize>(p: *const u8, head: &Head) -> [(__m512i, __m512i); 2];
    /// The same of quarter C, 64 weights, on AVX2. Safety: as `head`.
    unsafe fn quarter<const C: usize>(p: *const u8, head: &Head) -> [(__m256i, __m256i); 2];
}

/// The products of a vector of codes with their scales: the even bytes', then the odd ones'. (Of `_mm512_mulhi_epi16` and scales times 256, the same numbers, the compiler
/// made products of 32 bits where it knew that no scale is negative.)
#[inline(always)]
unsafe fn both((codes, scales): (__m512i, __m512i)) -> [__m512i; 2] {
    let odd = _mm512_and_si512(codes, _mm512_set1_epi16(-256));
    [_mm512_mulhrs_epi16(_mm512_slli_epi16::<8>(codes), scales), _mm512_mulhrs_epi16(odd, scales)]
}

/// `both` on AVX2.
#[inline(always)]
unsafe fn both8((codes, scales): (__m256i, __m256i)) -> [__m256i; 2] {
    let odd = _mm256_and_si256(codes, _mm256_set1_epi16(-256));
    [_mm256_mulhrs_epi16(_mm256_slli_epi16::<8>(codes), scales), _mm256_mulhrs_epi16(odd, scales)]
}

/// A vector whose four runs of eight 16-bit numbers are these four of the scales each.
#[inline(always)]
unsafe fn four_of(scales: __m256i, a: i16, b: i16, c: i16, d: i16) -> __m512i {
    let at = _mm512_set_epi16(d, d, d, d, d, d, d, d, c, c, c, c, c, c, c, c, b, b, b, b, b, b, b, b, a, a, a, a, a, a, a, a);
    _mm512_permutexvar_epi16(at, _mm512_castsi256_si512(scales))
}

/// The same of two, on AVX2, from the scales in memory.
#[inline(always)]
unsafe fn two_of(scales: &__m256i, a: usize, b: usize) -> __m256i {
    let at = scales as *const __m256i as *const i16;
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(_mm_set1_epi16(*at.add(a))), _mm_set1_epi16(*at.add(b)))
}

/// The low four bits of every byte, and the high four.
#[inline(always)]
unsafe fn nibbles(p: *const u8) -> [__m512i; 2] {
    let (q, four) = (_mm512_loadu_si512(p as *const _), _mm512_set1_epi8(0x0f));
    [_mm512_and_si512(q, four), _mm512_and_si512(_mm512_srli_epi16::<4>(q), four)]
}

/// `nibbles` on AVX2.
#[inline(always)]
unsafe fn nibbles8(p: *const u8) -> [__m256i; 2] {
    let (q, four) = (_mm256_loadu_si256(p as *const __m256i), _mm256_set1_epi8(0x0f));
    [_mm256_and_si256(q, four), _mm256_and_si256(_mm256_srli_epi16::<4>(q), four)]
}

/// The head of Q4_K's blocks and Q5_K's, whose codes' middle is `middle`.
#[inline(always)]
unsafe fn head_k4(p: *const u8, middle: f32) -> Head {
    let dm = _mm_cvtph_ps(_mm_cvtsi32_si128((p as *const i32).read_unaligned())); // d, dmin, 0, 0
    let (d, min) = (_mm_cvtss_f32(dm), _mm_cvtss_f32(_mm_movehdup_ps(dm)));
    let word = |at: usize| (p.add(4 + at) as *const u32).read_unaligned();
    let (a, b, c) = (word(0), word(4), word(8));
    // As kquants.rs `Four::head` takes them apart: the eight scales, then the eight minimums.
    let unpacked = [a & 0x3f3f_3f3f, (c & 0x0f0f_0f0f) | ((a >> 6) & 0x0303_0303) << 4, b & 0x3f3f_3f3f, ((c >> 4) & 0x0f0f_0f0f) | ((b >> 6) & 0x0303_0303) << 4];
    let bytes = _mm_loadu_si128(unpacked.as_ptr() as *const __m128i);
    let floats = |q: __m128i| _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q));
    let less = _mm256_fmsub_ps(_mm256_set1_ps(middle * d), floats(bytes), _mm256_mul_ps(_mm256_set1_ps(min), floats(_mm_unpackhi_epi64(bytes, bytes))));
    Head { d, scales: _mm256_slli_epi16::<7>(_mm256_cvtepu8_epi16(bytes)), less }
}

impl Whole for Four {
    const BYTES: usize = 144;
    const LESS: bool = true;

    #[inline(always)]
    unsafe fn head(p: *const u8) -> Head {
        head_k4(p, 8.0)
    }

    /// Bytes 64H to 64H + 63: chunks 2H and 2H + 1, each one's low nibbles its first sub-block and the high ones its second.
    #[inline(always)]
    unsafe fn half<const H: usize>(p: *const u8, head: &Head) -> [(__m512i, __m512i); 2] {
        let ([low, high], eight) = (nibbles(p.add(16 + 64 * H)), _mm512_set1_epi8(8));
        let s = 4 * H as i16;
        [(_mm512_sub_epi8(low, eight), four_of(head.scales, s, s, s + 2, s + 2)), (_mm512_sub_epi8(high, eight), four_of(head.scales, s + 1, s + 1, s + 3, s + 3))]
    }

    #[inline(always)]
    unsafe fn quarter<const C: usize>(p: *const u8, head: &Head) -> [(__m256i, __m256i); 2] {
        let ([low, high], eight) = (nibbles8(p.add(16 + 32 * C)), _mm256_set1_epi8(8));
        [(_mm256_sub_epi8(low, eight), two_of(&head.scales, 2 * C, 2 * C)), (_mm256_sub_epi8(high, eight), two_of(&head.scales, 2 * C + 1, 2 * C + 1))]
    }
}

impl Whole for Five {
    const BYTES: usize = 176;
    const LESS: bool = true;

    #[inline(always)]
    unsafe fn head(p: *const u8) -> Head {
        head_k4(p, 16.0)
    }

    /// Q4_K's with the fifth bits, bit 2c of byte l of qh for the low nibble of byte l of chunk c and bit 2c + 1 for the high one: a code less 16 is its nibble where the
    /// bit is set, and the nibble with the byte's four high bits where it is not.
    #[inline(always)]
    unsafe fn half<const H: usize>(p: *const u8, head: &Head) -> [(__m512i, __m512i); 2] {
        let [low, high] = nibbles(p.add(48 + 64 * H));
        let h = _mm512_broadcast_i64x4(_mm256_loadu_si256(p.add(16) as *const __m256i));
        let bit = |chunk: usize, more: usize| _mm256_set1_epi8((1u8 << (2 * (2 * H + chunk) + more)) as i8);
        let bits = |more: usize| _mm512_inserti64x4::<1>(_mm512_castsi256_si512(bit(0, more)), bit(1, more));
        let less = _mm512_set1_epi8(0xf0u8 as i8);
        let low = _mm512_or_si512(low, _mm512_maskz_mov_epi8(_mm512_testn_epi8_mask(h, bits(0)), less));
        let high = _mm512_or_si512(high, _mm512_maskz_mov_epi8(_mm512_testn_epi8_mask(h, bits(1)), less));
        let s = 4 * H as i16;
        [(low, four_of(head.scales, s, s, s + 2, s + 2)), (high, four_of(head.scales, s + 1, s + 1, s + 3, s + 3))]
    }

    #[inline(always)]
    unsafe fn quarter<const C: usize>(p: *const u8, head: &Head) -> [(__m256i, __m256i); 2] {
        let [low, high] = nibbles8(p.add(48 + 32 * C));
        let (h, less, none) = (_mm256_loadu_si256(p.add(16) as *const __m256i), _mm256_set1_epi8(0xf0u8 as i8), _mm256_setzero_si256());
        let clear = |more: usize| _mm256_cmpeq_epi8(_mm256_and_si256(h, _mm256_set1_epi8((1u8 << (2 * C + more)) as i8)), none);
        let (low, high) = (_mm256_or_si256(low, _mm256_and_si256(clear(0), less)), _mm256_or_si256(high, _mm256_and_si256(clear(1), less)));
        [(low, two_of(&head.scales, 2 * C, 2 * C)), (high, two_of(&head.scales, 2 * C + 1, 2 * C + 1))]
    }
}

impl Whole for Six {
    const BYTES: usize = 210;
    const LESS: bool = false;

    #[inline(always)]
    unsafe fn head(p: *const u8) -> Head {
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((p.add(208) as *const u16).read_unaligned() as i32)));
        Head { d, scales: _mm256_slli_epi16::<7>(_mm256_cvtepi8_epi16(_mm_loadu_si128(p.add(192) as *const __m128i))), less: _mm256_setzero_ps() }
    }

    /// The half's 64 bytes of ql, the low nibbles its first two quarters and the high ones its last two, quarter q's with bits 2q and 2q + 1 of its 32 bytes of qh.
    /// Shifts of 16 bits bring other bytes' bits only where the masks take none.
    #[inline(always)]
    unsafe fn half<const H: usize>(p: *const u8, head: &Head) -> [(__m512i, __m512i); 2] {
        let q = _mm512_loadu_si512(p.add(64 * H) as *const _);
        let h = _mm512_broadcast_i64x4(_mm256_loadu_si256(p.add(128 + 32 * H) as *const __m256i));
        let by = |first: i16, last: i16| _mm512_inserti64x4::<1>(_mm512_castsi256_si512(_mm256_set1_epi16(first)), _mm256_set1_epi16(last));
        let (four, six, middle) = (_mm512_set1_epi8(0x0f), _mm512_set1_epi8(0x3f), _mm512_set1_epi8(32));
        // Where `four` is set the nibble's bits, elsewhere the others'.
        let code = |nibble: __m512i, two: __m512i| _mm512_sub_epi8(_mm512_and_si512(_mm512_ternarylogic_epi32::<0xca>(four, nibble, two), six), middle);
        let g = 8 * H as i16;
        [
            (code(q, _mm512_sllv_epi16(h, by(4, 2))), four_of(head.scales, g, g + 1, g + 2, g + 3)),
            (code(_mm512_srli_epi16::<4>(q), _mm512_srlv_epi16(h, by(0, 2))), four_of(head.scales, g + 4, g + 5, g + 6, g + 7)),
        ]
    }

    #[inline(always)]
    unsafe fn quarter<const C: usize>(p: *const u8, head: &Head) -> [(__m256i, __m256i); 2] {
        let (n, part) = (C / 2, C % 2);
        let [low, high] = nibbles8(p.add(64 * n + 32 * part));
        let h = _mm256_loadu_si256(p.add(128 + 32 * n) as *const __m256i);
        let (first, last) = if part == 0 { (_mm256_slli_epi16::<4>(h), h) } else { (_mm256_slli_epi16::<2>(h), _mm256_srli_epi16::<2>(h)) };
        let code = |nibble: __m256i, two: __m256i| _mm256_sub_epi8(_mm256_or_si256(nibble, _mm256_and_si256(two, _mm256_set1_epi8(0x30))), _mm256_set1_epi8(32));
        let g = 8 * n + 2 * part;
        [(code(low, first), two_of(&head.scales, g, g + 1)), (code(high, last), two_of(&head.scales, g + 4, g + 5))]
    }
}

impl Whole for Xs {
    const BYTES: usize = 136;
    const LESS: bool = false;

    #[inline(always)]
    unsafe fn head(p: *const u8) -> Head {
        let d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((p as *const u16).read_unaligned() as i32)));
        // kquants.rs `Xs::head`'s scales.
        let (high, low) = ((p.add(2) as *const u16).read_unaligned() as i32, (p.add(4) as *const u32).read_unaligned() as i32);
        let four = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(low), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)), _mm256_set1_epi32(15));
        let two = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(high), _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)), _mm256_set1_epi32(3));
        let scale = _mm256_slli_epi32::<7>(_mm256_sub_epi32(_mm256_or_si256(four, _mm256_slli_epi32::<4>(two)), _mm256_set1_epi32(32)));
        Head { d, scales: _mm256_castsi128_si256(_mm_packs_epi32(_mm256_castsi256_si128(scale), _mm256_extracti128_si256::<1>(scale))), less: _mm256_setzero_ps() }
    }

    /// Sub-blocks 4H to 4H + 3 of 16 bytes, each one's low nibbles its first 16 weights and the high ones its last.
    #[inline(always)]
    unsafe fn half<const H: usize>(p: *const u8, head: &Head) -> [(__m512i, __m512i); 2] {
        let [low, high] = nibbles(p.add(8 + 64 * H));
        let levels = _mm512_broadcast_i32x4(_mm_loadu_si128(LEVELS8.as_ptr() as *const __m128i));
        let s = 4 * H as i16;
        let scales = four_of(head.scales, s, s + 1, s + 2, s + 3);
        [(_mm512_shuffle_epi8(levels, low), scales), (_mm512_shuffle_epi8(levels, high), scales)]
    }

    #[inline(always)]
    unsafe fn quarter<const C: usize>(p: *const u8, head: &Head) -> [(__m256i, __m256i); 2] {
        let [low, high] = nibbles8(p.add(8 + 32 * C));
        let levels = _mm256_broadcastsi128_si256(_mm_loadu_si128(LEVELS8.as_ptr() as *const __m128i));
        let scales = two_of(&head.scales, 2 * C, 2 * C + 1);
        [(_mm256_shuffle_epi8(levels, low), scales), (_mm256_shuffle_epi8(levels, high), scales)]
    }
}

/// acc plus the products of w and x, two in each lane of 32 bits.
#[inline(always)]
unsafe fn dot<const VNNI: bool>(acc: __m512i, w: __m512i, x: *const i16) -> __m512i {
    match VNNI {
        true => dpwssd(acc, w, x),
        false => _mm512_add_epi32(acc, _mm512_madd_epi16(w, _mm512_loadu_si512(x as *const _))),
    }
}

/// vpdpwssd, written out: of `_mm512_dpwssd_epi32` the compiler makes vpmaddwd and an addition, two instructions for one.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn dpwssd(mut acc: __m512i, w: __m512i, x: *const i16) -> __m512i {
    std::arch::asm!("vpdpwssd {acc}, {w}, zmmword ptr [{x}]", acc = inout(zmm_reg) acc, w = in(zmm_reg) w, x = in(reg) x, options(pure, readonly, nostack, preserves_flags));
    acc
}

/// Half H of a block of each of R rows into each vector's 16 whole sums.
#[inline(always)]
unsafe fn add<K: Whole, const H: usize, const G: usize, const R: usize, const VNNI: bool>(acc: &mut [[__m512i; G]; R], p: &[*const u8; R], head: &[Head; R], x: &[*const i16; G]) {
    for k in 0..R {
        let of = K::half::<H>(p[k], &head[k]);
        for high in 0..2 {
            let w = both(of[high]);
            for odd in 0..2 {
                for i in 0..G {
                    acc[k][i] = dot::<VNNI>(acc[k][i], w[odd], x[i].add(128 * H + 64 * high + 32 * odd));
                }
            }
        }
    }
}

/// Rows a group: their partial sums lie in the core's first cache beside a tile of the vectors, 96 bytes a row and vector.
const ROWS: usize = 8;

/// Blocks `blocks` of rows r to r + R into their partial sums, 16 of the blocks' (`whole`) and eight of the minimums' (`less`), each block decoded once for the G
/// vectors. Each block's bytes `ahead` on are asked for, where this step's rows are read next.
#[inline(always)]
unsafe fn span<K: Whole, const G: usize, const R: usize, const VNNI: bool>(whole: &mut [[__m512; G]], less: &mut [[__m256; G]], w: *const u8, row: usize, r: usize, blocks: std::ops::Range<usize>, ahead: usize, x: &[Input; G]) {
    let (mut a, mut l) = ([[_mm512_setzero_ps(); G]; R], [[_mm256_setzero_ps(); G]; R]);
    for k in 0..R {
        a[k] = whole[k];
        l[k] = less[k];
    }
    for b in blocks {
        let (mut p, mut head) = ([std::ptr::null(); R], [Head { d: 0.0, scales: _mm256_setzero_si256(), less: _mm256_setzero_ps() }; R]);
        for k in 0..R {
            p[k] = w.add((r + k) * row + b * K::BYTES);
            for line in (0..K::BYTES).step_by(64) {
                _mm_prefetch::<_MM_HINT_T0>(p[k].wrapping_add(ahead + line) as *const i8);
            }
            head[k] = K::head(p[k]);
        }
        let mut from = [std::ptr::null(); G];
        for i in 0..G {
            from[i] = x[i].whole.add(256 * b);
        }
        let mut sums = [[_mm512_setzero_si512(); G]; R];
        add::<K, 0, G, R, VNNI>(&mut sums, &p, &head, &from);
        add::<K, 1, G, R, VNNI>(&mut sums, &p, &head, &from);
        for k in 0..R {
            for i in 0..G {
                a[k][i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sums[k][i]), _mm512_set1_ps(head[k].d * *x[i].factor.add(b)), a[k][i]);
                if K::LESS {
                    l[k][i] = _mm256_fmadd_ps(head[k].less, _mm256_loadu_ps(x[i].sums.add(8 * b)), l[k][i]);
                }
            }
        }
    }
    for k in 0..R {
        whole[k] = a[k];
        less[k] = l[k];
    }
}

/// Every row of W for G vectors: groups of ROWS rows over tiles of the columns (kquants.rs `tiled`), R rows at a time.
#[inline(always)]
unsafe fn rows<K: Whole, const G: usize, const R: usize, const VNNI: bool>(w: &[u8], cols: usize, xs: &[Input; G], ys: &mut [&mut [f32]]) {
    let (n, blocks, row) = (ys[0].len(), cols / 256, cols / 256 * K::BYTES);
    let tile = tile(G).min(blocks);
    let (mut whole, mut less) = ([[_mm512_setzero_ps(); G]; ROWS], [[_mm256_setzero_ps(); G]; ROWS]);
    for first in (0..n).step_by(ROWS) {
        let m = ROWS.min(n - first);
        whole.fill([_mm512_setzero_ps(); G]);
        less.fill([_mm256_setzero_ps(); G]);
        for t in (0..blocks).step_by(tile) {
            let end = (t + tile).min(blocks);
            let ahead = on::<K>(t, end, blocks, tile, m * row, first + m < n);
            let mut k = 0;
            while k + R <= m {
                span::<K, G, R, VNNI>(&mut whole[k..], &mut less[k..], w.as_ptr(), row, first + k, t..end, ahead, xs);
                k += R;
            }
            while k < m {
                span::<K, G, 1, VNNI>(&mut whole[k..], &mut less[k..], w.as_ptr(), row, first + k, t..end, ahead, xs);
                k += 1;
            }
        }
        for k in 0..m {
            for i in 0..G {
                let y = fold(whole[k][i]);
                ys[i][first + k] = if K::LESS { y + eight(less[k][i]) } else { y };
            }
        }
    }
}

/// kquants.rs `ahead`: how far on the same step reads next.
#[inline(always)]
fn on<K: Whole>(t: usize, end: usize, blocks: usize, tile: usize, bytes: usize, more: bool) -> usize {
    match (end < blocks, more) {
        (true, _) => tile * K::BYTES,
        (false, true) => bytes - t * K::BYTES,
        (false, false) => 0,
    }
}

/// Blocks of the vectors in a tile, 512 bytes each.
const TILE: usize = 16;
/// Blocks of a tile for so many vectors.
#[inline(always)]
const fn tile(vectors: usize) -> usize {
    let blocks = TILE / vectors;
    if blocks == 0 { 1 } else { blocks }
}

/// Eight partial sums added up, as `fold` goes on once it has eight.
#[inline(always)]
unsafe fn eight(a: __m256) -> f32 {
    let b = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
    let c = _mm_add_ps(b, _mm_movehl_ps(b, b));
    _mm_cvtss_f32(_mm_add_ss(c, _mm_shuffle_ps::<0b01>(c, c)))
}

#[target_feature(enable = "avx512f,avx512bw,avx512vnni,avx2,fma,f16c")]
unsafe fn with_vnni<K: Whole, const G: usize, const R: usize>(w: &[u8], cols: usize, xs: &[Input; G], ys: &mut [&mut [f32]]) {
    rows::<K, G, R, true>(w, cols, xs, ys)
}

#[target_feature(enable = "avx512f,avx512bw,avx2,fma,f16c")]
unsafe fn without<K: Whole, const G: usize, const R: usize>(w: &[u8], cols: usize, xs: &[Input; G], ys: &mut [&mut [f32]]) {
    rows::<K, G, R, false>(w, cols, xs, ys)
}

/// `rows` on AVX2, a row at a time: lanes 0 to 7 of its 16 from the first 16 weights of every 32, lanes 8 to 15 from the others, as vpdpwssd has them.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn rows8<K: Whole, const G: usize>(w: &[u8], cols: usize, xs: &[Input; G], ys: &mut [&mut [f32]]) {
    let (n, blocks, row) = (ys[0].len(), cols / 256, cols / 256 * K::BYTES);
    let tile = tile(G).min(blocks);
    let (mut whole, mut less) = ([[[_mm256_setzero_ps(); 2]; G]; ROWS], [[_mm256_setzero_ps(); G]; ROWS]);
    for first in (0..n).step_by(ROWS) {
        let m = ROWS.min(n - first);
        whole.fill([[_mm256_setzero_ps(); 2]; G]);
        less.fill([_mm256_setzero_ps(); G]);
        for t in (0..blocks).step_by(tile) {
            let end = (t + tile).min(blocks);
            let ahead = on::<K>(t, end, blocks, tile, m * row, first + m < n);
            for k in 0..m {
                let (mut a, mut l) = (whole[k], less[k]);
                for b in t..end {
                    let p = w.as_ptr().add((first + k) * row + b * K::BYTES);
                    for line in (0..K::BYTES).step_by(64) {
                        _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(ahead + line) as *const i8);
                    }
                    let head = K::head(p);
                    let mut sums = [[_mm256_setzero_si256(); 2]; G];
                    chunk8::<K, 0, G>(&mut sums, p, &head, xs, 256 * b);
                    chunk8::<K, 1, G>(&mut sums, p, &head, xs, 256 * b);
                    chunk8::<K, 2, G>(&mut sums, p, &head, xs, 256 * b);
                    chunk8::<K, 3, G>(&mut sums, p, &head, xs, 256 * b);
                    for i in 0..G {
                        let by = _mm256_set1_ps(head.d * *xs[i].factor.add(b));
                        for half in 0..2 {
                            a[i][half] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums[i][half]), by, a[i][half]);
                        }
                        if K::LESS {
                            l[i] = _mm256_fmadd_ps(head.less, _mm256_loadu_ps(xs[i].sums.add(8 * b)), l[i]);
                        }
                    }
                }
                (whole[k], less[k]) = (a, l);
            }
        }
        for k in 0..m {
            for i in 0..G {
                let y = fold8(whole[k][i][0], whole[k][i][1]);
                ys[i][first + k] = if K::LESS { y + eight(less[k][i]) } else { y };
            }
        }
    }
}

/// `add` on AVX2 for one row, a quarter of the block.
#[inline(always)]
unsafe fn chunk8<K: Whole, const C: usize, const G: usize>(sums: &mut [[__m256i; 2]; G], p: *const u8, head: &Head, x: &[Input; G], at: usize) {
    let of = K::quarter::<C>(p, head);
    for high in 0..2 {
        let w = both8(of[high]);
        for odd in 0..2 {
            for i in 0..G {
                let x = _mm256_loadu_si256(x[i].whole.add(at + 64 * C + 32 * high + 16 * odd) as *const __m256i);
                sums[i][odd] = _mm256_add_epi32(sums[i][odd], _mm256_madd_epi16(w[odd], x));
            }
        }
    }
}

/// Whether the CPU multiplies and adds pairs of 16-bit whole numbers in one instruction.
fn vnni() -> bool {
    static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS.get_or_init(|| is_x86_feature_detected!("avx512vnni"))
}

/// The vectors a block is decoded for at most.
const MOST_AT_ONCE: usize = 5;

fn on_path<K: Whole>(path: Simd, vnni: bool, w: &[u8], cols: usize, xs: &[Input], ys: &mut [&mut [f32]]) {
    assert!(path != Simd::Scalar && xs.len() == ys.len() && ys.iter().all(|y| y.len() * cols / 256 * K::BYTES == w.len()), "packed matrix and vectors do not fit");
    let runs = xs.len().div_ceil(MOST_AT_ONCE);
    let (mut xs, mut ys) = (xs, ys);
    for run in 0..runs {
        let size = xs.len() / (runs - run); // the longer runs last
        let (now, rest) = xs.split_at(size);
        let (out, left) = std::mem::take(&mut ys).split_at_mut(size);
        (xs, ys) = (rest, left);
        // Safety: the CPU has the path's instructions, and the sizes were checked.
        unsafe {
            by_vectors!(size, G => {
                let x: &[Input; G] = now.try_into().expect("as many vectors");
                match (path, vnni, G) {
                    (Simd::Avx2, ..) => rows8::<K, G>(w, cols, x, out),
                    (_, true, 1) => with_vnni::<K, G, 4>(w, cols, x, out),
                    (_, true, 2..=3) => with_vnni::<K, G, 2>(w, cols, x, out),
                    (_, true, _) => with_vnni::<K, G, 1>(w, cols, x, out),
                    (_, false, 1) => without::<K, G, 4>(w, cols, x, out),
                    (_, false, 2..=3) => without::<K, G, 2>(w, cols, x, out),
                    (_, false, _) => without::<K, G, 1>(w, cols, x, out),
                }
            })
        }
    }
}

fn many_on(kq: Kq, path: Simd, vnni: bool, w: &[u8], cols: usize, xs: &[Input], ys: &mut [&mut [f32]]) {
    match kq {
        Kq::Q4k => on_path::<Four>(path, vnni, w, cols, xs, ys),
        Kq::Q5k => on_path::<Five>(path, vnni, w, cols, xs, ys),
        Kq::Q6k => on_path::<Six>(path, vnni, w, cols, xs, ys),
        Kq::Iq4xs => on_path::<Xs>(path, vnni, w, cols, xs, ys),
        _ => unreachable!("a packing without whole numbers here (`takes`)"),
    }
}

/// ys[i] = W xs[i], near `Kq::gemv_many`'s.
pub fn many(kq: Kq, w: &[u8], cols: usize, xs: &[Input], ys: &mut [&mut [f32]]) {
    many_on(kq, simd(), vnni(), w, cols, xs, ys)
}

/// gate[i] = silu(gate[i]) up[i], silu(g) = g / (1 + exp(-g)), e to a power by a polynomial (some 1e-7 of its value off).
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn silu(gate: &mut [f32], up: &[f32]) {
    assert!(gate.len() == up.len());
    let whole = gate.len() / 8 * 8;
    let set = |v: f32| _mm256_set1_ps(v);
    for i in (0..whole).step_by(8) {
        let (g, u) = (_mm256_loadu_ps(gate.as_ptr().add(i)), _mm256_loadu_ps(up.as_ptr().add(i)));
        // exp(-g) = 2^k e^r, |r| <= ln 2 / 2; past 87 it is so large, or so small, that the quotient does not change.
        let x = _mm256_max_ps(_mm256_min_ps(_mm256_sub_ps(_mm256_setzero_ps(), g), set(87.0)), set(-87.0));
        let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(x, set(std::f32::consts::LOG2_E)));
        let r = _mm256_fnmadd_ps(k, set(-2.121_944_4e-4), _mm256_fnmadd_ps(k, set(0.693_359_4), x));
        let mut p = set(1.0 / 720.0);
        for c in [1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
            p = _mm256_fmadd_ps(p, r, set(c));
        }
        let two = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127))));
        let silu = _mm256_div_ps(g, _mm256_fmadd_ps(p, two, set(1.0)));
        _mm256_storeu_ps(gate.as_mut_ptr().add(i), _mm256_mul_ps(silu, u));
    }
    for i in whole..gate.len() {
        gate[i] = gate[i] / (1.0 + (-gate[i]).exp()) * up[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kquants::tests::{random, random_blocks};

    fn inputs(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
        let mut next = random(seed);
        // As a layer's: most of one size, a few many times as large, a run of zeros.
        (0..rows * cols).map(|i| ((next() % 20_001) as f32 / 10_000.0 - 1.0) * if next() % 700 == 0 { 40.0 } else { 1.0 } * if i % (7 * 256) < 256 && i % 5 != 9 && i / 1792 % 11 == 3 { 0.0 } else { 1.0 }).collect()
    }

    fn laid(x: &[f32], cols: usize, order: Order) -> Laid {
        let mut l = Laid::default();
        l.room(x.len() / cols, cols, order);
        x.chunks_exact(cols).enumerate().for_each(|(r, x)| unsafe { l.lay(r, x) });
        l
    }

    #[test]
    fn an_order_has_every_place_once() {
        for path in [Simd::Avx2, Simd::Avx512] {
            for kq in Kq::DENSE {
                let mut places = order_on(kq, path).places().to_vec();
                places.sort();
                assert!(places.iter().enumerate().all(|(i, &p)| i == p as usize), "{kq:?} {path:?}");
            }
        }
    }

    /// Every packing's products are within the inputs' rounding of the true sums, and any number of vectors at once gives a path's bits.
    #[test]
    fn whole_products_are_near_and_alike_at_any_number_of_vectors() {
        let mut paths = vec![(Simd::Avx2, false)];
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            paths.push((Simd::Avx512, false));
            if vnni() {
                paths.push((Simd::Avx512, true));
            }
        }
        for (k, kq) in Kq::ALL.into_iter().filter(|&kq| takes(kq)).enumerate() {
            for (cols, rows) in [(2048, 37), (512, 130), (256, 5)] {
                let w = random_blocks(kq, rows * cols / 256, 11 + k as u64);
                let x = inputs(19, cols, 5 + k as u64);
                for &(path, vnni) in &paths {
                    let l = laid(&x, cols, order_on(kq, path));
                    let mut first: Option<Vec<u32>> = None;
                    for at_once in [1, 2, 3, 5, 8, 19] {
                        let mut out = vec![0f32; 19 * rows];
                        let xs: Vec<Input> = (0..19).map(|r| l.row(r)).collect();
                        let mut ys: Vec<&mut [f32]> = out.chunks_exact_mut(rows).collect();
                        for (xs, ys) in xs.chunks(at_once).zip(ys.chunks_mut(at_once)) {
                            many_on(kq, path, vnni, &w, cols, xs, ys);
                        }
                        let bits: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();
                        match &first {
                            None => first = Some(bits),
                            Some(first) => assert!(*first == bits, "{kq:?} {cols} columns, {path:?} vnni {vnni}, {at_once} vectors at once"),
                        }
                    }
                    near(kq, &w, &x, cols, rows, &first.expect("a path"));
                }
            }
        }
    }

    /// `got` ([vector][row], as bits) against the true sums and the most the rounding can make of each: half a whole number an input, its weight from the codes' middle.
    fn near(kq: Kq, w: &[u8], x: &[f32], cols: usize, rows: usize, got: &[u32]) {
        let mut weights = vec![0f32; cols];
        for r in 0..rows {
            kq.dequantize(&w[r * kq.row_bytes(cols)..][..kq.row_bytes(cols)], &mut weights);
            for v in 0..19 {
                let (mut sum, mut size, mut most) = (0f64, 0f64, 0f64);
                for b in 0..cols / 256 {
                    let (w, x) = (&weights[256 * b..][..256], &x[v * cols + 256 * b..][..256]);
                    let half = x.iter().fold(0f32, |m, x| m.max(x.abs())) as f64 / 32767.0 / 2.0;
                    for s in 0..8 {
                        let of = &w[32 * s..][..32];
                        // Within twice the sub-block's spread of its middle, whatever the packing.
                        let (low, high) = of.iter().fold((f32::MAX, f32::MIN), |(l, h), w| (l.min(*w), h.max(*w)));
                        let far = if matches!(kq, Kq::Q4k | Kq::Q5k) { 2.0 * (high - low) as f64 } else { low.abs().max(high.abs()) as f64 };
                        most += 32.0 * far * half;
                    }
                    for (w, x) in w.iter().zip(x) {
                        (sum, size) = (sum + *w as f64 * *x as f64, size + (*w as f64 * *x as f64).abs());
                    }
                }
                let y = f32::from_bits(got[v * rows + r]) as f64;
                assert!((y - sum).abs() <= most + 2e-6 * size + 1e-12, "{kq:?} {cols} columns, row {r}, vector {v}: {y} for {sum}, {most} allowed of {size}");
            }
        }
    }

    #[test]
    fn whole_experts_are_near_the_exact_ones() {
        let (cols, ff, rows) = (512, 256, 23);
        let x = inputs(rows, cols, 3);
        for kinds in [[Kq::Q4k, Kq::Q4k, Kq::Q6k], [Kq::Iq4xs, Kq::Iq4xs, Kq::Q5k], [Kq::Q5k, Kq::Q5k, Kq::Iq4xs], [Kq::Q6k, Kq::Q6k, Kq::Q4k]] {
            // Weights of a size, as a file's: the edge cases of random_blocks are the other test's.
            let matrices: Vec<[Vec<u8>; 3]> = (0..6)
                .map(|e| std::array::from_fn(|p| {
                    let mut m = random_blocks(kinds[p], if p == 2 { cols * ff / 256 } else { ff * cols / 256 }, 100 * e + p as u64);
                    let at = if kinds[p] == Kq::Q6k { 208 } else { 0 };
                    m.chunks_exact_mut(kinds[p].block_bytes()).for_each(|b| b[at..at + 2].copy_from_slice(&0x1400u16.to_le_bytes()));
                    m
                }))
                .collect();
            let jobs: Vec<Expert> = (0..6).map(|e| Expert { matrices: std::array::from_fn(|p| (&matrices[e][p][..], kinds[p])), rows: (0..rows).filter(|r| (r * 7 + e) % (e + 2) == 0).collect() }).collect();
            let (mut exact, mut near) = (Many::default(), Many { near: true, ..Default::default() });
            experts_many(cols, ff, &jobs, &x, &mut exact);
            experts_many(cols, ff, &jobs, &x, &mut near);
            let (mut off, mut all) = (0f64, 0f64);
            for (a, b) in exact.out.iter().zip(&near.out) {
                (off, all) = (off + (*a as f64 - *b as f64).powi(2), all + (*a as f64).powi(2));
            }
            assert!(all > 0.0 && (off / all).sqrt() < 1e-3, "{kinds:?}: {} of the outputs' size", (off / all).sqrt());
            assert!(exact.out.iter().zip(&near.out).any(|(a, b)| a != b), "other products");
        }
    }

    #[test]
    fn silu_by_a_polynomial() {
        let g: Vec<f32> = (0..4003).map(|i| (i as f32 - 2000.0) / 20.0).collect();
        let up: Vec<f32> = (0..4003).map(|i| 1.0 + (i % 7) as f32).collect();
        let mut got = g.clone();
        unsafe { silu(&mut got, &up) };
        for ((g, u), y) in g.iter().zip(&up).zip(&got) {
            let want = (*g as f64 / (1.0 + (-*g as f64).exp()) * *u as f64) as f32;
            assert!((y - want).abs() <= 1e-6 * want.abs() + 1e-30, "silu({g}) {u}: {y} for {want}");
        }
    }
}
