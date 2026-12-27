//! The packings of experts' weights, and their products on the CPU:
//!
//! IQ4_NL, qwen4exp's experts (ggml-quants.c, dequantize_row_iq4_nl): 32 weights in 18 bytes. An
//! fp16 scale d, then 16 bytes of two 4-bit codes each: the low nibbles are weights 0..15 of the
//! block, the high nibbles weights 16..31. weight = IQ4NL[code] * d. Its kernels take the block
//! by a trait (`Block`): its scale and its table of 16.
//!
//! Q8_0, the experts of qwen4exp's 8-bit file and of Qwen4-35B-A3B's (ggml-quants.c,
//! dequantize_row_q8_0): 32 weights in 34 bytes, an fp16 scale d, then 32 signed bytes, weight j
//! in byte j. weight = byte * d. No table of 16, so its products are kernels of their own
//! (`q8_many`), in the order of operations of the 4-bit ones; and it has no 3-bit form.
//!
//! And the 3-bit form of the experts RAM holds with `--small-ram` (lab/lossy.py's `levels8`, made for
//! IQ4_NL by lab/qwen4_lossy.py `table`): every code is replaced by the number of one of 8 levels fitted
//! per layer and matrix (`Levels`), and the block keeps its scale. 32 weights in 14 bytes: the scale, 8
//! bytes of the numbers' low two bits (weight i at bits 2i and 2i + 1 of a u64), 4 bytes of their high
//! bits (bit i of a u32). weight = level[number] * scale (results/archive/shrink.md).
//!
//! The products run with AVX-512 where the processor has it, else with AVX2, FMA and F16C, else
//! one weight at a time (`crate::simd`). The AVX2 kernels give the AVX-512 kernels' bits: each
//! keeps a vector's 16 lanes as two halves of 8, does to every lane what the AVX-512 kernel does
//! to it, and adds the 16 at the end in the AVX-512 reduction's order (`sum16`).
//!
//! And the layout the GPU reads packed weights in (`split`), and an fp16 to f32 (`half`).

use crate::simd::{simd, Simd};

/// IQ4_NL's levels (ggml-common.h, kvalues_iq4nl).
pub const IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// The packing of a matrix of experts.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Format {
    Iq4nl,
    Q8,
}

impl Format {
    /// The packing of a ggml tensor type, if it is one of these.
    pub fn of(typ: u32) -> Option<Format> {
        match typ {
            crate::gguf::IQ4_NL => Some(Format::Iq4nl),
            crate::gguf::Q8_0 => Some(Format::Q8),
            _ => None,
        }
    }

    /// Bytes of a block's scale: an fp16.
    pub const fn head(self) -> usize {
        2
    }

    /// Bytes of a block's weights: 32 codes of 4 bits, or 32 signed bytes.
    pub const fn body(self) -> usize {
        match self {
            Format::Iq4nl => 16,
            Format::Q8 => 32,
        }
    }

    /// Bytes of one packed row of `cols` weights.
    pub const fn row_bytes(self, cols: usize) -> usize {
        cols / 32 * (self.head() + self.body())
    }

    /// y = W x. W is y.len() packed rows of x.len() weights; x.len() must be a multiple of 32.
    pub fn gemv(self, w: &[u8], x: &[f32], y: &mut [f32]) {
        match self {
            Format::Iq4nl => gemv::<Nl>(w, x, y),
            Format::Q8 => q8_many(w, &[x], &mut [y]),
        }
    }

    /// `gemv` by the plain loop, without AVX-512: what a PC's kernel is checked against (rigprobe).
    pub fn gemv_plain(self, w: &[u8], x: &[f32], y: &mut [f32]) {
        match self {
            Format::Iq4nl => gemv_scalar::<Nl>(w, x, y),
            Format::Q8 => q8_scalar(w, x, y),
        }
    }

    /// ys[i] = W xs[i] for every i, each the same to the bit as `gemv`'s, with W read once for
    /// every 8 vectors; of IQ4_NL with AVX-512 where the rows are wide (the experts' gate and up),
    /// once for every 4, the columns in tiles (`tiled_avx512`, `TILES`).
    pub fn gemv_many(self, w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
        match self {
            Format::Iq4nl if simd() == Simd::Avx512 && tiles_on() && xs.first().is_some_and(|x| x.len() >= TILES.0) => gemv_tiled::<Nl>(w, xs, ys, TILES.1),
            Format::Iq4nl => gemv_many::<Nl>(w, xs, ys),
            Format::Q8 => q8_many(w, xs, ys),
        }
    }

    /// `gemv_many` of IQ4_NL with AVX-512 by a plan, for kbench: None, the kernel that passes
    /// over all of every vector for each row (8 vectors a decode); Some(plan), the columns in
    /// tiles (`Tiles`). Other formats, or a CPU without AVX-512, as `gemv_many`.
    pub fn gemv_many_by(self, w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]], plan: Option<Tiles>) {
        match (self, plan) {
            (Format::Iq4nl, Some(plan)) if simd() == Simd::Avx512 => gemv_tiled::<Nl>(w, xs, ys, plan),
            (Format::Iq4nl, None) => gemv_many::<Nl>(w, xs, ys),
            _ => self.gemv_many(w, xs, ys),
        }
    }

    /// Bytes of one row of `cols` weights in the 3-bit form (of the 4-bit packing).
    pub const fn row3_bytes(self, cols: usize) -> usize {
        cols / 32 * (self.head() + 12)
    }

    /// Packed blocks (`src`) into the 3-bit form (`dst`), each code replaced by `number[code]`.
    pub fn pack3(self, src: &[u8], number: &[u8; 16], dst: &mut [u8]) {
        match self {
            Format::Iq4nl => pack3::<Nl>(src, number, dst),
            Format::Q8 => panic!("Q8_0 experts have no 3-bit form"),
        }
    }

    /// ys[i] = W xs[i] for every i, W in the 3-bit form with these levels, read once for every 8 vectors.
    pub fn gemv3_many(self, levels: &Levels, w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
        match self {
            Format::Iq4nl => gemv3_many::<Nl>(levels, w, xs, ys),
            Format::Q8 => panic!("Q8_0 experts have no 3-bit form"),
        }
    }

    /// y = W x, W in the 3-bit form with these levels.
    pub fn gemv3(self, levels: &Levels, w: &[u8], x: &[f32], y: &mut [f32]) {
        self.gemv3_many(levels, w, &[x], &mut [y]);
    }
}

/// A packing of 32 weights: HEAD bytes of scale, then 16 bytes of codes into TABLE.
trait Block {
    const HEAD: usize;
    const TABLE: [i8; 16];
    /// The scale of the block at `p`. Safety: p points to a block.
    unsafe fn scale(p: *const u8) -> f32;
    /// The same for the AVX-512 and AVX2 kernels, where the processor's own conversion may do it.
    /// Safety: p points to a block, and the CPU has F16C.
    #[inline(always)]
    unsafe fn scale_fast(p: *const u8) -> f32 {
        Self::scale(p)
    }
}

struct Nl;

impl Block for Nl {
    const HEAD: usize = 2;
    const TABLE: [i8; 16] = IQ4NL;
    #[inline(always)]
    unsafe fn scale(p: *const u8) -> f32 {
        half((p as *const u16).read_unaligned())
    }
    /// vcvtph2ps gives `half`'s value for every half that is not a NaN, and a scale never is one.
    #[inline(always)]
    unsafe fn scale_fast(p: *const u8) -> f32 {
        use std::arch::x86_64::*;
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((p as *const u16).read_unaligned() as i32)))
    }
}

/// The levels of one matrix in the 3-bit form: the number each code becomes, and the level of
/// each number (in units of the block's scale, as the codes' table is).
#[derive(Clone, Copy)]
pub struct Levels {
    pub number: [u8; 16], // code -> the number of its level
    pub level: [f32; 16], // number -> its level, ascending; at most 8 are used, the rest are 0
}

impl Levels {
    /// From the level of each of the 16 codes (a row of `python lab/lossy.py table`).
    pub fn new(of_code: &[f32]) -> Levels {
        let mut distinct = of_code.to_vec();
        distinct.sort_by(f32::total_cmp);
        distinct.dedup();
        assert!(of_code.len() == 16 && distinct.len() <= 8, "a matrix's levels are 16 codes' and at most 8 values");
        let mut level = [0f32; 16];
        level[..distinct.len()].copy_from_slice(&distinct);
        Levels { number: std::array::from_fn(|c| distinct.iter().position(|&l| l == of_code[c]).unwrap() as u8), level }
    }
}

/// An IEEE half-precision float (the scale of a Q8_0, Q4_0 or IQ4_NL block) as f32.
pub fn half(h: u16) -> f32 {
    let (exp, frac) = ((h >> 10 & 31) as u32, (h & 1023) as u32);
    let magnitude = match exp {
        0 => frac as f32 / 16_777_216.0, // subnormal: frac * 2^-24
        31 => f32::INFINITY,             // a scale is never NaN
        _ => f32::from_bits((exp + 112) << 23 | frac << 13),
    };
    if h >> 15 == 1 { -magnitude } else { magnitude }
}

/// y = W x over packed rows, one weight at a time: the reference for the fast kernel.
fn gemv_scalar<B: Block>(w: &[u8], x: &[f32], y: &mut [f32]) {
    for (row, out) in w.chunks_exact(x.len() / 32 * (B::HEAD + 16)).zip(y) {
        let mut acc = 0f64;
        for (b, block) in row.chunks_exact(B::HEAD + 16).enumerate() {
            let mut dot = 0f64;
            for j in 0..16 {
                let q = block[B::HEAD + j];
                dot += B::TABLE[(q & 15) as usize] as f64 * x[32 * b + j] as f64
                    + B::TABLE[(q >> 4) as usize] as f64 * x[32 * b + 16 + j] as f64;
            }
            acc += unsafe { B::scale(block.as_ptr()) } as f64 * dot;
        }
        *out = acc as f32;
    }
}

/// The same with AVX-512, 32 weights per step, for G vectors at once: each block is decoded
/// once and applied to all G, each through the same operations, so every result is what G = 1
/// gives, to the bit. Activations stay f32, so apart from the order of the additions this is
/// exact.
///
/// A code's level comes as a float out of a lookup by the code's byte widened to 32 bits, which
/// reads its low four bits; the high codes are the same bytes shifted by four. (With the levels
/// as bytes, shuffled, widened and converted, and the scale through `half`, a block took 1.79 ns
/// in the cache of a 7800X3D; so, 1.25. The same values go into the same operations: kbench
/// holds the bits against the kernel as it was.)
#[target_feature(enable = "avx512f,avx512bw,f16c")]
unsafe fn many_avx512<B: Block, const G: usize>(w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    use std::arch::x86_64::*;
    let levels = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(B::TABLE.as_ptr() as *const __m128i)));
    let cols = xs[0].len();
    let x: [*const f32; G] = std::array::from_fn(|i| xs[i].as_ptr());
    for (r, row) in w.chunks_exact(cols / 32 * (B::HEAD + 16)).enumerate() {
        let mut acc = [_mm512_setzero_ps(); G];
        for b in 0..cols / 32 {
            let p = row.as_ptr().add((B::HEAD + 16) * b);
            let q = _mm512_cvtepu8_epi32(_mm_loadu_si128(p.add(B::HEAD) as *const __m128i));
            let (lo, hi) = (_mm512_permutexvar_ps(q, levels), _mm512_permutexvar_ps(_mm512_srli_epi32(q, 4), levels));
            let scale = _mm512_set1_ps(B::scale_fast(p));
            for i in 0..G {
                let xp = x[i].add(32 * b);
                let dot = _mm512_fmadd_ps(lo, _mm512_loadu_ps(xp), _mm512_mul_ps(hi, _mm512_loadu_ps(xp.add(16))));
                acc[i] = _mm512_fmadd_ps(dot, scale, acc[i]);
            }
        }
        for i in 0..G {
            ys[i][r] = _mm512_reduce_add_ps(acc[i]);
        }
    }
}

/// `by_count` up to 16.
macro_rules! by_sixteen {
    ($n:expr, $g:ident => $call:expr) => {
        match $n {
            1 => { const $g: usize = 1; $call }
            2 => { const $g: usize = 2; $call }
            3 => { const $g: usize = 3; $call }
            4 => { const $g: usize = 4; $call }
            5 => { const $g: usize = 5; $call }
            6 => { const $g: usize = 6; $call }
            7 => { const $g: usize = 7; $call }
            8 => { const $g: usize = 8; $call }
            9 => { const $g: usize = 9; $call }
            10 => { const $g: usize = 10; $call }
            11 => { const $g: usize = 11; $call }
            12 => { const $g: usize = 12; $call }
            13 => { const $g: usize = 13; $call }
            14 => { const $g: usize = 14; $call }
            15 => { const $g: usize = 15; $call }
            _ => { const $g: usize = 16; $call }
        }
    };
}

/// `many_avx512`'s operations for a group of rows at a time over tiles of the columns: for each
/// tile, each row of the group, each block of the tile in ascending order, each vector, the three
/// operations as there, a row and vector's accumulator kept from tile to tile. So for a row and a
/// vector the blocks come in the same order into the same operations, and every result is
/// `many_avx512`'s to the bit (the test `tiles_give_the_kernel_s_bits`). `many_avx512` passes over
/// all of every vector for each row: 8 vectors of 2,048 floats are 64 KB, twice a core's
/// first-level cache, and its block and vector cost a third more at 8 vectors than at 4 (0.94 ns
/// for 0.70 in the cache of a 7800X3D, `kbench kqcore`). Here a tile of the vectors stays in that
/// cache while the group's rows use it. `gemv_many` gives it 4 vectors a decode (`TILES`): with
/// 11 or 16 a decode the accumulators leave the registers (1.5 and 2.9 ns a block and vector for
/// 0.68 at 4, `kbench qtiles`). `tile`: blocks a tile; `group`: rows, at most GROUP_MOST.
#[target_feature(enable = "avx512f,avx512bw,f16c")]
unsafe fn tiled_avx512<B: Block, const G: usize>(w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]], group: usize, tile: usize) {
    use std::arch::x86_64::*;
    let levels = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(B::TABLE.as_ptr() as *const __m128i)));
    let (cols, step) = (xs[0].len(), B::HEAD + 16);
    let (blocks, group, tile) = (cols / 32, group.clamp(1, GROUP_MOST), tile.max(1));
    let row_bytes = blocks * step;
    let rows = w.len() / row_bytes;
    let x: [*const f32; G] = std::array::from_fn(|i| xs[i].as_ptr());
    let mut acc = [[_mm512_setzero_ps(); G]; GROUP_MOST];
    for first in (0..rows).step_by(group) {
        let n = group.min(rows - first);
        acc[..n].iter_mut().for_each(|a| *a = [_mm512_setzero_ps(); G]);
        for t in (0..blocks).step_by(tile) {
            for (r, kept) in acc[..n].iter_mut().enumerate() {
                let row = w.as_ptr().add((first + r) * row_bytes);
                let mut a = *kept;
                for b in t..(t + tile).min(blocks) {
                    let p = row.add(step * b);
                    let q = _mm512_cvtepu8_epi32(_mm_loadu_si128(p.add(B::HEAD) as *const __m128i));
                    let (lo, hi) = (_mm512_permutexvar_ps(q, levels), _mm512_permutexvar_ps(_mm512_srli_epi32(q, 4), levels));
                    let scale = _mm512_set1_ps(B::scale_fast(p));
                    for i in 0..G {
                        let xp = x[i].add(32 * b);
                        let dot = _mm512_fmadd_ps(lo, _mm512_loadu_ps(xp), _mm512_mul_ps(hi, _mm512_loadu_ps(xp.add(16))));
                        a[i] = _mm512_fmadd_ps(dot, scale, a[i]);
                    }
                }
                *kept = a;
            }
        }
        for (r, a) in acc[..n].iter().enumerate() {
            for i in 0..G {
                ys[i][first + r] = _mm512_reduce_add_ps(a[i]);
            }
        }
    }
}

/// Rows `tiled_avx512` takes at a time at most.
const GROUP_MOST: usize = 16;

/// How the columns go in tiles (`gemv_tiled`): rows a group, about how many bytes of the vectors
/// a tile holds, the vectors a decode, and the least vectors that go so (fewer go through
/// `many_avx512`, but for one alone).
#[derive(Clone, Copy, Debug)]
pub struct Tiles {
    pub group: usize,
    pub bytes: usize,
    pub per: usize,
    pub least: usize,
}

/// The least row (columns) `gemv_many` puts in tiles, and the plan: sized by `kbench qtiles` on
/// 32 rows of Qwen4-35B-A3B's IQ4_NL gate (2,048 columns), in a core's cache, ns a block and
/// vector, as built against 4 a decode in tiles of 8 KB for 16 rows: 1 vector 1.389 and 1.240, 2
/// 0.857 and 0.897, 3 0.831 and 0.901, 4 0.945 and 0.846, 8 1.057 and 0.677, 11 0.953 and 0.684,
/// 16 1.037 and 0.670. On the down (512 columns) the two were within 2% from 8 vectors and the
/// tiles slower at 3 and 4 (0.888 and 0.922 for 0.835 and 0.784): it keeps the kernel as built.
const TILES: (usize, Tiles) = (2048, Tiles { group: 16, bytes: 8 << 10, per: 4, least: 4 });

/// Whether IQ4_NL's products of several vectors take `tiled_avx512`: yes unless KEYHOLE_TILES=0.
fn tiles_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("KEYHOLE_TILES").map_or(true, |v| v != "0"))
}

/// ys[i] = W xs[i]: `plan.per` vectors at a time by `tiled_avx512`, each tile of about
/// `plan.bytes` of them, where they are at least `plan.least` or one alone; else by
/// `many_avx512`. Every result is the same to the bit either way.
fn gemv_tiled<B: Block>(w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]], plan: Tiles) {
    assert!(xs.len() == ys.len(), "as many outputs as inputs");
    for (x, y) in xs.iter().zip(ys.iter()) {
        assert!(x.len() % 32 == 0 && x.len() == xs[0].len() && w.len() == y.len() * x.len() / 32 * (B::HEAD + 16), "packed matrix and vectors do not fit");
    }
    xs.chunks(plan.per.clamp(1, 16)).zip(ys.chunks_mut(plan.per.clamp(1, 16))).for_each(|(xs, ys)| match xs.len() >= plan.least || xs.len() == 1 {
        true => {
            let tile = plan.bytes / (128 * xs.len()); // a block is 128 bytes of a vector
            // Safety: the CPU has AVX-512 (the caller asked `simd`), and the sizes were checked above.
            unsafe { by_sixteen!(xs.len(), G => tiled_avx512::<B, G>(w, xs, ys, plan.group, tile)) }
        }
        false => gemv_many::<B>(w, xs, ys),
    });
}


/// The 16 lanes of an AVX-512 accumulator, held as two halves of 8 (lanes 0 to 7, 8 to 15),
/// added as `_mm512_reduce_add_ps` adds them (core::arch): lane i and i + 8, then those i and
/// i + 4, then i and i + 2, then the two left. So the sum has the AVX-512 kernel's bits.
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn sum16(low: std::arch::x86_64::__m256, high: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let eight = _mm256_add_ps(low, high);
    let four = _mm_add_ps(_mm256_castps256_ps128(eight), _mm256_extractf128_ps::<1>(eight));
    let two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    _mm_cvtss_f32(two) + _mm_cvtss_f32(_mm_shuffle_ps::<1>(two, two))
}

/// `many_avx512` with AVX2, FMA and F16C, to the bit: the block's codes looked up as signed bytes
/// (a byte shuffle by the low and by the high nibbles), widened to four vectors of 8 floats
/// (weights 0 to 7, 8 to 15, 16 to 23, 24 to 31), which are the levels `many_avx512` looks up as
/// floats; then for each vector the AVX-512 kernel's multiply-adds lane by lane, its 16 lanes as
/// two accumulators of 8, added at the end by `sum16`.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn many_avx2<B: Block, const G: usize>(w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    use std::arch::x86_64::*;
    let table = _mm_loadu_si128(B::TABLE.as_ptr() as *const __m128i);
    let nibble = _mm_set1_epi8(15);
    let float = |bytes: __m128i| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)); // the low 8 bytes
    let cols = xs[0].len();
    let x: [*const f32; G] = std::array::from_fn(|i| xs[i].as_ptr());
    for (r, row) in w.chunks_exact(cols / 32 * (B::HEAD + 16)).enumerate() {
        let (mut low, mut high) = ([_mm256_setzero_ps(); G], [_mm256_setzero_ps(); G]);
        for b in 0..cols / 32 {
            let p = row.as_ptr().add((B::HEAD + 16) * b);
            let q = _mm_loadu_si128(p.add(B::HEAD) as *const __m128i);
            let lo = _mm_shuffle_epi8(table, _mm_and_si128(q, nibble));
            let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16::<4>(q), nibble));
            let (lo0, lo1) = (float(lo), float(_mm_unpackhi_epi64(lo, lo)));
            let (hi0, hi1) = (float(hi), float(_mm_unpackhi_epi64(hi, hi)));
            let scale = _mm256_set1_ps(B::scale_fast(p));
            for i in 0..G {
                let xp = x[i].add(32 * b);
                let dot0 = _mm256_fmadd_ps(lo0, _mm256_loadu_ps(xp), _mm256_mul_ps(hi0, _mm256_loadu_ps(xp.add(16))));
                let dot1 = _mm256_fmadd_ps(lo1, _mm256_loadu_ps(xp.add(8)), _mm256_mul_ps(hi1, _mm256_loadu_ps(xp.add(24))));
                low[i] = _mm256_fmadd_ps(dot0, scale, low[i]);
                high[i] = _mm256_fmadd_ps(dot1, scale, high[i]);
            }
        }
        for i in 0..G {
            ys[i][r] = sum16(low[i], high[i]);
        }
    }
}

/// `$call` with `$g` a constant, the number of vectors `$n` from 1 to 8 (above 8: 8).
macro_rules! by_count {
    ($n:expr, $g:ident => $call:expr) => {
        match $n {
            1 => { const $g: usize = 1; $call }
            2 => { const $g: usize = 2; $call }
            3 => { const $g: usize = 3; $call }
            4 => { const $g: usize = 4; $call }
            5 => { const $g: usize = 5; $call }
            6 => { const $g: usize = 6; $call }
            7 => { const $g: usize = 7; $call }
            _ => { const $g: usize = 8; $call }
        }
    };
}

/// Vectors an AVX2 kernel takes at once: two accumulators each, so that 4 leave room in the 16
/// registers for the block's four vectors of weights and its scale.
const AVX2_MANY: usize = 4;

fn gemv_many<B: Block>(w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    assert!(xs.len() == ys.len(), "as many outputs as inputs");
    for (x, y) in xs.iter().zip(ys.iter()) {
        assert!(x.len() % 32 == 0 && x.len() == xs[0].len() && w.len() == y.len() * x.len() / 32 * (B::HEAD + 16), "packed matrix and vectors do not fit");
    }
    match simd() {
        // Safety: the CPU has what each kernel is compiled for (simd), and the sizes were checked above.
        Simd::Avx512 => xs.chunks(8).zip(ys.chunks_mut(8)).for_each(|(xs, ys)| unsafe { by_count!(xs.len(), G => many_avx512::<B, G>(w, xs, ys)) }),
        Simd::Avx2 => xs.chunks(AVX2_MANY).zip(ys.chunks_mut(AVX2_MANY)).for_each(|(xs, ys)| unsafe { by_count!(xs.len(), G => many_avx2::<B, G>(w, xs, ys)) }),
        Simd::Scalar => xs.iter().zip(ys.iter_mut()).for_each(|(x, y)| gemv_scalar::<B>(w, x, y)),
    }
}

/// Whether `gemv` runs the AVX-512 kernel on this CPU.
pub fn fast() -> bool {
    simd() == Simd::Avx512
}

fn gemv<B: Block>(w: &[u8], x: &[f32], y: &mut [f32]) {
    assert!(x.len() % 32 == 0 && w.len() == y.len() * x.len() / 32 * (B::HEAD + 16), "packed matrix and vectors do not fit");
    match simd() {
        // Safety: the CPU has what each kernel is compiled for (simd).
        Simd::Avx512 => unsafe { many_avx512::<B, 1>(w, &[x], &mut [y]) },
        Simd::Avx2 => unsafe { many_avx2::<B, 1>(w, &[x], &mut [y]) },
        Simd::Scalar => gemv_scalar::<B>(w, x, y),
    }
}

/// y = W x over Q8_0 rows, one weight at a time: the reference for the fast kernel.
fn q8_scalar(w: &[u8], x: &[f32], y: &mut [f32]) {
    for (row, out) in w.chunks_exact(x.len() / 32 * 34).zip(y) {
        let mut acc = 0f64;
        for (b, block) in row.chunks_exact(34).enumerate() {
            let dot: f64 = (0..32).map(|j| block[2 + j] as i8 as f64 * x[32 * b + j] as f64).sum();
            acc += half(u16::from_le_bytes([block[0], block[1]])) as f64 * dot;
        }
        *out = acc as f32;
    }
}

/// `q8_scalar` with AVX-512 for G vectors at once, as `many_avx512` computes a 4-bit block: the
/// block's 32 bytes widened to two vectors of 16 floats once for all G, then for each vector the
/// same multiply-adds in the same order, so every result is what G = 1 gives, to the bit.
#[target_feature(enable = "avx512f,avx512bw,f16c")]
unsafe fn q8_avx512<const G: usize>(w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    use std::arch::x86_64::*;
    let cols = xs[0].len();
    let x: [*const f32; G] = std::array::from_fn(|i| xs[i].as_ptr());
    for (r, row) in w.chunks_exact(cols / 32 * 34).enumerate() {
        let mut acc = [_mm512_setzero_ps(); G];
        for b in 0..cols / 32 {
            let p = row.as_ptr().add(34 * b);
            let lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(p.add(2) as *const __m128i)));
            let hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(p.add(18) as *const __m128i)));
            let scale = _mm512_set1_ps(Nl::scale_fast(p));
            for i in 0..G {
                let xp = x[i].add(32 * b);
                let dot = _mm512_fmadd_ps(lo, _mm512_loadu_ps(xp), _mm512_mul_ps(hi, _mm512_loadu_ps(xp.add(16))));
                acc[i] = _mm512_fmadd_ps(dot, scale, acc[i]);
            }
        }
        for i in 0..G {
            ys[i][r] = _mm512_reduce_add_ps(acc[i]);
        }
    }
}

/// `q8_avx512` with AVX2, FMA and F16C, to the bit, as `many_avx2` is `many_avx512`: the block's
/// 32 bytes widened to four vectors of 8 floats, its 16 lanes two accumulators of 8.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q8_avx2<const G: usize>(w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    use std::arch::x86_64::*;
    let float = |p: *const u8| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p as *const __m128i)));
    let cols = xs[0].len();
    let x: [*const f32; G] = std::array::from_fn(|i| xs[i].as_ptr());
    for (r, row) in w.chunks_exact(cols / 32 * 34).enumerate() {
        let (mut low, mut high) = ([_mm256_setzero_ps(); G], [_mm256_setzero_ps(); G]);
        for b in 0..cols / 32 {
            let p = row.as_ptr().add(34 * b);
            let (lo0, lo1, hi0, hi1) = (float(p.add(2)), float(p.add(10)), float(p.add(18)), float(p.add(26)));
            let scale = _mm256_set1_ps(Nl::scale_fast(p));
            for i in 0..G {
                let xp = x[i].add(32 * b);
                let dot0 = _mm256_fmadd_ps(lo0, _mm256_loadu_ps(xp), _mm256_mul_ps(hi0, _mm256_loadu_ps(xp.add(16))));
                let dot1 = _mm256_fmadd_ps(lo1, _mm256_loadu_ps(xp.add(8)), _mm256_mul_ps(hi1, _mm256_loadu_ps(xp.add(24))));
                low[i] = _mm256_fmadd_ps(dot0, scale, low[i]);
                high[i] = _mm256_fmadd_ps(dot1, scale, high[i]);
            }
        }
        for i in 0..G {
            ys[i][r] = sum16(low[i], high[i]);
        }
    }
}

/// ys[i] = W xs[i] for Q8_0 rows, W read once for every 8 vectors: `gemv_many` for Q8_0.
fn q8_many(w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    assert!(xs.len() == ys.len(), "as many outputs as inputs");
    for (x, y) in xs.iter().zip(ys.iter()) {
        assert!(x.len() % 32 == 0 && x.len() == xs[0].len() && w.len() == y.len() * x.len() / 32 * 34, "packed matrix and vectors do not fit");
    }
    match simd() {
        // Safety: the CPU has what each kernel is compiled for (simd), and the sizes were checked above.
        Simd::Avx512 => xs.chunks(8).zip(ys.chunks_mut(8)).for_each(|(xs, ys)| unsafe { by_count!(xs.len(), G => q8_avx512::<G>(w, xs, ys)) }),
        Simd::Avx2 => xs.chunks(AVX2_MANY).zip(ys.chunks_mut(AVX2_MANY)).for_each(|(xs, ys)| unsafe { by_count!(xs.len(), G => q8_avx2::<G>(w, xs, ys)) }),
        Simd::Scalar => xs.iter().zip(ys.iter_mut()).for_each(|(x, y)| q8_scalar(w, x, y)),
    }
}

/// Whether the 3-bit form's kernels run with AVX-512 on this CPU (they need VL and VBMI too).
fn fast3() -> bool {
    fast() && is_x86_feature_detected!("avx512vl") && is_x86_feature_detected!("avx512vbmi")
}

fn pack3<B: Block>(src: &[u8], number: &[u8; 16], dst: &mut [u8]) {
    let (from, to) = (B::HEAD + 16, B::HEAD + 12);
    assert!(src.len() % from == 0 && dst.len() == src.len() / from * to, "not the same number of blocks");
    if fast3() {
        unsafe { pack3_avx512::<B>(src, number, dst) }
    } else {
        pack3_scalar::<B>(src, number, dst)
    }
}

fn pack3_scalar<B: Block>(src: &[u8], number: &[u8; 16], dst: &mut [u8]) {
    let h = B::HEAD;
    for (s, d) in src.chunks_exact(h + 16).zip(dst.chunks_exact_mut(h + 12)) {
        let (mut low, mut high) = (0u64, 0u32);
        for i in 0..32 {
            let n = number[(if i < 16 { s[h + i] & 15 } else { s[h + i - 16] >> 4 }) as usize];
            low |= ((n & 3) as u64) << (2 * i);
            high |= ((n >> 2 & 1) as u32) << i;
        }
        d[..h].copy_from_slice(&s[..h]);
        d[h..h + 8].copy_from_slice(&low.to_le_bytes());
        d[h + 8..].copy_from_slice(&high.to_le_bytes());
    }
}

/// `pack3_scalar` with AVX-512: the numbers of 32 codes looked up at once, their low bits
/// gathered by two multiply-adds, their high bits by a test.
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn pack3_avx512<B: Block>(src: &[u8], number: &[u8; 16], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let h = B::HEAD;
    let table = _mm_loadu_si128(number.as_ptr() as *const __m128i);
    let nibble = _mm_set1_epi8(15);
    let (three, four) = (_mm256_set1_epi8(3), _mm256_set1_epi8(4));
    // Byte pairs weighted 1 and 4, then pairs of those words 1 and 16: four numbers' low bits in a byte.
    let (pairs, quads) = (_mm256_set1_epi16(0x0401), _mm256_set1_epi32(0x0010_0001));
    for (s, d) in src.chunks_exact(h + 16).zip(dst.chunks_exact_mut(h + 12)) {
        let q = _mm_loadu_si128(s.as_ptr().add(h) as *const __m128i);
        let lo = _mm_shuffle_epi8(table, _mm_and_si128(q, nibble));
        let hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(q, 4), nibble));
        let n = _mm256_set_m128i(hi, lo); // byte i: the number of weight i
        let low = _mm256_cvtepi32_epi8(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(n, three), pairs), quads));
        d[..h].copy_from_slice(&s[..h]);
        (d.as_mut_ptr().add(h) as *mut i64).write_unaligned(_mm_cvtsi128_si64(low));
        (d.as_mut_ptr().add(h + 8) as *mut u32).write_unaligned(_mm256_test_epi8_mask(n, four));
    }
}

/// y = W x over rows in the 3-bit form, one weight at a time: the reference for the fast kernel.
fn gemv3_scalar<B: Block>(levels: &Levels, w: &[u8], x: &[f32], y: &mut [f32]) {
    let h = B::HEAD;
    for (row, out) in w.chunks_exact(x.len() / 32 * (h + 12)).zip(y) {
        let mut acc = 0f64;
        for (b, block) in row.chunks_exact(h + 12).enumerate() {
            let (low, high) = (u64::from_le_bytes(block[h..h + 8].try_into().unwrap()), u32::from_le_bytes(block[h + 8..].try_into().unwrap()) as u64);
            let dot: f64 = (0..32).map(|i| levels.level[(low >> (2 * i) & 3 | (high >> i & 1) << 2) as usize] as f64 * x[32 * b + i] as f64).sum();
            acc += unsafe { B::scale(block.as_ptr()) } as f64 * dot;
        }
        *out = acc as f32;
    }
}

/// The 3-bit form's product for G vectors at once (lab/decode's kernel): the low bits of 32
/// numbers picked out of a u64 by a byte-wise shift, the high bits from a u32 through a mask,
/// the levels looked up as floats, then each vector as in the 4-bit kernel. A block is decoded
/// once for all G, and each result is what G = 1 gives, to the bit.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
unsafe fn many3_avx512<B: Block, const G: usize>(levels: &Levels, w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    use std::arch::x86_64::*;
    let h = B::HEAD;
    let table = _mm512_loadu_ps(levels.level.as_ptr());
    let shifts = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62);
    let (three, four) = (_mm256_set1_epi8(3), _mm256_set1_epi8(4));
    let cols = xs[0].len();
    let x: [*const f32; G] = std::array::from_fn(|i| xs[i].as_ptr());
    for (r, row) in w.chunks_exact(cols / 32 * (h + 12)).enumerate() {
        let mut acc = [_mm512_setzero_ps(); G];
        for b in 0..cols / 32 {
            let p = row.as_ptr().add((h + 12) * b);
            let low = _mm256_and_si256(_mm256_multishift_epi64_epi8(shifts, _mm256_set1_epi64x((p.add(h) as *const i64).read_unaligned())), three);
            let n = _mm256_or_si256(low, _mm256_and_si256(_mm256_movm_epi8((p.add(h + 8) as *const u32).read_unaligned()), four));
            let lo = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(n)), table);
            let hi = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256::<1>(n)), table);
            let scale = _mm512_set1_ps(B::scale(p));
            for i in 0..G {
                let xp = x[i].add(32 * b);
                let dot = _mm512_fmadd_ps(lo, _mm512_loadu_ps(xp), _mm512_mul_ps(hi, _mm512_loadu_ps(xp.add(16))));
                acc[i] = _mm512_fmadd_ps(dot, scale, acc[i]);
            }
        }
        for i in 0..G {
            ys[i][r] = _mm512_reduce_add_ps(acc[i]);
        }
    }
}

fn gemv3_many<B: Block>(levels: &Levels, w: &[u8], xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    assert!(xs.len() == ys.len(), "as many outputs as inputs");
    for (x, y) in xs.iter().zip(ys.iter()) {
        assert!(x.len() % 32 == 0 && x.len() == xs[0].len() && w.len() == y.len() * x.len() / 32 * (B::HEAD + 12), "3-bit matrix and vectors do not fit");
    }
    if !fast3() {
        xs.iter().zip(ys.iter_mut()).for_each(|(x, y)| gemv3_scalar::<B>(levels, w, x, y));
        return;
    }
    for (xs, ys) in xs.chunks(8).zip(ys.chunks_mut(8)) {
        // Safety: the CPU has the features (fast3), and the sizes were checked above.
        unsafe {
            match xs.len() {
                1 => many3_avx512::<B, 1>(levels, w, xs, ys),
                2 => many3_avx512::<B, 2>(levels, w, xs, ys),
                3 => many3_avx512::<B, 3>(levels, w, xs, ys),
                4 => many3_avx512::<B, 4>(levels, w, xs, ys),
                5 => many3_avx512::<B, 5>(levels, w, xs, ys),
                6 => many3_avx512::<B, 6>(levels, w, xs, ys),
                7 => many3_avx512::<B, 7>(levels, w, xs, ys),
                _ => many3_avx512::<B, 8>(levels, w, xs, ys),
            }
        }
    }
}

/// Packed rows as the model file has them (every block of 32 weights is `head` bytes of
/// scale, then `body` bytes of weights) -> all the bodies, then all the heads, so that a GPU
/// kernel reads whole 32-bit words (kernels.rs).
/// Q8_0: head 2 (an fp16 scale), body 32. IQ4_NL: head 2, body 16
/// (`Format::head`, `Format::body`).
pub fn split(src: &[u8], dst: &mut [u8], head: usize, body: usize) {
    let blocks = src.len() / (head + body);
    assert!(src.len() == blocks * (head + body) && dst.len() == src.len(), "not a whole number of blocks");
    let (bodies, heads) = dst.split_at_mut(blocks * body);
    split_into(src, bodies, heads, head, body);
}

/// `split` of a run of whole blocks, into the places of their bodies and their heads.
pub fn split_into(src: &[u8], bodies: &mut [u8], heads: &mut [u8], head: usize, body: usize) {
    for ((s, b), h) in src.chunks_exact(head + body).zip(bodies.chunks_exact_mut(body)).zip(heads.chunks_exact_mut(head)) {
        b.copy_from_slice(&s[head..]);
        h.copy_from_slice(&s[..head]);
    }
}

/// `split` undone for blocks `blocks` of a matrix: `src` is the whole matrix as `split` leaves
/// it (all the bodies, then all the heads), `dst` the whole matrix as the model file has it, of
/// which those blocks are written. join of split gives every byte back (a test).
pub fn join(src: &[u8], dst: &mut [u8], head: usize, body: usize, blocks: std::ops::Range<usize>) {
    let all = src.len() / (head + body);
    assert!(src.len() == all * (head + body) && dst.len() == src.len() && blocks.start <= blocks.end && blocks.end <= all, "not a whole number of blocks");
    let (bodies, heads) = src.split_at(all * body);
    join_run(&heads[blocks.start * head..blocks.end * head], &bodies[blocks.start * body..blocks.end * body], &mut dst[blocks.start * (head + body)..blocks.end * (head + body)], head, body);
}

/// A run of blocks' heads and bodies, one block after another into `dst`.
fn join_run(heads: &[u8], bodies: &[u8], dst: &mut [u8], head: usize, body: usize) {
    // The sizes as constants where they are the formats' own, so that each block is two moves.
    match (head, body) {
        (2, 16) => join_blocks::<2, 16, 18>(heads, bodies, dst),
        (2, 32) => join_blocks::<2, 32, 34>(heads, bodies, dst),
        (1, 16) => join_blocks::<1, 16, 17>(heads, bodies, dst),
        _ => {
            for ((d, b), h) in dst.chunks_exact_mut(head + body).zip(bodies.chunks_exact(body)).zip(heads.chunks_exact(head)) {
                d[..head].copy_from_slice(h);
                d[head..].copy_from_slice(b);
            }
        }
    }
}

/// `join`, with the bytes stored past the processor's caches (non-temporal stores, then a
/// fence, so that every thread sees them once this returns): for what other threads read much
/// later, which in the caches would take their room and go to memory while they compute.
/// The same bytes as `join` (a test).
pub fn join_streamed(src: &[u8], dst: &mut [u8], head: usize, body: usize, blocks: std::ops::Range<usize>) {
    const ROOM: usize = 9216; // a multiple of 16, of 18 and of 34: whole blocks of every format
    let all = src.len() / (head + body);
    assert!(src.len() == all * (head + body) && dst.len() == src.len() && blocks.start <= blocks.end && blocks.end <= all, "not a whole number of blocks");
    let (each, per) = (head + body, (ROOM / (head + body)).max(1));
    let mut scratch = [0u8; ROOM];
    let mut first = blocks.start;
    while first < blocks.end {
        let last = blocks.end.min(first + per);
        // The blocks joined in the scratch, as `join` would put them in place.
        let n = (last - first) * each;
        let mut whole = vec![]; // only for a block larger than the scratch: no format's
        let joined: &mut [u8] = if n <= ROOM { &mut scratch[..n] } else { whole.resize(n, 0); &mut whole };
        let (bodies, heads) = src.split_at(all * body);
        join_run(&heads[first * head..last * head], &bodies[first * body..last * body], joined, head, body);
        streamed(joined, &mut dst[first * each..last * each]);
        first = last;
    }
    all_streamed();
}

/// `from` into its place past the processor's caches: what lies before a 16-byte boundary of the
/// place and after the last one as ordinary stores, the rest 16 bytes a store. Other threads see
/// it once this one has called `all_streamed`.
pub(crate) fn streamed(from: &[u8], to: &mut [u8]) {
    use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_stream_si128};
    assert_eq!(from.len(), to.len());
    let lead = ((to.as_ptr() as usize).wrapping_neg() % 16).min(from.len());
    let middle = (from.len() - lead) / 16 * 16;
    to[..lead].copy_from_slice(&from[..lead]);
    for at in (lead..lead + middle).step_by(16) {
        // Safety: `at` is inside both, and the place is 16-byte aligned there by `lead`.
        unsafe { _mm_stream_si128(to.as_mut_ptr().add(at) as *mut __m128i, _mm_loadu_si128(from.as_ptr().add(at) as *const __m128i)) };
    }
    to[lead + middle..].copy_from_slice(&from[lead + middle..]);
}

/// The fence behind this thread's `streamed`.
pub(crate) fn all_streamed() {
    // Safety: SSE, which every x86-64 processor has.
    unsafe { std::arch::x86_64::_mm_sfence() };
}

/// `join`'s blocks of H bytes of head and B of body (H + B = HB).
fn join_blocks<const H: usize, const B: usize, const HB: usize>(heads: &[u8], bodies: &[u8], dst: &mut [u8]) {
    for ((d, b), h) in dst.chunks_exact_mut(HB).zip(bodies.chunks_exact(B)).zip(heads.chunks_exact(H)) {
        d[..H].copy_from_slice(h);
        d[H..].copy_from_slice(b);
    }
}

/// IQ4_NL blocks (`src`) as the Q8_0 blocks of the same weights (`dst`, 34 bytes for every 18):
/// the fp16 scale as it is, and each code's level, which is a signed byte (`IQ4NL`), as weight j
/// in byte j. Every weight is the same number, and the two packings' products take the same
/// steps on them (`many_avx512`, `q8_avx512`), so they agree to the bit. For measuring the files
/// of one model in two packings against each other (store.rs, KEYHOLE_MIX).
pub fn widen(src: &[u8], dst: &mut [u8]) {
    assert!(src.len() % 18 == 0 && dst.len() == src.len() / 18 * 34, "not IQ4_NL blocks and room for them in Q8_0");
    for (s, d) in src.chunks_exact(18).zip(dst.chunks_exact_mut(34)) {
        d[..2].copy_from_slice(&s[..2]);
        for j in 0..16 {
            d[2 + j] = IQ4NL[(s[2 + j] & 15) as usize] as u8;
            d[18 + j] = IQ4NL[(s[2 + j] >> 4) as usize] as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Format::*;

    #[test]
    fn join_gives_back_what_split_took_apart() {
        // Every format's sizes and one that is no format's, joined in pieces of every length; the
        // last more blocks than `join_streamed` joins at a time.
        for (head, body, blocks) in [(2, 16, 37), (2, 32, 37), (1, 16, 37), (3, 5, 37), (2, 16, 1300)] {
            let file: Vec<u8> = (0..blocks * (head + body)).map(|i| (i * 7 + i / 3) as u8).collect();
            let mut split_up = vec![0; file.len()];
            split(&file, &mut split_up, head, body);
            for piece in [1, 4, 37, blocks] {
                let (mut joined, mut streamed) = (vec![0; file.len()], vec![0; file.len() + 16]);
                for at in (0..blocks).step_by(piece) {
                    join(&split_up, &mut joined, head, body, at..(at + piece).min(blocks));
                    // A place that starts anywhere against the 16-byte boundaries: 3 bytes past one here.
                    join_streamed(&split_up, &mut streamed[3..3 + file.len()], head, body, at..(at + piece).min(blocks));
                }
                assert_eq!(joined, file, "head {head}, body {body}, pieces of {piece}");
                assert_eq!(streamed[3..3 + file.len()], file, "streamed: head {head}, body {body}, pieces of {piece}");
            }
        }
    }

    #[test]
    fn widened_iq4_nl_is_the_same_weights_in_q8_0() {
        // Every weight: one block a row, each of its 32 inputs alone.
        let (w, _) = rows_and_input(Iq4nl, 64, 32, 11);
        let mut wide = vec![0; 64 * Q8.row_bytes(32)];
        widen(&w, &mut wide);
        for i in 0..32 {
            let mut x = [0f32; 32];
            x[i] = 1.0;
            let (mut a, mut b) = ([0f32; 64], [0f32; 64]);
            Iq4nl.gemv_plain(&w, &x, &mut a);
            Q8.gemv_plain(&wide, &x, &mut b);
            assert_eq!(a, b, "weight {i}");
        }
        // qwen4exp's gate and down rows: the fast products to the bit.
        for (rows, cols) in [(16, 2560), (16, 640)] {
            let (w, x) = rows_and_input(Iq4nl, rows, cols, 12);
            let mut wide = vec![0; rows * Q8.row_bytes(cols)];
            widen(&w, &mut wide);
            let (mut a, mut b) = (vec![0f32; rows], vec![0f32; rows]);
            Iq4nl.gemv(&w, &x, &mut a);
            Q8.gemv(&wide, &x, &mut b);
            if fast() {
                assert_eq!(a, b, "{rows} x {cols}");
            }
            let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(a.iter().zip(&b).all(|(p, q)| (p - q).abs() <= 1e-6 * scale), "{rows} x {cols}");
        }
    }

    fn random(seed: u64) -> impl FnMut() -> u32 {
        let mut seed = seed;
        move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        }
    }

    /// Random rows with scales as in the model files, and an input vector. IQ4_NL's and Q8_0's
    /// scales are fp16 of 2^-14 to 2^-6, every 16th block's a subnormal and every 64th zero.
    fn rows_and_input(format: Format, rows: usize, cols: usize, seed: u64) -> (Vec<u8>, Vec<f32>) {
        let mut next = random(seed);
        let mut w: Vec<u8> = (0..rows * format.row_bytes(cols)).map(|_| next() as u8).collect();
        for (b, block) in w.chunks_exact_mut(format.head() + format.body()).enumerate() {
            match format {
                Iq4nl | Q8 => {
                    let h = match b % 64 {
                        0 => 0,
                        b if b % 16 == 0 => next() as u16 & 0x83ff,
                        _ => (next() as u16 & 0x83ff) | (1 + next() as u16 % 9) << 10,
                    };
                    block[..2].copy_from_slice(&h.to_le_bytes());
                }
            }
        }
        (w, (0..cols).map(|_| next() as f32 / 2e9 - 1.0).collect())
    }

    /// The scale of a block, decoded here on its own: IQ4_NL's
    /// and Q8_0's fp16 from its fields.
    fn scale_by_hand(format: Format, block: &[u8]) -> f64 {
        match format {
            Iq4nl | Q8 => {
                let h = u16::from_le_bytes([block[0], block[1]]);
                let (sign, exp, frac) = (if h >> 15 == 1 { -1.0 } else { 1.0 }, (h >> 10 & 31) as i32, (h & 1023) as f64);
                sign * if exp == 0 { frac * 2f64.powi(-24) } else { (1024.0 + frac) * 2f64.powi(exp - 25) }
            }
        }
    }

    /// W x with every weight decoded as the packing's documentation says, summed in f64: a code's
    /// level of `of_code`, or Q8_0's signed byte.
    fn by_hand(format: Format, of_code: &[f64], w: &[u8], x: &[f32]) -> Vec<f32> {
        let (h, body, cols) = (format.head(), format.body(), x.len());
        w.chunks_exact(format.row_bytes(cols))
            .map(|row| {
                let weight = |j: usize| {
                    let block = &row[(h + body) * (j / 32)..][..h + body];
                    let i = j % 32;
                    let level = match format {
                        Q8 => block[h + i] as i8 as f64,
                        _ => of_code[(if i < 16 { block[h + i] & 15 } else { block[h + i - 16] >> 4 }) as usize],
                    };
                    level * scale_by_hand(format, block)
                };
                (0..cols).map(|j| weight(j) * x[j] as f64).sum::<f64>() as f32
            })
            .collect()
    }

    /// A 4-bit packing's table of levels (Q8_0 has none: `by_hand` reads its bytes).
    fn table(format: Format) -> [i8; 16] {
        match format {
            Iq4nl => IQ4NL,
            Q8 => [0; 16],
        }
    }

    fn close(want: &[f32], got: &[f32]) {
        let scale = want.iter().fold(0f32, |a, v| a.max(v.abs()));
        assert!(want.iter().zip(got).all(|(a, b)| (a - b).abs() <= 1e-5 * scale), "{want:?} vs {got:?}");
    }

    #[test]
    fn decodes_a_block_by_hand() {
        // IQ4_NL: 0x4000 is 2.0 as fp16.
        // Code j sits in the low nibble of byte j, code 15 - j in the high one.
        for (format, head) in [(Iq4nl, vec![0x00u8, 0x40])] {
            let mut row = head;
            row.extend((0..16u8).map(|j| j | (15 - j) << 4));
            for i in 0..32 {
                let mut x = [0f32; 32];
                x[i] = 1.0;
                let mut y = [0f32];
                format.gemv_plain(&row, &x, &mut y);
                let code = if i < 16 { i } else { 31 - i };
                assert_eq!(y[0], 2.0 * table(format)[code] as f32, "{format:?} weight {i}");
            }
        }
        // Q8_0: 0x3800 is 0.5 as fp16, and weight j is byte j, here j - 16.
        let mut row = vec![0x00, 0x38];
        row.extend((0..32).map(|j| (j as i8 - 16) as u8));
        for i in 0..32 {
            let mut x = [0f32; 32];
            x[i] = 1.0;
            let (mut plain, mut fast) = ([0f32], [0f32]);
            Q8.gemv_plain(&row, &x, &mut plain);
            Q8.gemv(&row, &x, &mut fast);
            assert_eq!((plain[0], fast[0]), ((i as f32 - 16.0) / 2.0, (i as f32 - 16.0) / 2.0), "Q8_0 weight {i}");
        }
    }

    #[test]
    fn half_floats_decode_exactly() {
        for h in 0..=u16::MAX {
            if h >> 10 & 31 != 31 {
                assert_eq!(half(h) as f64, scale_by_hand(Iq4nl, &h.to_le_bytes()), "{h:#06x}");
            }
        }
    }

    #[test]
    fn fast_kernel_matches_scalar_and_the_decoding() {
        // qwen4exp's gate (640 x 2560) and down (2560 x 640), a few rows of each,
        // in both of its files' packings.
        for (format, rows, cols) in [(Iq4nl, 7, 2560), (Iq4nl, 9, 640), (Q8, 7, 2560), (Q8, 9, 640)] {
            let (w, x) = rows_and_input(format, rows, cols, 1);
            let (mut scalar, mut got) = (vec![0f32; rows], vec![0f32; rows]);
            format.gemv_plain(&w, &x, &mut scalar);
            format.gemv(&w, &x, &mut got);
            let want = by_hand(format, &table(format).map(|v| v as f64), &w, &x);
            close(&want, &scalar);
            close(&want, &got);
        }
    }

    #[test]
    fn many_vectors_give_gemv_to_the_bit() {
        for (format, rows, cols) in [(Iq4nl, 5, 2560), (Iq4nl, 6, 640), (Q8, 5, 2560), (Q8, 6, 640)] {
            let (w, _) = rows_and_input(format, rows, cols, 7);
            // 11 vectors: one pass of 8 and one of 3.
            let xs: Vec<Vec<f32>> = (0..11).map(|i| rows_and_input(format, 1, cols, 20 + i).1).collect();
            let mut got = vec![vec![0f32; rows]; xs.len()];
            let refs: Vec<&[f32]> = xs.iter().map(|x| x.as_slice()).collect();
            let mut outs: Vec<&mut [f32]> = got.iter_mut().map(|y| y.as_mut_slice()).collect();
            format.gemv_many(&w, &refs, &mut outs);
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            for (x, got) in xs.iter().zip(&got) {
                let mut want = vec![0f32; rows];
                format.gemv(&w, x, &mut want);
                assert_eq!(bits(&want), bits(got), "{format:?}");
            }
        }
    }

    #[test]
    fn tiles_give_the_kernel_s_bits() {
        // The tiled kernel against `many_avx512` as it is, to the bit: 1 to 16 vectors, row groups
        // and tiles that divide neither the rows nor the blocks, a tile of the whole row, one block.
        if !(is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("f16c")) {
            eprintln!("no AVX-512 on this CPU: the tiled kernel not checked");
            return;
        }
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (rows, cols) in [(37, 2048), (13, 512), (9, 2560)] {
            let (w, _) = rows_and_input(Iq4nl, rows, cols, 17);
            let xs: Vec<Vec<f32>> = (0..16).map(|i| rows_and_input(Iq4nl, 1, cols, 60 + i).1).collect();
            for g in 1..=16 {
                let refs: Vec<&[f32]> = xs[..g].iter().map(|x| x.as_slice()).collect();
                let mut want = vec![vec![0f32; rows]; g];
                for (xs, ys) in refs.chunks(8).zip(want.chunks_mut(8)) {
                    let mut outs: Vec<&mut [f32]> = ys.iter_mut().map(|y| y.as_mut_slice()).collect();
                    unsafe { by_count!(xs.len(), G => many_avx512::<Nl, G>(&w, xs, &mut outs)) }
                }
                let plans = [(8, 16 << 10, 16, 1), (5, 3000, 4, 1), (1, 1 << 20, 16, 1), (16, 128, 3, 2), (3, 7 << 10, 4, 4), (TILES.1.group, TILES.1.bytes, TILES.1.per, TILES.1.least)];
                for (group, bytes, per, least) in plans {
                    let mut got = vec![vec![0f32; rows]; g];
                    let mut outs: Vec<&mut [f32]> = got.iter_mut().map(|y| y.as_mut_slice()).collect();
                    gemv_tiled::<Nl>(&w, &refs, &mut outs, Tiles { group, bytes, per, least });
                    for i in 0..g {
                        assert_eq!(bits(&want[i]), bits(&got[i]), "{rows} x {cols}, vector {i} of {g}, group {group}, {bytes} bytes a tile, {per} a decode from {least}");
                    }
                }
            }
        }
    }

    #[test]
    fn avx2_kernels_give_the_avx512_bits() {
        // Run on any CPU with AVX2, whatever KEYHOLE_SIMD says: each AVX2 kernel on 1 to 8
        // vectors at once against the scalar reference, and where the CPU has AVX-512 against
        // the AVX-512 kernel to the bit.
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")) {
            eprintln!("no AVX2 on this CPU: its kernels not checked");
            return;
        }
        let avx512 = is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw");
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        // The sums of 16 lanes alone, of magnitudes far apart, where the order of the additions shows.
        if avx512 {
            use std::arch::x86_64::*;
            let mut next = random(13);
            for _ in 0..10_000 {
                let lanes: [f32; 16] = std::array::from_fn(|_| (next() as f32 / 2e9 - 1.0) * 2f32.powi(next() as i32 % 40 - 20));
                let (wide, two) = unsafe { (_mm512_reduce_add_ps(_mm512_loadu_ps(lanes.as_ptr())), sum16(_mm256_loadu_ps(lanes.as_ptr()), _mm256_loadu_ps(lanes.as_ptr().add(8)))) };
                assert_eq!(wide.to_bits(), two.to_bits(), "{lanes:?}");
            }
        }
        for (format, rows, cols) in [(Iq4nl, 7, 2560), (Iq4nl, 9, 640), (Q8, 7, 2560), (Q8, 9, 640)] {
            let (w, _) = rows_and_input(format, rows, cols, 5);
            let xs: Vec<Vec<f32>> = (0..8).map(|i| rows_and_input(format, 1, cols, 40 + i).1).collect();
            for g in 1..=8 {
                let refs: Vec<&[f32]> = xs[..g].iter().map(|x| x.as_slice()).collect();
                let (mut two, mut wide) = (vec![vec![0f32; rows]; g], vec![vec![0f32; rows]; g]);
                let mut outs: Vec<&mut [f32]> = two.iter_mut().map(|y| y.as_mut_slice()).collect();
                unsafe {
                    match format {
                        Iq4nl => by_count!(g, G => many_avx2::<Nl, G>(&w, &refs, &mut outs)),
                        Q8 => by_count!(g, G => q8_avx2::<G>(&w, &refs, &mut outs)),
                    }
                }
                if avx512 {
                    let mut outs: Vec<&mut [f32]> = wide.iter_mut().map(|y| y.as_mut_slice()).collect();
                    unsafe {
                        match format {
                            Iq4nl => by_count!(g, G => many_avx512::<Nl, G>(&w, &refs, &mut outs)),
                            Q8 => by_count!(g, G => q8_avx512::<G>(&w, &refs, &mut outs)),
                        }
                    }
                }
                for (i, x) in refs.iter().enumerate() {
                    let mut scalar = vec![0f32; rows];
                    format.gemv_plain(&w, x, &mut scalar);
                    close(&scalar, &two[i]);
                    if avx512 {
                        assert_eq!(bits(&wide[i]), bits(&two[i]), "{format:?}, {rows} x {cols}, vector {i} of {g}");
                    }
                }
            }
        }
    }

    /// Each code's level the nearest of 8 levels spread over the codes' table.
    fn of_code(format: Format) -> Vec<f32> {
        let eight: [f32; 8] = match format {
            Iq4nl => [-120.0, -80.0, -45.0, -15.0, 8.0, 33.0, 64.0, 105.0],
            Q8 => unreachable!("the 3-bit form is of the 4-bit packings"),
        };
        table(format).iter().map(|&v| *eight.iter().min_by(|a, b| (**a - v as f32).abs().total_cmp(&(**b - v as f32).abs())).unwrap()).collect()
    }

    #[test]
    fn the_3_bit_form_computes_what_its_levels_say() {
        for (format, rows, cols) in [(Iq4nl, 7, 2560), (Iq4nl, 5, 640)] {
            let (w, x) = rows_and_input(format, rows, cols, 3);
            let of_code = of_code(format);
            let levels = Levels::new(&of_code);
            assert!((0..16).all(|c| levels.level[levels.number[c] as usize] == of_code[c]) && levels.level[..8].windows(2).all(|l| l[0] < l[1]));
            let (mut small, mut by_scalar) = (vec![0u8; rows * format.row3_bytes(cols)], vec![0u8; rows * format.row3_bytes(cols)]);
            format.pack3(&w, &levels.number, &mut small);
            match format {
                Iq4nl => pack3_scalar::<Nl>(&w, &levels.number, &mut by_scalar),
                Q8 => unreachable!(),
            }
            assert!(small == by_scalar, "{format:?}: the fast packing differs from the scalar one");
            // Every weight as its code's level times the block's scale, summed in f64.
            let want = by_hand(format, &of_code.iter().map(|&v| v as f64).collect::<Vec<_>>(), &w, &x);
            let (mut fast, mut scalar) = (vec![0f32; rows], vec![0f32; rows]);
            format.gemv3(&levels, &small, &x, &mut fast);
            match format {
                Iq4nl => gemv3_scalar::<Nl>(&levels, &small, &x, &mut scalar),
                Q8 => unreachable!(),
            }
            close(&want, &fast);
            close(&want, &scalar);
        }
    }

    #[test]
    fn many_vectors_give_gemv3_to_the_bit() {
        for (format, rows, cols) in [(Iq4nl, 5, 640)] {
            let (w, _) = rows_and_input(format, rows, cols, 9);
            let levels = Levels::new(&of_code(format));
            let mut small = vec![0u8; rows * format.row3_bytes(cols)];
            format.pack3(&w, &levels.number, &mut small);
            let xs: Vec<Vec<f32>> = (0..11).map(|i| rows_and_input(format, 1, cols, 20 + i).1).collect();
            let mut got = vec![vec![0f32; rows]; xs.len()];
            let refs: Vec<&[f32]> = xs.iter().map(|x| x.as_slice()).collect();
            let mut outs: Vec<&mut [f32]> = got.iter_mut().map(|y| y.as_mut_slice()).collect();
            format.gemv3_many(&levels, &small, &refs, &mut outs);
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            for (x, got) in xs.iter().zip(&got) {
                let mut want = vec![0f32; rows];
                format.gemv3(&levels, &small, x, &mut want);
                assert_eq!(bits(&want), bits(got), "{format:?}");
            }
        }
    }
}
