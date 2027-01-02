//! Q4_K, IQ4_XS, Q3_K and Q2_K in order U: a few rows at a time are first written as units that `wide`'s kernels read, a nibble a weight that
//! names its level, and beside them the numbers that make a weight of its level. The numbers are the packing's, so the bits are those of
//! `plain`. (The packings whose weights are entries of a grid are `packed`'s and `narrow`'s.)

use super::plain::half;
use super::wide::{self, ROWS, Sums, Weights};
use super::{Kind, Matrix};
use crate::kquants::Kq;
use std::arch::x86_64::*;
use std::ops::Range;

/// A unit: 16 bytes of codes, byte j weight j's in its low half and weight j + 16's in its high one; then four floats, the factors of
/// weights 0 to 15 and of the others, and what is taken off of each, where the levels are whole numbers.
const UNIT: usize = 32;

/// Which levels the nibbles name: IQ4_XS's, whole numbers, Q3_K's.
const LEVELS_4XS: usize = 0;
const WHOLE_NUMBERS: usize = 1;
const LEVELS_3: usize = 2;
const LEVELS: [[f32; 16]; 3] = [
    [-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0],
    [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
    [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
];

/// Whether `product` computes a matrix in this packing.
pub(super) fn takes(kq: Kq) -> bool {
    matches!(kq, Kq::Q4k | Kq::Iq4xs | Kq::Q3k | Kq::Q2k)
}

struct Loose<const L: usize>;

impl<const L: usize> Loose<L> {
    const TOPS: [u16; 32] = wide::tops(&LEVELS[L]);
    const TOP_BYTES: [[u8; 16]; 2] = wide::top_bytes(&Self::TOPS);
}

impl<const L: usize> Weights<2> for Loose<L> {
    #[inline(always)]
    unsafe fn heads16(_: [*const u8; 2], _: usize) -> __m512i {
        _mm512_setzero_si512()
    }

    #[inline(always)]
    unsafe fn four16(codes: &[[__m512i; 4]; 2], k: usize, _: __m512i) -> [__m512; 4] {
        let [factor, less] = [_mm512_castsi512_ps(codes[1][k / 4]), _mm512_castsi512_ps(codes[1][2 + k / 4])];
        let mut four = wide::levels16(&Self::TOPS, codes[0][k % 4], k);
        for w in &mut four {
            *w = if L == WHOLE_NUMBERS { _mm512_fmsub_ps(*w, factor, less) } else { _mm512_mul_ps(*w, factor) };
        }
        four
    }

    #[inline(always)]
    unsafe fn heads8(_: *const u8, _: usize) -> __m256i {
        _mm256_setzero_si256()
    }

    #[inline(always)]
    unsafe fn four8(codes: &[[__m256i; 4]; 2], k: usize, _: __m256i) -> [__m256; 4] {
        let [factor, less] = [_mm256_castsi256_ps(codes[1][k / 4]), _mm256_castsi256_ps(codes[1][2 + k / 4])];
        let mut four = wide::levels8(&Self::TOP_BYTES, codes[0][k % 4], k);
        for w in &mut four {
            *w = if L == WHOLE_NUMBERS { _mm256_fmsub_ps(*w, factor, less) } else { _mm256_mul_ps(*w, factor) };
        }
        four
    }
}

/// The blocks from `stored` on, packed as `Kq::ALL[K]`, as units from `room` on.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn blocks_of<const K: usize>(blocks: usize, stored: *const u8, room: *mut u8) {
    for k in 0..blocks {
        let b = stored.add(k * Kq::ALL[K].block_bytes());
        _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1024).cast());
        _mm_prefetch::<_MM_HINT_T0>(b.wrapping_add(1088).cast());
        unpack(Kq::ALL[K], b, room.add(8 * UNIT * k));
    }
}

/// The block at `b` as eight units at `out`.
#[inline(always)]
unsafe fn unpack(kq: Kq, b: *const u8, out: *mut u8) {
    let byte = |at: usize| *b.add(at);
    let word = |at: usize| b.add(at).cast::<u16>().read_unaligned();
    let eight = |at: usize| b.add(at).cast::<u64>().read_unaligned();
    // Eight weights each: 0 to 7, 8 to 15, 16 to 23, 24 to 31, a byte a weight.
    let put = |u: usize, eights: [u64; 4], factors: [f32; 2], less: [f32; 2]| {
        let out = out.add(UNIT * u);
        out.cast::<[u64; 2]>().write_unaligned([eights[0] | eights[2] << 4, eights[1] | eights[3] << 4]);
        out.add(16).cast::<[[f32; 2]; 2]>().write_unaligned([factors, less]);
    };
    const THREES: u64 = 0x0303_0303_0303_0303;
    match kq {
        Kq::Iq4xs => (0..8).for_each(|u| {
            let scale = (byte(4 + u / 2) >> (4 * (u % 2)) & 15) as i32 | ((word(2) >> (2 * u) & 3) as i32) << 4;
            put(u, [eight(8 + 16 * u), eight(16 + 16 * u), 0, 0], [half(word(0)) * (scale - 32) as f32; 2], [0.0; 2]);
        }),
        Kq::Q4k => {
            // Bytes 32 c on have weights 64 c on in their low halves and weights 64 c + 32 on in their high ones.
            let [d, min] = [half(word(0)), half(word(2))];
            let low = 0x0f0f_0f0f_0f0f_0f0f;
            (0..8).for_each(|u| {
                let of = |k: usize| eight(16 + u / 2 * 32 + 8 * k) >> (4 * (u % 2)) & low;
                let q = b.add(4).cast::<[u8; 12]>().read_unaligned();
                let (scale, less) = if u < 4 { (q[u] & 63, q[u + 4] & 63) } else { (q[u + 4] & 15 | q[u - 4] >> 6 << 4, q[u + 4] >> 4 | q[u] >> 6 << 4) };
                put(u, std::array::from_fn(of), [d * scale as f32; 2], [min * less as f32; 2]);
            });
        }
        Kq::Q3k => {
            // 32 bytes of third bits, unit u's at bit u; 64 bytes of low two bits, each 32 of four units; the scales' low four bits and their upper two; d.
            let d = half(word(108));
            (0..8).for_each(|u| {
                let of = |k: usize| eight(32 + u / 4 * 32 + 8 * k) >> (2 * (u % 4)) & THREES | (eight(8 * k) >> u & 0x0101_0101_0101_0101) << 2;
                let factor = |i: usize| {
                    let g = 2 * u + i;
                    let scale = byte(96 + g % 8) >> (4 * (g / 8)) & 15 | (byte(104 + g % 4) >> (2 * (g / 4)) & 3) << 4;
                    d * (scale as i32 - 32) as f32
                };
                put(u, std::array::from_fn(of), std::array::from_fn(factor), [0.0; 2]);
            });
        }
        Kq::Q2k => {
            // 16 bytes of a scale and a minimum each, 64 bytes of codes, each 32 of four units; d and dmin.
            let [d, min] = [half(word(80)), half(word(82))];
            (0..8).for_each(|u| {
                let of = |k: usize| eight(16 + u / 4 * 32 + 8 * k) >> (2 * (u % 4)) & THREES;
                put(u, std::array::from_fn(of), std::array::from_fn(|i| d * (byte(2 * u + i) & 15) as f32), std::array::from_fn(|i| min * (byte(2 * u + i) >> 4) as f32));
            });
        }
        other => panic!("{} is not computed in order U", other.name()),
    }
}

/// Units of the most rows taken together of 16 blocks each, from a cache line's beginning on.
#[derive(Clone)]
#[repr(align(64))]
struct Room {
    _bytes: [u8; 64],
}

/// `wide::product` for a matrix of ggml's packings as a file has it.
///
/// # Safety
/// As `wide::product`'s.
pub unsafe fn product(sixteen: bool, m: &Matrix, rows: Range<usize>, xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    let Kind::Kq(kq) = m.kind else { panic!("{:?} is not one of ggml's packings", m.kind) };
    assert!(m.apart.is_none() && m.cols % 256 == 0 && rows.start <= rows.end && rows.end <= m.rows && xs.len() == ys.len());
    assert!(xs.iter().all(|x| x.len() == wide::turned(m.cols)) && ys.iter().all(|y| y.len() == rows.len()));
    match kq {
        Kq::Iq4xs => by::<LEVELS_4XS>(sixteen, kq, m, rows, xs, ys),
        Kq::Q4k | Kq::Q2k => by::<WHOLE_NUMBERS>(sixteen, kq, m, rows, xs, ys),
        Kq::Q3k => by::<LEVELS_3>(sixteen, kq, m, rows, xs, ys),
        other => panic!("{} is not computed in order U", other.name()),
    }
}

unsafe fn by<const L: usize>(sixteen: bool, kq: Kq, m: &Matrix, rows: Range<usize>, xs: &[&[f32]], ys: &mut [&mut [f32]]) {
    let (row, n, made) = (kq.row_bytes(m.cols), kq.block_bytes(), m.cols / 32 * UNIT);
    let at_once = if xs.len() == 1 { 4 } else { ROWS };
    let mut room = vec![Room { _bytes: [0; 64] }; at_once * made / 64];
    let room = std::slice::from_raw_parts_mut(room.as_mut_ptr().cast::<u8>(), at_once * made);
    let mut sums = std::mem::MaybeUninit::<Sums>::uninit();
    for first in rows.clone().step_by(at_once) {
        let some = at_once.min(rows.end - first);
        let stored = &m.codes[first * row..][..some * row];
        // By their places in `Kq::ALL`: Q4_K, IQ4_XS, Q2_K and Q3_K.
        macro_rules! by_kind {
            ($($k:literal)*) => { match kq { $( kq if kq == Kq::ALL[$k] => blocks_of::<$k>(stored.len() / n, stored.as_ptr(), room.as_mut_ptr()), )* _ => unreachable!("one of `Kq::ALL`") } };
        }
        by_kind!(0 3 4 5);
        // As a matrix of one of the kinds that `wide` has: a unit's bytes behind one another.
        let made = Matrix { kind: Kind::F32, rows: some, cols: m.cols, codes: room, heads: &[], code_step: UNIT, head_step: 0, apart: None };
        wide::whole_blocks::<Loose<L>, 2>(sixteen, &made, some, xs, sums.as_mut_ptr(), ys, first - rows.start);
    }
}
