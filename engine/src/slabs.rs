//! Matrix products for a dense model: large matrices in ggml's packings, all of whose weights every token needs. So what a
//! product takes is what its bytes take from the card's memory, if the arithmetic is cheap enough beside it; and as the card is at
//! its power limit all the while, every operation that is saved is time that is saved.
//!
//! **A slab** is 64 rows, and 64 threads go along it, a thread a row. What they load at a time lies side by side: vec4 k of 128
//! weights (a half-block) of row 0, of row 1, ... The bits of a half-block are laid out anew (`Form`), so that four weights become
//! four signed bytes of a word in few steps (`Quads`), the scales and their half float beside them. A packing's table lies in
//! workgroup memory: a lookup in a buffer would wait behind the weights that the other threads asked for.
//!
//! **The inputs are whole numbers of 16 bits** (`fix`): the greatest of each 128 inputs of a position sets a power of two, with which they
//! are rounded, to at most 32,639. A weight is a signed byte times its group's factor in every packing, but for BF16. So the products of a
//! group are whole numbers too, and their sum is exact in whatever order: X = 256 H + L, two products of four signed bytes with the
//! card's instruction for them (`precise::SDOT4`), or on a card without it the same sums another way (`singles`). Floats begin with a group's sum.
//!
//! **Order X of the sums**, the same for any number of positions and on both processors. For each half-block, from +0, group after group: b = fma(f32(sum
//! of the group), factor, b), and with a packing whose weights have a least value b = fma(f32(sum of the group's inputs), -least, b). For each quarter,
//! from +0, half-block after half-block: s = fma(b, 2^-k, s). A row is cut into parts (`cut`): stretches of at most 8,192 weights, each in four
//! parts of whole half-blocks (two or one where it has fewer); and a part into quarters of whole half-blocks, as near to equal as they can be. A part's
//! quarters are added one after another, ((q0 + q1) + q2) + q3, and so are a row's parts. The kernel (`few`) gives each part to a workgroup of
//! its own, or each quarter where a matrix is so small that the card would have too few threads at work, and leaves these sums side by side:
//! `Sums` says which, and whoever reads them adds them up. With BF16 a quarter is one fused multiply-add after another, from +0, on floats.
//!
//! `lay` brings a matrix from the file's bytes into this layout; `Form` says where everything is, and the kernels' text, `lay` and the
//! twins all read it there.

use crate::kquant_grids as grids;
use crate::kquants::Kq;
use crate::nemo_kernels::products::{Old, Weights};
use crate::nemo_kernels::{Access, Bound, Kernel, POS, fast};
use crate::precise::SDOT4;
use std::sync::Arc;

pub mod coarse;
pub mod own;
pub mod singles;
pub mod units;

/// Rows of a slab, and weights of a half-block.
pub const ROWS: usize = 64;
pub const HALF: usize = 128;
/// Slabs of a workgroup, which share the packing's table.
const SLABS: usize = 4;
/// The most weights of a stretch.
const STRETCH: usize = 8192;
/// Positions whose inputs lie side by side, and what each half-block has of them: elements of 64 bytes, a power of two, so that the places in it are
/// parts of an instruction. First the numbers, 32 of a position an element, [4][16 positions]; then the powers of two that undo the rounding's, of 16
/// positions; and the sums of 16 numbers, [8][16 positions], and of 32, [4][16 positions].
pub const SIDE: usize = 16;
const ELEMENTS: usize = 128;
/// From runs of so many positions on a product is bound by the computing too, and not by the matrix's bytes alone.
const LONG: usize = 4;
const POWERS: usize = 64;
const SUMS_16: usize = 65;
const SUMS_32: usize = 73;
/// What a byte of an IQ1 packing is too great by, in eighths of its grid's steps.
const MOVED: i32 = 9;
/// The greatest number that an input becomes: the upper of its two bytes, rounded up, is still a signed byte.
const GREATEST: i32 = 32_639;

/// How order T cuts a row: so many parts of so many half-blocks each.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Cut {
    pub parts: usize,
    pub halves: usize,
}

impl Cut {
    fn quarters(&self) -> usize {
        self.halves.min(4)
    }

    /// The half-block of its part where quarter `i` begins; the part's end for the one behind the last.
    fn quarter(&self, i: usize) -> usize {
        (i * self.halves).div_ceil(self.quarters())
    }

    fn quarter_text(&self, i: &str) -> String {
        let n = self.quarters();
        format!("({i} * {}u + {}u) / {n}u", self.halves, n - 1)
    }
}

/// The sums of a row that a product leaves: its parts, or all their quarters.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Sums {
    pub parts: usize,
    /// 1: a part's quarters are added up.
    pub quarters: usize,
}

impl std::fmt::Display for Sums {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        if self.quarters == 1 { write!(f, "{}", self.parts) } else { write!(f, "{}x{}", self.parts, self.quarters) }
    }
}

impl Sums {
    /// A row that is whole.
    pub const WHOLE: Sums = Sums { parts: 1, quarters: 1 };

    /// What `few` leaves of a matrix. Quarters where the parts would be fewer than some thousand threads' worth of work: on an RX 7900 GRE
    /// 4,096 x 6,656 took 38 us at 8 positions by its parts, for 20 of its bytes.
    pub fn of(rows: usize, cols: usize) -> Sums {
        let cut = cut(cols);
        Sums { parts: cut.parts, quarters: if rows.div_ceil(ROWS) * cut.parts < 1000 { cut.quarters() } else { 1 } }
    }

    pub fn count(&self) -> usize {
        self.parts * self.quarters
    }

    /// The whole sum in a kernel's text: `each(i)` is the text of sum i, `add` the function that adds two.
    pub fn text(&self, add: &str, each: impl Fn(usize) -> String) -> String {
        let fold = |n: usize, of: &dyn Fn(usize) -> String| (1..n).fold(of(0), |sum, i| format!("{add}({sum}, {})", of(i)));
        fold(self.parts, &|p| fold(self.quarters, &|q| each(p * self.quarters + q)))
    }

    /// The same in Rust.
    pub fn whole(&self, each: impl Fn(usize) -> f32) -> f32 {
        let part = |p: usize| (1..self.quarters).fold(each(p * self.quarters), |sum, q| sum + each(p * self.quarters + q));
        (1..self.parts).fold(part(0), |sum, p| sum + part(p))
    }
}

pub fn cut(cols: usize) -> Cut {
    let parts = parts(cols).unwrap_or_else(|| panic!("rows of {cols} weights do not divide into equal parts"));
    Cut { parts, halves: cols / HALF / parts }
}

fn parts(cols: usize) -> Option<usize> {
    [4, 2, 1].map(|p| p * cols.div_ceil(STRETCH)).into_iter().find(|p| cols > 0 && cols % 256 == 0 && cols / HALF % p == 0)
}

/// Whether there are products for rows of so many weights: whole blocks, and equal parts of them.
pub fn cuts(cols: usize) -> bool {
    parts(cols).is_some()
}

/// Where a field of a half-block lies, in bits from the first word: of the half-block's own words, or of those its block has once.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum At {
    Half(usize),
    Shared(usize),
    /// In the block's words, those of its second half so many bits further on.
    Own(usize, usize),
    /// Eight bits here and the upper eight there, in the block's words.
    Split(usize, usize),
}

/// How four weights become the four bytes of a word.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Quads {
    /// A code of eight bits and four signs behind it say which entry of the table, one for each with each of the signs.
    Signed,
    /// A code of `width` bits for `per` weights says which entry; the signs of 32 weights are a word, from word `signs` on: that of weight k of quad q
    /// at bit q + 8 k.
    Coded { width: usize, per: usize, signs: usize },
    /// A code as before, and a bit for so many weights, from bit `shift` on, that says which way they are moved: the entry is 8 g + 10, the byte that or
    /// two less, and the weight is `MOVED` less than the byte: so no byte is below nought and borrows of the next.
    Moved { width: usize, per: usize, shift: usize, each: usize },
    /// Two codes of four bits say which entry, of two weights.
    Pairs,
    /// Whole numbers in planes of so many bits of each weight, the lowest first: words whose byte k has weight k of quad 0, of quad 1, ... They become
    /// so many of a byte's bits, from bit `up` on: numbers with a sign are its upper ones, 2^up times too great, and a byte's sign is theirs.
    Planes { bits: &'static [usize], up: usize },
    /// The upper half of an f32, for a product in floats.
    Bf16,
}

/// The layout of a packing.
#[derive(Clone, Copy, Debug)]
struct Form {
    /// vec4s and single words a half-block, and words a block.
    vecs: usize,
    words: usize,
    shared: usize,
    quads: Quads,
    /// Scale i, for `group` weights, at so many bits from the one before; and the least weights' beside them.
    scale: Option<(At, usize, usize)>,
    group: usize,
    low: Option<At>,
    /// The half float, one for so many weights, and the least weights': one for the block where `low` has a number for each group, else one beside each `d`.
    d: (At, usize),
    dmin: Option<At>,
}

use At::*;

impl Form {
    fn of(weights: Weights) -> Form {
        let base = Form { vecs: 0, words: 0, shared: 0, quads: Quads::Bf16, scale: None, group: 32, low: None, d: (Half(0), HALF), dmin: None };
        match weights {
            Weights::Kq(kq) => match kq {
                Kq::Iq3xxs => Form { vecs: 3, words: 1, quads: Quads::Signed, scale: Some((Half(400), 4, 4)), d: (Half(384), HALF), ..base },
                Kq::Iq3s => Form { vecs: 3, words: 2, quads: Quads::Coded { width: 9, per: 4, signs: 9 }, scale: Some((Half(432), 4, 4)), d: (Half(416), HALF), ..base },
                Kq::Iq2s => Form { vecs: 2, words: 2, shared: 1, quads: Quads::Coded { width: 10, per: 8, signs: 5 }, scale: Some((Half(288), 4, 4)), group: 16, d: (Shared(0), HALF), ..base },
                Kq::Iq2xs => Form { vecs: 2, words: 2, quads: Quads::Coded { width: 9, per: 8, signs: 5 }, scale: Some((Half(288), 4, 4)), group: 16, d: (Half(144), HALF), ..base },
                Kq::Iq2xxs => Form { vecs: 2, words: 1, quads: Quads::Coded { width: 8, per: 8, signs: 4 }, scale: Some((Half(272), 4, 4)), d: (Half(256), HALF), ..base },
                Kq::Iq1s => Form { vecs: 1, words: 2, shared: 1, quads: Quads::Moved { width: 11, per: 8, shift: 188, each: 32 }, scale: Some((Half(176), 3, 3)), d: (Shared(0), HALF), ..base },
                Kq::Iq1m => Form { vecs: 1, words: 2, shared: 2, quads: Quads::Moved { width: 11, per: 8, shift: 176, each: 8 }, scale: Some((Own(0, 32), 3, 3)), group: 16, d: (Split(24, 56), HALF), ..base },
                Kq::Q2k => Form { vecs: 2, words: 2, shared: 1, quads: Quads::Planes { bits: &[2], up: 0 }, scale: Some((Half(256), 4, 8)), group: 16, low: Some(Half(260)), d: (Shared(0), HALF), dmin: Some(Shared(16)), ..base },
                Kq::Q3k => Form { vecs: 3, words: 2, quads: Quads::Planes { bits: &[2, 1], up: 5 }, scale: Some((Half(384), 6, 6)), group: 16, d: (Half(432), HALF), ..base },
                Kq::Q20 => Form { vecs: 2, words: 1, quads: Quads::Planes { bits: &[2], up: 6 }, d: (Half(256), 64), ..base },
                Kq::Iq4xs => Form { vecs: 4, shared: 2, quads: Quads::Pairs, scale: Some((Own(0, 32), 6, 6)), d: (Split(24, 56), HALF), ..base },
                Kq::Q4k => Form { vecs: 4, shared: 4, quads: Quads::Planes { bits: &[4], up: 0 }, scale: Some((Own(32, 48), 6, 6)), low: Some(Own(56, 48)), d: (Shared(0), HALF), dmin: Some(Shared(16)), ..base },
                Kq::Q5k => Form { vecs: 5, shared: 4, quads: Quads::Planes { bits: &[4, 1], up: 0 }, scale: Some((Own(32, 48), 6, 6)), low: Some(Own(56, 48)), d: (Shared(0), HALF), dmin: Some(Shared(16)), ..base },
                Kq::Q6k => Form { vecs: 6, words: 2, shared: 1, quads: Quads::Planes { bits: &[4, 2], up: 2 }, scale: Some((Half(768), 8, 8)), group: 16, d: (Shared(0), HALF), ..base },
                Kq::Mxfp4 => panic!("no matrix of a dense model is in MXFP4"),
            },
            Weights::Q8 => Form { vecs: 8, words: 2, quads: Quads::Planes { bits: &[8], up: 0 }, d: (Half(1024), 32), ..base },
            Weights::Bf16 => Form { vecs: 16, ..base },
            Weights::Old(old) => match old {
                Old::Q40 => Form { vecs: 4, words: 2, quads: Quads::Planes { bits: &[4], up: 4 }, d: (Half(512), 32), ..base },
                Old::Q41 => Form { vecs: 4, words: 4, quads: Quads::Planes { bits: &[4], up: 0 }, d: (Half(512), 32), dmin: Some(Half(576)), ..base },
                Old::Q50 => Form { vecs: 5, words: 2, quads: Quads::Planes { bits: &[4, 1], up: 3 }, d: (Half(640), 32), ..base },
                Old::Q51 => Form { vecs: 5, words: 4, quads: Quads::Planes { bits: &[4, 1], up: 0 }, d: (Half(640), 32), dmin: Some(Half(704)), ..base },
                Old::Iq4nl => Form { vecs: 4, words: 2, quads: Quads::Pairs, d: (Half(512), 32), ..base },
            },
            other => panic!("no layout for {other}"),
        }
    }

    /// What a group's factor is where the packing has no scales: this times its half float, for its numbers are so many times too great.
    fn bare(&self) -> f32 {
        if let Quads::Planes { up, .. } = self.quads { 1.0 / (1u32 << up) as f32 } else { 1.0 }
    }

    /// Which of the half floats is group `g`'s.
    fn half_of(&self, g: usize) -> usize {
        g * self.group / self.d.1
    }

    /// Words of a half-block, and of a block, for one row.
    fn half(&self) -> usize {
        4 * self.vecs + self.words
    }

    fn block(&self) -> usize {
        2 * self.half() + self.shared
    }
}

/// Whether there is a product for it here.
pub fn has(weights: Weights) -> bool {
    !matches!(weights, Weights::Kq(Kq::Mxfp4) | Weights::Mxfp4 | Weights::F32)
}

/// Whether its product takes whole numbers (`fix`), not floats; and whether it takes their sums too.
pub fn whole_inputs(weights: Weights) -> bool {
    weights != Weights::Bf16
}

pub fn takes_sums(weights: Weights) -> bool {
    let form = Form::of(weights);
    form.dmin.is_some() || matches!(form.quads, Quads::Moved { .. })
}

/// The packing that a kernel's marker names.
fn named(name: &str) -> Option<Weights> {
    std::iter::once(Weights::Q8).chain(Kq::ALL.map(Weights::Kq)).chain(Old::ALL.map(Weights::Old)).find(|w| w.to_string() == name)
}

/// Bytes of a matrix in this layout, its rows filled up to whole workgroups.
pub fn bytes(weights: Weights, rows: usize, cols: usize) -> usize {
    rows.next_multiple_of(ROWS * SLABS * 2) * (cols / 256) * Form::of(weights).block() * 4
}

/// Bytes of a row as the file has it.
pub fn file_row(weights: Weights, cols: usize) -> usize {
    match weights {
        Weights::Kq(kq) => kq.row_bytes(cols),
        Weights::Old(old) => cols / 32 * old.unit(),
        Weights::Q8 => cols / 32 * 34,
        Weights::Bf16 => 2 * cols,
        other => panic!("no layout for {other}"),
    }
}

// ---- the packings' fields, from the file's blocks

/// A block of 256 weights by its fields. Signs: bit j of word j / 32 for weight j.
struct Fields {
    codes: [u16; 256],
    /// Instead of codes, for a packing in planes: byte k of word q has weight 4 q + k.
    quads: [u32; 64],
    signs: [u32; 8],
    scales: [u8; 16],
    lows: [u8; 16],
    shifts: [bool; 32],
    d: [u16; 8],
    dmin: [u16; 8],
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

/// Q4_K's and Q5_K's eight scales and eight minimums of six bits (ggml's `get_scale_min_k4`).
fn scales_and_lows(q: &[u8], f: &mut Fields) {
    for j in 0..4 {
        f.scales[j] = q[j] & 63;
        f.lows[j] = q[j + 4] & 63;
        f.scales[j + 4] = (q[j + 8] & 15) | (q[j] >> 6) << 4;
        f.lows[j + 4] = (q[j + 8] >> 4) | (q[j + 4] >> 6) << 4;
    }
}

/// Eight signs of an entry of `ksigns_iq2xs`.
fn eight(seven: usize) -> u32 {
    grids::KSIGNS_IQ2XS[seven] as u32
}

fn fields(weights: Weights, b: &[u8]) -> Fields {
    let mut f = Fields { codes: [0; 256], quads: [0; 64], signs: [0; 8], scales: [0; 16], lows: [0; 16], shifts: [false; 32], d: [0; 8], dmin: [0; 8] };
    // The i-th four bytes, and one bit, two or four of each byte.
    let four = |b: &[u8], i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap());
    const ONES: u32 = 0x0101_0101;
    let nibble = |b: &[u8], i: usize| if i % 2 == 0 { b[i / 2] & 15 } else { b[i / 2] >> 4 };
    match weights {
        Weights::Q8 => {
            for (k, unit) in b.chunks_exact(34).enumerate() {
                f.d[k] = u16_at(unit, 0);
                (0..8).for_each(|i| f.quads[8 * k + i] = four(&unit[2..], i));
            }
        }
        Weights::Bf16 => (0..256).for_each(|i| f.codes[i] = u16_at(b, 2 * i)),
        Weights::Old(old) => {
            for (k, unit) in b.chunks_exact(old.unit()).enumerate() {
                f.d[k] = u16_at(unit, 0);
                let after = match old {
                    Old::Q41 | Old::Q51 => {
                        f.dmin[k] = u16_at(unit, 2);
                        4
                    }
                    _ => 2,
                };
                // Byte l of sixteen has weight l below and l + 16 above; bit j of the word before them is weight j's fifth.
                let (fifths, q) = match old {
                    Old::Q50 | Old::Q51 => (four(&unit[after..], 0), &unit[after + 4..]),
                    _ => (0, &unit[after..]),
                };
                if old == Old::Iq4nl {
                    for l in 0..8 {
                        f.codes[16 * k + l] = (q[2 * l] & 15) as u16 | ((q[2 * l + 1] & 15) as u16) << 4;
                        f.codes[16 * k + 8 + l] = (q[2 * l] >> 4) as u16 | ((q[2 * l + 1] >> 4) as u16) << 4;
                    }
                    continue;
                }
                // Code - 8 in four bits, or code - 16 in five.
                let turned = match old {
                    Old::Q40 => 8 * ONES,
                    Old::Q50 => 16 * ONES,
                    _ => 0,
                };
                for i in 0..8 {
                    let fifth: u32 = (0..4).map(|l| (fifths >> (4 * i + l) & 1) << (8 * l + 4)).sum();
                    f.quads[8 * k + i] = (four(q, i % 4) >> (4 * (i / 4)) & 15 * ONES | fifth) ^ turned;
                }
            }
        }
        Weights::Kq(Kq::Q4k) => {
            (f.d[0], f.dmin[0]) = (u16_at(b, 0), u16_at(b, 2));
            scales_and_lows(&b[4..16], &mut f);
            // Byte l of a chunk of 64 has weight l below and l + 32 above.
            for (c, q) in b[16..].chunks_exact(32).enumerate() {
                for i in 0..8 {
                    (f.quads[16 * c + i], f.quads[16 * c + 8 + i]) = (four(q, i) & 15 * ONES, four(q, i) >> 4 & 15 * ONES);
                }
            }
        }
        Weights::Kq(Kq::Q5k) => {
            (f.d[0], f.dmin[0]) = (u16_at(b, 0), u16_at(b, 2));
            scales_and_lows(&b[4..16], &mut f);
            let (high, low) = b[16..].split_at(32);
            for (c, q) in low.chunks_exact(32).enumerate() {
                for i in 0..8 {
                    let above = |up: usize| (four(high, i) >> (2 * c + up) & ONES) << 4;
                    (f.quads[16 * c + i], f.quads[16 * c + 8 + i]) = (four(q, i) & 15 * ONES | above(0), four(q, i) >> 4 & 15 * ONES | above(1));
                }
            }
        }
        Weights::Kq(Kq::Q6k) => {
            f.d[0] = u16_at(b, 208);
            (0..16).for_each(|s| f.scales[s] = b[192 + s]);
            for n in 0..2 {
                let (low, high) = (&b[64 * n..], &b[128 + 32 * n..]);
                for q in 0..4 {
                    for i in 0..8 {
                        let below = four(&low[32 * (q % 2)..], i) >> (4 * (q / 2)) & 15 * ONES;
                        f.quads[32 * n + 8 * q + i] = (below | (four(high, i) >> (2 * q) & 3 * ONES) << 4) ^ 32 * ONES; // code - 32 in six bits
                    }
                }
            }
        }
        Weights::Kq(Kq::Iq4xs) => {
            f.d[0] = u16_at(b, 0);
            let high = u16_at(b, 2);
            (0..8).for_each(|s| f.scales[s] = nibble(&b[4..8], s) | ((high >> (2 * s) & 3) as u8) << 4);
            for (s, q) in b[8..].chunks_exact(16).enumerate() {
                for l in 0..8 {
                    f.codes[16 * s + l] = (q[2 * l] & 15) as u16 | ((q[2 * l + 1] & 15) as u16) << 4;
                    f.codes[16 * s + 8 + l] = (q[2 * l] >> 4) as u16 | ((q[2 * l + 1] >> 4) as u16) << 4;
                }
            }
        }
        Weights::Kq(Kq::Q2k) => {
            (f.d[0], f.dmin[0]) = (u16_at(b, 80), u16_at(b, 82));
            (0..16).for_each(|s| (f.scales[s], f.lows[s]) = (b[s] & 15, b[s] >> 4));
            for (n, q) in b[16..80].chunks_exact(32).enumerate() {
                (0..32).for_each(|i| f.quads[32 * n + i] = four(q, i % 8) >> (2 * (i / 8)) & 3 * ONES);
            }
        }
        Weights::Kq(Kq::Q3k) => {
            f.d[0] = u16_at(b, 108);
            let s = &b[96..108];
            (0..16).for_each(|j| f.scales[j] = (if j < 8 { s[j] & 15 } else { s[j - 8] >> 4 }) | (s[8 + j % 4] >> (2 * (j / 4)) & 3) << 4);
            for i in 0..64 {
                let (n, j, i_) = (i / 32, i % 32 / 8, i % 8);
                let (below, above) = (four(&b[32 + 32 * n..], i_) >> (2 * j) & 3 * ONES, four(b, i_) >> (4 * n + j) & ONES);
                f.quads[i] = (below | above << 2) ^ 4 * ONES; // code - 4 in three bits
            }
        }
        Weights::Kq(Kq::Q20) => {
            for (k, unit) in b.chunks_exact(18).enumerate() {
                f.d[k] = u16_at(unit, 0);
                // 1 - code in two bits, and the half float with the other sign: -2 to 1 where code - 1 is -1 to 2.
                f.d[k] ^= 0x8000;
                (0..16).for_each(|i| f.quads[16 * k + i] = (0..4).map(|j| (1 + 4 - (unit[2 + i] as u32 >> (2 * j) & 3) & 3) << (8 * j)).sum());
            }
        }
        Weights::Kq(Kq::Iq3s) => {
            f.d[0] = u16_at(b, 0);
            (0..64).for_each(|g| f.codes[g] = b[2 + g] as u16 | ((b[66 + g / 8] >> (g % 8) & 1) as u16) << 8);
            (0..8).for_each(|s| f.signs[s] = u32::from_le_bytes(b[74 + 4 * s..78 + 4 * s].try_into().unwrap()));
            (0..8).for_each(|s| f.scales[s] = nibble(&b[106..110], s));
        }
        Weights::Kq(Kq::Iq3xxs) => {
            f.d[0] = u16_at(b, 0);
            (0..64).for_each(|g| f.codes[g] = b[2 + g] as u16);
            for s in 0..8 {
                let word = u32::from_le_bytes(b[66 + 4 * s..70 + 4 * s].try_into().unwrap());
                f.signs[s] = (0..4).map(|l| eight((word >> (7 * l) & 127) as usize) << (8 * l)).sum();
                f.scales[s] = (word >> 28) as u8;
            }
        }
        Weights::Kq(Kq::Iq2xxs) => {
            f.d[0] = u16_at(b, 0);
            for s in 0..8 {
                let unit = &b[2 + 8 * s..10 + 8 * s];
                (0..4).for_each(|l| f.codes[4 * s + l] = unit[l] as u16);
                let word = u32::from_le_bytes(unit[4..8].try_into().unwrap());
                f.signs[s] = (0..4).map(|l| eight((word >> (7 * l) & 127) as usize) << (8 * l)).sum();
                f.scales[s] = (word >> 28) as u8;
            }
        }
        Weights::Kq(Kq::Iq2xs) => {
            f.d[0] = u16_at(b, 0);
            for i in 0..32 {
                let q = u16_at(b, 2 + 2 * i);
                f.codes[i] = q & 511;
                f.signs[i / 4] |= eight((q >> 9) as usize) << (8 * (i % 4));
            }
            (0..16).for_each(|s| f.scales[s] = nibble(&b[66..74], s));
        }
        Weights::Kq(Kq::Iq2s) => {
            f.d[0] = u16_at(b, 0);
            for i in 0..32 {
                f.codes[i] = b[2 + i] as u16 | ((b[66 + i / 4] >> (2 * (i % 4)) & 3) as u16) << 8;
                f.signs[i / 4] |= (b[34 + i] as u32) << (8 * (i % 4));
            }
            (0..16).for_each(|s| f.scales[s] = nibble(&b[74..82], s));
        }
        Weights::Kq(Kq::Iq1s) => {
            f.d[0] = u16_at(b, 0);
            for s in 0..8 {
                let high = u16_at(b, 34 + 2 * s);
                (0..4).for_each(|l| f.codes[4 * s + l] = b[2 + 4 * s + l] as u16 | (high >> (3 * l) & 7) << 8);
                f.scales[s] = (high >> 12 & 7) as u8;
                f.shifts[s] = high & 0x8000 != 0;
            }
        }
        Weights::Kq(Kq::Iq1m) => {
            let sc: [u16; 4] = std::array::from_fn(|i| u16_at(b, 48 + 2 * i));
            f.d[0] = sc[0] >> 12 | sc[1] >> 8 & 0xf0 | sc[2] >> 4 & 0xf00 | sc[3] & 0xf000;
            for i in 0..32 {
                let high = b[32 + i / 2] >> (4 * (i % 2)) & 15;
                f.codes[i] = b[i] as u16 | ((high & 7) as u16) << 8;
                f.shifts[i] = high & 8 != 0;
            }
            (0..16).for_each(|s| f.scales[s] = (sc[s / 4] >> (3 * (s % 4)) & 7) as u8);
        }
        other => panic!("no layout for {other}"),
    }
    f
}

/// The signs of 32 weights, bit j for weight j, as the kernels take them: that of weight k of quad q at bit q + 8 k.
fn sign_word(signs: u32) -> u32 {
    (0..32).map(|j| (signs >> j & 1) << (j / 4 + 8 * (j % 4))).sum()
}

/// `sign_word` by bytes.
fn sign_words() -> &'static [[u32; 256]; 4] {
    static TABLE: std::sync::OnceLock<Box<[[u32; 256]; 4]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| Box::new(std::array::from_fn(|k| std::array::from_fn(|b| sign_word((b as u32) << (8 * k))))))
}

fn set(words: &mut [u32], bit: usize, value: u32) {
    let wide = (value as u64) << (bit % 32);
    words[bit / 32] |= wide as u32;
    if wide >> 32 != 0 {
        words[bit / 32 + 1] |= (wide >> 32) as u32;
    }
}

fn get(words: &[u32], bit: usize, width: usize) -> u32 {
    let next = if bit % 32 + width > 32 { words[bit / 32 + 1] as u64 } else { 0 };
    ((words[bit / 32] as u64 | next << 32) >> (bit % 32)) as u32 & ((1u64 << width) - 1) as u32
}

/// The words of a block of one row: those of its two halves, then those it has once.
fn words_of(form: &Form, f: &Fields, words: &mut [u32]) {
    words.fill(0);
    let (halves, shared) = words.split_at_mut(2 * form.half());
    let signs = sign_words();
    for (h, own) in halves.chunks_exact_mut(form.half()).enumerate() {
        match form.quads {
            Quads::Signed => (0..32).for_each(|q| set(own, 12 * q, f.codes[32 * h + q] as u32 | (f.signs[4 * h + q / 8] >> (4 * (q % 8)) & 15) << 8)),
            Quads::Coded { width, per, .. } | Quads::Moved { width, per, .. } => (0..HALF / per).for_each(|i| set(own, i * width, f.codes[h * (HALF / per) + i] as u32)),
            Quads::Pairs => (0..64).for_each(|i| own[i / 4] |= (f.codes[64 * h + i] as u32) << (8 * (i % 4))),
            Quads::Planes { bits: planes, .. } => {
                for (q, &four) in f.quads[32 * h..32 * h + 32].iter().enumerate() {
                    let (mut left, mut word) = (four, 0);
                    for &b in planes {
                        let (quads, mask) = (8 / b, ((1u32 << b) - 1) * 0x0101_0101);
                        own[word + q / quads] |= (left & mask) << (b * (q % quads));
                        left = (left & !mask) >> (b % 8);
                        word += 4 * b;
                    }
                }
            }
            Quads::Bf16 => (0..HALF).for_each(|i| own[i / 2] |= (f.codes[h * HALF + i] as u32) << (16 * (i % 2))),
        }
        if let Quads::Coded { signs: first, .. } = form.quads {
            for s in 0..4 {
                let b = f.signs[4 * h + s].to_le_bytes();
                own[first + s] = signs[0][b[0] as usize] | signs[1][b[1] as usize] | signs[2][b[2] as usize] | signs[3][b[3] as usize];
            }
        }
        let mut put = |at: At, i: usize, stride: usize, value: u32| match at {
            Half(bit) => set(own, bit + i * stride, value),
            Shared(bit) if h == 0 => set(shared, bit + i * stride, value),
            Shared(_) => {}
            Own(bit, far) => set(shared, bit + h * far + i * stride, value),
            Split(a, b) if h == 0 => {
                set(shared, a, value & 255);
                set(shared, b, value >> 8);
            }
            Split(..) => {}
        };
        let groups = HALF / form.group;
        if let Some((at, _, stride)) = form.scale {
            (0..groups).for_each(|i| put(at, i, stride, f.scales[h * groups + i] as u32));
            if let Some(low) = form.low {
                (0..groups).for_each(|i| put(low, i, stride, f.lows[h * groups + i] as u32));
            }
        }
        if let Quads::Moved { shift, each, .. } = form.quads {
            (0..HALF / each).for_each(|i| put(Half(shift), i, 1, f.shifts[h * (HALF / each) + i] as u32));
        }
        if form.quads != Quads::Bf16 {
            let (at, per) = form.d;
            // One for the whole block stands in both of its halves.
            (0..HALF / per).for_each(|i| put(at, i, 16, f.d[if per == HALF { 0 } else { h * (HALF / per) + i }] as u32));
        }
        if let Some(at) = form.dmin {
            let here = if form.low.is_some() { 1 } else { HALF / form.d.1 };
            (0..here).for_each(|i| put(at, i, 16, f.dmin[if here == 1 { 0 } else { h * here + i }] as u32));
        }
    }
}

/// Where word i of a block of row r of a slab lies, from the block's first word on.
fn place(form: &Form, i: usize, r: usize) -> usize {
    let (h, k) = (i / form.half(), i % form.half());
    if h == 2 {
        return ROWS * (2 * form.half() + k) + r;
    }
    let first = h * ROWS * form.half();
    if k < 4 * form.vecs { first + (k / 4 * ROWS + r) * 4 + k % 4 } else { first + ROWS * k + r }
}

/// Slab `s` of a matrix (its rows 64 s to 64 s + 63) from the rows' bytes as the file has them, one behind another, into its place: `to` is
/// the slab's memory. Rows past the last are zeros.
pub fn lay_slab(weights: Weights, cols: usize, rows: &[u8], to: &mut [u32]) {
    let form = Form::of(weights);
    let (row, blocks) = (file_row(weights, cols), cols / 256);
    assert!(rows.len() % row == 0 && rows.len() <= ROWS * row && to.len() == ROWS * blocks * form.block());
    let block = row / blocks;
    if rows.len() < ROWS * row {
        to.fill(0);
    }
    // Where each word of a block goes, but for the row.
    let at: Vec<(usize, usize)> = (0..form.block()).map(|i| (place(&form, i, 0), place(&form, i, 1) - place(&form, i, 0))).collect();
    let mut words = vec![0u32; form.block()];
    for (b, to) in to.chunks_exact_mut(ROWS * form.block()).enumerate() {
        for (r, from) in rows.chunks_exact(row).enumerate() {
            words_of(&form, &fields(weights, &from[b * block..(b + 1) * block]), &mut words);
            for (word, &(first, step)) in words.iter().zip(&at) {
                to[first + r * step] = *word;
            }
        }
    }
}

/// Bytes of a slab.
pub fn slab_bytes(weights: Weights, cols: usize) -> usize {
    ROWS * (cols / 256) * Form::of(weights).block() * 4
}

/// A whole matrix, for the tests and for small ones.
pub fn lay(weights: Weights, rows: usize, cols: usize, file: &[u8]) -> Vec<u32> {
    let row = file_row(weights, cols);
    assert_eq!(file.len(), rows * row, "{rows} rows of {cols} weights in {weights}");
    let mut all = vec![0u32; bytes(weights, rows, cols) / 4];
    for (from, to) in file.chunks(ROWS * row).zip(all.chunks_exact_mut(slab_bytes(weights, cols) / 4)) {
        lay_slab(weights, cols, from, to);
    }
    all
}

// ---- the values, in Rust and in the kernels' text

/// The number that a half float is.
pub fn whole(h: u16) -> f32 {
    let (sign, e, m) = ((h as u32 & 0x8000) << 16, h as u32 >> 10 & 31, h as u32 & 0x3ff);
    match e {
        0 => f32::from_bits(sign | (m as f32 / 16_777_216.0).to_bits()),
        31 => f32::from_bits(sign | 0x7f80_0000 | m << 13),
        _ => f32::from_bits(sign | (e + 112) << 23 | m << 13),
    }
}

/// IQ4_XS's levels (ggml's kvalues_iq4nl).
const LEVELS: [i32; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// The weights that a code of a packing with a table stands for, without signs and scale.
fn values(weights: Weights, code: usize) -> [i32; 8] {
    let mut v = [0i32; 8];
    let mut from = |some: &mut dyn Iterator<Item = i32>| v.iter_mut().zip(some).for_each(|(v, s)| *v = s);
    match weights {
        Weights::Kq(Kq::Iq3s) => from(&mut grids::IQ3S_GRID[code].to_le_bytes().into_iter().map(i32::from)),
        Weights::Kq(Kq::Iq3xxs) => from(&mut grids::IQ3XXS_GRID[code].to_le_bytes().into_iter().map(i32::from)),
        Weights::Kq(Kq::Iq2s) => from(&mut grids::IQ2S_GRID[code].to_le_bytes().into_iter().map(i32::from)),
        Weights::Kq(Kq::Iq2xs) => from(&mut grids::IQ2XS_GRID[code].to_le_bytes().into_iter().map(i32::from)),
        Weights::Kq(Kq::Iq2xxs) => from(&mut grids::IQ2XXS_GRID[code].to_le_bytes().into_iter().map(i32::from)),
        Weights::Kq(Kq::Iq1s | Kq::Iq1m) => from(&mut grids::IQ1S_GRID[code].to_le_bytes().into_iter().map(|b| 8 * (b as i8 as i32) + 1 + MOVED)),
        Weights::Kq(Kq::Iq4xs) | Weights::Old(Old::Iq4nl) => from(&mut (0..2).map(|k| LEVELS[code >> (4 * k) & 15])),
        other => panic!("{other} has no table"),
    }
    v
}

/// The entries of a packing's table and the words of each; (0, 0) where it needs none.
fn entries(weights: Weights) -> (usize, usize) {
    match Form::of(weights).quads {
        Quads::Signed | Quads::Pairs => (256, 1),
        Quads::Coded { width, per, .. } | Quads::Moved { width, per, .. } => (1 << width, per / 4),
        Quads::Planes { .. } | Quads::Bf16 => (0, 0),
    }
}

/// The table that a kernel of this packing has in workgroup memory, or is made there from; empty where it needs none.
pub fn table(weights: Weights) -> Vec<u32> {
    let (count, words) = entries(weights);
    (0..count).flat_map(|code| {
        let v = values(weights, code);
        (0..words).map(move |w| (0..4).map(|k| (v[4 * w + k] as u8 as u32) << (8 * k)).sum::<u32>())
    }).collect()
}

/// A group's factor, from its half float and its scale, exact.
fn factor(weights: Weights, d: f32, s: u32) -> f32 {
    match weights {
        Weights::Kq(Kq::Iq3xxs) => d * (0.5 + s as f32) * 0.5,
        Weights::Kq(Kq::Iq2s | Kq::Iq2xs | Kq::Iq2xxs) => d * (0.5 + s as f32) * 0.25,
        Weights::Kq(Kq::Iq1s | Kq::Iq1m) => d * (1 + 2 * s) as f32 * 0.125,
        Weights::Kq(Kq::Iq3s) => d * (1 + 2 * s) as f32,
        Weights::Kq(Kq::Iq4xs) => d * (s as i32 - 32) as f32,
        Weights::Kq(Kq::Q3k) => d * (s as i32 - 32) as f32 * 0.03125,
        Weights::Kq(Kq::Q6k) => d * s as u8 as i8 as f32 * 0.25,
        _ => d * s as f32,
    }
}

/// `factor` in a kernel's text.
fn factor_text(weights: Weights, d: &str, s: &str) -> String {
    match weights {
        Weights::Kq(Kq::Iq3xxs) => format!("{d} * (0.5 + f32({s})) * 0.5"),
        Weights::Kq(Kq::Iq2s | Kq::Iq2xs | Kq::Iq2xxs) => format!("{d} * (0.5 + f32({s})) * 0.25"),
        Weights::Kq(Kq::Iq1s | Kq::Iq1m) => format!("{d} * f32(1u + 2u * {s}) * 0.125"),
        Weights::Kq(Kq::Iq3s) => format!("{d} * f32(1u + 2u * {s})"),
        Weights::Kq(Kq::Iq4xs) => format!("{d} * f32(i32({s}) - 32)"),
        Weights::Kq(Kq::Q3k) => format!("{d} * f32(i32({s}) - 32) * 0.03125"),
        Weights::Kq(Kq::Q6k) => format!("{d} * f32(extractBits(i32({s}), 0u, 8u)) * 0.25"),
        _ => format!("{d} * f32({s})"),
    }
}

/// A half-block of a row as its product takes it: a weight is its byte times its group's factor, less the group's least value.
struct Bytes {
    of: [i8; HALF],
    /// (factor, least) of each group.
    groups: [(f32, f32); 8],
}

fn bytes_of(weights: Weights, form: &Form, words: &[u32], h: usize) -> Bytes {
    let (own, shared) = (&words[h * form.half()..(h + 1) * form.half()], &words[2 * form.half()..]);
    let field = |at: At, i: usize, stride: usize, width: usize| match at {
        Half(bit) => get(own, bit + i * stride, width),
        Shared(bit) => get(shared, bit + i * stride, width),
        Own(bit, far) => get(shared, bit + h * far + i * stride, width),
        Split(a, b) => get(shared, a, 8) | get(shared, b, 8) << 8,
    };
    let of = std::array::from_fn(|j| {
        let (q, k) = (j / 4, j % 4);
        (match form.quads {
            Quads::Signed => {
                let field = get(own, 12 * q, 12) as usize;
                let v = values(weights, field & 255)[k];
                if field >> (8 + k) & 1 == 1 { -v } else { v }
            }
            Quads::Coded { width, per, signs } => {
                let v = values(weights, get(own, j / per * width, width) as usize)[j % per];
                if own[signs + j / 32] >> (q % 8 + 8 * k) & 1 == 1 { -v } else { v }
            }
            Quads::Moved { width, per, shift, each } => values(weights, get(own, j / per * width, width) as usize)[j % per] - 2 * get(own, shift + j / each, 1) as i32,
            Quads::Pairs => LEVELS[(own[j / 8] >> (4 * (j % 8)) & 15) as usize],
            Quads::Planes { bits: planes, up } => {
                let (mut v, mut word, mut below) = (0, 0, up);
                for &b in planes {
                    let quads = 8 / b;
                    v |= (own[word + q / quads] >> (8 * k + b * (q % quads)) & ((1 << b) - 1)) << below;
                    word += 4 * b;
                    below += b;
                }
                v as i32
            }
            Quads::Bf16 => unreachable!("floats"),
        }) as i8
    });
    let groups = std::array::from_fn(|g| {
        if g >= HALF / form.group {
            return (0.0, 0.0);
        }
        let d = whole(field(form.d.0, form.half_of(g), 16, 16) as u16);
        let f = form.scale.map_or(d * form.bare(), |(at, width, stride)| factor(weights, d, field(at, g, stride, width)));
        let least = match (form.low, form.dmin, form.quads) {
            (Some(at), Some(least), _) => whole(field(least, 0, 0, 16) as u16) * field(at, g, form.scale.unwrap().2, form.scale.unwrap().1) as f32,
            (None, Some(least), _) => -whole(field(least, form.half_of(g), 16, 16) as u16),
            (_, _, Quads::Moved { .. }) => f * MOVED as f32,
            _ => 0.0,
        };
        (f, least)
    });
    Bytes { of, groups }
}

/// The words of block `b` of row `r`.
fn block_words(form: &Form, cols: usize, matrix: &[u32], r: usize, b: usize, words: &mut [u32]) {
    let slab = &matrix[r / ROWS * ROWS * (cols / 256) * form.block()..];
    words.iter_mut().enumerate().for_each(|(i, w)| *w = slab[b * ROWS * form.block() + place(form, i, r % ROWS)]);
}

/// A row as its product takes it.
fn row_bytes(weights: Weights, cols: usize, matrix: &[u32], r: usize) -> Vec<Bytes> {
    let form = Form::of(weights);
    let mut words = vec![0u32; form.block()];
    (0..cols / HALF)
        .map(|h| {
            if h % 2 == 0 {
                block_words(&form, cols, matrix, r, h / 2, &mut words);
            }
            bytes_of(weights, &form, &words, h % 2)
        })
        .collect()
}

/// Row r's weights of a matrix in this layout.
pub fn row(weights: Weights, cols: usize, matrix: &[u32], r: usize, out: &mut [f32]) {
    let form = Form::of(weights);
    if form.quads == Quads::Bf16 {
        let mut words = vec![0u32; form.block()];
        for (b, out) in out.chunks_exact_mut(256).enumerate() {
            block_words(&form, cols, matrix, r, b, &mut words);
            out.iter_mut().enumerate().for_each(|(i, v)| *v = f32::from_bits(words[i / 2] >> (16 * (i % 2)) << 16));
        }
        return;
    }
    for (half, out) in row_bytes(weights, cols, matrix, r).iter().zip(out.chunks_exact_mut(HALF)) {
        for (j, out) in out.iter_mut().enumerate() {
            let (f, least) = half.groups[j / form.group];
            *out = (half.of[j] as f32).mul_add(f, -least);
        }
    }
}

/// Word i of the half-block's own (`c`) or of the block's (`e`) in a kernel's text.
fn word_text(form: &Form, shared: bool, i: usize) -> String {
    match (shared, i < 4 * form.vecs) {
        (true, _) => format!("e{i}"),
        (false, true) => format!("c{}.{}", i / 4, ["x", "y", "z", "w"][i % 4]),
        (false, false) => format!("c{}", form.vecs + i - 4 * form.vecs),
    }
}

/// `width` bits from `bit` on of the one or the other.
fn bits_text(form: &Form, shared: bool, bit: usize, width: usize) -> String {
    let (w, off) = (word_text(form, shared, bit / 32), bit % 32);
    if off + width < 32 {
        format!("extractBits({w}, {off}u, {width}u)")
    } else if off + width == 32 {
        format!("({w} >> {off}u)")
    } else {
        format!("(({w} >> {off}u | {} << {}u) & {}u)", word_text(form, shared, bit / 32 + 1), 32 - off, (1u64 << width) - 1)
    }
}

/// A field in the text of a kernel; `upper` is whether it is the block's second half.
fn field_text(form: &Form, at: At, i: usize, stride: usize, width: usize) -> String {
    match at {
        Half(bit) => bits_text(form, false, bit + i * stride, width),
        Shared(bit) => bits_text(form, true, bit + i * stride, width),
        Own(bit, far) => format!("select({}, {}, upper)", bits_text(form, true, bit + i * stride, width), bits_text(form, true, bit + far + i * stride, width)),
        Split(a, b) => format!("({} | {} << 8u)", bits_text(form, true, a, 8), bits_text(form, true, b, 8)),
    }
}

/// The statements that make quad `q` of a half-block the word `v{q % 8}`; a code of two quads is looked up with the first of them.
fn quad_text(form: &Form, q: usize) -> String {
    let v = q % 8;
    let word = |i: usize| word_text(form, false, i);
    // The table's entry, and what has to stand before it.
    let entry = |width: usize, per: usize| {
        let of = |code: usize| format!("grid[{}]", bits_text(form, false, code * width, width));
        match (per, v % 2) {
            (4, _) => (String::new(), of(q)),
            (_, 0) => (format!("        let g{} = {};\n", v / 2, of(q / 2)), format!("g{}.x", v / 2)),
            _ => (String::new(), format!("g{}.y", v / 2)),
        }
    };
    match form.quads {
        Quads::Signed => format!("        let v{v} = grid[{}];\n", bits_text(form, false, 12 * q, 12)),
        Quads::Coded { width, per, signs } => {
            // A byte that its sign turns over: all its bits, and one more. (127 and 1 have the upper bit alone, and by 127 all eight. AMD's compiler makes a
            // whole multiplication by 255 of (n << 8) - n, four times slower than each of these.)
            let (before, entry) = entry(width, per);
            format!("{before}        let n{v} = ({} >> {v}u) & 0x01010101u;\n        let v{v} = (({entry} ^ (n{v} + 0x7f7f7f7fu)) ^ 0x7f7f7f7fu) + n{v};\n", word(signs + q / 8))
        }
        Quads::Moved { width, per, shift, each } => {
            let (before, entry) = entry(width, per);
            let bit = shift + 4 * q / each;
            // All bits where they are moved down, and of those two of each byte.
            let less = if 4 * q % each == 0 || v == 0 { format!("        let n{} = bitcast<u32>(extractBits(bitcast<i32>({}), {}u, 1u)) & 0x02020202u;\n", bit - shift, word(bit / 32), bit % 32) } else { String::new() };
            format!("{before}{less}        let v{v} = {entry} - n{};\n", bit - shift)
        }
        Quads::Pairs => format!("        let v{v} = grid[{}] | (grid[{}] << 16u);\n", bits_text(form, false, 16 * q, 8), bits_text(form, false, 16 * q + 8, 8)),
        Quads::Planes { bits: planes, up } => {
            let (mut at, mut below, mut parts) = (0, up, vec![]);
            for &b in planes {
                let (w, from) = (word(at + q / (8 / b)), b * (q % (8 / b)));
                let there = match from.cmp(&below) {
                    std::cmp::Ordering::Greater => format!("({w} >> {}u)", from - below),
                    std::cmp::Ordering::Equal => w,
                    std::cmp::Ordering::Less => format!("({w} << {}u)", below - from),
                };
                parts.push(if b == 8 { there } else { format!("({there} & {}u)", (((1u32 << b) - 1) << below) * 0x0101_0101) });
                at += 4 * b;
                below += b;
            }
            format!("        let v{v} = {};\n", parts.join(" | "))
        }
        Quads::Bf16 => unreachable!("floats"),
    }
}

/// The half floats of a half-block; and the factor and the least value of its group `g`.
fn halves_text(form: &Form) -> String {
    let mut b: String = (0..HALF / form.d.1).map(|i| format!("        let d{i} = unpack2x16float({}).x;\n", field_text(form, form.d.0, i, 16, 16))).collect();
    if let Some((_, least)) = form.low.zip(form.dmin) {
        b += &format!("        let least = unpack2x16float({}).x;\n", field_text(form, least, 0, 0, 16));
    }
    b
}

fn group_text(weights: Weights, form: &Form, g: usize) -> String {
    let d = format!("d{}", form.half_of(g));
    let mut b = match form.scale {
        Some((at, width, stride)) => format!("        let f{g} = {};\n", factor_text(weights, &d, &field_text(form, at, g, stride, width))),
        None if form.bare() != 1.0 => format!("        let f{g} = {d} * {};\n", form.bare()),
        None => format!("        let f{g} = {d};\n"),
    };
    match (form.low, form.quads) {
        (None, _) if form.dmin.is_some() => b += &format!("        let l{g} = -unpack2x16float({}).x;\n", field_text(form, form.dmin.unwrap(), form.half_of(g), 16, 16)),
        (Some(at), _) => b += &format!("        let l{g} = least * f32({});\n", field_text(form, at, g, form.scale.unwrap().2, form.scale.unwrap().1)),
        (_, Quads::Moved { .. }) => b += &format!("        let l{g} = f{g} * {MOVED}.0;\n"),
        _ => {}
    }
    b
}

/// A text about one slab with that slab's number behind every name that is its own: its words, scales, weights.
fn of_slab(text: &str, s: usize) -> String {
    let own = |name: &str| {
        let (letter, number) = name.split_at(1);
        name == "least" || name != "f32" && "cdefglnvw".contains(letter) && !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit())
    };
    let mut out = String::with_capacity(text.len() + text.len() / 4);
    let mut name = String::new();
    for c in text.chars().chain(['\n']) {
        if c.is_ascii_alphanumeric() || c == '_' {
            name.push(c);
            continue;
        }
        out += &name;
        if !name.is_empty() && own(&name) {
            out += &format!("_{s}");
        }
        name.clear();
        out.push(c);
    }
    out.pop();
    out
}

// ---- the inputs

/// Bytes of a product's inputs as `fix` leaves them.
pub fn fixed_bytes(cols: usize, positions: usize) -> usize {
    positions.div_ceil(SIDE) * (cols / HALF) * if singles::on() { singles::ELEMENTS } else { ELEMENTS } * 64
}

/// Where position `t`'s part of half-block `h` stands among these: word `i` of element `e` of those that a position has there.
fn fixed_at(cols: usize, t: usize, h: usize, e: usize, i: usize) -> usize {
    ((t / SIDE * (cols / HALF) + h) * ELEMENTS + e * SIDE + t % SIDE) * 16 + i
}

/// A product's inputs as whole numbers: of each 128 of a position X = round(x 2^k), a tie to the even one, with the greatest k for which none is beyond
/// `GREATEST` (100 at the most: what is so small is nought). They are written as two words of signed bytes for four of them, the lower bytes and the
/// upper ones, or for `singles` as four floats; and 2^-k beside them, and the sums of 16 and of 32 where `sums`.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `count` positions | uniform |
/// | 1 | x, [position][cols] | read |
/// | 2 | the inputs (`fixed_bytes`) | write |
///
/// Dispatch `fix_groups`.
pub fn fix(cols: usize, sums: bool) -> Kernel {
    let limit = (GREATEST as f32 / 16_384.0).to_bits() & 0x7f_ffff;
    let singles = singles::on();
    // What a half-block has, and how much further on all lies that stands behind its numbers.
    let (elements, moved) = if singles { (singles::ELEMENTS, singles::NUMBERS - POWERS) } else { (ELEMENTS, 0) };
    let [powers, sums_16, sums_32] = [POWERS, SUMS_16, SUMS_32].map(|at| at + moved);
    let leaves = if singles {
        singles::LEAVES.to_string()
    } else {
        format!("    let at = here + ((quad >> 3u) * {SIDE}u + row) * 16u + 2u * (quad & 7u);\n    y[at] = bytes(n);\n    y[at + 1u] = bytes((n + vec4<i32>(128)) >> vec4<u32>(8u));\n")
    };
    let mut b = format!(
        "{POS}
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<u32>;
var<workgroup> most: array<atomic<u32>, 2>;
var<workgroup> added: array<atomic<i32>, 16>;

fn bytes(n: vec4<i32>) -> u32 {{
    let b = vec4<u32>(n & vec4<i32>(255));
    return b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u);
}}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {{
    if (thread < 2u) {{
        atomicStore(&most[thread], 0u);
    }}
    if (thread < 16u) {{
        atomicStore(&added[thread], 0);
    }}
    workgroupBarrier();
    // Two half-blocks a group, four numbers a thread.
    let two = thread >> 5u;
    let quad = thread & 31u;
    let h = 2u * group.x + two;
    let v = x[group.y * {}u + 32u * h + quad];
    let a = bitcast<vec4<u32>>(abs(v));
    atomicMax(&most[two], max(max(a.x, a.y), max(a.z, a.w)));
    workgroupBarrier();
    let top = atomicLoad(&most[two]);
    let up = min(141 - i32(top >> 23u) - select(0, 1, (top & 0x7fffffu) > {limit}u), 100);
    let n = vec4<i32>(round(v * bitcast<f32>(u32(up + 127) << 23u)));
    let here = ((group.y / {SIDE}u) * {}u + h) * {}u + (group.y % {SIDE}u) * 0u;
    let row = group.y % {SIDE}u;
{leaves}    if (quad == 0u) {{
        y[here + {}u + row] = u32(127 - up) << 23u;
    }}
",
        cols / 4,
        cols / HALF,
        elements * 16,
        powers * 16
    );
    b = b.replace(&format!(" + (group.y % {SIDE}u) * 0u"), "");
    if sums {
        b += &format!(
            "    atomicAdd(&added[8u * two + (quad >> 2u)], n.x + n.y + n.z + n.w);
    workgroupBarrier();
    if (quad < 8u) {{
        y[here + ({sums_16}u + quad) * 16u + row] = bitcast<u32>(f32(atomicLoad(&added[8u * two + quad])));
    }}
    if (quad < 4u) {{
        y[here + ({sums_32}u + quad) * 16u + row] = bitcast<u32>(f32(atomicLoad(&added[8u * two + 2u * quad]) + atomicLoad(&added[8u * two + 2u * quad + 1u])));
    }}
"
        );
    }
    b += "}\n";
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        let x = b.f32s(1);
        // Safety: this call alone writes y.
        let y = unsafe { b.u32s_mut(2, 0..fixed_bytes(cols, b.pos().count as usize) / 4) };
        for (t, x) in x.chunks_exact(cols).take(b.pos().count as usize).enumerate() {
            for (h, x) in x.chunks_exact(HALF).enumerate() {
                let top = x.iter().map(|v| v.abs().to_bits()).max().unwrap();
                let up = (141 - (top >> 23) as i32 - (top & 0x7f_ffff > limit) as i32).min(100);
                let by = f32::from_bits(((up + 127) as u32) << 23);
                let n: Vec<i32> = x.iter().map(|v| (v * by).round_ties_even() as i32).collect();
                let bytes = |n: &[i32]| n.iter().enumerate().map(|(k, n)| (*n as u8 as u32) << (8 * k)).sum::<u32>();
                if singles {
                    singles::leave(cols, y, t, h * HALF, &n);
                }
                for (q, n) in n.chunks_exact(4).enumerate().filter(|_| !singles) {
                    let at = fixed_at(cols, t, h, q / 8, 2 * (q % 8));
                    y[at] = bytes(n);
                    y[at + 1] = bytes(&std::array::from_fn::<i32, 4, _>(|k| (n[k] + 128) >> 8));
                }
                let beside = |first: usize, i: usize| ((t / SIDE * (cols / HALF) + h) * elements + first + i) * 16 + t % SIDE;
                y[beside(powers, 0)] = ((127 - up) as u32) << 23;
                if sums {
                    n.chunks_exact(16).enumerate().for_each(|(i, n)| y[beside(sums_16, i)] = (n.iter().sum::<i32>() as f32).to_bits());
                    n.chunks_exact(32).enumerate().for_each(|(i, n)| y[beside(sums_32, i)] = (n.iter().sum::<i32>() as f32).to_bits());
                }
            }
        }
    });
    Kernel { name: format!("fix {cols}"), text: b, constants: vec![], access: vec![Access::Uniform, Access::Read, Access::Write], twin }
}

/// The workgroups of `fix`.
pub fn fix_groups(cols: usize, count: usize) -> [u32; 3] {
    [(cols / (2 * HALF)) as u32, count as u32, 1]
}

/// What a product's twin takes of the inputs: a position's numbers, their powers and their sums.
struct Fixed {
    x: Vec<i32>,
    /// 2^-k of each half-block.
    powers: Vec<f32>,
}

fn fixed(cols: usize, y: &[u32], t: usize, singles: bool) -> Fixed {
    let (elements, powers) = if singles { (singles::ELEMENTS, singles::NUMBERS) } else { (ELEMENTS, POWERS) };
    let x = (0..cols)
        .map(|j| {
            if singles {
                return singles::number(cols, y, t, j);
            }
            let (h, q, k) = (j / HALF, j % HALF / 4, j % 4);
            let at = fixed_at(cols, t, h, q / 8, 2 * (q % 8));
            let byte = |w: u32| (w >> (8 * k)) as u8 as i8 as i32;
            256 * byte(y[at + 1]) + byte(y[at])
        })
        .collect();
    let powers = (0..cols / HALF).map(|h| f32::from_bits(y[((t / SIDE * (cols / HALF) + h) * elements + powers) * 16 + t % SIDE])).collect();
    Fixed { x, powers }
}

// ---- the products

/// What the products begin with: the bindings, the table, a thread's place.
/// `deep`: the slabs that a thread has a row of, one behind another; the places of each are `first_0`, `matrix_0`, `row_0` and so on.
fn head(weights: Weights, rows: usize, cols: usize, deep: usize) -> String {
    let form = Form::of(weights);
    let threads = ROWS * SLABS;
    let (count, words) = entries(weights);
    let entry = if words == 2 { "vec2<u32>" } else { "u32" };
    let inputs = if whole_inputs(weights) {
        "struct Inputs {
    a0: vec4<u32>,
    a1: vec4<u32>,
    a2: vec4<u32>,
    a3: vec4<u32>,
}
@group(0) @binding(2) var<storage, read> x: array<Inputs>;"
    } else {
        "@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;"
    };
    let mut b = format!(
        "@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
{inputs}
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> asked: array<{entry}>;
"
    );
    let signed = form.quads == Quads::Signed;
    if words > 0 {
        b += &format!("var<workgroup> grid: array<{entry}, {}>;\n", if signed { 16 * count } else { count });
    }
    b += &format!(
        "
@compute @workgroup_size({threads})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {{
"
    );
    if signed {
        // An entry a thread from memory, and with each of the sixteen signs from there: to load them all took 4 us of a product.
        assert_eq!(count, threads);
        b += "    let g = asked[thread];\n";
        for s in 0..16u32 {
            let ones: u32 = (0..4).map(|k| (s >> k & 1) << (8 * k)).sum();
            b += &format!("    grid[thread + {}u] = (g ^ {}u) + {ones}u;\n", s as usize * count, ones * 255);
        }
        b += "    workgroupBarrier();\n";
    } else if words > 0 {
        b += &format!("    for (var e = thread; e < {count}u; e += {threads}u) {{\n        grid[e] = asked[e];\n    }}\n    workgroupBarrier();\n");
    } else {
        b += "    let none = asked[0]; // a packing without a table: bound all the same\n";
    }
    let slab = cols / 256 * form.block() * ROWS / 4;
    b += &format!("    let lane = thread % {ROWS}u;\n    let few = lane & 3u;\n    let quarter = lane >> 2u;\n    let slabs = (group.x * {SLABS}u + thread / {ROWS}u) * {deep}u;\n");
    for s in 0..deep {
        b += &format!("    let row_{s} = (slabs + {s}u) * {ROWS}u + lane;\n    let first_{s} = (slabs + {s}u) * {slab}u + lane;\n    let matrix_{s} = (slabs + {s}u) * {slab}u + quarter;\n");
    }
    if rows % (ROWS * SLABS * deep) != 0 {
        b += "    if (row_0 >= ROWS) {\n        return;\n    }\n";
    }
    b
}

/// The statements that load half-block `at` (a number of the row's) of each slab into names that begin with `c` and `e`. A slab behind the matrix's
/// last row reads the last one's memory, for nothing.
fn load_text(form: &Form, at: &str, deep: usize) -> String {
    let (half, block) = (form.half() * ROWS / 4, form.block() * ROWS / 4); // vec4s of a slab's half-block and block
    let mut b = format!("        let here = ({at} >> 1u) * {block}u;\n        let near = here + ({at} & 1u) * {half}u;\n");
    for s in 0..deep {
        (0..form.vecs).for_each(|k| b += &format!("        let c{k}_{s} = w[first_{s} + near + {}u];\n", ROWS * k));
        (0..form.words).for_each(|k| b += &format!("        let c{}_{s} = w[matrix_{s} + near + {}u][few];\n", form.vecs + k, ROWS * form.vecs + ROWS / 4 * k));
        (0..form.shared).for_each(|k| b += &format!("        let e{k}_{s} = w[matrix_{s} + here + {}u][few];\n", 2 * half + ROWS / 4 * k));
    }
    if form.shared > 0 {
        b += &format!("        let upper = ({at} & 1u) == 1u;\n");
    }
    b
}

fn kernel(name: String, weights: Weights, rows: usize, text: String, twin: crate::nemo_kernels::Twin) -> Kernel {
    use Access::*;
    let _ = weights;
    Kernel { name, text: text.replace("ROWS", &format!("{rows}u")), constants: vec![], access: vec![Uniform, Read, Read, Write, Read], twin }
}

/// The slabs that a thread of `few` has a row of; the sums are the same. An input is asked for once for all threads of a slab and 64 threads wait for it:
/// with two rows a thread it serves twice as many sums. A small matrix has threads to spare; one of fewer than 3 bits a weight leaves a thread more to
/// compute than to wait for (IQ2_S of 16 positions 192 us with one row, 194 with two; IQ3_S 196 and 191); and of 32 positions two rows fill the registers.
pub fn deep(weights: Weights, rows: usize, cols: usize, positions: usize) -> usize {
    let large = Sums::of(rows, cols).quarters == 1 && rows >= 512 && Form::of(weights).block() >= 24;
    if whole_inputs(weights) && large && positions <= SIDE { 2 } else { 1 }
}

/// y = W x for up to `positions` positions a group, in partial sums: 1 to 16, or a multiple of 16.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `count` positions | uniform |
/// | 1 | the matrix (`lay`) | read |
/// | 2 | the inputs as `fix` leaves them; for BF16 x, [position][cols] | read |
/// | 3 | y, [position][part][rows] | write |
/// | 4 | the packing's `table` | read |
///
/// Dispatch `few_groups`.
pub fn few(weights: Weights, rows: usize, cols: usize, positions: usize) -> Kernel {
    few_by(weights, rows, cols, positions, deep(weights, rows, cols, positions), false)
}

/// `rounded`: the inputs are those that `coarse::fix` leaves.
pub fn few_by(weights: Weights, rows: usize, cols: usize, positions: usize, deep: usize, rounded: bool) -> Kernel {
    assert!(!rounded || whole_inputs(weights), "{weights} takes floats");
    let (form, cut, sums) = (Form::of(weights), cut(cols), Sums::of(rows, cols));
    let (halves, leaves, singles) = (cut.halves, sums.count(), singles::on());
    let slabs = |line: &dyn Fn(usize) -> String| (0..deep).map(line).collect::<String>();
    let each = |line: &dyn Fn(usize, usize) -> String| (0..positions).map(|p| slabs(&|s| line(p, s))).collect::<String>();
    let mut b = [POS, if !whole_inputs(weights) { "" } else if singles { singles::SINGLES } else { SDOT4 }, &head(weights, rows, cols, deep)].concat();
    b += &format!("    let from_here = group.y * {positions}u;\n");
    b += &each(&|p, s| format!("    var t{p}_{s} = 0.0;\n"));
    // A group has a part, quarter by quarter, or one quarter.
    b += &if sums.quarters == 1 {
        format!("    for (var quarter_ = 0u; quarter_ < {}u; quarter_++) {{\n    let begins = group.z * {halves}u + {};\n    let ends = group.z * {halves}u + {};\n", cut.quarters(), cut.quarter_text("quarter_"), cut.quarter_text("(quarter_ + 1u)"))
    } else {
        let q = sums.quarters;
        format!("    {{\n    let begins = group.z / {q}u * {halves}u + {};\n    let ends = group.z / {q}u * {halves}u + {};\n", cut.quarter_text(&format!("(group.z % {q}u)")), cut.quarter_text(&format!("(group.z % {q}u + 1u)")))
    };
    b += &each(&|p, s| format!("    var s{p}_{s} = 0.0;\n"));
    // A group's subgroups in step. Each streams the inputs through the scalar cache, 16 KB for all that run beside it: at different half-blocks they push
    // each other's out. (On an RX 7900 GRE 2 to 10% of a long run's product; the profiler had the vector units idle for half of the time.)
    let step = if positions >= LONG && sums.quarters == 1 { "        workgroupBarrier();\n" } else { "" };
    b += &format!("    for (var h = begins; h < ends; h++) {{\n{step}{}", load_text(&form, "h", deep));
    b += &match (whole_inputs(weights), rounded) {
        (true, _) if singles => singles::half_block(weights, &form, cols, positions, deep, rounded),
        (_, true) => coarse::half_block(weights, &form, cols, positions, deep),
        (true, _) => half_block(weights, &form, cols, positions, deep),
        _ => half_block_of_floats(&form, cols, positions),
    };
    b += "    }\n";
    b += &each(&|p, s| format!("    t{p}_{s} = t{p}_{s} + s{p}_{s};\n"));
    b += "    }\n";
    for s in 0..deep {
        let there = if rows % (ROWS * SLABS * deep) == 0 { String::new() } else { format!(" && row_{s} < ROWS") };
        b += &(0..positions).map(|p| format!("    if (from_here + {p}u < pp.count{there}) {{\n        y[((from_here + {p}u) * {leaves}u + group.z) * ROWS + row_{s}] = t{p}_{s};\n    }}\n")).collect::<String>();
    }
    b += "}\n";
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        let (count, matrix) = (b.pos().count as usize, b.u32s(1));
        // The parts' sums of row r, or their quarters', of a quarter's.
        let leave = |r: usize, t: usize, quarter: &dyn Fn(std::ops::Range<usize>) -> f32| {
            for part in 0..cut.parts {
                let one = |q: usize| quarter(part * halves + cut.quarter(q)..part * halves + cut.quarter(q + 1));
                for leaf in 0..sums.quarters {
                    let at = (t * leaves + part * sums.quarters + leaf) * rows + r;
                    // Safety: this call alone writes y.
                    let to = unsafe { b.f32s_mut(3, at..at + 1) };
                    to[0] = if sums.quarters > 1 { one(leaf) } else { (1..cut.quarters()).fold(one(0), |s, q| s + one(q)) };
                }
            }
        };
        if !whole_inputs(weights) {
            let (x, mut w) = (b.f32s(2), vec![0f32; cols]);
            for r in 0..rows {
                row(weights, cols, matrix, r, &mut w);
                for (t, x) in x.chunks_exact(cols).take(count).enumerate() {
                    fast(|| leave(r, t, &|these| w[these.start * HALF..these.end * HALF].iter().zip(&x[these.start * HALF..]).fold(0.0, |s, (w, x)| w.mul_add(*x, s))));
                }
            }
            return;
        }
        if rounded {
            let inputs: Vec<coarse::Coarse> = (0..count).map(|t| coarse::coarse(cols, b.u32s(2), t, singles)).collect();
            for r in 0..rows {
                let row = row_bytes(weights, cols, matrix, r);
                for (t, input) in inputs.iter().enumerate() {
                    fast(|| leave(r, t, &|these| these.fold(0.0f32, |s, h| coarse::with_half(s, weights, form.group, &row[h], input, h))));
                }
            }
            return;
        }
        let inputs: Vec<Fixed> = (0..count).map(|t| fixed(cols, b.u32s(2), t, singles)).collect();
        for r in 0..rows {
            let row = row_bytes(weights, cols, matrix, r);
            for (t, input) in inputs.iter().enumerate() {
                fast(|| {
                    leave(r, t, &|these| {
                        these.fold(0.0f32, |s, h| {
                            let (x, w) = (&input.x[h * HALF..][..HALF], &row[h]);
                            let groups = x.chunks_exact(form.group).zip(w.of.chunks_exact(form.group)).zip(&w.groups);
                            let sum = groups.fold(0.0f32, |b, ((x, w), &(factor, least))| {
                                let b = (w.iter().zip(x).map(|(w, x)| *w as i32 * x).sum::<i32>() as f32).mul_add(factor, b);
                                if takes_sums(weights) { (x.iter().sum::<i32>() as f32).mul_add(-least, b) } else { b }
                            });
                            sum.mul_add(input.powers[h], s)
                        })
                    })
                });
            }
        }
    });
    kernel(format!("slabs {weights} {rows}x{cols} of {positions}{}", if rounded { ", rounded" } else { "" }), weights, rows, b, twin)
}

/// Positions whose sums a long run makes side by side: a sum waits for the one before it, and the others' go on meanwhile. Fewer where four were
/// slower, by the registers that they take there. (Of 20 forms, 1 to 6 of them with and without the barrier and one or two slabs a thread, this is
/// the fastest or within 1% of it for nine packings and runs of 4 to 32 on an RX 7900 GRE.)
fn side_by_side(weights: Weights, positions: usize) -> usize {
    match (weights, positions) {
        (_, ..LONG) | (Weights::Kq(Kq::Iq4xs), 16) => 1,
        (Weights::Kq(Kq::Q2k), 32..) => 2,
        (Weights::Kq(Kq::Q2k), 12) => 3,
        _ => 4,
    }
}

/// The text of `few` for half-block `h`, whose words are loaded: its products with the inputs, added to `s0_0` and so on.
fn half_block(weights: Weights, form: &Form, cols: usize, positions: usize, deep: usize) -> String {
    let slabs = |line: &dyn Fn(usize) -> String| (0..deep).map(line).collect::<String>();
    let each = |line: &dyn Fn(usize, usize) -> String| (0..positions).map(|p| slabs(&|s| line(p, s))).collect::<String>();
    let sides = positions.div_ceil(SIDE);
    // One of the 16 numbers of an element of which each position has one.
    let of = |name: &str, p: usize| format!("bitcast<f32>({name}{}.a{}.{})", p / SIDE, p % SIDE / 4, ["x", "y", "z", "w"][p % 4]);
    // Nought, which the driver does not know: so it leaves `h` alone, and the places in an element of the inputs become parts of its loads.
    let mut b = "        let nothing = pp.count >> 20u;\n".to_string();
    b += &(0..sides).map(|i| format!("        let here{i} = ((h ^ nothing) + group.y * {}u + {}u) * {ELEMENTS}u;\n", positions / SIDE * (cols / HALF), i * (cols / HALF))).collect::<String>();
    // A word of every line of the inputs that this half-block takes, asked for at once, while the weights come: one after another each would be waited for.
    let lines: Vec<String> = (0..positions).flat_map(|p| (0..4).map(move |piece| format!("x[here{} | {}u].a0.x", p / SIDE, piece * SIDE + p % SIDE))).collect();
    b += &format!("        let nought = i32(({}) & nothing);\n", lines.join(" | "));
    b += &slabs(&|s| of_slab(&halves_text(form), s));
    b += &each(&|p, s| format!("        var b{p}_{s} = 0.0;\n"));
    let (groups, sums) = (32 / form.group, takes_sums(weights));
    for piece in 0..4 {
        // Always so, which the driver does not know: else it would look the whole half-block's codes up at once, and they fill the registers.
        b += &format!("        if (pp.count < {}u) {{\n", 1_000_000 + piece);
        b += &slabs(&|s| {
            let text = (8 * piece..8 * piece + 8).map(|q| quad_text(form, q)).chain((piece * groups..(piece + 1) * groups).map(|g| group_text(weights, form, g))).collect::<String>();
            of_slab(&text, s)
        });
        if sums {
            let first = if form.group == 32 { SUMS_32 } else { SUMS_16 };
            b += &(piece * groups..(piece + 1) * groups).flat_map(|g| (0..sides).map(move |i| format!("        let sum{g}_{i} = x[here{i} | {}u];\n", first + g))).collect::<String>();
        }
        let all: Vec<usize> = (0..positions).collect();
        for some in all.chunks(side_by_side(weights, positions)) {
            b += "        {\n";
            b += &some.iter().map(|p| format!("        let xx{p} = x[here{} | {}u];\n", p / SIDE, piece * SIDE + p % SIDE)).collect::<String>();
            for g in 0..groups {
                b += "        {\n";
                b += &some.iter().map(|p| slabs(&|s| format!("        var lo{p}_{s} = nought;\n        var hi{p}_{s} = nought;\n"))).collect::<String>();
                for q in g * 8 / groups..(g + 1) * 8 / groups {
                    let (low, high) = if q % 2 == 0 { ("x", "y") } else { ("z", "w") };
                    b += &some.iter().map(|p| slabs(&|s| format!("        lo{p}_{s} = sdot4_(v{q}_{s}, xx{p}.a{}.{low}, lo{p}_{s});\n        hi{p}_{s} = sdot4_(v{q}_{s}, xx{p}.a{}.{high}, hi{p}_{s});\n", q / 2, q / 2))).collect::<String>();
                }
                let g = piece * groups + g;
                for p in some {
                    b += &slabs(&|s| format!("        b{p}_{s} = fma(f32(lo{p}_{s} + (hi{p}_{s} << 8u)), f{g}_{s}, b{p}_{s});\n"));
                    if sums {
                        b += &slabs(&|s| format!("        b{p}_{s} = fma({}, -l{g}_{s}, b{p}_{s});\n", of(&format!("sum{g}_"), *p)));
                    }
                }
                b += "        }\n";
            }
            b += "        }\n";
        }
        b += "        }\n";
    }
    b += &(0..sides).map(|i| format!("        let power{i} = x[here{i} | {POWERS}u];\n")).collect::<String>();
    b + &each(&|p, s| format!("        s{p}_{s} = fma(b{p}_{s}, {}, s{p}_{s});\n", of("power", p)))
}

/// The same for BF16, on floats, one slab a thread.
fn half_block_of_floats(form: &Form, cols: usize, positions: usize) -> String {
    let each = |line: &dyn Fn(usize) -> String| (0..positions).map(line).collect::<String>();
    let mut b = each(&|p| format!("        let x{p} = min(from_here + {p}u, pp.count - 1u) * {}u + h * 32u;\n", cols / 4));
    for q in 0..HALF / 4 {
        let [one, two] = [0, 1].map(|i| word_text(form, false, 2 * q + i));
        b += &of_slab(&format!("        {{\n        let v0 = bitcast<vec4<f32>>(vec4<u32>({one} << 16u, {one} & 0xffff0000u, {two} << 16u, {two} & 0xffff0000u));\n"), 0);
        b += &each(&|p| format!("        let z{p} = x[x{p} + {q}u];\n"));
        for k in ["x", "y", "z", "w"] {
            b += &each(&|p| format!("        s{p}_0 = fma(v0_0.{k}, z{p}.{k}, s{p}_0);\n"));
        }
        b += "        }\n";
    }
    b
}

/// The workgroups of `few`.
pub fn few_groups(weights: Weights, rows: usize, cols: usize, positions: usize, count: usize) -> [u32; 3] {
    few_groups_by(rows, cols, positions, count, deep(weights, rows, cols, positions))
}

pub fn few_groups_by(rows: usize, cols: usize, positions: usize, count: usize, deep: usize) -> [u32; 3] {
    assert!(count <= positions || positions % SIDE == 0, "{count} positions, {positions} a group: their inputs do not lie side by side");
    [rows.div_ceil(ROWS * SLABS * deep) as u32, count.div_ceil(positions) as u32, Sums::of(rows, cols).count() as u32]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo_kernels::Pos;
    use crate::nemo_kernels::testing::{Room, floats, numbers, same_on_the_card, text_is_sound};

    pub(super) const ALL: [Weights; 21] = [
        Weights::Kq(Kq::Iq3xxs), Weights::Kq(Kq::Iq3s), Weights::Kq(Kq::Iq2s), Weights::Kq(Kq::Iq2xs), Weights::Kq(Kq::Iq2xxs), Weights::Kq(Kq::Iq1s), Weights::Kq(Kq::Iq1m), Weights::Kq(Kq::Q2k),
        Weights::Kq(Kq::Q3k), Weights::Kq(Kq::Q20), Weights::Kq(Kq::Iq4xs), Weights::Kq(Kq::Q4k), Weights::Kq(Kq::Q5k), Weights::Kq(Kq::Q6k), Weights::Q8, Weights::Bf16,
        Weights::Old(Old::Q40), Weights::Old(Old::Q41), Weights::Old(Old::Q50), Weights::Old(Old::Q51), Weights::Old(Old::Iq4nl),
    ];

    /// Rows of random codes with half floats that are numbers.
    pub(super) fn made(weights: Weights, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) as u8
        };
        let (row, blocks) = (file_row(weights, cols), rows * cols / 256);
        let mut all: Vec<u8> = (0..rows * row).map(|_| next()).collect();
        let small = |b: &mut [u8], at: usize| b[at + 1] = b[at + 1] & 0x83 | 0x14; // an exponent of 2^-10 or 2^-9, any mantissa and sign
        for b in all.chunks_exact_mut(rows * row / blocks) {
            let at: Vec<usize> = match weights {
                Weights::Q8 => (0..8).map(|k| 34 * k).collect(),
                Weights::Old(old @ (Old::Q41 | Old::Q51)) => (0..8).flat_map(|k| [old.unit() * k, old.unit() * k + 2]).collect(),
                Weights::Old(old) => (0..8).map(|k| old.unit() * k).collect(),
                Weights::Bf16 => (0..256).map(|k| 2 * k).collect(),
                Weights::Kq(Kq::Q20) => (0..4).map(|k| 18 * k).collect(),
                Weights::Kq(Kq::Q4k | Kq::Q5k) => vec![0, 2],
                Weights::Kq(Kq::Q6k) => vec![208],
                Weights::Kq(Kq::Q2k) => vec![80, 82],
                Weights::Kq(Kq::Q3k) => vec![108],
                Weights::Kq(Kq::Iq1m) => {
                    b[55] = b[55] & 0x8f | 0x10;
                    b[53] = b[53] & 0x3f | 0x40;
                    vec![]
                }
                _ => vec![0],
            };
            if weights == Weights::Bf16 {
                at.into_iter().for_each(|at| b[at + 1] = b[at + 1] & 0x80 | 0x3c);
            } else {
                at.into_iter().for_each(|at| small(b, at));
            }
        }
        all
    }

    /// ggml's own values of a row.
    fn by_the_file(weights: Weights, row: &[u8], out: &mut [f32]) {
        match weights {
            Weights::Kq(kq) => kq.dequantize(row, out),
            Weights::Q8 => row.chunks_exact(34).zip(out.chunks_exact_mut(32)).for_each(|(b, out)| out.iter_mut().zip(&b[2..]).for_each(|(o, q)| *o = whole(u16_at(b, 0)) * *q as i8 as f32)),
            Weights::Old(old) => crate::gguf::dequantize(old.typ(), row, out),
            _ => out.iter_mut().zip(row.chunks_exact(2)).for_each(|(o, b)| *o = f32::from_bits((u16_at(b, 0) as u32) << 16)),
        }
    }

    #[test]
    fn a_row_is_cut_as_the_kernels_say() {
        assert_eq!(cut(6656), Cut { parts: 4, halves: 13 });
        assert_eq!(cut(19_968), Cut { parts: 12, halves: 13 });
        assert_eq!(cut(33_280), Cut { parts: 20, halves: 13 });
        assert_eq!(cut(4096), Cut { parts: 4, halves: 8 });
        assert_eq!(cut(256), Cut { parts: 2, halves: 1 });
        let quarters = |cols: usize| (0..=cut(cols).quarters()).map(|q| cut(cols).quarter(q)).collect::<Vec<_>>();
        assert_eq!((quarters(6656), quarters(4096), quarters(256)), (vec![0, 4, 7, 10, 13], vec![0, 2, 4, 6, 8], vec![0, 1]));
        assert_eq!(Sums::of(4096, 6656), Sums { parts: 4, quarters: 4 });
        assert_eq!(Sums::of(19_968, 6656), Sums { parts: 4, quarters: 1 });
        assert_eq!(Sums { parts: 2, quarters: 2 }.text("add_", |i| format!("y{i}")), "add_(add_(y0, y1), add_(y2, y3))");
    }

    #[test]
    fn every_packing_comes_back_as_the_file_has_it() {
        for weights in ALL {
            let (rows, cols) = (70, 512);
            let file = made(weights, rows, cols, 3);
            let laid = lay(weights, rows, cols, &file);
            assert_eq!(laid.len() * 4, bytes(weights, rows, cols));
            let (mut got, mut want) = (vec![0f32; cols], vec![0f32; cols]);
            for r in 0..rows {
                row(weights, cols, &laid, r, &mut got);
                by_the_file(weights, &file[r * file_row(weights, cols)..][..file_row(weights, cols)], &mut want);
                let parted = (0..cols).find(|&j| got[j] != want[j]);
                assert_eq!(parted.map(|j| (j, got[j], want[j])), None, "{weights}, row {r}");
            }
        }
    }

    /// Inputs with halves of other sizes, one of noughts, one of numbers too small to be any but nought, and the greatest of a power of two.
    fn inputs(cols: usize, count: usize) -> Vec<f32> {
        let mut x = numbers(7, cols * count, 1.0);
        for (i, x) in x.chunks_exact_mut(HALF).enumerate() {
            let by = [1.0, 0.0, 1e-3, 1e-42, 3e4, 1e30, 1.0][i % 7];
            x.iter_mut().for_each(|x| *x *= by);
            if i % 7 == 6 {
                x[5] = -f32::from_bits(1f32.to_bits() - 1 - (i as u32 % 2) * 0x1_0200);
            }
        }
        x
    }

    /// The same as whole numbers, by `fix`'s twin.
    fn fixed_inputs(cols: usize, count: usize) -> Vec<u32> {
        let mut room = Room::new(Pos { count: count as u32, ..Default::default() }, [floats(&inputs(cols, count)), vec![0; fixed_bytes(cols, count) / 4]]);
        room.twin(&fix(cols, true), fix_groups(cols, count));
        room.0[2].clone()
    }

    #[test]
    fn inputs_as_whole_numbers() {
        for (cols, count, sums) in [(512, 3, true), (1024, 18, false)] {
            let kernel = fix(cols, sums);
            text_is_sound(&kernel);
            let room = Room::new(Pos { count: count as u32, ..Default::default() }, [floats(&inputs(cols, count)), vec![0; fixed_bytes(cols, count) / 4]]);
            same_on_the_card(&kernel, &room, fix_groups(cols, count));
        }
        let (cols, count) = (1024, 18);
        let (x, y) = (inputs(cols, count), fixed_inputs(cols, count));
        let mut greatest = 0;
        for (t, x) in x.chunks_exact(cols).enumerate() {
            let got = fixed(cols, &y, t, singles::on());
            for (j, x) in x.iter().enumerate() {
                greatest = greatest.max(got.x[j].abs());
                let half = got.powers[j / HALF] / 2.0;
                assert!((got.x[j] as f32 * got.powers[j / HALF] - x).abs() <= half, "position {t}, number {j}");
            }
        }
        assert!(greatest <= GREATEST && greatest > GREATEST - 200, "{greatest}");
    }

    /// The room of a product: a made-up matrix and inputs for `count` positions.
    fn room(weights: Weights, rows: usize, cols: usize, count: usize) -> Room {
        let matrix = lay(weights, rows, cols, &made(weights, rows, cols, 5));
        let table = table(weights);
        let x = if whole_inputs(weights) { fixed_inputs(cols, count) } else { floats(&numbers(7, cols * count, 1.0)) };
        Room::new(Pos { count: count as u32, ..Default::default() }, [matrix, x, vec![0; count * Sums::of(rows, cols).count() * rows], if table.is_empty() { vec![0; 4] } else { table }])
    }

    #[test]
    fn the_card_gives_the_twins_bits() {
        for (i, weights) in ALL.into_iter().enumerate() {
            let (rows, cols) = ([256, 100, 320][i % 3], [512, 1024, 256][i % 3]);
            for (positions, count) in [(1, 1), (4, 3), (8, 8), (16, 19)] {
                for deep in if whole_inputs(weights) { vec![1, 2] } else { vec![1] } {
                    if positions > SIDE / 2 && !whole_inputs(weights) {
                        continue;
                    }
                    let kernel = few_by(weights, rows, cols, positions, deep, false);
                    text_is_sound(&kernel);
                    same_on_the_card(&kernel, &room(weights, rows, cols, count), few_groups_by(rows, cols, positions, count, deep));
                }
            }
        }
    }

    /// The products of a card that has no instruction for four bytes at once (`singles`): its kernels give their twins' bits, and those are the other way's.
    #[test]
    fn one_weight_at_a_time() {
        let cols = 512;
        // One float a group, two and four of them.
        for (weights, rows) in [(Weights::Kq(Kq::Q4k), 100), (Weights::Kq(Kq::Iq2xs), 320), (Weights::Kq(Kq::Iq3xxs), 256)] {
            let [at_once, one_by_one] = [false, true].map(|singles| {
                singles::WAY.set(Some(singles));
                [(8, 8, 2, false), (16, 19, 1, false), (32, 37, 1, true)].map(|(positions, count, deep, rounded)| {
                    let (fix, x, bytes) = if rounded { (coarse::fix(cols), numbers(7, cols * count, 1.0), coarse::fixed_bytes(cols, count)) } else { (fix(cols, true), inputs(cols, count), fixed_bytes(cols, count)) };
                    let mut made = Room::new(Pos { count: count as u32, ..Default::default() }, [floats(&x), vec![0; bytes / 4]]);
                    let (kernel, groups) = (few_by(weights, rows, cols, positions, deep, rounded), few_groups_by(rows, cols, positions, count, deep));
                    if singles {
                        text_is_sound(&fix);
                        same_on_the_card(&fix, &made, fix_groups(cols, count));
                    }
                    made.twin(&fix, fix_groups(cols, count));
                    let mut room = room(weights, rows, cols, count);
                    room.0[2] = made.0[2].clone();
                    if singles {
                        text_is_sound(&kernel);
                        same_on_the_card(&kernel, &room, groups);
                    }
                    room.twin(&kernel, groups);
                    room.0[3].clone()
                })
            });
            assert!(at_once == one_by_one, "{weights}");
        }
    }

    #[test]
    fn products_of_rounded_inputs() {
        for (i, weights) in ALL.into_iter().filter(|w| whole_inputs(*w)).enumerate() {
            let (rows, cols, count, positions) = ([256, 100, 320][i % 3], [512, 1024, 256][i % 3], 37, 32);
            let x = numbers(7, cols * count, 1.0);
            let mut made_ = Room::new(Pos { count: count as u32, ..Default::default() }, [floats(&x), vec![0; coarse::fixed_bytes(cols, count) / 4]]);
            let fix = coarse::fix(cols);
            text_is_sound(&fix);
            same_on_the_card(&fix, &made_, fix_groups(cols, count));
            made_.twin(&fix, fix_groups(cols, count));
            let mut room = room(weights, rows, cols, count);
            room.0[2] = made_.0[2].clone();
            let kernel = few_by(weights, rows, cols, positions, 1 + i % 2, true);
            text_is_sound(&kernel);
            same_on_the_card(&kernel, &room, few_groups_by(rows, cols, positions, count, 1 + i % 2));
            room.twin(&kernel, few_groups_by(rows, cols, positions, count, 1 + i % 2));
            let (sums, y, mut w, matrix) = (Sums::of(rows, cols), room.f32s(3), vec![0f32; cols], lay(weights, rows, cols, &made(weights, rows, cols, 5)));
            for r in 0..rows {
                row(weights, cols, &matrix, r, &mut w);
                for t in 0..count {
                    let got = sums.whole(|i| y[(t * sums.count() + i) * rows + r]) as f64;
                    let products = || w.iter().zip(&x[t * cols..]).map(|(w, x)| *w as f64 * *x as f64);
                    let (want, size) = (products().sum::<f64>(), products().map(|p| p * p).sum::<f64>().sqrt());
                    assert!((got - want).abs() <= 0.05 * size, "{weights}, row {r}, position {t}: {got} for {want}");
                }
            }
        }
    }

    #[test]
    fn products_are_the_weights_times_the_inputs() {
        for (i, weights) in ALL.into_iter().enumerate() {
            let (rows, cols, count) = (64, [512, 1024][i % 2], 18);
            let mut room = room(weights, rows, cols, count);
            room.twin(&few(weights, rows, cols, 32), few_groups(weights, rows, cols, 32, count));
            let x = if whole_inputs(weights) { inputs(cols, count) } else { numbers(7, cols * count, 1.0) };
            let (sums, y, mut w) = (Sums::of(rows, cols), room.f32s(3), vec![0f32; cols]);
            let matrix = lay(weights, rows, cols, &made(weights, rows, cols, 5));
            for r in 0..rows {
                row(weights, cols, &matrix, r, &mut w);
                for t in 0..count {
                    let got = sums.whole(|i| y[(t * sums.count() + i) * rows + r]) as f64;
                    let products = || w.iter().zip(&x[t * cols..]).map(|(w, x)| *w as f64 * *x as f64);
                    let (want, size) = (products().sum::<f64>(), products().map(f64::abs).sum::<f64>());
                    assert!((got - want).abs() <= 1e-4 * size, "{weights}, row {r}, position {t}: {got} for {want}");
                }
            }
        }
    }
}
