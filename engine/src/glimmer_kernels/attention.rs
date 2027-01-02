//! The attention of Muse Glimmer: every query of a row against the keys of all positions that its block sees, all of them or the last 2,048.
//!
//! ```text
//! heads    q = rms(q) * norm, turned                        keys     k = rms(k) * norm, turned, and v, as half floats into the cache
//! attend   e = exp(q k / sqrt(128) + 4), 0 for a position that the row does not see; for each block of 128 positions the sums of e, and of e * v
//! join     (blocks added) / (sums added) * sigmoid(gate)
//! ```
//!
//! **No greatest score is looked for.** Queries and keys are normed by heads, so that a score lies within +-|norms| sqrt(128), 43.8 in this model
//! (`safe`), and its exponential, moved up by e^4, between 2^-58 and 2^69: sums over a million positions stay far within 32 bits, and each block of
//! positions can be summed by itself, wherever it lies.
//!
//! **Orders of sums.** A score: the head's 128 numbers one after another, by a fused multiply-add from +0. The sums of e: the 64 positions of a tile
//! one after another, from +0; a block's two tiles one after another; the blocks one after another. The sums of e * v: the 128 positions of a
//! block one after another by a fused multiply-add from +0; the blocks one after another. Tiles and blocks lie at absolute positions, so that a
//! row's sums are the same in every run; a position that it does not see adds +0, which changes nothing.
//!
//! **Guesses side by side.** A run's rows stand one behind another, or are a tree: two guesses for the same place, each with those that follow it. Row r
//! has its keys and values at the run's first position and r, whatever its own position is, and sees of the run the rows that `lines` names. A line's
//! rows stand in its order, what lies between adds +0, and so its sums have the bits that they have where it is alone, as long as the run lies in
//! one tile. The rows that turn out to be the text are moved to their positions (`settle`).
//!
//! **The cache** holds half floats, `half` by hand, for a driver may round either way: keys as [kv head][tile of 64 positions][16][position][8 numbers],
//! what 64 threads, a position each, load at a time; values as [kv head][quad of 4 positions][64 pairs][position], what 64 threads, a pair of
//! numbers each, load at a time. A position lies at its number modulo `Sight::room`.
//!
//! **Pieces.** What `attend` leaves for `join` would not fit the card's cache in a long context or a long run: `Piece` names some rows and, where a
//! block sees all positions, `span` of them; `join` then takes over the totals of the piece before.

pub mod tree; // of a written run, on the card's matrix units
pub mod units; // the same for a long prompt that is read faster and not exactly, on the card's matrix units

use super::{SHARED, whole};
use crate::slabs::Sums;
use crate::functions::{self, exp, hex, recip, rsqrt, sigmoid};
use crate::nemo_kernels::{Access, Bound, Kernel, POS, fast, sum_c, sum_r};
use std::sync::Arc;

/// Numbers of a head; positions of a tile and of a block.
pub const HEAD: usize = 128;
pub const TILE: usize = 64;
pub const BLOCK: usize = 128;
/// What a score is moved up by, and what a value is made smaller by, so that it stands in a product of its own (a half float that goes into a
/// multiply-add as it is takes two cycles for each of them, not once).
const SHIFT: f32 = 4.0;
const SMALL: f32 = 1.0 / 16.0;
/// The greatest score that the sums are made for.
pub const MOST: f32 = 60.0;
/// The rows of the longest run whose rows see each other by `lines`.
pub const ROWS: usize = 32;
/// The blocks that `join` asks for at once, where they are many.
const AT_ONCE: usize = 8;

/// So many positions, filled up to a number of blocks that `join` goes over.
pub fn filled(positions: usize) -> usize {
    let blocks = positions.div_ceil(BLOCK);
    BLOCK * if blocks > 3 * AT_ONCE { blocks.next_multiple_of(AT_ONCE) } else { blocks }
}

/// What a row sees of the run that it stands in, itself always.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Own {
    /// The rows of its line, which `lines` names: of a run of no more than `ROWS` rows.
    Line,
    /// Those before it: of a prompt's run, however long it is.
    Before,
    /// All, those behind it too, as the draft model's do.
    All,
}

/// The heads of a block, and what they see.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Sight {
    pub heads: usize,
    pub kv: usize,
    /// A position sees itself and the window - 1 before it; None: all before it.
    pub window: Option<usize>,
    /// What it sees of its run.
    pub own: Own,
    /// Positions that the cache has room for, a multiple of 128.
    pub room: usize,
    /// Positions of a piece, a multiple of 128: with a window all that a piece's rows see (`Sight::spanned`).
    pub span: usize,
}

impl Sight {
    /// Queries of a key/value head.
    pub fn per(&self) -> usize {
        self.heads / self.kv
    }

    /// The span of a window for pieces of so many rows.
    pub fn spanned(window: usize, rows: usize) -> usize {
        filled(BLOCK - 1 + window - 1 + rows)
    }

    pub fn blocks(&self) -> usize {
        self.span / BLOCK
    }

    /// Bytes of a block's keys, and of its values.
    pub fn cache_bytes(&self) -> usize {
        self.kv * self.room * HEAD * 2
    }

    /// Numbers that `attend` leaves for `join` for each row of a piece: the blocks' sums of the values, and of the exponentials.
    pub fn left(&self) -> [usize; 2] {
        [self.blocks() * self.heads * HEAD, self.blocks() * self.heads]
    }

    fn sound(&self) {
        assert!(self.heads % self.kv == 0 && self.per() % 4 == 0 && self.room % BLOCK == 0 && self.span % BLOCK == 0 && self.span <= self.room, "{self:?}");
        assert!(self.window.is_none_or(|w| self.span >= Sight::spanned(w, 1)), "{self:?}: the span holds the window");
        assert!(self.own != Own::All || self.window.is_some(), "{self:?}: only with a window");
    }
}

/// Which rows and positions a dispatch serves (binding 1 of `attend` and `join`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Piece {
    /// The first position, a multiple of 128; nothing with a window, which begins where the piece's first row begins to see.
    pub first: u32,
    /// The first row of the run, and the rows; all of them where they are a tree.
    pub row: u32,
    pub rows: u32,
}

impl Piece {
    pub fn words(&self) -> [u32; 4] {
        [self.first, self.row, self.rows, 0]
    }
}

/// What a piece sees: `begin` a multiple of 128 at or before `from`, the first position that its first row sees; `last` the last one that any row sees.
struct Seen {
    begin: usize,
    last: usize,
    rows: std::ops::Range<usize>,
}

fn seen(sight: &Sight, b: &Bound) -> Seen {
    let (pos, piece) = (b.pos(), b.u32s(1));
    let end = (piece[1] + piece[2]).min(pos.count) as usize;
    let last = pos.pos as usize + if sight.own == Own::All { pos.count as usize } else { end } - 1;
    let rows = piece[1] as usize..end;
    match sight.window {
        Some(w) => Seen { begin: (pos.pos as usize + rows.start).saturating_sub(w - 1) / BLOCK * BLOCK, last, rows },
        None => Seen { begin: piece[0] as usize, last: last.min(piece[0] as usize + sight.span - 1), rows },
    }
}

/// `Piece` and `seen` in a kernel's text.
fn piece_text(sight: &Sight) -> String {
    let begin = match sight.window {
        Some(w) => format!("(max(pp.pos + piece.row, {0}u) - {0}u) / {BLOCK}u * {BLOCK}u", w - 1),
        None => "piece.first".into(),
    };
    let last = match sight.window {
        Some(_) if sight.own == Own::All => "pp.pos + pp.count - 1u".into(),
        Some(_) => "pp.pos + end_() - 1u".into(),
        None => format!("min(pp.pos + end_() - 1u, piece.first + {}u)", sight.span - 1),
    };
    format!(
        "
struct Piece {{ first: u32, row: u32, rows: u32, none: u32, }}
@group(0) @binding(1) var<uniform> piece: Piece;
fn end_() -> u32 {{ return min(piece.row + piece.rows, pp.count); }}
fn begin_() -> u32 {{ return {begin}; }}
fn last_() -> u32 {{ return {last}; }}
"
    )
}

/// For each row of a run the rows of it that it sees, a bit for each: itself and those of its line (binding 7 of `attend`). `behind`: the row that each
/// stands behind; the first one stands at the context's end. A row's position is as many past the run's first as it sees before itself.
pub fn lines(behind: impl Iterator<Item = usize>) -> [u32; ROWS] {
    let mut all = [0; ROWS];
    for (row, before) in behind.enumerate() {
        all[row] = 1 << row | if row > 0 { all[before] } else { 0 };
    }
    all
}

/// Whether the scores of a model with these norms stay within what the sums are made for.
pub fn safe(q_norm: &[f32], k_norm: &[f32]) -> bool {
    let most = |v: &[f32]| v.iter().fold(0f32, |m, v| m.max(v.abs()));
    most(q_norm) * most(k_norm) * (HEAD as f32).sqrt() <= MOST
}

/// The nearest half float, the greatest one for what lies above it: v's upper 11 bits by a product and two differences, and below 2^-14 its
/// multiple of 2^-24.
pub fn half(v: f32) -> u16 {
    let x = v.min(65504.0).max(-65504.0);
    let (sign, c) = ((x.to_bits() >> 16 & 0x8000) as u16, 8193.0 * x);
    if x.abs() < 6.103_515_6e-5 {
        let small = (x + 0.75) - 0.75;
        return if small == 0.0 { 0 } else { sign | (small.abs() * 16_777_216.0) as u16 };
    }
    let big = (c - (c - x)).to_bits();
    sign | (((big >> 23 & 255) - 112) << 10) as u16 | (big >> 13 & 0x3ff) as u16
}

const HALF: &str = "
fn half2_(v: vec2<f32>) -> u32 {
    let x = max(min(v, vec2<f32>(65504.0)), vec2<f32>(-65504.0));
    let c = x * 8193.0;
    let big = c - (c - x);
    let small = (x + 0.75) - 0.75;
    return pack2x16float(select(big, small, abs(x) < vec2<f32>(0x1p-14f)));
}
";

/// The cosine and sine for each pair of numbers of a head, by position: pair i of position p is turned by p * base^(-i / 64).
///
/// By sums and products in 64 bits alone, so that every system makes the same table.
pub struct Turns([f64; HEAD / 2]);

impl Turns {
    pub fn new(base: f64) -> Turns {
        // base^(1/64) by six square roots, which every processor rounds alike.
        let step = 1.0 / (0..6).fold(base, |b, _| b.sqrt());
        let mut by = 1.0;
        Turns(std::array::from_fn(|_| {
            let now = by;
            by *= step;
            now
        }))
    }

    /// [64 pairs][cosine, sine] of a position.
    pub fn row(&self, pos: usize, out: &mut [f32]) {
        for (out, by) in out.chunks_exact_mut(2).zip(&self.0) {
            let (cos, sin) = cos_sin(pos as f64 * by);
            (out[0], out[1]) = (cos as f32, sin as f32);
        }
    }
}

fn cos_sin(x: f64) -> (f64, f64) {
    use std::f64::consts::{FRAC_2_PI, FRAC_PI_2};
    let n = (x * FRAC_2_PI).round();
    let r = (-n).mul_add(6.123_233_995_736_766e-17, (-n).mul_add(FRAC_PI_2, x));
    let z = r * r;
    // Taylor's sums for |r| <= pi / 4.
    let series = |last: u32| (1..=last / 2).rev().fold(1.0, |s, k| (-z / ((2 * k - (last + 1) % 2) as f64 * (2 * k + 1 - (last + 1) % 2) as f64)) * s + 1.0);
    let (cos, sin) = (series(20), r * series(21));
    match n.rem_euclid(4.0) as u32 {
        0 => (cos, sin),
        1 => (-sin, cos),
        2 => (-cos, -sin),
        _ => (sin, -cos),
    }
}

/// The text that sums the squares of a thread's 16 numbers `a0` to `a3`, halves the eight sums of a head and leaves `f`: 1 / rms.
fn norm_text(eps: f32) -> String {
    let mut b = "    var sum = 0.0;\n".to_string();
    for i in 0..16 {
        let v = format!("a{}.{}", i / 4, ["x", "y", "z", "w"][i % 4]);
        b += &format!("    sum = fma({v}, {v}, sum);\n");
    }
    b + &format!(
        "    eight[lane] = sum;
    workgroupBarrier();
    let o = lane / 8u * 8u;
    let total = add_(add_(add_(eight[o], eight[o + 4u]), add_(eight[o + 2u], eight[o + 6u])), add_(add_(eight[o + 1u], eight[o + 5u]), add_(eight[o + 3u], eight[o + 7u])));
    let f = vec4<f32>(rsqrt_(fma(total, {}, {})));
",
        hex(1.0 / HEAD as f32),
        hex(eps)
    )
}

/// `u0` to `u3`, the thread's numbers normed and, with `turned`, turned: numbers 16 s to 16 s + 15 of a head.
fn turn_text(turned: bool) -> String {
    (0..4)
        .map(|i| {
            let normed = format!("    let b{i} = mul4_(mul4_(a{i}, f), norm[s * 4u + {i}u]);\n");
            normed
                + &if turned {
                    format!("    let t{i} = turn[row * 32u + s * 4u + {i}u];\n    let u{i} = fma(b{i}, t{i}.xxzz, mul4_(b{i}.yxwz, vec4<f32>(-t{i}.y, t{i}.y, -t{i}.w, t{i}.w)));\n")
                } else {
                    format!("    let u{i} = b{i};\n")
                }
        })
        .collect()
}

/// Both in Rust: a head's 128 numbers normed and turned where they stand.
fn normed(head: &mut [f32], norm: &[f32], eps: f32, turn: Option<&[f32]>) {
    let f = rsqrt(sum_r(head.iter().map(|v| (*v, *v))).mul_add(1.0 / HEAD as f32, eps));
    head.iter_mut().zip(norm).for_each(|(v, n)| *v = *v * f * n);
    if let Some(turn) = turn {
        for (v, t) in head.chunks_exact_mut(2).zip(turn.chunks_exact(2)) {
            (v[0], v[1]) = (v[0].mul_add(t[0], v[1] * -t[1]), v[1].mul_add(t[0], v[0] * t[1]));
        }
    }
}

/// The queries as the scores take them: normed by heads, turned in a block with a window.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `count` rows | uniform |
/// | 1 | the product, [row][part][heads][128] | read |
/// | 2 | the norm's 128 numbers | read |
/// | 3 | with `turned`: [row][64][cosine, sine] (`Turns`) | read |
/// | then | [row][kv head][number][query of the kv head]; with `halves` 16-bit floats, [row][kv head][16 numbers][query][number], as `units` takes them | write |
///
/// Dispatch [kv, rows, 1].
pub fn heads(sight: &Sight, parts: Sums, eps: f32, turned: bool, halves: bool) -> Kernel {
    use Access::*;
    let (heads, kv, per) = (sight.heads, sight.kv, sight.per());
    let out = if turned { 4 } else { 3 };
    let mut b = [POS, functions::wgsl(), if halves { HALF } else { "" }].concat();
    b += &format!(
        "
@group(0) @binding(1) var<storage, read> y: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> norm: array<vec4<f32>, 32>;
{}@group(0) @binding({out}) var<storage, read_write> q: array<{}>;
var<workgroup> eight: array<f32, {}>;

@compute @workgroup_size({})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let row = group.y;
    if (row >= pp.count) {{
        return;
    }}
    let query = lane / 8u;
    let s = lane % 8u;
    let at = (row * {}u + group.x * {per}u + query) * 32u + s * 4u;
",
        if turned { "@group(0) @binding(3) var<storage, read> turn: array<vec4<f32>>;\n" } else { "" },
        if halves { "vec4<u32>" } else { "f32" },
        8 * per,
        8 * per,
        parts.count() * heads,
    );
    b += &(0..4).map(|i| format!("    let a{i} = {};\n", parts.text("add4_", |p| format!("y[at + {}u]", p * heads * 32 + i)))).collect::<String>();
    b += &norm_text(eps);
    b += &turn_text(turned);
    if halves {
        b += &format!("    let to = (((row * {kv}u + group.x) * 8u + s) * {per}u + query) * 2u;\n");
        b += "    q[to] = vec4<u32>(half2_(u0.xy), half2_(u0.zw), half2_(u1.xy), half2_(u1.zw));\n    q[to + 1u] = vec4<u32>(half2_(u2.xy), half2_(u2.zw), half2_(u3.xy), half2_(u3.zw));\n";
    } else {
        b += &format!("    let to = ((row * {kv}u + group.x) * 128u + s * 16u) * {per}u + query;\n");
        b += &(0..16).map(|j| format!("    q[to + {}u] = u{}.{};\n", j * per, j / 4, ["x", "y", "z", "w"][j % 4])).collect::<String>();
    }
    b += "}\n";
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        for t in 0..b.pos().count as usize {
            for h in 0..heads {
                let mut head: Vec<f32> = (0..HEAD).map(|j| whole(b.f32s(1), parts, heads * HEAD, t, h * HEAD + j)).collect();
                normed(&mut head, &b.f32s(2)[..HEAD], eps, turned.then(|| &b.f32s(3)[t * HEAD..(t + 1) * HEAD]));
                if halves {
                    for (i, two) in head.chunks_exact(2).enumerate() {
                        let at = (((t * kv + h / per) * 8 + i / 8) * per + h % per) * 8 + i % 8;
                        // Safety: this call alone writes.
                        let to = unsafe { b.u32s_mut(out, at..at + 1) };
                        to[0] = half(two[0]) as u32 | (half(two[1]) as u32) << 16;
                    }
                    continue;
                }
                for (j, v) in head.iter().enumerate() {
                    let at = ((t * kv + h / per) * HEAD + j) * per + h % per;
                    // Safety: this call alone writes.
                    let to = unsafe { b.f32s_mut(out, at..at + 1) };
                    to[0] = *v;
                }
            }
        }
    });
    let access = [Uniform, Read, Read].into_iter().chain(turned.then_some(Read)).chain([Write]).collect();
    Kernel { name: format!("heads {heads}/{kv} of {parts} parts, turned {turned}{}", if halves { ", 16 bits" } else { "" }), text: b, constants: vec![], access, twin }
}

/// The run's keys, normed and turned, and its values into the cache.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: the first position and `count` rows | uniform |
/// | 1 | the keys' product, [row][part][kv][128] | read |
/// | 2 | the values', the same | read |
/// | 3 | the keys' norm, 128 numbers | read |
/// | 4 | with `turned`: [row][64][cosine, sine] | read |
/// | then | the block's keys | write |
/// | then | its values | write |
///
/// Dispatch [rows, 1, 1].
pub fn keys(sight: &Sight, parts: Sums, eps: f32, turned: bool) -> Kernel {
    use Access::*;
    let (kv, room) = (sight.kv, sight.room);
    let out = if turned { 5 } else { 4 };
    let mut b = [POS, functions::wgsl(), HALF].concat();
    b += &format!(
        "
@group(0) @binding(1) var<storage, read> keys: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> values: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> norm: array<vec4<f32>, 32>;
{}@group(0) @binding({out}) var<storage, read_write> k: array<vec4<u32>>;
@group(0) @binding({}) var<storage, read_write> v: array<u32>;
var<workgroup> eight: array<f32, {}>;

@compute @workgroup_size({})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let row = group.x;
    if (row >= pp.count) {{
        return;
    }}
    // The first half of the threads have the keys, the others the values: eight threads a head.
    let key = lane < {}u;
    let head = lane / 8u % {kv}u;
    let s = lane % 8u;
    let at = (row * {}u + head) * 32u + s * 4u;
    var a0: vec4<f32>;
    var a1: vec4<f32>;
    var a2: vec4<f32>;
    var a3: vec4<f32>;
    if (key) {{
",
        if turned { "@group(0) @binding(4) var<storage, read> turn: array<vec4<f32>>;\n" } else { "" },
        out + 1,
        16 * kv,
        16 * kv,
        8 * kv,
        parts.count() * kv,
    );
    let ask = |from: &str| (0..4).map(|i| format!("        a{i} = {};\n", parts.text("add4_", |p| format!("{from}[at + {}u]", p * kv * 32 + i)))).collect::<String>();
    b += &format!("{}    }} else {{\n{}    }}\n", ask("keys"), ask("values"));
    b += &norm_text(eps);
    b += &format!("    let place = (pp.pos + row) % {room}u;\n    if (key) {{\n");
    b += &turn_text(turned);
    b += &format!("    let to = ((head * {}u + place / 64u) * 16u + s * 2u) * 64u + place % 64u;\n", room / TILE);
    b += "    k[to] = vec4<u32>(half2_(u0.xy), half2_(u0.zw), half2_(u1.xy), half2_(u1.zw));\n    k[to + 64u] = vec4<u32>(half2_(u2.xy), half2_(u2.zw), half2_(u3.xy), half2_(u3.zw));\n";
    b += &format!("    }} else {{\n    let to = ((head * {}u + place / 4u) * 64u + s * 8u) * 4u + place % 4u;\n", room / 4);
    b += &(0..8).map(|j| format!("    v[to + {}u] = half2_(a{}.{});\n", 4 * j, j / 2, ["xy", "zw"][j % 2])).collect::<String>();
    b += "    }\n}\n";
    let sight = *sight;
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        let pos = b.pos();
        for t in 0..pos.count as usize {
            let place = (pos.pos as usize + t) % room;
            for h in 0..kv {
                let of = |i: usize| (0..HEAD).map(|j| whole(b.f32s(i), parts, kv * HEAD, t, h * HEAD + j)).collect::<Vec<f32>>();
                let (mut k, v) = (of(1), of(2));
                normed(&mut k, &b.f32s(3)[..HEAD], eps, turned.then(|| &b.f32s(4)[t * HEAD..(t + 1) * HEAD]));
                for i in 0..HEAD / 2 {
                    for (binding, from, at) in [(out, &k, key_word(&sight, h, place, i)), (out + 1, &v, value_word(&sight, h, place, i))] {
                        // Safety: this call alone writes.
                        let to = unsafe { b.u32s_mut(binding, at..at + 1) };
                        to[0] = half(from[2 * i]) as u32 | (half(from[2 * i + 1]) as u32) << 16;
                    }
                }
            }
        }
    });
    let access = [Uniform, Read, Read, Read].into_iter().chain(turned.then_some(Read)).chain([Write, Write]).collect();
    Kernel { name: format!("keys {kv} heads of {parts} parts in {room}, turned {turned}"), text: b, constants: vec![], access, twin }
}

/// The word of the cache that has numbers 2 i and 2 i + 1 of a head's key, and of its value, at a place of the room.
pub fn key_word(sight: &Sight, head: usize, place: usize, i: usize) -> usize {
    (((head * (sight.room / TILE) + place / TILE) * 16 + i / 4) * TILE + place % TILE) * 4 + i % 4
}

pub fn value_word(sight: &Sight, head: usize, place: usize, i: usize) -> usize {
    ((head * (sight.room / 4) + place / 4) * 64 + i) * 4 + place % 4
}

/// Unpacks numbers 2 i and 2 i + 1.
fn pair(word: u32) -> [f32; 2] {
    [crate::slabs::whole(word as u16), crate::slabs::whole((word >> 16) as u16)]
}

const EXP4: &str = "
fn exp4_(x: vec4<f32>) -> vec4<f32> { return vec4<f32>(exp_(x.x), exp_(x.y), exp_(x.z), exp_(x.w)); }
";

/// The scores of a piece's rows, their exponentials, and the sums of these and of the values by them, a block of 128 positions and a row a
/// group: the exponentials stand in the group's own memory. (Two kernels with them in the card's between took 120 us for 8,192 positions and 8 rows, this
/// one 65; two rows a group, which share what they read of the cache, 69.)
///
/// | binding | holds | |
/// |---|---|---|
/// | 0, 1 | `Pos`, `Piece` | uniform |
/// | 2 | the queries (`heads`) | read |
/// | 3 | the block's keys | read |
/// | 4 | its values | read |
/// | 5 | [row of the piece][block of the span][head][128] | write |
/// | 6 | [row of the piece][block of the span][head] | write |
/// | 7 | with `Own::Line`: `lines` | uniform |
///
/// Dispatch [span / 128, kv, rows of the piece].
pub fn attend(sight: &Sight) -> Kernel {
    use Access::*;
    sight.sound();
    let Sight { heads, kv, window, own: seen_, room, .. } = *sight;
    let (lined, ahead) = (seen_ == Own::Line, seen_ == Own::All);
    let (per, fours, blocks) = (sight.per(), sight.per() / 4, sight.blocks());
    // A thread has a position for the scores, then a pair of a value's numbers for half of the queries.
    let own = fours.div_ceil(2);
    let each = |line: &dyn Fn(usize) -> String| (0..fours).map(line).collect::<String>();
    let of_own = |line: &dyn Fn(usize) -> String| (0..own).map(line).collect::<String>();
    const QUADS: usize = BLOCK / 4;
    let mut b = [POS, &piece_text(sight), functions::wgsl(), SHARED, EXP4].concat();
    if lined {
        b += &format!("@group(0) @binding(7) var<uniform> lines: array<vec4<u32>, {}>;\n", ROWS / 4);
    }
    b += &format!(
        "
@group(0) @binding(2) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> k: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> v: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> w: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> blocks: array<vec4<f32>>;
var<workgroup> e: array<vec4<f32>, {}>;    // [four queries][position]
var<workgroup> tiles: array<vec4<f32>, {}>;

@compute @workgroup_size({BLOCK})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let last = last_();
    let row = piece.row + group.z;
    let from_here = begin_() + group.x * {BLOCK}u;
    if (from_here > last || row >= end_()) {{
        return;
    }}
    let p = from_here + lane;
    let keys = ((group.y * {}u + (p / {TILE}u) % {}u) * 16u) * {TILE}u + p % {TILE}u;
    let query = (row * {kv}u + group.y) * {}u;
    let pair = lane % 64u;
    let here = (group.y * {}u + (from_here / 4u) % {}u) * 64u + pair;
",
        fours * BLOCK,
        2 * fours,
        room / TILE,
        room / TILE,
        HEAD * fours,
        room / 4,
        room / 4,
    );
    // In loops, not written out: a card fetches a kernel's code as it goes, and what runs once waits for every line of it. The key and what the
    // second part begins with are asked for at once, the rest a step ahead.
    b += &(0..4).map(|i| format!("    var c{i} = k[keys + {}u];\n", i * TILE)).collect::<String>();
    b += &(0..4).map(|i| format!("    var n{i} = v[here + {}u];\n", 64 * i)).collect::<String>();
    b += &each(&|m| format!("    var z{m} = vec4<f32>();\n"));
    b += "    for (var part = 0u; part < 4u; part++) {\n";
    b += &(0..4).map(|i| format!("        let b{i} = c{i};\n")).collect::<String>();
    b += "        if (part < 3u) {\n";
    b += &(0..4).map(|i| format!("            c{i} = k[keys + part * {}u + {}u];\n", 4 * TILE, (4 + i) * TILE)).collect::<String>();
    b += "        }\n";
    let scale = hex(1.0 / (HEAD as f32).sqrt());
    for i in 0..4 {
        for (w, c) in ["x", "y", "z", "w"].into_iter().enumerate() {
            b += &format!("        let k{i}{w} = unpack2x16float(b{i}.{c}) * {scale};\n");
        }
        for j in 0..8 {
            b += &each(&|m| format!("        z{m} = fma(vec4<f32>(k{i}{}.{}), q[query + part * {}u + {}u], z{m});\n", j / 2, ["x", "y"][j % 2], 32 * fours, (8 * i + j) * fours + m));
        }
    }
    b += "    }\n";
    if lined {
        b += &format!("    let line = lines[row / 4u][row % 4u];\n    let on_it = p < pp.pos || (p < pp.pos + {ROWS}u && ((line >> ((p - pp.pos) % {ROWS}u)) & 1u) == 1u);\n");
    }
    let sees = match window {
        Some(w) if ahead => format!("p < pp.pos + pp.count && p + {w}u > pp.pos + row"),
        Some(w) if lined => format!("on_it && p + {w}u >= pp.pos + countOneBits(line)"),
        Some(w) => format!("p <= pp.pos + row && p + {w}u > pp.pos + row"),
        None if lined => "on_it".into(),
        None => "p <= pp.pos + row".into(),
    };
    b += &format!("    let sees = {sees};\n");
    b += &each(&|m| format!("    e[{}u + lane] = select(vec4<f32>(), exp4_(add4_(z{m}, vec4<f32>({SHIFT:.1}))), sees);\n", m * BLOCK));
    b += &format!(
        "    workgroupBarrier();
    if (lane < {0}u) {{
        var s = vec4<f32>();
        for (var i = 0u; i < {TILE}u; i++) {{
            s = add4_(s, e[lane * {TILE}u + i]);
        }}
        tiles[lane] = s;
    }}
    let mine = lane / 64u * {own}u;
",
        2 * fours,
    );
    b += &of_own(&|m| format!("    var x{m} = vec4<f32>();\n    var y{m} = vec4<f32>();\n"));
    b += &format!("    for (var step = 0u; step < {}u; step++) {{\n", QUADS / 4);
    b += &(0..4).map(|i| format!("        let o{i} = n{i};\n")).collect::<String>();
    b += &format!("        if (step < {}u) {{\n", QUADS / 4 - 1);
    b += &(0..4).map(|i| format!("            n{i} = v[here + step * 256u + {}u];\n", 64 * (4 + i))).collect::<String>();
    b += "        }\n";
    for p in 0..16 {
        b += &format!("        let a{p} = mul2_(unpack2x16float(o{}.{}), vec2<f32>({}));\n", p / 4, ["x", "y", "z", "w"][p % 4], hex(SMALL));
        b += &of_own(&|m| {
            let from = if fours == 1 { format!("e[step * 16u + {p}u]") } else { format!("e[(mine + {m}u) * {BLOCK}u + step * 16u + {p}u]") };
            format!("        let s{p}_{m} = {from};\n        x{m} = fma(s{p}_{m}, vec4<f32>(a{p}.x), x{m});\n        y{m} = fma(s{p}_{m}, vec4<f32>(a{p}.y), y{m});\n")
        });
    }
    b += "    }\n";
    // Where the queries are four in all, one half of the threads has them.
    b += &format!("    if (mine + {}u < {fours}u) {{\n    let to = ((group.z * {blocks}u + group.x) * {heads}u + group.y * {per}u + mine * 4u) * 64u + pair;\n", own - 1);
    b += &of_own(&|m| ["x", "y", "z", "w"].iter().enumerate().map(|(i, c)| format!("    w[to + {}u] = vec2<f32>(x{m}.{c}, y{m}.{c});\n", (4 * m + i) * 64)).collect());
    b += &format!(
        "    }}
    workgroupBarrier();
    if (lane < {fours}u) {{
        blocks[((group.z * {blocks}u + group.x) * {kv}u + group.y) * {fours}u + lane] = add4_(tiles[lane * 2u], tiles[lane * 2u + 1u]);
    }}
}}
"
    );
    let sight = *sight;
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        let Seen { begin, last, rows } = seen(&sight, b);
        let (pos, scale) = (b.pos().pos as usize, 1.0 / (HEAD as f32).sqrt());
        crate::cpu::run(rows.len(), &|local| {
            fast(|| {
                let line = if lined { b.u32s(7)[rows.start + local] } else { 0 };
                let own = pos + if lined { line.count_ones() as usize - 1 } else { rows.start + local };
                for h in 0..heads {
                    let q = &b.f32s(2)[((rows.start + local) * kv + h / per) * HEAD * per..][..HEAD * per];
                    for block in (0..blocks).take_while(|i| begin + i * BLOCK <= last) {
                        let (mut sums, mut tiles) = ([0f32; HEAD], [0f32; BLOCK / TILE]);
                        for i in 0..BLOCK {
                            let p = begin + block * BLOCK + i;
                            let on_it = match seen_ {
                                Own::Line => p < pos || p < pos + ROWS && line >> (p - pos) & 1 == 1,
                                Own::Before => p <= own,
                                Own::All => p <= last,
                            };
                            let sees = on_it && window.is_none_or(|w| p + w > own);
                            let e = if sees {
                                let keys = (0..HEAD / 2).flat_map(|i| pair(b.u32s(3)[key_word(&sight, h / per, p % room, i)]));
                                exp(sum_c(keys.enumerate().map(|(d, k)| (k * scale, q[d * per + h % per]))) + SHIFT)
                            } else {
                                0.0
                            };
                            tiles[i / TILE] += e;
                            for i in 0..HEAD / 2 {
                                let v = pair(b.u32s(4)[value_word(&sight, h / per, p % room, i)]);
                                (0..2).for_each(|c| sums[2 * i + c] = e.mul_add(v[c] * SMALL, sums[2 * i + c]));
                            }
                        }
                        let at = (local * blocks + block) * heads + h;
                        // Safety: numbers of this row alone.
                        unsafe { b.f32s_mut(5, at * HEAD..(at + 1) * HEAD) }.copy_from_slice(&sums);
                        // Safety: as above.
                        let to = unsafe { b.f32s_mut(6, at..at + 1) };
                        to[0] = tiles[0] + tiles[1];
                    }
                }
            })
        });
    });
    let access = [Uniform, Uniform, Read, Read, Read, Write, Write].into_iter().chain(lined.then_some(Uniform)).collect();
    Kernel { name: format!("attend, {sight:?}"), text: b, constants: vec![], access, twin }
}

/// The rows of a run of guesses that turned out to be the text, moved to their positions: a block's keys and values. The path names them: the n-th from 1 on
/// belongs to row n of the run, where it stands or which lies before it.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` of the run | uniform |
/// | 1 | the path: how many they are, then the row of each; `PATH` words | uniform |
/// | 2 | the block's keys | write |
/// | 3 | its values | write |
///
/// Dispatch [kv, 1, 1].
pub fn settle(sight: &Sight) -> Kernel {
    use Access::*;
    let Sight { kv, room, .. } = *sight;
    let text = format!(
        "{POS}{PATH_TEXT}
@group(0) @binding(2) var<storage, read_write> k: array<u32>;
@group(0) @binding(3) var<storage, read_write> v: array<u32>;

@compute @workgroup_size({TILE})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) i: u32) {{
    // A thread has a pair of a head's numbers, and nothing to do with the others.
    let keys = (group.x * {}u * 16u + i / 4u) * 256u + i % 4u;
    let values = (group.x * {}u * 64u + i) * 4u;
    for (var to = 1u; to <= path[0].x; to++) {{
        let row = path[to / 4u][to % 4u];
        if (row != to) {{
            let a = (pp.pos + row) % {room}u;
            let b = (pp.pos + to) % {room}u;
            k[keys + b / 64u * 4096u + b % 64u * 4u] = k[keys + a / 64u * 4096u + a % 64u * 4u];
            v[values + b / 4u * 256u + b % 4u] = v[values + a / 4u * 256u + a % 4u];
        }}
    }}
}}
",
        room / TILE,
        room / 4,
    );
    let sight = *sight;
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        let (pos, path) = (b.pos().pos as usize, b.u32s(1).to_vec());
        for to in 1..=path[0] as usize {
            let [a, c] = [path[to] as usize, to].map(|row| (pos + row) % room);
            for (h, i) in (0..kv).flat_map(|h| (0..HEAD / 2).map(move |i| (h, i))) {
                for (binding, word) in [(2, key_word as fn(&Sight, usize, usize, usize) -> usize), (3, value_word)] {
                    let from = b.u32s(binding)[word(&sight, h, a, i)];
                    let at = word(&sight, h, c, i);
                    // Safety: this call alone writes.
                    let to = unsafe { b.u32s_mut(binding, at..at + 1) };
                    to[0] = from;
                }
            }
        }
    });
    Kernel { name: format!("settle {kv} heads in {room}"), text, constants: vec![], access: vec![Uniform, Uniform, Write, Write], twin }
}

/// A piece of a block's keys and values out of a cache in RAM of `room` positions into one of `span` in the card's memory, for kernels with `Sight::room` =
/// `span`: they read a position again for every few rows, and over the link once has to do.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0, 1 | `Pos`, `Piece` | uniform |
/// | 2, 3 | the keys and the values in RAM | read |
/// | 4, 5 | the piece's | write |
///
/// Dispatch [span / 16, kv, 1].
pub fn fetch(kv: usize, room: usize, span: usize) -> Kernel {
    use Access::*;
    let text = format!(
        "{POS}
struct Piece {{ first: u32, row: u32, rows: u32, none: u32, }}
@group(0) @binding(1) var<uniform> piece: Piece;
@group(0) @binding(2) var<storage, read> keys: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> values: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> k: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read_write> v: array<vec4<u32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    // A position has 16 vec4 of a head's keys, as many of its values, and both caches have whole tiles of positions one behind another.
    let at = group.x * 256u + lane;
    let old = (group.y * {room}u + piece.first) * 16u + at;
    let to = group.y * {}u + at;
    k[to] = keys[old];
    v[to] = values[old];
}}
",
        span * 16,
    );
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        let first = b.u32s(1)[0] as usize;
        for (h, binding) in (0..kv).flat_map(|h| [2, 3].map(|binding| (h, binding))) {
            let (from, to) = ((h * room + first) * 64, h * span * 64);
            // Safety: this call alone writes.
            unsafe { b.u32s_mut(binding + 2, to..to + span * 64) }.copy_from_slice(&b.u32s(binding)[from..from + span * 64]);
        }
    });
    Kernel { name: format!("fetch {span} positions of {room}, {kv} heads"), text, constants: vec![], access: vec![Uniform, Uniform, Read, Read, Write, Write], twin }
}

/// The words of a path, and binding 1 of the kernels that take one.
pub const PATH: usize = 16;
pub const PATH_TEXT: &str = "
@group(0) @binding(1) var<uniform> path: array<vec4<u32>, 4>;
";

/// Numbers of the totals that a piece hands to the next one, a row: each head's 128 and its sum, in 130.
pub fn totals(heads: usize) -> usize {
    heads * (HEAD + 2)
}

/// Whether a piece takes over the totals of the one before it, whether it is the last of its rows, and whether the block has a gate.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Turn {
    pub goes_on: bool,
    pub ends: bool,
    pub gated: bool,
}

impl Turn {
    /// The one piece of a run whose rows see no more than a span.
    pub const ALONE: Turn = Turn { goes_on: false, ends: true, gated: true };
}

/// A piece's blocks added up; for the last piece of its rows what the block's last product takes: the values' mean by the exponentials, times
/// sigmoid(gate) where there is one.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0, 1 | `Pos`, `Piece` | uniform |
/// | 2, 3 | what `values` left | read |
/// | 4 | where `ends` and `gated`: the gate, [row][part][heads][128] | read |
/// | then | unless one piece is all: the totals, [row of the piece][`totals`] | read where `ends`, else write (read too) |
/// | then | where `ends`: the product's input, rows of heads * 128 as `to` says | write |
///
/// Dispatch [heads, rows of the piece, 1].
pub fn join(sight: &Sight, parts: Sums, turn: Turn) -> Kernel {
    use Access::*;
    sight.sound();
    let (heads, blocks) = (sight.heads, sight.blocks());
    let Turn { goes_on, ends, gated } = turn;
    let (carries, gated) = (goes_on || !ends, gated && ends);
    let kept = 4 + gated as usize;
    let out = kept + carries as usize;
    let mut b = [POS, &piece_text(sight), functions::wgsl(), SHARED].concat();
    b += "
@group(0) @binding(2) var<storage, read> w: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> blocks: array<f32>;
";
    if gated {
        b += "@group(0) @binding(4) var<storage, read> gate: array<vec2<f32>>;\n";
    }
    if ends {
        b += &format!("@group(0) @binding({out}) var<storage, read_write> out: array<vec2<f32>>;\n");
    }
    if carries {
        b += &format!("@group(0) @binding({kept}) var<storage, {}> kept: array<vec2<f32>>;\n", if ends { "read" } else { "read_write" });
    }
    b += &format!(
        "
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let row = piece.row + group.y;
    let begin = begin_();
    let last = last_();
    if (row >= end_()) {{
        return;
    }}
    let from_w = (group.y * {}u + group.x) * 64u + lane;
    let from_s = group.y * {}u + group.x;
",
        blocks * heads,
        blocks * heads,
    );
    if carries {
        b += &format!("    let held = (group.y * {heads}u + group.x) * 65u;\n");
    }
    b += &if goes_on { "    var total = kept[held + lane];\n    var sum = kept[held + 64u].x;\n".to_string() } else { "    var total = vec2<f32>();\n    var sum = 0.0;\n".into() };
    // Several blocks are asked for at once; one behind the last position adds nothing.
    let some = |at: &dyn Fn(usize) -> String, count: usize| {
        let ask: String = (0..count).map(|i| format!("        let w{i} = w[from_w + {0} * {1}u];\n        let s{i} = blocks[from_s + {0} * {heads}u];\n", at(i), heads * 64)).collect();
        let add = (0..count).map(|i| format!("        let there{i} = begin + {} * {BLOCK}u <= last;\n        total = add2_(total, select(vec2<f32>(), w{i}, there{i}));\n        sum = add_(sum, select(0.0, s{i}, there{i}));\n", at(i)));
        ask + &add.collect::<String>()
    };
    if blocks <= 3 * AT_ONCE {
        b += &format!("    {{\n{}    }}\n", some(&|i| format!("{i}u"), blocks));
    } else {
        assert!(blocks % AT_ONCE == 0, "{blocks} blocks of a span");
        b += &format!("    for (var at = 0u; at < {blocks}u && begin + at * {BLOCK}u <= last; at += {AT_ONCE}u) {{\n{}    }}\n", some(&|i| format!("(at + {i}u)"), AT_ONCE));
    }
    if ends {
        b += &format!("    let f = mul_(recip_(sum), {});\n    let mean = mul2_(total, vec2<f32>(f));\n", hex(1.0 / SMALL));
        b += &if gated {
            format!(
                "    let from_gate = (row * {}u + group.x) * 64u + lane;\n    let g = {};\n    let o = mul2_(mean, vec2<f32>(sigmoid_(g.x), sigmoid_(g.y)));\n",
                parts.count() * heads,
                parts.text("add2_", |p| format!("gate[from_gate + {}u]", p * heads * 64)),
            )
        } else {
            "    let o = mean;\n".to_string()
        };
        b += &format!("    out[(row * {heads}u + group.x) * 64u + lane] = o;\n");
    } else {
        b += "    kept[held + lane] = total;\n    if (lane == 0u) {\n        kept[held + 64u] = vec2<f32>(sum, 0.0);\n    }\n";
    }
    b += "}\n";
    let sight = *sight;
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        let Seen { begin, last, rows } = seen(&sight, b);
        crate::cpu::run(rows.len(), &|local| {
            for h in 0..heads {
                let held = (local * heads + h) * (HEAD + 2);
                let (mut total, mut sum) = ([0f32; HEAD], 0f32);
                if goes_on {
                    total.copy_from_slice(&b.f32s(kept)[held..held + HEAD]);
                    sum = b.f32s(kept)[held + HEAD];
                }
                for block in (0..blocks).take_while(|i| begin + i * BLOCK <= last) {
                    let at = (local * blocks + block) * heads + h;
                    total.iter_mut().zip(&b.f32s(2)[at * HEAD..]).for_each(|(t, w)| *t += w);
                    sum += b.f32s(3)[at];
                }
                if !ends {
                    // Safety: numbers of this row alone.
                    let to = unsafe { b.f32s_mut(kept, held..held + HEAD + 2) };
                    to[..HEAD].copy_from_slice(&total);
                    (to[HEAD], to[HEAD + 1]) = (sum, 0.0);
                    continue;
                }
                let f = recip(sum) * (1.0 / SMALL);
                for (j, t) in total.iter().enumerate() {
                    let (row, c) = (rows.start + local, h * HEAD + j);
                    let at = row * heads * HEAD + c;
                    // Safety: as above.
                    let to = unsafe { b.f32s_mut(out, at..at + 1) };
                    to[0] = if gated { t * f * sigmoid(whole(b.f32s(4), parts, heads * HEAD, row, c)) } else { t * f };
                }
            }
        });
    });
    let access = [Uniform, Uniform, Read, Read].into_iter().chain(gated.then_some(Read)).chain(carries.then_some(if ends { Read } else { Write })).chain(ends.then_some(Write)).collect();
    Kernel { name: format!("join of {parts} parts, {turn:?}, {sight:?}"), text: b, constants: vec![], access, twin }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo_kernels::Pos;
    use crate::nemo_kernels::testing::{Room, floats, numbers, same_on_the_card, text_is_sound};

    #[test]
    fn halves() {
        for bits in (0..=u16::MAX).filter(|b| b & 0x7c00 != 0x7c00 && *b != 0x8000) {
            assert_eq!(half(crate::slabs::whole(bits)), bits);
        }
        for v in numbers(4, 20_000, 1.0).into_iter().chain(numbers(5, 20_000, 1e-5)).chain(numbers(6, 20_000, 3e4)) {
            let got = crate::slabs::whole(half(v)) as f64;
            let step = (v.abs().max(6.2e-5) as f64).log2().floor().exp2() / 1024.0;
            assert!((got - (v as f64).clamp(-65504.0, 65504.0)).abs() <= step / 2.0, "{v} to {got}");
        }
        assert_eq!((half(1e9), half(-1e9), half(1e-30), half(-1e-30)), (0x7bff, 0xfbff, 0, 0));
    }

    #[test]
    fn turns_are_cosines_and_sines() {
        let turns = Turns::new(500_000.0);
        let mut row = [0f32; HEAD];
        for pos in [0, 1, 2047, 131_071, 1_048_575] {
            turns.row(pos, &mut row);
            for i in 0..HEAD / 2 {
                let angle = pos as f64 * 500_000f64.powf(-(i as f64) / 64.0);
                assert!((row[2 * i] as f64 - angle.cos()).abs() < 7e-8 && (row[2 * i + 1] as f64 - angle.sin()).abs() < 7e-8, "pair {i} of {pos}");
            }
        }
    }

    const EPS: f32 = 1e-5;

    fn of(seed: u64, count: usize, size: f32) -> Vec<u32> {
        floats(&numbers(seed, count, size))
    }

    /// A cache of made-up half floats.
    fn cache(sight: &Sight, seed: u64, size: f32) -> Vec<u32> {
        numbers(seed, sight.cache_bytes() / 2, size).chunks_exact(2).map(|v| half(v[0]) as u32 | (half(v[1]) as u32) << 16).collect()
    }

    fn turned_rows(pos: usize, rows: usize) -> Vec<u32> {
        let (turns, mut all) = (Turns::new(500_000.0), vec![0f32; rows * HEAD]);
        all.chunks_exact_mut(HEAD).enumerate().for_each(|(t, row)| turns.row(pos + t, row));
        floats(&all)
    }

    #[test]
    fn queries_and_keys() {
        for (heads_, kv, parts, rows, pos, window) in [(32, 2, Sums { parts: 4, quarters: 4 }, 3, 700, Some(200)), (8, 2, Sums::WHOLE, 5, 254, None), (32, 8, Sums { parts: 4, quarters: 1 }, 2, 3, Some(64))] {
            let sight = Sight { heads: heads_, kv, window, own: Own::Line, room: 512, span: 512 };
            let turned = window.is_some();
            let at = Pos { pos, count: rows as u32, ..Default::default() };
            let turn = || turned.then(|| turned_rows(pos as usize, rows));
            for halves in [false, true] {
                let kernel = heads(&sight, parts, EPS, turned, halves);
                text_is_sound(&kernel);
                let room = Room::new(at, [of(1, rows * parts.count() * heads_ * HEAD, 0.5), of(2, HEAD, 3.0)].into_iter().chain(turn()).chain([vec![0; rows * heads_ * HEAD / (1 + halves as usize)]]));
                same_on_the_card(&kernel, &room, [kv as u32, rows as u32, 1]);
            }
            let kernel = keys(&sight, parts, EPS, turned);
            text_is_sound(&kernel);
            let small = [of(3, rows * parts.count() * kv * HEAD, 0.5), of(4, rows * parts.count() * kv * HEAD, 1e-4), of(5, HEAD, 1.0)];
            let room = Room::new(at, small.into_iter().chain(turn()).chain([cache(&sight, 6, 1.0), cache(&sight, 7, 1.0)]));
            same_on_the_card(&kernel, &room, [rows as u32, 1, 1]);
        }
    }

    /// The two kernels in a row for all pieces, on the card and by the twins, the one's outputs the other's inputs: what `join` leaves.
    fn attention(sight: &Sight, pos: usize, rows: usize, pieces: &[Piece], check: bool) -> Vec<f32> {
        let rows: Vec<(usize, u64)> = (0..rows).map(|t| (t.saturating_sub(1), (pos + t) as u64)).collect();
        attention_of(sight, pos, &rows, [cache(sight, 11, 1.0), cache(sight, 12, 4.0)], pieces, check)
    }

    /// The same for rows of which each stands behind another one, with the seed of its queries; and the cache.
    fn attention_of(sight: &Sight, pos: usize, run: &[(usize, u64)], [keys, values_]: [Vec<u32>; 2], pieces: &[Piece], check: bool) -> Vec<f32> {
        let rows = run.len();
        let at = Pos { pos: pos as u32, count: rows as u32, ..Default::default() };
        // Queries of a position are the same whichever run it comes in.
        let q: Vec<u32> = run.iter().flat_map(|r| of(1000 + r.1, sight.heads * HEAD, 1.5)).collect();
        let gate: Vec<u32> = run.iter().flat_map(|r| of(5000 + r.1, sight.heads * HEAD, 2.0)).collect();
        let lines = (sight.own == Own::Line).then(|| lines(run.iter().map(|r| r.0)).to_vec());
        let mut out = vec![0u32; rows * sight.heads * HEAD];
        let most = pieces.iter().map(|p| p.rows as usize).max().unwrap();
        let left = sight.left().map(|n| n * most);
        let mut kept = vec![0u32; most * totals(sight.heads)];
        let run = |kernel: &Kernel, room: &mut Room, groups: [u32; 3]| {
            if check {
                text_is_sound(kernel);
                same_on_the_card(kernel, room, groups);
            }
            room.twin(kernel, groups);
        };
        for (i, piece) in pieces.iter().enumerate() {
            let words = piece.words().to_vec();
            let mut two = Room::new(at, [words.clone(), q.clone(), keys.clone(), values_.clone(), vec![0; left[0]], vec![0; left[1]]].into_iter().chain(lines.clone()));
            run(&attend(sight), &mut two, [sight.blocks() as u32, sight.kv as u32, piece.rows]);
            let turn = Turn { goes_on: i > 0 && pieces[i - 1].row == piece.row, ends: pieces.get(i + 1).is_none_or(|next| next.row != piece.row), gated: sight.own != Own::All };
            let kernel = join(sight, Sums::WHOLE, turn);
            let mut three = Room::new(at, [words, two.0[5].clone(), two.0[6].clone()].into_iter().chain((turn.ends && turn.gated).then(|| gate.clone())).chain((turn.goes_on || !turn.ends).then(|| kept.clone())).chain(turn.ends.then(|| out.clone())));
            run(&kernel, &mut three, [sight.heads as u32, piece.rows, 1]);
            if turn.ends { out = three.0.pop().unwrap() } else { kept = three.0.pop().unwrap() }
        }
        out.into_iter().map(f32::from_bits).collect()
    }

    fn all_rows(first: u32, rows: usize) -> Piece {
        Piece { first, row: 0, rows: rows as u32 }
    }

    #[test]
    fn the_attention_is_the_formula() {
        for (window, own) in [(None, Own::Line), (Some(100), Own::Line), (Some(100), Own::All)] {
            let ahead = own == Own::All;
            let sight = Sight { heads: 8, kv: 2, window, own, room: 1024, span: 512 };
            let (pos, rows) = (301, 3);
            let got = attention(&sight, pos, rows, &[all_rows(0, rows)], false);
            let (keys, values) = (cache(&sight, 11, 1.0), cache(&sight, 12, 4.0));
            for t in 0..rows {
                let (q, gate) = (numbers(1000 + (pos + t) as u64, 8 * HEAD, 1.5), numbers(5000 + (pos + t) as u64, 8 * HEAD, 2.0));
                for h in 0..8 {
                    let from = window.map_or(0, |w| pos + t + 1 - w);
                    let (mut total, mut sum) = ([0f64; HEAD], 0f64);
                    for p in from..=if ahead { pos + rows - 1 } else { pos + t } {
                        let of = |words: &[u32], word: &dyn Fn(usize) -> usize| (0..HEAD / 2).flat_map(|i| pair(words[word(i)])).map(f64::from).collect::<Vec<f64>>();
                        let k = of(&keys, &|i| key_word(&sight, h / 4, p, i));
                        let v = of(&values, &|i| value_word(&sight, h / 4, p, i));
                        let score: f64 = (0..HEAD).map(|d| k[d] * q[((h / 4) * HEAD + d) * 4 + h % 4] as f64).sum();
                        let e = (score / 128f64.sqrt()).exp();
                        sum += e;
                        (0..HEAD).for_each(|d| total[d] += e * v[d]);
                    }
                    for d in 0..HEAD {
                        let want = total[d] / sum / if ahead { 1.0 } else { 1.0 + (-gate[h * HEAD + d] as f64).exp() };
                        let got = got[(t * 8 + h) * HEAD + d] as f64;
                        assert!((got - want).abs() < 1e-5, "{window:?}, row {t}, head {h}, number {d}: {got} for {want}");
                    }
                }
            }
        }
    }

    /// The same positions in one run, one by one, in pieces of rows and in pieces of positions: the same bits. And each kernel on the card.
    #[test]
    fn every_way_to_cut_a_run_gives_the_same_bits() {
        let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (heads, kv, window) in [(16, 2, None), (32, 2, Some(300))] {
            let sight = |span: usize| Sight { heads, kv, window, own: Own::Line, room: 2048, span };
            let (pos, rows, width) = (1530, 6, heads * HEAD);
            let wide = window.map_or(2048, |w| Sight::spanned(w, rows));
            let one = attention(&sight(wide), pos, rows, &[all_rows(0, rows)], true);
            for t in [0, 5] {
                assert_eq!(bits(&attention(&sight(wide), pos + t, 1, &[all_rows(0, 1)], t == 0)), bits(&one[t * width..(t + 1) * width]), "row {t} alone");
            }
            let by_rows: Vec<Piece> = (0..3).map(|i| Piece { first: 0, row: 2 * i, rows: 2 }).collect();
            assert_eq!(bits(&attention(&sight(wide), pos, rows, &by_rows, false)), bits(&one), "rows by twos");
            // As a prompt's longer run has them, which no list names.
            let before = Sight { own: Own::Before, ..sight(wide) };
            assert_eq!(bits(&attention(&before, pos, rows, &by_rows, true)), bits(&one), "rows by twos, each behind all before it");
            if window.is_none() {
                let pieces: Vec<Piece> = (0..4).map(|i| all_rows(512 * i, rows)).collect(); // the last one has positions of no row
                assert_eq!(bits(&attention(&sight(512), pos, rows, &pieces, true)), bits(&one), "positions by 512");
            }
        }
    }

    /// Guesses side by side: each line of a tree has the bits that it has alone, and once its rows are moved to their positions the cache is the one that
    /// it leaves alone.
    #[test]
    fn a_line_of_a_tree_has_the_bits_that_it_has_alone() {
        // Rows 0, 1, 2, 5 are one line; 0, 1, 3, 4, 6 another one.
        let behind = [0, 0, 1, 1, 3, 2, 4];
        let paths: [&[usize]; 2] = [&[0, 1, 2, 5], &[0, 1, 3, 4, 6]];
        for (window, pos) in [(None, 1536), (Some(300), 1539), (Some(300), 1977)] {
            let sight = Sight { heads: 16, kv: 2, window, own: Own::Line, room: 2048, span: window.map_or(2048, |w| Sight::spanned(w, 7)) };
            let caches = || [cache(&sight, 11, 1.0), cache(&sight, 12, 4.0)];
            let tree: Vec<(usize, u64)> = behind.iter().enumerate().map(|(row, &b)| (b, 70 + row as u64)).collect();
            let all = attention_of(&sight, pos, &tree, caches(), &[all_rows(0, 7)], true);
            for path in paths {
                let mut words = vec![0u32; PATH];
                words[0] = path.len() as u32 - 1;
                path[1..].iter().zip(&mut words[1..]).for_each(|(row, word)| *word = *row as u32);
                let [k, v] = caches();
                let mut room = Room::new(Pos { pos: pos as u32, count: 7, ..Default::default() }, [words, k, v]);
                let kernel = settle(&sight);
                text_is_sound(&kernel);
                same_on_the_card(&kernel, &room, [2, 1, 1]);
                room.twin(&kernel, [2, 1, 1]);
                let line: Vec<(usize, u64)> = path.iter().enumerate().map(|(i, &row)| (i.saturating_sub(1), 70 + row as u64)).collect();
                let alone = attention_of(&sight, pos, &line, [room.0[2].clone(), room.0[3].clone()], &[all_rows(0, path.len())], false);
                for (i, &row) in path.iter().enumerate() {
                    let width = 16 * HEAD;
                    let bits = |v: &[f32], row: usize| v[row * width..(row + 1) * width].iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&all, row), bits(&alone, i), "{window:?} at {pos}: row {row}, number {i} of its line");
                }
            }
        }
    }

    #[test]
    fn a_context_that_begins() {
        for (window, own) in [(None, Own::Line), (Some(300), Own::Line), (Some(300), Own::All)] {
            let sight = Sight { heads: 8, kv: 2, window, own, room: 1024, span: 1024 };
            attention(&sight, 0, 5, &[all_rows(0, 5)], true);
        }
    }
}
