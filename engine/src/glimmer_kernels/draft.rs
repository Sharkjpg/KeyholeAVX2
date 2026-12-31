//! The kernels that the draft model has beside the main model's: DFlash-2, five blocks that guess the tokens behind the last one all at once.
//!
//! Its blocks have no norm behind a product, but a short convolution over the positions of the run, before the attention and the feed-forward part
//! and behind each: number c of row t becomes w0 x[t][c] + w1 x[t - 1][c], where w is a weight of the file for each number plus one that a product
//! of the row itself makes for each 16 numbers.
//!
//! What it says is a guess that the main model checks, so its numbers need no reference; the twins give the card's bits all the same.

use super::attention::PATH_TEXT;
use super::{SHARED, WHOLE_W, squares, whole};
use crate::slabs::Sums;
use crate::functions::{self, hex, rsqrt};
use crate::nemo_kernels::{Access, Bound, Kernel, POS, fast};
use std::sync::Arc;

/// Rows of the features that the draft model reads: a block's input beside the others', x into slot `slot` of [row][slots][width].
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `count` rows | uniform |
/// | 1 | x, [row][width] | read |
/// | 2 | [row][slots][width] | write |
///
/// Dispatch [width / 256, rows, 1].
pub fn keep(width: usize, slot: usize, slots: usize) -> Kernel {
    use Access::*;
    assert!(width % 256 == 0 && slot < slots);
    let four = width / 4;
    let text = format!(
        "{POS}
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> kept: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    if (group.y < pp.count) {{
        let c = group.x * 64u + lane;
        kept[(group.y * {slots}u + {slot}u) * {four}u + c] = x[group.y * {four}u + c];
    }}
}}
"
    );
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        for t in 0..b.pos().count as usize {
            let at = (t * slots + slot) * width;
            // Safety: this call alone writes.
            unsafe { b.f32s_mut(2, at..at + width) }.copy_from_slice(&b.f32s(1)[t * width..][..width]);
        }
    });
    Kernel { name: format!("keep {width} as {slot} of {slots}"), text, constants: vec![], access: vec![Uniform, Read, Write], twin }
}

/// `attention::settle` for what `keep` left: rows of so many numbers, one behind another.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `count` rows | uniform |
/// | 1 | the path | uniform |
/// | 2 | [row][numbers] | write |
///
/// Dispatch [numbers / 256, 1, 1].
pub fn settle(numbers: usize) -> Kernel {
    use Access::*;
    assert!(numbers % 256 == 0);
    let text = format!(
        "{POS}{PATH_TEXT}
@group(0) @binding(2) var<storage, read_write> kept: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let c = group.x * 64u + lane;
    for (var to = 1u; to <= path[0].x && to < pp.count; to++) {{
        let row = path[to / 4u][to % 4u];
        if (row != to) {{
            kept[to * {0}u + c] = kept[row * {0}u + c];
        }}
    }}
}}
",
        numbers / 4
    );
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        let path = b.u32s(1).to_vec();
        for to in 1..=path[0] as usize {
            let row = b.f32s(2)[path[to] as usize * numbers..][..numbers].to_vec();
            // Safety: this call alone writes.
            unsafe { b.f32s_mut(2, to * numbers..(to + 1) * numbers) }.copy_from_slice(&row);
        }
    });
    Kernel { name: format!("settle rows of {numbers}"), text, constants: vec![], access: vec![Uniform, Uniform, Write], twin }
}

/// a = rms(y) * norm of a product's rows, or of rows that are whole (`parts` 1).
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `count` rows | uniform |
/// | 1 | y, [row][part][width] | read |
/// | 2 | norm, `width` numbers | read |
/// | 3 | a, [row][width] | write |
///
/// Dispatch [rows, 1, 1].
pub fn normed(width: usize, parts: Sums, eps: f32) -> Kernel {
    use Access::*;
    assert!(width % 512 == 0);
    let each = |line: &dyn Fn(usize) -> String| (0..width / 512).map(line).collect::<String>();
    let half = width / 2;
    let mut b = [POS, functions::wgsl(), SHARED, WHOLE_W].concat();
    b += &format!(
        "
@group(0) @binding(1) var<storage, read> y: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> norm: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> a: array<vec2<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let row = group.x;
    if (row >= pp.count) {{
        return;
    }}
    let from_here = row * {}u + lane;
    var s = vec2<f32>();
",
        parts.count() * half,
    );
    b += &each(&|m| format!("    let r{m} = {};\n", parts.text("add2_", |p| format!("y[from_here + {}u]", p * half + 256 * m))));
    b += &each(&|m| format!("    s = fma(r{m}, r{m}, s);\n"));
    b += &format!("    let f = vec2<f32>(rsqrt_(fma(whole_w(lane, 0u, s), {}, {})));\n", hex(1.0 / width as f32), hex(eps));
    b += &each(&|m| format!("    a[row * {half}u + lane + {0}u] = mul2_(mul2_(r{m}, f), norm[lane + {0}u]);\n", 256 * m));
    b += "}\n";
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        crate::cpu::run(b.pos().count as usize, &|t| {
            fast(|| {
                let r: Vec<f32> = (0..width).map(|c| whole(b.f32s(1), parts, width, t, c)).collect();
                // Safety: a row of its own for each task.
                let a = unsafe { b.f32s_mut(3, t * width..(t + 1) * width) };
                super::begin(&r, &b.f32s(2)[..width], eps, |c, v| a[c] = v);
            })
        })
    });
    Kernel { name: format!("normed {width} of {parts} parts"), text: b, constants: vec![], access: vec![Uniform, Read, Read, Write], twin }
}

/// The sizes of a convolution: numbers of a row, and those that share a weight made of the row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Conv {
    pub width: usize,
    pub group: usize,
    /// The parts of the product that made the weights.
    pub parts: Sums,
}

impl Conv {
    /// Numbers of a row of that product: [side][tap][width / group].
    pub fn made(&self) -> usize {
        4 * self.width / self.group
    }

    /// The weights w0 and w1 of number c of row t, side 0 before a part, 1 behind it.
    fn weights(&self, made: &[f32], base: &[f32], side: usize, t: usize, c: usize) -> [f32; 2] {
        let groups = self.width / self.group;
        std::array::from_fn(|tap| whole(made, self.parts, self.made(), t, (2 * side + tap) * groups + c / self.group) + base[(2 * side + tap) * self.width + c])
    }
}

/// The convolution before a part: y[t] = w0 x[t] + w1 x[t - 1], nothing before row 0.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `count` rows | uniform |
/// | 1 | x, [row][width] | read |
/// | 2 | the weights made, [row][part][2 sides][2 taps][width / group] | read |
/// | 3 | the file's, [2 sides][2 taps][width] | read |
/// | 4 | y, [row][width] | write |
///
/// Dispatch [width / 256, rows, 1].
pub fn before(conv: Conv) -> Kernel {
    use Access::*;
    let Conv { width, group, parts } = conv;
    assert!(width % 256 == 0 && group % 4 == 0 && width % group == 0);
    let (four, groups) = (width / 4, width / group);
    let mut b = [POS, functions::wgsl()].concat();
    let made = |tap: usize| parts.text("add_", |p| format!("made[of_row + {}u]", p * conv.made() + tap * groups));
    b += &format!(
        "
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> made: array<f32>;
@group(0) @binding(3) var<storage, read> base: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let row = group.y;
    if (row >= pp.count) {{
        return;
    }}
    let c = group.x * 64u + lane;
    let of_row = row * {}u + c / {}u;
    let w0 = add4_(vec4<f32>({}), base[c]);
    let w1 = add4_(vec4<f32>({}), base[{four}u + c]);
    let old = select(vec4<f32>(), x[(max(row, 1u) - 1u) * {four}u + c], row > 0u);
    y[row * {four}u + c] = fma(w0, x[row * {four}u + c], mul4_(w1, old));
}}
",
        parts.count() * conv.made(),
        group / 4,
        made(0),
        made(1),
    );
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        for t in 0..b.pos().count as usize {
            // Safety: this call alone writes.
            let y = unsafe { b.f32s_mut(4, t * width..(t + 1) * width) };
            let x = b.f32s(1);
            fast(|| {
                for (c, y) in y.iter_mut().enumerate() {
                    let [w0, w1] = conv.weights(b.f32s(2), b.f32s(3), 0, t, c);
                    *y = w0.mul_add(x[t * width + c], w1 * if t > 0 { x[(t - 1) * width + c] } else { 0.0 });
                }
            });
        }
    });
    Kernel { name: format!("before, {conv:?}"), text: b, constants: vec![], access: vec![Uniform, Read, Read, Read, Write], twin }
}

/// The end of a part and the beginning of the next: r = the convolution behind the part, of its product's rows, x += r, a = rms(x) * norm.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `count` rows | uniform |
/// | 1 | the product, [row][part][width] | read |
/// | 2 | the weights made (`before`) | read |
/// | 3 | the file's | read |
/// | 4 | norm, `width` numbers | read |
/// | 5 | x, [row][width] | write (read too) |
/// | 6 | a, [row][width] | write |
///
/// Dispatch [rows, 1, 1].
pub fn behind(conv: Conv, parts: Sums, eps: f32) -> Kernel {
    use Access::*;
    let (width, group) = (conv.width, conv.group);
    assert!(width % 512 == 0 && group % 2 == 0 && width % group == 0);
    let each = |line: &dyn Fn(usize) -> String| (0..width / 512).map(line).collect::<String>();
    let (half, groups) = (width / 2, width / group);
    let mut b = [POS, functions::wgsl(), SHARED, WHOLE_W].concat();
    b += &format!(
        "
@group(0) @binding(1) var<storage, read> y: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> made: array<f32>;
@group(0) @binding(3) var<storage, read> base: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> norm: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> x: array<vec2<f32>>;
@group(0) @binding(6) var<storage, read_write> a: array<vec2<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let row = group.x;
    if (row >= pp.count) {{
        return;
    }}
    let first = row == 0u;
    let from_here = row * {0}u + lane;
    let from_old = (max(row, 1u) - 1u) * {0}u + lane;
    let of_row = row * {1}u + {2}u;
    let at = row * {half}u + lane;
    var s = vec2<f32>();
",
        parts.count() * half,
        conv.parts.count() * conv.made(),
        2 * groups,
    );
    b += &each(&|m| {
        let (sum, made) = (
            |from: &str| parts.text("add2_", |p| format!("y[{from} + {}u]", p * half + 256 * m)),
            |tap: usize| conv.parts.text("add_", |p| format!("made[of_row + g{m} + {}u]", p * conv.made() + tap * groups)),
        );
        format!(
            "    let g{m} = (lane + {0}u) / {1}u;
    let now{m} = {2};
    let old{m} = select({3}, vec2<f32>(), first);
    let w{m} = add2_(vec2<f32>({4}), base[{5}u + lane]);
    let v{m} = add2_(vec2<f32>({6}), base[{7}u + lane]);
    let x{m} = add2_(x[at + {0}u], fma(w{m}, now{m}, mul2_(v{m}, old{m})));
",
            256 * m,
            group / 2,
            sum("from_here"),
            sum("from_old"),
            made(0),
            2 * half + 256 * m,
            made(1),
            3 * half + 256 * m,
        )
    });
    b += &each(&|m| format!("    s = fma(x{m}, x{m}, s);\n"));
    b += &format!("    let f = vec2<f32>(rsqrt_(fma(whole_w(lane, 0u, s), {}, {})));\n", hex(1.0 / width as f32), hex(eps));
    b += &each(&|m| format!("    x[at + {0}u] = x{m};\n    a[at + {0}u] = mul2_(mul2_(x{m}, f), norm[lane + {0}u]);\n", 256 * m));
    b += "}\n";
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        crate::cpu::run(b.pos().count as usize, &|t| {
            fast(|| {
                // Safety: a row of its own for each task.
                let (x, a) = unsafe { (b.f32s_mut(5, t * width..(t + 1) * width), b.f32s_mut(6, t * width..(t + 1) * width)) };
                for (c, x) in x.iter_mut().enumerate() {
                    let [w0, w1] = conv.weights(b.f32s(2), b.f32s(3), 1, t, c);
                    let old = if t > 0 { whole(b.f32s(1), parts, width, t - 1, c) } else { 0.0 };
                    *x += w0.mul_add(whole(b.f32s(1), parts, width, t, c), w1 * old);
                }
                let f = rsqrt(squares(x.iter().copied()).mul_add(1.0 / width as f32, eps));
                a.iter_mut().zip(x.iter()).zip(b.f32s(4)).for_each(|((a, x), n)| *a = x * f * n);
            })
        })
    });
    Kernel { name: format!("behind {parts} parts, {conv:?}"), text: b, constants: vec![], access: vec![Uniform, Read, Read, Read, Read, Write, Write], twin }
}

/// Tokens of a span, whose greatest number stands for it. A span is no run of tokens but every so many-th four of them: the likely tokens stand
/// close together at the vocabulary's beginning, and so they fall into spans of their own, and the greatest of the spans are the row's greatest.
const SPAN: usize = 1024;
/// The likeliest tokens of a guess's row that the draft model scores.
pub const LEAST: usize = 16;
/// The places of a row's list; its first two words say how many tokens were found and nothing.
pub const PLACES: usize = 255;

/// Spans of a vocabulary, and the words of a row's list.
pub const fn spans(vocab: usize) -> usize {
    vocab.div_ceil(SPAN)
}

pub const LIST: usize = 2 * (1 + PLACES);

/// Each span's greatest sum of the output matrix's product.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `count` rows | uniform |
/// | 1 | the product, [row][part][vocab] | read |
/// | 2 | [row][`spans`] | write |
///
/// Dispatch [spans, rows, 1].
pub fn tops(vocab: usize, parts: Sums) -> Kernel {
    use Access::*;
    assert!(vocab % 4 == 0);
    let (four, spans) = (vocab / 4, spans(vocab));
    let mut b = [POS, functions::wgsl()].concat();
    b += &format!(
        "
@group(0) @binding(1) var<storage, read> y: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> top: array<f32>;
var<workgroup> best: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    if (group.y >= pp.count) {{
        return;
    }}
    let c = group.x + lane * {spans}u;
    var m = -3.0e38;
    if (c < {four}u) {{
        let at = group.y * {}u + c;
        let v = {};
        m = max(max(v.x, v.y), max(v.z, v.w));
    }}
    best[lane] = m;
    workgroupBarrier();
    if (lane < 16u) {{
        var most = best[lane];
        for (var i = 1u; i < 16u; i++) {{
            most = max(most, best[lane + 16u * i]);
        }}
        best[lane] = most;
    }}
    workgroupBarrier();
    if (lane == 0u) {{
        var most = best[0];
        for (var i = 1u; i < 16u; i++) {{
            most = max(most, best[i]);
        }}
        top[group.y * {spans}u + group.x] = most;
    }}
}}
",
        parts.count() * four,
        parts.text("add4_", |p| format!("y[at + {}u]", p * four)),
    );
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        for t in 0..b.pos().count as usize {
            for s in 0..spans {
                let most = (s..vocab / 4).step_by(spans).flat_map(|four| 4 * four..4 * four + 4).map(|c| whole(b.f32s(1), parts, vocab, t, c)).fold(-3.0e38, f32::max);
                // Safety: this call alone writes.
                let to = unsafe { b.f32s_mut(2, t * spans + s..t * spans + s + 1) };
                to[0] = most;
            }
        }
    });
    Kernel { name: format!("tops {vocab} of {parts} parts"), text: b, constants: vec![], access: vec![Uniform, Read, Write], twin }
}

/// The likely tokens of each row: all whose sum is no less than the `least`-th greatest of the spans' greatest, less `spare`. So the row's `least`
/// greatest are among them, in the order in which the card came to them.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `count` rows | uniform |
/// | 1 | the product, [row][part][vocab] | read |
/// | 2 | what `tops` left | read |
/// | 3 | [row][`LIST`]: how many, nothing, then token and sum for each | write |
///
/// Dispatch [spans, rows, 1], the rows' first words 0 before it (`clear`).
pub fn likely(vocab: usize, parts: Sums, least: usize, spare: f32) -> Kernel {
    use Access::*;
    let (four, spans) = (vocab / 4, spans(vocab));
    assert!((least..=256).contains(&spans), "{vocab} tokens are {spans} spans");
    let mut b = [POS, functions::wgsl()].concat();
    b += &format!(
        "
@group(0) @binding(1) var<storage, read> y: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> top: array<f32>;
@group(0) @binding(3) var<storage, read_write> list: array<atomic<u32>>;
var<workgroup> least: f32;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    if (group.y >= pp.count) {{
        return;
    }}
    let tops = group.y * {spans}u;
    // The one that stands {least}th among the row's spans; of two that are equal the first stands before.
    if (lane < {spans}u) {{
        let own = top[tops + lane];
        var before = 0u;
        for (var i = 0u; i < {spans}u; i++) {{
            let other = top[tops + i];
            before += select(0u, 1u, other > own || other == own && i < lane);
        }}
        if (before == {}u) {{
            least = add_(own, {});
        }}
    }}
    workgroupBarrier();
    let c = group.x + lane * {spans}u;
    if (c < {four}u && top[tops + group.x] >= least) {{
        let at = group.y * {}u + c;
        let v = {};
        for (var i = 0u; i < 4u; i++) {{
            let one = select(select(v.x, v.y, i == 1u), select(v.z, v.w, i == 3u), i > 1u);
            if (one >= least) {{
                let place = atomicAdd(&list[group.y * {LIST}u], 1u);
                if (place < {PLACES}u) {{
                    atomicStore(&list[group.y * {LIST}u + 2u + 2u * place], 4u * c + i);
                    atomicStore(&list[group.y * {LIST}u + 3u + 2u * place], bitcast<u32>(one));
                }}
            }}
        }}
    }}
}}
",
        least - 1,
        hex(-spare),
        parts.count() * four,
        parts.text("add4_", |p| format!("y[at + {}u]", p * four)),
    );
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        for t in 0..b.pos().count as usize {
            let mut tops = b.f32s(2)[t * spans..(t + 1) * spans].to_vec();
            tops.sort_by(|a, b| b.total_cmp(a));
            // Safety: this call alone writes.
            let list = unsafe { b.u32s_mut(3, t * LIST..(t + 1) * LIST) };
            for c in 0..vocab {
                let one = whole(b.f32s(1), parts, vocab, t, c);
                if one >= tops[least - 1] + -spare {
                    let place = list[0] as usize;
                    list[0] += 1;
                    if place < PLACES {
                        (list[2 + 2 * place], list[3 + 2 * place]) = (c as u32, one.to_bits());
                    }
                }
            }
        }
    });
    Kernel { name: format!("likely {vocab} of {parts} parts, {least} less {spare}"), text: b, constants: vec![], access: vec![Uniform, Read, Read, Write], twin }
}

/// The first words of the rows' lists set to 0.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | the lists | write |
///
/// Dispatch [rows, 1, 1].
pub fn clear() -> Kernel {
    let text = format!("{POS}\n@group(0) @binding(1) var<storage, read_write> list: array<u32>;\n\n@compute @workgroup_size(1)\nfn main(@builtin(workgroup_id) group: vec3<u32>) {{\n    list[group.x * {LIST}u] = 0u;\n}}\n");
    let twin = Arc::new(move |b: &Bound, groups: [u32; 3]| {
        for t in 0..groups[0] as usize {
            // Safety: this call alone writes.
            let first = unsafe { b.u32s_mut(1, t * LIST..t * LIST + 1) };
            first[0] = 0;
        }
    });
    Kernel { name: "clear".into(), text, constants: vec![], access: vec![Access::Uniform, Access::Write], twin }
}

/// A row's list as the processor takes it, the greatest first, of two that are equal the first token first; whether it is all that was found.
pub fn listed(list: &[u32]) -> (Vec<(u32, f32)>, bool) {
    let count = (list[0] as usize).min(PLACES);
    let mut all: Vec<(u32, f32)> = list[2..2 + 2 * count].chunks_exact(2).map(|p| (p[0], f32::from_bits(p[1]))).collect();
    all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    (all, list[0] as usize <= PLACES)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::Gpu;
    use crate::nemo_kernels::Pos;
    use crate::nemo_kernels::testing::{Room, floats, numbers, same_on_the_card, text_is_sound};

    fn of(seed: u64, count: usize, size: f32) -> Vec<u32> {
        floats(&numbers(seed, count, size))
    }

    #[test]
    fn the_card_gives_the_twins_bits() {
        let (width, rows) = (1024, 5);
        let at = Pos { count: rows as u32, ..Default::default() };
        let check = |kernel: Kernel, rest: Vec<Vec<u32>>, groups: [u32; 3]| {
            text_is_sound(&kernel);
            same_on_the_card(&kernel, &Room::new(at, rest), groups);
        };
        let conv = Conv { width, group: 16, parts: Sums { parts: 4, quarters: 4 } };
        let made = || of(4, rows * conv.parts.count() * conv.made(), 0.2);
        check(keep(width, 1, 3), vec![of(1, rows * width, 1.0), vec![0; 3 * rows * width]], [width as u32 / 256, rows as u32, 1]);
        check(settle(width), vec![[3, 1, 3, 4].into_iter().chain([0; 12]).collect(), of(1, rows * width, 1.0)], [width as u32 / 256, 1, 1]);
        check(normed(width, Sums { parts: 3, quarters: 1 }, 1e-5), vec![of(1, 3 * rows * width, 1.0), of(2, width, 1.0), vec![0; rows * width]], [rows as u32, 1, 1]);
        check(before(conv), vec![of(1, rows * width, 1.0), made(), of(3, 4 * width, 0.5), vec![0; rows * width]], [width as u32 / 256, rows as u32, 1]);
        check(behind(conv, Sums { parts: 2, quarters: 1 }, 1e-5), vec![of(1, 2 * rows * width, 1.0), made(), of(3, 4 * width, 0.5), of(5, width, 1.0), of(6, rows * width, 1.0), vec![0; rows * width]], [rows as u32, 1, 1]);
    }

    /// The convolution is that of the source: weights of the file and of the row, the row before it, nothing before the first.
    #[test]
    fn a_convolution() {
        let conv = Conv { width: 512, group: 16, parts: Sums::WHOLE };
        let (x, made, base) = (numbers(1, 2 * 512, 1.0), numbers(2, 2 * conv.made(), 1.0), numbers(3, 4 * 512, 1.0));
        let mut room = Room::new(Pos { count: 2, ..Default::default() }, [floats(&x), floats(&made), floats(&base), vec![0; 2 * 512]]);
        room.twin(&before(conv), [2, 2, 1]);
        let y = room.f32s(4);
        for c in [0, 17, 511] {
            let w = |t: usize, tap: usize| made[t * 128 + tap * 32 + c / 16] + base[tap * 512 + c];
            assert!((y[c] - w(0, 0) * x[c]).abs() < 1e-6);
            assert!((y[512 + c] - w(1, 0) * x[512 + c] - w(1, 1) * x[c]).abs() < 1e-6);
        }
    }

    #[test]
    fn the_likeliest_tokens() {
        let (vocab, parts, rows) = (20_000, Sums { parts: 4, quarters: 1 }, 3);
        let y = numbers(9, rows * parts.count() * vocab, 5.0);
        let spans = spans(vocab);
        let at = Pos { count: rows as u32, ..Default::default() };
        let mut room = Room::new(at, [floats(&y), vec![0; rows * spans]]);
        let kernel = tops(vocab, parts);
        text_is_sound(&kernel);
        same_on_the_card(&kernel, &room, [spans as u32, rows as u32, 1]);
        room.twin(&kernel, [spans as u32, rows as u32, 1]);
        let kernel = likely(vocab, parts, LEAST, 0.5);
        text_is_sound(&kernel);
        let first = Room::new(at, [floats(&y), room.0[2].clone(), vec![0; rows * LIST]]);
        let (mut twin, mut card) = (first.clone(), first);
        twin.twin(&kernel, [spans as u32, rows as u32, 1]);
        for t in 0..rows {
            let mut all: Vec<(u32, f32)> = (0..vocab).map(|c| (c as u32, whole(&y, parts, vocab, t, c))).collect();
            all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let (some, whole) = listed(&twin.0[3][t * LIST..(t + 1) * LIST]);
            assert!(whole && some.len() >= LEAST && some == all[..some.len()], "{} found", some.len());
        }
        if let Some(gpu) = Gpu::of_a_test() {
            card.card(&gpu, &kernel, [spans as u32, rows as u32, 1]);
            for t in 0..rows {
                let of = |room: &Room| listed(&room.0[3][t * LIST..(t + 1) * LIST]);
                assert_eq!(of(&card), of(&twin));
            }
        }
        text_is_sound(&clear());
    }
}
