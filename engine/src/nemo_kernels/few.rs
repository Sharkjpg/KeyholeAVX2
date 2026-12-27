//! Of a position's logits those that a pick can weigh: the greatest, and what lies within `REACH` of it. A row of the real model's vocabulary
//! is 1 MB, and the processor took some 50 us to go through it for each token while the card had nothing to do. These kernels leave a
//! few of its numbers in RAM, four on average where the settings are the model's own.
//!
//! The vocabulary is cut into spans of `SPAN` tokens, a workgroup each: `tops` finds each span's greatest logit; `few` finds the row's by
//! those, and writes each span's tokens that are near enough, in an order that follows from their places alone. Where a span has more of them
//! than `PLACES`, or the row's greatest is no finite number, the reader takes the whole row instead (`read`).

use super::{Access, Bound, Kernel, POS, fast};
use crate::functions::{hex, wgsl};
use std::sync::Arc;

/// How far below a row's greatest logit those lie, at most, that go to the processor. Settings that weigh what is further down have every row
/// whole (`Sampler::reach`): a min-p under 0.0026, or none at a temperature over 0.23.
pub const REACH: f32 = 6.0;
/// Tokens of a workgroup, 16 for each of its threads: whole vec4s by turns, so that the threads' reads lie side by side.
const SPAN: usize = 4096;
const THREADS: usize = 256;
/// Tokens of a span that there is room for, and the words of its room: how many were found, a word that nothing reads, and two for each.
const PLACES: usize = 127;
const ROOM: usize = 2 * (1 + PLACES);

/// Words of a row of what `tops` writes, and (`words`) of what `few` does.
pub const fn spans(vocab: usize) -> usize {
    vocab.div_ceil(SPAN)
}

pub const fn words(vocab: usize) -> usize {
    spans(vocab) * ROOM
}

/// A logit as a number that sorts as `f32::total_cmp` sorts them, and back.
fn order(v: f32) -> u32 {
    let u = v.to_bits();
    if u >> 31 == 1 { !u } else { u | 1 << 31 }
}

fn unorder(k: u32) -> f32 {
    f32::from_bits(if k >> 31 == 1 { k & !(1 << 31) } else { !k })
}

const ORDER: &str = "
fn order(v: f32) -> u32 {
    let u = bitcast<u32>(v);
    return select(u | 0x80000000u, ~u, u >> 31u == 1u);
}

fn unorder(k: u32) -> f32 {
    return bitcast<f32>(select(~k, k & 0x7fffffffu, k >> 31u == 1u));
}
";

fn text(vocab: usize, body: &str) -> String {
    assert!(vocab % 4 == 0 && vocab > 0, "whole vec4s");
    let sizes = [("VOCAB", vocab), ("SPANS", spans(vocab)), ("THREADS", THREADS), ("PLACES", PLACES), ("ROOM", ROOM)];
    let sizes: String = sizes.iter().map(|(name, v)| format!("const {name} = {v}u;\n")).collect();
    [POS, wgsl(), "\n", &sizes, &format!("const REACH = {};\n", hex(REACH)), ORDER, body].concat()
}

/// Each span's greatest logit, as `order` has it.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | logits, [row][vocab] | read |
/// | 2 | [row][`spans`] | write |
///
/// Dispatch `groups`.
pub fn tops(vocab: usize) -> Kernel {
    use Access::*;
    let twin = move |b: &Bound, groups: [u32; 3]| {
        let (row, span) = (groups[1] as usize, groups[0] as usize);
        assert_eq!(groups, self::groups(vocab, row));
        crate::cpu::run(row * span, &|at| {
            let logits = &b.f32s(1)[at / span * vocab..][..vocab];
            let logits = &logits[at % span * SPAN..vocab.min((at % span + 1) * SPAN)];
            // Safety: this word is this task's alone.
            let top = unsafe { b.u32s_mut(2, at..at + 1) };
            top[0] = fast(|| logits.iter().fold(0, |most, &v| most.max(order(v))));
        });
    };
    Kernel { name: format!("tops of {vocab}"), text: text(vocab, TOPS), constants: vec![], access: vec![Uniform, Read, Write], twin: Arc::new(twin) }
}

const TOPS: &str = "
@group(0) @binding(1) var<storage, read> logits: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> tops: array<u32>;
var<workgroup> top: atomic<u32>;

@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) {
        atomicStore(&top, 0u);
    }
    workgroupBarrier();
    var most = 0u;
    for (var i = lane; i < 4u * THREADS; i += THREADS) {
        let at = group.x * 4u * THREADS + i;
        if (at < VOCAB / 4u) {
            let v = logits[group.y * (VOCAB / 4u) + at];
            most = max(most, max(max(order(v.x), order(v.y)), max(order(v.z), order(v.w))));
        }
    }
    atomicMax(&top, most);
    workgroupBarrier();
    if (lane == 0u) {
        tops[group.y * SPANS + group.x] = atomicLoad(&top);
    }
}
";

/// Each span's tokens whose logit is within `REACH` of the row's greatest, with those logits.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | logits, [row][vocab] | read |
/// | 2 | what `tops` left | read |
/// | 3 | [row][`spans`][`ROOM`]: how many, nothing, then (token, logit) for each, `PLACES` at most | write |
///
/// Dispatch `groups`.
pub fn few(vocab: usize) -> Kernel {
    use Access::*;
    let twin = move |b: &Bound, groups: [u32; 3]| {
        let (rows, spans) = (groups[1] as usize, groups[0] as usize);
        assert_eq!(groups, self::groups(vocab, rows));
        crate::cpu::run(rows * spans, &|at| {
            let (row, span) = (at / spans, at % spans);
            let logits = &b.f32s(1)[row * vocab..][..vocab];
            let least = unorder(b.u32s(2)[row * spans..][..spans].iter().copied().fold(0, u32::max)) + -REACH;
            // The words written are this task's alone; those behind the last token found stay as they were.
            let mut found = 0;
            let write = |word: usize, v: u32| unsafe { b.u32s_mut(3, at * ROOM + word..at * ROOM + word + 1) }[0] = v;
            for lane in 0..THREADS {
                for token in (0..4).flat_map(|i| (0..4).map(move |e| span * SPAN + 4 * (i * THREADS + lane) + e)).filter(|&t| t < vocab && logits[t] >= least) {
                    if found < PLACES {
                        write(2 + 2 * found, token as u32);
                        write(3 + 2 * found, logits[token].to_bits());
                    }
                    found += 1;
                }
            }
            write(0, found as u32);
        });
    };
    let some: String = (0..4)
        .map(|i| format!("    let at{i} = first + {i}u * THREADS;\n    var v{i} = vec4<f32>();\n    if (at{i} < VOCAB / 4u) {{\n        v{i} = logits[row * (VOCAB / 4u) + at{i}];\n        let b{i} = select(vec4<u32>(), vec4<u32>(1u, 2u, 4u, 8u), v{i} >= vec4<f32>(least));\n        near |= (b{i}.x | b{i}.y | b{i}.z | b{i}.w) << {}u;\n    }}\n", 4 * i))
        .collect();
    let writes: String = (0..16)
        .map(|i| format!("    if ((near >> {i}u & 1u) == 1u) {{\n        if (place < PLACES) {{\n            out[room + 2u + 2u * place] = 4u * at{} + {}u;\n            out[room + 3u + 2u * place] = bitcast<u32>(v{}.{});\n        }}\n        place++;\n    }}\n", i / 4, i % 4, i / 4, ["x", "y", "z", "w"][i % 4]))
        .collect();
    let body = FEW.replace("SOME\n", &some).replace("WRITES\n", &writes);
    Kernel { name: format!("few of {vocab}"), text: text(vocab, &body), constants: vec![], access: vec![Uniform, Read, Read, Write], twin: Arc::new(twin) }
}

/// A thread looks at 16 tokens, and few have one that is near enough: those count what the threads before them found.
const FEW: &str = "
@group(0) @binding(1) var<storage, read> logits: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> tops: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<u32>;
var<workgroup> found: array<u32, THREADS>;
var<workgroup> all: atomic<u32>;

@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) {
        atomicStore(&all, 0u);
    }
    workgroupBarrier();
    let row = group.y;
    var top = 0u;
    for (var s = 0u; s < SPANS; s++) {
        top = max(top, tops[row * SPANS + s]);
    }
    let least = add_(unorder(top), -REACH);
    let first = group.x * 4u * THREADS + lane;
    var near = 0u;
SOME
    let own = countOneBits(near);
    found[lane] = own;
    if (own > 0u) {
        atomicAdd(&all, own);
    }
    workgroupBarrier();
    let room = (row * SPANS + group.x) * ROOM;
    if (lane == 0u) {
        out[room] = atomicLoad(&all);
    }
    if (own == 0u) {
        return;
    }
    var place = 0u;
    for (var l = 0u; l < lane; l++) {
        place += found[l];
    }
WRITES
}
";

/// (spans, rows, 1), for both.
pub fn groups(vocab: usize, rows: usize) -> [u32; 3] {
    [spans(vocab) as u32, rows as u32, 1]
}

/// A row of what `few` left, as (token, logit). None: a span has more than there is room for, or the row's greatest is no finite number;
/// then whoever picks has to look through the row itself.
pub fn read(row: &[u32]) -> Option<Vec<(u32, f32)>> {
    let mut all = vec![];
    for span in row.chunks_exact(ROOM) {
        let found = span[0] as usize;
        if found > PLACES {
            return None;
        }
        all.extend(span[2..][..2 * found].chunks_exact(2).map(|pair| (pair[0], f32::from_bits(pair[1]))));
    }
    (!all.is_empty() && all.iter().all(|pair| pair.1.is_finite())).then_some(all)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo_kernels::Pos;
    use crate::nemo_kernels::testing::{Room, floats, numbers, same_on_the_card, text_is_sound};

    /// Both kernels on some rows, by the twins, with which the card then has to agree: what the reader makes of each row, by token.
    fn found(rows: &[Vec<f32>]) -> Vec<Option<Vec<(u32, u32)>>> {
        let (vocab, count) = (rows[0].len(), rows.len());
        let (pos, by) = (Pos { count: count as u32, ..Pos::default() }, groups(vocab, count));
        let mut first = Room::new(pos, [floats(&rows.concat()), vec![7; count * spans(vocab)]]);
        same_on_the_card(&tops(vocab), &first, by);
        first.twin(&tops(vocab), by);
        let mut second = Room::new(pos, [first.0[1].clone(), first.0[2].clone(), vec![7; count * words(vocab)]]);
        same_on_the_card(&few(vocab), &second, by);
        second.twin(&few(vocab), by);
        let mut all: Vec<Option<Vec<(u32, f32)>>> = second.0[3].chunks(words(vocab)).map(read).collect();
        all.iter_mut().flatten().for_each(|few| few.sort_by_key(|f| f.0));
        all.into_iter().map(|few| few.map(|few| bits(few.into_iter()))).collect()
    }

    fn bits(of: impl Iterator<Item = (u32, f32)>) -> Vec<(u32, u32)> {
        of.map(|(token, v)| (token, v.to_bits())).collect()
    }

    /// What is found is what a look through the whole row finds: the greatest, wherever it stands and however many are equal to it, those just near
    /// enough and none just too far; in vocabularies that end inside a span or a vec4's turn too.
    #[test]
    fn those_that_are_near() {
        for vocab in [32, 1024, 4096, 4128, 10_016, 40_960] {
            text_is_sound(&tops(vocab));
            text_is_sound(&few(vocab));
            let rows: Vec<Vec<f32>> = [40.0f32, -3.5, 1e-3, 900.0]
                .into_iter()
                .enumerate()
                .map(|(r, top)| {
                    let mut row = numbers(31 + r as u64, vocab, 4.0);
                    row.iter_mut().for_each(|v| *v += top - 30.0);
                    let (last, at) = (top + -REACH, |i: usize| (i * 7919 + r * 631) % vocab);
                    let further = f32::from_bits(if last < 0.0 { last.to_bits() + 1 } else { last.to_bits() - 1 });
                    (row[at(1)], row[at(2)], row[at(3)]) = (top, last, further);
                    (4..4 + r).for_each(|i| row[at(i)] = top);
                    row
                })
                .collect();
            for (row, few) in rows.iter().zip(found(&rows)) {
                let top = row.iter().copied().fold(f32::MIN, f32::max);
                let want = bits((0..).zip(row.iter().copied()).filter(|&(_, v)| v >= top + -REACH));
                assert!(want.len() > 1 && few == Some(want.clone()), "{few:?} for {want:?} of {vocab}");
            }
        }
    }

    /// Rows for whoever looks through them whole: one with a NaN, one whose greatest is infinite, one with a span of too many alike. Beside them
    /// others are read as ever: one with as many as there is room for, one of zeros of either sign, one with a NaN that sorts below everything.
    #[test]
    fn rows_that_are_read_whole() {
        let vocab = 8192;
        let mut rows = vec![vec![-9.0f32; vocab]; 6];
        rows[0][5000] = f32::NAN;
        rows[1][77] = f32::INFINITY;
        rows[2][..PLACES + 1].fill(2.0);
        rows[3][4096 - PLACES..4096].fill(2.0);
        (rows[4][8191], rows[4][0]) = (0.0, -0.0);
        (rows[5][3], rows[5][4]) = (-f32::NAN, 1.5);
        let found = found(&rows);
        assert_eq!(found[..3], [None, None, None]);
        assert_eq!(found[3].as_ref().map(Vec::len), Some(PLACES));
        assert_eq!(found[4..], [Some(vec![(0, 1 << 31), (8191, 0)]), Some(vec![(4, 1.5f32.to_bits())])]);
    }

    #[test]
    fn the_order_is_total_cmps() {
        let some = [-f32::NAN, f32::NEG_INFINITY, f32::MIN, -1.0, -1e-45, -0.0, 0.0, 1e-45, 1.0, f32::MAX, f32::INFINITY, f32::NAN];
        assert!(some.windows(2).all(|w| order(w[0]) < order(w[1])) && some.iter().all(|&v| unorder(order(v)).to_bits() == v.to_bits()));
    }
}
