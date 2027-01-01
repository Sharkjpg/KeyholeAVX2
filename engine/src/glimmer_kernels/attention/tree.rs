//! The attention of a written run on AMD's matrix units: `super::units`' for the few rows of a tree of guesses, in 16-bit floats as there.
//!
//! **Many stretches at once.** A long run has groups of threads enough to fill the card, and each goes over all positions. A written run has too few for that:
//! here a group goes over a stretch of the positions alone (`STRETCHES`), and leaves its sums with the greatest score they are relative to; `gather` adds the
//! stretches up, one after another. They lie where they lie whatever the run.
//!
//! **A row's bits are its own.** The units add up 16 products at a time, and one of them that is nothing, of a position that a row does not see, can still change
//! the last bit of the sum by what else is in it. So they take of each row whole tiles of 16 positions, which it sees all of and which hold the text: those up to
//! the 17th to 32nd position before its end. Both ends of what it sees, at the most 47 positions, `gather` adds up in 32 bits, one after another, those of the
//! run itself by the row's own line. A row then has the bits that it has alone, whatever stands beside it.

use super::units::QUERIES;
use super::{BLOCK, Bound, HEAD, Own, Sight, TILE, key_word, pair, value_word};
use crate::functions;
use crate::glimmer_kernels::{paired, paired_place};
use crate::mma::{Spv, lay, op};
use crate::nemo_kernels::products::tile_row;
use crate::nemo_kernels::{Access, Kernel, POS, fast};
use std::sync::Arc;

/// What the kernel's text begins with: its words are made from it (`from_marker`).
pub const MARKER: &str = "mma lines ";

/// The subgroups of a group, and its rows. (With four rows, which share what a group loads, a card has too few groups to fill it evenly.)
const TEAMS: u32 = 4;
const ROWS: usize = 2;
const HIGH: f32 = 14.0;
const SLACK: f32 = 1.9;

/// From which position on the stretches have how many positions: long ones where many come before, for each leaves its sums, and none so long that the card waits
/// for the last few. One begins at every multiple of 8,192, the pieces in which a long context's older positions lie in RAM.
const STRETCHES: [(usize, usize); 6] = [(0, 256), (2048, 512), (8192, 1024), (16384, 2048), (32768, 4096), (131072, 8192)];
/// Those of a block with a window.
const SHORT: usize = 256;

/// The positions of a tile, and those before a row's own tile that `gather` takes with it: more than a tree of guesses has rows, for of these alone it knows the
/// row's line. (The rows of a longer run stand one behind another.)
const SOME: usize = 16;

/// Whether there is a kernel for it.
pub fn takes(sight: &Sight) -> bool {
    sight.per() == QUERIES && sight.own == Own::Line && sight.window.is_none_or(|w| w >= 4 * SOME)
}

/// The tiles that a row at position `own` leaves to the units, from the first on to the one behind the last.
fn whole_tiles(sight: &Sight, own: usize) -> (usize, usize) {
    (sight.window.map_or(0, |w| (own + 1).saturating_sub(w).div_ceil(SOME)), (own / SOME).saturating_sub(1))
}

/// The stretches that begin before position `p` in a block that sees all positions.
pub fn before(p: usize) -> usize {
    let next = |i: usize| STRETCHES.get(i + 1).map_or(usize::MAX, |s| s.0);
    STRETCHES.iter().enumerate().map(|(i, &(from, long))| (p.min(next(i)).saturating_sub(from)).div_ceil(long)).sum()
}

/// The stretches that a run looks at, whose rows see `deep` positions; with a window those that lie in it, wherever it begins.
pub fn stretches(sight: &Sight, deep: usize) -> usize {
    match sight.window {
        Some(w) => (w + super::ROWS).div_ceil(SHORT) + 1,
        None => before(deep),
    }
}

/// The words of the kernel, given what stands behind MARKER in its text.
pub fn from_marker(rest: &str) -> Option<Vec<u32>> {
    let n: Vec<usize> = rest.split(' ').map(|n| n.parse().ok()).collect::<Option<_>>()?;
    let &[kv, window, room, stride] = &n[..] else { return None };
    let sight = Sight { heads: kv * QUERIES, kv, window: (window > 0).then_some(window), own: Own::Line, room, span: room };
    Some(walk(&sight, stride as u32))
}

/// Where stretch `gz` of a dispatch begins and ends, and its number among all: with a window from the first that the run's first row sees, else from the
/// one at `Piece::first` on.
fn stretch(s: &mut Spv, sight: &Sight, base: u32, gz: u32, piece: u32) -> (u32, u32, u32) {
    let u = s.u32t();
    if let Some(w) = sight.window {
        let before = s.cu(w as u32 - 1);
        let from = s.umax(base, before);
        let from = s.op(op::I_SUB, u, &[from, before]);
        let size = s.cu(SHORT as u32);
        let first = s.udiv(from, size);
        let at = s.iadd(first, gz);
        let from = s.imul(at, size);
        return (from, s.iadd(from, size), gz);
    }
    // The number of the stretch at `Piece::first`, and this one's.
    let first = s.field(piece, 0);
    let mut skipped = s.cu(0);
    for (i, &(from, long)) in STRETCHES.iter().enumerate() {
        let most = STRETCHES.get(i + 1).map_or(u32::MAX, |s| s.0 as u32);
        let (from, long, most) = (s.cu(from as u32), s.cu(long as u32), s.cu(most));
        let end = s.umin(first, most);
        let end = s.umax(end, from);
        let some = s.op(op::I_SUB, u, &[end, from]);
        let some = s.udiv(some, long);
        skipped = s.iadd(skipped, some);
    }
    let number = s.iadd(skipped, gz);
    let (mut from, mut size) = (s.cu(0), s.cu(0));
    for &(begins, long) in &STRETCHES {
        let (earlier, begins, long) = (s.cu(before(begins) as u32), s.cu(begins as u32), s.cu(long as u32));
        let there = s.ult(number, earlier);
        let n = s.op(op::I_SUB, u, &[number, earlier]);
        let at = s.imul(n, long);
        let at = s.iadd(at, begins);
        from = s.select(u, there, from, at);
        size = s.select(u, there, size, long);
    }
    (from, s.iadd(from, size), number)
}

/// The same for the kernel's twin.
fn stretch_of(sight: &Sight, base: usize, gz: usize, first: usize) -> (usize, usize, usize) {
    if let Some(w) = sight.window {
        let from = (base.saturating_sub(w - 1) / SHORT + gz) * SHORT;
        return (from, from + SHORT, gz);
    }
    let number = before(first) + gz;
    let &(begins, long) = STRETCHES.iter().rfind(|s| before(s.0) <= number).unwrap();
    let from = begins + (number - before(begins)) * long;
    (from, from + long, number)
}

/// The scores of a run's rows with the positions of so many stretches, but for both ends of what a row sees (`whole_tiles`), and the sums of the values by their
/// exponentials: of each stretch, row and head the 128 sums, the score as a power of two that they are relative to, and the sum of the exponentials.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0, 1 | `Pos`, `Piece` | uniform |
/// | 2 | the queries as 16-bit floats (`super::heads`) | read |
/// | 3, 4 | the block's keys, and its values | read |
/// | 5 | the totals, [stretch][`stride` rows][heads][130] | write |
/// | 6 | `super::lines` | uniform |
///
/// Dispatch `groups`.
pub fn attend(sight: &Sight, stride: usize) -> Kernel {
    use Access::*;
    assert!(takes(sight) && sight.room.is_multiple_of(BLOCK), "{sight:?} on the units");
    let Sight { heads, kv, window, room, .. } = *sight;
    let sight = *sight;
    let twin = Arc::new(move |b: &Bound, groups: [u32; 3]| {
        // The formula, in 64 bits: near what the card makes, not its bits.
        let (at, first) = (b.pos(), b.u32s(1)[0] as usize);
        let base = at.pos as usize;
        crate::cpu::run(at.count as usize, &|row| {
            fast(|| {
                let (tile, behind) = whole_tiles(&sight, base + b.u32s(6)[row].count_ones() as usize - 1);
                for gz in 0..groups[2] as usize {
                    let (from, end, number) = stretch_of(&sight, base, gz, first);
                    for h in 0..heads {
                        let q: Vec<f32> = (0..HEAD / 2).flat_map(|i| pair(b.u32s(2)[query_word(kv, row, h, i)])).collect();
                        let (mut sums, mut top) = (vec![0f64; HEAD + 2], f64::NEG_INFINITY);
                        for p in from.max(SOME * tile)..end.min(SOME * behind) {
                            let keys = (0..HEAD / 2).flat_map(|i| pair(b.u32s(3)[key_word(&sight, h / QUERIES, p % room, i)]));
                            let x = keys.zip(&q).map(|(k, q)| k as f64 * *q as f64).sum::<f64>() * std::f64::consts::LOG2_E / (HEAD as f64).sqrt();
                            if x > top {
                                let by = (top - x).exp2();
                                sums.iter_mut().for_each(|s| *s *= by);
                                top = x;
                            }
                            let e = (x - top + HIGH as f64).exp2();
                            for i in 0..HEAD / 2 {
                                let v = pair(b.u32s(4)[value_word(&sight, h / QUERIES, p % room, i)]);
                                (0..2).for_each(|c| sums[2 * i + c] += e * v[c] as f64);
                            }
                            sums[HEAD + 1] += e;
                        }
                        sums[HEAD] = top.max(-1e20);
                        let held = ((number * stride + row) * heads + h) * (HEAD + 2);
                        // Safety: numbers of this row alone.
                        unsafe { b.f32s_mut(5, held..held + HEAD + 2) }.iter_mut().zip(&sums).for_each(|(to, v)| *to = *v as f32);
                    }
                }
            })
        });
    });
    let name = if window.is_some() { "attend in a window" } else { "attend" };
    Kernel { name: format!("{name}, a tree on the units, {sight:?} by {stride}"), text: format!("{MARKER}{kv} {} {room} {stride}", window.unwrap_or(0)), constants: vec![], access: vec![Uniform, Uniform, Read, Read, Read, Write, Uniform], twin }
}

/// The dispatch for a run of so many rows and stretches.
pub fn groups(sight: &Sight, rows: usize, stretches: usize) -> [u32; 3] {
    [rows.div_ceil(ROWS) as u32, sight.kv as u32, stretches as u32]
}

/// The stretches of each row and head added up, one after another, and behind them the positions at both ends of what the row sees, all relative to the greatest
/// score: the values' mean by the exponentials, times sigmoid(gate).
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | the totals (`attend`) | read |
/// | 2 | the gate, [row][heads][128] | read |
/// | 3 to 5 | the queries, the block's keys and its values, as `attend` has them | read |
/// | 6 | `super::lines` | uniform |
/// | 7 | the product's input, [row][heads][128], as `products::halve` leaves it | write |
///
/// Dispatch [heads, rows, 1].
pub fn gather(sight: &Sight, stretches: usize, stride: usize) -> Kernel {
    use Access::*;
    let Sight { heads, kv, window, room, .. } = *sight;
    // `EACH` at a time of what a thread goes over, its loads in front: one after another it would wait for each.
    let turns = |count: usize, ask: &dyn Fn(usize) -> String, take: &dyn Fn(usize) -> String| -> String {
        (0..count)
            .step_by(EACH)
            .map(|from| {
                let some = from..(from + EACH).min(count);
                format!("    {{\n{}{}    }}\n", some.clone().map(ask).collect::<String>(), some.map(take).collect::<String>())
            })
            .collect()
    };
    let four = |v: &str, of: &str| format!("vec4<f32>(unpack2x16float({v}.{}), unpack2x16float({v}.{}))", &of[..1], &of[1..]);
    let score = turns(
        16,
        &|i| format!("        let a{i} = queries[q + {}u];\n        let b{i} = keys[k + {}u];\n", i / 2 * 2 * QUERIES + i % 2, i * TILE),
        &|i| ["xy", "zw"].map(|of| format!("        sums = fma({}, {}, sums);\n", four(&format!("a{i}"), of), four(&format!("b{i}"), of))).concat(),
    );
    let (step, ends) = (stride * heads * 65, ends(sight));
    let added = turns(
        stretches,
        &|i| format!("        let v{i} = kept[at + {}u + lane];\n", i * step),
        &|i| format!("        let b{i} = of_stretches[{i}];\n        sums = fma(v{i}, vec2<f32>(b{i}.x), sums);\n        all += b{i}.y;\n"),
    );
    let of_ends = turns(
        ends,
        &|i| format!("        let v{i} = values[places[{i}] + 4u * lane];\n"),
        &|i| format!("        let b{i} = of_ends[{i}];\n        sums = fma(unpack2x16float(v{i}), vec2<f32>(b{i}), sums);\n        all += b{i};\n"),
    );
    // A thread has a position at the ends and a stretch in every 64.
    let own = |line: &dyn Fn(usize) -> String| (0..stretches.div_ceil(64)).map(line).collect::<String>();
    let asked = own(&|n| format!("    var s{n} = vec2<f32>(-1e20, 0.0);\n    if (lane + {0}u < {stretches}u) {{\n        s{n} = kept[at + (lane + {0}u) * {step}u + 64u];\n        most = max(most, s{n}.x);\n    }}\n", 64 * n));
    let told = own(&|n| format!("    if (lane + {0}u < {stretches}u) {{\n        let by = exp2(s{n}.x - top);\n        of_stretches[lane + {0}u] = vec2<f32>(by, by * s{n}.y);\n    }}\n", 64 * n));
    let text = [POS, functions::wgsl(), &paired(), &format!(
        "
@group(0) @binding(1) var<storage, read> kept: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> gate: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> queries: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> keys: array<vec4<u32>>;
@group(0) @binding(5) var<storage, read> values: array<u32>;
@group(0) @binding(6) var<uniform> lines: array<vec4<u32>, {uniforms}>;
@group(0) @binding(7) var<storage, read_write> mixed: array<u32>;

// Of each position at an end: where its values begin, and its score's exponential; of one that the row does not see the row's own place, and nothing. Of each
// stretch what its sums are multiplied by, and its part of the exponentials' sum.
var<workgroup> places: array<u32, {ends}>;
var<workgroup> of_ends: array<f32, {ends}>;
var<workgroup> of_stretches: array<vec2<f32>, {stretches}>;
var<workgroup> tops: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32, @builtin(subgroup_id) team: u32, @builtin(num_subgroups) teams: u32) {{
    let row = group.y;
    if (row >= pp.count) {{
        return;
    }}
    let head = group.x / {QUERIES}u;
    let line = lines[row / 4u][row % 4u];
    let own = pp.pos + countOneBits(line) - 1u;
    var x = -1e30;
    if (lane < {ends}u) {{
        // The tile before the row's own and that one; then the one in which its window begins.
        let begins = max(own / {SOME}u, 1u) * {SOME}u - {SOME}u;
        var p = begins + lane;
        var sees = p <= own;
{front}        p = select(own, p, sees);
        var place = p;
        if (p >= pp.pos) {{
            // The row of the run that stands there in this one's line.
            var left = line;
            for (var n = pp.pos; n < p; n++) {{
                left &= left - 1u;
            }}
            place = pp.pos + firstTrailingBit(left);
        }}
        place %= {room}u;
        let q = ((row * {kv}u + head) * 8u * {QUERIES}u + group.x % {QUERIES}u) * 2u;
        let k = (head * {tiles}u + place / {TILE}u) * {of_tile}u + place % {TILE}u;
        var sums = vec4<f32>();
{score}        places[lane] = (head * {quads}u + place / 4u) * 256u + place % 4u;
        x = select(x, ((sums.x + sums.y) + (sums.z + sums.w)) * {scale}, sees);
    }}
    let at = (row * {heads}u + group.x) * 65u;
    var most = x;
{asked}    tops[team] = subgroupMax(most);
    workgroupBarrier();
    var top = -1e20;
    for (var i = 0u; i < teams; i++) {{
        top = max(top, tops[i]);
    }}
    if (lane < {ends}u) {{
        of_ends[lane] = exp2(x - top + {HIGH:.1});
    }}
{told}    workgroupBarrier();
    var sums = vec2<f32>();
    var all = 0.0;
{added}{of_ends}    let c = group.x * 64u + lane;
    mixed[{to}] = paired(sums / ((exp(-gate[row * {pairs}u + c]) + 1.0) * all), lane);
}}
",
        uniforms = super::ROWS / 4,
        front = window.map_or(String::new(), |w| format!(
            "        if (lane >= {0}u) {{
            let first = max(own + 1u, {w}u) - {w}u;
            p = first / {SOME}u * {SOME}u + lane - {0}u;
            sees = p >= first && first % {SOME}u != 0u && p < begins;
        }}
", 2 * SOME)),
        tiles = room / TILE,
        of_tile = 16 * TILE,
        quads = room / 4,
        scale = std::f32::consts::LOG2_E / (HEAD as f32).sqrt(),
        pairs = heads * 64,
        to = paired_place(heads * HEAD, "c"),
    )].concat();
    let sight = *sight;
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        // The formula, in 64 bits: near what the card makes, not its bits.
        let (base, count) = (b.pos().pos as usize, b.pos().count as usize);
        let mut whole = vec![0f32; count * heads * HEAD];
        for (at, to) in whole.chunks_exact_mut(HEAD).enumerate() {
            let (row, h) = (at / heads, at % heads);
            let line = b.u32s(6)[row];
            let own = base + line.count_ones() as usize - 1;
            let (tile, behind) = whole_tiles(&sight, own);
            // The run's rows of the line, by their positions.
            let of_line: Vec<usize> = (0..32).filter(|r| line >> r & 1 == 1).collect();
            let kept = |i: usize| &b.f32s(1)[(i * stride * heads + at) * (HEAD + 2)..][..HEAD + 2];
            let q: Vec<f32> = (0..HEAD / 2).flat_map(|i| pair(b.u32s(3)[query_word(kv, row, h, i)])).collect();
            let first = window.map_or(0, |w| (own + 1).saturating_sub(w));
            let ends: Vec<(usize, f64)> = (first..=own)
                .filter(|p| !(SOME * tile..SOME * behind).contains(p))
                .map(|p| {
                    let place = if p < base { p } else { base + of_line[p - base] } % room;
                    let keys = (0..HEAD / 2).flat_map(|i| pair(b.u32s(4)[key_word(&sight, h / QUERIES, place, i)]));
                    (place, keys.zip(&q).map(|(k, q)| k as f64 * *q as f64).sum::<f64>() * std::f64::consts::LOG2_E / (HEAD as f64).sqrt())
                })
                .collect();
            let top = (0..stretches).map(|i| kept(i)[HEAD] as f64).chain(ends.iter().map(|e| e.1)).fold(f64::NEG_INFINITY, f64::max);
            let by: Vec<f64> = (0..stretches).map(|i| (kept(i)[HEAD] as f64 - top).exp2()).collect();
            let of_ends: Vec<f64> = ends.iter().map(|e| (e.1 - top + HIGH as f64).exp2()).collect();
            let all = by.iter().enumerate().map(|(i, by)| kept(i)[HEAD + 1] as f64 * by).sum::<f64>() + of_ends.iter().sum::<f64>();
            for (j, to) in to.iter_mut().enumerate() {
                let value = |place: usize| pair(b.u32s(5)[value_word(&sight, h / QUERIES, place, j / 2)])[j % 2] as f64;
                let sum = by.iter().enumerate().map(|(i, by)| kept(i)[j] as f64 * by).sum::<f64>() + ends.iter().zip(&of_ends).map(|(e, by)| value(e.0) * by).sum::<f64>();
                *to = (sum / all / (1.0 + (-b.f32s(2)[at * HEAD + j] as f64).exp())) as f32;
            }
        }
        for (row, x) in whole.chunks_exact(heads * HEAD).enumerate() {
            // Safety: this call alone writes.
            tile_row(x, row, false, |at, word| unsafe { b.u32s_mut(7, at..at + 1) }[0] = word);
        }
    });
    let name = format!("gather {stretches} stretches, {sight:?} by {stride}");
    Kernel { name, text, constants: vec![], access: vec![Uniform, Read, Read, Read, Read, Read, Uniform, Write], twin }
}

/// What `gather` asks for at once.
const EACH: usize = 8;

/// The positions at both ends of what a row sees that `gather` takes.
fn ends(sight: &Sight) -> usize {
    (2 + sight.window.is_some() as usize) * SOME
}

/// Where numbers 2 i and 2 i + 1 of a row's query lie.
fn query_word(kv: usize, row: usize, head: usize, i: usize) -> usize {
    (((row * kv + head / QUERIES) * 8 + i / 8) * QUERIES + head % QUERIES) * 8 + i % 8
}

/// The kernel's words: groups of four subgroups, each of which takes a quarter of a block's positions, then of a value's numbers.
///
/// In subgroups of 32 threads (`lay::Lay::Whole`) thread l has row l % 16 of a left factor, column l % 16 of a right one and the sums of rows 2 j + l / 16, and what it has of
/// the left one only its own half of the subgroup needs (`lay::halves_apart`): so only half of the threads load it. Where the card splits a matrix's numbers
/// (`lay::Lay::Split`) a subgroup has 64, and each four neighbours of such a row, of the column and of the sums: it loads the vec4 that has them.
fn walk(sight: &Sight, stride: u32) -> Vec<u32> {
    /// A block's steps by keys and by values, 16 numbers of the keys or 16 positions each: a thread loads four vec4 for one, so many steps ahead.
    const STEPS: u32 = 8;
    const AHEAD: u32 = 2;
    /// The vec4 of a row's queries, and of 16 numbers of them.
    const ROW: u32 = 256;
    const PART: u32 = 32;
    /// The vec2 of the exponentials of a row's queries for 16 positions.
    const TILES: u32 = 64;
    let (kv, room, window) = (sight.kv as u32, sight.room as u32, sight.window.map(|w| w as u32));
    let heads = sight.heads as u32;
    // The threads of a subgroup, those of it that have a query, and the sums that each has of a matrix.
    let split = lay::split();
    let (lanes, each) = if split { (64, 4) } else { (32, 8usize) };
    let of_query = lanes / 16;
    let mut s = Spv::new([lanes * TEAMS, 1, 1], &[op::FLOAT16, op::GROUP_NON_UNIFORM, op::GROUP_NON_UNIFORM_BALLOT, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, f, h, truth) = (s.u32t(), s.f32t(), s.f16t(), s.boolean());
    let [u2, u3, u4] = [2, 3, 4].map(|n| s.ty(op::TYPE_VECTOR, &[u, n]));
    let [f2, f4] = [2, 4].map(|n| s.ty(op::TYPE_VECTOR, &[f, n]));
    let [h2, h4] = [2, 4].map(|n| s.ty(op::TYPE_VECTOR, &[h, n]));
    let truth4 = s.ty(op::TYPE_VECTOR, &[truth, 4]);
    let (pp, piece) = (s.uniform4(0), s.uniform4(1));
    let [q, k, v] = [2, 3, 4].map(|binding| { let v = s.storage(binding, u4, 16); s.decorate(v, &[op::NON_WRITABLE]); v });
    let kept = s.storage(5, f2, 8);
    let lines = s.uniform_list(6, super::ROWS as u32 / 4);
    let group = s.builtin(u3, op::WORKGROUP_ID);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let wave = s.builtin(u, op::SUBGROUP_ID);
    let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
    // Workgroup memory: the queries, [row][16 numbers][query]; the exponentials, [row][16 positions][query]; and one word.
    let asked = s.shared(u4, ROWS as u32 * ROW);
    let es = s.shared(u2, ROWS as u32 * STEPS * TILES);
    let word = s.shared(u, 1);
    let (ma, mb, mc) = (s.mat(h, op::USE_A), s.mat(h, op::USE_B), s.mat(f, op::USE_ACC));
    let zero = s.cf(0.0);
    let zc = s.fill(mc, zero);
    let [c0, c1, c2, c4, c16] = [0, 1, 2, 4, 16].map(|v| s.cu(v));
    let [gx, head, gz] = [0, 1, 2].map(|n| s.op(op::COMPOSITE_EXTRACT, u, &[group, n]));
    let (base, count) = (s.field(pp, 0), s.field(pp, 1));
    let row0 = { let n = s.cu(ROWS as u32); s.imul(gx, n) };
    let live = s.ult(row0, count);
    // Of each row: its sums, [the even numbers of a value and the odd ones]; a block's scores, [16 positions], and these as powers of two; its
    // `top`, and the thread's part of the sum of the exponentials.
    let [held, scores] = [0; 2].map(|_| [0; ROWS].map(|_| [0; 2].map(|_| s.local(mc))));
    let xs = [0; ROWS].map(|_| (0..2 * each / 4).map(|_| s.local(f4)).collect::<Vec<_>>());
    let [tops, sums] = [0; 2].map(|_| [0; ROWS].map(|_| s.local(f)));
    let slots = [0; AHEAD as usize].map(|_| (0..if split { 2 } else { 4 }).map(|_| s.local(u4)).collect::<Vec<_>>());
    s.when(live, |s| {
        let one_of = |s: &mut Spv, v: u32| { let subgroup = s.cu(3); s.op(op::GROUP_NON_UNIFORM_BROADCAST_FIRST, u, &[subgroup, v]) };
        let quarter = one_of(s, wave);
        let (g, column) = (s.udiv(lane, c16), s.umod(lane, c16));
        // Whether the thread's row of a left factor is one whose sums its half makes; or the quarter of a tile whose numbers it has.
        let needed = if split { 0 } else { let odd = s.umod(column, c2); s.ieq(odd, g) };
        let fourth = if split { lay::row(s, g, 0).0 } else { 0 };
        // True, which the compiler cannot know: what stands behind such a question it leaves where it is.
        let open = { let c24 = s.cu(24); let nothing = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[count, c24]); s.ieq(nothing, c0) };
        let plus = |s: &mut Spv, a: u32, n: u32| { let n = s.cu(n); s.iadd(a, n) };
        let times = |s: &mut Spv, a: u32, n: u32| { let n = s.cu(n); s.imul(a, n) };
        let less = |s: &mut Spv, a: u32, b: u32| s.op(op::I_SUB, u, &[a, b]);
        let part = |s: &mut Spv, ty: u32, v: u32, n: usize| s.op(op::COMPOSITE_EXTRACT, ty, &[v, n as u32]);
        let get = |s: &mut Spv, class: u32, ty: u32, var: u32, at: u32| { let p = s.at(class, ty, var, at); s.load(ty, p) };
        let put = |s: &mut Spv, class: u32, ty: u32, var: u32, at: u32, v: u32| { let p = s.at(class, ty, var, at); s.store(p, v) };
        // The 16-bit floats of a vec4 of words, two of each.
        let halves = |s: &mut Spv, v: u32| -> Vec<u32> {
            (0..4).flat_map(|e| { let word = part(s, u, v, e); let two = s.bitcast(h2, word); [0, 1].map(|c| part(s, h, two, c)) }).collect()
        };
        // The group's rows, the last one again for those past the run's end.
        let last = less(s, count, c1);
        let rows: Vec<u32> = (0..ROWS as u32).map(|t| { let row = plus(s, row0, t); s.umin(row, last) }).collect();
        // The tiles of each that are the units' (`whole_tiles`): its position is as many behind the context's end as its line has rows before it.
        let tiles: Vec<[u32; 2]> = rows
            .iter()
            .map(|&row| {
                let (four, one) = (s.udiv(row, c4), s.umod(row, c4));
                let p = s.ptr(op::UNIFORM, u);
                let p = s.op(op::ACCESS_CHAIN, p, &[lines, c0, four, one]);
                let line = s.load(u, p);
                let n = s.op(op::BIT_COUNT, u, &[line]);
                let end = s.iadd(base, n);
                let own = less(s, end, c1);
                let own = s.udiv(own, c16);
                let own = s.umax(own, c1);
                let first = match window {
                    Some(w) => { let (w, up) = (s.cu(w), s.cu(SOME as u32 - 1)); let end = s.umax(end, w); let first = less(s, end, w); let first = s.iadd(first, up); s.udiv(first, c16) }
                    None => c0,
                };
                [first, less(s, own, c1)]
            })
            .collect();
        let over_all = |s: &mut Spv, which: usize, of: &dyn Fn(&mut Spv, u32, u32) -> u32| tiles[1..].iter().fold(tiles[0][which], |a, b| of(s, a, b[which]));
        let (first_of_all, last_of_all, least) = (over_all(s, 0, &|s, a, b| s.umax(a, b)), over_all(s, 1, &|s, a, b| s.umax(a, b)), over_all(s, 1, &|s, a, b| s.umin(a, b)));
        // The part of the positions: where it begins and ends, and its number.
        let (from, behind, number) = stretch(s, sight, base, gz, piece);
        let query = { let first = s.imul(head, c16); s.iadd(first, column) };
        // The thread's pairs of a value's numbers.
        let pairs: Vec<u32> = if split {
            let (own, four) = (s.imul(quarter, c16), s.imul(fourth, c4));
            let own = s.iadd(own, four);
            (0..4).map(|j| plus(s, own, j)).collect()
        } else {
            let own = s.imul(quarter, c16);
            let own = s.iadd(own, g);
            (0..8).map(|j| plus(s, own, 2 * j)).collect()
        };
        let queries_of = |s: &mut Spv, row: u32| { let from = times(s, row, kv); let from = s.iadd(from, head); times(s, from, ROW) };
        for (t, &row) in rows.iter().enumerate() {
            let from = queries_of(s, row);
            for turn in 0..ROW / (lanes * TEAMS) {
                let own = plus(s, tid, turn * lanes * TEAMS);
                let at = s.iadd(from, own);
                let v = get(s, op::STORAGE_BUFFER, u4, q, at);
                let to = plus(s, own, ROW * t as u32);
                put(s, op::WORKGROUP, u4, asked, to, v);
            }
        }
        // Where a row's totals stand: 65 pairs, the last one `top` and the sum of the exponentials, which the first of the query's threads takes over.
        let kept_at = |s: &mut Spv, row: u32| { let at = times(s, number, stride); let at = s.iadd(at, row); let at = times(s, at, heads); let at = s.iadd(at, query); times(s, at, HEAD as u32 / 2 + 1) };
        let place = { let before = times(s, quarter, of_query); s.iadd(before, g) };
        let first = s.ieq(place, c0);
        for r in 0..ROWS {
            held[r].iter().for_each(|&m| s.store(m, zc));
            let low = s.cf(-1e20);
            s.store(tops[r], low);
            s.store(sums[r], zero);
        }
        s.barrier();
        let (begin, end) = { let last = s.imul(last_of_all, c16); (from, s.umin(behind, last)) };
        // The thread's place in the cache behind a block's: position 32 q + n of the quarter's 32, and pair 16 q + n of a value.
        let k_own = {
            let (tile, odd) = (s.udiv(quarter, c2), s.umod(quarter, c2));
            let (tile, odd, own) = (times(s, tile, 16 * TILE as u32), times(s, odd, 32), times(s, head, room * 16));
            let at = s.iadd(tile, odd);
            let at = s.iadd(at, own);
            s.iadd(at, column)
        };
        let v_own = {
            let (pair, own) = (s.imul(quarter, c16), times(s, head, room * 16));
            let at = s.iadd(pair, own);
            s.iadd(at, column)
        };
        // What step `step` of the block at position `p0` takes, asked for.
        let ask = |s: &mut Spv, step: u32, p0: u32| {
            let at = { let room = s.cu(room); let at = s.umod(p0, room); s.imul(at, c16) };
            let by_keys = step < STEPS;
            let at = s.iadd(at, if by_keys { k_own } else { v_own });
            let slots = &slots[(step % AHEAD) as usize];
            if split {
                // Of each of the two tiles the vec4 with the thread's four numbers; or that of its four positions.
                let own = if by_keys { s.umod(g, c2) } else { fourth };
                let own = times(s, own, TILE as u32);
                let at = s.iadd(at, own);
                for (i, &slot) in slots.iter().enumerate().take(if by_keys { 2 } else { 1 }) {
                    let at = plus(s, at, if by_keys { TILE as u32 * 2 * step + 16 * i as u32 } else { TILE as u32 * 4 * (step - STEPS) });
                    let v = get(s, op::STORAGE_BUFFER, u4, if by_keys { k } else { v }, at);
                    s.store(slot, v);
                }
                return;
            }
            s.when(needed, |s| {
                for (i, &slot) in slots.iter().enumerate() {
                    let i = i as u32;
                    let at = plus(s, at, if by_keys { TILE as u32 * (2 * step + i % 2) + 16 * (i / 2) } else { TILE as u32 * (4 * (step - STEPS) + i) });
                    let v = get(s, op::STORAGE_BUFFER, u4, if by_keys { k } else { v }, at);
                    s.store(slot, v);
                }
            });
        };
        // The scores' next 16 numbers.
        let by_keys = |s: &mut Spv, step: u32| {
            let slot = &slots[(step % AHEAD) as usize];
            let a = [0, 1].map(|n| {
                if split {
                    // The lower half of the vec4's eight numbers or the upper one.
                    let v = s.load(u4, slot[n]);
                    let high = s.ult(c1, g);
                    let own: Vec<u32> = (0..2).flat_map(|e| { let (a, b) = (part(s, u, v, e), part(s, u, v, 2 + e)); let word = s.select(u, high, b, a); let two = s.bitcast(h2, word); [0, 1].map(|c| part(s, h, two, c)) }).collect();
                    return lay::four(s, ma, &own);
                }
                let numbers: Vec<u32> = (0..2).flat_map(|e| { let v = s.load(u4, slot[2 * n + e]); halves(s, v) }).collect();
                lay::factor(s, ma, g, &numbers)
            });
            for (r, scores) in scores.iter().enumerate() {
                let at = s.cu(r as u32 * ROW + step * PART);
                let p = s.at(op::WORKGROUP, u4, asked, at);
                let b = s.mload(mb, p, op::COLUMN_MAJOR, c2);
                for (a, &sum) in a.iter().zip(scores) {
                    let before = if step == 0 { zc } else { s.load(mc, sum) };
                    let v = s.mma(mc, *a, b, before, 0);
                    s.store(sum, v);
                }
            }
        };
        // Whether row `r` sees all of a tile.
        let whole = |s: &mut Spv, r: usize, tile: u32| {
            let [first, behind] = tiles[r];
            let (behind, before) = (s.op(op::U_LESS_THAN_EQUAL, truth, &[first, tile]), s.ult(tile, behind));
            if window.is_some() { s.and(behind, before) } else { before }
        };
        // The values of the block's next 16 positions. A tile's stand in the order in which a thread has their exponentials side by side: position 2 (i % 8) + i / 8, or where
        // it has those of four neighbours as they are.
        let by_values = |s: &mut Spv, step: u32, p0: u32| {
            let tile = { let first = s.udiv(p0, c16); plus(s, first, step) };
            let numbers: Vec<Vec<u32>> = slots[(step % AHEAD) as usize].iter().take(if split { 1 } else { 4 }).map(|&slot| { let v = s.load(u4, slot); halves(s, v) }).collect();
            let a = [0, 1].map(|e| {
                if split {
                    let own: Vec<u32> = (0..4).map(|p| numbers[0][2 * p + e]).collect();
                    return lay::four(s, ma, &own);
                }
                let own: Vec<u32> = (0..16).map(|i| 2 * (i % 8) + i / 8).map(|p| numbers[p / 4][2 * (p % 4) + e]).collect();
                lay::factor(s, ma, g, &own)
            });
            for (r, held) in held.iter().enumerate() {
                let there = whole(s, r, tile);
                s.when(there, |s| {
                    let at = s.cu((r as u32 * STEPS + step) * TILES);
                    let p = s.at(op::WORKGROUP, u2, es, at);
                    let b = s.mload(mb, p, op::COLUMN_MAJOR, c4);
                    for (a, &sum) in a.iter().zip(held) {
                        let before = s.load(mc, sum);
                        let v = s.mma(mc, *a, b, before, 0);
                        s.store(sum, v);
                    }
                });
            }
        };
        // What the threads of a query have for each of the two rows, put together by `with`, in the memory of the exponentials, which nobody may read meanwhile.
        let together = |s: &mut Spv, have: &[u32], with: &dyn Fn(&mut Spv, u32, u32) -> u32| -> Vec<u32> {
            let mine = s.imul(place, c16);
            let mine = s.iadd(column, mine);
            let two = s.op(op::COMPOSITE_CONSTRUCT, f2, have);
            let two = s.bitcast(u2, two);
            put(s, op::WORKGROUP, u2, es, mine, two);
            s.barrier();
            let some: Vec<u32> = (0..of_query * TEAMS).map(|i| { let at = plus(s, column, 16 * i); let two = get(s, op::WORKGROUP, u2, es, at); s.bitcast(f2, two) }).collect();
            let all = some.into_iter().reduce(|a, b| with(s, a, b)).unwrap();
            [0, 1].map(|c| part(s, f, all, c)).into()
        };
        let most = |s: &mut Spv, ty: u32, a: u32, b: u32| s.glsl(op::GLSL_F_MAX, ty, &[a, b]);
        // Whether a score lies too far above a row's `top`.
        let over = |s: &mut Spv, r: usize, x: u32| { let (top, by) = (s.load(f, tops[r]), s.cf(SLACK)); let end = s.fadd(top, by); s.op(op::F_ORD_GREATER_THAN, truth, &[x, end]) };
        // The exponentials of a block's scores.
        let raise = |s: &mut Spv, p0: u32| {
            let by = { let by = s.cf(std::f32::consts::LOG2_E / (HEAD as f32).sqrt()); s.konst(op::CONSTANT_COMPOSITE, f4, &[by; 4]) };
            for (scores, xs) in scores.iter().zip(&xs) {
                for (n, &x) in xs.iter().enumerate() {
                    let sum = s.load(mc, scores[n / (each / 4)]);
                    let four = [0, 1, 2, 3].map(|j| part(s, f, sum, n % (each / 4) * 4 + j));
                    let four = s.op(op::COMPOSITE_CONSTRUCT, f4, &four);
                    let four = s.op(op::F_MUL, f4, &[four, by]);
                    s.store(x, four);
                }
            }
            // The tiles that are not a row's: only the blocks where a row's begin or end have such.
            let block = s.udiv(p0, c16);
            let border = {
                let end = plus(s, block, BLOCK as u32 / SOME as u32);
                let behind = s.op(op::U_GREATER_THAN, truth, &[end, least]);
                if window.is_some() { let before = s.ult(block, first_of_all); s.op(op::LOGICAL_OR, truth, &[behind, before]) } else { behind }
            };
            let tile = s.imul(quarter, c2); // the first of the quarter's two in the block
            s.when(border, |s| {
                let none = { let none = s.cf(-1e30); s.konst(op::CONSTANT_COMPOSITE, f4, &[none; 4]) };
                let first = s.iadd(block, tile);
                for (r, xs) in xs.iter().enumerate() {
                    for (n, of_tile) in xs.chunks(each / 4).enumerate() {
                        let tile = plus(s, first, n as u32);
                        let there = whole(s, r, tile);
                        let there = s.op(op::COMPOSITE_CONSTRUCT, truth4, &[there; 4]);
                        for &var in of_tile {
                            let x = s.load(f4, var);
                            let x = s.select(f4, there, x, none);
                            s.store(var, x);
                        }
                    }
                }
            });
            let best: Vec<u32> = xs.iter().map(|xs| {
                let four = xs.iter().map(|&x| s.load(f4, x)).collect::<Vec<_>>().into_iter().reduce(|a, b| most(s, f4, a, b)).unwrap();
                let [a, b, c, d] = [0, 1, 2, 3].map(|j| part(s, f, four, j));
                let (a, b) = (most(s, f, a, b), most(s, f, c, d));
                most(s, f, a, b)
            }).collect();
            // A thread that has one too far above its query's `top` says so; the barrier waits for those who still read the exponentials of the block before, too.
            let any = best.iter().enumerate().map(|(r, &x)| over(s, r, x)).collect::<Vec<_>>().into_iter().reduce(|a, b| s.op(op::LOGICAL_OR, truth, &[a, b])).unwrap();
            let this = s.iadd(p0, c1);
            let said = s.at(op::WORKGROUP, u, word, c0);
            s.when(any, |s| s.store(said, this));
            s.barrier();
            let said = s.load(u, said);
            let said = one_of(s, said);
            let grown = s.ieq(said, this);
            s.when(grown, |s| {
                let best = together(s, &best, &|s, a, b| most(s, f2, a, b));
                for (r, &x) in best.iter().enumerate() {
                    let over = over(s, r, x);
                    let old = s.load(f, tops[r]);
                    let new = s.select(f, over, x, old);
                    s.store(tops[r], new);
                    let one = s.cf(1.0);
                    let by = s.fsub(old, new);
                    let by = s.glsl(op::GLSL_EXP2, f, &[by]);
                    let by = s.select(f, over, by, one);
                    let sum = s.load(f, sums[r]);
                    let sum = s.fmul(sum, by);
                    s.store(sums[r], sum);
                    for &m in &held[r] {
                        let mut all = s.load(mc, m);
                        for j in 0..each {
                            let v = part(s, f, all, j);
                            let v = s.fmul(v, by);
                            all = s.op(op::COMPOSITE_INSERT, mc, &[v, all, j as u32]);
                        }
                        s.store(m, all);
                    }
                }
                s.barrier();
            });
            // Behind the question the compiler adds the sums up here, and does not keep the exponentials until the block's end.
            s.when(open, |s| for (r, xs) in xs.iter().enumerate() {
                let (high, top) = (s.cf(HIGH), s.load(f, tops[r]));
                let by = s.fsub(high, top);
                let by = s.op(op::COMPOSITE_CONSTRUCT, f4, &[by; 4]);
                let mut sum = s.load(f, sums[r]);
                for (n, &x) in xs.iter().enumerate() {
                    let x = s.load(f4, x);
                    let x = s.op(op::F_ADD, f4, &[x, by]);
                    let e = s.glsl(op::GLSL_EXP2, f4, &[x]);
                    let e = s.op(op::F_CONVERT, h4, &[e]);
                    let at = { let at = times(s, tile, TILES); let query = s.imul(column, c4); let at = s.iadd(at, query); let own = if split { fourth } else { s.imul(g, c2) }; let at = s.iadd(at, own); plus(s, at, (r as u32 * STEPS + (n / (each / 4)) as u32) * TILES + (n % (each / 4)) as u32) };
                    let two = s.bitcast(u2, e);
                    put(s, op::WORKGROUP, u2, es, at, two);
                    // The sum is that of the rounded ones, by which the values are multiplied.
                    let e = s.op(op::F_CONVERT, f4, &[e]);
                    for j in 0..4 {
                        let e = part(s, f, e, j);
                        sum = s.fadd(sum, e);
                    }
                }
                s.store(sums[r], sum);
            });
            s.barrier();
        };
        (0..AHEAD).for_each(|step| ask(s, step, begin));
        let block = s.cu(BLOCK as u32);
        s.range(begin, end, block, |s, p0| {
            let next = s.iadd(p0, block);
            let more = s.ult(next, end);
            for step in 0..2 * STEPS {
                if step == STEPS {
                    raise(s, p0);
                }
                if step < STEPS { by_keys(s, step) } else { by_values(s, step - STEPS, p0) }
                match step + AHEAD {
                    behind if behind < 2 * STEPS => s.when(open, |s| ask(s, behind, p0)),
                    behind => s.when(more, |s| ask(s, behind - 2 * STEPS, next)),
                }
            }
        });
        s.barrier();
        let have = sums.map(|sum| s.load(f, sum));
        let whole = together(s, &have, &|s, a, b| s.op(op::F_ADD, f2, &[a, b]));
        for (r, &sum) in whole.iter().enumerate() {
            let there = { let row = plus(s, row0, r as u32); s.ult(row, count) };
            s.when(there, |s| {
                let both = held[r].map(|m| s.load(mc, m));
                let to = kept_at(s, rows[r]);
                for (j, &pair) in pairs.iter().enumerate() {
                    let two = both.map(|m| part(s, f, m, j));
                    let (two, at) = (s.op(op::COMPOSITE_CONSTRUCT, f2, &two), s.iadd(to, pair));
                    put(s, op::STORAGE_BUFFER, f2, kept, at, two);
                }
                s.when(first, |s| {
                    let top = s.load(f, tops[r]);
                    let two = s.op(op::COMPOSITE_CONSTRUCT, f2, &[top, sum]);
                    let at = plus(s, to, HEAD as u32 / 2);
                    put(s, op::STORAGE_BUFFER, f2, kept, at, two);
                });
            });
        }
    });
    s.finish()
}

#[cfg(test)]
mod tests {
    use super::super::{half, lines};
    use super::*;
    use crate::gpu::Gpu;
    use crate::nemo_kernels::Pos;
    use crate::nemo_kernels::products::tiled_row;
    use crate::nemo_kernels::testing::{Room, floats, numbers};

    const WIDE: Sight = Sight { heads: QUERIES, kv: 1, window: None, own: Own::Line, room: 4096, span: 4096 };

    #[test]
    fn stretches_lie_one_behind_another() {
        for first in (0..1 << 20).step_by(8192) {
            let mut at = first;
            for gz in 0..before(1 << 20) - before(first) {
                let (from, end, number) = stretch_of(&WIDE, 0, gz, first);
                assert_eq!((from, number), (at, before(first) + gz), "stretch {gz} behind {first}");
                at = end;
            }
            assert_eq!(at, 1 << 20);
        }
        assert_eq!([0, 2048, 8192, 16384, 32768, 131072, 262144].map(before), [0, 8, 20, 28, 36, 60, 76]);
        // With a window: all that any row of a run sees, wherever the run stands.
        let sight = Sight { window: Some(300), ..WIDE };
        for base in [0, 100, 299, 300, 555, 556, 5000] {
            let all: Vec<_> = (0..stretches(&sight, 0)).map(|gz| stretch_of(&sight, base, gz, 0)).collect();
            assert!(all[0].0 <= base.saturating_sub(299) && all.last().unwrap().1 >= base + super::super::ROWS && all.windows(2).all(|w| w[0].1 == w[1].0), "{base}: {all:?}");
        }
    }

    /// Lines and trees, with a window whose ring goes round and without one, in one part and with the older positions out of a cache of their own: near the
    /// formula.
    #[test]
    fn a_tree_on_the_units() {
        let Some(gpu) = Gpu::of_a_test().filter(crate::mma::rounded::fits) else { return };
        let packed = |v: Vec<f32>| v.chunks_exact(2).map(|v| half(v[0]) as u32 | (half(v[1]) as u32) << 16).collect::<Vec<u32>>();
        let line = |count: usize| (0..count).map(|row| row.saturating_sub(1)).collect::<Vec<_>>();
        let tree = |count: usize| (0..count).map(|row| row.saturating_sub(1) / 2).collect::<Vec<_>>();
        for (kv, window, pos, behind, stride, first) in [
            (2, None, 1000, tree(13), 16, 0),
            (1, None, 0, line(5), 6, 0),
            (1, None, 0, line(1), 1, 0),
            (1, None, 3000, line(32), 32, 0),
            (1, None, 3000, tree(16), 16, 2048),
            (2, Some(300), 4090, tree(14), 16, 0),
            (1, Some(300), 100, line(9), 12, 0),
        ] {
            let (heads, count) = (QUERIES * kv, behind.len());
            let sight = Sight { heads, kv, window, ..WIDE };
            let at = Pos { pos, count: count as u32, ..Default::default() };
            // Keys near some of the queries, so that a row's greatest score grows on the way and lies far above the others.
            let q = packed(numbers(1, count * heads * HEAD, 1.5));
            let mut keys = packed(numbers(2, sight.cache_bytes() / 2, 1.0));
            for (n, p) in (0..sight.room).step_by(37).enumerate() {
                for (h, i) in (0..kv).flat_map(|h| (0..HEAD / 2).map(move |i| (h, i))) {
                    keys[key_word(&sight, h, p, i)] = q[((n % count * kv + h) * 8 + i / 8) * 128 + n % 16 * 8 + i % 8];
                }
            }
            let (values, gate) = (packed(numbers(3, sight.cache_bytes() / 2, 4.0)), floats(&numbers(4, count * heads * HEAD, 2.0)));
            let all = stretches(&sight, if pos + count as u32 <= 2048 { 2048 } else { 8192 });
            let seen = lines(behind.iter().copied()).to_vec();
            let run = |card: bool| -> Vec<f32> {
                let mut kept = vec![0u32; all * stride * heads * (HEAD + 2)];
                for (from, some) in [(0, before(first)), (first, all - before(first))].into_iter().filter(|part| part.1 > 0) {
                    let kernel = attend(&sight, stride);
                    let mut room = Room::new(at, [vec![from as u32, 0, 1 << 16, 0], q.clone(), keys.clone(), values.clone(), kept, seen.clone()]);
                    let groups = groups(&sight, stride, some);
                    if card { room.card(&gpu, &kernel, groups) } else { room.twin(&kernel, groups) }
                    kept = room.0.swap_remove(5);
                }
                let kernel = gather(&sight, all, stride);
                let mut room = Room::new(at, [kept, gate.clone(), q.clone(), keys.clone(), values.clone(), seen.clone(), vec![0; count.next_multiple_of(16) * heads * HEAD / 2]]);
                let groups = [heads as u32, stride as u32, 1];
                if card { room.card(&gpu, &kernel, groups) } else { room.twin(&kernel, groups) }
                (0..count).flat_map(|row| tiled_row(&room.0[7], heads * HEAD, row, false)).collect()
            };
            let (want, got) = (run(false), run(true));
            let size = (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
            let (i, far) = got.iter().zip(&want).map(|(a, b)| (*a as f64 - *b as f64).abs()).enumerate().fold((0, 0.0), |most, one| if one.1 > most.1 || one.1.is_nan() { one } else { most });
            assert!(size > 0.0 && far < 4e-3 * size, "{sight:?}, {count} rows from {pos} on: number {i} is {} for {}, {far} off, of numbers of {size}", got[i], want[i]);
        }
    }

    /// A row's bits are its own: whatever lies in the cache behind it, whether it stands in a run or alone, and wherever its line's rows stand in the run.
    #[test]
    fn a_row_has_the_bits_that_it_has_alone() {
        let Some(gpu) = Gpu::of_a_test().filter(crate::mma::rounded::fits) else { return };
        let packed = |v: Vec<f32>| v.chunks_exact(2).map(|v| half(v[0]) as u32 | (half(v[1]) as u32) << 16).collect::<Vec<u32>>();
        for (window, pos) in [(None, 1000usize), (None, 1530), (None, 3), (Some(300), 4090), (Some(300), 700)] {
            let (count, heads) = (12usize, QUERIES);
            let sight = Sight { window, ..WIDE };
            let of = |seed: u64, count: usize, size: f32| packed(numbers(seed, count, size));
            let (q, gate) = (of(1, count * heads * HEAD, 1.5), numbers(4, count * heads * HEAD, 2.0));
            let (keys, values) = (of(2, sight.cache_bytes() / 2, 1.0), of(3, sight.cache_bytes() / 2, 4.0));
            let all = stretches(&sight, 2048);
            let run = |base: usize, behind: &[usize], q: &[u32], gate: &[f32], keys: &[u32], values: &[u32]| -> Vec<Vec<f32>> {
                let some = behind.len();
                let (at, line) = (Pos { pos: base as u32, count: some as u32, ..Default::default() }, lines(behind.iter().copied()).to_vec());
                let mut room = Room::new(at, [vec![0, 0, 1 << 16, 0], q.to_vec(), keys.to_vec(), values.to_vec(), vec![0; all * some * heads * (HEAD + 2)], line.clone()]);
                room.card(&gpu, &attend(&sight, some), groups(&sight, some, all));
                let mut room = Room::new(at, [room.0.swap_remove(5), floats(gate), q.to_vec(), keys.to_vec(), values.to_vec(), line, vec![0; some.next_multiple_of(16) * heads * HEAD / 2]]);
                room.card(&gpu, &gather(&sight, all, some), [heads as u32, some as u32, 1]);
                (0..some).map(|row| tiled_row(&room.0[7], heads * HEAD, row, false)).collect()
            };
            // The caches with other things at some places: what stands at another position, or what no row may see.
            let other = |places: &mut dyn Iterator<Item = (usize, Option<usize>)>| -> [Vec<u32>; 2] {
                let mut caches = [keys.clone(), values.clone()];
                for (to, from) in places {
                    for i in 0..HEAD / 2 {
                        caches[0][key_word(&sight, 0, to % sight.room, i)] = from.map_or(0x4a31_cb17, |from| keys[key_word(&sight, 0, from % sight.room, i)]);
                        caches[1][value_word(&sight, 0, to % sight.room, i)] = from.map_or(0x4a31_cb17, |from| values[value_word(&sight, 0, from % sight.room, i)]);
                    }
                }
                caches
            };
            let (a_row, end) = (heads * HEAD, (pos + count).next_multiple_of(BLOCK));
            let line: Vec<usize> = (0..count).map(|row| row.saturating_sub(1)).collect();
            let whole = run(pos, &line, &q, &gate, &keys, &values);
            let [k, v] = other(&mut (pos + count..end).map(|p| (p, None)));
            assert!(run(pos, &line, &q, &gate, &k, &v) == whole, "{window:?}, {pos}: what lies behind the run");
            for row in [0, 1, 5, 11] {
                let [k, v] = other(&mut (pos + row + 1..end).map(|p| (p, None)));
                let own = row * a_row..(row + 1) * a_row;
                assert!(run(pos + row, &[0], &q[own.start / 2..own.end / 2], &gate[own], &k, &v)[0] == whole[row], "{window:?}, {pos}: row {row} alone");
            }
            // The first five as the line of rows 0, 2, 5, 6 and 9, others beside them.
            let of_line = [0, 2, 5, 6, 9];
            let behind = [0, 0, 0, 1, 2, 2, 5, 3, 4, 6, 8, 9];
            let depth = |row: usize| of_line.iter().position(|r| *r == row);
            let [k, v] = other(&mut (0..count).map(|row| (pos + row, depth(row).map(|d| pos + d))));
            let q: Vec<u32> = (0..count).flat_map(|row| { let d = depth(row).unwrap_or(row); q[d * a_row / 2..(d + 1) * a_row / 2].to_vec() }).collect();
            let gate: Vec<f32> = (0..count).flat_map(|row| { let d = depth(row).unwrap_or(row); gate[d * a_row..(d + 1) * a_row].to_vec() }).collect();
            let tree = run(pos, &behind, &q, &gate, &k, &v);
            assert!(of_line.iter().enumerate().all(|(d, row)| tree[*row] == whole[d]), "{window:?}, {pos}: a line of a tree");
        }
    }
}
