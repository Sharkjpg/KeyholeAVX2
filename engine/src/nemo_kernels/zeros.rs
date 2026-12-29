//! The last matrix of the routed experts of a long run without the hidden values that are 0. `phi` makes 0 of 83 to 88 in a hundred of an
//! expert's hidden values (docs/nemochonk.md, section 7). An input of 0 leaves a sum of order U as it is, for a sum begins at +0 and never
//! becomes -0: so the values that are not 0 alone give the bits of all of them.
//!
//! `by_expert::down` multiplies them all, for 16 pairs a workgroup. Here a **wide column** is up to 64 pairs of one expert, in eight squads of
//! eight, and a **window** one of a row's 32 sums with its weights, 128 of them in rows of 4,096. Two kernels:
//!
//! - `rounds` writes for each squad and window what its pairs have there: round k is the k-th value of each that is not 0, and the place of
//!   that value's weight. A pair that has fewer than another has zeros.
//! - `down` decodes a window's weights of 64 rows into workgroup memory, eight subgroups together and once for all 64 pairs, and then each
//!   subgroup goes through the rounds of its squad, a thread a row.
//!
//! On an RX 7900 GRE the two take, us a pair with 14 of 100 values not 0 (`kbench nemo zeros`), for `by_expert::down`'s:
//!
//! | pairs of an expert | 44 | 64 | 128 | 256 |
//! |---|---|---|---|---|
//! | IQ3_XXS | 0.375 for 0.403 | 0.268 for 0.368 | 0.226 for 0.362 | 0.219 for 0.358 |
//! | IQ3_S | 0.475 for 0.457 | 0.312 for 0.435 | 0.237 for 0.427 | 0.227 for 0.417 |
//! | IQ2_S | 0.383 for 0.417 | 0.270 for 0.385 | 0.228 for 0.380 | 0.223 for 0.378 |
//!
//! A wide column takes nearly as long with few pairs as with 64: from `LEAST` on it is worth it.
//!
//! What waits is the reading of the rounds, through the card's small cache of scalars, and of the weights out of workgroup memory. So the
//! rounds lie close together: with room for the most that a window can have between any two, an eighth of the second cache's places had to
//! hold them all, and the product took 15% longer. The few windows with more than `NEAR` rounds have the others in a place further on.

use super::by_expert::{COLUMNS, WIDE_COLUMNS};
use super::experts::Two;
use super::products::{self, Weights};
use super::{Access, Bound, Kernel, POS};
use crate::kquant_shared::BY_SUBGROUP;
use crate::lanes::{Matrix, product_all};
use crate::nemo::shape::Moe;
use std::sync::Arc;

/// Pairs of a wide column at most, and the fewest that make one.
pub const WIDE: usize = SQUADS * SQUAD;
pub const LEAST: usize = 44;
/// The subgroups of a workgroup, each of 64 threads, and the pairs of each.
const SQUADS: usize = 8;
const SQUAD: usize = 8;
/// The sums of a row, each a window.
const WINDOWS: usize = 32;
/// Rounds of a window that lie among those of the others, and the rounds that a thread asks for at a time.
const NEAR: usize = 32;
const FOUR: usize = 4;
/// Words of four rounds: their values, then the places.
const BLOCK: usize = 2 * FOUR * SQUAD;

/// Whether an expert's last matrix in this packing can go so.
pub fn takes(m: Moe, down: Weights) -> bool {
    // A subgroup's share of a window is 4, 8 or 16 weights of one unit.
    [1024, 2048, 4096].contains(&m.ff) && m.latent % 64 == 0 && down.comes_in_two()
}

/// Squads that the wide columns of so many pairs have at most.
fn squads(pairs: usize) -> usize {
    pairs / SQUAD + pairs / LEAST
}

/// Where things lie in the memory of the rounds, in blocks of four of them: first how many rounds each squad's windows have, a word each.
#[derive(Clone, Copy)]
struct Lay {
    near: usize,
    far: usize,
    /// Blocks of a window that lie far.
    more: usize,
    all: usize,
}

fn lay(m: Moe, pairs: usize) -> Lay {
    let windows = squads(pairs) * WINDOWS;
    let near = windows.div_ceil(BLOCK);
    let far = near + windows * NEAR / FOUR;
    let more = (m.ff / WINDOWS - NEAR) / FOUR; // a window has 32 weights at the least
    Lay { near, far, more, all: far + windows * more }
}

impl Lay {
    /// The word of pair t's value in round k of a window; its place stands `BLOCK / 2` further on.
    fn word(self, window: usize, k: usize, t: usize) -> usize {
        let block = if k < NEAR { self.near + window * NEAR / FOUR + k / FOUR } else { self.far + window * self.more + (k - NEAR) / FOUR };
        block * BLOCK + k % FOUR * SQUAD + t
    }
}

/// Bytes of the rounds of a helping of so many pairs.
pub fn bytes(m: Moe, pairs: usize) -> usize {
    4 * BLOCK * lay(m, pairs).all
}

/// Element i of the window of sum `sum`, in order U: which of the hidden values it is.
fn element(sum: usize, i: usize) -> usize {
    (sum + i / 32 * 32) * 32 + i % 32
}

/// The sum of a row's window n: an order in which two that are added up come one behind the other.
fn sum_of(n: usize) -> usize {
    (n as u32).reverse_bits() as usize >> 27
}

/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`, of which nothing is read | uniform |
/// | 1 | a helping (`by_expert::fill`) | read |
/// | 2 | hidden values, [pair][ff] | read |
/// | 3 | the rounds | write |
///
/// Dispatch `ROUNDS`: a subgroup for a squad and a window. Pairs in helpings of `pairs` at most.
pub fn rounds(m: Moe, pairs: usize) -> Kernel {
    use Access::*;
    assert!([1024, 2048, 4096].contains(&m.ff), "rows of {} weights", m.ff);
    let (lay, ff, window) = (lay(m, pairs), m.ff, m.ff / WINDOWS);
    let each = |line: &dyn Fn(usize) -> String| -> String { (0..SQUAD).map(|t| format!("    {}\n", line(t))).collect() };
    // A thread has element `own` of the window, and those 64 on.
    let halves: Vec<usize> = (0..window.div_ceil(64)).collect();
    let mut b = [BY_SUBGROUP, POS].concat();
    b += &format!(
        "
@group(0) @binding(1) var<storage, read> helping: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> rounds: array<u32>;

fn ones(m: vec4<u32>) -> u32 {{
    return countOneBits(m.x) + countOneBits(m.y);
}}

// Where pair t's value of round k of a window goes; its place goes {half} words further on.
fn word(slot: u32, k: u32, t: u32) -> u32 {{
    let four = k / {FOUR}u;
    let block = select({far}u + slot * {more}u + four - {n}u, {near}u + slot * {n}u + four, four < {n}u);
    return block * {BLOCK}u + k % {FOUR}u * {SQUAD}u + t;
}}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(subgroup_invocation_id) own: u32) {{
    let column = helping[{COLUMNS}u + group.x / {SQUADS}u]; // the expert's slot, its first pair, its pairs, its first squad
    let squad = group.x % {SQUADS}u;
    if (squad * {SQUAD}u >= column.z) {{
        return;
    }}
    let slot = (column.w + squad) * {WINDOWS}u + group.y;
    let sum = reverseBits(group.y) >> 27u;
    let e = (sum + own / 32u * 32u) * 32u + own % 32u;
    let here = own < {window}u;
    // The threads before this one.
    let below = vec2<u32>(select(0xffffffffu, (1u << (own & 31u)) - 1u, own < 32u), select(0u, (1u << (own & 31u)) - 1u, own >= 32u));
    var most = 1u;
",
        half = BLOCK / 2,
        far = lay.far,
        more = lay.more,
        near = lay.near,
        n = NEAR / FOUR,
    );
    b += &each(&|t| {
        let mut line = format!("let k{t} = squad * {SQUAD}u + {t}u; let there{t} = here && k{t} < column.z; let at{t} = select(0u, (column.y + k{t}) * {ff}u + e, there{t}); var count{t} = 0u;");
        for h in &halves {
            line += &format!(" let v{h}_{t} = select(0.0, x[at{t} + {}u], there{t}); let m{h}_{t} = subgroupBallot(v{h}_{t} != 0.0); let before{h}_{t} = count{t}; count{t} += ones(m{h}_{t});", h * 2048);
        }
        line + &format!(" most = max(most, count{t});")
    });
    b += &format!("    let all = (most + {}u) / {FOUR}u * {FOUR}u;\n    if (own == 0u) {{\n        rounds[slot] = all;\n    }}\n", FOUR - 1);
    let put = |k: String, t: usize, value: String, place: String| format!("let to = word(slot, {k}, {t}u); rounds[to] = {value}; rounds[to + {}u] = {place};", BLOCK / 2);
    for h in &halves {
        b += &each(&|t| format!("if (v{h}_{t} != 0.0) {{ {} }}", put(format!("before{h}_{t} + countOneBits(m{h}_{t}.x & below.x) + countOneBits(m{h}_{t}.y & below.y)"), t, format!("bitcast<u32>(v{h}_{t})"), format!("(own + {}u) * 64u", 64 * h))));
    }
    for h in &halves {
        b += &each(&|t| format!("if (count{t} + own + {}u < all) {{ {} }}", 64 * h, put(format!("count{t} + own + {}u", 64 * h), t, "0u".into(), "0u".into())));
    }
    b += "}\n";
    let twin = move |b: &Bound, _: [u32; 3]| {
        for column in b.u32s(1)[4 * COLUMNS..][..4 * WIDE_COLUMNS].chunks_exact(4) {
            let [_, first, count, squads] = [0, 1, 2, 3].map(|i| column[i] as usize);
            for (squad, from) in (0..count).step_by(SQUAD).enumerate() {
                for n in 0..WINDOWS {
                    let of = |t: usize| -> Vec<(u32, u32)> {
                        if from + t >= count {
                            return vec![];
                        }
                        let x = &b.f32s(2)[(first + from + t) * ff..][..ff];
                        (0..window).map(|i| (x[element(sum_of(n), i)], 64 * i as u32)).filter(|(v, _)| *v != 0.0).map(|(v, place)| (v.to_bits(), place)).collect()
                    };
                    let lists: [Vec<(u32, u32)>; SQUAD] = std::array::from_fn(of);
                    let all = lists.iter().map(Vec::len).max().unwrap().max(1).next_multiple_of(FOUR);
                    let slot = (squads + squad) * WINDOWS + n;
                    let put = |at: usize, word: u32| {
                        // Safety: this call alone writes, one word after another.
                        let to = unsafe { b.u32s_mut(3, at..at + 1) };
                        to[0] = word;
                    };
                    put(slot, all as u32);
                    for (t, list) in lists.iter().enumerate() {
                        for k in 0..all {
                            let (value, place) = list.get(k).copied().unwrap_or_default();
                            put(lay.word(slot, k, t), value);
                            put(lay.word(slot, k, t) + BLOCK / 2, place);
                        }
                    }
                }
            }
        }
    };
    Kernel { name: format!("helping rounds {pairs} pairs of {ff}"), text: b, constants: vec![], access: vec![Uniform, Read, Read, Write], twin: Arc::new(twin) }
}

/// Dispatch of `rounds`.
pub const ROUNDS: [u32; 3] = [(SQUADS * WIDE_COLUMNS) as u32, WINDOWS as u32, 1];

/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`, of which nothing is read but 0 | uniform |
/// | 1 | experts | read |
/// | 2 | the helping | read |
/// | 3 | the rounds | read |
/// | 4 | each pick's output, [row of the run][pick][latent] | write |
///
/// Dispatch `groups`. The outputs of the wide columns' pairs alone.
pub fn down(m: Moe, of: Two, pairs: usize) -> Kernel {
    use Access::*;
    assert!(takes(m, of[1]), "{of:?} by {m:?}");
    let (lay, weights, rows, cols) = (lay(m, pairs), of[1], m.latent, m.ff);
    let at = products::bytes(of[0], m.ff, m.latent);
    let (window, units) = (cols / WINDOWS, cols / 1024);
    let each = |line: &dyn Fn(usize) -> String| -> String { (0..SQUAD).map(|t| format!("        {}\n", line(t))).collect() };
    let mut b = [BY_SUBGROUP, POS].concat();
    b += &format!(
        "
const ROWS = {rows}u;
const UNITS = {}u; // units of 32 weights in a row
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> helping: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read> rounds: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;

fn output(k: u32) -> u32 {{
    let two = helping[{}u + k / 2u];
    return select(two.y, two.w, k % 2u == 1u);
}}
",
        cols / 32,
        COLUMNS + WIDE_COLUMNS
    );
    b += &weights.in_two();
    b += &format!("\nvar<workgroup> made: array<f32, {}>; // [weight of the window][row]\n\n", 64 * window);
    b += &format!("@compute @workgroup_size({})\n", 64 * SQUADS);
    b += &format!(
        "fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(subgroup_id) part: u32, @builtin(subgroup_invocation_id) own: u32) {{
    let column = helping[{COLUMNS}u + group.z]; // the expert's slot, its first pair, its pairs, its first squad
    if (column.z == 0u) {{
        return;
    }}
    let m = column.x + {}u;
    let r = group.y * 64u + own;
    let first = part * {SQUAD}u;
    let none = bitcast<f32>(pp.count >> 24u); // 0
",
        at / 16
    );
    b += &each(&|t| format!("var p{t} = none;"));
    (0..5).for_each(|l| b += &each(&|t| format!("var a{l}_{t} = none;")));
    // A subgroup's share of a window is `units` vec4s, which lie in one unit.
    let unit = |n: &str| format!("(reverseBits({n}) >> 27u) + part * {units}u / 8u * 32u");
    b += &format!("    var raw = ask(m, r, {});\n    for (var n = 0u; n < {WINDOWS}u; n++) {{\n    {{\n        let to = part * {}u + own;\n        let here = made_of(raw, r, {});\n", unit("0u"), units * 4 * 64, unit("n"));
    for v in 0..units {
        b += &format!("        let d{v} = weights(here, part * {units}u % 8u + {v}u);\n");
        (0..4).for_each(|c| b += &format!("        made[to + {}u] = d{v}[{c}];\n", (4 * v + c) * 64));
    }
    b += &format!("    }}\n    workgroupBarrier();\n    if (n < {}u) {{\n        raw = ask(m, r, {}); // for the next window\n    }}\n", WINDOWS - 1, unit("(n + 1u)"));
    let vec4s = BLOCK / 4;
    b += &format!(
        "    if (first < column.z) {{
        let slot = (column.w + part) * {WINDOWS}u + n;
        let all = rounds[slot / 4u][slot % 4u];
        var at = ({}u + slot * {}u) * {vec4s}u;
        for (var k = 0u; k < all; k += {FOUR}u) {{
            if (k == {NEAR}u) {{
                at = ({}u + slot * {}u) * {vec4s}u;
            }}
",
        lay.near,
        NEAR / FOUR,
        lay.far,
        lay.more
    );
    (0..vec4s).for_each(|i| b += &format!("            let e{i} = rounds[at + {i}u];\n"));
    for i in 0..FOUR * SQUAD {
        let word = |i: usize| format!("e{}.{}", i / 4, ["x", "y", "z", "w"][i % 4]);
        b += &format!("            p{0} = fma(made[own + {1}], bitcast<f32>({2}), p{0});\n", i % SQUAD, word(BLOCK / 2 + i), word(i));
    }
    b += &format!("            at += {vec4s}u;\n        }}\n    }}\n");
    // Behind a window its sum waits at its level, or is added to the one that waits there and goes a level up.
    b += &(0..5).rev().fold(String::new(), |up, l| {
        let wait = each(&|t| format!("a{l}_{t} = p{t}; p{t} = none;"));
        let join = each(&|t| format!("p{t} = a{l}_{t} + p{t};"));
        format!("        if ((n & {}u) == 0u) {{\n{wait}        }} else {{\n{join}{up}        }}\n", 1 << l)
    });
    b += "    workgroupBarrier();\n    }\n";
    b += &(0..SQUAD).map(|t| format!("    if (first + {t}u < column.z) {{\n        y[output(column.y + first + {t}u) * ROWS + r] = p{t};\n    }}\n")).collect::<String>();
    b += "}\n";
    let twin = move |b: &Bound, _: [u32; 3]| {
        let (heads, list) = b.u32s(2).split_at(4 * (COLUMNS + WIDE_COLUMNS));
        for column in heads[4 * COLUMNS..].chunks_exact(4).filter(|c| c[2] > 0) {
            let [slot, first, count, squads] = [0, 1, 2, 3].map(|i| column[i] as usize);
            // The hidden values as the rounds have them.
            let mut x = vec![0.0; count * cols];
            for k in 0..count {
                for n in 0..WINDOWS {
                    let window = (squads + k / SQUAD) * WINDOWS + n;
                    for round in 0..b.u32s(3)[window] as usize {
                        let at = lay.word(window, round, k % SQUAD);
                        let (value, place) = (f32::from_bits(b.u32s(3)[at]), b.u32s(3)[at + BLOCK / 2] as usize / 64);
                        if value != 0.0 {
                            x[k * cols + element(sum_of(n), place)] = value;
                        }
                    }
                }
            }
            let mut y = vec![0.0; count * rows];
            let matrix = &b.bytes(1)[16 * slot + at..][..products::bytes(weights, rows, cols)];
            product_all(&Matrix::split(weights.kind(), rows, cols, matrix), count, &x, &mut y, false);
            for (k, y) in y.chunks_exact(rows).enumerate() {
                let to = list[2 * (first + k) + 1] as usize;
                // Safety: this call alone writes, one row after another.
                unsafe { b.f32s_mut(4, to * rows..(to + 1) * rows) }.copy_from_slice(y);
            }
        }
    };
    Kernel { name: format!("helping wide {of:?} {rows}x{cols} {} {pairs}", m.used), text: b, constants: vec![], access: vec![Uniform, Read, Read, Read, Write], twin: Arc::new(twin) }
}

/// Dispatch of `down`: tiles of the matrix's rows, columns.
pub fn groups(m: Moe) -> [u32; 3] {
    [1, m.latent.div_ceil(64) as u32, WIDE_COLUMNS as u32]
}

#[cfg(test)]
mod tests {
    use super::super::by_expert::{self, Pair, words};
    use super::super::experts;
    use super::super::products::made::{PACKED, matrix};
    use super::super::testing::{Room, floats, numbers, text_is_sound};
    use super::*;
    use crate::gpu::Gpu;
    use crate::nemo::shape::Shape as Model;
    use crate::nemo_kernels::Pos;

    const PAIRS: usize = 640;

    fn moe(latent: usize, ff: usize) -> Moe {
        Moe { latent, ff, used: 3, ..Model::small(6).moe }
    }

    /// The hidden values of `PAIRS` pairs: some with one in seven not 0, some with nearly all, with none, or with a window full beside empty ones; of every size that `phi` gives.
    fn hidden(ff: usize) -> Vec<f32> {
        let (sizes, chance) = (numbers(5, PAIRS * ff, 1.0), numbers(7, PAIRS * ff, 1.0));
        let value = |k: usize| {
            let (pair, e) = (k / ff, k % ff);
            let there = match pair % 9 {
                7 => chance[k] > -0.9,
                8 if pair % 2 == 0 => false,
                8 => e / 32 % 32 == 5,
                _ => chance[k] > 0.62,
            };
            if there { (sizes[k].abs() * if e % 50 == 3 { 2f32.powi(-28) } else { 30.0 }).max(2f32.powi(-29)) } else { 0.0 }
        };
        (0..PAIRS * ff).map(value).collect()
    }

    #[test]
    fn where_the_rounds_lie() {
        for ff in [1024, 2048, 4096] {
            let (m, windows) = (moe(64, ff), squads(PAIRS) * WINDOWS);
            let lay = lay(m, PAIRS);
            let mut seen = vec![false; lay.all * BLOCK];
            seen[..windows].fill(true); // how many each has
            for (window, k) in (0..windows).flat_map(|w| (0..ff / WINDOWS).map(move |k| (w, k))) {
                for at in (0..SQUAD).flat_map(|t| [0, BLOCK / 2].map(|more| lay.word(window, k, t) + more)) {
                    assert!(!std::mem::replace(&mut seen[at], true), "word {at} twice");
                }
            }
            assert_eq!(bytes(m, PAIRS), 4 * seen.len());
        }
        // The real model's stand in the room of a turn's hidden values of the dense part.
        assert!(bytes(Model::nano().moe, 1280) <= 4 * 1024 * 12_288, "{}", bytes(Model::nano().moe, 1280));
    }

    /// The outputs of wide columns of 64 pairs, of fewer, and of so few that they stay `by_expert`'s: with the zeros left out, on the card and by the twins, what
    /// `by_expert::down` gives with them.
    #[test]
    fn without_the_zeros_and_with_them() {
        let gpu = Gpu::of_a_test();
        for (m, packings) in [(moe(64, 1024), &PACKED[..]), (moe(128, 2048), &PACKED[3..5]), (moe(768, 4096), &PACKED[3..4])] {
            if m.ff == 4096 && gpu.is_none() {
                continue; // the same statements on more numbers
            }
            for &weights in packings.iter().filter(|w| takes(m, **w)) {
                let of = [weights; 2];
                // Experts of so many pairs each, one behind another.
                let counts = [200, 64, 43, 44, 100, 7, 182];
                assert_eq!(counts.iter().sum::<usize>(), PAIRS);
                let experts: Vec<u32> = (0..counts.len() as u64).flat_map(|s| [matrix(of[0], m.ff, m.latent, 2 * s + 1), matrix(of[1], m.latent, m.ff, 2 * s + 2)]).flatten().collect();
                let pairs: Vec<Pair> = (0..PAIRS).map(|k| [0, (k * 37 % PAIRS) as u32]).collect();
                let mut columns: Vec<(u32, &[Pair])> = vec![];
                let mut from = 0;
                for (e, count) in counts.into_iter().enumerate() {
                    columns.extend(pairs[from..from + count].chunks(by_expert::DEEP).map(|own| ((e * experts::bytes(m, of) / 16) as u32, own)));
                    from += count;
                }
                let (hidden, outs) = (floats(&hidden(m.ff)), vec![0x7fc0_1234; PAIRS * m.latent]);
                let list = |wide: bool| {
                    let mut helping = vec![0xdead; words(PAIRS)];
                    by_expert::fill(&mut helping, columns.iter().copied(), if wide { by_expert::Laid::Wide } else { by_expert::Laid::Narrow });
                    helping
                };
                let by_16 = by_expert::down(m, of, by_expert::shape(weights));
                let mut want = Room::new(Pos::default(), [experts.clone(), list(false), hidden.clone(), outs.clone()]);
                want.twin(&by_16, by_expert::groups(m.latent, by_expert::SHAPE));
                let want = want.0.pop().unwrap();
                for gpu in [None, gpu.as_ref()].into_iter().take(1 + gpu.is_some() as usize) {
                    let run = |kernel: &Kernel, room: Vec<Vec<u32>>, groups: [u32; 3]| {
                        let mut twin = Room::new(Pos::default(), room);
                        match gpu {
                            None => twin.twin(kernel, groups),
                            Some(gpu) => {
                                let mut card = twin.clone();
                                twin.twin(kernel, groups);
                                card.card(gpu, kernel, groups);
                                assert!(card == twin, "{}: other words than its twin's", kernel.name);
                            }
                        }
                        twin.0.pop().unwrap()
                    };
                    let there = run(&rounds(m, PAIRS), vec![list(true), hidden.clone(), vec![0xdead_beef; bytes(m, PAIRS) / 4]], ROUNDS);
                    let some = run(&down(m, of, PAIRS), vec![experts.clone(), list(true), there, outs.clone()], groups(m));
                    let untouched = some.iter().filter(|w| **w == 0x7fc0_1234).count();
                    assert_eq!(untouched, (43 + 100 % 64 + 7 + 200 % 64) * m.latent, "pairs left to the other kernel");
                    let all = run(&by_16, vec![experts.clone(), list(true), hidden.clone(), some], by_expert::groups(m.latent, by_expert::SHAPE));
                    assert!(all == want, "{weights:?}, rows of {}: other outputs without the zeros", m.ff);
                }
            }
        }
    }

    #[test]
    fn the_texts_make_kernels() {
        for ff in [1024, 2048, 4096] {
            let m = moe(768, ff);
            text_is_sound(&rounds(m, PAIRS));
            PACKED.iter().filter(|w| takes(m, **w)).for_each(|&w| text_is_sound(&down(m, [w; 2], PAIRS)));
        }
        assert!(takes(Model::nano().moe, Weights::Kq(crate::kquants::Kq::Iq3xxs)) && !takes(Model::nano().moe, Weights::Mxfp4));
    }
}
