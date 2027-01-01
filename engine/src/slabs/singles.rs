//! The products on a card that has no instruction for four signed bytes at once, as a Radeon RX Vega or RX 5000 (`on`): one weight at a time, in 32-bit
//! floats, which every card multiplies and adds at its full speed. Whole numbers may cost four times that where a driver does not see that they are short.
//!
//! **The same sums, so the same bits.** An input is a whole number of 16 bits (`super::fix`) or of 8 (`coarse::fix`), and a weight one of 8 at the most. A
//! float holds every whole number up to 2^24, so the products of as many quads as `at_once` says add up to what they are. Two such sums of a group are
//! added as floats, which rounds once, as the whole number's way into a float does; more of them as whole numbers.

use super::*;
use std::sync::OnceLock;

/// What each half-block has of 16 positions here: elements of 64 bytes, a power of two. First the numbers as floats, [4 pieces of 32][16 positions][2], and
/// behind them, in the same order, what `super::fix` or `coarse::fix` has behind its own.
pub(super) const ELEMENTS: usize = 256;
pub(super) const NUMBERS: usize = 4 * SIDE * 2;

static ON: OnceLock<bool> = OnceLock::new();

/// Asks the card, once, before its kernels are written. KEYHOLE_DOTS=0 or 1 says it for any card.
pub fn ask(gpu: &crate::gpu::Gpu) {
    let _ = ON.get_or_init(|| said().unwrap_or_else(|| !gpu.dots_in_one()));
}

fn said() -> Option<bool> {
    std::env::var("KEYHOLE_DOTS").ok().and_then(|v| match v.as_str() {
        "0" => Some(true),
        "1" => Some(false),
        _ => None,
    })
}

#[cfg(test)]
thread_local! {
    /// For a test that makes the kernels both ways.
    pub(super) static WAY: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the products go so: what `ask` found; on no card, what KEYHOLE_DOTS says, or no.
pub(super) fn on() -> bool {
    #[cfg(test)]
    if let Some(way) = WAY.get() {
        return way;
    }
    *ON.get_or_init(|| said().unwrap_or(false))
}

/// How many of a run's positions a workgroup of `few` takes: 16 at the most here. Their numbers stream through the card's scalar cache of 16 KB, which 32 of them fill with one half-block.
pub fn together(positions: usize) -> usize {
    if on() { positions.min(SIDE) } else { positions }
}

/// The statements by which a thread of `fix` leaves its four numbers `n`, the `quad`-th four of half-block `here` and the `row`-th of 16 positions. A 0 is
/// written as such: Mesa's driver makes one rounding of the way to an integer and back, which leaves -0 for what lies between -0.5 and 0.
pub(super) const LEAVES: &str = "    let f = select(bitcast<vec4<u32>>(vec4<f32>(n)), vec4<u32>(0u), n == vec4<i32>(0));
    let at = here + ((quad >> 3u) * 16u + row) * 32u + 4u * (quad & 7u);
    y[at] = f.x;
    y[at + 1u] = f.y;
    y[at + 2u] = f.z;
    y[at + 3u] = f.w;
";

/// Where number `j` of position `t` stands among the words.
fn at(cols: usize, t: usize, j: usize) -> usize {
    let (h, piece, i) = (j / HALF, j % HALF / 32, j % 32);
    ((t / SIDE * (cols / HALF) + h) * ELEMENTS + (piece * SIDE + t % SIDE) * 2) * 16 + i
}

/// The same for the twins: a position's numbers from `first` on, and one of them back.
pub(super) fn leave(cols: usize, y: &mut [u32], t: usize, first: usize, n: &[i32]) {
    n.iter().enumerate().for_each(|(i, n)| y[at(cols, t, first + i)] = (*n as f32).to_bits());
}

pub(super) fn number(cols: usize, y: &[u32], t: usize, j: usize) -> i32 {
    f32::from_bits(y[at(cols, t, j)]) as i32
}

/// The greatest size that a byte of a packing has, and what all of them are multiples of.
fn sizes(weights: Weights) -> (usize, usize) {
    match Form::of(weights).quads {
        Quads::Signed => (62, 1),
        Quads::Coded { .. } if weights == Weights::Kq(Kq::Iq3s) => (15, 1),
        Quads::Coded { .. } => (43, 1),
        Quads::Moved { .. } => (18, 2),
        Quads::Pairs => (127, 1),
        Quads::Planes { bits, up: 0 } if bits.iter().sum::<usize>() < 8 => ((1 << bits.iter().sum::<usize>()) - 1, 1),
        Quads::Planes { up, .. } => (128, 1 << up),
        Quads::Bf16 => panic!("{weights} takes floats"),
    }
}

/// Quads of a group whose products with inputs of `greatest` at the most a float adds up without rounding.
fn at_once(weights: Weights, greatest: usize) -> usize {
    let (most, grain) = sizes(weights);
    ((grain << 24) / (4 * most * greatest)).min(Form::of(weights).group / 4)
}

/// A word's four signed bytes as floats, and four products added to a sum.
pub(super) const SINGLES: &str = "
fn bytes_(word: u32) -> vec4<f32> { return vec4<f32>(bitcast<vec4<i32>>(vec4<u32>(word << 24u, word << 16u, word << 8u, word)) >> vec4<u32>(24u)); }
fn singles_(w: vec4<f32>, x: vec4<f32>, sum: f32) -> f32 { return fma(w.w, x.w, fma(w.z, x.z, fma(w.y, x.y, fma(w.x, x.x, sum)))); }
";

/// `super::half_block`, and with `rounded` `coarse::half_block`, for these inputs.
pub(super) fn half_block(weights: Weights, form: &Form, cols: usize, positions: usize, deep: usize, rounded: bool) -> String {
    let slabs = |line: &dyn Fn(usize) -> String| (0..deep).map(line).collect::<String>();
    let each = |line: &dyn Fn(usize, usize) -> String| (0..positions).map(|p| slabs(&|s| line(p, s))).collect::<String>();
    let sides = positions.div_ceil(SIDE);
    let of = |name: &str, p: usize| format!("bitcast<f32>({name}{}.a{}.{})", p / SIDE, p % SIDE / 4, ["x", "y", "z", "w"][p % 4]);
    // The element that has 16 of a position's numbers.
    let element = |p: usize, piece: usize, half: usize| format!("x[here{} | {}u]", p / SIDE, (piece * SIDE + p % SIDE) * 2 + half);
    let mut b = "        let nothing = pp.count >> 20u;\n".to_string();
    b += &(0..sides).map(|i| format!("        let here{i} = ((h ^ nothing) + group.y * {}u + {}u) * {ELEMENTS}u;\n", positions / SIDE * (cols / HALF), i * (cols / HALF))).collect::<String>();
    let lines: Vec<String> = (0..positions).flat_map(|p| (0..8).map(move |i| element(p, i / 2, i % 2) + ".a0.x")).collect();
    b += &format!("        let nought = f32(({}) & nothing);\n", lines.join(" | "));
    b += &slabs(&|s| of_slab(&halves_text(form), s));
    let (groups, sums, quads) = (32 / form.group, takes_sums(weights), at_once(weights, if rounded { coarse::GREATEST } else { GREATEST as usize }));
    let [scales, sums_16, sums_32] = if rounded { coarse::BESIDE } else { [POWERS, SUMS_16, SUMS_32].map(|at| at - POWERS) }.map(|at| NUMBERS + at);
    if !rounded {
        b += &each(&|p, s| format!("        var b{p}_{s} = 0.0;\n"));
    }
    for piece in 0..4 {
        b += &format!("        if (pp.count < {}u) {{\n", 1_000_000 + piece);
        b += &slabs(&|s| {
            let text = (8 * piece..8 * piece + 8).map(|q| quad_text(form, q)).chain((piece * groups..(piece + 1) * groups).map(|g| group_text(weights, form, g)));
            of_slab(&text.chain((0..8).map(|v| format!("        let w{v} = bytes_(v{v});\n"))).collect::<String>(), s)
        });
        if rounded {
            b += &(0..sides).map(|i| format!("        let scale{i} = x[here{i} | {}u];\n", scales + piece)).collect::<String>();
        }
        if sums {
            let first = if form.group == 32 { sums_32 } else { sums_16 };
            b += &(piece * groups..(piece + 1) * groups).flat_map(|g| (0..sides).map(move |i| format!("        let sum{g}_{i} = x[here{i} | {}u];\n", first + g))).collect::<String>();
        }
        for p in 0..positions {
            // Always so too, for two positions: the numbers of one take 32 scalar registers of some hundred, and AMD's compiler would load those of all at once.
            if p % 2 == 0 {
                b += &format!("        if (pp.count < {}u) {{\n", 900_000 - p);
            }
            b += "        {\n";
            b += &(0..2).map(|half| format!("        let x{half} = {};\n", element(p, piece, half))).collect::<String>();
            for g in 0..groups {
                let (first, runs) = (g * 8 / groups, (8 / groups).div_ceil(quads));
                b += "        {\n";
                for r in 0..runs {
                    b += &slabs(&|s| format!("        var r{r}_{s} = nought;\n"));
                    for q in first + r * quads..(first + (r + 1) * quads).min(first + 8 / groups) {
                        b += &slabs(&|s| format!("        r{r}_{s} = singles_(w{q}_{s}, bitcast<vec4<f32>>(x{}.a{}), r{r}_{s});\n", q / 4, q % 4));
                    }
                }
                let whole = |s: usize| match runs {
                    1 => format!("r0_{s}"),
                    2 => format!("(r0_{s} + r1_{s})"),
                    _ => format!("f32({})", (0..runs).map(|r| format!("i32(r{r}_{s})")).collect::<Vec<_>>().join(" + ")),
                };
                let g = piece * groups + g;
                let (to, by) = if rounded { ("s", format!(" * {}", of("scale", p))) } else { ("b", String::new()) };
                b += &slabs(&|s| format!("        {to}{p}_{s} = fma({}{by}, f{g}_{s}, {to}{p}_{s});\n", whole(s)));
                if sums {
                    b += &slabs(&|s| format!("        {to}{p}_{s} = fma({}, -l{g}_{s}, {to}{p}_{s});\n", of(&format!("sum{g}_"), p)));
                }
                b += "        }\n";
            }
            b += if p % 2 == 1 || p + 1 == positions { "        }\n        }\n" } else { "        }\n" };
        }
        b += "        }\n";
    }
    if rounded {
        return b;
    }
    b += &(0..sides).map(|i| format!("        let power{i} = x[here{i} | {scales}u];\n")).collect::<String>();
    b + &each(&|p, s| format!("        s{p}_{s} = fma(b{p}_{s}, {}, s{p}_{s});\n", of("power", p)))
}

#[cfg(test)]
mod tests {
    use super::super::tests::{ALL, made};
    use super::*;

    /// No byte of a packing is greater than `sizes` says or between its steps, and so many quads stay below what a float holds of whole numbers.
    #[test]
    fn a_float_holds_the_sums() {
        for weights in ALL.into_iter().filter(|w| whole_inputs(*w)) {
            let ((most, grain), cols) = (sizes(weights), 2048);
            let matrix = lay(weights, 64, cols, &made(weights, 64, cols, 9));
            let all: Vec<i32> = (0..64).flat_map(|r| row_bytes(weights, cols, &matrix, r)).flat_map(|half| half.of.iter().map(|&w| w as i32).collect::<Vec<_>>()).collect();
            assert!(all.iter().all(|w| w.unsigned_abs() as usize <= most && w % grain as i32 == 0), "{weights}");
            for greatest in [GREATEST as usize, coarse::GREATEST] {
                let quads = at_once(weights, greatest);
                assert!(quads > 0 && 4 * quads * most * greatest <= grain << 24, "{weights}: {quads}");
            }
        }
    }
}
