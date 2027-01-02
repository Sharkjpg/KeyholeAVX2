//! The products of a long prompt that is read faster and not exactly (KEYHOLE_READ16=1): an input is one signed byte, rounded to a 127th of the greatest
//! of its 32 neighbours, where `slabs::fix` makes two bytes of it. So four weights take one product of four bytes and not two, and half of the memory
//! that a run's inputs pass through.
//!
//! The order of the sums is `slabs`' own but for the scales: each group of 32 inputs has its own, taken into the group's sum, so that a half-block has
//! no sum of its own: a quarter is s = fma(f32(sum of the group) * scale, factor, s), group after group. The same bits in every run, on the card and in the
//! twins; other bits than the exact products have.

use super::*;
use crate::functions::{self, hex, recip};

/// What each half-block has of 16 positions: elements of 64 bytes. First the numbers, [4 groups of 32][8 pairs of positions], a position after the other;
/// then a group's scale of 16 positions, [4]; and the sums of 16 numbers, scaled, [8], and of 32, [4].
const ELEMENTS: usize = 64;
const SCALES: usize = 32;
const SUMS_16: usize = 36;
const SUMS_32: usize = 44;
/// The places of these three behind the first.
pub(super) const BESIDE: [usize; 3] = [0, SUMS_16 - SCALES, SUMS_32 - SCALES];
/// The greatest number that an input becomes.
pub(super) const GREATEST: usize = 127;
/// Under the greatest of 32 numbers: they may all be nought.
const LEAST: f32 = 1e-30;
const STEP: f32 = 1.0 / 127.0;

/// Bytes of a product's inputs as `fix` leaves them.
pub fn fixed_bytes(cols: usize, positions: usize) -> usize {
    positions.div_ceil(SIDE) * (cols / HALF) * if singles::on() { singles::ELEMENTS } else { ELEMENTS } * 64
}

/// Word `i` of element `e` of half-block `h`, which has so many, for the side of position `t`.
fn at(elements: usize, cols: usize, t: usize, h: usize, e: usize, i: usize) -> usize {
    ((t / SIDE * (cols / HALF) + h) * elements + e) * 16 + i
}

/// The elements of a half-block, and those of a group's scales and of the sums of 16 and of 32.
fn places(singles: bool) -> (usize, [usize; 3]) {
    if singles { (singles::ELEMENTS, BESIDE.map(|at| singles::NUMBERS + at)) } else { (ELEMENTS, [SCALES, SUMS_16, SUMS_32]) }
}

/// As `slabs::fix`, with its bindings and its workgroups.
pub fn fix(cols: usize) -> Kernel {
    let (least, step, singles) = (hex(LEAST), hex(STEP), singles::on());
    let (elements, [scales, sums_16, sums_32]) = places(singles);
    let leaves = if singles {
        singles::LEAVES
    } else {
        "    y[here + ((quad >> 3u) * 8u + row / 2u) * 16u + (row & 1u) * 8u + (quad & 7u)] = b.x | (b.y << 8u) | (b.z << 16u) | (b.w << 24u);\n"
    };
    let text = [
        POS,
        &functions::wgsl(),
        &format!(
            "
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> y: array<u32>;
var<workgroup> most: array<atomic<u32>, 8>;
var<workgroup> added: array<atomic<i32>, 16>;

fn greatest(eight: u32) -> f32 {{ return max(bitcast<f32>(atomicLoad(&most[eight])), {least}); }}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {{
    if (thread < 8u) {{
        atomicStore(&most[thread], 0u);
    }}
    if (thread < 16u) {{
        atomicStore(&added[thread], 0);
    }}
    workgroupBarrier();
    // Two half-blocks a group, four numbers a thread.
    let two = thread >> 5u;
    let quad = thread & 31u;
    let mine = 4u * two + (quad >> 3u);
    let h = 2u * group.x + two;
    let v = x[group.y * {}u + 32u * h + quad];
    let a = bitcast<vec4<u32>>(abs(v));
    atomicMax(&most[mine], max(max(a.x, a.y), max(a.z, a.w)));
    workgroupBarrier();
    let up = 127.0 * recip_(greatest(mine));
    let n = vec4<i32>(clamp(round(v * up), vec4<f32>(-127.0), vec4<f32>(127.0)));
    let b = vec4<u32>(n & vec4<i32>(255));
    let here = ((group.y / {SIDE}u) * {}u + h) * {}u;
    let row = group.y % {SIDE}u;
{leaves}    if ((quad & 7u) == 0u) {{
        y[here + ({scales}u + (quad >> 3u)) * 16u + row] = bitcast<u32>(greatest(mine) * {step});
    }}
    atomicAdd(&added[8u * two + (quad >> 2u)], n.x + n.y + n.z + n.w);
    workgroupBarrier();
    if (quad < 8u) {{
        y[here + ({sums_16}u + quad) * 16u + row] = bitcast<u32>(f32(atomicLoad(&added[8u * two + quad])) * (greatest(4u * two + quad / 2u) * {step}));
    }}
    if (quad < 4u) {{
        let sum = atomicLoad(&added[8u * two + 2u * quad]) + atomicLoad(&added[8u * two + 2u * quad + 1u]);
        y[here + ({sums_32}u + quad) * 16u + row] = bitcast<u32>(f32(sum) * (greatest(4u * two + quad) * {step}));
    }}
}}
",
            cols / 4,
            cols / HALF,
            elements * 16
        ),
    ]
    .concat();
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        let x = b.f32s(1);
        // Safety: this call alone writes y.
        let y = unsafe { b.u32s_mut(2, 0..fixed_bytes(cols, b.pos().count as usize) / 4) };
        for (t, x) in x.chunks_exact(cols).take(b.pos().count as usize).enumerate() {
            for (g, x) in x.chunks_exact(32).enumerate() {
                let (h, piece, row) = (g / 4, g % 4, t % SIDE);
                let most = f32::from_bits(x.iter().map(|v| v.abs().to_bits()).max().unwrap()).max(LEAST);
                let (up, down) = (127.0 * recip(most), most * STEP);
                let n: Vec<i32> = x.iter().map(|v| (v * up).round_ties_even().clamp(-127.0, 127.0) as i32).collect();
                let at = |e: usize, i: usize| at(elements, cols, t, h, e, i);
                if singles {
                    singles::leave(cols, y, t, 32 * g, &n);
                }
                for (q, n) in n.chunks_exact(4).enumerate().filter(|_| !singles) {
                    y[at(piece * 8 + row / 2, row % 2 * 8 + q)] = n.iter().enumerate().map(|(k, n)| (*n as u8 as u32) << (8 * k)).sum();
                }
                y[at(scales + piece, row)] = down.to_bits();
                for (i, n) in n.chunks_exact(16).enumerate() {
                    y[at(sums_16 + 2 * piece + i, row)] = (n.iter().sum::<i32>() as f32 * down).to_bits();
                }
                y[at(sums_32 + piece, row)] = (n.iter().sum::<i32>() as f32 * down).to_bits();
            }
        }
    });
    Kernel { name: format!("fix {cols} to bytes"), text, constants: vec![], access: vec![Access::Uniform, Access::Read, Access::Write], twin }
}

/// A position's inputs for a product's twin: its numbers and the scale of each 32.
pub(super) struct Coarse {
    x: Vec<i32>,
    scales: Vec<f32>,
}

pub(super) fn coarse(cols: usize, y: &[u32], t: usize, singles: bool) -> Coarse {
    let (row, (elements, [scales, ..])) = (t % SIDE, places(singles));
    let x = (0..cols).map(|j| {
        let (h, piece, q) = (j / HALF, j % HALF / 32, j % 32 / 4);
        if singles { singles::number(cols, y, t, j) } else { (y[at(elements, cols, t, h, piece * 8 + row / 2, row % 2 * 8 + q)] >> (8 * (j % 4))) as u8 as i8 as i32 }
    });
    Coarse { x: x.collect(), scales: (0..cols / 32).map(|g| f32::from_bits(y[at(elements, cols, t, g / 4, scales + g % 4, row)])).collect() }
}

/// A quarter's sum `s` with half-block `h` of a row and a position's inputs added to it.
pub(super) fn with_half(s: f32, weights: Weights, group: usize, w: &Bytes, input: &Coarse, h: usize) -> f32 {
    let groups = input.x[h * HALF..][..HALF].chunks_exact(group).zip(w.of.chunks_exact(group)).zip(&w.groups).enumerate();
    groups.fold(s, |s, (g, ((x, w), &(factor, least)))| {
        let scale = input.scales[4 * h + g * group / 32];
        let s = (w.iter().zip(x).map(|(w, x)| *w as i32 * x).sum::<i32>() as f32 * scale).mul_add(factor, s);
        if takes_sums(weights) { (x.iter().sum::<i32>() as f32 * scale).mul_add(-least, s) } else { s }
    })
}

/// `slabs::half_block` for these inputs.
pub(super) fn half_block(weights: Weights, form: &Form, cols: usize, positions: usize, deep: usize) -> String {
    let slabs = |line: &dyn Fn(usize) -> String| (0..deep).map(line).collect::<String>();
    let sides = positions.div_ceil(SIDE);
    let of = |name: &str, p: usize| format!("bitcast<f32>({name}{}.a{}.{})", p / SIDE, p % SIDE / 4, ["x", "y", "z", "w"][p % 4]);
    let mut b = "        let nothing = pp.count >> 20u;\n".to_string();
    b += &(0..sides).map(|i| format!("        let here{i} = ((h ^ nothing) + group.y * {}u + {}u) * {ELEMENTS}u;\n", positions / SIDE * (cols / HALF), i * (cols / HALF))).collect::<String>();
    // A word of each of the 64 lines of the inputs, asked for at once while the weights come, as `slabs::half_block` asks for them. Mesa's compiler has too few
    // scalar registers for so many beside the addresses: on an RX 6800 XT it moved a hundred of them out and back, 12% of the time. So elsewhere than on Windows
    // a word of the first and third pieces alone. AMD's own compiler there has room for all, and with so few an RX 7900 GRE takes 215 us in place of 188.
    let lines: Vec<String> = if cfg!(windows) {
        (0..positions).step_by(2).flat_map(|p| (0..4).map(move |piece| format!("x[here{} | {}u].a0.x", p / SIDE, piece * 8 + p % SIDE / 2))).collect()
    } else {
        (0..sides).flat_map(|i| [0, 16].map(|at| format!("x[here{i} | {at}u].a0.x"))).collect()
    };
    b += &format!("        let nought = i32(({}) & nothing);\n", lines.join(" | "));
    b += &slabs(&|s| of_slab(&halves_text(form), s));
    let (groups, sums) = (32 / form.group, takes_sums(weights));
    for piece in 0..4 {
        b += &format!("        if (pp.count < {}u) {{\n", 1_000_000 + piece);
        b += &slabs(&|s| {
            let text = (8 * piece..8 * piece + 8).map(|q| quad_text(form, q)).chain((piece * groups..(piece + 1) * groups).map(|g| group_text(weights, form, g))).collect::<String>();
            of_slab(&text, s)
        });
        b += &(0..sides).map(|i| format!("        let scale{i} = x[here{i} | {}u];\n", SCALES + piece)).collect::<String>();
        if sums {
            let first = if form.group == 32 { SUMS_32 } else { SUMS_16 };
            b += &(piece * groups..(piece + 1) * groups).flat_map(|g| (0..sides).map(move |i| format!("        let sum{g}_{i} = x[here{i} | {}u];\n", first + g))).collect::<String>();
        }
        for p in 0..positions {
            b += &format!("        {{\n        let xx = x[here{} | {}u];\n", p / SIDE, piece * 8 + p % SIDE / 2);
            for g in 0..groups {
                b += "        {\n";
                b += &slabs(&|s| format!("        var l_{s} = nought;\n"));
                for q in g * 8 / groups..(g + 1) * 8 / groups {
                    let word = p % 2 * 8 + q;
                    b += &slabs(&|s| format!("        l_{s} = sdot4_(v{q}_{s}, xx.a{}.{}, l_{s});\n", word / 4, ["x", "y", "z", "w"][word % 4]));
                }
                let g = piece * groups + g;
                b += &slabs(&|s| format!("        s{p}_{s} = fma(f32(l_{s}) * {}, f{g}_{s}, s{p}_{s});\n", of("scale", p)));
                if sums {
                    b += &slabs(&|s| format!("        s{p}_{s} = fma({}, -l{g}_{s}, s{p}_{s});\n", of(&format!("sum{g}_"), p)));
                }
                b += "        }\n";
            }
            b += "        }\n";
        }
        b += "        }\n";
    }
    b
}
