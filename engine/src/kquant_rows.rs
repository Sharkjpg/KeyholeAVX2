//! A long piece's K-quant experts by expert, a thread a row: the sums of
//! kquant_kernels::experts_many, bit for bit, without its workgroup's reduction.

use crate::kquant_kernels as kk;
use crate::kquants::Kq;

/// Rows a workgroup of `experts_rows` takes, a thread each.
pub const ROWS_A_GROUP: usize = 64;
/// Pairs a column of `experts_rows` takes: the engine's columns are of up to so many.
pub const ROW_PAIRS: usize = 16;

/// A long piece's experts by expert, as kquant_kernels::experts_many computes them: the same
/// bindings (columns, the layer's experts, x, y [pair][rows], xrow) and constants (ROWS, BLOCKS,
/// AT), columns of up to P pairs, dispatch (columns, ROWS / 64, 1).
///
/// experts_many gives a row of a pair 32 threads: thread j adds the row's units j, j + 32, ...
/// in order, a unit's 8 vec4 in order (DOT4), and the 32 sums are added in a tree through
/// workgroup memory (j and j + 16, then those and the ones 8 on, 4, 2, 1). Its workgroup holds 4
/// rows by 6 pairs a half, so a unit's decoding serves 6 pairs, and the tree takes 24 sums
/// through 5 rounds of workgroup memory; for a down of 512 inputs (16 units a row) half of its
/// threads have no unit. Here a thread takes a row for P pairs: it adds the units of j for each
/// j in the tree's order (0, 16, 8, 24, 4, ...: j's 5 bits reversed), each unit decoded once for
/// the P pairs and each pair's input read at an address that is the same in every thread, and
/// it adds the 32 sums as it goes, a sum of each level held until its sibling comes: the same
/// sums of the same terms in the same order, so the same bits. Each of those additions passes
/// its bits through an OR with the column's last word (0, which the compiler cannot know), so
/// that the compiler makes them in the order written (unbarred, the card's compiler reordered a
/// sum of four in registers: long_scores.rs).
const ROWS_KERNEL: &str = r#"
override ROWS: u32;    // rows of the matrix, a multiple of 64
override BLOCKS: u32;  // blocks of 256 weights in a row
override AT: u32;      // the matrix's vec4 in its expert (0 gate, `Layout::gate` up, twice that down)

@group(0) @binding(0) var<storage, read> columns: array<vec4<u32>>;  // [column]: its expert's first vec4 in w, its first pair, its pairs, 0
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<f32>>;        // [row of x][BLOCKS * 64]
@group(0) @binding(3) var<storage, read_write> y: array<f32>;        // [pair][ROWS]
@group(0) @binding(4) var<storage, read> xrow: array<u32>;           // [pair]: its row of x

// a + b, its bits through an OR with `zero` (0): made where it is written.
fn add(a: f32, b: f32, zero: u32) -> f32 {
    return bitcast<f32>(bitcast<u32>(a + b) | zero);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    // A column's tiles of rows one after another, so that its inputs are read from the cache.
    let tiles = ROWS / 64u;
    let id = group.x + groups.x * group.y;
    let column = columns[id / tiles];
    let row = id % tiles * 64u + lane;
    let m = column.x + AT;
    let first = column.y;
    let n = column.z;
    let zero = column.w;
#FIRST
    for (var k = 0u; k < 32u; k++) {
        let j = reverseBits(k) >> 27u;
#CLEAR
        for (var u = j; u < BLOCKS * 8u; u += 32u) {
            let q = unit(m, ROWS, BLOCKS, row, u);
#UNIT
        }
        if ((k & 1u) == 0u) {
#LEVEL0
        } else {
#ADD0
            if ((k & 2u) == 0u) {
#LEVEL1
            } else {
#ADD1
                if ((k & 4u) == 0u) {
#LEVEL2
                } else {
#ADD2
                    if ((k & 8u) == 0u) {
#LEVEL3
                    } else {
#ADD3
                        if ((k & 16u) == 0u) {
#LEVEL4
                        } else {
#ADD4
                        }
                    }
                }
            }
        }
    }
#WRITE
}
"#;

/// The kernel for a matrix in `kq`, columns of up to `pairs` pairs.
pub fn experts_rows(kq: Kq, pairs: usize) -> String {
    let each = |line: &dyn Fn(usize) -> String| -> String { (0..pairs).map(line).collect() };
    let first = each(&|t| format!("    let xb{t} = xrow[first + min({t}u, n - 1u)] * BLOCKS * 64u;\n    var p{t} = 0.0;\n    var c{t} = 0.0;\n    var a0_{t} = 0.0;\n    var a1_{t} = 0.0;\n    var a2_{t} = 0.0;\n    var a3_{t} = 0.0;\n    var a4_{t} = 0.0;\n    var f{t} = 0.0;\n"));
    let clear = each(&|t| format!("        p{t} = 0.0;\n"));
    let unit: String = (0..8).map(|v| format!("            {{\n                let wv = weights(q, {v}u);\n{}            }}\n", each(&|t| format!("                p{t} = dot4(wv, x[xb{t} + place(u, {v}u)], p{t});\n")))).collect();
    // Level 0 holds the unit sums of an even k; each odd k adds its own to it, and the sum goes up
    // a level for each further low bit of k that is 1.
    let indent = |depth: usize| " ".repeat(12 + 4 * depth);
    let level = |l: usize| -> String { each(&|t| format!("{}a{l}_{t} = {};\n", indent(l), if l == 0 { format!("p{t}") } else { format!("c{t}") })) };
    let adds = |l: usize| -> String {
        let to = if l == 4 { "f" } else { "c" };
        each(&|t| format!("{}{to}{t} = add(a{l}_{t}, {}, zero);\n", indent(l), if l == 0 { format!("p{t}") } else { format!("c{t}") }))
    };
    let write = each(&|t| format!("    if ({t}u < n) {{\n        y[(first + {t}u) * ROWS + row] = f{t};\n    }}\n"));
    let mut text = ROWS_KERNEL.replace("#FIRST\n", &first).replace("#CLEAR\n", &clear).replace("#UNIT\n", &unit).replace("#WRITE\n", &write);
    for l in 0..5 {
        text = text.replace(&format!("#LEVEL{l}\n"), &level(l)).replace(&format!("#ADD{l}\n"), &adds(l));
    }
    kk::with_decode(kq, &text)
}

/// Workgroups of `experts_rows` in y and z for a matrix of `rows` rows (x: the columns).
pub fn rows_tiles(rows: usize) -> [u32; 2] {
    [(rows / ROWS_A_GROUP) as u32, 1]
}
