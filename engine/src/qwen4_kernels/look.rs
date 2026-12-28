//! The first look over the drafting head's list (crate::look): which of its tokens can be among a draft step's ten most
//! likely, by the rows of the head's output matrix along LOOK_DIRS directions in 4 bits, a sixth of the matrix's bytes; and
//! those tokens' logits from the matrix itself, whole. A draft is checked by the model, so nothing rests on what a look misses.

use super::*;

/// The directions a row has numbers of: the codes of 47 words of the row's 48, whose last is its scale.
pub const LOOK_DIRS: usize = 376;
/// Words of a row's first look.
pub const LOOK_WORDS: usize = 48;
/// Groups the list's rows are dealt to in turn, each a workgroup's, and lists of ten for TOP10's second round.
pub const LOOK_GROUPS: usize = PARTS;
/// The most of its rows a group computes whole.
const KEPT: usize = 64;
/// How far past its rows' mean a row's first score must be for that, in their deviations, in a group of `per` rows; where more
/// than KEPT are, FURTHER more, and once more, so that which rows a group takes depends on nothing but their scores. On 3,973
/// real draft steps of six replies, over a list of 32,808 tokens, a group took 34 on average and 58 at most, and the head's
/// most likely token was among them in 99.95%, in all 3,417 whose token the head gave half or more; on every second of the
/// steps over 65,576 tokens, 39 and 73, and 99.80% (99.88% of the sure ones).
fn past(per: usize) -> f32 {
    if per > 768 { 2.0 } else { 1.6 }
}
const FURTHER: f32 = 0.4;

/// The rows of a list of up to `rows` that a group has at most.
pub fn look_rows(rows: usize) -> usize {
    rows.div_ceil(LOOK_GROUPS)
}

/// Where the row of the list's place `p` lies among the first looks' rows: a group's one after another.
pub fn look_slot(p: usize, rows: usize) -> usize {
    p % LOOK_GROUPS * look_rows(rows) + p / LOOK_GROUPS
}

/// The threads a group has: one for each of its rows, on a card that allows as many; else each takes several rows in turn.
fn threads(rows: usize, most: usize) -> usize {
    look_rows(rows).next_multiple_of(64).min(most / 64 * 64)
}

/// Into how many parts a row computed whole is dealt, for rows of `d`: each a subgroup's of 64 threads or two's, of eight blocks
/// or a multiple. None where a group has too few threads.
fn parts(d: usize, rows: usize, most: usize) -> Option<usize> {
    [8usize, 4].into_iter().find(|&p| threads(rows, most) >= p * KEPT && d % (p * 256) == 0)
}

/// Whether `look` serves a list of up to `rows` rows of `d` weights in workgroups of at most `most` threads (and of 16 KB).
pub fn looks(d: usize, rows: usize, most: usize) -> bool {
    parts(d, rows, most).is_some() && look_rows(rows) <= 2048
}

/// A draft step's first look and TOP10's first round in one, for a list of up to `rows` tokens (`list` says how many) of rows
/// of `d` weights in Q8_0 with `q8`, else in Q4_0, in workgroups of at most `most` threads: each group's ten largest logits, in
/// TOP10's order. Dispatch (LOOK_GROUPS, 1).
pub fn look(q8: bool, d: usize, rows: usize, most: usize) -> String {
    let (per, blocks, group) = (look_rows(rows), d / 32, threads(rows, most));
    let (times, parts) = (per.div_ceil(group), parts(d, rows, most).expect("a list and a group that a look serves"));
    let own = blocks / parts; // of a row computed whole, a thread's
    // The 47 words of a row's codes, eight directions each.
    let codes: String = (0..12).map(|b| format!("            let c{b} = first[at + {b}u];\n")).collect();
    let along: String = (0..LOOK_DIRS / 8)
        .map(|j| {
            let word = format!("c{}[{}u]", j / 4, j % 4);
            format!("            acc = dot4(vec4<f32>(unpack4xU8(({word} & 0x0f0f0f0fu) | zero)), z[{}u], acc);\n            acc = dot4(vec4<f32>(unpack4xU8((({word} >> 4u) & 0x0f0f0f0fu) | zero)), z[{}u], acc);\n", 2 * j, 2 * j + 1)
        })
        .collect();
    let whole: String = {
        let wide = if q8 { 2 } else { 1 };
        let mut text: String = (0..own * wide).map(|b| format!("            let q{b} = w[(row + first_block) * {wide}u + {b}u];\n")).collect();
        let scales = rows * blocks * wide; // vec4 of codes before the scales, eight blocks' a vec4
        text += &(0..own.div_ceil(8)).map(|b| format!("            let d{b} = w[{scales}u + (row + first_block) / 8u + {b}u];\n")).collect::<String>();
        for b in 0..own {
            text += "            {\n                var s = 0.0;\n";
            for v in 0..8 {
                let weights = match q8 {
                    true => format!("vec4<f32>(unpack4xI8(q{}[{}u]))", 2 * b + v / 4, v % 4),
                    false if v < 4 => format!("(vec4<f32>(unpack4xU8((q{b}[{v}u] & 0x0f0f0f0fu) | zero)) - 8.0)"),
                    false => format!("(vec4<f32>(unpack4xU8(((q{b}[{}u] >> 4u) & 0x0f0f0f0fu) | zero)) - 8.0)", v - 4),
                };
                text += &format!("                s = dot4({weights}, h[(first_block + {b}u) * 8u + {v}u], s);\n");
            }
            text += &format!("                logit = fma(s, unpack2x16float(d{}[{}u])[{}u], logit);\n            }}\n", b / 8, b % 8 / 2, b % 2);
        }
        text
    };
    let others: String = (1..parts).map(|p| format!(" + held[{}u + c]", (p - 1) * KEPT)).collect();
    let source = format!(
        r#"
const PER = {per}u;       // rows a group at most
const BLOCKS = {blocks}u;
const KEPT = {KEPT}u;
const K = 10u;
const NONE = {rows}u;      // TOP10's place of no token

@group(0) @binding(0) var<storage, read> z: array<vec4<f32>>;       // h along the directions; then eight times their sum
@group(0) @binding(1) var<storage, read> first: array<vec4<u32>>;   // [slot][12]: a row's codes, and its scale
@group(0) @binding(2) var<storage, read> w: array<vec4<u32>>;       // the list's matrix
@group(0) @binding(3) var<storage, read> h: array<vec4<f32>>;       // [D / 4]
@group(0) @binding(4) var<storage, read_write> part: array<u32>;    // [groups][K][2]: a logit's bits, its place
@group(0) @binding(5) var<storage, read> list: array<u32>;          // the list's length

var<workgroup> scores: array<f32, {room}>;
var<workgroup> sums: array<atomic<i32>, 2>; // of the scores, times 256, and of their squares, times 16
var<workgroup> found: array<atomic<u32>, 3>; // rows past the mean by the least that serves, by FURTHER more, and by twice that
var<workgroup> kept: array<array<u32, KEPT>, 3>; // their places
var<workgroup> held: array<f32, {held}>;    // the sums of their parts but the first
var<workgroup> vals: array<f32, KEPT>;      // their logits
var<workgroup> places: array<u32, KEPT>;    // and places

@compute @workgroup_size({group})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let g = group.x;
    let count = list[0];
    let zero = count >> 24u; // 0
    let eights = z[{last}u].x;
    let mine = (count + {less}u - g) / {LOOK_GROUPS}u; // the group's rows
    // Each row's score along the directions.
    var sum = 0.0;
    var squares = 0.0;
    for (var m = 0u; m < {times}u; m++) {{
        let k = lane + {group}u * m;
        if (k < mine) {{
            let at = (g * PER + k) * 12u;
{codes}            var acc = 0.0;
{along}            let score = (acc - eights) * bitcast<f32>(c11.w);
            scores[k] = score;
            sum += score;
            squares += score * score;
        }}
    }}
    atomicAdd(&sums[0], i32(sum * 256.0));
    atomicAdd(&sums[1], i32(squares * 16.0));
    workgroupBarrier();
    // The rows well past the others'.
    let mean = f32(atomicLoad(&sums[0])) / 256.0 / f32(mine);
    let deviation = sqrt(max(f32(atomicLoad(&sums[1])) / 16.0 / f32(mine) - mean * mean, 0.0));
    for (var m = 0u; m < {times}u; m++) {{
        let k = lane + {group}u * m;
        if (k < mine) {{
            let far = scores[k] - mean - {past:?} * deviation;
            if (far >= 0.0) {{
                let band = select(0u, select(1u, 2u, far >= {twice:?} * deviation), far >= {FURTHER:?} * deviation);
                let i = atomicAdd(&found[band], 1u);
                if (i < KEPT) {{
                    kept[band][i] = k * {LOOK_GROUPS}u + g;
                }}
            }}
        }}
    }}
    workgroupBarrier();
    // The furthest first, and the nearer ones where there is room for all of them, or fewer than ten so far.
    let n2 = min(atomicLoad(&found[2]), KEPT);
    let n1 = atomicLoad(&found[1]);
    let to1 = select(n2, min(n2 + n1, KEPT), n2 + n1 <= KEPT || n2 < K);
    let n0 = atomicLoad(&found[0]);
    let n = select(to1, min(to1 + n0, KEPT), n2 + n1 + n0 <= KEPT || to1 < K);
    // Those rows' logits, a thread a row, a part of the row a subgroup: h is then the same for its threads.
    let own = lane / KEPT;
    let c = lane % KEPT;
    let band = select(0u, select(1u, 2u, c < n2), c < to1);
    let place = kept[band][c - select(to1, select(n2, 0u, c < n2), c < to1)];
    let row = place * BLOCKS;
    var logit = 0.0;
    for (var p = 0u; p < {parts}u; p++) {{
        if ((own ^ p) == zero && c < n) {{
            let first_block = p * {own}u;
{whole}        }}
    }}
    if (own > 0u && own < {parts}u) {{
        held[(own - 1u) * KEPT + c] = logit;
    }}
    workgroupBarrier();
    if (own == 0u) {{
        logit = logit{others};
        vals[c] = logit;
        places[c] = place;
    }}
    workgroupBarrier();
    // Each one's rank among them; the ten first are the group's list, in order.
    if (own == 0u && c < n) {{
        var rank = 0u;
        for (var i = 0u; i < n; i++) {{
            let v = vals[i];
            rank += select(0u, 1u, v > logit || (v == logit && places[i] < place));
        }}
        if (rank < K) {{
            part[(g * K + rank) * 2u] = bitcast<u32>(logit);
            part[(g * K + rank) * 2u + 1u] = place;
        }}
    }}
    if (lane < K && lane >= n) {{
        part[(g * K + lane) * 2u] = 0xff800000u;
        part[(g * K + lane) * 2u + 1u] = NONE;
    }}
}}
"#,
        room = group * times,
        held = (parts - 1) * KEPT,
        last = LOOK_DIRS / 4,
        past = past(per),
        twice = 2.0 * FURTHER,
        less = LOOK_GROUPS - 1,
    );
    [DOT4, &source].concat()
}
