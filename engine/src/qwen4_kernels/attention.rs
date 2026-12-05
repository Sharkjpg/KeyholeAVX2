//! The attention (section 7): the queries and keys before it (`prep`), the attention itself
//! (`attend`, and the `attend_*` kernels that take a position's scores in segments), and
//! keys and values in 16 bits (`kv16`).

use super::*;

/// Before the attention (section 7): each query head's query normed and turned by RoPE on its
/// first 2 HALF dims, each key head's key the same and filed in the cache at its position,
/// each value head's value filed as it is. Workgroups (head, position): heads 0 to HEADS - 1
/// the queries, then KV the keys, then KV the values; 256 threads, one per dimension.
/// Dispatch (HEADS + 2 KV, count).
const PREP: &str = r#"
override HEADS: u32;
override KV: u32;
override EPS: f32;
const DIM = 256u;
const HALF = 32u;   // RoPE turns dims i and i + HALF together, for i < HALF

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;            // [position][HEADS][query DIM, gate DIM], then [KV][DIM] keys, [KV][DIM] values
@group(0) @binding(2) var<storage, read> qnorm: array<f32>;          // [DIM]
@group(0) @binding(3) var<storage, read> knorm: array<f32>;          // [DIM]
@group(0) @binding(4) var<storage, read> rope: array<f32>;           // [position][HALF cosines, HALF sines]
@group(0) @binding(5) var<storage, read_write> q: array<f32>;        // [position][HEADS][DIM]
@group(0) @binding(6) var<storage, read_write> keys: array<f32>;     // [position in the context][KV][DIM]
@group(0) @binding(7) var<storage, read_write> values: array<f32>;

var<workgroup> normed: array<f32, 256>;

@compute @workgroup_size(WIDE)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let head = group.x;
    let at = group.y;
    let pos = pp.pos + at;
    let row = at * (2u * HEADS + 2u * KV) * DIM;
    if (head >= HEADS + KV) {
        let r = head - HEADS - KV;
        values[(pos * KV + r) * DIM + t] = qkv[row + (2u * HEADS + KV + r) * DIM + t];
        return;
    }
    let key = head >= HEADS;
    let v = qkv[row + select(2u * head, 2u * HEADS + head - HEADS, key) * DIM + t];
    wide[t] = v * v;
    fold(t, false);
    normed[t] = v * inverseSqrt(wide[0] / f32(DIM) + EPS) * select(qnorm[t], knorm[t], key);
    workgroupBarrier();
    var o = normed[t];
    if (t < 2u * HALF) {
        // (q cos) + (rotate_half(q) sin), as transformers turns the first 2 HALF dims
        let c = rope[pos * 2u * HALF + t % HALF];
        let s = rope[pos * 2u * HALF + HALF + t % HALF];
        let other = normed[(t + HALF) % (2u * HALF)];
        o = normed[t] * c + select(-other, other, t >= HALF) * s;
    }
    if (key) {
        keys[(pos * KV + head - HEADS) * DIM + t] = o;
    } else {
        q[(at * HEADS + head) * DIM + t] = o;
    }
}
"#;

pub fn prep() -> String {
    [POS, FOLD, PREP].concat()
}

/// The attention of one query head of one position per workgroup over the positions its
/// indexer selects (section 7), gated: o = softmax(q k / 16) v ⊙ σ(gate). While a position sees
/// no more complete blocks of 4 than the indexer keeps (BUDGET: up to position 2,050 in the
/// file), that is every position up to its own; past it, the blocks IDX_SELECT chose, in
/// order, then the tail of its own incomplete block. kernels::ATTEND_B's way without the sink.
/// Each score is computed once and kept in workgroup memory (MOST of them: 8 KB at the file's
/// budget) by the thread that reads it again; each numerator's place in the context is put
/// beside it, and a thread loads eight values before it adds them, in the order it always
/// did. (Computed three times over, and each value waited for before the next was asked for,
/// the attention took 2.8 ms of a step at 2,000 positions and 3.6 at 10,000: 0.8 and 0.9 now,
/// the same bits; results/qwen-kernels.md.) Dispatch (HEADS, count).
// shortcut: one workgroup per head and position, 24 for a step; split a head's positions over several workgroups if the attention shows again.
const ATTEND: &str = r#"
override HEADS: u32;
override KV: u32;
override BUDGET: u32;   // complete blocks of 4 the indexer keeps
const D4 = 64u;   // a head's 256 dims, four at a time

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;          // [position][HEADS][DIM]
@group(0) @binding(2) var<storage, read> keys: array<vec4<f32>>;       // [position in the context][KV][DIM]
@group(0) @binding(3) var<storage, read> values: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> qkv: array<vec4<f32>>;        // [position][HEADS][query DIM, gate DIM], ...: for the gates
@group(0) @binding(5) var<storage, read_write> att: array<vec4<f32>>;  // [position][HEADS][DIM]
@group(0) @binding(6) var<storage, read> chosen: array<u32>;           // [position][BUDGET]: the blocks IDX_SELECT chose, in order
@group(0) @binding(7) var<storage, read> scores: array<f32>;           // [position < SHORT][HEADS][MOST]: ATT_SCORES's
override SHORT: u32;   // most positions `scores` has room for

var<workgroup> sums: array<vec4<f32>, 256>;
var<workgroup> numer: array<f32, 256>;
var<workgroup> whence: array<u32, 256>;   // the numerators' places in the context
override MOST: u32 = 4u * BUDGET + 3u;    // positions a query reads at most
var<workgroup> kept: array<f32, MOST>;    // [i]: the i-th score, written and read by thread i % WIDE
THE_SCORE_FUNCTIONS
@compute @workgroup_size(WIDE)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let head = group.x;
    let at = group.y;
    let p = pp.pos + at;
    let blocks = (p + 1u) / 4u; // complete blocks the position sees
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    let qa = (at * HEADS + head) * D4;
    let kv = (head / (HEADS / KV)) * D4; // the head's key and value at position 0
    var top = -3.0e38;
    for (var i = lane; i < n; i += WIDE) {
        if (pp.count > SHORT) {
            kept[i] = score(qa, kv, place(at, i, sparse, blocks));
        } else {
            kept[i] = scores[(at * HEADS + head) * MOST + i];
        }
        top = max(top, kept[i]);
    }
    wide[lane] = top;
    fold(lane, true);
    top = wide[0];
    workgroupBarrier(); // all have read wide[0] before it is written again

    var sum = 0.0;
    for (var i = lane; i < n; i += WIDE) {
        sum += exp(kept[i] - top);
    }
    wide[lane] = sum;
    fold(lane, false);

    let d = lane % D4;
    let s = WIDE / D4; // a thread adds every s-th position
    var acc = vec4<f32>(0.0);
    for (var c = 0u; c < n; c += WIDE) {
        workgroupBarrier(); // the numerators before are used up
        if (c + lane < n) {
            numer[lane] = exp(kept[c + lane] - top);
            whence[lane] = place(at, c + lane, sparse, blocks);
        }
        workgroupBarrier();
        let m = min(WIDE, n - c);
        var i = lane / D4;
        for (; i + 7u * s < m; i += 8u * s) {
            let v0 = values[kv + whence[i] * KV * D4 + d];
            let v1 = values[kv + whence[i + s] * KV * D4 + d];
            let v2 = values[kv + whence[i + 2u * s] * KV * D4 + d];
            let v3 = values[kv + whence[i + 3u * s] * KV * D4 + d];
            let v4 = values[kv + whence[i + 4u * s] * KV * D4 + d];
            let v5 = values[kv + whence[i + 5u * s] * KV * D4 + d];
            let v6 = values[kv + whence[i + 6u * s] * KV * D4 + d];
            let v7 = values[kv + whence[i + 7u * s] * KV * D4 + d];
            acc += numer[i] * v0;
            acc += numer[i + s] * v1;
            acc += numer[i + 2u * s] * v2;
            acc += numer[i + 3u * s] * v3;
            acc += numer[i + 4u * s] * v4;
            acc += numer[i + 5u * s] * v5;
            acc += numer[i + 6u * s] * v6;
            acc += numer[i + 7u * s] * v7;
        }
        for (; i < m; i += s) {
            acc += numer[i] * values[kv + whence[i] * KV * D4 + d];
        }
    }
    sums[lane] = acc;
    for (var half = WIDE / 2u; half >= D4; half >>= 1u) {
        workgroupBarrier();
        if (lane < half) {
            sums[lane] += sums[lane + half];
        }
    }
    if (lane < D4) {
        let gate = qkv[at * (HEADS + KV) * 2u * D4 + (2u * head + 1u) * D4 + lane];
        att[(at * HEADS + head) * D4 + lane] = sums[lane] / wide[0] * (1.0 / (1.0 + exp(-gate)));
    }
}
"#;

pub fn attend() -> String {
    [POS, FOLD, &ATTEND.replace("THE_SCORE_FUNCTIONS", ATT_SCORE)].concat()
}

/// A score of the attention, as ATTEND and ATT_SCORES both compute it by this text: the same
/// sum in the same order, whichever of them a run's scores come from.
const ATT_SCORE: &str = r#"
// The context position of the i-th position the query reads: i itself while dense; past the
// budget, the chosen blocks' positions and then those of the tail, which starts at 4 blocks.
fn place(at: u32, i: u32, sparse: bool, blocks: u32) -> u32 {
    if (!sparse) {
        return i;
    }
    if (i < 4u * BUDGET) {
        return 4u * chosen[at * BUDGET + i / 4u] + i % 4u;
    }
    return 4u * blocks + i - 4u * BUDGET;
}

// q of the head . (key at position i from kv on) / 16.
fn score(qa: u32, kv: u32, i: u32) -> f32 {
    var acc = 0.0;
    for (var k = 0u; k < D4; k++) {
        acc += dot(q[qa + k], keys[kv + i * KV * D4 + k]);
    }
    return acc / 16.0;
}
"#;

/// The attention's scores for a step or a short run, each by a thread of its own, into `scores`
/// for ATTEND: a workgroup takes P positions of the context and the G query heads that read
/// one key head, so that a load of a key serves G threads. In ATTEND a head's 256 threads
/// compute its scores, eight each at the file's budget, one key after another: 24 workgroups
/// for a step, where this has 822. (kbench at position 10,065: the layers up to their picks
/// 10.57 ms with ATTEND computing them, 10.34 so, the same bits.) A longer run is not
/// dispatched (qwen4.rs `Per::Short`) and ATTEND computes its scores as it did.
/// Dispatch (`attend_groups`, count, KV).
const ATT_SCORES: &str = r#"
override HEADS: u32;
override KV: u32;
override BUDGET: u32;
const D4 = 64u;
override MOST: u32 = 4u * BUDGET + 3u;   // positions a query reads at most
override G: u32 = HEADS / KV;            // query heads a key head serves
override P: u32 = 64u / G;               // positions a workgroup takes

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;          // [position][HEADS][DIM]
@group(0) @binding(2) var<storage, read> keys: array<vec4<f32>>;       // [position in the context][KV][DIM]
@group(0) @binding(3) var<storage, read> chosen: array<u32>;           // [position][BUDGET]
@group(0) @binding(4) var<storage, read_write> scores: array<f32>;     // [position < SHORT][HEADS][MOST]
THE_SCORE_FUNCTIONS
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = group.x * P + lane / G;
    let head = group.z * G + lane % G;
    let at = group.y;
    let p = pp.pos + at;
    let blocks = (p + 1u) / 4u;
    let sparse = blocks > BUDGET;
    let n = select(p + 1u, 4u * BUDGET + (p + 1u) % 4u, sparse);
    if (lane >= G * P || i >= n) {
        return;
    }
    let qa = (at * HEADS + head) * D4;
    let kv = (head / (HEADS / KV)) * D4;
    scores[(at * HEADS + head) * MOST + i] = score(qa, kv, place(at, i, sparse, blocks));
}
"#;

pub fn attend_scores() -> String {
    [POS, &ATT_SCORES.replace("THE_SCORE_FUNCTIONS", ATT_SCORE)].concat()
}

/// ATT_SCORES's workgroups in x for a run's position: enough for all a query reads at most.
pub fn attend_groups(heads: usize, kv: usize, budget: usize) -> usize {
    (4 * budget + 3).div_ceil(64 / (heads / kv))
}

/// A kernel of the attention (PREP, ATT_SCORES or ATTEND) with the keys and values it files or
/// reads as 16-bit floats, two to a word: half the VRAM a position's keys and values take.
/// **Not the bits of the kernel as it is**: a key's and a value's 24 bits of mantissa become
/// 11, by the GPU's rounding. Only qwen4.rs's KEYHOLE_KV16 asks for it; the kernels themselves
/// are not touched, so without that switch nothing changes.
pub fn kv16(source: String) -> String {
    const HALVES: &str = "\n// Four of a key's or a value's dims, from the two words they are packed in.\nfn half4(w: vec2<u32>) -> vec4<f32> {\n    return vec4<f32>(unpack2x16float(w.x), unpack2x16float(w.y));\n}\n";
    let swaps: [(&str, String); 10] = [
        // PREP files them: a thread of an even dim packs its own and the next one's.
        ("var<storage, read_write> keys: array<f32>;", "var<storage, read_write> keys: array<u32>;".into()),
        ("var<storage, read_write> values: array<f32>;", "var<storage, read_write> values: array<u32>;".into()),
        ("var<workgroup> normed: array<f32, 256>;", "var<workgroup> normed: array<f32, 256>;\nvar<workgroup> turned: array<f32, 256>; // a key's dims, normed and turned".into()),
        (
            "        values[(pos * KV + r) * DIM + t] = qkv[row + (2u * HEADS + KV + r) * DIM + t];",
            "        if (t % 2u == 0u) {\n            let its = row + (2u * HEADS + KV + r) * DIM + t;\n            values[((pos * KV + r) * DIM + t) / 2u] = pack2x16float(vec2<f32>(qkv[its], qkv[its + 1u]));\n        }".into(),
        ),
        (
            "        keys[(pos * KV + head - HEADS) * DIM + t] = o;",
            "        turned[t] = o;\n        workgroupBarrier();\n        if (t % 2u == 0u) {\n            keys[((pos * KV + head - HEADS) * DIM + t) / 2u] = pack2x16float(vec2<f32>(turned[t], turned[t + 1u]));\n        }".into(),
        ),
        // ATT_SCORES and ATTEND read them.
        ("var<storage, read> keys: array<vec4<f32>>;", "var<storage, read> keys: array<vec2<u32>>;".into()),
        ("var<storage, read> values: array<vec4<f32>>;", "var<storage, read> values: array<vec2<u32>>;".into()),
        ("\n// The context position of the i-th position the query reads", format!("{HALVES}\n// The context position of the i-th position the query reads")),
        ("keys[kv + i * KV * D4 + k]", "half4(keys[kv + i * KV * D4 + k])".into()),
        ("values[kv + whence[", "half4(values[kv + whence[".into()),
    ];
    let mut out = source;
    for (from, to) in &swaps {
        out = out.replace(*from, to);
    }
    // Each read of a value ends so; its `half4(` was opened above.
    let out = if out.contains("half4(values[") { out.replace("] * KV * D4 + d]", "] * KV * D4 + d])") } else { out };
    assert!(!out.contains("keys: array<vec4<f32>>") && !out.contains("keys: array<f32>") && (out.contains("pack2x16float") || out.contains("half4(keys[")), "not a kernel of the attention's keys and values, or no longer as kv16 expects it");
    out
}
