
struct Pos {
    pos: u32,
    count: u32,
    shift: u32,
    slot: u32,
}

const WIDE = 256u;
var<workgroup> wide: array<f32, 256>;

fn fold(lane: u32, biggest: bool) {
    workgroupBarrier();
    for (var half = WIDE / 2u; half > 0u; half >>= 1u) {
        if (lane < half) {
            let a = wide[lane];
            let b = wide[lane + half];
            wide[lane] = select(a + b, max(a, b), biggest);
        }
        workgroupBarrier();
    }
}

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

var<workgroup> sums: array<vec4<f32>, 256>;
var<workgroup> numer: array<f32, 256>;
var<workgroup> whence: array<u32, 256>;   // the numerators' places in the context
override MOST: u32 = 4u * BUDGET + 3u;    // positions a query reads at most
var<workgroup> kept: array<f32, MOST>;    // [i]: the i-th score, written and read by thread i % WIDE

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
        kept[i] = score(qa, kv, place(at, i, sparse, blocks));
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
