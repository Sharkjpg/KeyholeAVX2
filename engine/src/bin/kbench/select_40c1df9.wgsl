struct Pos {
    pos: u32,
    count: u32,
    pad0: u32,
    pad1: u32,
}
override BUDGET: u32;
const DIM4 = 32u;      // a head's 128 dims, four at a time
const MOST = 12288u;   // blocks a position may see: a context of 49,152

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> iq: array<vec4<f32>>;       // [position][4][DIM]
@group(0) @binding(2) var<storage, read> pooled: array<vec4<f32>>;   // [block][DIM]
@group(0) @binding(3) var<storage, read_write> chosen: array<u32>;   // [position][BUDGET]

var<workgroup> bits: array<u32, MOST>;   // each block's score, as bits
var<workgroup> counts: array<u32, 256>;

// The sum over the workgroup of each thread's c (all threads call it).
fn total(lane: u32, c: u32) -> u32 {
    workgroupBarrier();
    counts[lane] = c;
    for (var half = 128u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (lane < half) {
            counts[lane] += counts[lane + half];
        }
    }
    workgroupBarrier();
    return counts[0];
}

// The sum of c over the threads before this one (all threads call it).
fn before(lane: u32, c: u32) -> u32 {
    workgroupBarrier();
    counts[lane] = c;
    for (var step = 1u; step < 256u; step <<= 1u) {
        workgroupBarrier();
        var add = 0u;
        if (lane >= step) {
            add = counts[lane - step];
        }
        workgroupBarrier();
        counts[lane] += add;
    }
    workgroupBarrier();
    return counts[lane] - c;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.x;
    let p = pp.pos + at;
    let blocks = (p + 1u) / 4u;
    if (blocks <= BUDGET) {
        return;
    }
    for (var b = lane; b < blocks; b += 256u) {
        var s = 0.0;
        for (var e = 0u; e < 4u; e++) {
            var d = 0.0;
            for (var k = 0u; k < DIM4; k++) {
                d += dot(iq[(at * 4u + e) * DIM4 + k], pooled[b * DIM4 + k]);
            }
            s += max(d, 0.0);
        }
        bits[b] = bitcast<u32>(s / sqrt(128.0)) & 0x7fffffffu; // a score of -0 as 0
    }
    // The largest lo with at least BUDGET scores of lo or more: the BUDGET-th best score.
    var lo = 0u;
    var hi = 0x7f800000u; // no score reaches infinity
    for (var it = 0u; it < 31u; it++) {
        let mid = lo + (hi - lo) / 2u;
        var c = 0u;
        for (var b = lane; b < blocks; b += 256u) {
            c += u32(bits[b] >= mid);
        }
        if (total(lane, c) >= BUDGET) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    // Each thread a run of blocks in order: those above lo, then of those equal to lo the first.
    let span = (blocks + 255u) / 256u;
    let first = min(lane * span, blocks);
    let last = min(first + span, blocks);
    var above = 0u;
    var equal = 0u;
    for (var b = first; b < last; b++) {
        above += u32(bits[b] > lo);
        equal += u32(bits[b] == lo);
    }
    let need = BUDGET - total(lane, above); // how many of those equal to lo are chosen
    let equal_before = before(lane, equal);
    var taken = min(equal, need - min(need, equal_before)); // of this thread's equal ones
    var at_out = before(lane, above + taken);
    for (var b = first; b < last; b++) {
        var take = bits[b] > lo;
        if (bits[b] == lo && taken > 0u) {
            take = true;
            taken -= 1u;
        }
        if (take) {
            chosen[at * BUDGET + at_out] = b;
            at_out += 1u;
        }
    }
}
