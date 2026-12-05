struct Pos {
    pos: u32,
    count: u32,
    shift: u32,
    slot: u32,
}

override BUDGET: u32;
override ROW: u32;     // blocks a row of `scores` holds

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> scores: array<u32>;         // [position][ROW]: each block's score, as bits (IDX_SCORES)
@group(0) @binding(2) var<storage, read_write> chosen: array<u32>;   // [position][BUDGET]

var<workgroup> counts: array<u32, 256>;
var<workgroup> hist: array<atomic<u32>, 256>; // a round's scores by digit
var<workgroup> digit: vec2<u32>;              // a round's digit, and how many are above it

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
    let row = at * ROW; // where the position's scores are
    // The largest lo with at least BUDGET scores of lo or more: the BUDGET-th best score, a
    // digit of 8 bits at a time from the top. Of the scores whose higher digits are lo's, `left`
    // must be at or above lo; the next digit is the largest d with at least `left` of them at d
    // or above.
    var lo = 0u;
    var left = BUDGET;
    for (var round = 0u; round < 4u; round++) {
        let sh = 24u - 8u * round;
        atomicStore(&hist[lane], 0u);
        workgroupBarrier();
        for (var b = lane; b < blocks; b += 256u) {
            let v = scores[row + b];
            if (round == 0u || (v >> (sh + 8u)) == (lo >> (sh + 8u))) {
                atomicAdd(&hist[(v >> sh) & 255u], 1u);
            }
        }
        workgroupBarrier();
        counts[lane] = atomicLoad(&hist[lane]);
        for (var step = 1u; step < 256u; step <<= 1u) {
            workgroupBarrier();
            var add = 0u;
            if (lane + step < 256u) {
                add = counts[lane + step];
            }
            workgroupBarrier();
            counts[lane] += add;
        }
        workgroupBarrier(); // counts[d]: those whose digit is d or more
        var more = 0u;
        if (lane < 255u) {
            more = counts[lane + 1u];
        }
        if (counts[lane] >= left && more < left) {
            digit = vec2<u32>(lane, more);
        }
        workgroupBarrier();
        lo |= digit.x << sh;
        left -= digit.y;
        workgroupBarrier(); // all have read digit and counts before the next round writes them
    }
    // Each thread a run of blocks in order: those above lo, then of those equal to lo the first.
    let span = (blocks + 255u) / 256u;
    let first = min(lane * span, blocks);
    let last = min(first + span, blocks);
    var above = 0u;
    var equal = 0u;
    for (var b = first; b < last; b++) {
        let v = scores[row + b];
        above += u32(v > lo);
        equal += u32(v == lo);
    }
    let need = BUDGET - total(lane, above); // how many of those equal to lo are chosen
    let equal_before = before(lane, equal);
    var taken = min(equal, need - min(need, equal_before)); // of this thread's equal ones
    var at_out = before(lane, above + taken);
    for (var b = first; b < last; b++) {
        let v = scores[row + b];
        var take = v > lo;
        if (v == lo && taken > 0u) {
            take = true;
            taken -= 1u;
        }
        if (take) {
            chosen[at * BUDGET + at_out] = b;
            at_out += 1u;
        }
    }
}
