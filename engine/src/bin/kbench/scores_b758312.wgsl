struct Pos {
    pos: u32,
    count: u32,
    shift: u32,
    slot: u32,
}

override BUDGET: u32;
override ROW: u32;     // blocks a row of `scores` holds, a multiple of 64
const DIM4 = 32u;      // a head's 128 dims, four at a time

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> iq: array<vec4<f32>>;       // [position][4][DIM]
@group(0) @binding(2) var<storage, read> pooled: array<vec4<f32>>;   // [block][DIM]
@group(0) @binding(3) var<storage, read_write> scores: array<u32>;   // [position][ROW]

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.y;
    let b = group.x * 64u + lane;
    let blocks = (pp.pos + at + 1u) / 4u;
    if (blocks <= BUDGET || b >= blocks) {
        return;
    }
    var s = 0.0;
    for (var e = 0u; e < 4u; e++) {
        var d = 0.0;
        for (var k = 0u; k < DIM4; k++) {
            d += dot(iq[(at * 4u + e) * DIM4 + k], pooled[b * DIM4 + k]);
        }
        s += max(d, 0.0);
    }
    scores[at * ROW + b] = bitcast<u32>(s / sqrt(128.0)) & 0x7fffffffu; // a score of -0 as 0
}
