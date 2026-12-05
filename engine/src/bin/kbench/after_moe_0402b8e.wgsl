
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

override D: u32;
override EPS: f32;
override FIRST: u32;
override GATE: u32;   // where the shared expert's gate is among the router's outputs: after the experts' logits

@group(0) @binding(0) var<storage, read_write> x: array<f32>;   // [position][4][D]
@group(0) @binding(1) var<storage, read> fsh: array<f32>;       // [position][D]: the shared expert's output
@group(0) @binding(2) var<storage, read> logits: array<f32>;    // [position][GATE + 1]: the router's
@group(0) @binding(3) var<storage, read> gpu: array<f32>;       // [position][D]: the VRAM experts' weighted sum
@group(0) @binding(4) var<storage, read> cpu: array<f32>;       // [position][D]: the RAM experts' weighted sum; with FIRST, the embedding
@group(0) @binding(5) var<storage, read> w: array<f32>;         // [position][4]: w'_s
@group(0) @binding(6) var<storage, read> gamma: array<f32>;     // [4][D]
@group(0) @binding(7) var<storage, read_write> n: array<f32>;   // [position][4][D]

@compute @workgroup_size(WIDE)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let s = group.x;
    let t = group.y;
    let at = (t * 4u + s) * D;
    let row = t * D;
    let gate = 1.0 / (1.0 + exp(-logits[t * (GATE + 1u) + GATE]));
    var sum = 0.0;
    for (var i = lane; i < D; i += WIDE) {
        var v = cpu[row + i];
        if (FIRST == 0u) {
            v = x[at + i] + (gpu[row + i] + cpu[row + i] + gate * fsh[row + i]) * w[t * 4u + s];
        }
        x[at + i] = v;
        sum += v * v;
    }
    wide[lane] = sum;
    fold(lane, false);
    let scale = inverseSqrt(wide[0] / f32(D) + EPS);
    for (var i = lane; i < D; i += WIDE) {
        n[at + i] = x[at + i] * scale * gamma[s * D + i];
    }
}
