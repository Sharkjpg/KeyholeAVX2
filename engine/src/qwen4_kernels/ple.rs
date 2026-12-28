//! The n-gram update of layer 1 (section 8): `ple_c`, `ple_x` and its history (`ple_hist`).

use super::*;

/// The n-gram update of layer 1 (section 8), first part, one workgroup of 256 threads per
/// (stream s, position): kn_s = RMS(key_s) γk_s, qn_s = RMS(x_s) γq_s, z_s = kn_s · qn_s /
/// sqrt(D), g_s = σ(sign(z_s) sqrt(max(|z_s|, 1e-6))), gv_s = g_s val, c_s = RMS(gv_s) γc_s.
/// Writes g_s and c_s. Dispatch (4, count).
const PLE_C: &str = r#"
override D: u32;
override EPS: f32;
override ROOT: f32;   // sqrt(D), rounded to f32 once as the reference rounds it

@group(0) @binding(0) var<storage, read> x: array<f32>;            // [position][4][D]
@group(0) @binding(1) var<storage, read> kv: array<f32>;           // [position][key 4 D, then val D]
@group(0) @binding(2) var<storage, read> norms: array<f32>;        // γk, γq, γc, then the mixer's γ: each [4][D]
@group(0) @binding(3) var<storage, read_write> gates: array<f32>;  // [position][4]: g_s
@group(0) @binding(4) var<storage, read_write> c: array<f32>;      // [position][4][D]

// The sum of v over the workgroup's threads, for all of them.
fn total(lane: u32, v: f32, zero: u32) -> f32 {
    wide[lane] = v;
    fold(lane, false, zero);
    let t = wide[0];
    workgroupBarrier(); // all have read wide[0] before it is written again
    return t;
}

@compute @workgroup_size(WIDE)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let s = group.x;
    let at = group.y;
    let all = 4u * D;
    let xs = at * all + s * D;      // stream s of x at this position
    let ks = at * (all + D) + s * D; // its key
    let val = at * (all + D) + all;  // the position's val
    var sk = 0.0;
    var sx = 0.0;
    for (var i = lane; i < D; i += WIDE) {
        sk += kv[ks + i] * kv[ks + i];
        sx += x[xs + i] * x[xs + i];
    }
    let rk = inverseSqrt(total(lane, sk, at >> 16u) / f32(D) + EPS);
    let rx = inverseSqrt(total(lane, sx, at >> 16u) / f32(D) + EPS);
    var sz = 0.0;
    for (var i = lane; i < D; i += WIDE) {
        sz += kv[ks + i] * rk * norms[s * D + i] * (x[xs + i] * rx * norms[all + s * D + i]);
    }
    let z = total(lane, sz, at >> 16u) / ROOT;
    let g = 1.0 / (1.0 + exp(-(sqrt(max(abs(z), 1e-6)) * sign(z))));
    var sg = 0.0;
    for (var i = lane; i < D; i += WIDE) {
        let gv = g * kv[val + i];
        sg += gv * gv;
    }
    let rg = inverseSqrt(total(lane, sg, at >> 16u) / f32(D) + EPS);
    for (var i = lane; i < D; i += WIDE) {
        let gv = g * kv[val + i];
        c[xs + i] = gv * rg * norms[2u * all + s * D + i];
    }
    if (lane == 0u) {
        gates[at * 4u + s] = g;
    }
}
"#;

pub fn ple_c() -> String {
    [FOLD, PLE_C].concat()
}

/// The n-gram update's second part, one workgroup of 256 threads per (stream, position):
/// u = Σ_j W[ch][j] c_{p−3(3−j)}[ch], with the c of the 9 positions before the run kept in
/// `hist`; x_s += gv_s + silu(u); then the layer's first mixer's norm of the new x_s.
/// Dispatch (4, count).
const PLE_X: &str = r#"
override D: u32;
override EPS: f32;

@group(0) @binding(0) var<storage, read_write> x: array<f32>;   // [position][4][D]
@group(0) @binding(1) var<storage, read> kv: array<f32>;        // [position][key 4 D, then val D]
@group(0) @binding(2) var<storage, read> norms: array<f32>;     // γk, γq, γc, then the mixer's γ: each [4][D]
@group(0) @binding(3) var<storage, read> conv: array<f32>;      // [4 D channels][4]
@group(0) @binding(4) var<storage, read> hist: array<f32>;      // [9][4 D]: c at the 9 positions before the run, oldest first
@group(0) @binding(5) var<storage, read> gates: array<f32>;     // [position][4]
@group(0) @binding(6) var<storage, read> c: array<f32>;         // [position][4][D]
@group(0) @binding(7) var<storage, read_write> n: array<f32>;   // [position][4][D]

// c of channel ch, `back` positions before the run's position `at`: from the run, or from before it.
fn before(ch: u32, at: u32, back: u32) -> f32 {
    if (at >= back) {
        return c[(at - back) * 4u * D + ch];
    }
    return hist[(9u + at - back) * 4u * D + ch];
}

@compute @workgroup_size(WIDE)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let s = group.x;
    let at = group.y;
    let all = 4u * D;
    let g = gates[at * 4u + s];
    var sn = 0.0;
    for (var i = lane; i < D; i += WIDE) {
        let ch = s * D + i;
        let gv = g * kv[at * (all + D) + all + i];
        let u = conv[4u * ch] * before(ch, at, 9u) + conv[4u * ch + 1u] * before(ch, at, 6u) + conv[4u * ch + 2u] * before(ch, at, 3u) + conv[4u * ch + 3u] * c[at * all + ch];
        let v = x[at * all + ch] + (gv + u / (1.0 + exp(-u)));
        x[at * all + ch] = v;
        sn += v * v;
    }
    wide[lane] = sn;
    fold(lane, false, at >> 16u);
    let rn = inverseSqrt(wide[0] / f32(D) + EPS);
    for (var i = lane; i < D; i += WIDE) {
        n[at * all + s * D + i] = x[at * all + s * D + i] * rn * norms[3u * all + s * D + i];
    }
}
"#;

pub fn ple_x() -> String {
    [FOLD, PLE_X].concat()
}

/// The n-gram update's last part: `hist` becomes the c of the run's last 9 positions (those
/// before it where the run is shorter). One thread per channel. Dispatch (4 D / 64, 1).
const PLE_HIST: &str = r#"
override D: u32;

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read_write> hist: array<f32>;   // [9][4 D]
@group(0) @binding(2) var<storage, read> c: array<f32>;            // [position][4][D]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let ch = id.x;
    let all = 4u * D;
    if (ch >= all) {
        return;
    }
    // Of the 9 + count values (hist, then the run's), the last 9.
    var last: array<f32, 9>;
    for (var k = 0u; k < 9u; k++) {
        let at = pp.count + k;
        if (at >= 9u) {
            last[k] = c[(at - 9u) * all + ch]; // (an if: select would read both, one of them out of bounds)
        } else {
            last[k] = hist[at * all + ch];
        }
    }
    for (var k = 0u; k < 9u; k++) {
        hist[k * all + ch] = last[k];
    }
}
"#;

pub fn ple_hist() -> String {
    [POS, PLE_HIST].concat()
}
