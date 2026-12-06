//! The linear attention (section 6): the convolution (`conv`) and the delta rule (`delta`,
//! `delta_held` and `delta_runs`, for runs of more than one position).

use super::*;

/// The linear attention's convolution over time (section 6): for each of the first CHANNELS
/// of the projection P (q, k and v), u = silu(Σ_j W[c][j] P_{p-3+j}[c]), with the channels of
/// the three tokens before the run kept in `state` (zero at the start of a sequence). One
/// thread per channel walks the run's positions in order, and leaves the last three in
/// `state`: in the copy of each position that moves on in the RING, and of the last before
/// those. Dispatch (CHANNELS / 64, 1).
const CONV: &str = r#"
override CHANNELS: u32;
override ROW: u32;    // floats of a position's projection

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> p: array<f32>;             // [position][ROW]
@group(0) @binding(2) var<storage, read> weight: array<f32>;        // [channel][4]
@group(0) @binding(3) var<storage, read_write> state: array<f32>;   // [copy][3][CHANNELS]: P_{p-3}, P_{p-2}, P_{p-1}
@group(0) @binding(4) var<storage, read_write> u: array<f32>;       // [position][CHANNELS]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = id.x;
    if (c >= CHANNELS) {
        return;
    }
    let old = ring_from(0u) * 3u * CHANNELS + c;
    var s0 = state[old];
    var s1 = state[old + CHANNELS];
    var s2 = state[old + 2u * CHANNELS];
    for (var t = 0u; t < pp.count; t++) {
        let now = p[t * ROW + c];
        let v = weight[4u * c] * s0 + weight[4u * c + 1u] * s1 + weight[4u * c + 2u] * s2 + weight[4u * c + 3u] * now;
        u[t * CHANNELS + c] = v / (1.0 + exp(-v));
        s0 = s1;
        s1 = s2;
        s2 = now;
        if (t + 1u >= ring_first()) {
            let left = ring_to(t) * 3u * CHANNELS + c;
            state[left] = s0;
            state[left + CHANNELS] = s1;
            state[left + 2u * CHANNELS] = s2;
        }
    }
}
"#;

pub fn conv() -> String {
    [POS, RING, CONV].concat()
}

/// The gated delta rule of one value head j per workgroup (section 6), and the gated norm of
/// its output, for each position of the run in order: q̂ and k̂ of key head j mod KEYS;
/// β_j = σ(b_j); g_j = A_j softplus(a_j + dt_j); S_j ← exp(g_j) S_j; δ = β_j (v_j − S_jᵀ k̂);
/// S_j ← S_j + k̂ δᵀ; o = S_jᵀ q̂ / sqrt(128); ô = RMS(o) γ σ(z_j). Thread t owns column t of
/// S_j (value dimension t) and walks it twice a position: once for Sᵀk̂, once to update it and
/// form Sᵀq̂; it reads the copy of S the RING gives the position and writes the one it is to
/// leave, the same copy unless the run can be taken back there. Dispatch (VALUES, 1).
// shortcut: S stays in VRAM and is read twice and written once a position; a run of more than one position holds it in registers instead (`delta_runs`).
const DELTA: &str = r#"
override KEYS: u32;     // key heads
override VALUES: u32;   // value heads
override EPS: f32;
override SCALE: f32;    // 1 / sqrt(128), rounded to f32 once as the reference rounds it
override ROW: u32;      // floats of a position's projection
const DK = 128u;        // dimensions of a head

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> u: array<f32>;            // [position][q KEYS DK, k KEYS DK, v VALUES DK]: the convolved channels
@group(0) @binding(2) var<storage, read> p: array<f32>;            // [position][ROW]: the projection; z at (2 KEYS + VALUES) DK, then b [VALUES], a [VALUES]
@group(0) @binding(3) var<storage, read> a_neg: array<f32>;        // ssm_a, which holds −exp(A_log)
@group(0) @binding(4) var<storage, read> dt: array<f32>;           // ssm_dt.bias
@group(0) @binding(5) var<storage, read> gamma: array<f32>;        // ssm_norm [DK], shared by the heads
@group(0) @binding(6) var<storage, read_write> state: array<f32>;  // [copy][VALUES][DK rows: key dims][DK columns: value dims]
@group(0) @binding(7) var<storage, read_write> out: array<f32>;    // [position][VALUES][DK]: ô

var<workgroup> qs: array<f32, 128>;
var<workgroup> ks: array<f32, 128>;
var<workgroup> red: array<f32, 128>;

// The sum of v over the workgroup's 128 threads, for all of them.
fn total(t: u32, v: f32) -> f32 {
    workgroupBarrier();
    red[t] = v;
    for (var half = 64u; half > 0u; half >>= 1u) {
        workgroupBarrier();
        if (t < half) {
            red[t] += red[t + half];
        }
    }
    workgroupBarrier();
    return red[0];
}

// ln(1 + v) for v >= 0, accurate where v is small (log(1 + v) loses its digits there).
fn log1p(v: f32) -> f32 {
    if (v < 0.0625) {
        return v * (1.0 - v * (0.5 - v * (1.0 / 3.0 - v * (0.25 - v * 0.2))));
    }
    return log(1.0 + v);
}

@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let j = group.x;
    let i = j % KEYS;
    let channels = (2u * KEYS + VALUES) * DK;
    let z = (2u * KEYS + VALUES) * DK;
    let gates = z + VALUES * DK;
    for (var at = 0u; at < pp.count; at++) {
        let s0 = ring_from(at) * VALUES * DK * DK + j * DK * DK + t;
        let s1 = ring_to(at) * VALUES * DK * DK + j * DK * DK + t;
        let ub = at * channels;
        let pb = at * ROW;
        let q = u[ub + i * DK + t];
        let k = u[ub + (KEYS + i) * DK + t];
        qs[t] = q * inverseSqrt(total(t, q * q) + EPS);
        ks[t] = k * inverseSqrt(total(t, k * k) + EPS);
        let beta = 1.0 / (1.0 + exp(-p[pb + gates + j]));
        let x = p[pb + gates + VALUES + j] + dt[j];
        let soft = select(log1p(exp(x)), x, x > 20.0);
        let decay = exp(a_neg[j] * soft);
        workgroupBarrier(); // every thread's qs and ks are there
        var kv = 0.0;
        for (var r = 0u; r < DK; r++) {
            kv += state[s0 + r * DK] * decay * ks[r];
        }
        let delta = (u[ub + (2u * KEYS + j) * DK + t] - kv) * beta;
        var o = 0.0;
        for (var r = 0u; r < DK; r++) {
            let s = state[s0 + r * DK] * decay + ks[r] * delta;
            state[s1 + r * DK] = s;
            o += s * qs[r];
        }
        o = o * SCALE;
        let normed = o * inverseSqrt(total(t, o * o) / f32(DK) + EPS) * gamma[t];
        out[(at * VALUES + j) * DK + t] = normed * (1.0 / (1.0 + exp(-p[pb + z + j * DK + t])));
    }
}
"#;

pub fn delta() -> String {
    [POS, RING, DELTA].concat()
}

/// DELTA with each thread's column of S_j held in 128 registers across the run's positions
/// (`c0` to `c127`, the loops written out so that nothing indexes them at run time): read once
/// from the copy the ring gives the first position, and written only where the ring keeps a copy
/// (`ring_first`, as CONV writes its window), where DELTA reads it twice and writes it once at
/// every position. `kv`, `update` and `o` are a column row's three statements, with R for the
/// row: Sᵀk̂'s term, the row's new value, Sᵀq̂'s term. The engine's are `delta_runs`'.
pub fn delta_held(kv: &str, update: &str, o: &str) -> String {
    let lines = |each: &dyn Fn(usize) -> String| (0..128).map(each).collect::<String>();
    let row = |form: &str, r: usize| format!("        {}\n", form.replace('R', &r.to_string()));
    let source = swap(DELTA, "    for (var at = 0u; at < pp.count; at++) {\n        let s0 = ring_from(at) * VALUES * DK * DK + j * DK * DK + t;\n", &format!("    let s0 = ring_from(0u) * VALUES * DK * DK + j * DK * DK + t;\n{}    for (var at = 0u; at < pp.count; at++) {{\n", lines(&|r| format!("    var c{r} = state[s0 + {r}u * DK];\n"))));
    let source = swap(&source, "        var kv = 0.0;\n        for (var r = 0u; r < DK; r++) {\n            kv += state[s0 + r * DK] * decay * ks[r];\n        }\n", &format!("        var kv = 0.0;\n{}", lines(&|r| row(kv, r))));
    let source = swap(
        &source,
        "        var o = 0.0;\n        for (var r = 0u; r < DK; r++) {\n            let s = state[s0 + r * DK] * decay + ks[r] * delta;\n            state[s1 + r * DK] = s;\n            o += s * qs[r];\n        }\n",
        &format!("        var o = 0.0;\n{}        if (at + 1u >= ring_first()) {{\n{}        }}\n", lines(&|r| row(update, r) + &row(o, r)), lines(&|r| format!("            state[s1 + {r}u * DK] = c{r};\n"))),
    );
    [POS, RING, &source].concat()
}

/// The delta rule of a run of more than one position (a checking run, a prompt's piece): DELTA
/// with each thread's column of S held in registers (`delta_held`), its three statements as the
/// driver compiles DELTA's (read from its machine code through VK_AMD_shader_info): Sᵀk̂'s terms
/// fma(decay S, k̂, kv) in order; the row fma(k̂ (v − Sᵀk̂), β, decay S), where the source's
/// δ = (v − Sᵀk̂) β is never formed; Sᵀq̂'s terms fma(S, q̂, o) in order. So every word of the
/// output and of each copy of the state is DELTA's (`kbench rewrites delta`: runs of 1 to 64, one
/// copy and eight). The earlier search wrote the row with δ formed and found no form with DELTA's
/// bits (24 tried). A step keeps DELTA: held, it was no faster (kbench at Qwen4-35B-A3B's shapes,
/// the layers up to their picks 6.47 and 6.55 ms against 6.38 and 6.52), where a run of 2 took
/// 6.82 and 6.80 for 6.93 and 6.97, a run of 3 7.67 and 7.64 for 7.87 and 7.90.
pub fn delta_runs() -> String {
    delta_held("kv = fma(cR * decay, ks[R], kv);", "cR = fma(ks[R] * (u[ub + (2u * KEYS + j) * DK + t] - kv), beta, cR * decay);", "o = fma(cR, qs[R], o);")
}

/// `delta_runs` for a prompt's pieces: a run of more than 8 positions (qwen4.rs SHORT) takes its
/// positions eight at a time, and takes the eight positions' q̂ and k̂ before its walk down them
/// and their outputs' norms after it, where `delta_runs` takes each of the three sums across the
/// workgroup inside the walk, one position after another, each with its eight barriers. Each sum
/// is `total`'s, by the same tree on the same squares, a chunk's sixteen (or eight) side by side,
/// and each q̂, k̂ and ô the same expression of it, so every word of the output and of each copy
/// of the state is DELTA's (`kbench rewrites delta`: runs of 1, 2, 3, 5, 8, 9, 64 and 300, one copy
/// and eight). A run of 8 positions or fewer walks as `delta_runs` does. At Qwen4-35B-A3B's shapes
/// (kbench engine, a piece at 8,192, the layers up to their picks) a piece of 1,024 took 624.04
/// and 626.84 ms for 644.06 and 647.40, a piece of 300 178.94 and 178.65 for 184.29 and 184.07.
pub fn delta_pieces() -> String {
    let source = delta_runs();
    let head = "    for (var at = 0u; at < pp.count; at++) {\n";
    let end = "        out[(at * VALUES + j) * DK + t] = normed * (1.0 / (1.0 + exp(-p[pb + z + j * DK + t])));\n    }\n";
    let (a, b) = (source.find(head).expect("delta_runs' walk"), source.find(end).expect("delta_runs' output") + end.len());
    let walk = &source[a..b];
    let chunked = swap(walk, head, CHUNK_HEAD);
    let chunked = swap(&chunked, "        let q = u[ub + i * DK + t];\n        let k = u[ub + (KEYS + i) * DK + t];\n        qs[t] = q * inverseSqrt(total(t, q * q) + EPS);\n        ks[t] = k * inverseSqrt(total(t, k * k) + EPS);\n", "");
    let chunked = swap(&chunked, "        workgroupBarrier(); // every thread's qs and ks are there\n", "");
    assert_eq!((chunked.matches("ks[").count(), chunked.matches("qs[").count()), (256, 128), "delta_runs' rows");
    let chunked = chunked.replace("ks[", "ksc[e * DK + ").replace("qs[", "qsc[e * DK + ");
    let chunked = swap(&chunked, "        o = o * SCALE;\n        let normed = o * inverseSqrt(total(t, o * o) / f32(DK) + EPS) * gamma[t];\n        out[(at * VALUES + j) * DK + t] = normed * (1.0 / (1.0 + exp(-p[pb + z + j * DK + t])));\n    }\n", CHUNK_TAIL);
    let body = format!("    if (pp.count <= 8u) {{\n{walk}    }} else {{\n{chunked}    }}\n");
    let source = format!("{}{body}{}", &source[..a], &source[b..]);
    swap(&source, "var<workgroup> red: array<f32, 128>;\n", "var<workgroup> red: array<f32, 128>;\nvar<workgroup> qsc: array<f32, 1024>; // a chunk's q̂: [position][DK]\nvar<workgroup> ksc: array<f32, 1024>; // its k̂\nvar<workgroup> osc: array<f32, 1024>; // its outputs before their norms\nvar<workgroup> sq: array<f32, 2048>;  // the squares and their sums: [16][DK]\n")
}

/// `delta_pieces`' start of a chunk: its eight positions' q and k, their sixteen norms' sums by
/// `total`'s tree side by side, q̂ and k̂; then the walk down the chunk's positions.
const CHUNK_HEAD: &str = r#"    for (var at0 = 0u; at0 < pp.count; at0 += 8u) {
        let n = min(8u, pp.count - at0);
        for (var e = 0u; e < 8u; e++) {
            let ae = min(at0 + e, pp.count - 1u) * channels;
            let qe = u[ae + i * DK + t];
            let ke = u[ae + (KEYS + i) * DK + t];
            qsc[e * DK + t] = qe;
            ksc[e * DK + t] = ke;
            sq[2u * e * DK + t] = qe * qe;
            sq[(2u * e + 1u) * DK + t] = ke * ke;
        }
        for (var half = 64u; half > 0u; half >>= 1u) {
            workgroupBarrier();
            if (t < half) {
                for (var r = 0u; r < 16u; r++) {
                    sq[r * DK + t] += sq[r * DK + t + half];
                }
            }
        }
        workgroupBarrier();
        for (var e = 0u; e < 8u; e++) {
            qsc[e * DK + t] = qsc[e * DK + t] * inverseSqrt(sq[2u * e * DK] + EPS);
            ksc[e * DK + t] = ksc[e * DK + t] * inverseSqrt(sq[(2u * e + 1u) * DK] + EPS);
        }
        workgroupBarrier();
        for (var e = 0u; e < n; e++) {
        let at = at0 + e;
"#;

/// `delta_pieces`' end of a chunk: each position's output kept before its norm, then the chunk's
/// eight norms' sums by `total`'s tree side by side, and the outputs.
const CHUNK_TAIL: &str = r#"        o = o * SCALE;
        osc[e * DK + t] = o;
        }
        for (var e = 0u; e < 8u; e++) {
            sq[e * DK + t] = osc[e * DK + t] * osc[e * DK + t];
        }
        for (var half = 64u; half > 0u; half >>= 1u) {
            workgroupBarrier();
            if (t < half) {
                for (var r = 0u; r < 8u; r++) {
                    sq[r * DK + t] += sq[r * DK + t + half];
                }
            }
        }
        workgroupBarrier();
        for (var e = 0u; e < n; e++) {
            let at = at0 + e;
            let o = osc[e * DK + t];
            let normed = o * inverseSqrt(sq[e * DK] / f32(DK) + EPS) * gamma[t];
            out[(at * VALUES + j) * DK + t] = normed * (1.0 / (1.0 + exp(-p[at * ROW + z + j * DK + t])));
        }
        workgroupBarrier();
    }
"#;
