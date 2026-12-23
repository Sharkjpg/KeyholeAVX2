//! NemoChonk-Nano's own GPU kernels (WGSL): GDP's recurrence over a run of positions, the indexer's scores, and the
//! attention over the positions it keeps. The products are litegpu's.
//!
//! **GDP**: one workgroup a head, 64 threads, thread j keeping column j of the head's state S (128 values, a row of the
//! `state` buffer, as `nemochonk::gdp` keeps it). For each position in order: the column times the decay (exp(g), from
//! the CPU, so that it is the CPU's exp), then each of the 3 updates: delta = (v_j - S[.][j] . k) * beta, the product
//! by `dot16`'s order (16 lanes as four vec4 of fused multiply-adds, then the fold), and S[i][j] = fma(k_i, delta,
//! S[i][j]); then the output S[.][j] . q times 1/sqrt(128) by the same order. No thread reads another's column, so
//! there is no barrier, and every number is the CPU's to the bit where the device fuses fma: `Nemo` runs it there only.
//! q and the keys come l2-normed and beta through its sigmoid from the CPU.
//!
//! **SCORE**: one workgroup a query, 256 threads over the positions seen; a score is sum_h fma(max(q_h . k_j, 0), w_h,
//! score) from 0 in head order, each product by `dot16`'s order: the CPU's (`nemochonk::attention`) to the bit where
//! fma is fused.
//!
//! **SPARSE**: one workgroup a head and a query, the kept positions listed in order: `glm4lite::attend_rows`'s
//! softmax and sums (as glm4lite's ATTEND does them), keys and values apart. Its exp is the device's, so `Nemo` keeps
//! the attention on the CPU, and this kernel is held to the CPU's numbers, not its bits.

pub const GDP: &str = r#"
override H: u32 = 24u;
override R: u32 = 3u;
const D: u32 = 128u;
const V: u32 = 64u;

struct Params { n: u32, scale: f32, pad0: u32, pad1: u32 }

@group(0) @binding(0) var<storage, read> q: array<f32>;      // [n][H][D]
@group(0) @binding(1) var<storage, read> k: array<f32>;      // [n][R][H][D]
@group(0) @binding(2) var<storage, read> v: array<f32>;      // [n][R][H][V]
@group(0) @binding(3) var<storage, read> beta: array<f32>;   // [n][R][H]
@group(0) @binding(4) var<storage, read> decay: array<f32>;  // [n][H]
@group(0) @binding(5) var<storage, read_write> s: array<f32>; // [H][V][D]
@group(0) @binding(6) var<storage, read_write> out: array<f32>; // [n][H][V]
@group(0) @binding(7) var<uniform> p: Params;

fn dot16(col: u32, vb: u32, which: u32) -> f32 {
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    for (var i = 0u; i < D; i += 16u) {
        var x0: vec4<f32>;
        var x1: vec4<f32>;
        var x2: vec4<f32>;
        var x3: vec4<f32>;
        if (which == 0u) {
            x0 = vec4<f32>(k[vb + i], k[vb + i + 1u], k[vb + i + 2u], k[vb + i + 3u]);
            x1 = vec4<f32>(k[vb + i + 4u], k[vb + i + 5u], k[vb + i + 6u], k[vb + i + 7u]);
            x2 = vec4<f32>(k[vb + i + 8u], k[vb + i + 9u], k[vb + i + 10u], k[vb + i + 11u]);
            x3 = vec4<f32>(k[vb + i + 12u], k[vb + i + 13u], k[vb + i + 14u], k[vb + i + 15u]);
        } else {
            x0 = vec4<f32>(q[vb + i], q[vb + i + 1u], q[vb + i + 2u], q[vb + i + 3u]);
            x1 = vec4<f32>(q[vb + i + 4u], q[vb + i + 5u], q[vb + i + 6u], q[vb + i + 7u]);
            x2 = vec4<f32>(q[vb + i + 8u], q[vb + i + 9u], q[vb + i + 10u], q[vb + i + 11u]);
            x3 = vec4<f32>(q[vb + i + 12u], q[vb + i + 13u], q[vb + i + 14u], q[vb + i + 15u]);
        }
        a0 = fma(vec4<f32>(s[col + i], s[col + i + 1u], s[col + i + 2u], s[col + i + 3u]), x0, a0);
        a1 = fma(vec4<f32>(s[col + i + 4u], s[col + i + 5u], s[col + i + 6u], s[col + i + 7u]), x1, a1);
        a2 = fma(vec4<f32>(s[col + i + 8u], s[col + i + 9u], s[col + i + 10u], s[col + i + 11u]), x2, a2);
        a3 = fma(vec4<f32>(s[col + i + 12u], s[col + i + 13u], s[col + i + 14u], s[col + i + 15u]), x3, a3);
    }
    let b = (a0 + a2) + (a1 + a3);
    return (b.x + b.z) + (b.y + b.w);
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) j: u32) {
    let h = wg.x;
    let col = (h * V + j) * D;
    for (var t = 0u; t < p.n; t++) {
        let dc = decay[t * H + h];
        for (var i = 0u; i < D; i++) {
            s[col + i] = s[col + i] * dc;
        }
        for (var r = 0u; r < R; r++) {
            let kb = ((t * R + r) * H + h) * D;
            let b = beta[(t * R + r) * H + h];
            let delta = (v[((t * R + r) * H + h) * V + j] - dot16(col, kb, 0u)) * b;
            for (var i = 0u; i < D; i++) {
                s[col + i] = fma(k[kb + i], delta, s[col + i]);
            }
        }
        out[(t * H + h) * V + j] = dot16(col, (t * H + h) * D, 1u) * p.scale;
    }
}
"#;

pub const SCORE: &str = r#"
override HEADS: u32 = 4u;
override DIM: u32 = 128u;
const WG: u32 = 256u;

struct Params { start: u32, pad0: u32, pad1: u32, pad2: u32 }

@group(0) @binding(0) var<storage, read> keys: array<f32>;    // [positions][DIM]
@group(0) @binding(1) var<storage, read> q: array<f32>;       // [n][HEADS][DIM]
@group(0) @binding(2) var<storage, read> w: array<f32>;       // [n][HEADS]
@group(0) @binding(3) var<storage, read_write> scores: array<f32>; // [n][start + n]
@group(0) @binding(4) var<uniform> p: Params;

fn dot16(qb: u32, kb: u32) -> f32 {
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    for (var i = 0u; i < DIM; i += 16u) {
        a0 = fma(vec4<f32>(q[qb + i], q[qb + i + 1u], q[qb + i + 2u], q[qb + i + 3u]), vec4<f32>(keys[kb + i], keys[kb + i + 1u], keys[kb + i + 2u], keys[kb + i + 3u]), a0);
        a1 = fma(vec4<f32>(q[qb + i + 4u], q[qb + i + 5u], q[qb + i + 6u], q[qb + i + 7u]), vec4<f32>(keys[kb + i + 4u], keys[kb + i + 5u], keys[kb + i + 6u], keys[kb + i + 7u]), a1);
        a2 = fma(vec4<f32>(q[qb + i + 8u], q[qb + i + 9u], q[qb + i + 10u], q[qb + i + 11u]), vec4<f32>(keys[kb + i + 8u], keys[kb + i + 9u], keys[kb + i + 10u], keys[kb + i + 11u]), a2);
        a3 = fma(vec4<f32>(q[qb + i + 12u], q[qb + i + 13u], q[qb + i + 14u], q[qb + i + 15u]), vec4<f32>(keys[kb + i + 12u], keys[kb + i + 13u], keys[kb + i + 14u], keys[kb + i + 15u]), a3);
    }
    let b = (a0 + a2) + (a1 + a3);
    return (b.x + b.z) + (b.y + b.w);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32, @builtin(num_workgroups) groups: vec3<u32>) {
    let t = wg.x;
    let seen = p.start + t + 1u;
    let stride = p.start + groups.x;
    for (var j = li; j < seen; j += WG) {
        var sc = 0.0;
        for (var h = 0u; h < HEADS; h++) {
            sc = fma(max(dot16((t * HEADS + h) * DIM, j * DIM), 0.0), w[t * HEADS + h], sc);
        }
        scores[t * stride + j] = sc;
    }
}
"#;

pub const SPARSE: &str = r#"
override HD: u32 = 256u;
override CHUNK: u32 = 256u;
const WG: u32 = 256u;

struct Params { heads: u32, count: u32, scale: f32, pad: u32 }

@group(0) @binding(0) var<storage, read> keys: array<f32>;     // [positions][HD]
@group(0) @binding(1) var<storage, read> values: array<f32>;   // [positions][HD]
@group(0) @binding(2) var<storage, read> queries: array<f32>;  // [n][heads][HD]
@group(0) @binding(3) var<storage, read> kept: array<u32>;     // [n][count]
@group(0) @binding(4) var<storage, read_write> scores: array<f32>; // [n][heads][count]
@group(0) @binding(5) var<storage, read_write> out: array<f32>;    // [n][heads][HD]
@group(0) @binding(6) var<uniform> p: Params;

var<workgroup> red: array<f32, 256>;
var<workgroup> total: f32;

fn score(qb: u32, kb: u32) -> f32 {
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    for (var i = 0u; i < HD; i += 16u) {
        a0 = fma(vec4<f32>(queries[qb + i], queries[qb + i + 1u], queries[qb + i + 2u], queries[qb + i + 3u]), vec4<f32>(keys[kb + i], keys[kb + i + 1u], keys[kb + i + 2u], keys[kb + i + 3u]), a0);
        a1 = fma(vec4<f32>(queries[qb + i + 4u], queries[qb + i + 5u], queries[qb + i + 6u], queries[qb + i + 7u]), vec4<f32>(keys[kb + i + 4u], keys[kb + i + 5u], keys[kb + i + 6u], keys[kb + i + 7u]), a1);
        a2 = fma(vec4<f32>(queries[qb + i + 8u], queries[qb + i + 9u], queries[qb + i + 10u], queries[qb + i + 11u]), vec4<f32>(keys[kb + i + 8u], keys[kb + i + 9u], keys[kb + i + 10u], keys[kb + i + 11u]), a2);
        a3 = fma(vec4<f32>(queries[qb + i + 12u], queries[qb + i + 13u], queries[qb + i + 14u], queries[qb + i + 15u]), vec4<f32>(keys[kb + i + 12u], keys[kb + i + 13u], keys[kb + i + 14u], keys[kb + i + 15u]), a3);
    }
    let b = (a0 + a2) + (a1 + a3);
    return (b.x + b.z) + (b.y + b.w);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let t = wg.y;
    let row = t * p.heads + h;
    let n = p.count;
    let base = row * n;
    var m = bitcast<f32>(0xff800000u);
    for (var j = li; j < n; j += WG) {
        let s = score(row * HD, kept[t * n + j] * HD) * p.scale;
        scores[base + j] = s;
        m = max(m, s);
    }
    red[li] = m;
    workgroupBarrier();
    for (var w = WG / 2u; w > 0u; w /= 2u) {
        if (li < w) {
            red[li] = max(red[li], red[li + w]);
        }
        workgroupBarrier();
    }
    let mx = red[0];
    workgroupBarrier();
    for (var j = li; j < n; j += WG) {
        scores[base + j] = exp(scores[base + j] - mx);
    }
    storageBarrier();
    workgroupBarrier();
    if (li < 16u) {
        var lane = 0.0;
        for (var j = li; j < n; j += 16u) {
            lane += scores[base + j];
        }
        red[li] = lane;
    }
    workgroupBarrier();
    if (li == 0u) {
        let b = array<f32, 4>((red[0] + red[8]) + (red[4] + red[12]), (red[1] + red[9]) + (red[5] + red[13]), (red[2] + red[10]) + (red[6] + red[14]), (red[3] + red[11]) + (red[7] + red[15]));
        total = (b[0] + b[2]) + (b[1] + b[3]);
    }
    workgroupBarrier();
    let sum = total;
    for (var d = li; d < HD; d += WG) {
        var o = 0.0;
        for (var c = 0u; c < n; c += CHUNK) {
            var part = 0.0;
            let end = min(c + CHUNK, n);
            for (var j = c; j < end; j++) {
                part = fma(scores[base + j] / sum, values[kept[t * n + j] * HD + d], part);
            }
            o += part;
        }
        out[row * HD + d] = o;
    }
}
"#;

use crate::litegpu::Gpu;
use std::collections::HashMap;
use wgpu::util::DeviceExt;

/// Runs `src` with `buffers` bound in order, `groups` workgroups, the constants given; waits.
pub fn dispatch(g: &Gpu, src: &str, constants: &[(&str, f64)], buffers: &[&wgpu::Buffer], groups: (u32, u32)) {
    let module = g.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
    let constants: HashMap<String, f64> = constants.iter().map(|(k, v)| (k.to_string(), *v)).collect();
    let pipe = g.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, zero_initialize_workgroup_memory: true },
        cache: None,
    });
    let entries: Vec<wgpu::BindGroupEntry> = buffers.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
    let bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
    let mut e = g.device.create_command_encoder(&Default::default());
    {
        let mut pass = e.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
    }
    g.queue.submit([e.finish()]);
    g.device.poll(wgpu::Maintain::Wait);
}

pub fn buffer(g: &Gpu, v: &[f32]) -> wgpu::Buffer {
    let bytes: Vec<u8> = if v.is_empty() { vec![0; 4] } else { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC })
}

pub fn uniform(g: &Gpu, words: [u32; 4]) -> wgpu::Buffer {
    let bytes: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
    g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &bytes, usage: wgpu::BufferUsages::UNIFORM })
}

pub fn read(g: &Gpu, b: &wgpu::Buffer, floats: usize) -> Vec<f32> {
    let back = g.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (floats * 4) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut e = g.device.create_command_encoder(&Default::default());
    e.copy_buffer_to_buffer(b, 0, &back, 0, (floats * 4) as u64);
    g.queue.submit([e.finish()]);
    back.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
    g.device.poll(wgpu::Maintain::Wait);
    let out = back.slice(..).get_mapped_range().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    out
}

/// GDP's recurrence for `n` positions of `heads` heads on the GPU: the inputs as the kernel's header lays them out,
/// `state` [heads][64][128] updated in place; gives the outputs [n][heads][64] (before the scale? after: times
/// 1/sqrt(128)).
#[allow(clippy::too_many_arguments)]
pub fn gdp(g: &Gpu, heads: usize, n: usize, q: &[f32], k: &[f32], v: &[f32], beta: &[f32], decay: &[f32], state: &mut [f32]) -> Vec<f32> {
    let bufs = [buffer(g, q), buffer(g, k), buffer(g, v), buffer(g, beta), buffer(g, decay), buffer(g, state), buffer(g, &vec![0f32; n * heads * 64])];
    let p = uniform(g, [n as u32, (1.0f32 / 128f32.sqrt()).to_bits(), 0, 0]);
    let refs: Vec<&wgpu::Buffer> = bufs.iter().chain([&p]).collect();
    dispatch(g, GDP, &[("H", heads as f64), ("R", 3.0)], &refs, (heads as u32, 1));
    state.copy_from_slice(&read(g, &bufs[5], state.len()));
    read(g, &bufs[6], n * heads * 64)
}

/// The indexer's scores of `n` queries at positions start.. over `keys` (rows of `dim`): [n][start + n].
pub fn scores(g: &Gpu, heads: usize, dim: usize, start: usize, n: usize, keys: &[f32], q: &[f32], w: &[f32]) -> Vec<f32> {
    let bufs = [buffer(g, keys), buffer(g, q), buffer(g, w), buffer(g, &vec![0f32; n * (start + n)])];
    let p = uniform(g, [start as u32, 0, 0, 0]);
    let refs: Vec<&wgpu::Buffer> = bufs.iter().chain([&p]).collect();
    dispatch(g, SCORE, &[("HEADS", heads as f64), ("DIM", dim as f64)], &refs, (n as u32, 1));
    read(g, &bufs[3], n * (start + n))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glm4lite::mat::dot16;
    use crate::glm4lite::tests::Rng;

    fn gpu() -> Option<Gpu> {
        Gpu::open(true, 1 << 20)
    }

    #[test]
    fn the_kernels_compile_and_fit_their_workgroup_memory() {
        for src in [GDP, SCORE, SPARSE] {
            let bytes = crate::glm4lite::kernels::workgroup_bytes(src);
            assert!(bytes <= 32768, "{bytes}");
        }
    }

    #[test]
    fn gdp_on_the_gpu_is_the_cpus() {
        let Some(g) = gpu() else { return };
        let (h, n) = (2usize, 5usize);
        let mut r = Rng::new(51);
        let norm = |v: Vec<f32>| crate::nemochonk::l2norm(&v);
        let q: Vec<f32> = (0..n * h).flat_map(|_| norm((0..128).map(|_| r.normal()).collect())).collect();
        let k: Vec<f32> = (0..n * 3 * h).flat_map(|_| norm((0..128).map(|_| r.normal()).collect())).collect();
        let v: Vec<f32> = (0..n * 3 * h * 64).map(|_| r.normal()).collect();
        let beta: Vec<f32> = (0..n * 3 * h).map(|_| crate::glm4lite::sigmoid(r.normal())).collect();
        let decay: Vec<f32> = (0..n * h).map(|_| (-(r.normal().abs())).exp()).collect();
        let mut s_gpu: Vec<f32> = (0..h * 64 * 128).map(|_| r.normal() * 0.1).collect();
        let mut s_cpu = s_gpu.clone();
        let out_gpu = gdp(&g, h, n, &q, &k, &v, &beta, &decay, &mut s_gpu);
        // The CPU's, as nemochonk::gdp computes it.
        let mut out_cpu = vec![0f32; n * h * 64];
        let scale = 1.0 / 128f32.sqrt();
        for t in 0..n {
            for hd in 0..h {
                let s = &mut s_cpu[hd * 64 * 128..(hd + 1) * 64 * 128];
                let dc = decay[t * h + hd];
                s.iter_mut().for_each(|x| *x *= dc);
                for u in 0..3 {
                    let kk = &k[((t * 3 + u) * h + hd) * 128..((t * 3 + u) * h + hd + 1) * 128];
                    let b = beta[(t * 3 + u) * h + hd];
                    let delta: Vec<f32> = (0..64).map(|j| (v[((t * 3 + u) * h + hd) * 64 + j] - dot16(&s[j * 128..(j + 1) * 128], kk)) * b).collect();
                    for j in 0..64 {
                        s[j * 128..(j + 1) * 128].iter_mut().zip(kk).for_each(|(sv, kv)| *sv = kv.mul_add(delta[j], *sv));
                    }
                }
                for j in 0..64 {
                    out_cpu[(t * h + hd) * 64 + j] = dot16(&s[j * 128..(j + 1) * 128], &q[(t * h + hd) * 128..(t * h + hd + 1) * 128]) * scale;
                }
            }
        }
        let same = out_gpu.iter().zip(&out_cpu).filter(|(a, b)| a.to_bits() == b.to_bits()).count();
        let worst = out_gpu.iter().zip(&out_cpu).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("GDP on {}: {same} of {} outputs the same bits, largest difference {worst:.3e}", g.name, out_cpu.len());
        if g.fused {
            assert_eq!(same, out_cpu.len());
            assert!(s_gpu.iter().zip(&s_cpu).all(|(a, b)| a.to_bits() == b.to_bits()));
        } else {
            assert!(worst < 1e-4, "{worst}");
        }
    }

    #[test]
    fn the_indexers_scores_on_the_gpu_are_the_cpus() {
        let Some(g) = gpu() else { return };
        let (heads, dim, start, n) = (4usize, 128usize, 300usize, 6usize);
        let mut r = Rng::new(52);
        let keys: Vec<f32> = (0..(start + n) * dim).map(|_| r.normal()).collect();
        let q: Vec<f32> = (0..n * heads * dim).map(|_| r.normal()).collect();
        let w: Vec<f32> = (0..n * heads).map(|_| r.normal()).collect();
        let got = scores(&g, heads, dim, start, n, &keys, &q, &w);
        let (mut same, mut worst, mut count) = (0, 0f32, 0);
        for t in 0..n {
            for j in 0..start + t + 1 {
                let mut sc = 0f32;
                for h in 0..heads {
                    let qk = dot16(&q[(t * heads + h) * dim..(t * heads + h + 1) * dim], &keys[j * dim..(j + 1) * dim]);
                    sc = qk.max(0.0).mul_add(w[t * heads + h], sc);
                }
                let gv = got[t * (start + n) + j];
                same += (gv.to_bits() == sc.to_bits()) as usize;
                worst = worst.max((gv - sc).abs());
                count += 1;
            }
        }
        eprintln!("SCORE: {same} of {count} the same bits, largest difference {worst:.3e}");
        if g.fused {
            assert_eq!(same, count);
        } else {
            assert!(worst < 1e-3);
        }
    }

    #[test]
    fn sparse_attention_on_the_gpu_is_the_cpus_numbers() {
        let Some(g) = gpu() else { return };
        let (heads, hd, positions, n, count) = (3usize, 256usize, 700usize, 2usize, 300usize);
        let mut r = Rng::new(53);
        let keys: Vec<f32> = (0..positions * hd).map(|_| r.normal()).collect();
        let values: Vec<f32> = (0..positions * hd).map(|_| r.normal()).collect();
        let queries: Vec<f32> = (0..n * heads * hd).map(|_| r.normal() * 0.1).collect();
        let kept: Vec<u32> = (0..n).flat_map(|t| (0..count).map(move |j| ((j * 2 + t) % positions) as u32)).collect();
        let kept_bytes: Vec<u8> = kept.iter().flat_map(|v| v.to_le_bytes()).collect();
        let kb = g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &kept_bytes, usage: wgpu::BufferUsages::STORAGE });
        let bufs = [buffer(&g, &keys), buffer(&g, &values), buffer(&g, &queries)];
        let sc = buffer(&g, &vec![0f32; n * heads * count]);
        let out = buffer(&g, &vec![0f32; n * heads * hd]);
        let scale = 1.0 / (hd as f32).sqrt();
        let p = uniform(&g, [heads as u32, count as u32, scale.to_bits(), 0]);
        dispatch(&g, SPARSE, &[("HD", hd as f64)], &[&bufs[0], &bufs[1], &bufs[2], &kb, &sc, &out, &p], (heads as u32, n as u32));
        let got = read(&g, &out, n * heads * hd);
        let mut worst = 0f32;
        for t in 0..n {
            for h in 0..heads {
                let k_rows: Vec<&[f32]> = kept[t * count..(t + 1) * count].iter().map(|&j| &keys[j as usize * hd..(j as usize + 1) * hd]).collect();
                let v_rows: Vec<&[f32]> = kept[t * count..(t + 1) * count].iter().map(|&j| &values[j as usize * hd..(j as usize + 1) * hd]).collect();
                let cpu = crate::glm4lite::attend_rows(&queries[(t * heads + h) * hd..(t * heads + h + 1) * hd], &k_rows, &v_rows, scale);
                cpu.iter().zip(&got[(t * heads + h) * hd..]).for_each(|(a, b)| worst = worst.max((a - b).abs()));
            }
        }
        eprintln!("SPARSE: largest difference {worst:.3e}");
        assert!(worst < 1e-5, "{worst}");
    }
}
