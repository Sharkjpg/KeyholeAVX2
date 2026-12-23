//! GLM-4.7-Flash's own GPU kernels (WGSL): MLA's attention over the latent keys, and the router of sigmoids with a
//! bias. The products, the norms and the experts are those of Qwen4's path (`kquant_kernels.rs`, `qwen4_kernels.rs`);
//! these are the two parts that model has no kernel for.
//!
//! **ATTEND**: one workgroup a head and a position of a run (a written token's, or a prompt piece's), 256 threads.
//! The query, [W_kb q_nope | rope(q_pe)] (576 values), sits in workgroup memory; each thread scores positions j =
//! thread, thread + 256, ... against the keys in VRAM by `glm4lite::mat::dot16`'s order (16 lanes as four vec4 of
//! fused multiply-adds, then the same fold), so a score is the CPU's to the bit where the device fuses `fma`; the
//! largest score by a tree (a maximum, so in any order the same); e_j = exp(s_j - m) written over the scores; their sum
//! by 16 threads, lane l adding e_j for j = l mod 16 in order, and the CPU's fold; then each thread sums two of the
//! 512 latent values over the positions in chunks of `CHUNK`, a chunk a chain of fused multiply-adds from zero, the
//! chunks added in order, exactly as `glm4lite::attend`. Only exp may differ from the CPU's (WGSL leaves its last bits
//! to the device): a position of a run computes as it would alone, so a run gives each position a step's bits.
//! Workgroup memory: 576 + 256 + 1 floats, 3,332 bytes, under the 16 KB wgpu grants by default and the 32 KB asked
//! for here, for any context: the scores go to a buffer of their own (`stride` a head), not to workgroup memory.
//!
//! **ROUTE**: one thread a position, the 64 experts' logits in: p = sigmoid(logit), the four largest p + bias in
//! order, a tie to the lower expert (two masks of 32 bits mark those taken: no array indexed by a loop, which RDNA4's
//! driver has computed wrong in other kernels; gpu.rs `loops_as_written`), their weights p over their sum (held at
//! 6.103515625e-5) times the scale, and how far the fourth stood above the fifth.

pub const ATTEND: &str = r#"
override KL: u32 = 576u;
override KV: u32 = 512u;
override CHUNK: u32 = 256u;
const WG: u32 = 256u;

struct Params { heads: u32, start: u32, stride: u32, scale: f32 }

@group(0) @binding(0) var<storage, read> keys: array<f32>;
@group(0) @binding(1) var<storage, read> queries: array<f32>;
@group(0) @binding(2) var<storage, read_write> scores: array<f32>;
@group(0) @binding(3) var<storage, read_write> latent: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> q: array<f32, 576>;
var<workgroup> red: array<f32, 256>;
var<workgroup> total: f32;

fn score(j: u32) -> f32 {
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    let k = j * KL;
    for (var i = 0u; i < KL; i += 16u) {
        a0 = fma(vec4<f32>(q[i], q[i + 1u], q[i + 2u], q[i + 3u]), vec4<f32>(keys[k + i], keys[k + i + 1u], keys[k + i + 2u], keys[k + i + 3u]), a0);
        a1 = fma(vec4<f32>(q[i + 4u], q[i + 5u], q[i + 6u], q[i + 7u]), vec4<f32>(keys[k + i + 4u], keys[k + i + 5u], keys[k + i + 6u], keys[k + i + 7u]), a1);
        a2 = fma(vec4<f32>(q[i + 8u], q[i + 9u], q[i + 10u], q[i + 11u]), vec4<f32>(keys[k + i + 8u], keys[k + i + 9u], keys[k + i + 10u], keys[k + i + 11u]), a2);
        a3 = fma(vec4<f32>(q[i + 12u], q[i + 13u], q[i + 14u], q[i + 15u]), vec4<f32>(keys[k + i + 12u], keys[k + i + 13u], keys[k + i + 14u], keys[k + i + 15u]), a3);
    }
    // The fold: lane l + lane l + 8, then + 4, + 2, + 1 (mat.rs `fold`).
    let b = (a0 + a2) + (a1 + a3);
    return (b.x + b.z) + (b.y + b.w);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let t = wg.y;
    let row = t * p.heads + h;
    for (var i = li; i < KL; i += WG) {
        q[i] = queries[row * KL + i];
    }
    workgroupBarrier();
    let n = p.start + t + 1u;
    let base = row * p.stride;
    var m = bitcast<f32>(0xff800000u);
    for (var j = li; j < n; j += WG) {
        let s = score(j) * p.scale;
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
    for (var d = li; d < KV; d += WG) {
        var o = 0.0;
        for (var c = 0u; c < n; c += CHUNK) {
            var part = 0.0;
            let end = min(c + CHUNK, n);
            for (var j = c; j < end; j++) {
                part = fma(scores[base + j] / sum, keys[j * KL + d], part);
            }
            o += part;
        }
        latent[row * KV + d] = o;
    }
}
"#;

pub const ROUTE: &str = r#"
override E: u32 = 64u;
override USED: u32 = 4u;

struct Params { n: u32, norm: u32, scale: f32, pad: u32 }

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read_write> ids: array<u32>;
@group(0) @binding(3) var<storage, read_write> weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> margins: array<f32>;
@group(0) @binding(5) var<uniform> p: Params;

fn sel(t: u32, e: u32) -> f32 {
    return 1.0 / (1.0 + exp(-logits[t * E + e])) + bias[e];
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t >= p.n) {
        return;
    }
    var lo = 0u;
    var hi = 0u;
    var sum = 0.0;
    var last = 0.0;
    for (var k = 0u; k <= USED; k++) {
        var best = bitcast<f32>(0xff800000u);
        var at = 0u;
        for (var e = 0u; e < E; e++) {
            let taken = select((hi >> (e - 32u)) & 1u, (lo >> e) & 1u, e < 32u);
            let s = sel(t, e);
            if (taken == 0u && s > best) {
                best = s;
                at = e;
            }
        }
        if (k == USED) {
            margins[t] = last - best;
            break;
        }
        if (at < 32u) { lo |= 1u << at; } else { hi |= 1u << (at - 32u); }
        last = best;
        ids[t * USED + k] = at;
        let w = 1.0 / (1.0 + exp(-logits[t * E + at]));
        weights[t * USED + k] = w;
        sum += w;
    }
    let s = max(sum, 6.103515625e-5);
    for (var k = 0u; k < USED; k++) {
        var w = weights[t * USED + k];
        if (p.norm != 0u) {
            w = w / s;
        }
        if (p.scale != 0.0 && p.scale != 1.0) {
            w = w * p.scale;
        }
        weights[t * USED + k] = w;
    }
}
"#;

/// The bytes of workgroup memory a kernel declares, from its WGSL (naga's own sizes of its `workgroup` variables).
pub fn workgroup_bytes(source: &str) -> usize {
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    let mut layouter = naga::proc::Layouter::default();
    layouter.update(module.to_ctx()).unwrap();
    module.global_variables.iter().filter(|(_, v)| v.space == naga::AddressSpace::WorkGroup).map(|(_, v)| layouter[v.ty].size as usize).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glm4lite::{attend, pick, tests::Rng};
    use wgpu::util::DeviceExt;

    /// The budget asked of these kernels: 32 KB of workgroup memory (an RDNA4 workgroup may have 64 KB; wgpu grants
    /// 16 KB unless asked, and these stay under that too).
    const BUDGET: usize = 32 * 1024;

    #[test]
    fn the_kernels_compile_and_fit_their_workgroup_memory() {
        for (name, src) in [("ATTEND", ATTEND), ("ROUTE", ROUTE)] {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
            let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module);
            assert!(info.is_ok(), "{name}: {info:?}");
            let bytes = workgroup_bytes(src);
            assert!(bytes <= 16 * 1024 && bytes <= BUDGET, "{name}: {bytes} bytes of workgroup memory");
        }
        assert_eq!(workgroup_bytes(ATTEND), (576 + 256 + 1) * 4);
        assert_eq!(workgroup_bytes(ROUTE), 0);
    }

    /// A device for these tests: a GPU where there is one, else a CPU's Vulkan (llvmpipe), which the engine itself
    /// never takes (gpu.rs `chosen_adapter`) but which runs a kernel as written; none where KEYHOLE_NO_GPU=1.
    /// Whether the device's `fma` is fused: (1 + 2^-12)^2 - (1 + 2^-11) is 2^-24 fused and 0 rounded twice. llvmpipe
    /// (LLVM 20.1.2) rounds twice, so on it a kernel's sums cannot be the CPU's bits; AMD's and NVIDIA's cards fuse,
    /// which the engine's kernels count on (qwen4_kernels.rs, `DOT4`).
    fn fuses(d: &wgpu::Device, q: &wgpu::Queue) -> bool {
        let src = "@group(0) @binding(0) var<storage, read_write> v: array<f32>;\n@compute @workgroup_size(1)\nfn main() { v[3] = fma(v[0], v[1], v[2]); }\n";
        let a = 1.0f32 + 2f32.powi(-12);
        let data = floats(&[a, a, -(1.0 + 2f32.powi(-11)), 0.0]);
        let b = buffer(d, &data, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        run(d, q, src, &[&b], (1, 1));
        let out = read(d, q, &b, 16);
        f32::from_le_bytes(out[12..16].try_into().unwrap()) == a.mul_add(a, -(1.0 + 2f32.powi(-11)))
    }

    fn device() -> Option<(wgpu::Device, wgpu::Queue, String)> {
        if std::env::var_os("KEYHOLE_NO_GPU").is_some_and(|v| v == "1") {
            eprintln!("not run: no GPU here (KEYHOLE_NO_GPU)");
            return None;
        }
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
        let adapter = instance.enumerate_adapters(wgpu::Backends::VULKAN).into_iter().max_by_key(|a| a.get_info().device_type != wgpu::DeviceType::Cpu)?;
        let name = format!("{} ({:?})", adapter.get_info().name, adapter.get_info().device_type);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: None, required_features: wgpu::Features::empty(), required_limits: adapter.limits(), memory_hints: Default::default() }, None)).ok()?;
        Some((device, queue, name))
    }

    fn buffer(d: &wgpu::Device, data: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        d.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: data, usage })
    }

    fn floats(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn read(d: &wgpu::Device, q: &wgpu::Queue, b: &wgpu::Buffer, bytes: u64) -> Vec<u8> {
        let back = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        let mut e = d.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(b, 0, &back, 0, bytes);
        q.submit([e.finish()]);
        back.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
        d.poll(wgpu::Maintain::Wait);
        let out = back.slice(..).get_mapped_range().to_vec();
        out
    }

    fn run(d: &wgpu::Device, q: &wgpu::Queue, src: &str, buffers: &[&wgpu::Buffer], groups: (u32, u32)) {
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
        let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
        let entries: Vec<wgpu::BindGroupEntry> = buffers.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        let bg = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
        let mut e = d.create_command_encoder(&Default::default());
        {
            let mut pass = e.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(groups.0, groups.1, 1);
        }
        q.submit([e.finish()]);
        d.poll(wgpu::Maintain::Wait);
    }

    /// The latents of `n` queries at positions start.. over `keys`, on the GPU.
    #[allow(clippy::too_many_arguments)]
    fn attend_gpu(d: &wgpu::Device, q: &wgpu::Queue, keys: &[f32], queries: &[f32], heads: usize, start: usize, n: usize, scale: f32) -> (Vec<f32>, Vec<f32>) {
        let kv = 512usize;
        let stride = start + n;
        let s = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let kb = buffer(d, &floats(keys), s);
        let qb = buffer(d, &floats(queries), s);
        let sc = buffer(d, &vec![0u8; n * heads * stride * 4], s);
        let lat = buffer(d, &vec![0u8; n * heads * kv * 4], s);
        let mut params = vec![];
        [heads as u32, start as u32, stride as u32].iter().for_each(|v| params.extend(v.to_le_bytes()));
        params.extend(scale.to_le_bytes());
        let pb = buffer(d, &params, wgpu::BufferUsages::UNIFORM);
        run(d, q, ATTEND, &[&kb, &qb, &sc, &lat, &pb], (heads as u32, n as u32));
        let to = |b: Vec<u8>| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
        (to(read(d, q, &lat, (n * heads * kv * 4) as u64)), to(read(d, q, &sc, (n * heads * stride * 4) as u64)))
    }

    #[test]
    fn attend_on_the_gpu_is_the_cpus_and_a_run_gives_a_steps_bits() {
        let Some((d, q, name)) = device() else { return };
        let (kl, kv, heads) = (576usize, 512usize, 3usize);
        let positions = 600; // past two chunks of 256
        let mut r = Rng::new(21);
        let keys: Vec<f32> = (0..positions * kl).map(|_| r.normal()).collect();
        let queries: Vec<f32> = (0..positions * heads * kl).map(|_| r.normal() * 0.05).collect();
        let scale = 1.0 / 16.0;
        // A run of 40 queries at positions 560..600, and the same queries one at a time.
        let (start, n) = (560usize, 40usize);
        let run_q = &queries[start * heads * kl..(start + n) * heads * kl];
        let (run_lat, _) = attend_gpu(&d, &q, &keys[..(start + n) * kl], run_q, heads, start, n, scale);
        let mut worst = 0f32;
        for t in 0..n {
            let one = &run_q[t * heads * kl..(t + 1) * heads * kl];
            let (lat, _) = attend_gpu(&d, &q, &keys[..(start + t + 1) * kl], one, heads, start + t, 1, scale);
            assert_eq!(lat.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), run_lat[t * heads * kv..(t + 1) * heads * kv].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "position {} on {name}", start + t);
            for h in 0..heads {
                let cpu = attend(&one[h * kl..(h + 1) * kl], &keys[..(start + t + 1) * kl], kl, kv, scale);
                let top = cpu.iter().fold(0f32, |m, v| m.max(v.abs()));
                for (a, b) in cpu.iter().zip(&lat[h * kv..(h + 1) * kv]) {
                    worst = worst.max((a - b).abs() / top);
                }
            }
        }
        eprintln!("ATTEND on {name}: largest difference from the CPU {worst:.3e} of the latent's largest value (exp is the device's own)");
        assert!(worst < 1e-5, "{worst} on {name}");
    }

    #[test]
    fn a_score_on_the_gpu_is_the_cpus_to_the_bit() {
        let Some((d, q, name)) = device() else { return };
        let (kl, heads) = (576usize, 1usize);
        let mut r = Rng::new(5);
        let keys: Vec<f32> = (0..300 * kl).map(|_| r.normal()).collect();
        let query: Vec<f32> = (0..kl).map(|_| r.normal()).collect();
        // One position: its weight is exp(0) / 1 = 1, so the latent is its key's, exactly.
        let (lat, _) = attend_gpu(&d, &q, &keys[..kl], &query, heads, 0, 1, 1.0);
        assert_eq!(lat.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), keys[..512].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "one position's latent is its key's on {name}");
        // The scores themselves: the kernel with its exp taken out leaves them in its buffer, to set against dot16's.
        let src = format!("{}\n", ATTEND.replace("scores[base + j] = exp(scores[base + j] - mx);", "_ = mx;"));
        let s = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let n = 300usize;
        let kb = buffer(&d, &floats(&keys), s);
        let qs: Vec<f32> = query.clone();
        let qb = buffer(&d, &floats(&qs), s);
        let sc = buffer(&d, &vec![0u8; n * 4], s);
        let lat = buffer(&d, &vec![0u8; 512 * 4], s);
        let mut params = vec![];
        [1u32, (n - 1) as u32, n as u32].iter().for_each(|v| params.extend(v.to_le_bytes()));
        params.extend(1f32.to_le_bytes());
        let pb = buffer(&d, &params, wgpu::BufferUsages::UNIFORM);
        run(&d, &q, &src, &[&kb, &qb, &sc, &lat, &pb], (1, 1));
        let got: Vec<f32> = read(&d, &q, &sc, (n * 4) as u64).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let mut same = 0;
        for j in 0..n {
            let cpu = crate::glm4lite::mat::dot16_plain(&query, &keys[j * kl..(j + 1) * kl]);
            same += (cpu.to_bits() == got[j].to_bits()) as usize;
        }
        let fused = fuses(&d, &q);
        eprintln!("scores on {name}: {same} of {n} the CPU's bits; the device's fma is {}fused", if fused { "" } else { "not " });
        if fused {
            assert_eq!(same, n, "on {name}");
        } else {
            let worst = (0..n).map(|j| (crate::glm4lite::mat::dot16_plain(&query, &keys[j * kl..(j + 1) * kl]) - got[j]).abs()).fold(0f32, f32::max);
            assert!(worst < 1e-4, "{worst}");
        }
    }

    #[test]
    fn route_on_the_gpu_picks_as_the_cpu() {
        let Some((d, q, name)) = device() else { return };
        let (e, used, n) = (64usize, 4usize, 500usize);
        let mut r = Rng::new(9);
        let logits: Vec<f32> = (0..n * e).map(|_| r.normal() * 2.0).collect();
        let bias: Vec<f32> = (0..e).map(|_| r.normal() * 0.05).collect();
        let s = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let lb = buffer(&d, &floats(&logits), s);
        let bb = buffer(&d, &floats(&bias), s);
        let ib = buffer(&d, &vec![0u8; n * used * 4], s);
        let wb = buffer(&d, &vec![0u8; n * used * 4], s);
        let mb = buffer(&d, &vec![0u8; n * 4], s);
        let mut params = vec![];
        [n as u32, 1].iter().for_each(|v| params.extend(v.to_le_bytes()));
        params.extend(1.8f32.to_le_bytes());
        params.extend(0u32.to_le_bytes());
        let pb = buffer(&d, &params, wgpu::BufferUsages::UNIFORM);
        run(&d, &q, ROUTE, &[&lb, &bb, &ib, &wb, &mb, &pb], ((n as u32).div_ceil(64), 1));
        let ids: Vec<u32> = read(&d, &q, &ib, (n * used * 4) as u64).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let ws: Vec<f32> = read(&d, &q, &wb, (n * used * 4) as u64).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let (mut same, mut close) = (0, 0);
        let mut worst = 0f32;
        for t in 0..n {
            let cpu = pick(&logits[t * e..(t + 1) * e], &bias, used, true, 1.8);
            if cpu.ids == ids[t * used..(t + 1) * used] {
                same += 1;
                for (a, b) in cpu.weights.iter().zip(&ws[t * used..(t + 1) * used]) {
                    worst = worst.max((a - b).abs());
                }
            } else {
                close += (cpu.margin < 1e-6) as usize;
            }
        }
        eprintln!("ROUTE on {name}: {same} of {n} positions' picks the CPU's ({close} others within 1e-6); weights within {worst:.3e}");
        assert_eq!(same + close, n);
        assert!(worst < 1e-6);
    }
}

