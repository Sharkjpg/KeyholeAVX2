//! A long piece's whole mixer, as a layer runs it: the write-back with the norm that writes the down product's input, the
//! down product, the low-rank step, and the up product with the mixer's output in one:
//!
//!   kbench mma mixer MODEL [ROUNDS] [FORM ...]   for a piece of 2,048 positions (KBENCH_COUNT), with the down product in the
//!                                                placed kernels as the engine takes them, and in each FORM of
//!                                                mma::held; the piece's positions all at once, and in turns of
//!                                                1,024, 512 and 256 through the four kernels, each turn with its
//!                                                own part of the normed streams' buffer or all in the first turn's.
//!                                                Before each, 128 MB of another buffer are read, so that nothing
//!                                                of the piece is in the card's last cache. The outputs of every
//!                                                way are held against the first's, word for word.

use crate::kq::Model;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::kquants::Kq;
use keyhole_engine::mma::{self, check, held::{self, Form}, Codes};
use keyhole_engine::qwen4_kernels as k;
use std::path::Path;
use wgpu::{BindGroup, Buffer, BufferUsages, ComputePipeline};

const SWEEP: &str = "
@group(0) @binding(0) var<storage, read> big: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> to: array<f32>;
var<workgroup> sums: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    var sum = 0.0;
    let at = (group.x + group.y * 256u) * 4096u + lane;
    for (var i = 0u; i < 4096u; i += 64u) { sum += big[at + i].x; }
    sums[lane] = sum;
    workgroupBarrier();
    if (lane == 0u) { to[group.x + group.y * 256u] = sums[0] + sums[63]; }
}
";

pub fn mixer(path: &Path, rounds: usize, asked: &[String]) {
    let gpu = Gpu::new().expect("a GPU");
    let mut model = Model::open(path);
    let find = |name: &str| (model.g.tensors[name].typ, model.g.tensors[name].dims[0] as usize, model.g.tensors[name].dims[1] as usize);
    let (up_name, down_names) = ("blk.0.hc_attn_up.weight", "blk.0.hc_attn_down_inject.weight");
    let (typ, low, up_rows) = find(up_name);
    let (_, wide, rows) = find(down_names);
    let d = up_rows / 4;
    let codes = Kq::dense(typ).map_or(Codes::Q8, Codes::of);
    let count: usize = std::env::var("KBENCH_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(2048);
    let inject = rows - low;
    let floats = |n: usize, seed: u64| check::inputs(1, n, seed).iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>();
    let (up, down) = (gpu.weights(&model.packed(up_name)), gpu.weights(&model.packed(down_names)));
    let first = check::inputs(count, wide, 5);
    let x0 = gpu.weights(&first.iter().flat_map(|f| f.to_le_bytes()).collect::<Vec<u8>>());
    let y = gpu.weights(&floats(count * d, 6));
    let (w, gamma) = (gpu.weights(&floats(count * inject, 7)), gpu.weights(&floats(4 * d, 8)));
    let buffer = |n: usize| gpu.storage((count * n * 4) as u64);
    let (x, n, c, a, w_out, out) = (gpu.buffer((count * wide * 4) as u64, BufferUsages::STORAGE | BufferUsages::COPY_DST), buffer(wide), buffer(rows), buffer(low), buffer(inject), buffer(d));
    let (big, small) = (gpu.storage(128 << 20), gpu.storage(1 << 20));

    let after = gpu.kernel(&k::after_mixer_at(d).expect("the write-back's kernel"), &[("D", d as f64), ("EPS", 1e-6)]);
    let lowrank = gpu.kernel(&k::lowrank(), &[("LOW", low as f64), ("INJECT", inject as f64), ("ROW", rows as f64)]);
    let sweep = gpu.kernel(SWEEP, &[]);
    let swept = gpu.bind(&sweep, &[&big, &small]);
    let of = |((source, constants), grid): mma::floats::Kernel| -> (ComputePipeline, [u32; 3]) {
        match mma::from_marker(&source) {
            Some((words, _)) => (gpu.spirv_kernel(&words, mma::uniforms(&source)), grid),
            None => (gpu.kernel_as(&source, &constants, !keyhole_engine::kquant_reads::uncleared(&source)), grid),
        }
    };
    let up_mixed = of(mma::long_mixer_in(&Default::default(), codes, d, low).expect("a long piece's kernel of the up product and the output"));
    let mut downs: Vec<(String, (ComputePipeline, [u32; 3]))> = vec![];
    let sh = mma::placed::shape_for(Codes::Q8, rows as u32, (wide / 32) as u32);
    downs.push((format!("placed {sh}"), (gpu.spirv_kernel(&mma::placed::product(rows as u32, (wide / 32) as u32, sh, Codes::Q8, rows as u32, 0, false), &[true, false, false, false]), [sh.pt, 256, 1])));
    for f in asked {
        let form: Form = f.parse().unwrap_or_else(|e| panic!("{e}"));
        downs.push((format!("held {form}"), (gpu.spirv_kernel(&held::product(rows as u32, (wide / 32) as u32, form, rows as u32, 0, None), &[true, false, false, false]), held::grid(rows, form))));
    }
    let bind = |kernel: &ComputePipeline, parts: &[(&Buffer, u64, u64)]| -> BindGroup {
        let entries: Vec<_> = parts.iter().enumerate().map(|(i, &(b, at, size))| wgpu::BindGroupEntry { binding: i as u32, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: b, offset: at, size: std::num::NonZeroU64::new(size) }) }).collect();
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &kernel.get_bind_group_layout(0), entries: &entries })
    };
    type Step<'a> = (&'a ComputePipeline, BindGroup, (u32, u32, u32));
    let mut ways: Vec<(String, Vec<Step>)> = vec![];
    for (name, down_kernel) in &downs {
        for (turn, shared) in [(count, false), (1024, false), (1024, true), (512, false), (512, true), (256, true)] {
            if turn > count || (turn == count && shared) {
                continue;
            }
            let mut steps: Vec<Step> = vec![];
            for from in (0..count).step_by(turn) {
                let many = turn.min(count - from);
                let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
                gpu.queue.write_buffer(&pos, 0, &k::pos(0, many));
                let part = |b, each: usize| (b, (from * each * 4) as u64, (many * each * 4) as u64);
                let whole = |b: &Buffer| b.size();
                let normed = if shared { (&n, 0, (many * wide * 4) as u64) } else { part(&n, wide) };
                let over = |[p, gy, gz]: [u32; 3]| (many.div_ceil(p as usize) as u32, gy, gz);
                steps.push((&after, bind(&after, &[part(&x, wide), part(&y, d), part(&w, inject), (&gamma, 0, whole(&gamma)), normed]), (4, many as u32, 1)));
                steps.push((&down_kernel.0, bind(&down_kernel.0, &[(&pos, 0, 16), (&down, 0, whole(&down)), normed, part(&c, rows)]), over(down_kernel.1)));
                steps.push((&lowrank, bind(&lowrank, &[part(&c, rows), part(&a, low), part(&w_out, inject)]), (rows.div_ceil(64) as u32, many as u32, 1)));
                steps.push((&up_mixed.0, bind(&up_mixed.0, &[(&pos, 0, 16), (&up, 0, whole(&up)), part(&a, low), part(&out, d), normed]), over(up_mixed.1)));
            }
            ways.push((format!("{name}, turns of {turn}{}", if shared { ", one part of n" } else { "" }), steps));
        }
    }
    println!("{}: a mixer of a piece of {count} positions, ms (the median of {rounds} rounds, the best); by kernel for the first turn's sum of each", gpu.name);
    let stamps = gpu.stamps(64);
    let mut first_out: Option<Vec<u32>> = None;
    let mut seen: Vec<Vec<f64>> = vec![vec![]; ways.len()];
    let mut parts: Vec<Vec<[f64; 4]>> = vec![vec![]; ways.len()];
    for round in 0..2 * rounds {
        for (i, (_, steps)) in ways.iter().enumerate() {
            let apart = round >= rounds; // each kernel in a pass of its own, with the GPU's clock behind it
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&x0, 0, &x, 0, x.size());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&sweep);
                pass.set_bind_group(0, &swept, &[]);
                pass.dispatch_workgroups(256, 8, 1);
            }
            gpu.stamp(&mut enc, stamps, 0, Some(64));
            let mut at = 1;
            for group in steps.chunks(if apart { 1 } else { steps.len() }) {
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    for (kernel, bind, g) in group {
                        pass.set_pipeline(kernel);
                        pass.set_bind_group(0, bind, &[]);
                        pass.dispatch_workgroups(g.0, g.1, g.2);
                    }
                }
                gpu.stamp(&mut enc, stamps, at, None);
                at += 1;
            }
            gpu.queue.submit([enc.finish()]);
            gpu.wait();
            let t = gpu.stamped(stamps, at);
            if apart {
                let mut by = [0f64; 4];
                (0..steps.len()).for_each(|s| by[s % 4] += (t[s + 1] - t[s]) as f64 / 1e6);
                parts[i].push(by);
            } else {
                seen[i].push((t[1] - t[0]) as f64 / 1e6);
            }
        }
    }
    let middle = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        (v[v.len() / 2], v[0])
    };
    for (i, (name, steps)) in ways.iter().enumerate() {
        // The outputs of a run of its own.
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&x0, 0, &x, 0, x.size());
        gpu.queue.submit([enc.finish()]);
        let list: Vec<(&ComputePipeline, &BindGroup, (u32, u32, u32))> = steps.iter().map(|(a, b, g)| (*a, b, *g)).collect();
        let got = crate::kq::read_back(&gpu, &list, &out, count * d);
        let want = first_out.get_or_insert_with(|| got.clone());
        let other = got.iter().zip(want.iter()).filter(|(a, b)| a != b).count();
        let (median, best) = middle(seen[i].clone());
        let by: Vec<String> = (0..4).map(|s| format!("{:.3}", middle(parts[i].iter().map(|p| p[s]).collect()).0)).collect();
        println!("  {name:<56} {median:>7.3} ({best:.3}); norm, down, low-rank, up and output: {}{}", by.join(", "), if other == 0 { String::new() } else { format!("; {other} words OTHERS") });
    }
}
