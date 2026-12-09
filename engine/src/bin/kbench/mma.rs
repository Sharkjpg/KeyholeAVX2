//! kbench's side of the card's matrix units (keyhole_engine::mma).
//!
//!   kbench mma probe     whether the device runs a kernel the engine wrote as SPIR-V with
//!                        cooperative matrices: the products the driver lists, then one product of
//!                        16 x 16 f16 matrices into f32 and one of int8 into int32, a component-wise
//!                        product with matrices loaded with a stride of 0, and which components a
//!                        thread holds, each against the CPU

use crate::kq::read_back;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::mma;

pub fn probe() {
    let gpu = Gpu::new().expect("a GPU");
    println!("{}: matrix units enabled: {}", gpu.name, gpu.mma);
    for s in mma::shapes() {
        println!("  offered: {s}");
    }
    if !gpu.mma {
        return;
    }
    // A and B in quarters and halves, exact in f16, and their products' sums exact in f32.
    let a = |m: usize, k: usize| ((m * 7 + k * 3) % 9) as f32 / 4.0 - 1.0;
    let b = |k: usize, n: usize| ((n * 5 + k) % 7) as f32 / 2.0 - 1.5;
    let ai = |m: usize, k: usize| ((m * 13 + k * 7) % 255) as i32 - 127;
    let bi = |k: usize, n: usize| ((n * 11 + k * 5) % 256) as i32 - 128;
    let d = |m: usize| 1.0 + m as f32 / 8.0;
    let e = |n: usize| 2.0 - n as f32 / 16.0;
    let mut inp = vec![0u32; 1056];
    for i in 0..16 {
        for j in 0..16 {
            inp[i * 16 + j] = a(i, j).to_bits(); // A row by row
            inp[256 + i * 16 + j] = b(j, i).to_bits(); // B column by column: column i, row j
            inp[512 + i * 16 + j] = ai(i, j) as u32;
            inp[768 + i * 16 + j] = bi(j, i) as u32;
        }
        inp[1024 + i] = d(i).to_bits();
        inp[1040 + i] = e(i).to_bits();
    }
    let words = mma::probe();
    println!("the probe: {} words of SPIR-V", words.len());
    let kernel = gpu.spirv_kernel(&words, &[false, false]);
    let out = gpu.storage(1028 * 4);
    let inp_b = gpu.weights(&inp.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
    let bind = gpu.bind(&kernel, &[&out, &inp_b]);
    let got: Vec<f32> = read_back(&gpu, &[(&kernel, &bind, (1, 1, 1))], &out, 1028).into_iter().map(f32::from_bits).collect();
    let (mut bad_h, mut bad_i, mut bad_g) = (0, 0, 0);
    for m in 0..16 {
        for n in 0..16 {
            let want: f32 = (0..16).map(|k| a(m, k) * b(k, n)).sum();
            let wanti: i64 = (0..16).map(|k| ai(m, k) as i64 * bi(k, n) as i64).sum();
            let wantg = want * d(m) * e(n) + want * 0.5;
            bad_h += (got[m * 16 + n] != want) as usize;
            bad_i += (got[256 + m * 16 + n] != wanti as f32) as usize;
            bad_g += (got[512 + m * 16 + n] != wantg) as usize;
        }
    }
    println!("f16 x f16 -> f32: {} of 256 components as the CPU's{}", 256 - bad_h, if bad_h > 0 { format!(" (first: got {} for {})", got[0], (0..16).map(|k| a(0, k) * b(k, 0)).sum::<f32>()) } else { String::new() });
    println!("int8 x int8 -> int32: {} of 256 as the CPU's{}", 256 - bad_i, if bad_i > 0 { format!(" (first: got {} for {})", got[256], (0..16).map(|k| ai(0, k) as i64 * bi(k, 0) as i64).sum::<i64>()) } else { String::new() });
    println!("(A B) d e + (A B) / 2, d and e loaded with a stride of 0: {} of 256 as the CPU's", 256 - bad_g);
    println!("components a thread holds: {}, the subgroup's size {}, subgroups a workgroup {}", got[1024], got[1025], got[1026]);
    let held: Vec<String> = (0..64).map(|t| (0..4).map(|j| format!("{}", got[768 + 4 * t + j] as u32)).collect::<Vec<_>>().join(",")).collect();
    println!("thread t's first four components (16 r + c): {}", held.join(" "));
}

/// Qwen4-35B-A3B's dense Q8_0 products of a piece (as qread.rs lists them): name, rows, columns,
/// runs a piece.
const PRODUCTS: [(&str, usize, usize, usize); 8] = [
    ("hc_attn_down, hc_ffn_down", 260, 8192, 80),
    ("hc_attn_up, hc_ffn_up", 8192, 256, 80),
    ("linear: q,k,v,z,b,a", 12352, 2048, 30),
    ("linear: out", 2048, 4096, 30),
    ("attention: q,k,v", 9216, 2048, 10),
    ("attention: out", 2048, 4096, 10),
    ("shared: gate, up", 1024, 2048, 40),
    ("shared: down", 2048, 512, 40),
];

/// kbench mma q8 [COUNT] [ROUNDS] [ALL]: a piece's Q8_0 products on the matrix units
/// (keyhole_engine::mma::q8) against the batch's kernel as the engine makes it (qwen4_kernels::batch):
/// random int8 quants with scales of 2^-7 to 2^-6, inputs of a spread like a layer's (each
/// position's numbers of 1 times a scale of 2^-6 to 2^6, one in 64 of them 30 times larger); each
/// kernel's outputs at eight positions against the CPU in f64, as the largest error over the sum of
/// the products' magnitudes; the matrix units' bits run again, and with the positions moved by 5
/// (a position's bits whatever the tile it falls in); us a matrix at the median of ROUNDS rounds in
/// alternation. The largest product alone unless ALL.
pub fn q8(count: usize, rounds: usize, all: bool) {
    use crate::kq::{alternation, pass};
    use crate::model::Rng;
    use keyhole_engine::qwen4_kernels as k;
    use wgpu::BufferUsages;
    let gpu = Gpu::new().expect("a GPU");
    assert!(gpu.mma, "the matrix units are not enabled on this device");
    let stamps = gpu.stamps(2);
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &k::pos(0, count));
    let shapes = [mma::SHAPE, mma::Shape { rt: 128, pt: 64, tr: 4, tp: 2 }, mma::Shape { rt: 64, pt: 128, tr: 2, tp: 4 }, mma::Shape { rt: 128, pt: 128, tr: 4, tp: 4 }];
    println!("a piece of {count} positions; us a matrix at the median of {rounds} rounds in alternation, and T multiply-adds a second");
    let mut piece = vec![0f64; 1 + shapes.len()];
    for (seed, &(name, rows, cols, runs)) in PRODUCTS.iter().enumerate().filter(|(_, p)| all || p.1 == 12352) {
        let blocks = cols / 32;
        let mut r = Rng::new(31 + seed as u64);
        let quants: Vec<i8> = (0..rows * cols).map(|_| (r.next() >> 56) as u8 as i8).collect();
        let scales: Vec<u16> = (0..rows * blocks).map(|_| 0x2000 | (r.next() >> 54) as u16 & 0x3ff).collect();
        let mut wbytes: Vec<u8> = quants.iter().map(|&q| q as u8).collect();
        wbytes.extend(scales.iter().flat_map(|s| s.to_le_bytes()));
        let scale_of = |row: usize, b: usize| f16_to_f32(scales[row * blocks + b]) as f64;
        let mut xs = vec![0f32; count * cols];
        for p in 0..count {
            let spread = (2f32).powf(r.unit() * 12.0 - 6.0);
            for v in xs[p * cols..(p + 1) * cols].iter_mut() {
                let big = if r.next().is_multiple_of(64) { 30.0 } else { 1.0 };
                *v = (r.unit() * 2.0 - 1.0) * spread * big;
            }
        }
        let xbytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w = gpu.weights(&wbytes);
        let x = gpu.weights(&xbytes);
        let shift = 5;
        let x_moved = gpu.weights(&xbytes[shift * cols * 4..]);
        let y = gpu.storage((count * rows * 4) as u64);
        // Today's batch kernel.
        let period = k::period(cols / 4);
        let constants = [("ROWS", rows as f64), ("BLOCKS", blocks as f64), ("PERIOD", period as f64)];
        let old = gpu.kernel(&k::batch(k::q8(k::RB, k::TB), rows, cols), &constants);
        let old_bind = gpu.bind(&old, &[&params, &w, &x, &y]);
        let old_grid = (count.div_ceil(k::TB) as u32, 256, k::tiles(rows, period).div_ceil(256) as u32);
        let got_old = read_back(&gpu, &[(&old, &old_bind, old_grid)], &y, count * rows);
        // The matrix units, by shape.
        let kernels: Vec<wgpu::ComputePipeline> = shapes.iter().map(|&sh| gpu.spirv_kernel(&mma::q8(rows as u32, blocks as u32, sh), &[true, false, false, false])).collect();
        let binds: Vec<wgpu::BindGroup> = kernels.iter().map(|kn| gpu.bind(kn, &[&params, &w, &x, &y])).collect();
        let grids: Vec<(u32, u32, u32)> = shapes.iter().map(|sh| sh.grid(rows, count)).map(|g| (g[0], g[1], g[2])).collect();
        let got: Vec<Vec<u32>> = (0..shapes.len()).map(|s| read_back(&gpu, &[(&kernels[s], &binds[s], grids[s])], &y, count * rows)).collect();
        let again = read_back(&gpu, &[(&kernels[0], &binds[0], grids[0])], &y, count * rows);
        let params_moved = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&params_moved, 0, &k::pos(0, count - shift));
        let bind_moved = gpu.bind(&kernels[0], &[&params_moved, &w, &x_moved, &y]);
        let moved = read_back(&gpu, &[(&kernels[0], &bind_moved, mma::SHAPE.grid(rows, count - shift).into())], &y, (count - shift) * rows);
        let same_moved = (0..count - shift).all(|p| moved[p * rows..(p + 1) * rows] == got[0][(p + shift) * rows..(p + shift + 1) * rows]);
        // Against the CPU in f64 at eight positions.
        let check = [0, 1, 15, 16, 63, 64, count / 2, count - 1];
        let mut worst = vec![0f64; 1 + shapes.len()];
        let mut mean = vec![0f64; 1 + shapes.len()];
        let mut closer = 0usize;
        for &p in &check {
            for row in 0..rows {
                let (mut sum, mut size) = (0f64, 0f64);
                for b in 0..blocks {
                    let d = scale_of(row, b);
                    for kk in 0..32 {
                        let c = b * 32 + kk;
                        let v = d * quants[row * cols + c] as f64 * xs[p * cols + c] as f64;
                        sum += v;
                        size += v.abs();
                    }
                }
                let size = size.max(f64::MIN_POSITIVE);
                let errs: Vec<f64> = std::iter::once(&got_old).chain(got.iter()).map(|g| (f32::from_bits(g[p * rows + row]) as f64 - sum).abs() / size).collect();
                for (i, e) in errs.iter().enumerate() {
                    worst[i] = worst[i].max(*e);
                    mean[i] += e / (check.len() * rows) as f64;
                }
                closer += (errs[1] <= errs[0]) as usize;
            }
        }
        let all_ = [&[old.clone()][..], &kernels[..]].concat();
        let all_binds = [&[old_bind.clone()][..], &binds[..]].concat();
        let all_grids = [&[old_grid][..], &grids[..]].concat();
        let t = alternation(&gpu, stamps, rounds, all_.len(), |enc, i| pass(enc, &[(&all_[i], &all_binds[i], all_grids[i])]), |enc, i| pass(enc, &[(&all_[i], &all_binds[i], all_grids[i])]));
        let us: Vec<f64> = t.iter().map(|(m, _)| m * 1e6).collect();
        let macs = (rows * cols * count) as f64;
        println!("  {name}, {rows} x {cols}, {runs} a piece:");
        let label = |i: usize| if i == 0 { "the batch's kernel".to_string() } else { format!("matrix units {:?}", shapes[i - 1]) };
        for i in 0..all_.len() {
            let same = i == 0 || got[i - 1] == got[0];
            println!("    {}: {:.0} us ({:.2} T), error over the products' size: largest {:.2e}, mean {:.2e}{}", label(i), us[i], macs / us[i] / 1e6, worst[i], mean[i], if same { "" } else { ", NOT the bits of the first shape" });
            piece[i] += runs as f64 * us[i];
        }
        println!("    the matrix units' bits run again: {}; with the positions moved by {shift}: {}; their error no larger than the batch kernel's at {} of {} outputs", if again == got[0] { "the same" } else { "OTHER" }, if same_moved { "the same" } else { "OTHER" }, closer, check.len() * rows);
    }
    if all {
        let parts: Vec<String> = (0..piece.len()).map(|i| format!("{:.1}", piece[i] / 1e3)).collect();
        println!("the piece's Q8_0 products, ms (the batch's kernel, then the shapes): {}", parts.join("; "));
    }
}

/// kbench mma short [ROWS] [COLS] [ROUNDS]: a short run's Q8_0 product (12,352 rows of 2,048 unless given)
/// for 1, 2, 4 and 8 positions: the engine's kernel of each length as qwen4.rs `product` makes it and the
/// engine dispatches it (qwen4_kernels::q8 of 1, 2 and 4 positions a workgroup, a row a workgroup; 8 by
/// the kernel of 4 twice) against the matrix units' (mma::q8, 32 positions a workgroup), each read cold
/// (256 MB cleared before it, more than the card's cache), us at the median of ROUNDS rounds in
/// alternation; and whether the matrix units give a position the same bits whatever the run.
pub fn short(rows: usize, cols: usize, rounds: usize) {
    use crate::kq::{alternation, pass};
    use crate::model::Rng;
    use keyhole_engine::qwen4_kernels as k;
    use wgpu::BufferUsages;
    let gpu = Gpu::new().expect("a GPU");
    assert!(gpu.mma, "the matrix units are not enabled on this device");
    let stamps = gpu.stamps(2);
    let blocks = cols / 32;
    let mut r = Rng::new(7);
    let quants: Vec<i8> = (0..rows * cols).map(|_| (r.next() >> 56) as u8 as i8).collect();
    let scales: Vec<u16> = (0..rows * blocks).map(|_| 0x2000 | (r.next() >> 54) as u16 & 0x3ff).collect();
    let mut wbytes: Vec<u8> = quants.iter().map(|&q| q as u8).collect();
    wbytes.extend(scales.iter().flat_map(|s| s.to_le_bytes()));
    let xs: Vec<u8> = (0..8 * cols).flat_map(|_| ((r.unit() * 2.0 - 1.0) as f32).to_le_bytes()).collect();
    let (w, x, y) = (gpu.weights(&wbytes), gpu.weights(&xs), gpu.storage((8 * rows * 4) as u64));
    let big = gpu.storage(256 << 20);
    let constants = [("ROWS", rows as f64), ("BLOCKS", blocks as f64)];
    let mine: Vec<wgpu::ComputePipeline> = [1, 2, 4].iter().map(|&t| gpu.kernel(&k::q8(1, t), &constants)).collect();
    let sh = mma::Shape { rt: 64, pt: 32, tr: 2, tp: 1 };
    let unit = gpu.spirv_kernel(&mma::q8(rows as u32, blocks as u32, sh), &[true, false, false, false]);
    let lines = rows.div_ceil(256) as u32;
    println!("{rows} x {cols} in Q8_0, read cold; us at the median of {rounds} rounds in alternation");
    let mut first = vec![];
    for n in [1usize, 2, 4, 8] {
        let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&params, 0, &k::pos(0, n));
        let (kernel, groups) = match n {
            1 => (&mine[0], (1, 256, lines)),
            2 => (&mine[1], (1, 256, lines)),
            4 => (&mine[2], (1, 256, lines)),
            _ => (&mine[2], (2, 256, lines)),
        };
        let bind = gpu.bind(kernel, &[&params, &w, &x, &y]);
        let ubind = gpu.bind(&unit, &[&params, &w, &x, &y]);
        let g = sh.grid(rows, n);
        let ugroups = (g[0], g[1], g[2]);
        let got = read_back(&gpu, &[(&unit, &ubind, ugroups)], &y, n * rows);
        if n == 1 {
            first = got[..rows].to_vec();
        }
        let same = got[..rows] == first[..];
        let t = alternation(&gpu, stamps, rounds, 2, |enc, _| enc.clear_buffer(&big, 0, None), |enc, i| match i {
            0 => pass(enc, &[(kernel, &bind, groups)]),
            _ => pass(enc, &[(&unit, &ubind, ugroups)]),
        });
        println!("  {n} positions: the engine's kernel {:.0} us, the matrix units {:.0} us; the first position's bits as in a run of 1: {}", t[0].0 * 1e6, t[1].0 * 1e6, if same { "yes" } else { "NO" });
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let (sign, exp, man) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let v = match exp {
        0 => man as f32 * (2f32).powi(-24),
        31 => f32::INFINITY,
        e => (1.0 + man as f32 / 1024.0) * (2f32).powi(e as i32 - 15),
    };
    if sign == 1 { -v } else { v }
}

/// kbench mma rate [ROUNDS] [CHAINS]: the matrix units' rate on this device (keyhole_engine::mma::rate),
/// int8 into int32 and f16 into f32: 2,048 workgroups of four subgroups, each ROUNDS rounds of
/// CHAINS independent products of 16 x 16 x 16; T multiply-adds a second and clocks a product a
/// subgroup at 2.245 GHz on 160 SIMDs.
pub fn rate(rounds: usize, chains: usize) {
    use crate::kq::{alternation, pass};
    let gpu = Gpu::new().expect("a GPU");
    assert!(gpu.mma, "the matrix units are not enabled on this device");
    let stamps = gpu.stamps(2);
    let out = gpu.storage(2048 * 256 * 4);
    let kernels: Vec<wgpu::ComputePipeline> = [false, true].iter().map(|&half| gpu.spirv_kernel(&mma::rate(rounds as u32, chains as u32, half), &[false])).collect();
    let binds: Vec<wgpu::BindGroup> = kernels.iter().map(|kn| gpu.bind(kn, &[&out])).collect();
    let t = alternation(&gpu, stamps, 3, 2, |enc, i| pass(enc, &[(&kernels[i], &binds[i], (2048, 1, 1))]), |enc, i| pass(enc, &[(&kernels[i], &binds[i], (2048, 1, 1))]));
    for (i, name) in ["int8 into int32", "f16 into f32"].iter().enumerate() {
        let products = 2048.0 * 4.0 * rounds as f64 * chains as f64;
        let macs = products * 4096.0;
        let clocks = t[i].0 * 2.245e9 * 160.0 / products;
        println!("{name}: {:.3} ms, {:.1} T multiply-adds a second, {:.1} clocks a product a SIMD", t[i].0 * 1e3, macs / t[i].0 / 1e12, clocks);
    }
}

/// kbench mma isa [SHAPE]: the machine code of the long piece's Q8_0 product on the matrix units
/// (12,352 rows of 2,048) as the driver compiles it, through VK_AMD_shader_info on a device of its
/// own with the cooperative matrices enabled: the disassembly on stdout, its registers on stderr.
/// SHAPE: rt,pt,tr,tp (128,64,4,2 unless given).
pub fn isa(shape: Option<&str>) {
    use ash::vk;
    let sh = shape.map_or(mma::SHAPE, |s| {
        let v: Vec<u32> = s.split(',').map(|n| n.parse().expect("a number")).collect();
        mma::Shape { rt: v[0], pt: v[1], tr: v[2], tp: v[3] }
    });
    let words = mma::q8(12352, 64, sh);
    // Safety: plain Vulkan calls on objects made here and used in order; nothing is freed while in use.
    unsafe {
        let entry = ash::Entry::load().expect("Vulkan");
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).expect("an instance");
        let physical = instance.enumerate_physical_devices().expect("devices").into_iter().find(|&p| instance.get_physical_device_properties(p).device_type == vk::PhysicalDeviceType::DISCRETE_GPU).expect("a discrete GPU");
        let extensions = [ash::amd::shader_info::NAME.as_ptr(), ash::khr::cooperative_matrix::NAME.as_ptr()];
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&priorities)];
        let mut matrices = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default().shader_float16(true).shader_int8(true);
        let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&extensions).push_next(&mut matrices).push_next(&mut v12);
        let device = instance.create_device(physical, &info, None).expect("a device with VK_AMD_shader_info and cooperative matrices");
        let shader = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).expect("a shader module");
        let kinds = [vk::DescriptorType::UNIFORM_BUFFER, vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorType::STORAGE_BUFFER, vk::DescriptorType::STORAGE_BUFFER];
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = kinds.iter().enumerate().map(|(b, &k)| vk::DescriptorSetLayoutBinding::default().binding(b as u32).descriptor_type(k).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect();
        let sets = [device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).expect("a set's layout")];
        let layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sets), None).expect("a pipeline's layout");
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader).name(c"main");
        let pipeline = device.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None).expect("a pipeline")[0];
        let amd = ash::amd::shader_info::Device::new(&instance, &device);
        let text = amd.get_shader_info_disassembly(pipeline, vk::ShaderStageFlags::COMPUTE).expect("the disassembly");
        println!("{}", String::from_utf8_lossy(&text).trim_end_matches('\0'));
        let s = amd.get_shader_info_statistics(pipeline, vk::ShaderStageFlags::COMPUTE).expect("the statistics");
        let r = s.resource_usage;
        eprintln!("{sh:?}: {} VGPRs, {} SGPRs, {} bytes of workgroup memory, {} of scratch a thread", r.num_used_vgprs, r.num_used_sgprs, r.lds_usage_size_in_bytes, r.scratch_mem_usage_in_bytes);
    }
}
