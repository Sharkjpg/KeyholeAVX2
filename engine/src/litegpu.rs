//! The GPU for the paths of GLM-4.7-Flash (`glm4lite`) and NemoChonk-Nano (`nemochonk`): their matrices' products in
//! VRAM, the experts VRAM does not hold computed on the CPU while the GPU computes the others, and the tiers that
//! decide which experts are in VRAM, which in RAM and which are read from the drive.
//!
//! **One order of sums, wherever a product runs.** A product on the GPU is Qwen4's kernel (`kquant_kernels::product`,
//! one row a half-workgroup): 32 threads, thread k summing the row's units of 32 weights k, k + 32, ..., a unit's 8
//! vec4 each by four fused multiply-adds in order (x, y, z, w) into its one sum, then the 32 sums halved (16, 8, 4, 2,
//! 1). `gpu_dot` is that order on the CPU, for the matrices that are not in VRAM (the experts of RAM and of the drive,
//! a matrix whose rows are not whole blocks of 256): an expert gives the same bits wherever it is, so the tiers, and
//! the moves between them, never change the text. That holds where the device fuses `fma` (RDNA4 does; llvmpipe, the
//! cloud VM's software device, does not: there the two agree to the rounding, and the tests say which they saw). The
//! GPU mode is not the exact CPU path's order (`glm4lite::mat`'s 16 lanes): its logits are a different rounding of the
//! same sums, a KL of about 1e-12 from them on the small models (results/lite-gpu.md).
//!
//! **What is on the GPU.** The products of every matrix whose rows are whole blocks of 256 weights. The norms, the
//! rotations, the router, the activations and the attention stay on the CPU, so that their exp, tanh and sqrt are the
//! CPU's (a GPU's exp is the device's own): a written token's logits do not depend on what is in VRAM. MLA's attention
//! kernel and GDP's (`glm4lite::kernels`, `nemochonk::kernels`) are checked against the CPU apart and are the next to
//! be moved in.
//!
//! **Packings in VRAM**: the K-quants as `kquant_kernels::pack` lays them out; MXFP4 as 16 bytes of codes a block (one
//! vec4), the blocks' exponents after them, 16 to a vec4; Q8_0 as 32 bytes of codes a block (two vec4), the blocks'
//! fp16 scales after them, 8 to a vec4; F32, F16, BF16, Q4_0, IQ4_NL and Q5_1 decoded to f32 (their decode is exact,
//! so the products are those of the file's weights). Each decodes a weight to the f32 ggml's dequantize_row gives.

use crate::glm4lite::mat::{self, Mat};
use crate::gguf;
use crate::kquant_kernels;
use crate::kquants::Kq;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use wgpu::util::DeviceExt;

/// How a matrix's row is decoded and where its units' weights meet the input (each packing's `place`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Kq(Kq),
    Mxfp4,
    Q8,
    Plain,
}

impl Kind {
    /// The packing a matrix of ggml type `typ` takes on the GPU.
    pub fn of(typ: u32) -> Kind {
        match Kq::of(typ) {
            Some(kq) => Kind::Kq(kq),
            None if typ == gguf::MXFP4 => Kind::Mxfp4,
            None if typ == gguf::Q8_0 => Kind::Q8,
            None => Kind::Plain,
        }
    }

    /// A number for it (the pipelines' table).
    fn code(self) -> u32 {
        match self {
            Kind::Kq(kq) => kq.typ(),
            Kind::Mxfp4 => 1000,
            Kind::Q8 => 1001,
            Kind::Plain => 1002,
        }
    }

    /// Vec4 i (0 to 7) of unit u of a row: where its four weights are among the row's, in vec4 (kquant_kernels's place).
    #[inline(always)]
    pub fn place(self, u: usize, i: usize) -> usize {
        let a = u % 8;
        match self {
            Kind::Kq(Kq::Q4k) | Kind::Kq(Kq::Q5k) => u / 8 * 64 + a / 2 * 16 + a % 2 * 4 + i / 4 * 8 + i % 4,
            Kind::Kq(Kq::Q6k) => u / 8 * 64 + a / 4 * 32 + if a % 4 < 2 { 0 } else { 8 } + a % 2 * 4 + i / 4 * 16 + i % 4,
            _ => u * 8 + i,
        }
    }
}

/// w . x in the GPU's order (the module's header): `w` a row as ggml decodes it, in its natural order.
pub fn gpu_dot(kind: Kind, w: &[f32], x: &[f32]) -> f32 {
    debug_assert!(w.len() == x.len() && w.len() % 32 == 0);
    let units = w.len() / 32;
    let mut lanes = [0f32; 32];
    for (k, lane) in lanes.iter_mut().enumerate() {
        let mut acc = 0f32;
        let mut u = k;
        while u < units {
            for i in 0..8 {
                let p = kind.place(u, i) * 4;
                acc = w[p].mul_add(x[p], acc);
                acc = w[p + 1].mul_add(x[p + 1], acc);
                acc = w[p + 2].mul_add(x[p + 2], acc);
                acc = w[p + 3].mul_add(x[p + 3], acc);
            }
            u += 32;
        }
        *lane = acc;
    }
    let mut half = 16;
    while half > 0 {
        for l in 0..half {
            lanes[l] += lanes[l + half];
        }
        half /= 2;
    }
    lanes[0]
}

/// ys[i] = W xs[i] in the GPU's order, on the CPU (the engine's threads where the matrix is large).
pub fn cpu_many(w: &Mat, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let kind = Kind::of(w.typ);
    let mut ys = vec![vec![0f32; w.rows]; xs.len()];
    if xs.is_empty() {
        return ys;
    }
    assert!(w.cols % 32 == 0, "a product in the GPU's order needs rows of whole units of 32 weights, and these are {}", w.cols);
    let outs: Vec<usize> = ys.iter_mut().map(|y| y.as_mut_ptr() as usize).collect();
    let task = 32;
    let work = |t: usize| {
        let mut row = vec![0f32; w.cols];
        for r in t * task..((t + 1) * task).min(w.rows) {
            w.row(r, &mut row);
            for (x, &y) in xs.iter().zip(&outs) {
                // Safety: each task writes rows of its own of every output.
                unsafe { *(y as *mut f32).add(r) = gpu_dot(kind, &row, x) };
            }
        }
    };
    let tasks = w.rows.div_ceil(task);
    if w.rows * w.cols * xs.len() >= 1 << 18 {
        crate::cpu::run(tasks, &work);
    } else {
        (0..tasks).for_each(work);
    }
    ys
}

/// MXFP4's decode step for PRODUCT (the layout in the module's header).
const MXFP4: &str = r#"
const LV = array<f32, 16>(0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0);

struct Unit {
    codes: vec4<u32>,
    d: f32,
}

fn e8m0_half(e: u32) -> f32 {
    if (e < 2u) {
        return bitcast<f32>(0x00200000u << e);
    }
    return bitcast<f32>((e - 1u) << 23u);
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let b = r * blocks * 8u + u;
    let ev = w[m + rows * blocks * 8u + b / 16u];
    let word = ev[(b % 16u) / 4u];
    return Unit(w[m + b], e8m0_half((word >> ((b % 4u) * 8u)) & 255u));
}

fn weights(n: Unit, i: u32) -> vec4<f32> {
    // Weights 4i to 4i + 3: below 16, the low nibbles of bytes 4i..; from 16, the high nibbles of bytes 4i - 16...
    let word = n.codes[i % 4u];
    let sh = select(4u, 0u, i < 4u);
    return vec4<f32>(LV[(word >> sh) & 15u], LV[(word >> (8u + sh)) & 15u], LV[(word >> (16u + sh)) & 15u], LV[(word >> (24u + sh)) & 15u]) * n.d;
}

fn place(u: u32, i: u32) -> u32 {
    return u * 8u + i;
}
"#;

/// Q8_0's decode step for PRODUCT.
const Q8: &str = r#"
struct Unit {
    a: vec4<u32>,
    b: vec4<u32>,
    d: f32,
}

fn unit(m: u32, rows: u32, blocks: u32, r: u32, u: u32) -> Unit {
    let bl = r * blocks * 8u + u;
    let dv = w[m + rows * blocks * 16u + bl / 8u];
    let d = unpack2x16float(dv[(bl % 8u) / 2u])[bl % 2u];
    return Unit(w[m + 2u * bl], w[m + 2u * bl + 1u], d);
}

fn weights(n: Unit, i: u32) -> vec4<f32> {
    let v = select(n.b, n.a, i < 4u);
    let word = v[i % 4u];
    let q = vec4<i32>(i32(word << 24u) >> 24u, i32(word << 16u) >> 24u, i32(word << 8u) >> 24u, i32(word) >> 24u);
    return vec4<f32>(q) * n.d;
}

fn place(u: u32, i: u32) -> u32 {
    return u * 8u + i;
}
"#;

/// The bytes a matrix takes in VRAM in its layout here.
fn layout(kind: Kind, w: &Mat) -> Vec<u8> {
    let raw = w.raw();
    match kind {
        Kind::Kq(kq) => {
            let mut dst = vec![0u8; kquant_kernels::vram_bytes(kq, w.rows, w.cols)];
            kquant_kernels::pack(kq, raw, &mut dst);
            dst
        }
        Kind::Mxfp4 => {
            let blocks = raw.len() / 17;
            let mut dst = vec![0u8; blocks * 16 + blocks.div_ceil(16) * 16];
            for (b, blk) in raw.chunks_exact(17).enumerate() {
                dst[b * 16..b * 16 + 16].copy_from_slice(&blk[1..]);
                dst[blocks * 16 + b] = blk[0];
            }
            dst
        }
        Kind::Q8 => {
            let blocks = raw.len() / 34;
            let mut dst = vec![0u8; blocks * 32 + (blocks * 2).div_ceil(16) * 16];
            for (b, blk) in raw.chunks_exact(34).enumerate() {
                dst[b * 32..b * 32 + 32].copy_from_slice(&blk[2..]);
                dst[blocks * 32 + 2 * b..blocks * 32 + 2 * b + 2].copy_from_slice(&blk[..2]);
            }
            dst
        }
        Kind::Plain => w.all().iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

/// A matrix in VRAM.
pub struct GMat {
    /// The mapped file the matrix came from, held so that no other map takes its address (the key) while it is here.
    _file: Arc<mat::Bytes>,
    buf: wgpu::Buffer,
    kind: Kind,
    rows: usize,
    cols: usize,
    pub bytes: usize,
}

/// A product submitted to the GPU and not yet read back (`Gpu::submit`, `Pending::wait`).
pub struct Pending {
    back: wgpu::Buffer,
    rows: usize,
    count: usize,
}

/// The device and the matrices it holds.
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub name: String,
    /// Whether the device is a software one (llvmpipe): for tests and the cloud VM, not for speed.
    pub soft: bool,
    /// Whether its fma is fused (one rounding), as the CPU's mul_add: then the kernels that follow the CPU's order give
    /// its bits (RDNA4 fuses; llvmpipe does not).
    pub fused: bool,
    pipes: Mutex<HashMap<(u32, usize, usize), Arc<wgpu::ComputePipeline>>>,
    mats: Mutex<HashMap<(usize, usize, usize), Arc<GMat>>>,
    /// Bytes of VRAM the matrices may take, and take.
    pub budget: usize,
    used: Mutex<usize>,
}

impl Gpu {
    /// The first Vulkan GPU that is not a CPU's (or, with `soft`, any: llvmpipe for the tests), with `budget` bytes for
    /// matrices. None where there is none, or where KEYHOLE_NO_GPU=1.
    pub fn open(soft: bool, budget: usize) -> Option<Gpu> {
        if std::env::var_os("KEYHOLE_NO_GPU").is_some_and(|v| v == "1") {
            return None;
        }
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
        let adapter = instance.enumerate_adapters(wgpu::Backends::VULKAN).into_iter().filter(|a| soft || a.get_info().device_type != wgpu::DeviceType::Cpu).max_by_key(|a| a.get_info().device_type != wgpu::DeviceType::Cpu)?;
        let info = adapter.get_info();
        let mut limits = adapter.limits();
        limits.max_compute_workgroup_storage_size = limits.max_compute_workgroup_storage_size.min(32768);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor { label: Some("lite"), required_features: wgpu::Features::empty(), required_limits: limits, memory_hints: Default::default() }, None)).ok()?;
        let mut g = Gpu { device, queue, name: format!("{} ({:?})", info.name, info.device_type), soft: info.device_type == wgpu::DeviceType::Cpu, fused: false, pipes: Default::default(), mats: Default::default(), budget, used: Mutex::new(0) };
        g.fused = probe_fma(&g);
        Some(g)
    }

    /// Bytes of VRAM the matrices take.
    pub fn used(&self) -> usize {
        *self.used.lock().unwrap()
    }

    /// Whether a matrix can be computed on the GPU: rows of whole blocks of 256 (the kernel's unit of a row's input).
    pub fn takes(w: &Mat) -> bool {
        w.cols % 256 == 0
    }

    /// Puts a matrix in VRAM if it fits the budget; gives whether it is there.
    pub fn upload(&self, w: &Mat) -> bool {
        if !Gpu::takes(w) {
            return false;
        }
        let key = w.key();
        if self.mats.lock().unwrap().contains_key(&key) {
            return true;
        }
        let kind = Kind::of(w.typ);
        let bytes = layout(kind, w);
        {
            let mut used = self.used.lock().unwrap();
            if *used + bytes.len() > self.budget {
                return false;
            }
            *used += bytes.len();
        }
        let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &bytes, usage: wgpu::BufferUsages::STORAGE });
        self.mats.lock().unwrap().insert(key, Arc::new(GMat { _file: w.span().0, buf, kind, rows: w.rows, cols: w.cols, bytes: bytes.len() }));
        true
    }

    /// Takes a matrix out of VRAM (a move to RAM).
    pub fn drop_mat(&self, w: &Mat) {
        if let Some(g) = self.mats.lock().unwrap().remove(&w.key()) {
            *self.used.lock().unwrap() -= g.bytes;
        }
    }

    pub fn holds(&self, w: &Mat) -> bool {
        self.mats.lock().unwrap().contains_key(&w.key())
    }

    fn pipe(&self, kind: Kind, rows: usize, cols: usize) -> Arc<wgpu::ComputePipeline> {
        let mut pipes = self.pipes.lock().unwrap();
        pipes
            .entry((kind.code(), rows, cols))
            .or_insert_with(|| {
                let src = match kind {
                    Kind::Kq(kq) => kquant_kernels::product(kq, 1, 1),
                    Kind::Mxfp4 => kquant_kernels::product_with_decode(MXFP4, 1, 1),
                    Kind::Q8 => kquant_kernels::product_with_decode(Q8, 1, 1),
                    Kind::Plain => kquant_kernels::plain_product(1, 1),
                };
                let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
                let constants: HashMap<String, f64> = [("ROWS".to_string(), rows as f64), ("BLOCKS".to_string(), (cols / 256) as f64)].into();
                Arc::new(self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: None,
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, zero_initialize_workgroup_memory: true },
                    cache: None,
                }))
            })
            .clone()
    }

    /// W xs[i] for every i, submitted; None where W is not in VRAM.
    pub fn submit(&self, w: &Mat, xs: &[Vec<f32>]) -> Option<Pending> {
        let g = self.mats.lock().unwrap().get(&w.key())?.clone();
        let n = xs.len();
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let input: Vec<u8> = xs.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        let x = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &input, usage });
        let y = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (n * g.rows * 4) as u64, usage, mapped_at_creation: false });
        let back = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: (n * g.rows * 4) as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        let pos = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &crate::qwen4_kernels::pos(0, n), usage: wgpu::BufferUsages::UNIFORM });
        let pipe = self.pipe(g.kind, g.rows, g.cols);
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: pos.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: g.buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: x.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: y.as_entire_binding() },
            ],
        });
        let mut e = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = e.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bg, &[]);
            let (a, b, c) = kquant_kernels::product_groups(g.rows, n, 1, 1);
            pass.dispatch_workgroups(a, b, c);
        }
        e.copy_buffer_to_buffer(&y, 0, &back, 0, (n * g.rows * 4) as u64);
        self.queue.submit([e.finish()]);
        back.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("reading a product back"));
        Some(Pending { back, rows: g.rows, count: n })
    }

    /// Waits for a product and gives it.
    pub fn wait(&self, p: Pending) -> Vec<Vec<f32>> {
        self.device.poll(wgpu::Maintain::Wait);
        let data = p.back.slice(..).get_mapped_range();
        let v: Vec<f32> = data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        drop(data);
        p.back.unmap();
        (0..p.count).map(|t| v[t * p.rows..(t + 1) * p.rows].to_vec()).collect()
    }
}

/// The products and RAM's bytes a command's flags ask for: `--gpu` (the GPU, `--vram GB` for its matrices, 14.5 by
/// default for a card of 16 GB; `--soft-gpu` takes a software device too), `--gpu-order` (the GPU's order with no
/// device), else the exact path; `--ram GB` for the experts RAM holds (24 by default for 32 GB).
pub fn from_args(args: &[String]) -> Result<(Products, usize), String> {
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let gb = |name: &str, default: f64| -> Result<usize, String> {
        let v = flag(name).map(|v| v.parse::<f64>().map_err(|e| format!("{name} {v}: {e}"))).transpose()?.unwrap_or(default);
        Ok((v * 1e9) as usize)
    };
    let ram = gb("--ram", 24.0)?;
    let has = |name: &str| args.iter().any(|a| a == name);
    if has("--gpu") || has("--soft-gpu") {
        let g = Gpu::open(has("--soft-gpu"), gb("--vram", 14.5)?).ok_or("no Vulkan GPU (and --soft-gpu not given, or KEYHOLE_NO_GPU=1)")?;
        eprintln!("GPU: {}", g.name);
        return Ok((Products::Gpu(Arc::new(g)), ram));
    }
    if has("--gpu-order") {
        return Ok((Products::GpuOrder, ram));
    }
    Ok((Products::Exact, ram))
}

/// Whether the device fuses fma (as RDNA4 does; llvmpipe does not): a + b c with one rounding.
fn probe_fma(g: &Gpu) -> bool {
    let src = "@group(0) @binding(0) var<storage, read_write> v: array<f32>;\n@compute @workgroup_size(1)\nfn main() { v[3] = fma(v[0], v[1], v[2]); }\n";
    let (a, b, c) = (1.0f32 + f32::EPSILON, 1.0f32 - f32::EPSILON, -1.0f32);
    let data: Vec<u8> = [a, b, c, 0.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let buf = g.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &data, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC });
    let module = g.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
    let pipe = g.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
    let bg = g.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &[wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() }] });
    let back = g.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 16, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut e = g.device.create_command_encoder(&Default::default());
    {
        let mut p = e.begin_compute_pass(&Default::default());
        p.set_pipeline(&pipe);
        p.set_bind_group(0, &bg, &[]);
        p.dispatch_workgroups(1, 1, 1);
    }
    e.copy_buffer_to_buffer(&buf, 0, &back, 0, 16);
    g.queue.submit([e.finish()]);
    back.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
    g.device.poll(wgpu::Maintain::Wait);
    let v = f32::from_le_bytes(back.slice(..).get_mapped_range()[12..16].try_into().unwrap());
    v == a.mul_add(b, c)
}

/// Where a model's products run: its exact CPU path's order, or the GPU's (products in VRAM where the matrix is, the
/// rest in the same order on the CPU).
#[derive(Clone, Default)]
pub enum Products {
    #[default]
    Exact,
    Gpu(Arc<Gpu>),
    /// The GPU's order with no device: what a GPU mode computes, all of it on the CPU (the tests, and the PC's check
    /// that a matrix's bits do not depend on where it is).
    GpuOrder,
}

impl Products {
    /// W xs[i] for every i.
    pub fn many(&self, w: &Mat, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        match self {
            Products::Exact => {
                let mut ys = vec![vec![0f32; w.rows]; xs.len()];
                let xr: Vec<&[f32]> = xs.iter().map(|x| x.as_slice()).collect();
                let mut yr: Vec<&mut [f32]> = ys.iter_mut().map(|y| y.as_mut_slice()).collect();
                w.gemv_many(&xr, &mut yr);
                ys
            }
            Products::Gpu(g) => match g.submit(w, xs) {
                Some(p) => g.wait(p),
                None => cpu_many(w, xs),
            },
            Products::GpuOrder => cpu_many(w, xs),
        }
    }

    pub fn gpu(&self) -> Option<&Gpu> {
        match self {
            Products::Gpu(g) => Some(g),
            _ => None,
        }
    }

    /// A layer's experts: job k is (its matrices, the inputs of the positions that picked it). Those whose first
    /// matrices are in VRAM go to the GPU first; the CPU computes the others meanwhile; then the GPU's activations
    /// (on the CPU, for the CPU's exp and tanh) and their last products. `mats` are [gate, up, down] (`act` SwiGlu) or
    /// [up, down] (`act` Relu2). Each output is the bits it has wherever its expert is.
    pub fn experts(&self, jobs: &[(Vec<Mat>, Vec<Vec<f32>>)], act: Act) -> Vec<Vec<Vec<f32>>> {
        let run_cpu = |mats: &[Mat], xs: &[Vec<f32>]| -> Vec<Vec<f32>> {
            let h = act.apply(mats.iter().take(mats.len() - 1).map(|m| self.many_cpu(m, xs)).collect());
            self.many_cpu(mats.last().unwrap(), &h)
        };
        let Some(g) = self.gpu() else {
            return jobs.iter().map(|(m, xs)| run_cpu(m, xs)).collect();
        };
        let mut out: Vec<Option<Vec<Vec<f32>>>> = vec![None; jobs.len()];
        // The GPU's first products, submitted.
        let firsts: Vec<Option<Vec<Pending>>> = jobs
            .iter()
            .map(|(m, xs)| {
                let ins = &m[..m.len() - 1];
                if ins.iter().all(|w| g.holds(w)) && g.holds(m.last().unwrap()) {
                    Some(ins.iter().map(|w| g.submit(w, xs).unwrap()).collect())
                } else {
                    None
                }
            })
            .collect();
        // The CPU's experts meanwhile.
        for (k, (m, xs)) in jobs.iter().enumerate() {
            if firsts[k].is_none() {
                out[k] = Some(run_cpu(m, xs));
            }
        }
        // The GPU's: activations, then their last products, all submitted before any is waited for.
        let lasts: Vec<(usize, Pending)> = firsts
            .into_iter()
            .enumerate()
            .filter_map(|(k, f)| f.map(|ps| (k, ps)))
            .map(|(k, ps)| {
                let parts: Vec<Vec<Vec<f32>>> = ps.into_iter().map(|p| g.wait(p)).collect();
                let h = act.apply(parts);
                (k, g.submit(jobs[k].0.last().unwrap(), &h).unwrap())
            })
            .collect();
        for (k, p) in lasts {
            out[k] = Some(g.wait(p));
        }
        out.into_iter().map(Option::unwrap).collect()
    }

    fn many_cpu(&self, w: &Mat, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        match self {
            Products::Exact => self.many(w, xs),
            _ => cpu_many(w, xs),
        }
    }
}

/// An expert's activation between its first products and its last.
#[derive(Clone, Copy, Debug)]
pub enum Act {
    /// silu(gate) * up (GLM-4.7-Flash's).
    SwiGlu,
    /// relu(16 tanh(up / 16))^2 (NemoChonk-Nano's).
    Relu2,
}

impl Act {
    fn apply(self, parts: Vec<Vec<Vec<f32>>>) -> Vec<Vec<f32>> {
        match self {
            Act::SwiGlu => parts[0].iter().zip(&parts[1]).map(|(g, u)| g.iter().zip(u).map(|(&g, &u)| crate::glm4lite::silu(g) * u).collect()).collect(),
            Act::Relu2 => parts[0].iter().map(|u| u.iter().map(|&v| crate::nemochonk::relu2(v)).collect()).collect(),
        }
    }
}

/// Where a model's experts live: the plan of the tiers. VRAM takes every fixed matrix first, then the experts most
/// often picked so far (by the counts given; at the start, in the order of the layers), as the budget allows; RAM
/// the next, as its budget allows, read in and locked where the limit lets; the rest stays on the drive, read a page
/// at a time when picked (the file's memory map: the NVMe tier).
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Tiers {
    pub vram: Vec<usize>,
    pub ram: Vec<usize>,
    pub drive: Vec<usize>,
    pub vram_bytes: usize,
    pub ram_bytes: usize,
    pub drive_bytes: usize,
}

impl Tiers {
    /// The plan for experts of `sizes` bytes each (in VRAM's layout and the file's, which are the same but for the
    /// tails), with `counts` picks each so far, `vram` and `ram` bytes free for them. Ties in counts go to the lower
    /// expert, so a plan is the same on every run.
    pub fn plan(sizes: &[usize], counts: &[u64], vram: usize, ram: usize) -> Tiers {
        let mut order: Vec<usize> = (0..sizes.len()).collect();
        order.sort_by(|&a, &b| counts[b].cmp(&counts[a]).then(a.cmp(&b)));
        let mut t = Tiers::default();
        for e in order {
            if t.vram_bytes + sizes[e] <= vram {
                t.vram.push(e);
                t.vram_bytes += sizes[e];
            } else if t.ram_bytes + sizes[e] <= ram {
                t.ram.push(e);
                t.ram_bytes += sizes[e];
            } else {
                t.drive.push(e);
                t.drive_bytes += sizes[e];
            }
        }
        t.vram.sort_unstable();
        t.ram.sort_unstable();
        t.drive.sort_unstable();
        t
    }
}

/// A model's experts as the tiers handle them: every expert's matrices, flat (layer by layer, expert by expert).
pub struct Placement {
    pub experts: Vec<Vec<Mat>>,
    pub counts: Vec<u64>,
    pub tiers: Tiers,
}

impl Placement {
    pub fn new(experts: Vec<Vec<Mat>>) -> Placement {
        let n = experts.len();
        Placement { experts, counts: vec![0; n], tiers: Tiers::default() }
    }

    /// Bytes of each expert, as stored.
    pub fn sizes(&self) -> Vec<usize> {
        self.experts.iter().map(|m| m.iter().map(|w| w.span().2).sum()).collect()
    }

    /// Plans the tiers by the counts so far and moves the experts to them: into VRAM (the GPU's budget left after the
    /// fixed matrices), into RAM (read in, locked where the limit lets) or left on the drive. Gives the moves made.
    pub fn place(&mut self, gpu: Option<&Gpu>, ram: usize) -> usize {
        let sizes = self.sizes();
        let vram = gpu.map_or(0, |g| g.budget.saturating_sub(g.used() - self.tiers.vram.iter().map(|&e| sizes[e]).sum::<usize>().min(g.used())));
        let plan = Tiers::plan(&sizes, &self.counts, if gpu.is_some_and(|_| self.experts.iter().all(|m| m.iter().all(Gpu::takes))) { vram } else { 0 }, ram);
        let mut moves = 0;
        if let Some(g) = gpu {
            for &e in &self.tiers.vram {
                if plan.vram.binary_search(&e).is_err() {
                    self.experts[e].iter().for_each(|w| g.drop_mat(w));
                    moves += 1;
                }
            }
            for &e in &plan.vram {
                if self.experts[e].iter().any(|w| !g.holds(w)) {
                    if self.experts[e].iter().all(|w| g.upload(w)) {
                        moves += 1;
                    } else {
                        self.experts[e].iter().for_each(|w| g.drop_mat(w));
                    }
                }
            }
        }
        for (list, ram) in [(&plan.ram, true), (&plan.drive, false), (&plan.vram, false)] {
            for &e in list {
                for w in &self.experts[e] {
                    let (bytes, start, len) = w.span();
                    bytes.advise(start, len, ram);
                }
            }
        }
        self.tiers = plan;
        moves
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glm4lite::mat::Bytes;
    use crate::glm4lite::tests::Rng;

    /// A matrix of `typ` with random weights, in a file of its own.
    fn matrix(name: &str, typ: u32, rows: usize, cols: usize, seed: u64) -> Mat {
        let mut r = Rng::new(seed);
        let raw: Vec<u8> = match typ {
            gguf::F32 => (0..rows * cols).flat_map(|_| r.normal().to_le_bytes()).collect(),
            gguf::MXFP4 => (0..rows * cols / 32).flat_map(|_| {
                let mut b = vec![(124 + r.u64() % 4) as u8];
                b.extend((0..16).map(|_| r.u64() as u8));
                b
            }).collect(),
            gguf::Q8_0 => (0..rows * cols / 32).flat_map(|_| {
                let mut b = half::f16_bits(0.01 + (r.u64() % 100) as f32 * 1e-4).to_vec();
                b.extend((0..32).map(|_| r.u64() as u8));
                b
            }).collect(),
            t => crate::glm4lite::tests::pack(&mut r, t, rows * cols, 0.05),
        };
        let path = std::env::temp_dir().join(format!("keyhole-litegpu-{}-{name}.bin", std::process::id()));
        std::fs::write(&path, &raw).unwrap();
        Mat::new(Bytes::open(&path).unwrap(), 0, typ, rows, cols).unwrap()
    }

    mod half {
        pub fn f16_bits(v: f32) -> [u8; 2] {
            let bits = v.to_bits();
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let h = (((exp as u32) << 10) | ((bits & 0x7fffff) >> 13)) as u16;
            h.to_le_bytes()
        }
    }

    fn fuses(g: &Gpu) -> bool {
        g.fused
    }

    #[test]
    fn a_product_on_the_gpu_is_the_cpus_in_its_order() {
        let Some(g) = Gpu::open(true, 1 << 30) else { return };
        let fused = fuses(&g);
        eprintln!("device: {} (fma fused: {fused})", g.name);
        for (k, typ) in [gguf::F32, gguf::Q8_0, gguf::MXFP4, gguf::Q4_K].into_iter().enumerate() {
            let w = matrix(&format!("p{k}"), typ, 300, 512, 30 + k as u64);
            assert!(g.upload(&w));
            let mut r = Rng::new(40 + k as u64);
            let xs: Vec<Vec<f32>> = (0..3).map(|_| (0..512).map(|_| r.normal()).collect()).collect();
            let gpu = g.wait(g.submit(&w, &xs).unwrap());
            let cpu = cpu_many(&w, &xs);
            let (mut same, mut worst, mut top) = (0, 0f32, 0f32);
            for (a, b) in gpu.iter().flatten().zip(cpu.iter().flatten()) {
                same += (a.to_bits() == b.to_bits()) as usize;
                worst = worst.max((a - b).abs());
                top = top.max(b.abs());
            }
            eprintln!("{}: {same} of {} the same bits, largest difference {worst:.3e} of {top:.3e}", gguf::type_name(typ), 900);
            if fused {
                assert_eq!(same, 900, "{}", gguf::type_name(typ));
            } else {
                assert!(worst <= 1e-5 * top.max(1.0), "{}: {worst}", gguf::type_name(typ));
            }
            // And the exact path's order, a different rounding of the same sums.
            let mut ys = vec![vec![0f32; 300]; 3];
            let xr: Vec<&[f32]> = xs.iter().map(|x| x.as_slice()).collect();
            let mut yr: Vec<&mut [f32]> = ys.iter_mut().map(|y| y.as_mut_slice()).collect();
            w.gemv_many(&xr, &mut yr);
            ys.iter().flatten().zip(cpu.iter().flatten()).for_each(|(a, b)| assert!((a - b).abs() <= 1e-4 * top.max(1.0)));
        }
    }

    fn bits(rows: &[Vec<f32>]) -> Vec<u32> {
        rows.iter().flatten().map(|v| v.to_bits()).collect()
    }

    fn close(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
        a.iter().flatten().zip(b.iter().flatten()).fold(0f32, |m, (x, y)| m.max((x - y).abs()))
    }

    #[test]
    fn glm_on_the_gpu_is_its_order_on_the_cpu_wherever_its_experts_are() {
        let path = crate::glm4lite::tests::tiny_model("gpu", &Default::default(), 31);
        let toks: Vec<u32> = (0..20).map(|i| (i * 53 % 500) as u32).collect();
        let mut m = crate::glm4lite::Glm::open(&path).unwrap();
        let exact = m.run(&toks);
        m.reset();
        m.use_products(Products::GpuOrder, 0);
        let order = m.run(&toks);
        assert!(close(&exact, &order) < 1e-4, "the GPU's order is a rounding of the exact path's sums");
        let Some(g) = Gpu::open(true, 1 << 30) else { return };
        let fused = fuses(&g);
        let g = Arc::new(g);
        for budget in [1usize << 30, 0] {
            let g2 = Arc::new(Gpu::open(true, budget.max(1)).unwrap());
            let mut m = crate::glm4lite::Glm::open(&path).unwrap();
            let p = m.use_products(Products::Gpu(g2.clone()), 0);
            eprintln!("budget {budget}: {} experts in VRAM, {} B used", p.tiers.vram.len(), g2.used());
            let rows = m.run(&toks);
            if fused {
                assert_eq!(bits(&rows), bits(&order), "budget {budget}");
            } else {
                assert!(close(&rows, &order) < 1e-4, "budget {budget}");
            }
        }
        let _ = g;
    }

    #[test]
    fn nemochonk_on_the_gpu_is_its_order_on_the_cpu_wherever_its_experts_are() {
        let t = crate::nemochonk::tests::Tiny { lat: 256, fe: 256, ..Default::default() };
        let path = crate::nemochonk::tests::tiny_model("gpu", &t, 32);
        let toks: Vec<u32> = (0..20).map(|i| (i * 53 % 500) as u32).collect();
        let mut m = crate::nemochonk::Nemo::open(&path).unwrap();
        let exact = m.run(&toks);
        m.reset();
        m.use_products(Products::GpuOrder, 0);
        let order = m.run(&toks);
        assert!(close(&exact, &order) < 1e-4);
        let Some(g) = Gpu::open(true, 1 << 30) else { return };
        let fused = fuses(&g);
        for budget in [1usize << 30, 1] {
            let g2 = Arc::new(Gpu::open(true, budget).unwrap());
            let mut m = crate::nemochonk::Nemo::open(&path).unwrap();
            let p = m.use_products(Products::Gpu(g2.clone()), 0);
            eprintln!("budget {budget}: {} experts in VRAM of {}", p.tiers.vram.len(), p.experts.len());
            let rows = m.run(&toks);
            if fused {
                assert_eq!(bits(&rows), bits(&order));
            } else {
                assert!(close(&rows, &order) < 1e-4);
            }
        }
        drop(g);
    }

    #[test]
    fn the_tiers_fill_vram_then_ram_by_counts() {
        let t = Tiers::plan(&[10, 10, 10, 10, 10], &[1, 5, 5, 0, 9], 20, 20);
        assert_eq!((t.vram, t.ram, t.drive), (vec![1, 4], vec![0, 2], vec![3]), "9 picks, then 5 and 5 (the lower first), 1, 0");
        let t = Tiers::plan(&[10; 4], &[0; 4], 15, 0);
        assert_eq!((t.vram, t.drive), (vec![0], vec![1, 2, 3]));
    }

    #[test]
    fn the_gpu_order_on_the_cpu_is_its_own_rule() {
        // gpu_dot by hand on a row of 64 weights (2 units, threads 0 and 1): the plain place.
        let w: Vec<f32> = (0..64).map(|i| 1.0 + i as f32 * 1e-3).collect();
        let x: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin()).collect();
        let lane = |u: usize| (0..32).fold(0f32, |acc, j| w[u * 32 + j].mul_add(x[u * 32 + j], acc));
        assert_eq!(gpu_dot(Kind::Plain, &w, &x).to_bits(), (lane(0) + lane(1)).to_bits());
        // Q4_K's place visits every weight of a block once.
        let mut seen = vec![0; 256];
        for u in 0..8 {
            for i in 0..8 {
                for c in 0..4 {
                    seen[Kind::Kq(Kq::Q4k).place(u, i) * 4 + c] += 1;
                    let _ = Kind::Kq(Kq::Q6k).place(u, i);
                }
            }
        }
        assert!(seen.iter().all(|&s| s == 1));
        let mut seen6 = vec![0; 256];
        (0..8).for_each(|u| (0..8).for_each(|i| (0..4).for_each(|c| seen6[Kind::Kq(Kq::Q6k).place(u, i) * 4 + c] += 1)));
        assert!(seen6.iter().all(|&s| s == 1));
    }
}
