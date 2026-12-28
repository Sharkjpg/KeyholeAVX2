//! What a layer's small kernels cost behind one another (`kbench small [ROUNDS]`): one of one workgroup that does nothing, which is
//! what a dispatch and its barrier cost; the router's picks by the order of all logits and in two rounds (qwen4_kernels/router.rs);
//! a write-back's norm with its sum by halves in nine barriers, as `kernels::FOLD` had it, and as it has it. Each 16 times over, each
//! behind the one before, in microseconds a kernel; and whether both norms have the same bits (the picks': `kbench rewrites picks`).

use keyhole_engine::gpu::Gpu;
use keyhole_engine::qwen4_kernels as k;
use keyhole_engine::search::bench::{alternation, pass, read_back, Rng, Stamps};
use wgpu::{BindGroup, ComputePipeline};

const NOTHING: &str = "@group(0) @binding(0) var<storage, read_write> a: array<u32>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) {
        a[0] = 1u;
    }
}
";

/// `FOLD`'s function as it was, a barrier a step.
const NINE: &str = "fn fold(lane: u32, biggest: bool, zero: u32) {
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
";

pub fn small(rounds: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let mut r = Rng::new(610);
    let mut floats = |n: usize| gpu.weights(&(0..n).flat_map(|_| ((r.next() % 8_000_000) as f32 * 1e-6 - 4.0).to_le_bytes()).collect::<Vec<u8>>());
    // The picks of 8 of 256 experts, all held, two in three of them in VRAM.
    let (logits, picked, routed) = (floats(257), gpu.storage(96), gpu.storage(112));
    let slots = gpu.weights(&(0..256u32).flat_map(|e| if e % 3 == 0 { u32::MAX } else { e }.to_le_bytes()).collect::<Vec<u8>>());
    let (mask, rule) = (gpu.weights(&[0xff; 64]), gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST));
    let picks = [("EXPERTS", 256.0), ("USED", 8.0), ("SIZE", 256.0)];
    // A write-back's norm of one position's four streams.
    let now = k::after_mixer_at(2048).expect("a width of eight times 256");
    let from = now.find("fn both(").expect("the fold's own function");
    let last = now.find("fn fold(").expect("the fold");
    let was = [&now[..from], NINE, &now[last + now[last..].find("\n}\n").expect("the fold's end") + 3..]].concat();
    let norm = [("D", 2048.0), ("EPS", 1e-6)];
    let (start, y, w, gamma) = (floats(4 * 2048), floats(2048), floats(4), floats(4 * 2048));
    let (x, n) = (gpu.storage(start.size()), gpu.storage(start.size()));
    let made = |source: &str, constants: &[(&str, f64)], buffers: &[&wgpu::Buffer]| -> (ComputePipeline, BindGroup) {
        let kernel = gpu.kernel(source, constants);
        let bind = gpu.bind(&kernel, buffers);
        (kernel, bind)
    };
    let (of_picks, of_norm) = ([&logits, &picked, &slots, &routed, &mask, &rule], [&x, &y, &w, &gamma, &n]);
    let cases = [
        ("nothing", made(NOTHING, &[], &[&picked]), 1),
        ("the picks by the whole order", made(&k::pick(512, 10), &picks, &of_picks), 1),
        ("the picks in two rounds", made(&k::pick(256, 8), &picks, &of_picks), 1),
        ("a norm, its sum in nine barriers", made(&was, &norm, &of_norm), 4),
        ("a norm, its sum in three", made(&now, &norm, &of_norm), 4),
    ];
    let bits = [3, 4].map(|c: usize| {
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&start, 0, &x, 0, start.size());
        gpu.queue.submit([enc.finish()]);
        let (_, (kernel, bind), groups) = &cases[c];
        read_back(&gpu, &[(kernel, bind, (*groups, 1, 1))], &n, 4 * 2048)
    });
    let stamps = Stamps::new(&gpu, 2);
    let some = |c: usize, times: usize| -> Vec<(&ComputePipeline, &BindGroup, (u32, u32, u32))> { vec![(&cases[c].1 .0, &cases[c].1 .1, (cases[c].2, 1, 1)); times] };
    let times = alternation(&gpu, stamps.pool, rounds, cases.len(), |enc, c| pass(enc, &some(c, 4)), |enc, c| pass(enc, &some(c, 16)));
    for (case, time) in cases.iter().zip(&times) {
        println!("  {:34} {:5.2} us", case.0, time.0 * 1e6 / 16.0);
    }
    println!("  the norms' words that differ: {} of {}", bits[0].iter().zip(&bits[1]).filter(|(a, b)| a != b).count(), bits[0].len());
}
