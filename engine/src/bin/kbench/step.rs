//! A step's timings: every kernel timestamped (`kbench step`), the step as qwen4.rs submits it
//! (`kbench engine`), each kind of kernel alone (`kbench kinds`), and why a product is slower in
//! a step than alone (`kbench context`).

use crate::gaps::{SPIN, TICK};
use crate::model::{build, dispatch, filled, q8_bytes, shape, Fill, Job, Model, BLOCKS, DIM, KV, VOCAB};
use crate::rewrites;
use ash::vk;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::qwen4_kernels as k;
use std::time::Instant;
use wgpu::{BindGroup, Buffer, BufferUsages, CommandEncoder, ComputePipeline};

/// Timestamps on the GPU's clock, each closing a named interval that began at the one before.
pub struct Clock {
    pool: vk::QueryPool,
    names: Vec<String>,
    room: u32,
}

impl Clock {
    pub fn new(gpu: &Gpu, room: u32) -> Clock {
        Clock { pool: gpu.stamps(room), names: vec![], room }
    }
    pub fn start(&mut self, gpu: &Gpu, enc: &mut CommandEncoder) {
        self.names.clear();
        gpu.stamp(enc, self.pool, 0, Some(self.room));
    }
    pub fn mark(&mut self, gpu: &Gpu, enc: &mut CommandEncoder, name: &str) {
        self.names.push(name.to_string());
        assert!((self.names.len() as u32) < self.room, "more timestamps than the pool holds");
        gpu.stamp(enc, self.pool, self.names.len() as u32, None);
    }
    /// Each interval's name and seconds, once the GPU is done.
    pub fn read(&self, gpu: &Gpu) -> Vec<(String, f64)> {
        let at = gpu.stamped(self.pool, self.names.len() as u32 + 1);
        self.names.iter().enumerate().map(|(i, n)| (n.clone(), (at[i + 1] as f64 - at[i] as f64) / 1e9)).collect()
    }
}

pub fn encoder(gpu: &Gpu) -> CommandEncoder {
    gpu.device.create_command_encoder(&Default::default())
}

/// A step of `count` positions at `pos` with a timestamp after every kernel and copy, a command
/// buffer a layer as qwen4.rs submits them, but no events: the CPU's part takes no time here.
/// With KBENCH_ONLY=A|B|..., only the kernels whose names hold one of those.
fn step_kernels(m: &Model, pos: usize, count: usize, clock: &mut Clock) -> Vec<(String, f64)> {
    let only = std::env::var("KBENCH_ONLY").ok();
    let keep = |name: &str| only.as_ref().map_or(true, |o| o.split('|').any(|s| name.contains(s)));
    let gpu = &m.gpu;
    gpu.queue.write_buffer(&m.params, 0, &k::pos(pos, count));
    let rows = (count * shape().d * 4) as u64;
    let mut enc = encoder(gpu);
    clock.start(gpu, &mut enc);
    enc.copy_buffer_to_buffer(&m.start_host, 0, &m.cpu_in, 0, rows);
    enc.copy_buffer_to_buffer(&m.start_host, rows, &m.ple_in, 0, rows);
    clock.mark(gpu, &mut enc, "copies: the token's embedding and n-gram rows from RAM");
    for l in 0..shape().layers {
        for j in m.layers[l][0].iter().chain(&m.layers[l][1]).filter(|j| keep(&j.name)) {
            dispatch(&mut enc.begin_compute_pass(&Default::default()), &m.pipes, j, count);
            clock.mark(gpu, &mut enc, &j.name);
        }
        enc.copy_buffer_to_buffer(&m.hm, 0, &m.x_host, 0, rows);
        enc.copy_buffer_to_buffer(&m.picked, 0, &m.x_host, rows, (count * 12 * shape().used) as u64);
        clock.mark(gpu, &mut enc, "hand-off: h' and the picks to RAM");
        for j in m.layers[l][2].iter().filter(|j| keep(&j.name)) {
            dispatch(&mut enc.begin_compute_pass(&Default::default()), &m.pipes, j, count);
            clock.mark(gpu, &mut enc, &j.name);
        }
        gpu.queue.submit([enc.finish()]);
        enc = encoder(gpu);
        enc.copy_buffer_to_buffer(&m.cpu_host, 0, &m.cpu_in, 0, rows);
        clock.mark(gpu, &mut enc, "hand-off: a new command buffer, the CPU's sum from RAM");
    }
    for (from, to, size) in &m.last {
        enc.copy_buffer_to_buffer(from, (count as u64 - 1) * size, to, 0, *size);
    }
    clock.mark(gpu, &mut enc, "output: the last position's rows");
    for j in m.output.iter().filter(|j| keep(&j.name)) {
        dispatch(&mut enc.begin_compute_pass(&Default::default()), &m.pipes, j, 1);
        clock.mark(gpu, &mut enc, &j.name);
    }
    enc.copy_buffer_to_buffer(&m.logits_buffer, 0, &m.logits_staging, 0, VOCAB as u64 * 4);
    clock.mark(gpu, &mut enc, "output: the logits to RAM");
    gpu.queue.submit([enc.finish()]);
    gpu.wait();
    clock.read(gpu)
}

/// A step as qwen4.rs's `step_inner` submits it: a layer's mixer, rest and VRAM experts in a
/// pass each, its picks handed over by an event, the next layer behind an event the CPU sets;
/// the CPU's part of a layer spins `cpu_us`. Returns the GPU's clock as KEYHOLE_TIMES splits it
/// (up to the picks, shared and VRAM experts, idle until the CPU's sum, output) in seconds, the
/// CPU's seconds encoding and submitting, the whole step's, and the logits' bits in one number
/// with how many of them are finite: two builds of the step that give the same number after as
/// many steps computed the same bits all the way. `idle(enc, l)` records what goes to the GPU after
/// layer l's VRAM experts, before it waits for the CPU's sum (warm.rs; nothing, for `engine`); its
/// time counts as idle.
pub fn step_engine(m: &Model, pos: usize, count: usize, cpu_us: f64, pool: vk::QueryPool, idle: &dyn Fn(&mut CommandEncoder, usize)) -> ([f64; 4], f64, f64, (u64, usize)) {
    let gpu = &m.gpu;
    let t_all = Instant::now();
    let stamps = 3 * shape().layers as u32 + 2;
    for &e in m.events.iter().flatten() {
        gpu.reset(e);
    }
    gpu.queue.write_buffer(&m.params, 0, &k::pos(pos, count));
    let rows = (count * shape().d * 4) as u64;
    let mut enc = encoder(gpu);
    enc.copy_buffer_to_buffer(&m.start_host, 0, &m.cpu_in, 0, rows);
    enc.copy_buffer_to_buffer(&m.start_host, rows, &m.ple_in, 0, rows);
    gpu.stamp(&mut enc, pool, 0, Some(stamps));
    let cpu_part = |l: usize| {
        gpu.wait_for_gpu(m.events[l][0]);
        let t = Instant::now();
        while t.elapsed().as_secs_f64() * 1e6 < cpu_us {
            std::hint::spin_loop();
        }
        gpu.set(m.events[l][1]);
    };
    let (mut handed, mut encoding, mut mark) = (None, 0.0, Instant::now());
    // The mixer and the rest in one pass, as the engine has them unless KEYHOLE_ONE_PASS=0 (KBENCH_PASSES=2: two).
    let one_pass = std::env::var("KBENCH_PASSES").map_or(std::env::var_os("KEYHOLE_ONE_PASS").is_none_or(|v| v != "0"), |v| v == "1");
    for l in 0..shape().layers {
        if one_pass {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for j in m.layers[l][0].iter().chain(&m.layers[l][1]) {
                dispatch(&mut pass, &m.pipes, j, count);
            }
        }
        for part in (0..2).filter(|_| !one_pass) {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for j in &m.layers[l][part] {
                dispatch(&mut pass, &m.pipes, j, count);
            }
        }
        enc.copy_buffer_to_buffer(&m.hm, 0, &m.x_host, 0, rows);
        enc.copy_buffer_to_buffer(&m.picked, 0, &m.x_host, rows, (count * 12 * shape().used) as u64);
        gpu.stamp(&mut enc, pool, 3 * l as u32 + 1, None);
        gpu.signal_cpu(&mut enc, m.events[l][0]);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for j in &m.layers[l][2] {
                dispatch(&mut pass, &m.pipes, j, count);
            }
        }
        gpu.stamp(&mut enc, pool, 3 * l as u32 + 2, None);
        idle(&mut enc, l);
        gpu.queue.submit([enc.finish()]);
        if let Some(h) = handed.replace(l) {
            encoding += mark.elapsed().as_secs_f64();
            cpu_part(h);
            mark = Instant::now();
        }
        enc = encoder(gpu);
        gpu.wait_for_cpu(&mut enc, m.events[l][1]);
        enc.copy_buffer_to_buffer(&m.cpu_host, 0, &m.cpu_in, 0, rows);
        gpu.stamp(&mut enc, pool, 3 * l as u32 + 3, None);
    }
    for (from, to, size) in &m.last {
        enc.copy_buffer_to_buffer(from, (count as u64 - 1) * size, to, 0, *size);
    }
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        for j in &m.output {
            dispatch(&mut pass, &m.pipes, j, 1);
        }
    }
    enc.copy_buffer_to_buffer(&m.logits_buffer, 0, &m.logits_staging, 0, VOCAB as u64 * 4);
    gpu.stamp(&mut enc, pool, 3 * shape().layers as u32 + 1, None);
    gpu.queue.submit([enc.finish()]);
    encoding += mark.elapsed().as_secs_f64();
    if let Some(h) = handed {
        cpu_part(h);
    }
    let (mut hash, mut finite) = (0xcbf2_9ce4_8422_2325u64, 0usize);
    gpu.read(&[&m.logits_staging], |_, back| {
        for word in back.chunks_exact(4) {
            let bits = u32::from_le_bytes(word.try_into().unwrap());
            hash = (hash ^ bits as u64).wrapping_mul(0x100_0000_01b3);
            finite += f32::from_bits(bits).is_finite() as usize;
        }
    });
    let all = t_all.elapsed().as_secs_f64();
    let at = gpu.stamped(pool, stamps);
    let between = |a: usize, b: usize| (at[b] as f64 - at[a] as f64) / 1e9;
    let mut parts = [0.0; 4];
    for l in 0..shape().layers {
        parts[0] += between(3 * l, 3 * l + 1);
        parts[1] += between(3 * l + 1, 3 * l + 2);
        parts[2] += between(3 * l + 2, 3 * l + 3);
    }
    parts[3] = between(3 * shape().layers, 3 * shape().layers + 1);
    (parts, encoding, all, (hash, finite))
}

/// Bytes the attention and the indexer's choice read at position `pos` (their jobs' bytes are 0).
fn position_bytes(name: &str, pos: usize) -> u64 {
    let blocks = (pos + 1) / 4;
    let n = if blocks > BLOCKS { 4 * BLOCKS + (pos + 1) % 4 } else { pos + 1 };
    match name {
        "attention: attend" => (n * KV * DIM * 4 * 2) as u64,
        // The pooled keys: read by the scores' kernel, or by the choice's where it computes them itself.
        "indexer: scores" if blocks > BLOCKS => (blocks * 128 * 4) as u64,
        "indexer: select" if blocks > BLOCKS && std::env::var("KBENCH_SELECT").is_ok() => (blocks * 128 * 4) as u64,
        _ => 0,
    }
}

pub fn profile(pos: usize, count: usize, runs: usize) {
    let ctx = (pos + count + 64).max(4096);
    let m = build(ctx, count.max(1));
    let mut clock = Clock::new(&m.gpu, 4096);
    let bytes: std::collections::HashMap<&str, u64> = m.layers.iter().flatten().flatten().chain(&m.output).map(|j| (j.name.as_str(), j.bytes)).collect();
    let mut sums: Vec<(String, f64, usize)> = vec![]; // name, seconds over the runs, runs a token
    let mut totals = vec![];
    for run in 0..runs + 2 {
        let got = step_kernels(&m, pos, count, &mut clock);
        if run < 2 {
            continue; // the first runs compile and page in
        }
        totals.push(got.iter().map(|g| g.1).sum::<f64>());
        for (name, s) in got {
            match sums.iter_mut().find(|e| e.0 == name) {
                Some(e) => {
                    e.1 += s;
                    e.2 += 1;
                }
                None => sums.push((name, s, 1)),
            }
        }
    }
    let rate = std::env::var("KBENCH_RATE").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(540.0) * 1e9;
    println!("a step of {count} at position {pos}, {runs} runs, one timestamp after every kernel and copy; floor at {:.0} GB/s (KBENCH_RATE)", rate / 1e9);
    println!("{:<52} {:>5} {:>9} {:>9} {:>8} {:>9} {:>9}", "kernel or copy", "runs", "ms", "MB", "GB/s", "floor ms", "above");
    let (mut t, mut fl, mut b) = (0.0, 0.0, 0.0);
    for (name, s, n) in &sums {
        let ms = s / runs as f64 * 1e3;
        let per = n / runs;
        let mb = (bytes.get(name.as_str()).copied().unwrap_or(0) + position_bytes(name, pos)) as f64 * per as f64 / 1e6;
        let floor = mb * 1e6 / rate * 1e3;
        let gbs = if ms > 0.0 { mb / ms } else { 0.0 };
        println!("{:<52} {:>5} {:>9.3} {:>9.2} {:>8.0} {:>9.3} {:>9.3}", name, per, ms, mb, gbs, floor, ms - floor);
        (t, fl, b) = (t + ms, fl + floor, b + mb);
    }
    totals.sort_by(f64::total_cmp);
    println!("{:<52} {:>5} {:>9.3} {:>9.2} {:>8.0} {:>9.3} {:>9.3}", "all", "", t, b, b / t, fl, t - fl);
    println!("a step's timestamps from first to last: median {:.3} ms, least {:.3}, most {:.3}", totals[totals.len() / 2] * 1e3, totals[0] * 1e3, totals[totals.len() - 1] * 1e3);
}

pub fn engine(pos: usize, count: usize, runs: usize, cpu_us: f64) {
    let ctx = (pos + count + 64).max(4096);
    let m = build(ctx, count.max(1));
    let pool = m.gpu.stamps(3 * shape().layers as u32 + 2);
    let mut rows = vec![];
    for run in 0..runs + 2 {
        let got = step_engine(&m, pos, count, cpu_us, pool, &|_, _| {});
        if run < 3 {
            println!("step {run}: the logits hash to {:016x}, {} of {VOCAB} finite", got.3 .0, got.3 .1);
        }
        if run >= 2 {
            rows.push(got);
        }
    }
    let mean = |f: &dyn Fn(&([f64; 4], f64, f64, (u64, usize))) -> f64| rows.iter().map(f).sum::<f64>() / rows.len() as f64 * 1e3;
    println!(
        "a step of {count} at position {pos} as qwen4.rs submits it, the CPU's part of a layer {cpu_us:.0} us, {runs} runs; ms a step on the GPU's clock: up to the picks {:.2}, shared and VRAM experts {:.2}, idle until the CPU's sum {:.2}, output {:.2}; on the CPU's: encoding and submitting {:.2}, the whole step {:.2}",
        mean(&|r| r.0[0]),
        mean(&|r| r.0[1]),
        mean(&|r| r.0[2]),
        mean(&|r| r.0[3]),
        mean(&|r| r.1),
        mean(&|r| r.2)
    );
}

/// Each kind of a step's kernels alone: all its runs of a step (every layer's, on the step's own
/// buffers) one after another in one pass; then all of the step's kernels in one pass with no
/// hand-off, and the products alone. Against `step`, what a kernel loses to what runs around it.
pub fn kinds(pos: usize) {
    let m = build((pos + 64).max(4096), 1);
    let gpu = &m.gpu;
    gpu.queue.write_buffer(&m.params, 0, &k::pos(pos, 1));
    let pool = gpu.stamps(2);
    let all: Vec<&Job> = m.layers.iter().flatten().flatten().chain(&m.output).collect();
    let run = |jobs: &[&Job]| {
        timed(gpu, pool, 5, |enc| {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for j in jobs {
                dispatch(&mut pass, &m.pipes, j, 1);
            }
        })
    };
    run(&all); // the first runs compile and page in
    let mut names: Vec<&str> = vec![];
    for j in &all {
        if !names.contains(&j.name.as_str()) {
            names.push(&j.name);
        }
    }
    let (best, whole) = run(&all);
    println!("a step of 1 at position {pos}, all {} kernels in their order in one pass, no hand-off: {:.3} ms (best {:.3})", all.len(), whole * 1e3, best * 1e3);
    println!("each kind alone: its runs one after another in one pass; in the step: what leaving it out of that pass takes off (ms, medians of 5)");
    println!("{:<52} {:>5} {:>9} {:>9} {:>9} {:>8} {:>8}", "kernel", "runs", "alone", "in step", "MB", "GB/s", "in step");
    let (mut sum, mut marginal) = (0.0, 0.0);
    for name in names {
        let these: Vec<&Job> = all.iter().filter(|j| j.name == name).copied().collect();
        let others: Vec<&Job> = all.iter().filter(|j| j.name != name).copied().collect();
        let alone = run(&these).1;
        // The whole and the whole without it in turn, as the GPU's clock drifts over a run of this.
        let mut gaps: Vec<f64> = (0..7)
            .map(|_| {
                let once = |jobs: &[&Job]| {
                    timed(gpu, pool, 1, |enc| {
                        let mut pass = enc.begin_compute_pass(&Default::default());
                        for j in jobs {
                            dispatch(&mut pass, &m.pipes, j, 1);
                        }
                    })
                    .0
                };
                once(&all) - once(&others)
            })
            .collect();
        gaps.sort_by(f64::total_cmp);
        let within = gaps[3];
        let mb = these.iter().map(|j| j.bytes + position_bytes(name, pos)).sum::<u64>() as f64 / 1e6;
        (sum, marginal) = (sum + alone, marginal + within);
        println!("{name:<52} {:>5} {:>9.3} {:>9.3} {:>9.2} {:>8.0} {:>8.0}", these.len(), alone * 1e3, within * 1e3, mb, mb / alone / 1e3, mb / within / 1e3);
    }
    println!("sums: alone {:.3} ms, in the step {:.3}; the step {:.3}", sum * 1e3, marginal * 1e3, whole * 1e3);
    let products: Vec<&Job> = all.iter().filter(|j| j.batch.is_some()).copied().collect();
    let (best, median) = run(&products);
    let bytes = products.iter().map(|j| j.bytes).sum::<u64>() as f64;
    println!("the {} products alone in their order in one pass {:.3} ms (best {:.3}): {:.3} GB at {:.0} GB/s", products.len(), median * 1e3, best * 1e3, bytes / 1e9, bytes / median / 1e9);
}

/// Why a product is slower in a step than alone: 36 distinct matrices of linear attention's
/// input projection (16,480 x 2,560), each product (a) alone, (b) behind a small kernel that
/// writes its input vector, as the mixer's `combine` does in a step, (c) behind a small kernel
/// that writes its output instead (a barrier and another pipeline, the input untouched); and
/// (b) again for products that read the input once for several rows, which give every row
/// the same bits (PRODUCT with R rows PERIOD apart; rewrites::q8_wide). The small kernel's
/// own time, run alone, is taken off.
pub fn context() {
    let gpu = Gpu::new().expect("a GPU");
    let pool = gpu.stamps(2);
    let (rows, cols, n) = (16480usize, 2560usize, 36usize);
    let ws: Vec<Buffer> = (0..n).map(|i| filled(&gpu, q8_bytes(rows, cols), Fill::Quant, 200 + i as u64)).collect();
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &k::pos(0, 1));
    let x = filled(&gpu, cols * 4, Fill::Floats(-1.0, 1.0), 11);
    let y = gpu.storage(rows as u64 * 4);
    let tick = gpu.kernel(TICK, &[]);
    let (tick_x, tick_y) = (gpu.bind(&tick, &[&x]), gpu.bind(&tick, &[&y]));
    let period = k::period(cols / 4);
    let constants = [("ROWS", rows as f64), ("BLOCKS", (cols / 32) as f64), ("PERIOD", period as f64)];
    // (name, pipeline, workgroups in z)
    let mut kinds: Vec<(String, ComputePipeline, u32)> = vec![("the step's kernel, a row a workgroup".into(), gpu.kernel(&k::q8(1, 1), &constants[..2]), rows.div_ceil(256) as u32)];
    for r in [2usize, 4, 8] {
        let tiles = period * rows.div_ceil(period).div_ceil(r);
        kinds.push((format!("PRODUCT, {r} rows {period} apart a workgroup of 64"), gpu.kernel(&k::q8(r, 1), &constants), tiles.div_ceil(256) as u32));
    }
    for g in [2usize, 4] {
        kinds.push((format!("rewrites::q8_wide, {g} rows a workgroup of {}", 64 * g), gpu.kernel(&rewrites::q8_wide(g), &constants[..2]), rows.div_ceil(g).div_ceil(256) as u32));
    }
    // (d): a kernel of one workgroup that computes for some 200 us and touches little memory,
    // writing y: as the router's picks or the attention leave the memory idle in a step.
    let spin = gpu.kernel(SPIN, &[]);
    let spin_y = gpu.bind(&spin, &[&y]);
    let befores = [(&tick, &tick_x, (cols / 256) as u32), (&tick, &tick_y, (cols / 256) as u32), (&spin, &spin_y, 1)];
    let ahead = |b: &(&ComputePipeline, &BindGroup, u32)| {
        timed(&gpu, pool, 5, |enc| {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(b.0);
            for _ in 0..n {
                pass.set_bind_group(0, b.1, &[]);
                pass.dispatch_workgroups(b.2, 1, 1);
            }
        })
        .1
    };
    let own: Vec<f64> = befores.iter().map(&ahead).collect();
    println!("36 products of 16480 x 2560 (44.8 MB each), us a product (median of 5; the kernel before's own {:.2}, {:.2} and {:.2} us taken off)", own[0] / n as f64 * 1e6, own[1] / n as f64 * 1e6, own[2] / n as f64 * 1e6);
    println!("{:<52} {:>18} {:>18} {:>18} {:>18}", "kernel", "alone", "x just written", "y just written", "after 200 us idle");
    for (name, pipe, z) in &kinds {
        let binds: Vec<BindGroup> = ws.iter().map(|w| gpu.bind(pipe, &[&params, w, &x, &y])).collect();
        let run = |before: Option<&(&ComputePipeline, &BindGroup, u32)>| {
            timed(&gpu, pool, 5, |enc| {
                let mut pass = enc.begin_compute_pass(&Default::default());
                for b in &binds {
                    if let Some(t) = before {
                        pass.set_pipeline(t.0);
                        pass.set_bind_group(0, t.1, &[]);
                        pass.dispatch_workgroups(t.2, 1, 1);
                    }
                    pass.set_pipeline(pipe);
                    pass.set_bind_group(0, b, &[]);
                    pass.dispatch_workgroups(1, 256, *z);
                }
            })
            .1
        };
        let a = run(None);
        let after: Vec<f64> = befores.iter().zip(&own).map(|(b, o)| run(Some(b)) - o).collect();
        let us = |t: f64| format!("{:.1} ({:.0} GB/s)", t / n as f64 * 1e6, q8_bytes(rows, cols) as f64 * n as f64 / t / 1e9);
        println!("{name:<52} {:>18} {:>18} {:>18} {:>18}", us(a), us(after[0]), us(after[1]), us(after[2]));
    }
}

/// Seconds between two timestamps around what `work` records, best of `runs`.
pub fn timed(gpu: &Gpu, pool: vk::QueryPool, runs: usize, mut work: impl FnMut(&mut CommandEncoder)) -> (f64, f64) {
    let mut all = vec![];
    for _ in 0..runs {
        let mut enc = encoder(gpu);
        gpu.stamp(&mut enc, pool, 0, Some(2));
        work(&mut enc);
        gpu.stamp(&mut enc, pool, 1, None);
        gpu.queue.submit([enc.finish()]);
        gpu.wait();
        let at = gpu.stamped(pool, 2);
        all.push((at[1] - at[0]) as f64 / 1e9);
    }
    all.sort_by(f64::total_cmp);
    (all[0], all[all.len() / 2])
}
