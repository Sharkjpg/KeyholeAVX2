//! What the driver's command memory costs in VRAM (`kbench cmdmem [PASSES] [ROUNDS]`): the
//! process's VRAM use (`Gpu::vram`) before and after recording command encoders of PASSES compute
//! passes of one small dispatch each, after submitting and waiting for them, and after recording
//! them again. wgpu records each compute pass into a command buffer of its own and the barriers
//! before it into another (wgpu-core's `close_and_swap`); a raw command (`Gpu::record`, an event or
//! a stamp) after a pass opens a third.

use crate::gaps::TICK;
use keyhole_engine::gpu::Gpu;

fn used(gpu: &Gpu) -> f64 {
    gpu.vram().map_or(0.0, |(_, used)| used as f64 / 1e6)
}

pub fn cmdmem(passes: usize, rounds: usize, dispatches: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let kernel = gpu.kernel(TICK, &[]);
    let other = gpu.kernel(&TICK.replace("0.5", "0.25"), &[]);
    let buffer = gpu.storage(256 * 4);
    let bind = gpu.bind(&kernel, &[&buffer]);
    let bind_other = gpu.bind(&other, &[&buffer]);
    // A pass of `dispatches` dispatches, two kernels in turn, each on the buffer the one before wrote (a barrier between them).
    let fill = |pass: &mut wgpu::ComputePass| {
        for i in 0..dispatches.max(1) {
            match i % 2 {
                0 => keyhole_engine::gpu::run(pass, &kernel, &bind, (1, 1)),
                _ => keyhole_engine::gpu::run(pass, &other, &bind_other, (1, 1)),
            }
        }
    };
    let event = gpu.event();
    gpu.wait();
    let start = used(&gpu);
    println!("VRAM in use before any command: {start:.1} MB");
    // Each round: an encoder of `passes` passes, each followed by an event's set (a raw command),
    // recorded and finished; then submitted, and the device waited for.
    for round in 0..rounds {
        let before = used(&gpu);
        let mut encoders = vec![];
        for with_raw in [false, true] {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            for _ in 0..passes {
                let mut pass = enc.begin_compute_pass(&Default::default());
                fill(&mut pass);
                drop(pass);
                if with_raw {
                    gpu.started(&mut enc, event);
                }
            }
            let recorded = used(&gpu);
            let finished = enc.finish();
            encoders.push(finished);
            println!(
                "round {round}: {passes} passes of {dispatches} dispatches{} recorded: {:+.1} MB ({:.3} MB a pass)",
                if with_raw { ", each followed by an event" } else { "" },
                recorded - before,
                (recorded - before) / passes as f64
            );
        }
        let recorded = used(&gpu);
        gpu.submit(encoders);
        let submitted = used(&gpu);
        gpu.wait();
        let waited = used(&gpu);
        println!("round {round}: both submitted {:+.1} MB, done and polled {:+.1} MB; {:.1} MB in use, {:+.1} since the start", submitted - recorded, waited - submitted, waited, waited - start);
    }
    // Whether what one encoder's commands took serves another's: after the rounds, every encoder
    // wgpu keeps is free. Then `split` encoders of PASSES / split passes each, all recorded before
    // any is submitted, and the same once more.
    for split in [2, 4, 8] {
        for again in 0..2 {
            let before = used(&gpu);
            let mut encoders = vec![];
            for _ in 0..split {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                for _ in 0..passes / split {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    fill(&mut pass);
                    drop(pass);
                    gpu.started(&mut enc, event);
                }
                encoders.push(enc.finish());
            }
            let recorded = used(&gpu);
            gpu.submit(encoders);
            gpu.wait();
            println!("{split} encoders of {} passes each, all alive at once{}: {:+.1} MB; {:.1} MB in use", passes / split, if again > 0 { ", again" } else { "" }, recorded - before, used(&gpu));
        }
    }
}

/// What each kind of command costs in the driver's command memory (`kbench cmdkinds [N]`): N
/// repeats of a pattern in one encoder, each encoder on a pool no other has used (the ones before
/// are kept alive, finished and not submitted), and the VRAM it took, a repeat.
pub fn kinds(n: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let kernel = gpu.kernel(TICK, &[]);
    let buffer = gpu.storage(256 * 4);
    let other = gpu.storage(256 * 4);
    let bind = gpu.bind(&kernel, &[&buffer]);
    let event = gpu.event();
    let stamps = gpu.stamps(4);
    gpu.wait();
    let pass = |enc: &mut wgpu::CommandEncoder| {
        let mut pass = enc.begin_compute_pass(&Default::default());
        keyhole_engine::gpu::run(&mut pass, &kernel, &bind, (1, 1));
    };
    let copy = |enc: &mut wgpu::CommandEncoder| enc.copy_buffer_to_buffer(&buffer, 0, &other, 0, 1024);
    let patterns: Vec<(&str, Box<dyn Fn(&mut wgpu::CommandEncoder)>)> = vec![
        ("a pass of one dispatch", Box::new(|e| pass(e))),
        ("two passes, nothing between", Box::new(|e| (pass(e), pass(e)).1)),
        ("a pass, then a copy", Box::new(|e| (pass(e), copy(e)).1)),
        ("a pass, then an event set", Box::new(|e| (pass(e), gpu.started(e, event)).1)),
        ("a pass, then a stamp", Box::new(|e| (pass(e), gpu.stamp(e, stamps, 1, None)).1)),
        ("a pass, then an event waited for", Box::new(|e| (pass(e), gpu.wait_for_cpu(e, event)).1)),
        ("a pass, then a copy, an event set and a stamp", Box::new(|e| (pass(e), copy(e), gpu.started(e, event), gpu.stamp(e, stamps, 1, None)).3)),
        ("a copy alone", Box::new(|e| copy(e))),
        ("an event set alone", Box::new(|e| gpu.started(e, event))),
        ("a copy and an event set", Box::new(|e| (copy(e), gpu.started(e, event)).1)),
    ];
    let mut kept = vec![];
    for (name, pattern) in &patterns {
        let before = used(&gpu);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        for _ in 0..n {
            pattern(&mut enc);
        }
        kept.push(enc.finish());
        let after = used(&gpu);
        println!("{name}: {:+.1} MB for {n}, {:.1} KB a repeat", after - before, (after - before) * 1e3 / n as f64);
    }
    gpu.set(event);
    drop(kept); // never submitted: wgpu drops them
    gpu.wait();
}

/// Whether the driver makes its room for a kernel's registers put aside (its scratch) for a
/// dispatch of no workgroups (`kbench scratchring`): the delta rule's kernels at Qwen4-35B-A3B's
/// shapes, each first dispatched with no workgroups and then run on a piece of 9 positions, with
/// the process's VRAM use after each.
pub fn scratch_ring() {
    use keyhole_engine::qwen4_kernels as k;
    let gpu = Gpu::new().expect("a GPU");
    let (keys, values, dk, copies, count) = (16usize, 32usize, 128usize, 1usize, 9usize);
    let channels = (2 * keys + values) * dk;
    let row = channels + values * dk + 2 * values;
    let constants = [("KEYS", keys as f64), ("VALUES", values as f64), ("EPS", 1e-6), ("SCALE", (1.0 / (dk as f64).sqrt()) as f32 as f64), ("ROW", row as f64), ("COPIES", copies as f64)];
    let params = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &k::run(0, count, 0, 0));
    let sizes = [count * channels, count * row, values, values, dk, copies * values * dk * dk, count * values * dk];
    let buffers: Vec<wgpu::Buffer> = sizes.iter().map(|&n| gpu.storage((n * 4) as u64)).collect();
    gpu.wait();
    for (name, source) in [("delta_runs", k::delta_runs()), ("delta_chunks", k::delta_chunks()), ("delta_pieces", k::delta_pieces())] {
        let kernel = gpu.kernel(&source, &constants);
        let mut all = vec![&params];
        all.extend(buffers.iter());
        let bind = gpu.bind(&kernel, &all);
        for groups in [0u32, values as u32] {
            let before = used(&gpu);
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                keyhole_engine::gpu::run(&mut pass, &kernel, &bind, (groups, 1));
            }
            gpu.submit([enc.finish()]);
            gpu.wait();
            println!("{name}, a dispatch of {groups} workgroups: VRAM {:+.1} MB, {:.1} MB in use", used(&gpu) - before, used(&gpu));
        }
    }
}
