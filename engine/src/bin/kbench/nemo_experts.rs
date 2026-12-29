//! NemoChonk-Nano's routed experts by expert (`nemo_kernels::by_expert`), the kernels of a long run: how many multiply-adds a second
//! they reach on rows of 768 and of 4,096 weights in MXFP4 (`kbench nemo experts`, its last table), by shape of the kernel and for five
//! kinds of helping: a full one, 80 experts of 16 positions each, whose 134 MB of a matrix in MXFP4 are read cold; a thin one, 128 experts of
//! three; eight experts of 16, which the card's cache holds; a single pair, which is what the empty groups cost; and the full one once
//! more with its list in RAM, where the engine has it.

use super::nemo::fill;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::nemo::shape::Shape as Model;
use keyhole_engine::nemo_kernels::by_expert::{self, COLUMNS, DEEP, Pair};
use keyhole_engine::nemo_kernels::products::{Shape, Weights};
use keyhole_engine::nemo_kernels::{experts, zeros as without};
use keyhole_engine::search::bench::{self, Stamps, median};

/// Pairs that the hidden values have room for, and positions of the run.
const PAIRS: usize = 1280;
const ROWS: usize = 1024;

pub fn by_expert(gpu: &Gpu, rounds: usize, weights: Weights) {
    let m = Model::nano().moe;
    let one = experts::bytes(m, [weights; 2]);
    let slots = 2 * COLUMNS;
    let pool = gpu.storage((slots * one) as u64);
    match weights {
        Weights::Kq(kq) => super::nemo::fill_packed(gpu, &pool, one / 2, kq, m.ff, m.latent),
        _ => fill(gpu, &pool, one / 2, m.ff * m.latent / 2, true),
    }
    let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    let z = bench::input(gpu, &bench::numbers(ROWS * m.latent, 1.0, 7));
    let (hidden, outs) = (bench::input(gpu, &bench::numbers(PAIRS * m.ff, 1.0, 9)), gpu.storage((4 * ROWS * m.used * m.latent) as u64));
    // Two helpings of each kind, on experts of their own.
    let helpings: Vec<(usize, wgpu::Buffer)> = [(PAIRS / DEEP, DEEP), (COLUMNS, 3), (8, 16), (1, 1), (PAIRS / DEEP, DEEP)]
        .into_iter()
        .flat_map(|(columns, deep)| (0..2).map(move |turn| (columns, deep, turn)))
        .enumerate()
        .map(|(i, (columns, deep, turn))| {
            let pairs: Vec<Pair> = (0..columns * deep).map(|k| [(k * 37 % ROWS) as u32, (k * 37 % ROWS * m.used + k / ROWS) as u32]).collect();
            let mut words = vec![0u32; by_expert::words(PAIRS)];
            by_expert::fill(&mut words, pairs.chunks(deep).enumerate().map(|(c, own)| (((turn * COLUMNS + c) * one / 16) as u32, own)), by_expert::Laid::Narrow);
            if i >= 8 {
                // In RAM that both processors see, as an engine has them.
                let (buffer, at) = gpu.host_storage(4 * words.len() as u64, false);
                // Safety: mapped memory of so many bytes, new.
                unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), at as *mut u32, words.len()) };
                return (columns * deep, buffer);
            }
            (columns * deep, gpu.weights(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()))
        })
        .collect();
    let many = |positions, ahead| Shape::Many { positions, ahead };
    let shapes: [Shape; 5] = [Shape::Halves(8, 4), many(16, false), many(16, true), many(8, false), many(8, true)];
    let kernels: Vec<_> = shapes.iter().flat_map(|&s| [(false, s, by_expert::up(m, [weights; 2], s)), (true, s, by_expert::down(m, [weights; 2], s))]).collect();
    let pipes: Vec<_> = kernels.iter().map(|(_, _, k)| keyhole_engine::precise::kernel(gpu, &k.text, &k.constants, &k.access)).collect();
    let stamps = Stamps::new(gpu, 2);
    println!("by expert, {} multiply-adds a pair and matrix: us a pair, T multiply-adds a second (the median of {} runs)", m.ff * m.latent, 2 * rounds);
    for ((down, shape, kernel), pipe) in kernels.iter().zip(&pipes) {
        let binds: Vec<_> = helpings.iter().map(|(_, h)| gpu.bind(pipe, &if *down { [&pos, &pool, h, &hidden, &outs] } else { [&pos, &pool, h, &z, &hidden] })).collect();
        let grid = by_expert::groups(if *down { m.latent } else { m.ff }, *shape);
        let mut line = format!("  {:<44}", kernel.name);
        for (kind, what) in ["full", "thin", "8x16", "1x1", "full, RAM"].iter().enumerate() {
            let mut times = vec![];
            for turn in 0..2 * rounds {
                let mut enc = gpu.device.create_command_encoder(&Default::default());
                // The other helping before it: the card's cache then holds none of this one's experts.
                bench::pass(&mut enc, &[(pipe, &binds[2 * kind + (turn + 1) % 2], (grid[0], grid[1], grid[2]))]);
                gpu.stamp(&mut enc, stamps.pool, 0, Some(2));
                bench::pass(&mut enc, &[(pipe, &binds[2 * kind + turn % 2], (grid[0], grid[1], grid[2]))]);
                gpu.stamp(&mut enc, stamps.pool, 1, None);
                gpu.queue.submit([enc.finish()]);
                gpu.wait();
                let at = gpu.stamped(stamps.pool, 2);
                times.push((at[1] - at[0]) as f64 / 1e9);
            }
            let each = median(&times) / helpings[2 * kind].0 as f64;
            line += &format!("  {what} {:>6.3} us, {:>5.2} T", each * 1e6, (m.ff * m.latent) as f64 / each / 1e12);
        }
        println!("{line}");
    }
}

/// kbench nemo zeros: the last matrix of a long run's experts, us a pair, by packing and by the pairs that an expert has: all through
/// `by_expert::down`, and the wide columns through the two kernels of `nemo_kernels::zeros`, with what the first then has left. 14 of 100 hidden
/// values are not 0, as in the model, at random places.
pub fn zeros(rounds: usize, packings: &[String]) {
    let gpu = Gpu::new().expect("a GPU");
    let m = Model::nano().moe;
    let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    let mut values = bench::numbers(PAIRS * m.ff, 1.0, 9);
    values.iter_mut().zip(bench::floats(PAIRS * m.ff, 21)).for_each(|(v, chance)| *v = if chance.abs() < 0.14 { v.abs().max(1e-3) } else { 0.0 });
    let full = values.iter().filter(|v| **v != 0.0).count() as f64 / values.len() as f64;
    let (hidden, outs) = (bench::input(&gpu, &values), gpu.storage((4 * PAIRS * m.latent) as u64));
    let gathered = gpu.storage(without::bytes(m, PAIRS) as u64);
    let stamps = Stamps::new(&gpu, 2);
    println!("the last matrix, {:.1} of 100 hidden values not 0: us a pair, all of them multiplied and then without the zeros (the median of {} runs)", 100.0 * full, 2 * rounds);
    for name in packings {
        let weights: Weights = name.parse().unwrap_or_else(|e| panic!("{e}"));
        let one = experts::bytes(m, [weights; 2]);
        let pool = gpu.storage((2 * COLUMNS * one) as u64);
        match weights {
            Weights::Kq(kq) => super::nemo::fill_packed(&gpu, &pool, one / 2, kq, m.ff, m.latent),
            _ => fill(&gpu, &pool, one / 2, m.ff * m.latent / 2, true),
        }
        let shape = by_expert::shape(weights);
        let kernels = [by_expert::down(m, [weights; 2], shape), without::rounds(m, PAIRS), without::down(m, [weights; 2], PAIRS)];
        let [all, gathers, wide] = kernels.map(|k| keyhole_engine::precise::kernel(&gpu, &k.text, &k.constants, &k.access));
        let mut line = format!("  {name:<8}");
        for deep in [without::LEAST, 64, 128, 256] {
            let experts = PAIRS / deep;
            let pairs: Vec<Pair> = (0..experts * deep).map(|k| [0, k as u32]).collect();
            // Two helpings, on experts of their own: the card's cache then holds none of the next one's.
            let helping = |turn: usize, wide: bool| {
                let mut words = vec![0u32; by_expert::words(PAIRS)];
                let slot = |e: usize| ((turn * COLUMNS + e) * one / 16) as u32;
                by_expert::fill(&mut words, pairs.chunks(deep).enumerate().flat_map(|(e, own)| own.chunks(DEEP).map(move |own| (slot(e), own))), if wide { by_expert::Laid::Wide } else { by_expert::Laid::Narrow });
                gpu.weights(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())
            };
            let narrow = by_expert::groups(m.latent, shape).into();
            let passes = [false, true].map(|without_them| {
                [0, 1].map(|turn| {
                    let list = helping(turn, without_them);
                    let mut steps = vec![(&all, gpu.bind(&all, &[&pos, &pool, &list, &hidden, &outs]), narrow)];
                    if without_them {
                        steps.push((&gathers, gpu.bind(&gathers, &[&pos, &list, &hidden, &gathered]), without::ROUNDS.into()));
                        steps.push((&wide, gpu.bind(&wide, &[&pos, &pool, &list, &gathered, &outs]), without::groups(m).into()));
                    }
                    steps
                })
            });
            let us = passes.map(|turns| {
                let times: Vec<f64> = (0..2 * rounds)
                    .map(|n| {
                        let mut enc = gpu.device.create_command_encoder(&Default::default());
                        bench::pass(&mut enc, &turns[(n + 1) % 2].iter().map(|(p, b, g)| (*p, b, *g)).collect::<Vec<_>>());
                        gpu.stamp(&mut enc, stamps.pool, 0, Some(2));
                        bench::pass(&mut enc, &turns[n % 2].iter().map(|(p, b, g)| (*p, b, *g)).collect::<Vec<_>>());
                        gpu.stamp(&mut enc, stamps.pool, 1, None);
                        gpu.queue.submit([enc.finish()]);
                        gpu.wait();
                        let at = gpu.stamped(stamps.pool, 2);
                        (at[1] - at[0]) as f64 / 1e3
                    })
                    .collect();
                median(&times) / pairs.len() as f64
            });
            line += &format!("  {deep} pairs {:.3} {:.3}", us[0], us[1]);
        }
        println!("{line}");
    }
}

/// kbench nemo slots: the experts by position (`nemo_kernels::experts`), ten picks a position at random places of 1 GB, by packing and shape of
/// the kernel: us for `up` and for `down` of a stage where all picks lie in VRAM, beside their bytes at 540 GB/s.
pub fn slots(rounds: usize, packings: &[String], counts: &[usize], shapes: &[String]) {
    use keyhole_engine::nemo_kernels::{picked_words, products};
    let gpu = Gpu::new().expect("a GPU");
    let m = Model::nano().moe;
    let most = *counts.iter().max().unwrap();
    let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    let (z, acts) = (bench::input(&gpu, &bench::numbers(most * m.latent, 1.0, 7)), bench::input(&gpu, &bench::numbers(most * m.used * m.ff, 1.0, 9)));
    let (hidden, outs) = (gpu.storage((most * m.used * m.ff * 4) as u64), gpu.storage((most * m.used * m.latent * 4) as u64));
    let stamps = Stamps::new(&gpu, 2);
    for name in packings {
        let weights: Weights = name.parse().unwrap_or_else(|e| panic!("{e}"));
        let two = [weights; 2];
        let one = experts::bytes(m, two);
        let half = products::bytes(weights, m.ff, m.latent);
        assert_eq!(one, 2 * half, "up and down as large as each other");
        let all = (1 << 30) / one;
        let pool = gpu.storage((all * one) as u64);
        match weights {
            Weights::Kq(kq) => super::nemo::fill_packed(&gpu, &pool, half, kq, m.ff, m.latent),
            _ => fill(&gpu, &pool, half, m.ff * m.latent / 2, true),
        }
        // A run is 28 stages, each with picks of its own, and two runs of picks take turns.
        let mut state = 5u64;
        let mut random = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as usize
        };
        let picked: Vec<wgpu::Buffer> = (0..56)
            .map(|_| {
                let mut words = vec![0u32; most * picked_words(m.used)];
                words.chunks_exact_mut(picked_words(m.used)).for_each(|row| (0..m.used).for_each(|j| row[2 * m.used + j] = (random() % all) as u32));
                gpu.weights(&words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())
            })
            .collect();
        println!("{name}: {} bytes an expert", one);
        for down in [false, true] {
            for shape in shapes {
                let shape: Shape = shape.parse().unwrap_or_else(|e| panic!("{e}"));
                let kernel = experts::half(m, two, down, shape);
                let pipe = keyhole_engine::precise::kernel(&gpu, &kernel.text, &kernel.constants, &kernel.access);
                let binds: Vec<_> = picked.iter().map(|p| gpu.bind(&pipe, &if down { [&pos, &pool, p, &acts, &outs] } else { [&pos, &pool, p, &z, &hidden] })).collect();
                let mut line = format!("  {:<6}{:<8}", if down { "down" } else { "up" }, shape.to_string());
                for &count in counts {
                    gpu.queue.write_buffer(&pos, 0, &keyhole_engine::qwen4_kernels::pos(0, count));
                    let grid = (count as u32, (if down { m.latent } else { m.ff }).div_ceil(shape.rows()) as u32, m.used as u32);
                    let mut times = vec![];
                    for turn in 0..2 * rounds {
                        let mut enc = gpu.device.create_command_encoder(&Default::default());
                        bench::pass(&mut enc, &binds[turn % 2 * 28..][..28].iter().map(|b| (&pipe, b, grid)).collect::<Vec<_>>());
                        gpu.stamp(&mut enc, stamps.pool, 0, Some(2));
                        bench::pass(&mut enc, &binds[(turn + 1) % 2 * 28..][..28].iter().map(|b| (&pipe, b, grid)).collect::<Vec<_>>());
                        gpu.stamp(&mut enc, stamps.pool, 1, None);
                        gpu.queue.submit([enc.finish()]);
                        gpu.wait();
                        let at = gpu.stamped(stamps.pool, 2);
                        times.push((at[1] - at[0]) as f64 / 1e9);
                    }
                    line += &format!("  {count}: {:>6.1} ({:>5.1})", median(&times) / 28.0 * 1e6, (count * m.used * half) as f64 / 540e3);
                }
                println!("{line}");
            }
        }
    }
}
