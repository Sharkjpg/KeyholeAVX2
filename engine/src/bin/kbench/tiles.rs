//! The products of a dense model (`keyhole_engine::slabs`) on this card: us a matrix by packing, size and the positions of a run.
//!
//!   kbench tiles [ROUNDS] [only=19968x6656,...] [packings=IQ3_XXS,IQ3_S] [counts=1,2,4,6,8,16] [deep=2] [same] [apart] [fix] [units=32x4,...]
//!
//! `counts` are runs of `slabs::few` with a kernel of just so many positions. With `same` the matrix lies in the
//! card's cache where it fits: what the computing takes by itself. With `apart` each product of a turn writes to a place of its own, so that no
//! barrier stands between them: what a product takes while others are at work. `text=FILE` writes the first kernel's text, for `kbench isa`.
//! `try=FILE@XxYxZ,..`: a kernel's text from a file with `few`'s bindings, in so many workgroups, for the first of `counts`, beside the others.
//! With `own=1x4x2x3,..` those of `slabs::own`, a row a thread. With `units` the products of `slabs::units`, in 16-bit floats on the card's matrix units, in these cuts; `text=` writes the SPIR-V of the first.

use crate::isa::Teller;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::nemo_kernels::Pos;
use keyhole_engine::nemo_kernels::products::Weights;
use keyhole_engine::precise;
use keyhole_engine::search::bench::{self, Rng, Stamps, median};
use keyhole_engine::slabs;
use wgpu::{BindGroup, BufferUsages};

/// Whose product: `few`'s, on the units, or on them with a row a thread; or the text of a file, by its number.
#[derive(Clone, Copy, PartialEq)]
enum Way {
    Few,
    Tried(usize),
    Units(slabs::units::Cutting),
    Own(slabs::own::Cutting),
}

pub fn tiles(args: &[String]) {
    let list = |of: &str, usual: &str| args.iter().find_map(|a| a.strip_prefix(of)).unwrap_or(usual).split(',').filter(|s| !s.is_empty()).map(str::to_string).collect::<Vec<_>>();
    let numbers = |of: &str, usual: &str| list(of, usual).iter().map(|v| v.parse::<usize>().expect("a number")).collect::<Vec<_>>();
    let rounds = args.iter().find_map(|a| a.parse::<usize>().ok()).unwrap_or(3);
    let (counts, fixes, same) = (numbers("counts=", "1,2,4,6,8,16"), args.iter().any(|a| a == "fix"), args.iter().any(|a| a == "same"));
    let apart = args.iter().any(|a| a == "apart");
    // deep=2: two slabs a thread; `fix`: what making the inputs takes.
    let deep = args.iter().find_map(|a| a.strip_prefix("deep=")).map(|v| v.parse::<usize>().unwrap());
    let file = args.iter().find_map(|a| a.strip_prefix("text="));
    let rounded = args.iter().any(|a| a == "rounded"); // inputs of one byte (`slabs::coarse`)
    let cuts: Vec<slabs::units::Cutting> = list("units=", "").iter().map(|c| c.parse().unwrap_or_else(|e| panic!("{e}"))).collect();
    let owns: Vec<slabs::own::Cutting> = list("own=", "").iter().map(|c| c.parse().unwrap_or_else(|e| panic!("{e}"))).collect();
    // `isa` with `own=`: the first kernel's machine code (KBENCH_WAVE=32).
    if let Some(cut) = owns.first().filter(|_| args.iter().any(|a| a == "isa")) {
        let (packing, size) = (list("packings=", "IQ3_XXS").remove(0), list("only=", "19968x6656").remove(0));
        let weights: Weights = packing.parse().unwrap_or_else(|_| Weights::Kq(keyhole_engine::kquants::Kq::ALL.into_iter().find(|k| k.name() == packing).expect("a packing")));
        let (rows, cols) = size.split_once('x').map(|(r, c)| (r.parse().unwrap(), c.parse().unwrap())).expect("ROWSxCOLS");
        return crate::mma::isa_of(&slabs::own::product(weights, rows, cols, *cut), 5, &format!("{packing} {size} by {cut}"));
    }
    if let Some(cut) = cuts.first().filter(|_| args.iter().any(|a| a == "isa")) {
        let (packing, size) = (list("packings=", "IQ3_XXS").remove(0), list("only=", "19968x6656").remove(0));
        let weights: Weights = packing.parse().unwrap_or_else(|_| Weights::Kq(keyhole_engine::kquants::Kq::ALL.into_iter().find(|k| k.name() == packing).expect("a packing")));
        let (rows, cols) = size.split_once('x').map(|(r, c)| (r.parse().unwrap(), c.parse().unwrap())).expect("ROWSxCOLS");
        return crate::mma::isa_of(&slabs::units::product(weights, rows, cols, *cut, false), 5, &format!("{packing} {size} by {cut}"));
    }
    let tried: Vec<(String, [u32; 3])> = list("try=", "").iter().map(|t| {
        let (file, groups) = t.split_once('@').expect("FILE@XxYxZ");
        let groups: Vec<u32> = groups.split('x').map(|n| n.parse().expect("a number")).collect();
        (file.to_string(), groups.try_into().expect("XxYxZ"))
    }).collect();
    let gpu = if file.is_none() { Some(Gpu::new().expect("a GPU")) } else { None };
    let teller = Teller::new();
    for packing in list("packings=", "IQ3_XXS,IQ3_S") {
        let weights: Weights = packing.parse().unwrap_or_else(|_| if packing == "BF16" { Weights::Bf16 } else { Weights::Kq(keyhole_engine::kquants::Kq::ALL.into_iter().find(|k| k.name() == packing).expect("a packing")) });
        for size in list("only=", "19968x6656") {
            let (rows, cols) = size.split_once('x').map(|(r, c)| (r.parse::<usize>().unwrap(), c.parse::<usize>().unwrap())).expect("ROWSxCOLS");
            if let (Some(file), Some(cut)) = (file, owns.first()) {
                let words = slabs::own::product(weights, rows as u32, cols as u32, *cut);
                std::fs::write(file, words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).expect("the file");
                return;
            }
            if let (Some(file), Some(cut)) = (file, cuts.first()) {
                let words = slabs::units::product(weights, rows as u32, cols as u32, *cut, false);
                std::fs::write(file, words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).expect("the file");
                return;
            }
            if let Some(file) = file {
                let kernel = if fixes { slabs::fix(cols, slabs::takes_sums(weights)) } else { slabs::few_by(weights, rows, cols, counts[0], deep.unwrap_or(slabs::deep(weights, rows, cols, counts[0])), rounded) };
                std::fs::write(file, kernel.text).expect("the file");
                return;
            }
            let gpu = gpu.as_ref().unwrap();
            // Random rows as the file would have them, their half floats made small numbers by the layout's own reading: any codes will do for the time.
            let mut random = Rng::new(9);
            let row = slabs::file_row(weights, cols);
            let slab: Vec<u8> = (0..slabs::ROWS * row).map(|i| if i % (row / (cols / 256)) % 2 == 1 { random.next() as u8 & 0x97 | 0x10 } else { random.next() as u8 }).collect();
            let mut laid = vec![0u32; slabs::slab_bytes(weights, cols) / 4];
            slabs::lay_slab(weights, cols, &slab, &mut laid);
            let bytes = slabs::bytes(weights, rows, cols);
            let one: Vec<u8> = laid.iter().flat_map(|w| w.to_le_bytes()).collect();
            let copies = if same { 1 } else { ((1usize << 30) / bytes).clamp(2, 64) };
            let stride = bytes.next_multiple_of(256);
            let w = gpu.storage((copies * stride) as u64);
            let whole: Vec<u8> = one.iter().copied().cycle().take(bytes).collect();
            (0..copies).for_each(|c| gpu.load(&w, (c * stride) as u64, &whole));
            let table = slabs::table(weights);
            let table = gpu.weights(&if table.is_empty() { vec![0u8; 16] } else { table.iter().flat_map(|w| w.to_le_bytes()).collect() });
            println!("{packing} {rows} x {cols}: {bytes} bytes ({:.3} of the file's), at 540 GB/s {:.1} us", bytes as f64 / (rows * row) as f64, bytes as f64 / 540e3);
            let ways: Vec<Way> = if cuts.is_empty() && owns.is_empty() { vec![Way::Few] } else { cuts.iter().copied().map(Way::Units).chain(owns.iter().copied().map(Way::Own)).collect() };
            let trials: Vec<(&usize, Way)> = (0..tried.len()).map(|i| (&counts[0], Way::Tried(i))).collect();
            for (&count, way) in counts.iter().flat_map(|count| ways.iter().map(move |way| (count, *way))).chain(trials) {
                let deep = deep.unwrap_or(slabs::deep(weights, rows, cols, count));
                let (kernel, groups) = match way {
                    Way::Units(cut) => (slabs::units::kernel(weights, rows, cols, cut, false), cut.groups(rows, count)),
                    Way::Own(cut) => (slabs::own::kernel(weights, rows, cols, cut), cut.groups(rows, count)),
                    Way::Tried(i) => {
                        let like = slabs::few_by(weights, rows, cols, 1, 1, rounded);
                        (keyhole_engine::nemo_kernels::Kernel { text: std::fs::read_to_string(&tried[i].0).expect("a kernel's text"), ..like }, tried[i].1)
                    }
                    Way::Few => (slabs::few_by(weights, rows, cols, count, deep, rounded), slabs::few_groups_by(rows, cols, count, count, deep)),
                };
                let pipe = precise::kernel(gpu, &kernel.text, &kernel.constants, &kernel.access);
                let x = bench::input(gpu, &bench::numbers(if !matches!(way, Way::Few | Way::Tried(_)) { cols * count.next_multiple_of(64) / 2 } else if slabs::whole_inputs(weights) { slabs::fixed_bytes(cols, count) / 4 } else { cols * count }, 1.0, 7));
                let y_bytes = (4 * rows * count * match way { Way::Units(_) => 1, Way::Own(cut) => cut.stretches as usize, Way::Few | Way::Tried(_) => slabs::Sums::of(rows, cols).count() }) as u64;
                let ys: Vec<wgpu::Buffer> = (0..if apart { copies } else { 1 }).map(|_| gpu.storage(y_bytes)).collect();
                let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
                gpu.queue.write_buffer(&pos, 0, &Pos { count: count as u32, ..Default::default() }.bytes());
                let binds: Vec<BindGroup> = (0..copies).map(|c| {
                    let part = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &w, offset: (c * stride) as u64, size: std::num::NonZeroU64::new(bytes as u64) });
                    let all = [pos.as_entire_binding(), part, x.as_entire_binding(), ys[c % ys.len()].as_entire_binding(), table.as_entire_binding()];
                    let entries: Vec<_> = all.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
                    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries })
                }).collect();
                let turns = if same { 8 } else { copies / 2 };
                let run = |enc: &mut wgpu::CommandEncoder, first: usize| bench::pass(enc, &(0..turns).map(|i| (&pipe, &binds[(first + i) % copies], groups.into())).collect::<Vec<_>>());
                let times = races(gpu, rounds, 1, |enc, _| run(enc, copies / 2), |enc, _| run(enc, 0));
                let us = median(&times[0]) / turns as f64;
                let told = teller.as_ref().and_then(|t| t.told(&kernel.text, &kernel.constants).ok()).and_then(|(_, _, said)| said.iter().find(|s| s.0 == "numUsedVgprs").map(|s| s.1.clone()));
                let how = match way { Way::Few => format!("{deep} deep"), Way::Tried(i) => tried[i].0.clone(), Way::Units(cut) => format!("units {cut}"), Way::Own(cut) => format!("own {cut}") };
                println!("  {count:>5} positions, {how} {:>9.1} us {:>6.2} T weights a second   {} registers", us * 1e6, (rows * cols * count) as f64 / us / 1e12, told.unwrap_or_default());
            }
        }
    }
}

/// Seconds of each of `n` works, every one timed forward and then back each round (A B B A) after `warm`.
pub(super) fn races(gpu: &Gpu, rounds: usize, n: usize, warm: impl Fn(&mut wgpu::CommandEncoder, usize), work: impl Fn(&mut wgpu::CommandEncoder, usize)) -> Vec<Vec<f64>> {
    let stamps = Stamps::new(gpu, 2);
    let mut all = vec![vec![]; n];
    for _ in 0..rounds {
        for c in (0..n).chain((0..n).rev()) {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            warm(&mut enc, c);
            gpu.stamp(&mut enc, stamps.pool, 0, Some(2));
            work(&mut enc, c);
            gpu.stamp(&mut enc, stamps.pool, 1, None);
            gpu.queue.submit([enc.finish()]);
            gpu.wait();
            let at = gpu.stamped(stamps.pool, 2);
            all[c].push((at[1] - at[0]) as f64 / 1e9);
        }
    }
    all
}
