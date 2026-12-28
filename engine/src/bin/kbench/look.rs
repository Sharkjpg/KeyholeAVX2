//! The first look over the drafting head's list (keyhole_engine::look, qwen4_kernels/look.rs) against the output product and
//! TOP10's first round that it stands for, on a head's own matrix:
//!
//!   kbench look HEAD [LIST] [ROUNDS] [H.bin ...]   the head's file; a list of its first LIST tokens (32,768), of its last 40 and
//!                                                  of 4,096 more; H.bin: vectors that draft steps gave the output product
//!                                                  (records of 8 bytes and d floats), else made of the list's own rows
//!   KBENCH_THREADS=N                               a workgroup's threads at most (1,024)
//!
//! It says what the load's part takes, how often a look finds the ten that the product does, and the time of both, their
//! kernels one after another as in a draft step: read cold, and again at once, as a chain's next step finds them.

use crate::isa::Teller;
use keyhole_engine::gguf;
use keyhole_engine::gpu::{bytes, Gpu};
use keyhole_engine::look::Directions;
use keyhole_engine::qwen4_kernels as k;
use keyhole_engine::search::bench::{self, Stamps};
use keyhole_engine::{cpu, mxfp4};
use std::path::Path;
use std::time::Instant;
use wgpu::{BindGroup, CommandEncoder, ComputePipeline};

pub fn look(path: &Path, list: usize, rounds: usize, vectors: &[String]) {
    let gpu = Gpu::new().expect("a GPU");
    let g = gguf::read(path).expect("the head's header");
    let t = &g.tensors["output.weight"];
    let (typ, d, vocab) = (t.typ, t.dims[0] as usize, t.dims[1] as usize);
    let q8 = match typ {
        gguf::Q8_0 => true,
        gguf::Q4_0 => false,
        _ => panic!("the head's output matrix is neither Q8_0 nor Q4_0"),
    };
    let all = g.bytes(&mut std::fs::File::open(&t.file).expect("the head's file"), "output.weight", typ).expect("its output matrix");
    let body = if q8 { 32 } else { 16 };
    let row = d / 32 * (2 + body);
    let mut tokens: Vec<usize> = (0..list).chain(vocab - 40..vocab).collect();
    let fixed = tokens.len();
    tokens.extend((0..4096).map(|i| list + i * ((vocab - 40 - list) / 4096)));
    let n = tokens.len();
    let rows: Vec<u8> = tokens.iter().flat_map(|&t| &all[t * row..][..row]).copied().collect();
    let mut packed = vec![0; rows.len()];
    mxfp4::split(&rows, &mut packed, 2, body);
    let decode = |i: usize, out: &mut [f32]| out.copy_from_slice(&(if q8 { cpu::q8_row } else { cpu::q4_row })(&rows[i * row..][..row]));
    cpu::run(16, &|_| ()); // the pool's threads are there
    let t0 = Instant::now();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get() / 2).max(1);
    let directions = Directions::of(d, &keyhole_engine::look::picked(list, fixed), &decode, threads);
    let t1 = Instant::now();
    let looks = directions.rows(n, &decode, &cpu::run);
    println!("{}: {n} rows of {d}; the directions in {:.0} ms, the rows' first looks in {:.0} ms, {:.1} MB for {:.1}", path.file_name().unwrap().to_string_lossy(), (t1 - t0).as_secs_f64() * 1e3, t1.elapsed().as_secs_f64() * 1e3, looks.len() as f64 * 4e-6, packed.len() as f64 / 1e6);
    let per = k::look_rows(n);
    let mut placed = vec![0u32; k::LOOK_GROUPS * per * k::LOOK_WORDS];
    looks.chunks_exact(k::LOOK_WORDS).enumerate().for_each(|(p, one)| placed[k::look_slot(p, n) * k::LOOK_WORDS..][..k::LOOK_WORDS].copy_from_slice(one));

    let f = |v: usize| v as f64;
    let (top, parts) = k::top10_live();
    let own = k::look(q8, d, n, std::env::var("KBENCH_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(1024));
    let sources = [if q8 { k::q8(1, 1) } else { k::q4(1, 1) }, top, k::bf16_as("1x1a8".parse().unwrap()), own];
    let ten = |first: f64| vec![("N", f(n)), ("FIRST", first)];
    let [c_product, c_first, c_second, c_along] = [vec![("ROWS", f(n)), ("BLOCKS", f(d / 32))], ten(1.0), ten(0.0), vec![("ROWS", f(k::LOOK_DIRS + 1)), ("BLOCKS", f(d / 32)), ("PERIOD", 1.0)]];
    let pipes = bench::compiled(&gpu, &[(&sources[0], &c_product), (&sources[1], &c_first), (&sources[1], &c_second), (&sources[2], &c_along), (&sources[3], &[])]);
    let (w, along, first) = (gpu.weights(&packed), gpu.weights(&directions.of_h()), gpu.weights(bytes_of(&placed)));
    let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&pos, 0, &k::pos(0, 1));
    let h = gpu.storage((d * 4) as u64);
    let (logits, z) = (gpu.storage((n * 4) as u64), gpu.storage(4 * (k::LOOK_DIRS as u64 + 4)));
    let [part_a, part_b] = [0; 2].map(|_| gpu.storage((parts * 80 + 4) as u64));
    [&part_a, &part_b].iter().for_each(|p| gpu.queue.write_buffer(p, parts as u64 * 80, &(n as u32).to_le_bytes()));
    let long = gpu.weights(&(n as u32).to_le_bytes());
    let [top_a, top_b] = [0; 2].map(|_| gpu.storage(80));
    let binds: Vec<BindGroup> = vec![
        gpu.bind(&pipes[0], &[&pos, &w, &h, &logits]),
        gpu.bind(&pipes[1], &[&logits, &part_a, &top_a]),
        gpu.bind(&pipes[2], &[&logits, &part_a, &top_a]),
        gpu.bind(&pipes[3], &[&pos, &along, &h, &z]),
        gpu.bind(&pipes[4], &[&z, &first, &w, &h, &part_b, &long]),
        gpu.bind(&pipes[2], &[&logits, &part_b, &top_b]),
    ];
    let step = |i: usize| -> (&ComputePipeline, &BindGroup, bench::Grid) {
        let grids = [(1, 256, n.div_ceil(256) as u32), (parts as u32, 1, 1), (1, 1, 1), (1, 256, (k::LOOK_DIRS + 1).div_ceil(256) as u32), (k::LOOK_GROUPS as u32, 1, 1), (1, 1, 1)];
        (&pipes[[0, 1, 2, 3, 4, 2][i]], &binds[i], grids[i])
    };
    if let Some(teller) = Teller::new() {
        for (what, i, constants) in [("the product", 0, &c_product), ("the look", 3, &vec![])] {
            println!("  {what}: {:?} registers", teller.registers(&sources[i], constants));
        }
    }

    // The tens of both, on real vectors where there are some.
    let mut given: Vec<Vec<f32>> = vectors.iter().flat_map(|p| std::fs::read(p).expect("vectors").chunks_exact(8 + 4 * d).map(|r| r[8..].chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect()).collect::<Vec<Vec<f32>>>()).collect();
    if given.is_empty() {
        let mut r = bench::Rng::new(3);
        let mut one = vec![0f32; d];
        given = (0..200)
            .map(|_| {
                let mut h = vec![0f32; d];
                for i in 0..8 {
                    decode(r.next() as usize % n, &mut one);
                    h.iter_mut().zip(&one).for_each(|(h, w)| *h += w * 20.0 / (1.0 + i as f32));
                }
                h
            })
            .collect();
    }
    let (mut firsts, mut sure, mut found_sure, mut tens, mut far) = (0, 0, 0, 0, 0f32);
    let every = given.len().div_ceil(1500);
    let used: Vec<&Vec<f32>> = given.iter().step_by(every).collect();
    for h_now in &used {
        gpu.queue.write_buffer(&h, 0, bytes(h_now));
        let read = |steps: &[usize], out: &wgpu::Buffer| bench::read_back(&gpu, &steps.iter().map(|&i| step(i)).collect::<Vec<_>>(), out, 20);
        let (a, b) = (read(&[0, 1, 2], &top_a), read(&[3, 4, 5], &top_b));
        let value = |w: &[u32], i: usize| f32::from_bits(w[10 + i]);
        let share = 1.0 / (0..10).map(|i| (value(&a, i) - value(&a, 0)).exp()).sum::<f32>();
        firsts += usize::from(a[0] == b[0]);
        (sure, found_sure) = (sure + usize::from(share >= 0.5), found_sure + usize::from(share >= 0.5 && a[0] == b[0]));
        tens += usize::from(a[..10] == b[..10]);
        for i in 0..10 {
            if let Some(j) = (0..10).find(|&j| a[j] == b[i]) {
                far = far.max((value(&a, j) - value(&b, i)).abs());
            }
        }
    }
    println!("  {} vectors: the most likely token found {firsts} times, {found_sure} of the {sure} given half or more; the ten all the same and in order {tens} times; a token's two logits at most {far:.1e} apart", used.len());

    // The times.
    let stamps = Stamps::new(&gpu, 2);
    let other = gpu.storage(160 << 20);
    let fetch = gpu.kernel(&k::fetch(), &[]);
    let fetched = gpu.bind(&fetch, &[&other, &gpu.storage(256)]);
    gpu.queue.write_buffer(&h, 0, bytes(used[used.len() / 2]));
    let cases: [(&str, &[usize]); 8] = [("the product, the ten in two rounds", &[0, 1, 2]), ("the look: h along, the look, the second round", &[3, 4, 5]), ("  the product", &[0]), ("  the ten's first round", &[1]), ("  the ten's second round", &[2]), ("  h along the directions", &[3]), ("  the look", &[4]), ("  the product and the first round", &[0, 1])];
    for (how, cold) in [("read cold", true), ("read again at once", false)] {
        let run = |enc: &mut CommandEncoder, c: usize| bench::pass(enc, &cases[c].1.iter().map(|&i| step(i)).collect::<Vec<_>>());
        let before = |enc: &mut CommandEncoder, c: usize| match cold {
            true => bench::pass(enc, &[(&fetch, &fetched, (256, 1, 1))]),
            false => run(enc, c),
        };
        let times = bench::alternation(&gpu, stamps.pool, rounds, cases.len(), before, run);
        println!("  {how}, us: {}", cases.iter().zip(&times).map(|(c, t)| format!("{} {:.1}", c.0.trim(), t.0 * 1e6)).collect::<Vec<_>>().join("; "));
    }
}

fn bytes_of(words: &[u32]) -> &[u8] {
    // Safety: plain words, read as bytes.
    unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) }
}
