//! Keys and values read from RAM by a kernel (`hostgather`), a probe for keeping a long
//! context's keys and values in RAM and only a cache of the blocks the indexer chooses in VRAM.
//!
//! A block is 4 positions of one attention layer's keys and values in f32 (2 key heads of 256
//! dims each): 16,384 bytes. GATHER copies a list of blocks, a workgroup a block, from a buffer
//! to the slots of a cache in VRAM. The source is in RAM (`Gpu::host_storage`, read over the
//! card's link) or, for comparison, in VRAM. Timed on the GPU's clock for lists of 1 to 2,048
//! blocks in one dispatch, and as a token would ask for them: twelve dispatches, one an attention
//! layer, in one pass. The copied words are checked against the source.

use crate::step::{encoder, timed};
use keyhole_engine::gpu::Gpu;
use wgpu::ComputePipeline;

const BLOCK: u64 = 16384; // bytes: 4 positions x (keys + values) x 2 heads x 256 dims x 4
const SOURCE_BLOCKS: u64 = 32768; // a layer's keys and values at a context of 131,072
const CACHE_BLOCKS: u64 = 2048;

const GATHER: &str = r#"
@group(0) @binding(0) var<storage, read> list: array<vec2<u32>>;      // [entry]: (source block, cache slot)
@group(0) @binding(1) var<storage, read> src: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read_write> cache: array<vec4<u32>>;

const VEC = 1024u; // vec4s in a block

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let e = list[group.x];
    let s = e.x * VEC + lane;
    let d = e.y * VEC + lane;
    let a = src[s];
    let b = src[s + 256u];
    let c = src[s + 512u];
    let f = src[s + 768u];
    cache[d] = a;
    cache[d + 256u] = b;
    cache[d + 512u] = c;
    cache[d + 768u] = f;
}
"#;

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn word(i: u64) -> u32 {
    (i as u32).wrapping_mul(2654435761).rotate_left(13) ^ 0x5bd1e995
}

pub fn host_gather(runs: usize) {
    let gpu = Gpu::new().expect("a GPU");
    let bytes = SOURCE_BLOCKS * BLOCK;
    let (host, at) = gpu.host_storage(bytes, false);
    // Safety: `at` is the host buffer's `bytes` bytes, mapped for the program's life.
    let words = unsafe { std::slice::from_raw_parts_mut(at as *mut u32, (bytes / 4) as usize) };
    words.iter_mut().enumerate().for_each(|(i, w)| *w = word(i as u64));
    keyhole_engine::gpu::wrote_host();
    let vram = gpu.storage(bytes);
    let mut enc = encoder(&gpu);
    enc.copy_buffer_to_buffer(&host, 0, &vram, 0, bytes);
    gpu.queue.submit([enc.finish()]);
    gpu.wait();
    let cache = gpu.storage(CACHE_BLOCKS * BLOCK);
    let pipe: ComputePipeline = gpu.kernel(GATHER, &[]);
    // Blocks spread over the source as the indexer's choices are (a fixed scramble), each to a slot of its own.
    let list_of = |m: u64, salt: u64| -> Vec<u32> {
        let mut seen = std::collections::HashSet::new();
        let mut out = vec![];
        let mut x = 0x9e3779b97f4a7c15u64 ^ salt;
        while (out.len() as u64) < 2 * m {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let b = (x >> 33) % SOURCE_BLOCKS;
            if seen.insert(b) {
                out.push(b as u32);
                out.push((out.len() as u32 - 1) / 2);
            }
        }
        out
    };
    let pool = gpu.stamps(2);
    println!("a block is {BLOCK} bytes; the source holds {SOURCE_BLOCKS} blocks ({:.0} MB), the cache {CACHE_BLOCKS}", bytes as f64 / 1e6);
    println!("{:>8} {:>10} | {:>12} {:>12} {:>8} | {:>12} {:>12} {:>8}", "blocks", "MB", "RAM: best us", "median us", "GB/s", "VRAM: best", "median", "GB/s");
    for m in [1u64, 16, 64, 128, 256, 512, 1024, 2048] {
        let list = gpu.weights(&u32_bytes(&list_of(m, m)));
        let (from_host, from_vram) = (gpu.bind(&pipe, &[&list, &host, &cache]), gpu.bind(&pipe, &[&list, &vram, &cache]));
        let time = |bind: &wgpu::BindGroup| {
            timed(&gpu, pool, runs, |enc| {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                pass.set_bind_group(0, bind, &[]);
                pass.dispatch_workgroups(m as u32, 1, 1);
            })
        };
        let ((hb, hm), (vb, vm)) = (time(&from_host), time(&from_vram));
        let mb = (m * BLOCK) as f64 / 1e6;
        println!("{m:>8} {mb:>10.2} | {:>12.1} {:>12.1} {:>8.1} | {:>12.1} {:>12.1} {:>8.1}", hb * 1e6, hm * 1e6, mb / 1e3 / hm, vb * 1e6, vm * 1e6, mb / 1e3 / vm);
    }
    // A token: twelve layers, each its own list, one dispatch each in one pass.
    println!("a token's twelve dispatches in one pass, blocks a layer:");
    for m in [16u64, 64, 128, 170] {
        let lists: Vec<_> = (0..12).map(|l| gpu.weights(&u32_bytes(&list_of(m, 1000 + 17 * l + m)))).collect();
        let (host_binds, vram_binds): (Vec<_>, Vec<_>) = lists.iter().map(|list| (gpu.bind(&pipe, &[list, &host, &cache]), gpu.bind(&pipe, &[list, &vram, &cache]))).unzip();
        let time = |binds: &[wgpu::BindGroup]| {
            timed(&gpu, pool, runs, |enc| {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipe);
                for b in binds {
                    pass.set_bind_group(0, b, &[]);
                    pass.dispatch_workgroups(m as u32, 1, 1);
                }
            })
        };
        let ((hb, hm), (vb, vm)) = (time(&host_binds), time(&vram_binds));
        let mb = (12 * m * BLOCK) as f64 / 1e6;
        println!("  {m:>4} a layer, {mb:6.2} MB a token: from RAM best {:.1} us, median {:.1} ({:.1} GB/s); from VRAM best {:.1}, median {:.1}", hb * 1e6, hm * 1e6, mb / 1e3 / hm, vb * 1e6, vm * 1e6);
    }
    // The bits: the last list of 2,048 from RAM, read back against the source's words.
    let entries = list_of(2048, 2048);
    let list = gpu.weights(&u32_bytes(&entries));
    let bind = gpu.bind(&pipe, &[&list, &host, &cache]);
    let mut enc = encoder(&gpu);
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(2048, 1, 1);
    }
    let staging = gpu.staging(CACHE_BLOCKS * BLOCK);
    enc.copy_buffer_to_buffer(&cache, 0, &staging, 0, CACHE_BLOCKS * BLOCK);
    gpu.queue.submit([enc.finish()]);
    let mut bad = 0usize;
    gpu.read(&[&staging], |_, back| {
        for pair in entries.chunks_exact(2) {
            let (b, s) = (pair[0] as u64, pair[1] as u64);
            for w in 0..BLOCK / 4 {
                let got = u32::from_le_bytes(back[((s * BLOCK) + 4 * w) as usize..][..4].try_into().unwrap());
                bad += (got != word(b * BLOCK / 4 + w)) as usize;
            }
        }
    });
    println!("the bits: {} of {} words copied from RAM differ from the source", bad, 2048 * BLOCK / 4);
}
