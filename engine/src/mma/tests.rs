use super::*;

/// FNV-1a over a kernel's words.
fn fnv(words: &[u32]) -> u64 {
    words.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &w| (h ^ w as u64).wrapping_mul(0x100_0000_01b3))
}

/// The products' sizes the words are made for: Qwen4-35B-A3B's dense products and experts, rows by columns.
const SIZES: [(u32, u32); 9] = [(260, 8192), (8192, 256), (12352, 2048), (2048, 4096), (9216, 2048), (12288, 2048), (1024, 2048), (2048, 512), (512, 2048)];

/// The shapes of the engine (SHAPE, MANY) and of kbench's comparisons, for four subgroups of 64 threads.
const SHAPES: [Shape; 9] = [
    SHAPE,
    MANY,
    Shape { rt: 128, pt: 64, tr: 4, tp: 2 },
    Shape { rt: 64, pt: 128, tr: 2, tp: 4 },
    Shape { rt: 128, pt: 128, tr: 4, tp: 4 },
    Shape { rt: 64, pt: 64, tr: 4, tp: 1 },
    Shape { rt: 128, pt: 64, tr: 8, tp: 1 },
    Shape { rt: 64, pt: 32, tr: 2, tp: 1 },
    Shape { rt: 256, pt: 32, tr: 4, tp: 2 },
];

const CODES: [Codes; 6] = [Codes::Q8, Codes::Iq4, Codes::Iq4xs, Codes::Q4k, Codes::Q5k, Codes::Q6k];

/// Every kernel of this module that AMD's matrix units take (an inner size of 16, subgroups of 64 holding 4
/// components), by group: the group's name and the FNV-1a of its kernels' hashes in order.
fn groups() -> Vec<(String, u64)> {
    let mut out: Vec<(String, u64)> = vec![];
    let mut group = |name: String, kernels: Vec<Vec<u32>>| {
        let hashes: Vec<u32> = kernels.iter().flat_map(|w| {
            let h = fnv(w);
            [h as u32, (h >> 32) as u32]
        }).collect();
        out.push((name, fnv(&hashes)));
    };
    group("probe".into(), vec![probe()]);
    group("limbs".into(), [8u32, 16, 32, 64, 128, 256].iter().flat_map(|&b| [false, true].map(|m| limbs(b, m))).collect());
    group("rate".into(), [(2000u32, 8u32, false), (2000, 8, true), (100, 4, false), (100, 4, true)].iter().map(|&(r, c, h)| rate(r, c, h)).collect());
    group("rate_int8".into(), [(100u32, 8u32, 16u32), (100, 8, 32), (2000, 8, 32)].iter().map(|&(r, c, k)| rate_int8(r, c, k)).collect());
    group("q8".into(), SIZES.iter().flat_map(|&(rows, cols)| SHAPES.map(|sh| q8(rows, cols / 32, sh))).collect());
    for codes in CODES {
        for made in [false, true] {
            let run: Vec<Vec<u32>> = SIZES
                .iter()
                .flat_map(|&(rows, cols)| SHAPES.iter().flat_map(move |&sh| [(rows, 0), (2 * rows + 64, rows)].map(|(row, at)| product(rows, cols / 32, sh, codes, Rows::Run { row, at }, made))))
                .collect();
            group(format!("{codes:?} run{}", if made { " made" } else { "" }), run);
            let vec4 = !matches!(codes, Codes::Q8 | Codes::Iq4);
            let expert: Vec<Vec<u32>> = SIZES
                .iter()
                .flat_map(|&(rows, cols)| SHAPES.iter().flat_map(move |&sh| [0u32, 131072].map(|at| product(rows, cols / 32, sh, codes, Rows::Expert { at, vec4 }, made))))
                .collect();
            group(format!("{codes:?} expert{}", if made { " made" } else { "" }), expert);
        }
    }
    // The markers the engine's kernel maker takes, as its load makes them (qwen4/open.rs `make`).
    let mut markers = vec![];
    for codes in CODES {
        for &(rows, cols) in &SIZES {
            markers.push(marker(codes, rows as usize, cols as usize, rows as usize, 0));
            markers.push(marker(codes, rows as usize, cols as usize, 3 * rows as usize, rows as usize));
            markers.push(marker_many(codes, 0, rows as usize, cols as usize, 7));
            markers.push(marker_many(codes, 262144, rows as usize, cols as usize, 9));
        }
    }
    // AMD's units in the engine's own shapes, whatever this process's device took (`way`).
    let amd = Way { units: AMD, dense: SHAPE, many: MANY, placed: false, floats: false, shared: false, numbered: false, held: false };
    group("markers".into(), markers.iter().map(|m| from_marker_on(m, amd).expect("a marker").0).collect());
    out
}

/// The words of every kernel AMD's units take are those the module wrote before it took other units: the
/// hashes of the code at 9720e35e, group by group.
#[test]
fn amd_words_as_before() {
    const BEFORE: [(&str, u64); 30] = [
        ("probe", 0xc74e47bfb8283628),
        ("limbs", 0x95fe7656b96acbef),
        ("rate", 0x5b74f269aa3e0154),
        ("rate_int8", 0xda94753f3020dfd4),
        ("q8", 0x4eabce5031989ded),
        ("Q8 run", 0x78cc6638bcb7017c),
        ("Q8 expert", 0xee41628f7a5ccd71),
        ("Q8 run made", 0x1551dcfe70a19965),
        ("Q8 expert made", 0x914902e0e00ea514),
        ("Iq4 run", 0xfe6fb7772cd890d2),
        ("Iq4 expert", 0x28c3bc782f588fce),
        ("Iq4 run made", 0xd191265a7977aa3f),
        ("Iq4 expert made", 0x11b016276f3d26ca),
        ("Iq4xs run", 0x5e89477aa6506566),
        ("Iq4xs expert", 0x8953a6a7cdfe87b6),
        ("Iq4xs run made", 0xf5c0c772a21cab89),
        ("Iq4xs expert made", 0x793d1351ccf1d390),
        ("Q4k run", 0x5ef8b5f62a792acd),
        ("Q4k expert", 0x6ae9382b35bc428c),
        ("Q4k run made", 0x418bf9383e7c48fe),
        ("Q4k expert made", 0x85b01af52036ff73),
        ("Q5k run", 0xdd51e11284e64332),
        ("Q5k expert", 0x4dd014bfc3b1e41b),
        ("Q5k run made", 0xa23c757862c0ff45),
        ("Q5k expert made", 0x37724d6efaa3d792),
        ("Q6k run", 0x3e2de4fd8c5d36c4),
        ("Q6k expert", 0x9884bd626361ffd8),
        ("Q6k run made", 0xe619d07e2fad2b82),
        ("Q6k expert made", 0x697b193c2e550c1e),
        ("markers", 0xbb3d9703ff115d89),
    ];
    let got = groups();
    let differ: Vec<String> = BEFORE.iter().zip(&got).filter(|(want, got)| want.0 != got.0 || want.1 != got.1).map(|(want, got)| format!("{}: 0x{:016x} for 0x{:016x}", got.0, got.1, want.1)).collect();
    assert!(got.len() == BEFORE.len() && differ.is_empty(), "kernels whose words moved: {differ:?}");
}

/// The words of every kernel placed for AMD's threads (mma/placed.rs `product`) are those the module wrote before it
/// wrote a mixer's up product with its output in one (`placed::mixer`): one hash of the code at 67d397e7, over
/// Qwen4-35B-A3B's products in the shapes the rule and kbench take, with one and two stages of workgroup memory. A tune's
/// entries are hashed from these words (crate::tune::sources), so a word that moves makes every such tune stale.
#[test]
fn placed_words_as_before() {
    let shapes = [placed::SHAPE, placed::FEW_ROWS, placed::WIDE_ROWS, Shape { rt: 64, pt: 64, tr: 2, tp: 2 }];
    let mut hashes: Vec<u32> = vec![];
    for codes in CODES {
        for &(rows, cols) in &SIZES {
            for sh in shapes {
                for two in [false, true] {
                    if placed::fits(sh, cols / 32, codes, two).is_err() || (two && (cols / 32) % 2 == 1) {
                        continue;
                    }
                    for (row, at) in [(rows, 0), (2 * rows + 64, rows)] {
                        let h = fnv(&placed::product(rows, cols / 32, sh, codes, row, at, two));
                        hashes.extend([h as u32, (h >> 32) as u32]);
                    }
                }
            }
        }
    }
    assert_eq!(format!("0x{:016x} of {} kernels", fnv(&hashes), hashes.len() / 2), "0xe503ddd69cd2a214 of 864 kernels");
}

/// Every kind of kernel for `WIDE` units is written, in the shapes kbench tries for them and the engine's own: each a
/// module of SPIR-V whose workgroup has a subgroup for each place of tiles, with the cooperative matrices of an inner
/// size of 32 (no card here runs them: kbench mma exact checks them where one does).
#[test]
fn wide_kernels_are_written() {
    let shapes: Vec<Shape> = ["128,64,2,2", "64,64,2,2", "64,128,2,2", "128,128,2,2", "128,128,4,2", "128,64,4,2", "256,64,4,2", "128,64,4,1", "64,64,2,1", "256,64,2,2", "128,32,2,1", "128,32,2,2", "64,32,2,1", "128,16,2,1", "256,32,4,1"].iter().map(|v| v.parse().expect("a shape")).collect();
    assert!(shapes.contains(&WIDE_SHAPE) && shapes.contains(&WIDE_MANY));
    let mut kernels = 0;
    for sh in shapes {
        assert!(sh.fits(WIDE).is_ok(), "{sh}: {:?}", sh.fits(WIDE));
        let made = (sh.pt * 8).is_multiple_of(sh.threads(WIDE)) && (sh.threads(WIDE) / WIDE.wave).is_multiple_of(4);
        for codes in CODES {
            let vec4 = !matches!(codes, Codes::Q8 | Codes::Iq4);
            for (by, made) in [(Rows::Run { row: 2048, at: 0 }, false), (Rows::Run { row: 2048, at: 0 }, made), (Rows::Expert { at: 64, vec4 }, false)] {
                let w = product_on(WIDE, 2048, 64, sh, codes, by, made);
                assert_eq!(w[0], 0x0723_0203, "a SPIR-V module");
                // LocalSize: the workgroup's threads, a subgroup a place of tiles.
                let size = w.windows(4).position(|v| v[0] == (6 << 16 | op::EXECUTION_MODE) && v[2] == 17).map(|i| w[i + 3]).expect("a LocalSize");
                assert_eq!(size, sh.threads(WIDE));
                // A cooperative matrix of 16 x 32 for A and of 32 x 16 for B (their rows and columns as constants of 32).
                let k32 = w.windows(4).position(|v| v[0] == (4 << 16 | op::CONSTANT) && v[3] == 32).expect("a constant 32");
                assert!(w.windows(7).any(|v| v[0] == (7 << 16 | op::TYPE_COOPERATIVE_MATRIX) && v[5] == w[k32 + 2] && v[6] != w[k32 + 2]), "{codes:?} {sh}: no matrix of 32 columns");
                kernels += 1;
            }
        }
    }
    let probe = probe_on(WIDE);
    assert_eq!(probe.windows(4).position(|v| v[0] == (6 << 16 | op::EXECUTION_MODE) && v[2] == 17).map(|i| probe[i + 3]), Some(WIDE.wave));
    assert!(kernels >= 200, "{kernels} kernels");
}

/// AMD's placed kernels (`placed`) are written for every product of Qwen4-35B-A3B's files, every packing, in the shape the
/// engine takes for it and in kbench's others, a run's outputs in their own row and placed in a wider one: each a module of
/// SPIR-V with a subgroup of 64 threads for each place of tiles, and the shape the engine's grid takes for its markers is
/// the kernel's (`run_shape`).
#[test]
fn placed_kernels_are_written() {
    let mut kernels = 0;
    for codes in CODES {
        for &(rows, cols) in &SIZES {
            let blocks = cols / 32;
            let own = placed::shape_for(codes, rows, blocks);
            assert!(placed::fits(own, blocks, codes, false).is_ok(), "{codes:?} {rows} x {cols}: {own}");
            for sh in [own, placed::SHAPE, placed::WIDE_ROWS, placed::FEW_ROWS] {
                if placed::fits(sh, blocks, codes, false).is_err() {
                    continue;
                }
                for (row, at) in [(rows, 0), (2 * rows + 64, rows)] {
                    let w = placed::product(rows, blocks, sh, codes, row, at, false);
                    assert_eq!(w[0], 0x0723_0203, "a SPIR-V module");
                    let size = w.windows(4).position(|v| v[0] == (6 << 16 | op::EXECUTION_MODE) && v[2] == 17).map(|i| w[i + 3]).expect("a LocalSize");
                    assert_eq!(size, sh.threads(AMD), "{codes:?} {rows} x {cols} {sh}");
                    kernels += 1;
                }
            }
            let placed_way = Way { units: AMD, dense: SHAPE, many: MANY, placed: true, floats: false, shared: false, numbered: false, held: false };
            let (words, _) = from_marker_on(&marker(codes, rows as usize, cols as usize, rows as usize, 0), placed_way).expect("a marker");
            assert_eq!(words, placed::product(rows, blocks, own, codes, rows, 0, false), "the marker's kernel is the placed kernel in its own shape");
            // A marker that names a tune's shape after its own words: the kernel in that shape.
            if placed::fits(placed::SHAPE, blocks, codes, false).is_ok() {
                let named = format!("{} {}", marker(codes, rows as usize, cols as usize, rows as usize, 0), placed::SHAPE);
                assert_eq!(from_marker_on(&named, placed_way).expect("a marker").0, placed::product(rows, blocks, placed::SHAPE, codes, rows, 0, false));
            }
        }
    }
    assert!(kernels >= 100, "{kernels} kernels");
}

/// A tune's list of the placed kernels' shapes reads as it is written; it names a shape for a class of products, which
/// `shape_in` takes where KEYHOLE_MMA_PLACED names none; with none named, every product takes the rule's shape, which is
/// the one the engine took before a tune could name another (`rule`, 2026-12-19's `shape_for`).
#[test]
fn a_tune_names_the_placed_kernels_shapes_by_class() {
    let asked: placed::Asked = "q8@8192:few=64x32x2x2,q5k@2048:tall=64x64x2x2".parse().expect("a list");
    assert_eq!(asked.to_string(), "q8@8192:few=64x32x2x2,q5k@2048:tall=64x64x2x2");
    assert_eq!(asked.to_string().parse::<placed::Asked>().expect("again"), asked);
    assert_eq!((asked.of(Codes::Q8, 260, 8192), asked.of(Codes::Q8, 512, 8192), asked.of(Codes::Q5k, 12288, 2048), asked.of(Codes::Q5k, 12288, 4096)), (Some(placed::SHAPE), None, Some(Shape { rt: 64, pt: 64, tr: 2, tp: 2 }), None));
    for bad in ["q8@8192:few=64x30x2x2", "q8@8192=64x32x2x2", "q9@8192:few=64x32x2x2", "q8@8192:wide=64x32x2x2", "q8@8192:few=64x32x2x2,q8@8192:few=64x16x2x1"] {
        assert!(bad.parse::<placed::Asked>().is_err(), "{bad}");
    }
    let over: placed::Asked = "q8@8192:few=64x16x2x1,q6k@2048:mid=128x32x2x2".parse().expect("a list");
    assert_eq!(asked.merged(&over).to_string(), "q5k@2048:tall=64x64x2x2,q8@8192:few=64x16x2x1,q6k@2048:mid=128x32x2x2");
    if std::env::var_os("KEYHOLE_MMA_PLACED").is_none() {
        for codes in CODES {
            for rows in [64, 260, 511, 512, 2048, 4095, 4096, 12288] {
                let was = if matches!(codes, Codes::Q4k | Codes::Q5k) && rows >= 4096 { placed::WIDE_ROWS } else if rows < 512 { placed::FEW_ROWS } else { placed::SHAPE };
                assert_eq!(placed::rule(codes, rows), was, "{codes:?} {rows}");
                assert_eq!(placed::shape_in(&placed::Asked::default(), codes, rows, 64), placed::shape_for(codes, rows, 64));
            }
        }
        assert_eq!(placed::shape_in(&asked, Codes::Q8, 260, 256), placed::SHAPE);
    }
}

/// The order in which RDNA3's threads hold a matrix of sums is known from the probe's numbers, and RDNA4's is another (results/cards.md, "Where a card's threads
/// hold a matrix, by chip"): the placed kernels are for the first alone.
#[test]
fn the_sums_places_are_told_apart() {
    let held = |row: fn(usize, usize) -> usize| -> Vec<f32> { (0..64).flat_map(|t| (0..4).map(move |j| (16 * row(t, j) + t % 16) as f32)).collect() };
    let (rdna3, rdna4) = (held(|t, j| 4 * j + t / 16), held(|t, j| [0, 8, 4, 12][t / 16] + j));
    assert_eq!((&rdna4[..5], rdna4[64]), (&[0.0, 16.0, 32.0, 48.0, 1.0][..], 128.0)); // as an RX 9070 XT's driver gave them
    assert!(places(&rdna3) && !places(&rdna4) && !places(&rdna3[..255]) && !places(&[0.0; 256]));
}

/// Workgroup memory left full of 16-bit NaNs, as any kernel may leave it to the next: one that reads there what its threads have not written yet then gives no number.
const DIRT: &str = "
@group(0) @binding(0) var<storage, read_write> sink: array<u32>;
var<workgroup> dirt: array<u32, 8000>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    for (var i = lane; i < 8000u; i += 256u) {
        dirt[i] = 0x7e007e00u | (group.x & 1u);
    }
    workgroupBarrier();
    if (dirt[(lane * 31u) % 8000u] == 1u) {
        sink[lane] = group.x;
    }
}
";

/// The kernels that a read in 16 bits takes of a fixed product (`rounded`), in every packing such a weight may have: on the f32 input, and on the 16-bit one as the load lays it
/// once for all of a layer's products (qwen4/open.rs `in_halves`: `rounded::halve` without tables). Each sum is near the true one. A file whose layers hold
/// their weights in several packings, IQ4_XS among them, was read as nonsense where that kernel wanted its numbers in the order of its tables.
#[test]
fn rounded_products_of_every_packing_are_near_the_true_sums() {
    use crate::kquants::{tests::random_blocks, Kq};
    use crate::search::bench::{input, numbers, read_back, Step};
    let Some(gpu) = crate::gpu::Gpu::of_a_test() else { return };
    if !rounded::fits(&gpu) {
        return; // a card that holds its matrices otherwise: no load gives it these kernels
    }
    let count = 256usize;
    let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&pos, 0, &crate::qwen4_kernels::pos(0, count));
    for (i, (kind, (rows, cols))) in Kq::DENSE.into_iter().flat_map(|kind| [(2048usize, 2048usize), (1024, 4096), (8192, 256)].map(|shape| (kind, shape))).enumerate() {
        let (codes, file) = (Codes::of(kind), random_blocks(kind, rows * cols / 256, 40 + i as u64));
        let mut packed = vec![0u8; crate::kquant_kernels::vram_bytes(kind, rows * cols / 256, 256)];
        crate::kquant_kernels::pack(kind, &file, &mut packed);
        let (w, xs) = (gpu.weights(&packed), numbers(count * cols, 1.0, 90 + i as u64));
        let (x, x16, y) = (input(&gpu, &xs), gpu.storage((count * cols * 2) as u64), gpu.storage((count * rows * 4) as u64));
        // The true sums, and the sums of the sizes.
        let (mut row, mut true_sums) = (vec![0f32; cols], vec![(0f64, 0f64); count * rows]);
        for (r, bytes) in file.chunks_exact(file.len() / rows).enumerate() {
            kind.dequantize(bytes, &mut row);
            for t in 0..count {
                let products = row.iter().zip(&xs[t * cols..][..cols]).map(|(&w, &x)| w as f64 * x as f64);
                true_sums[t * rows + r] = products.fold((0.0, 0.0), |(sum, sizes), p| (sum + p, sizes + p.abs()));
            }
        }
        let form: rounded::Form = rounded::usual_form(codes, rows, cols).parse().expect("a form");
        let source = rounded::marker(codes, rows, cols, rows, 0, form);
        let halved = rounded::halved_marker(&source);
        assert!(halved.is_none() || codes != Codes::Iq4xs, "the tables' codes have their numbers in another order than the others");
        for (what, (source, grid), from) in [Some(("f32", (source, form.grid(rows)), &x)), halved.map(|h| ("16-bit", h, &x16))].into_iter().flatten() {
            let kernel = rounded::kernel(&gpu, &source).expect("a kernel");
            let halve = gpu.kernel(&rounded::halve(), &[("ROW", (cols / 4) as f64), ("TABLES", 0.0), ("TILED", 1.0)]);
            let binds = [gpu.bind(&halve, &[&pos, &x, &x16]), gpu.bind(&kernel, &[&pos, &w, from, &y])];
            let steps: [Step; 2] = [(&halve, &binds[0], (1, count as u32, 1)), (&kernel, &binds[1], (count.div_ceil(grid[0] as usize) as u32, grid[1], grid[2]))];
            let got = read_back(&gpu, &steps, &y, count * rows);
            let worst = got.iter().zip(&true_sums).map(|(&y, &(sum, sizes))| (f32::from_bits(y) as f64 - sum).abs() / sizes.max(1e-30)).fold(0.0, |a, b| if b <= a { a } else { b });
            assert!(worst < 3e-3, "{kind:?} {rows} x {cols} on the {what} input: a sum is {worst:.1e} of its sizes off");
        }
    }
}

/// The kernel of the experts by expert in 16 bits (`rounded::direct`) decodes every packing it has (`rounded::expert`): a gate's shape and a down's, each sum near the true one.
#[test]
fn rounded_experts_of_every_packing_are_near_the_true_sums() {
    use crate::kquants::{tests::random_blocks, Kq};
    use crate::search::bench::{input, numbers, read_back, Step};
    let Some(gpu) = crate::gpu::Gpu::of_a_test() else { return };
    if !rounded::fits(&gpu) {
        return; // a card that holds its matrices otherwise: no load gives it these kernels
    }
    let count = 96usize;
    let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&pos, 0, &crate::qwen4_kernels::pos(0, count));
    let kinds: Vec<Kq> = Kq::ALL.into_iter().filter(|&kind| rounded::expert(kind).is_some()).collect();
    assert_eq!(kinds.len(), 11, "{kinds:?}");
    for (i, (kind, (rows, cols, form))) in kinds.into_iter().flat_map(|kind| [(512usize, 2048usize, "64x48x4x3/1l8h"), (2048, 512, "64x32x4x2/1l8h")].map(|shape| (kind, shape))).enumerate() {
        let (codes, file) = (rounded::expert(kind).expect("codes"), random_blocks(kind, rows * cols / 256, 70 + i as u64));
        let mut packed = vec![0u8; crate::kquant_kernels::vram_bytes(kind, rows * cols / 256, 256)];
        crate::kquant_kernels::pack(kind, &file, &mut packed);
        let (w, xs) = (gpu.weights(&packed), numbers(count * cols, 1.0, 190 + i as u64));
        let (x, x16, y) = (input(&gpu, &xs), gpu.storage((count * cols * 2) as u64), gpu.storage((count * rows * 4) as u64));
        let form: rounded::Lines = form.parse().expect("a form");
        let words = rounded::direct(rows as u32, (cols / 32) as u32, form, codes, Rows::Run { row: rows as u32, at: 0 }, false);
        let kernel = gpu.spirv_kernel(&words, &[true, false, false, false]);
        let halve = gpu.kernel(&rounded::halve(), &[("ROW", (cols / 4) as f64), ("TABLES", (kind == Kq::Iq4xs) as u32 as f64), ("TILED", 0.0)]);
        let binds = [gpu.bind(&halve, &[&pos, &x, &x16]), gpu.bind(&kernel, &[&pos, &w, &x16, &y])];
        let steps: [Step; 2] = [(&halve, &binds[0], (1, count as u32, 1)), (&kernel, &binds[1], (count.div_ceil(form.pt as usize) as u32, rows.div_ceil(form.rt as usize) as u32, 1))];
        let got = read_back(&gpu, &steps, &y, count * rows);
        let mut row = vec![0f32; cols];
        for (r, bytes) in file.chunks_exact(file.len() / rows).enumerate() {
            kind.dequantize(bytes, &mut row);
            for t in 0..count {
                let (sum, sizes) = row.iter().zip(&xs[t * cols..][..cols]).map(|(&w, &x)| w as f64 * x as f64).fold((0.0, 0.0), |(sum, sizes), p| (sum + p, sizes + p.abs()));
                let off = (f32::from_bits(got[t * rows + r]) as f64 - sum).abs() / sizes.max(1e-30);
                assert!(off < 4e-3, "{kind:?} {rows} x {cols}, row {r}, position {t}: {off:.1e} of its sizes off");
            }
        }
    }
}

/// A layer's experts by expert as a piece runs them (`rounded::many`, `rounded::columns`): gate and up with the activation from the positions' rows, down from what they
/// leave, for experts of several numbers of pairs. Each output is near the true one.
#[test]
fn rounded_experts_by_expert_are_near_the_true_ones() {
    use crate::kquants::{tests::random_blocks, Kq};
    use crate::search::bench::{numbers, read_back, Step};
    let Some(gpu) = crate::gpu::Gpu::of_a_test() else { return };
    if !rounded::fits(&gpu) {
        return; // a card that holds its matrices otherwise: no load gives it these kernels
    }
    let (d, ff, positions, runs) = (2048usize, 512usize, 90usize, [70usize, 1, 37, 16]);
    let words = |v: &[u32]| gpu.weights(&v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    for (kind, looked) in [(Kq::Iq4xs, true), (Kq::Q3k, false)] {
        let packing = rounded::expert(kind).expect("a packing with kernels");
        // Each expert's gate, up and down, a file's blocks with the scale of a block (its place by packing) small enough for 16-bit activations.
        let one = crate::kquant_kernels::vram_bytes(kind, ff * d / 256, 256);
        let at = if kind == Kq::Iq4xs { 0 } else { kind.block_bytes() - 2 };
        let (mut packed, mut weights) = (vec![0u8; runs.len() * 3 * one], vec![]);
        for m in 0..runs.len() * 3 {
            let mut file = random_blocks(kind, ff * d / 256, 300 + m as u64);
            file.chunks_exact_mut(kind.block_bytes()).for_each(|b| b[at..at + 2].copy_from_slice(&0x0400u16.to_le_bytes()));
            crate::kquant_kernels::pack(kind, &file, &mut packed[m * one..][..one]);
            let mut all = vec![0f32; ff * d];
            kind.dequantize(&file, &mut all);
            weights.push(all);
        }
        let xs = numbers(positions * d, 1.0, 330);
        let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&pos, 0, &crate::qwen4_kernels::pos(0, positions));
        let pairs: usize = runs.iter().sum();
        let rows: Vec<u32> = runs.iter().enumerate().flat_map(|(e, &n)| (0..n).map(move |i| ((7 * i + e) % positions) as u32)).collect();
        let forms = rounded::many();
        let experts: Vec<(u32, usize)> = runs.iter().enumerate().map(|(e, &n)| ((e * 3 * one / 16) as u32, n)).collect();
        let columns = [false, true].map(|down| rounded::columns(&experts, forms[down as usize].pt as usize, down));
        let (x, x16) = (crate::search::bench::input(&gpu, &xs), gpu.storage((positions * d * 2) as u64));
        let (h16, y) = (gpu.storage(((pairs + 16 * runs.len()) * ff * 2) as u64), gpu.storage((pairs * d * 2) as u64));
        let kernels = [
            (ff, d, 0, rounded::Out::Activation { up: (one / 16) as u32, tables: looked }),
            (d, ff, 2 * one / 16, rounded::Out::Halves),
        ];
        let made: Vec<_> = (kernels.into_iter().zip(forms))
            .map(|((rows, cols, at, out), form)| {
                let words = rounded::direct_to(rows as u32, (cols / 32) as u32, form, packing, Rows::Expert { at: at as u32, vec4: true }, false, out);
                crate::reel::in_subgroups_of(form.lanes() % WAVE, || gpu.spirv_kernel(&words, &[false; 5]))
            })
            .collect();
        let halve = gpu.kernel(&rounded::halve(), &[("ROW", (d / 4) as f64), ("TABLES", looked as u32 as f64), ("TILED", 0.0)]);
        let (w, same) = (gpu.weights(&packed), words(&(0..pairs as u32).collect::<Vec<u32>>()));
        let binds = [gpu.bind(&halve, &[&pos, &x, &x16]), gpu.bind(&made[0], &[&words(&columns[0]), &w, &x16, &h16, &words(&rows)]), gpu.bind(&made[1], &[&words(&columns[1]), &w, &h16, &y, &same])];
        let steps: [Step; 3] = [
            (&halve, &binds[0], (1, positions as u32, 1)),
            (&made[0], &binds[1], (columns[0].len() as u32 / 4, (ff / 32) as u32, 1)),
            (&made[1], &binds[2], (columns[1].len() as u32 / 4, (d / 64) as u32, 1)),
        ];
        let got = read_back(&gpu, &steps, &y, pairs * d / 2);
        let mut pair = 0;
        for (e, &n) in runs.iter().enumerate() {
            for _ in 0..n {
                let x = &xs[rows[pair] as usize * d..][..d];
                let of = |m: usize, r: usize| weights[3 * e + m][r * d..][..d].iter().zip(x).map(|(&w, &x)| w as f64 * x as f64).sum::<f64>();
                let hidden: Vec<f64> = (0..ff).map(|r| { let g = of(0, r); g / (1.0 + (-g).exp()) * of(1, r) }).collect();
                let want: Vec<f64> = (0..d).map(|r| weights[3 * e + 2][r * ff..][..ff].iter().zip(&hidden).map(|(&w, &h)| w as f64 * h).sum()).collect();
                let halves: Vec<u32> = (0..d).map(|r| half((got[(pair * d + r) / 2] >> (16 * (r % 2))) as u16).to_bits()).collect();
                let off = apart(&halves, &want);
                assert!(off < 5e-3, "{kind:?}, expert {e}, pair {pair}: {off:.1e} of its largest off");
                pair += 1;
            }
        }
    }
}

/// A 16-bit float's value.
fn half(bits: u16) -> f32 {
    let (sign, e, m) = ((bits >> 15) as u32, (bits >> 10 & 31) as i32, (bits & 1023) as f32);
    let size = if e == 0 { m / 1024.0 * 2f32.powi(-14) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
    if sign == 1 { -size } else { size }
}

/// The same kernels in a long piece's size, six times over on workgroup memory that another kernel has written full (`DIRT`): the same numbers each time. IQ4_XS's read a
/// table that its threads were still writing, in one workgroup of some thousands, and from there on a read gave no numbers at all.
#[test]
fn rounded_products_give_the_same_numbers_every_time() {
    use crate::kquants::{tests::random_blocks, Kq};
    use crate::search::bench::{input, numbers, read_back, Step};
    let Some(gpu) = crate::gpu::Gpu::of_a_test() else { return };
    if !rounded::fits(&gpu) {
        return; // a card that holds its matrices otherwise: no load gives it these kernels
    }
    let (rows, cols, count) = (12288usize, 2048usize, 1024usize);
    let pos = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&pos, 0, &crate::qwen4_kernels::pos(0, count));
    let (dirt, sink) = (gpu.kernel(DIRT, &[]), gpu.storage(1024));
    let dirty = gpu.bind(&dirt, &[&sink]);
    let (x, y) = (input(&gpu, &numbers(count * cols, 1.0, 5)), gpu.storage((count * rows * 4) as u64));
    for kind in Kq::DENSE {
        let file = random_blocks(kind, rows * cols / 256, 6);
        let mut packed = vec![0u8; crate::kquant_kernels::vram_bytes(kind, rows * cols / 256, 256)];
        crate::kquant_kernels::pack(kind, &file, &mut packed);
        let w = gpu.weights(&packed);
        let form: rounded::Form = rounded::usual_form(Codes::of(kind), rows, cols).parse().expect("a form");
        let source = rounded::marker(Codes::of(kind), rows, cols, rows, 0, form);
        let kernel = gpu.spirv_kernel(&from_marker(&source).expect("a kernel").0, uniforms(&source));
        let (bind, grid) = (gpu.bind(&kernel, &[&pos, &w, &x, &y]), form.grid(rows));
        let steps: [Step; 2] = [(&dirt, &dirty, (4096, 1, 1)), (&kernel, &bind, (count.div_ceil(grid[0] as usize) as u32, grid[1], grid[2]))];
        let first = read_back(&gpu, &steps, &y, count * rows);
        assert!(first.iter().all(|&v| f32::from_bits(v).is_finite()), "{kind:?}: an output that is no number");
        for again in 1..6 {
            let other = read_back(&gpu, &steps, &y, count * rows).iter().zip(&first).filter(|(a, b)| a != b).count();
            assert!(other == 0, "{kind:?}: {other} of {} outputs otherwise the time {again}", first.len());
        }
    }
}

/// No shader that a read in 16 bits adds indexes an array or a vector of its own by a loop's counter once its loops are written out, as they are for a driver that
/// computes that wrong (`crate::unroll`). The delta rule's preparation did, and a prompt read so on an RX 9070 with such a driver ended in no numbers.
#[test]
fn the_shaders_of_a_read_in_16_bits_index_nothing_of_theirs_by_a_loops_counter() {
    use crate::qwen4_kernels as k;
    let d = 2048usize;
    let delta = vec![("KEYS", 16.0), ("VALUES", 32.0), ("EPS", 1e-6), ("SCALE", 0.088_388_346_135_616_3), ("ROW", 12352.0), ("COPIES", 2.0), ("SLOT_OF", 17.0)];
    let kernels = [
        ("the delta rule's preparation", delta16::prep(&k::delta_chunk_prep()), delta),
        ("the inputs", rounded::halve(), vec![("ROW", (d / 4) as f64), ("TABLES", 0.0), ("TILED", 1.0)]),
        ("the inputs of the tables' codes", rounded::halve(), vec![("ROW", (d / 4) as f64), ("TABLES", 1.0), ("TILED", 0.0)]),
        ("the experts' sum", rounded::SUM.to_string(), vec![("D", d as f64), ("USED", 8.0)]),
        ("the mixers' low rank", rounded::lowrank(), vec![("LOW", 256.0), ("INJECT", 4.0), ("PARTS", rounded::PARTS as f64)]),
        ("the indexer's queries", index16::QUERIES.to_string(), vec![]),
        ("the write-back of the experts", rounded::back_halved(&k::after_moe_four(d).expect("four at 2,048")), vec![("D", d as f64), ("EPS", 1e-6), ("FIRST", 1.0), ("GATE", 256.0)]),
        ("the write-back of a mixer", rounded::back_halved(&k::after_mixer_four(d).expect("four at 2,048")), vec![("D", d as f64), ("EPS", 1e-6)]),
    ];
    for (name, source, constants) in kernels {
        assert_eq!(crate::precise::tests::by_a_variable(&crate::unroll::unroll(&source, &constants)), Vec::<String>::new(), "{name}");
    }
}

/// The largest distance of `got` from `want`, over the largest size in `want`; no number counts as infinitely far.
fn apart(got: &[u32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let size = want.iter().fold(1e-30, |a: f64, v| a.max(v.abs()));
    got.iter().zip(want).map(|(&g, w)| (f32::from_bits(g) as f64 - w).abs()).fold(0.0, |a, b| if b <= a { a } else { b }) / size
}

/// The other kernels of a read in 16 bits, which take the units' matrices number by number too (`lay`): the delta rule's walk (`delta16`) and the indexer's scores
/// (`index16`) against the exact shaders', the products of bf16 weights (`rounded::bf16`) and a mixer's output (`rounded::Out::Mixed`) against the CPU's sums.
#[test]
fn the_other_kernels_in_16_bits_are_near_the_exact_ones() {
    use crate::kquants::{tests::random_blocks, Kq};
    use crate::qwen4_kernels as k;
    use crate::search::bench::{floats, input, numbers, read_back, Step};
    let Some(gpu) = crate::gpu::Gpu::of_a_test() else { return };
    if !rounded::fits(&gpu) {
        return;
    }
    let mut far: Vec<String> = vec![];
    let mut near = |what: &str, off: f64, most: f64| {
        eprintln!("{what}: {off:.1e} of the largest off (at most {most:.0e})");
        if !(off < most) {
            far.push(format!("{what}: {off:.1e}"));
        }
    };
    let at = |pos: usize, count: usize| {
        let b = gpu.buffer(16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&b, 0, &k::pos(pos, count));
        b
    };
    let exact = |words: Vec<u32>| words.into_iter().map(|w| f32::from_bits(w) as f64).collect::<Vec<f64>>();

    // The delta rule by chunks: 5 whole ones and a part of one.
    let (keys, values, dk, copies, count, row) = (16usize, 32usize, 128usize, 8usize, 180usize, 12352usize);
    let pos = at(0, count);
    let constants = [("KEYS", keys as f64), ("VALUES", values as f64), ("EPS", 1e-6), ("SCALE", 0.088_388_346_135_616_3), ("ROW", row as f64), ("COPIES", copies as f64)];
    let wide = (2 * keys + values) * dk;
    let (u0, p0, s0) = (floats(count * wide, 31), floats(count * row, 32), floats(copies * values * dk * dk, 33).iter().map(|v| v / 2.0).collect::<Vec<f32>>());
    let a_neg = input(&gpu, &(0..values).map(|j| -0.05 - 0.01 * j as f32).collect::<Vec<f32>>());
    let dt = input(&gpu, &(0..values).map(|j| 0.1 * (j % 5) as f32 - 0.2).collect::<Vec<f32>>());
    let chunks = delta16::chunks(count, copies) as u32;
    let bytes = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let filled = |v: &[f32]| {
        let b = gpu.storage(v.len() as u64 * 4);
        gpu.queue.write_buffer(&b, 0, &bytes(v));
        b
    };
    let delta = |units: bool| {
        let (u, p, state, out) = (filled(&u0), filled(&p0), filled(&s0), gpu.storage((count * values * dk * 4) as u64));
        let between = gpu.storage(chunks as u64 * delta16::room(keys as u32, values as u32) as u64 * 16);
        let (prep, walk, groups) = match units {
            true => {
                let (marker, groups) = delta16::marker(keys, values, copies, 1);
                (gpu.kernel(&delta16::prep(&k::delta_chunk_prep()), &constants), gpu.spirv_kernel(&from_marker(&marker).expect("a kernel").0, uniforms(&marker)), groups)
            }
            false => (gpu.kernel(&k::delta_chunk_prep(), &constants), gpu.kernel(&k::delta_chunk_walk(), &constants), (values * dk / k::DELTA_BLOCK) as u32),
        };
        let binds = match units {
            true => [gpu.bind(&prep, &[&pos, &u, &p, &a_neg, &dt, &between]), gpu.bind(&walk, &[&pos, &u, &between, &state, &out])],
            false => [gpu.bind(&prep, &[&pos, &u, &p, &a_neg, &dt]), gpu.bind(&walk, &[&pos, &u, &p, &state, &out])],
        };
        let steps: [Step; 2] = [(&prep, &binds[0], (values as u32, chunks, 1)), (&walk, &binds[1], (groups, 1, 1))];
        let out = read_back(&gpu, &steps, &out, count * values * dk);
        (out, read_back(&gpu, &[], &state, s0.len()))
    };
    let (want, got) = (delta(false), delta(true));
    near("the delta rule's outputs", apart(&got.0, &exact(want.0)), 3e-3);
    near("the delta rule's state", apart(&got.1, &exact(want.1)), 3e-3);

    // The indexer's scores of 300 positions behind 4,000, a budget of 100 blocks.
    let (from, count, budget) = (4000usize, 300usize, 100usize);
    let (pos, blocks) = (at(from, count), (from + count) / 4);
    let score_row = blocks.next_multiple_of(64);
    let (iq, pooled) = (input(&gpu, &numbers(count * 4 * dk, 1.0, 41)), input(&gpu, &numbers(score_row * dk, 1.0, 42)));
    let (q16, scores) = (gpu.storage((count.next_multiple_of(16) * 4 * dk * 2) as u64), gpu.storage((count * score_row * 4) as u64));
    let long = gpu.kernel(&k::idx_scores_long(), &[("BUDGET", budget as f64), ("ROW", score_row as f64)]);
    let bind = gpu.bind(&long, &[&pos, &iq, &pooled, &scores]);
    let want = read_back(&gpu, &[(&long, &bind, ((score_row / k::LONG_WG) as u32, count.div_ceil(k::LONG_PER) as u32, 1))], &scores, count * score_row);
    let (marker, per) = index16::marker(score_row, budget);
    let (halve, units) = (gpu.kernel(index16::QUERIES, &[]), gpu.spirv_kernel(&from_marker(&marker).expect("a kernel").0, uniforms(&marker)));
    let scores = gpu.storage((count * score_row * 4) as u64);
    let binds = [gpu.bind(&halve, &[&pos, &iq, &q16]), gpu.bind(&units, &[&pos, &q16, &pooled, &scores])];
    let steps: [Step; 2] = [(&halve, &binds[0], (count.div_ceil(16) as u32, 1, 1)), (&units, &binds[1], ((score_row / 16) as u32, count.div_ceil(per) as u32, 1))];
    let got = read_back(&gpu, &steps, &scores, count * score_row);
    // The blocks a position sees: the others' are not read.
    let seen = |v: Vec<u32>| v.into_iter().enumerate().filter(|(i, _)| i % score_row < (from + i / score_row + 1) / 4).map(|(_, v)| v).collect::<Vec<u32>>();
    near("the indexer's scores", apart(&seen(got), &exact(seen(want))), 3e-3);

    // bf16 and f32 weights: 257 rows, no whole number of tiles.
    let (rows, cols, count) = (257usize, 2048usize, 100usize);
    let (pos, xs) = (at(0, count), numbers(count * cols, 1.0, 51));
    let (x, x16, y) = (input(&gpu, &xs), gpu.storage((count.next_multiple_of(16) * cols * 2) as u64), gpu.storage((count * rows * 4) as u64));
    let halve = |row: usize, tiled: bool| gpu.kernel(&rounded::halve(), &[("ROW", (row / 4) as f64), ("TABLES", 0.0), ("TILED", tiled as u32 as f64)]);
    for wide in [false, true] {
        let ws: Vec<f32> = numbers(rows * cols, 0.01, 52).into_iter().map(|v| if wide { v } else { f32::from_bits(v.to_bits() & 0xffff_0000) }).collect();
        let packed: Vec<u8> = if wide { bytes(&ws) } else { ws.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect() };
        let (marker, grid) = rounded::bf16_marker(rows, cols, wide);
        let (kernel, halve) = (gpu.spirv_kernel(&from_marker(&marker).expect("a kernel").0, uniforms(&marker)), halve(cols, true));
        let binds = [gpu.bind(&halve, &[&pos, &x, &x16]), gpu.bind(&kernel, &[&pos, &gpu.weights(&packed), &x16, &y])];
        let steps: [Step; 2] = [(&halve, &binds[0], (1, count as u32, 1)), (&kernel, &binds[1], (count.div_ceil(grid[0] as usize) as u32, grid[1], grid[2]))];
        let got = read_back(&gpu, &steps, &y, count * rows);
        let want: Vec<f64> = (0..count * rows).map(|i| xs[i / rows * cols..][..cols].iter().zip(&ws[i % rows * cols..]).map(|(&x, &w)| x as f64 * w as f64).sum()).collect();
        near(if wide { "a product of f32 weights" } else { "a product of bf16 weights" }, apart(&got, &want), 3e-3);
    }

    // A mixer's output: h = 1/4 of the sum over four streams of sigmoid(g) n.
    let (d, low, kind) = (2048usize, 256usize, Kq::Q6k);
    let mut file = random_blocks(kind, 4 * d * low / 256, 61);
    // Scales of a size that leaves the gates between 0 and 1.
    file.chunks_exact_mut(kind.block_bytes()).for_each(|b| b[208..210].copy_from_slice(&0x0c00u16.to_le_bytes()));
    let mut packed = vec![0u8; crate::kquant_kernels::vram_bytes(kind, 4 * d * low / 256, 256)];
    crate::kquant_kernels::pack(kind, &file, &mut packed);
    let (gs, ns) = (numbers(count * low, 1.0, 62), numbers(count * 4 * d, 1.0, 63));
    let (g, g16, n, n16) = (input(&gpu, &gs), gpu.storage((count * low * 2) as u64), input(&gpu, &ns), gpu.storage((count * 4 * d * 2) as u64));
    let (h, h16) = (gpu.storage((count * d * 4) as u64), gpu.storage((count.next_multiple_of(16) * d * 2) as u64));
    let form = "128x64x4x4/1ah".parse().expect("a form");
    let source = format!("{} {}", rounded::marker(Codes::of(kind), 4 * d, low, 4 * d, 0, form), rounded::MIXED);
    let (kernel, halves) = (gpu.spirv_kernel(&from_marker(&source).expect("a kernel").0, uniforms(&source)), [halve(low, false), halve(4 * d, false)]);
    let binds = [gpu.bind(&halves[0], &[&pos, &g, &g16]), gpu.bind(&halves[1], &[&pos, &n, &n16]), gpu.bind(&kernel, &[&pos, &gpu.weights(&packed), &g16, &h, &n16, &h16])];
    let grid = form.grid(4 * d);
    let steps: [Step; 3] = [(&halves[0], &binds[0], (1, count as u32, 1)), (&halves[1], &binds[1], (1, count as u32, 1)), (&kernel, &binds[2], (count.div_ceil(grid[0] as usize) as u32, grid[1], grid[2]))];
    let got = read_back(&gpu, &steps, &h, count * d);
    let mut weights = vec![0f32; 4 * d * low];
    kind.dequantize(&file, &mut weights);
    let want: Vec<f64> = (0..count * d)
        .map(|i| {
            let (t, i) = (i / d, i % d);
            let of = |s: usize| {
                let sum: f64 = weights[(s * d + i) * low..][..low].iter().zip(&gs[t * low..]).map(|(&w, &x)| w as f64 * x as f64).sum();
                ns[(4 * t + s) * d + i] as f64 / (1.0 + (-sum).exp())
            };
            (0..4).map(of).sum::<f64>() / 4.0
        })
        .collect();
    near("a mixer's output", apart(&got, &want), 3e-3);
    // The same as 16-bit floats, by tiles of 16 positions: numbers 0 and 2, 1 and 3 of each four share a word.
    let halves = read_back(&gpu, &[], &h16, count.next_multiple_of(16) * d / 2);
    let got: Vec<u32> = (0..count * d)
        .map(|i| {
            let (t, i) = (i / d, i % d);
            let word = halves[4 * (16 * (t / 16 * (d / 8) + i / 8) + t % 16) + i % 8 / 4 * 2 + i % 2];
            half((word >> (16 * (i % 4 / 2))) as u16).to_bits()
        })
        .collect();
    near("the same in 16 bits", apart(&got, &want), 3e-3);
    assert!(far.is_empty(), "{far:?}");
}
