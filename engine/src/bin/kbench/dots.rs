//! kbench dots [ROUNDS] [counts=1,8,12] [deep=1,2] [same]: what a product of integers costs beside `slabs::few`, on 19,968 x 6,656 in the words of IQ3_XXS, any
//! numbers in them: for each four weights an index of 12 bits into a table of signed bytes, two products of four bytes a position, a float only for
//! each 32 weights.

use keyhole_engine::gpu::Gpu;
use keyhole_engine::nemo_kernels::{Access, POS, Pos};
use keyhole_engine::precise;
use keyhole_engine::search::bench::{self, Rng, median};
use wgpu::{BindGroup, BufferUsages};

/// `deep` slabs a thread, the four groups of a half-block apart (`pieces`) or not.
fn text(positions: usize, halves: usize, deep: usize, pieces: bool) -> String {
    let each = |line: &dyn Fn(usize) -> String| (0..positions).map(line).collect::<String>();
    let slabs = |line: &dyn Fn(usize) -> String| (0..deep).map(line).collect::<String>();
    let both = |line: &dyn Fn(usize, usize) -> String| each(&|p| slabs(&|s| line(p, s)));
    let c = |i: usize, s: usize| format!("c{}_{s}.{}", i / 4, ["x", "y", "z", "w"][i % 4]);
    let team: usize = std::env::var("DOTS_TEAM").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let mut b = [POS, precise::SDOT4].concat();
    b += &format!("
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
struct Inputs {{ a0: vec4<u32>, a1: vec4<u32>, a2: vec4<u32>, a3: vec4<u32> }}
@group(0) @binding(2) var<storage, read> x: array<Inputs>;     // [position][32 columns](low, high, low, high) of 8 columns each
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@group(0) @binding(4) var<storage, read> asked: array<u32>;
var<workgroup> grid: array<u32, 4096>;

@compute @workgroup_size({})
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) thread: u32) {{
    #FILL#
    workgroupBarrier();
    let lane = thread % 64u;
    let slab = (group.x * {team}u + thread / 64u) * {deep}u;
", 64 * team);
    b += &both(&|p, s| format!("    var t{p}_{s} = 0.0;\n"));
    b += &format!("    for (var quarter_ = 0u; quarter_ < 4u; quarter_++) {{\n    let begins = group.z * {halves}u + (quarter_ * {halves}u + 3u) / 4u;\n    let ends = group.z * {halves}u + ((quarter_ + 1u) * {halves}u + 3u) / 4u;\n");
    b += &both(&|p, s| format!("    var s{p}_{s} = 0.0;\n"));
    // A half-block: 13 words a row: eight indices of 12 bits in each three words, the scales in the last.
    let on = |name: &str| std::env::var_os(name).is_some_and(|v| v == "1");
    let load = |to: &str, h: &str| {
        slabs(&|s| {
            let at = format!("(slab + {s}u) * {}u + ({h}) * 208u", halves * 832);
            (0..3).map(|k| format!("    {to}{k}_{s} = w[{at} + {}u + lane];\n", 64 * k)).collect::<String>() + &format!("    {to}3_{s} = w[{at} + 192u + lane / 4u][lane & 3u];\n")
        })
    };
    if on("DOTS_AHEAD") {
        // The next half-block's words are asked for before this one's are used.
        let first = slabs(&|s| (0..3).map(|k| format!("    var n{k}_{s} = vec4<u32>();\n")).collect::<String>() + &format!("    var n3_{s} = 0u;\n"));
        let at = b.find("    for (var quarter_").expect("the quarters");
        b.insert_str(at, &(first + &load("n", &format!("group.z * {halves}u"))));
        b += "    for (var h = begins; h < ends; h++) {\n";
        b += &slabs(&|s| (0..4).map(|k| format!("    let c{k}_{s} = n{k}_{s};\n")).collect::<String>());
        b += &format!("    if (h + 1u < (group.z + 1u) * {halves}u) {{\n{}    }}\n", load("n", "h + 1u"));
    } else {
        b += "    for (var h = begins; h < ends; h++) {\n";
        b += &load("let c", "h");
    }
    b += &(0..positions.div_ceil(16)).map(|i| format!("    let here{i} = ((h ^ (pp.count >> 20u)) + {}u) << 7u;\n", i * 4 * halves)).collect::<String>();
    // A number of each line of the inputs that this half-block takes: they come all at once, while the weights do. Nought, which the driver does not know.
    let touch: Vec<String> = (0..positions).flat_map(|p| (0..4).map(move |g| format!("x[here{} | {}u].a0.x", p / 16, 16 * g + p % 16))).collect();
    let times: usize = std::env::var("DOTS_TOUCH").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let asked = |i: usize| format!("    let nought = i32(({}) & (pp.count >> 20u));\n", touch.iter().enumerate().filter(|(j, _)| j % 4 / (4 / times) == i).map(|t| t.1.as_str()).collect::<Vec<_>>().join(" | "));
    b += &match times {
        0 => "    let nought = 0;\n".to_string(),
        1 => asked(0),
        _ => String::new(),
    };
    b += &slabs(&|s| format!("    let d_{s} = c3_{s};\n    let f_{s} = unpack2x16float(d_{s} & 0xffffu).x;\n"));
    b += &both(&|p, s| format!("    var b{p}_{s} = 0.0;\n"));
    if times == 2 {
        b += "    var nought = 0;\n";
    }
    for g in 0..4 {
        b += &if pieces { format!("    if (pp.count < {}u) {{\n", 1_000_000 + g) } else { "    {\n".to_string() };
        if times == 4 || times == 2 && g % 2 == 0 {
            b += &asked(g / (4 / times));
            if times == 2 {
                b = b.replace("let nought = i32((", "nought = i32((");
            }
        }
        b += &slabs(&|s| {
            let field = |q: usize| {
                let (i, off) = (3 * g + 12 * q / 32, 12 * q % 32);
                if off + 12 <= 32 { format!("extractBits({}, {off}u, 12u)", c(i, s)) } else { format!("(({} >> {off}u | {} << {}u) & 4095u)", c(i, s), c(i + 1, s), 32 - off) }
            };
            (0..8).map(|q| format!("    let v{q}_{s} = grid[{}];\n", field(q))).collect::<String>() + &format!("    let f{g}_{s} = f_{s} * f32(1u + 2u * extractBits(d_{s}, {}u, 4u));\n", 16 + 4 * g)
        });
        for p in 0..positions {
            b += "    {\n";
            b += &format!("    let xx = x[here{} | {}u];\n", p / 16, 16 * g + p % 16);
            if on("DOTS_CHAIN") {
                // One sum a slab: the high bytes' products, eight bits up, the low bytes'.
                b += &slabs(&|s| format!("    var l_{s} = nought;\n"));
                for half in [1, 0] {
                    for q in 0..8 {
                        let byte = [["x", "y"], ["z", "w"]][q % 2][half];
                        b += &slabs(&|s| format!("    l_{s} = sdot4_(v{q}_{s}, xx.a{}.{byte}, l_{s});\n", q / 2));
                    }
                    if half == 1 {
                        b += &slabs(&|s| format!("    l_{s} = l_{s} << 8u;\n"));
                    }
                }
                b += &slabs(&|s| format!("    b{p}_{s} = fma(f32(l_{s}), f{g}_{s}, b{p}_{s});\n"));
                b += "    }\n";
                continue;
            }
            b += &slabs(&|s| format!("    var l_{s} = nought;\n    var m_{s} = nought;\n"));
            for q in 0..8 {
                let (lo, hi) = if q % 2 == 0 { ("x", "y") } else { ("z", "w") };
                b += &slabs(&|s| format!("    l_{s} = sdot4_(v{q}_{s}, xx.a{}.{lo}, l_{s});\n    m_{s} = sdot4_(v{q}_{s}, xx.a{}.{hi}, m_{s});\n", q / 2, q / 2));
            }
            b += &slabs(&|s| format!("    b{p}_{s} = fma(f32(l_{s} + (m_{s} << 8u)), f{g}_{s}, b{p}_{s});\n"));
            b += "    }\n";
        }
        b += "    }\n";
    }
    b += &(0..positions.div_ceil(16)).map(|i| format!("    let kk{i} = x[here{i} | 64u];\n")).collect::<String>();
    b += &both(&|p, s| format!("    s{p}_{s} = fma(b{p}_{s}, bitcast<f32>(kk{}.a{}.{}), s{p}_{s});\n", p / 16, p % 16 / 4, ["x", "y", "z", "w"][p % 4]));
    b += "    }\n";
    b += &both(&|p, s| format!("    t{p}_{s} = t{p}_{s} + s{p}_{s};\n"));
    b += "    }\n";
    b += &both(&|p, s| format!("    y[({p}u * 4u + group.z) * 19968u + (slab + {s}u) * 64u + lane] = t{p}_{s};\n"));
    // The table's filling: from memory; one entry a thread from memory and its sixteen signs reckoned; none, to see what it takes.
    let fill = match std::env::var("DOTS_FILL").as_deref() {
        Ok("none") => "grid[thread] = asked[thread];".to_string(),
        Err(_) | Ok("signs") => (0..if team > 4 { 1 } else { 16u32 }).fold("let g = asked[thread & 255u];\n".to_string(), |b, s| {
            let ones: u32 = (0..4).map(|k| (s >> k & 1) << (8 * k)).sum();
            if team > 4 {
                // Each thread some of the sixteen signs of its entry.
                let each = 16 / (team / 4);
                return b + &(0..each).map(|e| format!("    {{ let s = (thread >> 8u) * {each}u + {e}u; let ones = (s & 1u) | (s & 2u) << 7u | (s & 4u) << 14u | (s & 8u) << 21u; grid[(thread & 255u) + 256u * s] = (g ^ (ones * 255u)) + ones; }}\n")).collect::<String>();
            }
            b + &format!("    grid[thread + {}u] = (g ^ {}u) + {ones}u;\n", 256 * s, ones * 255)
        }),
        _ => "for (var e = thread; e < 4096u; e += 256u) { grid[e] = asked[e]; }".to_string(),
    };
    b.replace("#FILL#", &fill) + "}\n"
}

/// What one operation costs with everything in registers: `chains` sums a thread, each step after the one before.
fn rate_text(op: &str, chains: usize) -> String {
    let mut b = [POS, precise::SDOT4].concat();
    b += "
@group(0) @binding(1) var<storage, read> w: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> x: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let v = w[id.x & 1023u];
    let s0 = x[0];
    let s1 = x[1];
    let v_ = bitcast<vec4<f32>>(v);
    let t0 = bitcast<vec4<f32>>(s0);
    let t1 = bitcast<vec4<f32>>(s1);
";
    let c = ["x", "y", "z", "w"];
    b += &(0..chains).map(|i| if op == "fma" { format!("    var a{i} = 0.0;\n") } else { format!("    var a{i} = 0;\n") }).collect::<String>();
    b += "    for (var i = 0u; i < pp.pos; i++) {\n";
    for k in 0..(128 / chains) {
        for i in 0..chains {
            let (a, s, n) = (c[(k + i) % 4], c[(k + i / 4) % 4], (k / 4 + i) % 2);
            b += &if op == "fma" { format!("        a{i} = fma(v_.{a}, t{n}.{s}, a{i});\n") } else { format!("        a{i} = sdot4_(v.{a}, s{n}.{s}, a{i});\n") };
        }
    }
    b += "    }\n";
    let sum = (0..chains).map(|i| format!("f32(a{i})")).collect::<Vec<_>>().join(" + ");
    b + &format!("    y[id.x] = {sum};\n}}\n")
}

fn rates(gpu: &Gpu, rounds: usize) {
    let mut random = Rng::new(5);
    let some: Vec<u8> = (0..1 << 16).map(|_| random.next() as u8 & 0x3f).collect();
    let (w, x, y) = (gpu.weights(&some), gpu.weights(&some[..4096]), gpu.storage(4 << 20));
    let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    let turns = 1000u32;
    gpu.queue.write_buffer(&pos, 0, &Pos { count: 1, pos: turns, ..Default::default() }.bytes());
    for op in ["fma", "dot4"] {
        for chains in [2, 4, 8, 16] {
            let pipe = precise::kernel(gpu, &rate_text(op, chains), &[], &[Access::Uniform, Access::Read, Access::Read, Access::Write]);
            let all = [pos.as_entire_binding(), w.as_entire_binding(), x.as_entire_binding(), y.as_entire_binding()];
            let entries: Vec<_> = all.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
            let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries });
            let groups = 160 * 16u32;
            let times = crate::tiles::races(gpu, rounds, 1, |_, _| {}, |enc, _| bench::pass(enc, &[(&pipe, &bind, (groups, 1, 1))]));
            let us = median(&times[0]);
            println!("  {op:<5} {chains:>2} chains {:>8.1} us {:>6.2} T operations a second", us * 1e6, groups as f64 * 64.0 * 128.0 * turns as f64 / us / 1e12);
        }
    }
}

pub fn dots(args: &[String]) {
    let rounds = args.iter().find_map(|a| a.parse::<usize>().ok()).unwrap_or(3);
    let counts: Vec<usize> = args.iter().find_map(|a| a.strip_prefix("counts=")).unwrap_or("1,4,8,12,16").split(',').map(|v| v.parse().unwrap()).collect();
    let same = args.iter().any(|a| a == "same");
    let deeps: Vec<usize> = args.iter().find_map(|a| a.strip_prefix("deep=")).unwrap_or("1,2").split(',').map(|v| v.parse().unwrap()).collect();
    if let Some(file) = args.iter().find_map(|a| a.strip_prefix("text=")) {
        return std::fs::write(file, text(counts[0], 13, deeps[0], true)).expect("the file");
    }
    let gpu = Gpu::new().expect("a GPU");
    if args.iter().any(|a| a == "rate") {
        return rates(&gpu, rounds);
    }
    let teller = crate::isa::Teller::new();
    let halves: usize = args.iter().find_map(|a| a.strip_prefix("halves=")).map_or(13, |v| v.parse().unwrap());
    let bytes = 312usize * 4 * halves * 208 * 16;
    let copies = if same { 1 } else { ((1usize << 30) / bytes).max(2) };
    let mut random = Rng::new(5);
    let some: Vec<u8> = (0..bytes).map(|_| random.next() as u8).collect();
    let w = gpu.storage((copies * bytes) as u64);
    (0..copies).for_each(|c| gpu.load(&w, (c * bytes) as u64, &some));
    let table = gpu.weights(&some[..4 * 4096]);
    println!("integers, 19968 x 6656 in the words of IQ3_XXS: {bytes} bytes, at 540 GB/s {:.1} us", bytes as f64 / 540e3);
    let ways: Vec<(usize, usize, bool)> = counts.iter().flat_map(|&count| deeps.iter().flat_map(move |&deep| [false, true].map(|pieces| (count, deep, pieces)))).collect();
    for (count, deep, pieces) in ways {
        let text = text(count, halves, deep, pieces);
        let access = [Access::Uniform, Access::Read, Access::Read, Access::Write, Access::Read];
        let pipe = precise::kernel(&gpu, &text, &[], &access);
        let x = gpu.weights(&some[..64 * 128 * 4 * halves * count.div_ceil(16)]);
        let y = gpu.storage((4 * 19_968 * 4 * count) as u64);
        let pos = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        gpu.queue.write_buffer(&pos, 0, &Pos { count: count as u32, ..Default::default() }.bytes());
        let binds: Vec<BindGroup> = (0..copies)
            .map(|c| {
                let part = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &w, offset: (c * bytes) as u64, size: std::num::NonZeroU64::new(bytes as u64) });
                let all = [pos.as_entire_binding(), part, x.as_entire_binding(), y.as_entire_binding(), table.as_entire_binding()];
                let entries: Vec<_> = all.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipe.get_bind_group_layout(0), entries: &entries })
            })
            .collect();
        let turns = if same { 8 } else { copies / 2 };
        let run = |enc: &mut wgpu::CommandEncoder, first: usize| bench::pass(enc, &(0..turns).map(|i| (&pipe, &binds[(first + i) % copies], (312usize.div_ceil(deep * std::env::var("DOTS_TEAM").ok().and_then(|v| v.parse().ok()).unwrap_or(4)) as u32, 1, 4))).collect::<Vec<_>>());
        let times = crate::tiles::races(&gpu, rounds, 1, |enc, _| run(enc, copies / 2), |enc, _| run(enc, 0));
        let us = median(&times[0]) / turns as f64;
        let told = teller.as_ref().and_then(|t| t.told(&text, &[]).ok()).and_then(|(_, _, said)| said.iter().find(|s| s.0 == "numUsedVgprs").map(|s| s.1.clone()));
        println!("  {count:>4} positions, {deep} deep{} {:>9.1} us {:>6.2} T products a second   {} registers", if pieces { " in pieces" } else { "          " }, us * 1e6, (19_968usize * 512 * halves * count) as f64 / us / 1e12, told.unwrap_or_default());
    }
}
