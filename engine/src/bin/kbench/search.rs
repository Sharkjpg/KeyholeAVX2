//! The search the engine runs for a card (`kbench search MODEL [HEAD] [ROUNDS] [neighbours|placed]`, keyhole_engine::search),
//! with this card's maker's sets as the defaults and AMD's and NVIDIA's as the known families': every kernel in its
//! default shape, as built and in the known families' shapes, the kernels that make most of the time again with the
//! wider lists where `neighbours` is given; then the shapes proposed, the shapes with other bits, the kernels compiled
//! and the time it took. With `placed` among the arguments the long pieces' products on AMD's matrix units alone
//! (search/placed.rs), every way's time in each line.

use keyhole_engine::gpu::Gpu;
use keyhole_engine::search::{self, Asked, Known};
use std::path::Path;

pub fn search(args: &[String]) {
    let model = Path::new(args.first().expect("the model's file"));
    let head = args.get(1).filter(|a| a.ends_with(".gguf")).map(Path::new);
    let rounds = args.iter().skip(1).find_map(|a| a.parse().ok()).unwrap_or(3);
    let neighbours = args.iter().any(|a| a == "neighbours");
    let gpu = Gpu::new().expect("a GPU");
    if args.iter().any(|a| a == "placed") {
        let runs = keyhole_engine::qwen4::shape::runs(model).unwrap_or_else(|e| panic!("{e}"));
        let plan = search::Plan { rounds, defaults: "", known: vec![], wide: false, only: None, every: true, given: vec![], say: &mut |l| println!("{l}"), done: &mut || (), until: None };
        let found = search::placed::search(&gpu, &runs, plan);
        found.notes.iter().for_each(|l| println!("{l}"));
        println!("not the bits of the way taken without a tune: {}", if found.not_bits.is_empty() { "none".to_string() } else { found.not_bits.join(" ") });
        println!("proposed: {}", if found.proposals.is_empty() { "the defaults".to_string() } else { found.proposals.iter().map(|p| p.entry.as_str()).collect::<Vec<_>>().join(",") });
        return;
    }
    let kinds = search::expert_kinds(model).unwrap_or_else(|e| panic!("{e}"));
    let known = [("AMD", 0x1002), ("NVIDIA", 0x10DE)].map(|(name, vendor)| Known { name: name.into(), texts: search::vendor_texts(vendor, &kinds) }).to_vec();
    let asked = Asked { model, head, defaults: search::vendor_texts(gpu.vendor, &kinds), known, neighbours, rounds, budget: None };
    let mut last = std::time::Instant::now();
    let found = search::search(&gpu, &asked, &mut |done, total| {
        if last.elapsed().as_secs() >= 10 || done == total {
            eprintln!("searched {done} of {total}");
            last = std::time::Instant::now();
        }
    })
    .unwrap_or_else(|e| panic!("{e}"));
    found.lines.iter().for_each(|l| println!("{l}"));
    println!("not the bits of the kernel as built: {}", if found.not_bits.is_empty() { "none".to_string() } else { found.not_bits.join(" ") });
    for part in [search::Part::Step, search::Part::Read, search::Part::Kq] {
        let entries: Vec<String> = found.proposals.iter().filter(|p| p.part == part).map(|p| p.entry.clone()).collect();
        println!("{part:?}: {}", if entries.is_empty() { "the defaults".to_string() } else { entries.join(",") });
    }
    println!("({} kernels compiled, {:.0} s)", found.kernels, found.seconds);
}
