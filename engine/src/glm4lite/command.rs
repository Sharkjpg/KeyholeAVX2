//! `engine glm ...`: GLM-4.7-Flash's commands on the CPU path.
//!
//!   engine glm info MODEL.gguf
//!       The file's settings, whether they are GLM-4.7-Flash's, every tensor's packing by kind with its bytes, and how
//!       the reference PC's 16 GB of VRAM and 32 GB of RAM would hold it (`plan`).
//!   engine glm run MODEL.gguf TOKENS.bin OUT.bin [--batch N] [--picks PICKS.bin]
//!       The logits of every position of TOKENS.bin (u32 token ids) into OUT.bin (f32, a row of the vocabulary a
//!       position), the prompt in batches of N positions (default: all of it at once). Prints a hash of the logits'
//!       bits, which must not depend on N. --picks writes every layer's picks of every position (u32, the experts'
//!       numbers in the order picked), as `python -I lab/glm4lite.py run ... --picks` writes the reference's.
//!   engine glm write MODEL.gguf PROMPT.bin COUNT [--drafts N]
//!       COUNT tokens written greedily after PROMPT.bin, with up to N drafts a pass copied from the context (default
//!       8; 0 for none): the tokens, the hash of the logits they were picked from (one for every N), the passes.
//!   engine glm compare A.bin B.bin VOCAB
//!       Two runs' logits: the largest difference, the positions whose most likely token differs (each with both
//!       margins, so a tie shows as one), and the mean KL(A || B).
//!   engine glm picks A.bin B.bin LAYERS USED
//!       Two runs' picks: how many are the same, and the first that is not.

use super::{Glm, GLM47_FLASH};
use crate::gguf;
use std::io;
use std::path::Path;

fn bad(what: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what)
}

pub fn command(args: &[String]) -> io::Result<()> {
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    match args.get(1).map(String::as_str) {
        Some("info") if args.len() >= 3 => info(Path::new(&args[2])),
        Some("run") if args.len() >= 5 => {
            let batch = flag("--batch").map(|b| b.parse::<usize>().map_err(|e| bad(format!("--batch {b}: {e}")))).transpose()?;
            run(Path::new(&args[2]), Path::new(&args[3]), Path::new(&args[4]), batch, flag("--picks").as_deref().map(Path::new), args)
        }
        Some("compare") if args.len() >= 5 => compare(Path::new(&args[2]), Path::new(&args[3]), args[4].parse().map_err(|e| bad(format!("VOCAB: {e}")))?).map(|_| ()),
        Some("write") if args.len() >= 5 => {
            let mut m = Glm::open(Path::new(&args[2])).map_err(bad)?;
            let (p, ram) = crate::litegpu::from_args(args).map_err(bad)?;
            report(&m.use_products(p, ram));
            if args.iter().any(|a| a == "--mtp") {
                m.use_mtp().map_err(bad)?;
            }
            write_cmd(&mut m, args)
        }
        Some("picks") if args.len() >= 6 => picks(Path::new(&args[2]), Path::new(&args[3]), args[4].parse().map_err(|e| bad(format!("LAYERS: {e}")))?, args[5].parse().map_err(|e| bad(format!("USED: {e}")))?),
        _ => Err(bad("usage: engine glm info MODEL | run MODEL TOKENS.bin OUT.bin [--batch N] [--picks P.bin] | write MODEL PROMPT.bin COUNT [--drafts N] [--mtp] | compare A.bin B.bin VOCAB | picks A.bin B.bin LAYERS USED".into())),
    }
}

/// `write MODEL PROMPT.bin COUNT [--drafts N]`: COUNT tokens written greedily after the prompt, up to N drafts copied
/// from the context a pass (default 8; 0 writes a token a pass). Prints the tokens, a hash of the logits they were
/// picked from (the same for every N), and the passes, drafts and kept drafts.
pub fn write_cmd<M: crate::copydraft::Drafted>(m: &mut M, args: &[String]) -> io::Result<()> {
    let flag = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let toks: Vec<u32> = std::fs::read(&args[3])?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let count: usize = args[4].parse().map_err(|e| bad(format!("COUNT: {e}")))?;
    let default = if args.iter().any(|a| a == "--mtp") { 3 } else { 8 };
    let most: usize = flag("--drafts").map(|v| v.parse().map_err(|e| bad(format!("--drafts: {e}")))).transpose()?.unwrap_or(default);
    let t0 = std::time::Instant::now();
    let w = crate::copydraft::write(m, &toks, count, most);
    println!("tokens: {:?}", w.tokens);
    println!("{} tokens in {} passes after the prompt's; {} drafts, {} kept; {:.1} s; logits hash {:016x}", w.tokens.len(), w.passes, w.drafted, w.kept, t0.elapsed().as_secs_f64(), hash(&w.logits));
    Ok(())
}

/// FNV-1a over the bits, as the engine's other gates print theirs.
pub fn hash(rows: &[Vec<f32>]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for v in rows.iter().flatten() {
        for b in v.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn info(path: &Path) -> io::Result<()> {
    let g = gguf::read(path)?;
    let c = super::Config::of(&g).map_err(bad)?;
    println!("{c:?}");
    println!("GLM-4.7-Flash's numbers: {}", if c.is_glm47_flash() { "yes" } else { "no" });
    if c.nextn == 0 {
        println!("no drafting head in the file (deepseek2.nextn_predict_layers absent): the context's copies draft alone");
    }
    // Bytes by kind and packing.
    let mut kinds: std::collections::BTreeMap<(String, String), (usize, u64)> = Default::default();
    for (name, t) in &g.tensors {
        let kind = if name.contains("_exps") {
            "routed experts"
        } else if name.contains("shexp") {
            "shared expert"
        } else if name.contains("attn") {
            "attention"
        } else if name.starts_with("token_embd") {
            "embedding"
        } else if name.starts_with("output") {
            "output"
        } else if name.contains("nextn") || name.starts_with(&format!("blk.{}.", c.layers)) {
            "drafting head"
        } else {
            "other fixed"
        };
        let e = kinds.entry((kind.into(), gguf::type_name(t.typ))).or_default();
        e.0 += 1;
        e.1 += t.bytes() as u64;
    }
    for ((kind, typ), (n, bytes)) in &kinds {
        println!("{kind:>15} {typ:>8}: {n:>4} tensors, {:.3} GB", *bytes as f64 / 1e9);
    }
    let p = super::plan::Plan::of(&g, &c, 16.0, 32.0, 32768);
    println!("{p}");
    let _ = GLM47_FLASH;
    Ok(())
}

/// Where the experts went.
pub fn report(p: &crate::litegpu::Placement) {
    let t = &p.tiers;
    if !p.experts.is_empty() {
        eprintln!("experts: {} in VRAM ({:.2} GB), {} in RAM ({:.2} GB), {} on the drive ({:.2} GB)", t.vram.len(), t.vram_bytes as f64 / 1e9, t.ram.len(), t.ram_bytes as f64 / 1e9, t.drive.len(), t.drive_bytes as f64 / 1e9);
    }
}

fn run(model: &Path, tokens: &Path, out: &Path, batch: Option<usize>, picks: Option<&Path>, args: &[String]) -> io::Result<()> {
    let mut m = Glm::open(model).map_err(bad)?;
    let (p, ram) = crate::litegpu::from_args(args).map_err(bad)?;
    report(&m.use_products(p, ram));
    m.record = picks.is_some();
    let bytes = std::fs::read(tokens)?;
    let toks: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    if let Some(&t) = toks.iter().find(|&&t| t as usize >= m.cfg.vocab) {
        return Err(bad(format!("token {t} is past the vocabulary's {}", m.cfg.vocab)));
    }
    let n = batch.unwrap_or(toks.len()).max(1);
    let t0 = std::time::Instant::now();
    let mut rows = Vec::with_capacity(toks.len());
    for piece in toks.chunks(n) {
        rows.extend(m.run(piece));
        eprintln!("{} of {} positions, {:.1} s", rows.len(), toks.len(), t0.elapsed().as_secs_f64());
    }
    let mut b = Vec::with_capacity(rows.len() * m.cfg.vocab * 4);
    rows.iter().flatten().for_each(|v| b.extend(v.to_le_bytes()));
    std::fs::write(out, b)?;
    if let Some(p) = picks {
        let mut b = vec![];
        for pos in &m.picks {
            for layer in pos {
                layer.ids.iter().for_each(|i| b.extend(i.to_le_bytes()));
            }
        }
        std::fs::write(p, b)?;
        let close = m.picks.iter().flatten().filter(|p| p.margin < 1e-6).count();
        println!("picks: {} positions x {} layers; {close} picks with the fourth and fifth within 1e-6 of each other", m.picks.len(), m.picks.first().map_or(0, Vec::len));
    }
    println!("{} positions in batches of {n}: hash {:016x}", rows.len(), hash(&rows));
    Ok(())
}

fn read_f32(path: &Path) -> io::Result<Vec<f32>> {
    Ok(std::fs::read(path)?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
}

/// Prints the comparison; true if every position's most likely token is the same.
pub fn compare(a: &Path, b: &Path, vocab: usize) -> io::Result<bool> {
    let (a, b) = (read_f32(a)?, read_f32(b)?);
    let n = (a.len() / vocab).min(b.len() / vocab);
    let (mut worst, mut kl_sum, mut kl_max, mut same) = (0f64, 0f64, 0f64, 0);
    let mut differ = vec![];
    for i in 0..n {
        let (ra, rb) = (&a[i * vocab..(i + 1) * vocab], &b[i * vocab..(i + 1) * vocab]);
        let lse = |r: &[f32]| {
            let m = r.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
            m + r.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln()
        };
        let (la, lb) = (lse(ra), lse(rb));
        let kl: f64 = ra.iter().zip(rb).map(|(&x, &y)| {
            let (pa, qa) = (x as f64 - la, y as f64 - lb);
            pa.exp() * (pa - qa)
        }).sum();
        kl_sum += kl;
        kl_max = kl_max.max(kl);
        ra.iter().zip(rb).for_each(|(x, y)| worst = worst.max((x - y).abs() as f64));
        let top = |r: &[f32]| {
            let mut idx: Vec<usize> = (0..r.len()).collect();
            idx.sort_by(|&p, &q| r[q].total_cmp(&r[p]).then(p.cmp(&q)));
            (idx[0], r[idx[0]] - r[idx[1]])
        };
        let ((ta, ma), (tb, mb)) = (top(ra), top(rb));
        if ta == tb {
            same += 1;
        } else {
            differ.push(format!("  position {i}: A {ta} (margin {ma:.3e}), B {tb} (margin {mb:.3e})"));
        }
    }
    println!("{n} positions; largest |difference| {worst:.3e}; mean KL(A||B) {:.3e}, largest {kl_max:.3e}; the same most likely token at {same} of {n}", kl_sum / n.max(1) as f64);
    differ.iter().for_each(|d| println!("{d}"));
    Ok(same == n)
}

fn picks(a: &Path, b: &Path, layers: usize, used: usize) -> io::Result<()> {
    let read = |p: &Path| -> io::Result<Vec<u32>> { Ok(std::fs::read(p)?.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()) };
    let (a, b) = (read(a)?, read(b)?);
    let n = a.len().min(b.len()) / used;
    let mut same = 0;
    let mut first = None;
    for i in 0..n {
        let (mut x, mut y) = (a[i * used..(i + 1) * used].to_vec(), b[i * used..(i + 1) * used].to_vec());
        x.sort();
        y.sort();
        if x == y {
            same += 1;
        } else if first.is_none() {
            first = Some(i);
        }
    }
    println!("{same} of {n} layer picks the same ({} positions of {layers} layers)", n / layers.max(1));
    if let Some(i) = first {
        println!("  the first that differs: position {}, layer {}", i / layers, i % layers);
    }
    Ok(())
}
