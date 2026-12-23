//! `engine nemo ...`: NemoChonk-Nano's commands on the CPU path.
//!
//!   engine nemo info MODEL.gguf
//!       The file's settings, whether they are NemoChonk-Nano's, its blocks, and every tensor's packing by kind with
//!       its bytes (a split file's every part read).
//!   engine nemo run MODEL.gguf TOKENS.bin OUT.bin [--batch N] [--picks PICKS.bin] [--kept KEPT.bin]
//!       The logits of every position of TOKENS.bin (u32 token ids) into OUT.bin (f32, a row of the vocabulary a
//!       position), in batches of N positions (default: all at once). Prints a hash of the logits' bits, which must not
//!       depend on N. --picks writes every MoE block's picks of every position (u32, in the order picked), as
//!       `python -I lab/nemochonk.py run ... --picks` writes the reference's; --kept every attention block's kept
//!       positions as a byte a position seen (1 kept), as its `--sparse`.
//!
//!   engine nemo write MODEL.gguf PROMPT.bin COUNT [--drafts N] [--mtp [--mtp-file MTP.gguf]]
//!       As `engine glm write`: greedy writing with drafts copied from the context, or from the MTP block with --mtp
//!       (the file's own, or the converter's --mtp export), the text the same for every N.
//!
//! `engine glm compare` and `engine glm picks` compare two runs' logits and picks.

use super::{Feed, Mixer, Nemo};
use crate::glm4lite::command::hash;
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
            run(Path::new(&args[2]), Path::new(&args[3]), Path::new(&args[4]), batch, flag("--picks").as_deref().map(Path::new), flag("--kept").as_deref().map(Path::new), args)
        }
        Some("write") if args.len() >= 5 => {
            let mut m = Nemo::open(Path::new(&args[2])).map_err(bad)?;
            let (p, ram) = crate::litegpu::from_args(args).map_err(bad)?;
            crate::glm4lite::command::report(&m.use_products(p, ram));
            if args.iter().any(|a| a == "--mtp") {
                m.use_mtp(flag("--mtp-file").as_deref().map(Path::new)).map_err(bad)?;
            }
            crate::glm4lite::command::write_cmd(&mut m, args)
        }
        _ => Err(bad("usage: engine nemo info MODEL | run MODEL TOKENS.bin OUT.bin [--batch N] [--picks P.bin] [--kept K.bin] | write MODEL PROMPT.bin COUNT [--drafts N] [--mtp [--mtp-file MTP.gguf]]".into())),
    }
}

fn info(path: &Path) -> io::Result<()> {
    let g = gguf::read(path)?;
    let c = super::Config::of(&g).map_err(bad)?;
    let letters: String = c
        .blocks
        .iter()
        .map(|(m, f)| format!("{}{}", if *m == Mixer::Gdp { "M" } else { "*" }, match f {
            Feed::None => "",
            Feed::Dense => "-",
            Feed::Moe => "E",
        }))
        .collect();
    println!("{} blocks: {letters}", c.layers);
    println!("{c:?}");
    println!("NemoChonk-Nano's numbers: {}", if c.is_nano() { "yes" } else { "no" });
    if c.nextn == 0 {
        println!("no drafting block in the file (nemochonk.nextn_predict_layers absent): the MTP head is its own file, mtp-...-Q8_0.gguf");
    }
    let mut kinds: std::collections::BTreeMap<(String, String), (usize, u64)> = Default::default();
    for (name, t) in &g.tensors {
        let kind = if name.contains("_exps") {
            "routed experts"
        } else if name.contains("shexp") {
            "shared expert"
        } else if name.contains("indexer") {
            "indexer"
        } else if name.contains("ssm_") || name.contains("attn") {
            "mixers"
        } else if name.starts_with("token_embd") {
            "embedding"
        } else if name.starts_with("output") {
            "output"
        } else if name.contains("nextn") || name.starts_with(&format!("blk.{}.", c.layers)) {
            "drafting block"
        } else if !name.starts_with("blk.") && !name.starts_with("hc_") {
            "not read (vision, ...)"
        } else {
            "other fixed"
        };
        let e = kinds.entry((kind.into(), gguf::type_name(t.typ))).or_default();
        e.0 += 1;
        e.1 += t.bytes() as u64;
    }
    for ((kind, typ), (n, bytes)) in &kinds {
        println!("{kind:>22} {typ:>8}: {n:>5} tensors, {:.3} GB", *bytes as f64 / 1e9);
    }
    Ok(())
}

fn run(model: &Path, tokens: &Path, out: &Path, batch: Option<usize>, picks: Option<&Path>, kept: Option<&Path>, args: &[String]) -> io::Result<()> {
    let mut m = Nemo::open(model).map_err(bad)?;
    let (p, ram) = crate::litegpu::from_args(args).map_err(bad)?;
    crate::glm4lite::command::report(&m.use_products(p, ram));
    m.record = picks.is_some() || kept.is_some();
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
        println!("picks: {} positions x {} MoE blocks; {close} with the last pick and the first left out within 1e-6", m.picks.len(), m.picks.first().map_or(0, Vec::len));
    }
    if let Some(p) = kept {
        let mut b = vec![];
        for (pos, layers) in m.kept.iter().enumerate() {
            for k in layers {
                let mut row = vec![0u8; pos + 1];
                k.iter().for_each(|&j| row[j as usize] = 1);
                b.extend(row);
            }
        }
        std::fs::write(p, b)?;
    }
    println!("the indexer's choices with a tie at the edge (ggml's heap order decides): {}", m.ties);
    println!("{} positions in batches of {n}: hash {:016x}", rows.len(), hash(&rows));
    Ok(())
}
