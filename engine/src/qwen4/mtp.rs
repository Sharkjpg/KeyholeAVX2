//! Qwen's drafting head (MTP, results/drafting.md) as a file of its own or as the last layer of the model's: whether one fits a model, for
//! the choice of one (`crate::drafter`).
//!
//! A file with the size of Qwen4-35B-A3B's head as unsloth released it on 2026-12-07 (or of its 4-bit copy) and other
//! bytes is said on a line of the load and by `inspect`: such a file is, by its name and size, the release before,
//! which drafts fewer tokens a pass (`HEADS_OF_DEC_7`).

use super::*;

/// The bytes of a buffer that wgpu binds to a kernel at most, whatever the card's own limit is.
const BOUND: usize = i32::MAX as usize;

/// Whether the head in `head`'s file fits `model`: its architecture, a head layer as its last block, every tensor the
/// head's load reads (open.rs) there in the packing its kernels read (Q4_0 or Q8_0, the norms F32, the indexer BF16) and
/// in the shape that the model's settings give it (`Sizes::head`); and its experts, which the kernels bind whole, within
/// one binding. Gives the head's packing, or why not.
pub fn fits(model: &Gguf, head: &Gguf) -> Result<u32, String> {
    let arch = |g: &Gguf| g.strings.get("general.architecture").cloned().unwrap_or_default();
    if arch(head) != arch(model) {
        return Err(format!("its architecture is {:?}, the model's {:?}", arch(head), arch(model)));
    }
    let blocks = head.ints.iter().find(|(k, _)| k.ends_with(".block_count")).map(|(_, &n)| n as usize).ok_or("it has no block_count")?;
    let l = blocks.checked_sub(1).ok_or("it has no blocks")?;
    let at = |s: &str| format!("blk.{l}.{s}");
    let typ = head.tensors.get(&at("nextn.eh_proj.weight")).map(|t| t.typ).ok_or_else(|| format!("its last block ({l}) is not a head: no nextn.eh_proj"))?;
    if !matches!(typ, gguf::Q4_0 | gguf::Q8_0) {
        return Err(format!("its head is {}, where the head's kernels read Q4_0 or Q8_0", gguf::type_name(typ)));
    }
    let products = ["hc_attn_down_inject.weight", "hc_attn_up.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];
    let wants = products.iter().map(|s| (at(s), typ)).chain(["token_embd.weight", "output.weight"].map(|s| (s.to_string(), typ)));
    let floats = ["nextn.enorm.weight", "nextn.hnorm.weight", "hc_attn_norm.weight", "hc_ffn_norm.weight", "nextn.hc_head_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_norm.weight", "indexer.k_norm.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"].map(|s| (at(s), gguf::F32));
    let halves = ["indexer.q_proj.weight", "indexer.k_proj.weight"].map(|s| (at(s), gguf::BF16));
    for (name, want) in wants.chain(floats).chain(halves) {
        match head.tensors.get(&name) {
            None => return Err(format!("it has no {name}")),
            Some(t) if t.typ != want => return Err(format!("its {name} is {}, where the head's load reads {}", gguf::type_name(t.typ), gguf::type_name(want))),
            Some(_) => {}
        }
    }
    let [block, tables] = super::shape::Sizes::of(model).ok_or("the model's settings do not say what shape a head has")?.head();
    for (name, want) in tables.into_iter().map(|(name, want)| (name.to_string(), want)).chain(block.into_iter().map(|(part, want)| (at(part), want))) {
        if let Some(have) = super::shape::misshapen(head, &name, &want) {
            return Err(format!("its {name} is {have:?}, where the model's shapes make it {want:?}"));
        }
    }
    let experts: usize = ["gate", "up", "down"].map(|part| head.tensors[&at(&format!("ffn_{part}_exps.weight"))].bytes()).iter().sum();
    if experts > BOUND {
        return Err(format!("its experts are {:.2} GB in {}, and a GPU binds {:.2} at most to a kernel", experts as f64 / 1e9, gguf::type_name(typ), BOUND as f64 / 1e9));
    }
    if !head.tokens.is_empty() && !model.tokens.is_empty() && head.tokens.len() != model.tokens.len() {
        return Err(format!("its vocabulary has {} tokens, the model's {}", head.tokens.len(), model.tokens.len()));
    }
    Ok(typ)
}

/// Qwen4-35B-A3B's drafting head as unsloth released it on 2026-12-07 (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, revision
/// 252c8a4), and its 4-bit copy (`make head-q4`): each file's size in bytes and its `fingerprint`. The release before
/// has the same name and size and other bytes, and drafts fewer tokens a pass: on an RX 9070 XT 2.62 for 4.21 on the
/// code reply, 205 tok/s written for 255 (results/drafting.md, "The drafting head of 2026-12-07").
const HEADS_OF_DEC_7: [(u64, u64); 2] = [(2_006_805_984, 0xd0cd_e763_0d05_58e5), (1_069_870_560, 0x0e80_4a13_2012_d1c4)];

/// FNV-1a of the first 64 KiB of every tensor of the GGUF file at `path`, in the order of their offsets: a release's
/// new weights change every tensor's first bytes, so this tells two releases of the same tensors apart without
/// reading the whole file (some 2 MB of a 2 GB head).
fn fingerprint(path: &Path) -> io::Result<u64> {
    let g = gguf::read(path)?;
    let mut tensors: Vec<&gguf::Tensor> = g.tensors.values().collect();
    tensors.sort_by_key(|t| t.offset);
    let (mut file, mut buf, mut hash) = (File::open(path)?, vec![0u8; 1 << 16], 0xcbf2_9ce4_8422_2325u64);
    for t in tensors {
        let n = t.bytes().min(buf.len());
        file.seek(SeekFrom::Start(t.offset))?;
        file.read_exact(&mut buf[..n])?;
        for &b in &buf[..n] {
            hash = (hash ^ b as u64).wrapping_mul(0x100_0000_01b3);
        }
    }
    Ok(hash)
}

/// Whether the file at `file` has the size of one of `releases` (size, `fingerprint`) and not its bytes: by its name
/// and size, another release of the same head.
fn other_release(file: &Path, releases: &[(u64, u64)]) -> bool {
    let Ok(size) = std::fs::metadata(file).map(|m| m.len()) else { return false };
    releases.iter().find(|(s, _)| *s == size).is_some_and(|&(_, print)| fingerprint(file).is_ok_and(|p| p != print))
}

/// What the load and `inspect` say of a head file that is not the release of 2026-12-07 (`HEADS_OF_DEC_7`) but has its size.
pub fn earlier(file: &Path) -> Option<String> {
    other_release(file, &HEADS_OF_DEC_7).then(|| format!("{} has the size of Qwen4-35B-A3B's drafting head but not the bytes of its release of 2026-12-07 (unsloth's revision 252c8a4); the release before it drafts fewer tokens a pass (2.62 for 4.21 on the code reply). The app's Models screen offers the current file", file.display()))
}

impl Qwen4 {
    /// Whether the model writes with a drafting head (`--head`, `--mtp`).
    pub fn has_head(&self) -> bool {
        self.head.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drafter::{choose, resolve};
    use crate::sources::testfile::{dir, write, V};

    fn args(line: &str) -> Vec<String> {
        line.split_whitespace().map(String::from).collect()
    }

    /// A model of width 64, 8 tokens, experts of 32 rows (2 of them), an attention layer 0 whose q is 128 rows, 4 streams
    /// and a low rank of 32; and a head of `typ` that fits it, its last block 1, or with `wrong` one tensor's packing or
    /// shape changed.
    fn model(path: &Path) {
        let settings = ["block_count", "attention.head_count", "attention.head_count_kv", "attention.key_length", "ssm.group_count", "ssm.time_step_rank", "ssm.state_size", "hyper_connection.count", "hyper_connection.low_rank"].map(|name| format!("qwen4exp.{name}"));
        let settings: Vec<(&str, V)> = [("general.architecture", V::Str("qwen4exp"))].into_iter().chain(settings.iter().map(String::as_str).zip([1, 1, 1, 64, 1, 1, 32, 4, 32].map(V::U32))).collect();
        write(path, &settings, &[("token_embd.weight", &[64, 8], gguf::Q8_0, None), ("blk.0.ffn_gate_exps.weight", &[64, 32, 2], gguf::Q8_0, None), ("blk.0.attn_q.weight", &[64, 128], gguf::Q8_0, None)]);
    }

    fn head(path: &Path, typ: u32, wrong: Option<(&str, &[u64], u32)>) {
        let at = |s: &str| format!("blk.1.{s}");
        let mut t: Vec<(String, Vec<u64>, u32)> = vec![("token_embd.weight".into(), vec![64, 8], typ), ("output.weight".into(), vec![64, 8], typ), (at("nextn.eh_proj.weight"), vec![128, 64], typ), (at("ffn_gate_exps.weight"), vec![64, 32, 2], typ), (at("ffn_up_exps.weight"), vec![64, 32, 2], typ), (at("ffn_down_exps.weight"), vec![32, 64, 2], typ), (at("attn_q.weight"), vec![64, 128], typ)];
        let products: [(&str, [u64; 2]); 11] = [("hc_attn_down_inject", [256, 36]), ("hc_attn_up", [32, 256]), ("hc_ffn_down_inject", [256, 36]), ("hc_ffn_up", [32, 256]), ("nextn.hc_head_down", [256, 32]), ("nextn.hc_head_up", [32, 256]), ("attn_k", [64, 64]), ("attn_v", [64, 64]), ("attn_output", [64, 64]), ("ffn_gate_shexp", [64, 32]), ("ffn_up_shexp", [64, 32])];
        t.extend(products.iter().chain(&[("ffn_down_shexp", [32, 64])]).map(|(s, dims)| (at(&format!("{s}.weight")), dims.to_vec(), typ)));
        let norms: [(&str, u64); 10] = [("nextn.enorm", 64), ("nextn.hnorm", 256), ("hc_attn_norm", 256), ("hc_ffn_norm", 256), ("nextn.hc_head_norm", 256), ("attn_q_norm", 64), ("attn_k_norm", 64), ("indexer.q_norm", 128), ("indexer.k_norm", 128), ("ffn_gate_inp_shexp", 64)];
        t.extend(norms.iter().map(|(s, n)| (at(&format!("{s}.weight")), vec![*n], gguf::F32)));
        t.push((at("ffn_gate_inp.weight"), vec![64, 2], gguf::F32));
        t.extend([("indexer.q_proj", 512), ("indexer.k_proj", 128)].map(|(s, rows)| (at(&format!("{s}.weight")), vec![64, rows], gguf::BF16)));
        if let Some((name, dims, typ)) = wrong {
            let entry = t.iter_mut().find(|(n, _, _)| n == name).expect("a head's tensor");
            (entry.1, entry.2) = (dims.to_vec(), typ);
        }
        let tensors: Vec<(&str, &[u64], u32, Option<Vec<u8>>)> = t.iter().map(|(n, d, ty)| (n.as_str(), d.as_slice(), *ty, None)).collect();
        write(path, &[("general.architecture", V::Str("qwen4exp")), ("qwen4exp.block_count", V::U32(2))], &tensors);
    }

    #[test]
    fn a_head_fits_or_says_why_not() {
        let d = dir("heads");
        let m = d.join("model.gguf");
        model(&m);
        let g = gguf::read(&m).unwrap();
        for typ in [gguf::Q4_0, gguf::Q8_0] {
            head(&d.join("h.gguf"), typ, None);
            assert_eq!(fits(&g, &gguf::read(&d.join("h.gguf")).unwrap()), Ok(typ));
        }
        let cases: [((&str, &[u64], u32), &str); 6] = [
            (("blk.1.nextn.eh_proj.weight", &[256, 64], gguf::Q4_K), "its head is Q4_K"),
            (("blk.1.attn_k.weight", &[64, 1], gguf::F16), "its blk.1.attn_k.weight is F16"),
            (("token_embd.weight", &[64, 9], gguf::Q8_0), "its token_embd.weight is [64, 9]"),
            (("blk.1.ffn_gate_exps.weight", &[64, 32, 4], gguf::Q8_0), "blk.1.ffn_gate_exps.weight is [64, 32, 4]"),
            (("output.weight", &[64, 4], gguf::Q8_0), "its output.weight is [64, 4], where the model's shapes make it [64, 8]"),
            (("blk.1.ffn_down_shexp.weight", &[64, 64], gguf::Q8_0), "blk.1.ffn_down_shexp.weight is [64, 64], where the model's shapes make it [32, 64]"),
        ];
        for (wrong, want) in cases {
            head(&d.join("bad.gguf"), gguf::Q8_0, Some(wrong));
            let why = fits(&g, &gguf::read(&d.join("bad.gguf")).unwrap()).unwrap_err();
            assert!(why.contains(want), "{want}: {why}");
        }
        // The model itself, which holds no head.
        assert!(fits(&g, &g).unwrap_err().contains("not a head"));
    }

    /// Qwen3.8-Flash-Next's head has 512 experts of 1,638,400 weights a matrix: in 4 bits they fit one binding, in 8 they
    /// do not, and the load ended on an assertion. By the headers alone.
    #[test]
    fn a_head_whose_experts_outgrow_a_binding_is_refused() {
        let d = dir("large");
        let m = d.join("model.gguf");
        model(&m);
        head(&d.join("h.gguf"), gguf::Q8_0, None);
        let (mut g, mut h) = (gguf::read(&m).unwrap(), gguf::read(&d.join("h.gguf")).unwrap());
        g.tensors.get_mut("blk.0.ffn_gate_exps.weight").unwrap().dims = vec![64, 1 << 16, 256];
        for (part, dims) in [("gate", [64, 1 << 16, 256]), ("up", [64, 1 << 16, 256]), ("down", [1 << 16, 64, 256])] {
            h.tensors.get_mut(&format!("blk.1.ffn_{part}_exps.weight")).unwrap().dims = dims.to_vec();
        }
        for (name, dims) in [("ffn_gate_shexp", [64, 1 << 16]), ("ffn_up_shexp", [64, 1 << 16]), ("ffn_down_shexp", [1 << 16, 64]), ("ffn_gate_inp", [64, 256])] {
            h.tensors.get_mut(&format!("blk.1.{name}.weight")).unwrap().dims = dims.to_vec();
        }
        assert_eq!(fits(&g, &h).unwrap_err(), "its experts are 3.42 GB in Q8_0, and a GPU binds 2.15 at most to a kernel");
        h.tensors.values_mut().filter(|t| t.typ == gguf::Q8_0).for_each(|t| t.typ = gguf::Q4_0);
        assert_eq!(fits(&g, &h), Ok(gguf::Q4_0));
    }

    #[test]
    fn a_head_of_another_release_is_told_apart_by_its_bytes() {
        let d = dir("releases");
        let (a, b) = (d.join("a.gguf"), d.join("b.gguf"));
        head(&a, gguf::Q8_0, None);
        // The same file with one byte of its experts changed: the same size, another release.
        let at = gguf::read(&a).unwrap().tensors["blk.1.ffn_gate_exps.weight"].offset as usize;
        let mut bytes = std::fs::read(&a).unwrap();
        bytes[at] ^= 1;
        std::fs::write(&b, bytes).unwrap();
        let (size, print) = (std::fs::metadata(&a).unwrap().len(), fingerprint(&a).unwrap());
        assert!(!other_release(&a, &[(size, print)]));
        assert!(other_release(&b, &[(size, print)]));
        assert!(!other_release(&b, &[(size + 1, print)]), "another size is another file, not a release of this one");
    }

    #[test]
    fn default_takes_the_first_head_that_fits_and_falls_back_to_none() {
        let root = dir("default");
        let (own, beside) = (root.join("Fine-Tune-GGUF"), root.join("Qwen4-35B-A3B-GGUF"));
        std::fs::create_dir_all(&own).unwrap();
        std::fs::create_dir_all(&beside).unwrap();
        let m = own.join("Fine-Tune-Q8_0.gguf");
        model(&m);
        let g = gguf::read(&m).unwrap();
        // Beside the model, a head of another packing; in the folder beside, the catalog's head.
        head(&own.join("mtp-Other-Q4_K.gguf"), gguf::Q8_0, Some(("blk.1.nextn.eh_proj.weight", &[256, 64], gguf::Q4_K)));
        head(&beside.join("mtp-Qwen4-35B-A3B-Q4_0.gguf"), gguf::Q4_0, None);
        let r = resolve(&args("serve m w --mtp default"), &m, &g).unwrap();
        assert_eq!(r.file, Some((beside.join("mtp-Qwen4-35B-A3B-Q4_0.gguf"), "Q4_0".to_string())));
        assert_eq!(r.refused.len(), 1);
        assert_eq!(choose(&args("serve m w --mtp default"), &m, &g).unwrap(), Some(beside.join("mtp-Qwen4-35B-A3B-Q4_0.gguf")));
        // Custom: a file that does not fit is refused and the model writes without a head; one that fits is taken.
        let bad = own.join("mtp-Other-Q4_K.gguf");
        assert_eq!(choose(&args(&format!("serve m w --mtp {}", bad.display())), &m, &g).unwrap(), None);
        assert_eq!(choose(&args(&format!("serve m w --mtp {}", own.join("no-such.gguf").display())), &m, &g).unwrap(), None);
        // Off: none; --head: its file, whatever it is (the load checks it, as before --mtp).
        assert_eq!(choose(&args("serve m w --no-mtp"), &m, &g).unwrap(), None);
        assert_eq!(choose(&args(&format!("serve m w --head {}", bad.display())), &m, &g).unwrap(), Some(bad.clone()));
        // No head anywhere: default falls back to none.
        std::fs::remove_file(beside.join("mtp-Qwen4-35B-A3B-Q4_0.gguf")).unwrap();
        assert_eq!(choose(&args("serve m w --mtp default"), &m, &g).unwrap(), None);
        // A model whose file holds its head as its last layer: default takes the file itself.
        let with_head = own.join("With-Head.gguf");
        head(&with_head, gguf::Q8_0, None);
        std::fs::remove_file(&bad).unwrap();
        let g2 = gguf::read(&m).unwrap();
        let r = resolve(&args("serve m w --mtp default"), &with_head, &g2).unwrap();
        assert_eq!(r.file.map(|(f, _)| f), Some(with_head));
    }
}
