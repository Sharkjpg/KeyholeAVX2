//! A small model of GLM-4.7-Flash's shape (its heads' sizes, MLA's latent of 512, one dense layer, a router of
//! sigmoids with a bias, a shared expert), random, written as a GGUF of llama.cpp's deepseek2 architecture; and the
//! checks that the CPU path holds to its own rules.

use super::mat::{dot16_on, fold, Mat};
use super::*;
use crate::simd::{simd, Simd};

/// A random number generator of the tests' own (xorshift), so a seed gives the same model on every PC.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1)
    }
    pub fn u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// About normal, mean 0 and spread 1 (a sum of 4 uniforms, scaled).
    pub fn normal(&mut self) -> f32 {
        let s: f64 = (0..4).map(|_| (self.u64() >> 11) as f64 / (1u64 << 53) as f64).sum();
        ((s - 2.0) * (3.0f64).sqrt()) as f32
    }
}

/// A setting of the test file.
pub enum Val {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(&'static str),
    U32s(Vec<u32>),
}

/// Writes a GGUF (version 3, data aligned to 32): settings, then tensors (name, dims innermost first, type, bytes).
pub fn write_gguf(path: &Path, settings: &[(String, Val)], tensors: &[(String, Vec<u64>, u32, Vec<u8>)]) {
    let text = |t: &str| [(t.len() as u64).to_le_bytes().as_slice(), t.as_bytes()].concat();
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend((settings.len() as u64).to_le_bytes());
    for (key, v) in settings {
        b.extend(text(key));
        match v {
            Val::U32(n) => [4u32.to_le_bytes().as_slice(), &n.to_le_bytes()].iter().for_each(|p| b.extend(*p)),
            Val::F32(f) => [6u32.to_le_bytes().as_slice(), &f.to_le_bytes()].iter().for_each(|p| b.extend(*p)),
            Val::Bool(v) => [7u32.to_le_bytes().as_slice(), &[*v as u8]].iter().for_each(|p| b.extend(*p)),
            Val::Str(s) => {
                b.extend(8u32.to_le_bytes());
                b.extend(text(s));
            }
            Val::U32s(v) => {
                b.extend(9u32.to_le_bytes());
                b.extend(4u32.to_le_bytes());
                b.extend((v.len() as u64).to_le_bytes());
                v.iter().for_each(|n| b.extend(n.to_le_bytes()));
            }
        }
    }
    let mut offset = 0u64;
    for (name, dims, typ, data) in tensors {
        b.extend(text(name));
        b.extend((dims.len() as u32).to_le_bytes());
        dims.iter().for_each(|d| b.extend(d.to_le_bytes()));
        b.extend(typ.to_le_bytes());
        b.extend(offset.to_le_bytes());
        offset += (data.len() as u64).div_ceil(32) * 32;
    }
    b.resize(b.len().div_ceil(32) * 32, 0);
    for (_, _, _, data) in tensors {
        let start = b.len();
        b.extend(data);
        b.resize(start + data.len().div_ceil(32) * 32, 0);
    }
    std::fs::write(path, b).unwrap();
}

fn f16_bits(v: f32) -> [u8; 2] {
    // Round to nearest even through f64's bits; the tests' values are normal and small, so the simple path does.
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let man = bits & 0x7fffff;
    assert!((1..31).contains(&exp), "{v} is not a normal f16");
    let mut h = sign | ((exp as u16) << 10) | (man >> 13) as u16;
    let rest = man & 0x1fff;
    if rest > 0x1000 || (rest == 0x1000 && h & 1 == 1) {
        h += 1;
    }
    h.to_le_bytes()
}

/// `count` weights of about `spread`, packed as `typ` (F32, Q8_0, or Q4_K with random scales and codes).
pub fn pack(r: &mut Rng, typ: u32, count: usize, spread: f32) -> Vec<u8> {
    match typ {
        gguf::F32 => (0..count).flat_map(|_| (r.normal() * spread).to_le_bytes()).collect(),
        gguf::Q8_0 => (0..count / 32)
            .flat_map(|_| {
                let mut blk = f16_bits(spread / 64.0).to_vec();
                blk.extend((0..32).map(|_| ((r.normal() * 40.0).clamp(-127.0, 127.0) as i8) as u8));
                blk
            })
            .collect(),
        gguf::Q4_K => (0..count / 256)
            .flat_map(|_| {
                let mut blk = f16_bits(spread / 32.0).to_vec();
                blk.extend(f16_bits(spread / 4.0));
                blk.extend((0..12).map(|_| (r.u64() & 0x3f) as u8 | 0x01));
                blk.extend((0..128).map(|_| r.u64() as u8));
                blk
            })
            .collect(),
        t => panic!("the tests pack no {}", gguf::type_name(t)),
    }
}

/// The small model's sizes: GLM-4.7-Flash's per-head ones, small elsewhere.
pub struct Tiny {
    pub layers: usize,
    pub width: usize,
    pub heads: usize,
    pub experts: usize,
    pub used: usize,
    pub vocab: usize,
    pub nextn: usize,
    /// The packing of the large matrices (the norms, the router and its bias stay F32, as llama.cpp keeps them).
    pub typ: u32,
}

impl Default for Tiny {
    fn default() -> Tiny {
        Tiny { layers: 3, width: 256, heads: 2, experts: 8, used: 4, vocab: 512, nextn: 0, typ: gguf::F32 }
    }
}

/// Writes the small model to a file of the tests' own and gives its path.
pub fn tiny_model(name: &str, t: &Tiny, seed: u64) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("keyhole-glm-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.gguf"));
    let (kv, nope, rope, v, qr, ff, fe) = (512usize, 192usize, 64usize, 256usize, 256usize, 512usize, 256usize);
    let w = t.width;
    let mut r = Rng::new(seed);
    let s = |k: &str, v: Val| (format!("deepseek2.{k}"), v);
    let settings = vec![
        ("general.architecture".to_string(), Val::Str("deepseek2")),
        s("block_count", Val::U32((t.layers + t.nextn) as u32)),
        s("embedding_length", Val::U32(w as u32)),
        s("feed_forward_length", Val::U32(ff as u32)),
        s("attention.head_count", Val::U32(t.heads as u32)),
        s("attention.head_count_kv", Val::U32(1)),
        s("rope.freq_base", Val::F32(1_000_000.0)),
        s("attention.layer_norm_rms_epsilon", Val::F32(1e-5)),
        s("expert_used_count", Val::U32(t.used as u32)),
        s("leading_dense_block_count", Val::U32(1)),
        s("attention.q_lora_rank", Val::U32(qr as u32)),
        s("attention.kv_lora_rank", Val::U32(kv as u32)),
        s("attention.key_length", Val::U32((kv + rope) as u32)),
        s("attention.value_length", Val::U32(kv as u32)),
        s("attention.key_length_mla", Val::U32((nope + rope) as u32)),
        s("attention.value_length_mla", Val::U32(v as u32)),
        s("expert_feed_forward_length", Val::U32(fe as u32)),
        s("expert_count", Val::U32(t.experts as u32)),
        s("expert_shared_count", Val::U32(1)),
        s("expert_weights_scale", Val::F32(1.8)),
        s("expert_weights_norm", Val::Bool(true)),
        s("expert_gating_func", Val::U32(2)),
        s("rope.dimension_count", Val::U32(rope as u32)),
        s("nextn_predict_layers", Val::U32(t.nextn as u32)),
    ];
    let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = vec![];
    let mut mat = |r: &mut Rng, name: String, dims: Vec<u64>, typ: u32, spread: Option<f32>| {
        let n: u64 = dims.iter().product();
        let data = match spread {
            Some(sp) => pack(r, typ, n as usize, sp),
            // A norm's weights: about 1.
            None => (0..n).flat_map(|_| (1.0 + 0.1 * r.normal()).to_le_bytes()).collect(),
        };
        tensors.push((name, dims, typ, data));
    };
    let u = |x: usize| x as u64;
    let big = t.typ;
    let fan = |n: usize| 1.0 / (n as f32).sqrt();
    mat(&mut r, "token_embd.weight".into(), vec![u(w), u(t.vocab)], big, Some(1.0));
    mat(&mut r, "output_norm.weight".into(), vec![u(w)], gguf::F32, None);
    mat(&mut r, "output.weight".into(), vec![u(w), u(t.vocab)], big, Some(fan(w)));
    for il in 0..t.layers + t.nextn {
        let p = |s: &str| format!("blk.{il}.{s}");
        mat(&mut r, p("attn_norm.weight"), vec![u(w)], gguf::F32, None);
        mat(&mut r, p("attn_q_a_norm.weight"), vec![u(qr)], gguf::F32, None);
        mat(&mut r, p("attn_kv_a_norm.weight"), vec![u(kv)], gguf::F32, None);
        mat(&mut r, p("attn_q_a.weight"), vec![u(w), u(qr)], big, Some(fan(w)));
        mat(&mut r, p("attn_q_b.weight"), vec![u(qr), u(t.heads * (nope + rope))], big, Some(fan(qr)));
        mat(&mut r, p("attn_kv_a_mqa.weight"), vec![u(w), u(kv + rope)], big, Some(fan(w)));
        // The heads' small matrices: rows of 192 are no K-quant's, so these stay Q8_0 or F32 as llama-quantize keeps them.
        let small = if big == gguf::Q4_K { gguf::Q8_0 } else { big };
        mat(&mut r, p("attn_k_b.weight"), vec![u(nope), u(kv), u(t.heads)], small, Some(fan(nope)));
        mat(&mut r, p("attn_v_b.weight"), vec![u(kv), u(v), u(t.heads)], big, Some(fan(kv)));
        mat(&mut r, p("attn_output.weight"), vec![u(t.heads * v), u(w)], big, Some(fan(t.heads * v)));
        mat(&mut r, p("ffn_norm.weight"), vec![u(w)], gguf::F32, None);
        if il == 0 {
            mat(&mut r, p("ffn_gate.weight"), vec![u(w), u(ff)], big, Some(fan(w)));
            mat(&mut r, p("ffn_up.weight"), vec![u(w), u(ff)], big, Some(fan(w)));
            mat(&mut r, p("ffn_down.weight"), vec![u(ff), u(w)], big, Some(fan(ff)));
        } else {
            mat(&mut r, p("ffn_gate_inp.weight"), vec![u(w), u(t.experts)], gguf::F32, Some(2.0 * fan(w)));
            mat(&mut r, p("exp_probs_b.bias"), vec![u(t.experts)], gguf::F32, Some(0.05));
            mat(&mut r, p("ffn_gate_exps.weight"), vec![u(w), u(fe), u(t.experts)], big, Some(fan(w)));
            mat(&mut r, p("ffn_up_exps.weight"), vec![u(w), u(fe), u(t.experts)], big, Some(fan(w)));
            mat(&mut r, p("ffn_down_exps.weight"), vec![u(fe), u(w), u(t.experts)], big, Some(fan(fe)));
            mat(&mut r, p("ffn_gate_shexp.weight"), vec![u(w), u(fe)], big, Some(fan(w)));
            mat(&mut r, p("ffn_up_shexp.weight"), vec![u(w), u(fe)], big, Some(fan(w)));
            mat(&mut r, p("ffn_down_shexp.weight"), vec![u(fe), u(w)], big, Some(fan(fe)));
        }
        if il >= t.layers {
            mat(&mut r, p("nextn.eh_proj.weight"), vec![u(2 * w), u(w)], big, Some(fan(2 * w)));
            mat(&mut r, p("nextn.enorm.weight"), vec![u(w)], gguf::F32, None);
            mat(&mut r, p("nextn.hnorm.weight"), vec![u(w)], gguf::F32, None);
            mat(&mut r, p("nextn.shared_head_norm.weight"), vec![u(w)], gguf::F32, None);
        }
    }
    write_gguf(&path, &settings, &tensors);
    path
}

fn tokens(n: usize, vocab: usize, seed: u64) -> Vec<u32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| (r.u64() % vocab as u64) as u32).collect()
}

fn bits(rows: &[Vec<f32>]) -> Vec<Vec<u32>> {
    rows.iter().map(|r| r.iter().map(|v| v.to_bits()).collect()).collect()
}

#[test]
fn the_three_paths_add_in_one_order() {
    let mut r = Rng::new(7);
    let have = simd();
    for n in [16, 192, 576, 2048, 5120] {
        let w: Vec<f32> = (0..n).map(|_| r.normal() * 1e3).collect();
        let mut x: Vec<f32> = (0..n).map(|_| r.normal() * 1e-3).collect();
        x[3] = 0.0;
        x[n - 1] = -0.0;
        let plain = dot16_on(Simd::Scalar, &w, &x);
        for path in [Simd::Avx2, Simd::Avx512].into_iter().filter(|&p| p <= have) {
            assert_eq!(dot16_on(path, &w, &x).to_bits(), plain.to_bits(), "{n} weights on {path:?}");
        }
    }
    // The fold's order, written out.
    let l: [f32; 16] = std::array::from_fn(|i| (i as f32 + 1.0) * 0.1);
    let a: [f32; 8] = std::array::from_fn(|i| l[i] + l[i + 8]);
    assert_eq!(fold(&l), ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7])));
}

#[test]
fn a_kquant_matrix_sums_as_the_others_do() {
    // A Q4_K matrix's products (kquants.rs) and the same weights decoded to F32 and summed here: the same bits, since
    // both keep kquants.rs's order.
    let mut r = Rng::new(11);
    let (rows, cols) = (8usize, 512usize);
    let packed = pack(&mut r, gguf::Q4_K, rows * cols, 0.5);
    let dir = std::env::temp_dir().join(format!("keyhole-glm-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("q4k.bin");
    std::fs::write(&path, &packed).unwrap();
    let m = Mat::new(mat::Bytes::open(&path).unwrap(), 0, gguf::Q4_K, rows, cols).unwrap();
    let x: Vec<f32> = (0..cols).map(|_| r.normal()).collect();
    let mut y = vec![0f32; rows];
    m.gemv(&x, &mut y);
    let w = m.all();
    for i in 0..rows {
        assert_eq!(y[i].to_bits(), mat::dot16_plain(&w[i * cols..(i + 1) * cols], &x).to_bits(), "row {i}");
    }
}

#[test]
fn the_small_model_reads_as_its_settings_say() {
    let path = tiny_model("settings", &Tiny::default(), 1);
    let g = gguf::read(&path).unwrap();
    let c = Config::of(&g).unwrap();
    assert_eq!((c.layers, c.nextn, c.width, c.heads, c.q_rank, c.kv_rank, c.nope, c.rope, c.v_dim), (3, 0, 256, 2, 256, 512, 192, 64, 256));
    assert_eq!((c.experts, c.used, c.shared, c.scale, c.norm_w, c.dense, c.vocab), (8, 4, 1, 1.8, true, 1, 512));
    assert!(!c.is_glm47_flash());
    assert_eq!(c.kq_scale(), 1.0 / 16.0);
    // GLM-4.7-Flash's own numbers pass the checks and are known as its.
    let mut real = GLM47_FLASH.clone();
    assert!(real.is_glm47_flash());
    real.nextn = 0;
    assert!(real.is_glm47_flash(), "a file without the drafting head is still the model");
    real.kv_rank = 256;
    assert!(!real.is_glm47_flash());
}

#[test]
fn a_file_of_another_shape_is_refused_with_its_reason() {
    let path = tiny_model("refuse", &Tiny::default(), 1);
    let mut g = gguf::read(&path).unwrap();
    g.ints.insert("deepseek2.expert_gating_func".into(), 1);
    assert!(Config::of(&g).unwrap_err().contains("not sigmoid"));
    g.ints.insert("deepseek2.expert_gating_func".into(), 2);
    g.floats.insert("deepseek2.rope.scaling.yarn_log_multiplier".into(), 0.1);
    assert!(Config::of(&g).unwrap_err().contains("YaRN"));
    g.floats.remove("deepseek2.rope.scaling.yarn_log_multiplier");
    let t = g.tensors.remove("blk.1.attn_k_b.weight").unwrap();
    g.tensors.insert("blk.1.attn_kv_b.weight".into(), t);
    let e = Glm::from(&g).err().unwrap();
    assert!(e.contains("attn_kv_b") && e.contains("convert"), "{e}");
}

#[test]
fn a_batch_gives_each_position_a_steps_bits() {
    for typ in [gguf::F32, gguf::Q8_0, gguf::Q4_K] {
        let t = Tiny { typ, ..Tiny::default() };
        let path = tiny_model(&format!("batch-{typ}"), &t, 2);
        let toks = tokens(37, t.vocab, 5);
        let mut m = Glm::open(&path).unwrap();
        let whole = m.run(&toks);
        m.reset();
        let steps: Vec<Vec<f32>> = toks.iter().flat_map(|&tok| m.run(&[tok])).collect();
        assert_eq!(bits(&whole), bits(&steps), "{}: a batch of 37 and 37 steps", gguf::type_name(typ));
        m.reset();
        let mut mixed = vec![];
        for piece in [&toks[..5], &toks[5..6], &toks[6..20], &toks[20..]] {
            mixed.extend(m.run(piece));
        }
        assert_eq!(bits(&whole), bits(&mixed), "{}: pieces of 5, 1, 14 and 17", gguf::type_name(typ));
        assert!(whole.iter().flatten().all(|v| v.is_finite()));
    }
}

#[test]
fn going_back_gives_the_same_bits_again() {
    let t = Tiny::default();
    let path = tiny_model("back", &t, 3);
    let toks = tokens(20, t.vocab, 9);
    let mut m = Glm::open(&path).unwrap();
    let first = m.run(&toks);
    m.back(12);
    let again = m.run(&toks[12..]);
    assert_eq!(bits(&first[12..]), bits(&again));
}

#[test]
fn the_simd_paths_give_the_models_bits() {
    // The whole model on each path: the lanes are the same chains of fused multiply-adds, so the same logits. The
    // path is read once a process (simd.rs), so this compares the path in use with the plain one, by its parts.
    let t = Tiny { typ: gguf::Q8_0, ..Tiny::default() };
    let path = tiny_model("paths", &t, 4);
    let m = Glm::open(&path).unwrap();
    let mut r = Rng::new(3);
    let x: Vec<f32> = (0..m.output.cols).map(|_| r.normal()).collect();
    let mut y = vec![0f32; m.output.rows];
    m.output.gemv(&x, &mut y);
    let w = m.output.all();
    for i in 0..m.output.rows {
        assert_eq!(y[i].to_bits(), mat::dot16_plain(&w[i * x.len()..(i + 1) * x.len()], &x).to_bits(), "row {i} on {:?}", simd());
    }
}

#[test]
fn the_router_picks_as_llama_cpp_does() {
    // Sigmoids, the bias only picking, the weights normalized then scaled.
    let logits = [0.0f32, 2.0, -1.0, 1.0, 3.0, 0.5];
    let bias = [0.0f32, 0.0, 0.0, 0.0, -0.9, 0.0];
    let p = pick(&logits, &bias, 3, true, 1.8);
    assert_eq!(p.ids, vec![1, 3, 5], "expert 4's bias puts it below 5 (0.953 - 0.9 < 0.622)");
    let s: Vec<f32> = [2.0f32, 1.0, 0.5].iter().map(|&l| sigmoid(l)).collect();
    let sum = (s[0] + s[1]) + s[2];
    for (w, s) in p.weights.iter().zip(&s) {
        assert_eq!(*w, s / sum * 1.8);
    }
    // A tie goes to the lower expert, and its margin is 0.
    let p = pick(&[1.0, 1.0, 1.0], &[0.0; 3], 2, false, 0.0);
    assert_eq!((p.ids, p.margin), (vec![0, 1], 0.0));
    // The sum is held at the f16 epsilon llama.cpp clamps it to.
    let p = pick(&[-100.0, -100.0], &[0.0; 2], 2, true, 1.0);
    assert!(p.weights.iter().all(|w| w.is_finite()));
}

#[test]
fn the_rotation_is_ggmls_norm_rope() {
    let r = Rope::new(64, 1_000_000.0);
    let mut v: Vec<f32> = (0..64).map(|i| i as f32).collect();
    let orig = v.clone();
    r.rotate(&mut v, 0);
    assert_eq!(v, orig, "position 0 turns nothing");
    let t = r.table(3);
    assert_eq!(t[0], (3f32.cos(), 3f32.sin()));
    // The second pair's angle is the first's times base^(-2/64), in f32.
    let scale = 1_000_000f32.powf(-2.0 / 64.0);
    assert_eq!(t[1], ((3.0 * scale).cos(), (3.0 * scale).sin()));
}

/// The MTP block's cache is kept as one batch would keep it whatever the passes and the drafts taken back (`back`): the
/// drafts after a run of passes are the drafts after the same tokens run at once, the block's keys the same bits; and
/// the text is the same with the block's drafts as without.
#[test]
fn the_drafting_block_keeps_its_cache_as_one_batch() {
    let path = tiny_model("mtp", &Tiny { nextn: 1, ..Tiny::default() }, 41);
    let toks = tokens(40, 512, 42);
    let mut a = Glm::open(&path).unwrap();
    a.use_mtp().unwrap();
    a.run(&toks[..10]);
    a.run(&toks[10..20]);
    a.back(15);
    a.run(&toks[15..30]);
    let da = a.mtp_drafts(toks[30], 4);
    let mut b = Glm::open(&path).unwrap();
    b.use_mtp().unwrap();
    b.run(&toks[..30]);
    let db = b.mtp_drafts(toks[30], 4);
    assert_eq!(da, db);
    let (ka, kb) = (a.mtp.as_ref().unwrap().keys_bits(), b.mtp.as_ref().unwrap().keys_bits());
    assert_eq!(ka.len(), 29 * a.cfg.key_len());
    assert_eq!(ka, kb);
    let plain = {
        let mut m = Glm::open(&path).unwrap();
        crate::copydraft::write(&mut m, &toks[..20], 24, 0)
    };
    let mut m = Glm::open(&path).unwrap();
    m.use_mtp().unwrap();
    let drafted = crate::copydraft::write(&mut m, &toks[..20], 24, 3);
    assert_eq!(plain.tokens, drafted.tokens);
    let bits = |rows: &[Vec<f32>]| rows.iter().flatten().map(|v| v.to_bits()).collect::<Vec<u32>>();
    assert_eq!(bits(&plain.logits), bits(&drafted.logits));
    assert!(drafted.drafted > 0);
}
