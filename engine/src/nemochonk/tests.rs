//! A small model of NemoChonk-Nano's shape (its GDP heads of 128 and 64, three updates, a convolution of 4, three
//! streams, the indexer, a latent MoE of MXFP4 experts with a shared expert), random, written as a GGUF of llama.cpp's
//! nemochonk architecture; and the checks that the CPU path holds to its own rules. Its agreement with llama.cpp and
//! with lab/nemochonk.py is measured in results/nemochonk-nano.md (llama.cpp is not built by `cargo test`); the three
//! instruction sets' agreement on a whole model is `KEYHOLE_SIMD=avx2` and `=scalar` there, since the path is chosen
//! once a process.

use super::*;
use crate::glm4lite::mat::{dot16_on, mxfp4_row};
use crate::glm4lite::tests::{write_gguf, Rng, Val};
use crate::simd::{simd, Simd};

/// The small model's sizes.
pub struct Tiny {
    pub pattern: &'static str,
    pub top_k: u32,
    pub experts: usize,
    pub used: usize,
    pub decay_min: Option<f32>,
    /// The latent and the experts' width (128 each by default; 256 for products the GPU's kernel takes).
    pub lat: usize,
    pub fe: usize,
    /// A drafting block (MTP) after the others, as the converter writes it.
    pub mtp: bool,
}

impl Default for Tiny {
    fn default() -> Tiny {
        Tiny { pattern: "M*EMEM-*E", top_k: 4, experts: 16, used: 4, decay_min: None, lat: 128, fe: 128, mtp: false }
    }
}

type Tensors = Vec<(String, Vec<u64>, u32, Vec<u8>)>;

fn f32s(r: &mut Rng, n: usize, spread: f32) -> Vec<u8> {
    (0..n).flat_map(|_| (r.normal() * spread).to_le_bytes()).collect()
}

fn around(r: &mut Rng, n: usize, at: f32, spread: f32) -> Vec<u8> {
    (0..n).flat_map(|_| (at + r.normal() * spread).to_le_bytes()).collect()
}

fn sig(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// `rows` rows of `cols` MXFP4 weights: random codes, exponents near 1 / (3 sqrt(cols)).
fn mxfp4(r: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    let target = ((1.0 / (cols as f32).sqrt() / 3.0).log2() + 128.0).round() as i64;
    (0..rows * cols / 32)
        .flat_map(|_| {
            let mut blk = vec![(target + (r.u64() % 3) as i64 - 1).clamp(2, 254) as u8];
            blk.extend((0..16).map(|_| r.u64() as u8));
            blk
        })
        .collect()
}

fn mat(r: &mut Rng, t: &mut Tensors, name: String, cols: usize, rows: usize) {
    t.push((name, vec![cols as u64, rows as u64], gguf::F32, f32s(r, cols * rows, 1.0 / (cols as f32).sqrt())));
}

fn vector(t: &mut Tensors, name: String, data: Vec<u8>) {
    t.push((name, vec![(data.len() / 4) as u64], gguf::F32, data));
}

/// A sub-layer's stream weights, as the converter stores them (sigmoids applied, the mix diagonal).
fn streams(r: &mut Rng, t: &mut Tensors, p: &str, part: &str) {
    vector(t, format!("{p}hc_{part}_read.weight"), (0..3).flat_map(|_| sig(r.normal()).to_le_bytes()).collect());
    vector(t, format!("{p}hc_{part}_write.weight"), (0..3).flat_map(|_| (2.0 * sig(r.normal())).to_le_bytes()).collect());
    let mut mix = vec![0f32; 9];
    (0..3).for_each(|i| mix[i * 4] = 1.0 - 0.1 * sig(-r.normal()));
    t.push((format!("{p}hc_{part}_mix.weight"), vec![3, 3], gguf::F32, mix.iter().flat_map(|v| v.to_le_bytes()).collect()));
}

/// Writes the small model to a file of the tests' own and gives its path.
pub fn tiny_model(name: &str, t: &Tiny, seed: u64) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("keyhole-nemo-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(format!("{name}.gguf"));
    let mut blocks = blocks_of(t.pattern).unwrap();
    let trunk = blocks.len();
    if t.mtp {
        blocks.push((Mixer::Attention, Feed::Moe));
    }
    let (w, hg, hq, hdim, ih, idim, lat, fe, ff, vocab) = (256usize, 2usize, 4usize, 64usize, 2usize, 32usize, t.lat, t.fe, 256usize, 512usize);
    let (ds, dv, upd) = (128usize, 64usize, 3usize);
    let e = t.experts;
    let mut r = Rng::new(seed);
    let s = |k: &str, v: Val| (format!("nemochonk.{k}"), v);
    let mut settings = vec![
        ("general.architecture".to_string(), Val::Str("nemochonk")),
        s("block_count", Val::U32(blocks.len() as u32)),
        s("embedding_length", Val::U32(w as u32)),
        s("feed_forward_length", Val::U32s(blocks.iter().map(|b| if b.1 == Feed::Dense { ff as u32 } else { 0 }).collect())),
        s("expert_feed_forward_length", Val::U32s(blocks.iter().map(|b| if b.1 == Feed::Moe { fe as u32 } else { 0 }).collect())),
        s("attention.head_count", Val::U32(hq as u32)),
        s("attention.head_count_kv", Val::U32s(blocks.iter().map(|b| (b.0 == Mixer::Attention) as u32).collect())),
        s("attention.key_length", Val::U32(hdim as u32)),
        s("attention.value_length", Val::U32(hdim as u32)),
        s("attention.layer_norm_rms_epsilon", Val::F32(1e-5)),
        s("attention.layer_norm_epsilon", Val::F32(1e-6)),
        s("attention.indexer.head_count", Val::U32(ih as u32)),
        s("attention.indexer.key_length", Val::U32(idim as u32)),
        s("attention.indexer.top_k", Val::U32(t.top_k)),
        s("expert_count", Val::U32(e as u32)),
        s("expert_used_count", Val::U32(t.used as u32)),
        s("expert_shared_count", Val::U32(1)),
        s("expert_weights_scale", Val::F32(3.16)),
        s("expert_weights_norm", Val::Bool(true)),
        s("expert_gating_func", Val::U32(2)),
        s("moe_latent_size", Val::U32(lat as u32)),
        s("router_bias_space", Val::Str("score")),
        s("ssm.conv_kernel", Val::U32(4)),
        s("ssm.group_count", Val::U32(hg as u32)),
        s("ssm.state_size", Val::U32(ds as u32)),
        s("ssm.time_step_rank", Val::U32(hg as u32)),
        s("ssm.inner_size", Val::U32((hg * dv) as u32)),
        s("hyper_connection.count", Val::U32(3)),
    ];
    if let Some(d) = t.decay_min {
        settings.push(s("ssm.decay_min", Val::F32(d)));
    }
    if t.mtp {
        settings.push(s("nextn_predict_layers", Val::U32(1)));
    }
    let mut ts: Tensors = vec![];
    let tv = &mut ts;
    tv.push(("token_embd.weight".into(), vec![w as u64, vocab as u64], gguf::F32, f32s(&mut r, w * vocab, 1.0)));
    vector(tv, "output_norm.weight".into(), around(&mut r, w, 1.0, 0.1));
    mat(&mut r, tv, "output.weight".into(), w, vocab);
    vector(tv, "hc_head_read.weight".into(), (0..3).flat_map(|_| sig(r.normal()).to_le_bytes()).collect());
    for (il, &(m, ffk)) in blocks.iter().enumerate() {
        let p = format!("blk.{il}.");
        let draft = il >= trunk;
        vector(tv, format!("{p}attn_norm.weight"), around(&mut r, w, 1.0, 0.1));
        if draft {
            mat(&mut r, tv, format!("{p}nextn.eh_proj.weight"), 2 * w, w);
            vector(tv, format!("{p}nextn.enorm.weight"), around(&mut r, w, 1.0, 0.1));
            vector(tv, format!("{p}nextn.hnorm.weight"), around(&mut r, w, 1.0, 0.1));
            vector(tv, format!("{p}nextn.shared_head_norm.weight"), around(&mut r, w, 1.0, 0.1));
        } else {
            streams(&mut r, tv, &p, "attn");
        }
        match m {
            Mixer::Gdp => {
                let (d, v) = (ds * hg, dv * hg);
                mat(&mut r, tv, format!("{p}attn_q.weight"), w, d);
                mat(&mut r, tv, format!("{p}attn_k.weight"), w, d * upd);
                mat(&mut r, tv, format!("{p}attn_v.weight"), w, v * upd);
                mat(&mut r, tv, format!("{p}attn_output.weight"), v, w);
                mat(&mut r, tv, format!("{p}attn_gate.weight"), w, v);
                let ch = d + upd * (d + v);
                tv.push((format!("{p}ssm_conv1d.weight"), vec![4, ch as u64], gguf::F32, f32s(&mut r, 4 * ch, 0.5)));
                mat(&mut r, tv, format!("{p}ssm_alpha.weight"), w, hg);
                mat(&mut r, tv, format!("{p}ssm_beta.weight"), w, hg * upd);
                vector(tv, format!("{p}ssm_a.weight"), (0..hg).flat_map(|_| (-(0.5 * r.normal()).exp()).to_le_bytes()).collect());
                vector(tv, format!("{p}ssm_dt.bias"), f32s(&mut r, hg, 0.5));
                vector(tv, format!("{p}ssm_norm.weight"), around(&mut r, v, 1.0, 0.1));
            }
            Mixer::Attention => {
                mat(&mut r, tv, format!("{p}attn_q.weight"), w, hq * hdim);
                mat(&mut r, tv, format!("{p}attn_k.weight"), w, hdim);
                mat(&mut r, tv, format!("{p}attn_v.weight"), w, hdim);
                mat(&mut r, tv, format!("{p}attn_output.weight"), hq * hdim, w);
                vector(tv, format!("{p}indexer.q_norm.weight"), around(&mut r, w, 1.0, 0.1));
                vector(tv, format!("{p}indexer.q_norm.bias"), f32s(&mut r, w, 0.05));
                vector(tv, format!("{p}indexer.k_norm.weight"), around(&mut r, idim, 1.0, 0.1));
                vector(tv, format!("{p}indexer.k_norm.bias"), f32s(&mut r, idim, 0.05));
                mat(&mut r, tv, format!("{p}indexer.attn_q_b.weight"), w, idim * ih);
                mat(&mut r, tv, format!("{p}indexer.attn_k.weight"), w, idim);
                mat(&mut r, tv, format!("{p}indexer.proj.weight"), w, ih);
            }
        }
        if ffk == Feed::None {
            continue;
        }
        vector(tv, format!("{p}ffn_norm.weight"), around(&mut r, w, 1.0, 0.1));
        if !draft {
            streams(&mut r, tv, &p, "ffn");
        }
        if ffk == Feed::Dense {
            mat(&mut r, tv, format!("{p}ffn_up.weight"), w, ff);
            mat(&mut r, tv, format!("{p}ffn_down.weight"), ff, w);
            continue;
        }
        if !draft {
            vector(tv, format!("{p}hc_moe_read.weight"), (0..3).flat_map(|_| sig(r.normal()).to_le_bytes()).collect());
        }
        vector(tv, format!("{p}ffn_pre_exp_norm.weight"), around(&mut r, w, 1.0, 0.1));
        tv.push((format!("{p}ffn_gate_inp.weight"), vec![w as u64, e as u64], gguf::F32, f32s(&mut r, w * e, 2.0 / (w as f32).sqrt())));
        vector(tv, format!("{p}exp_probs_b.bias"), f32s(&mut r, e, 0.05));
        mat(&mut r, tv, format!("{p}ffn_latent_down.weight"), w, lat);
        mat(&mut r, tv, format!("{p}ffn_latent_up.weight"), lat, w);
        vector(tv, format!("{p}ffn_routed_norm.weight"), around(&mut r, lat, 1.0, 0.1));
        tv.push((format!("{p}ffn_up_exps.weight"), vec![lat as u64, fe as u64, e as u64], gguf::MXFP4, mxfp4(&mut r, fe * e, lat)));
        tv.push((format!("{p}ffn_down_exps.weight"), vec![fe as u64, lat as u64, e as u64], gguf::MXFP4, mxfp4(&mut r, lat * e, fe)));
        mat(&mut r, tv, format!("{p}ffn_up_shexp.weight"), w, fe);
        mat(&mut r, tv, format!("{p}ffn_down_shexp.weight"), fe, w);
    }
    write_gguf(&path, &settings, &ts);
    path
}

fn tokens(n: usize, seed: u64) -> Vec<u32> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| (r.u64() % 512) as u32).collect()
}

fn bits(rows: &[Vec<f32>]) -> Vec<u32> {
    rows.iter().flatten().map(|v| v.to_bits()).collect()
}

#[test]
fn the_pattern_is_cut_as_llama_cpps_converter_cuts_it() {
    let b = blocks_of(NANO_PATTERN).unwrap();
    assert_eq!(b.len(), 40, "NemoChonk-Nano's 72 Megatron layers are 40 blocks");
    let count = |m: Mixer, f: Feed| b.iter().filter(|&&x| x == (m, f)).count();
    assert_eq!((count(Mixer::Gdp, Feed::None), count(Mixer::Gdp, Feed::Dense), count(Mixer::Gdp, Feed::Moe), count(Mixer::Attention, Feed::Moe)), (8, 4, 20, 8));
    assert!(blocks_of("MX").is_none());
}

#[test]
fn mxfp4_decodes_as_ggml() {
    // e = 128 is a scale of 1: the codes are the levels themselves; e = 0 and 1 are ggml's subnormal patterns.
    let mut blk = vec![128u8];
    blk.extend((0..16u8).map(|j| j | ((15 - j) << 4)));
    let mut out = vec![0f32; 32];
    mxfp4_row(&blk, &mut out);
    let levels: Vec<f32> = mat::MXFP4_LEVELS.iter().map(|&l| l as f32).collect();
    assert_eq!(out[..16], levels[..]);
    assert_eq!(out[16..], levels.iter().rev().copied().collect::<Vec<_>>()[..]);
    assert_eq!(mat::e8m0_half(0), 2f32.powi(-128));
    assert_eq!(mat::e8m0_half(1), 2f32.powi(-127));
    assert_eq!(mat::e8m0_half(2), 2f32.powi(-126));
    assert_eq!(mat::e8m0_half(127), 0.5);
    assert_eq!(mat::e8m0_half(254), 2f32.powi(126));
}

#[test]
fn an_mxfp4_row_has_the_same_bits_on_every_path() {
    let mut r = Rng::new(7);
    let raw = mxfp4(&mut r, 1, 4096);
    let mut w = vec![0f32; 4096];
    mxfp4_row(&raw, &mut w);
    let x: Vec<f32> = (0..4096).map(|_| r.normal()).collect();
    let want = dot16_on(Simd::Scalar, &w, &x).to_bits();
    for path in [Simd::Avx2, Simd::Avx512].into_iter().filter(|&p| p <= simd()) {
        assert_eq!(dot16_on(path, &w, &x).to_bits(), want, "{path:?}");
    }
}

/// libstdc++'s heap select (bits/stl_heap.h `__adjust_heap`, `__push_heap`; bits/stl_algo.h `__heap_select`), written
/// again apart from `top_k_set`, for it to be held to.
fn partial_sort_set(score: &[f32], k: usize) -> Vec<u32> {
    fn adjust(h: &mut [usize], mut hole: usize, len: usize, value: usize, comp: &dyn Fn(usize, usize) -> bool) {
        let top = hole;
        let mut child = hole;
        while child < (len - 1) / 2 {
            child = 2 * (child + 1);
            if comp(h[child], h[child - 1]) {
                child -= 1;
            }
            h[hole] = h[child];
            hole = child;
        }
        if len % 2 == 0 && child == (len - 2) / 2 {
            child = 2 * (child + 1);
            h[hole] = h[child - 1];
            hole = child - 1;
        }
        while hole > top {
            let parent = (hole - 1) / 2;
            if !comp(h[parent], value) {
                break;
            }
            h[hole] = h[parent];
            hole = parent;
        }
        h[hole] = value;
    }
    let comp = |a: usize, b: usize| score[a] > score[b];
    let mut h: Vec<usize> = (0..k).collect();
    if k >= 2 {
        for parent in (0..=(k - 2) / 2).rev() {
            let v = h[parent];
            adjust(&mut h, parent, k, v, &comp);
        }
    }
    for i in k..score.len() {
        if comp(i, h[0]) {
            adjust(&mut h, 0, k, i, &comp);
        }
    }
    let mut out: Vec<u32> = h.into_iter().map(|i| i as u32).collect();
    out.sort_unstable();
    out
}

#[test]
fn the_indexers_top_k_keeps_what_ggml_keeps() {
    let mut r = Rng::new(3);
    for trial in 0..300 {
        let n = 5 + (r.u64() % 200) as usize;
        let k = 1 + (r.u64() % n as u64) as usize;
        // Many exact ties, as the ReLU gives: a third of the scores 0, the rest a few levels.
        let score: Vec<f32> = (0..n).map(|_| if r.u64() % 3 == 0 { 0.0 } else { (r.u64() % 5) as f32 * 0.25 }).collect();
        let got = top_k_set(&score, k);
        assert_eq!(got, partial_sort_set(&score, k), "trial {trial}: {n} scores, k {k}");
        // Whatever the ties, the kept are k of the largest.
        let mut sorted = score.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        let least = got.iter().map(|&j| score[j as usize]).fold(f32::INFINITY, f32::min);
        assert_eq!((got.len(), least), (k, sorted[k - 1]));
    }
}

#[test]
fn a_batch_gives_each_position_the_bits_of_a_step() {
    let path = tiny_model("batch", &Tiny::default(), 11);
    let toks = tokens(40, 5);
    let mut m = Nemo::open(&path).unwrap();
    let whole = m.run(&toks);
    for size in [1usize, 7] {
        m.reset();
        let mut rows = vec![];
        for piece in toks.chunks(size) {
            rows.extend(m.run(piece));
        }
        assert_eq!(bits(&rows), bits(&whole), "batches of {size}");
    }
}

#[test]
fn a_restored_state_runs_as_if_the_draft_never_was() {
    let path = tiny_model("restore", &Tiny::default(), 13);
    let toks = tokens(30, 7);
    let mut m = Nemo::open(&path).unwrap();
    m.run(&toks[..20]);
    let at = m.snapshot();
    m.run(&[1, 2, 3, 4, 5]); // a draft, refused
    m.restore(at);
    let after = m.run(&toks[20..]);
    m.reset();
    let whole = m.run(&toks);
    assert_eq!(bits(&after), bits(&whole[20..]));
}

#[test]
fn the_indexer_keeps_top_k_once_more_positions_are_seen() {
    let path = tiny_model("kept", &Tiny::default(), 14);
    let mut m = Nemo::open(&path).unwrap();
    m.record = true;
    m.run(&tokens(20, 8));
    assert_eq!(m.kept.len(), 20);
    for (pos, layers) in m.kept.iter().enumerate() {
        assert_eq!(layers.len(), 2, "two attention blocks");
        for k in layers {
            assert_eq!(k.len(), (pos + 1).min(4), "position {pos}");
            assert!(k.windows(2).all(|w| w[0] < w[1]) && k.iter().all(|&j| j as usize <= pos));
        }
    }
    assert!(m.picks.iter().all(|p| p.len() == 3 && p.iter().all(|p| p.ids.len() == 4)));
}

#[test]
fn a_decay_floor_holds_g() {
    // decay_min: g held to [decay_min, 0]; a floor of -1e-3 all but keeps the state, so the logits must move.
    let none = tiny_model("floor0", &Tiny::default(), 15);
    let floor = tiny_model("floor1", &Tiny { decay_min: Some(-1e-3), ..Tiny::default() }, 15);
    let toks = tokens(12, 9);
    let a = Nemo::open(&none).unwrap().run(&toks);
    let b = Nemo::open(&floor).unwrap().run(&toks);
    assert_ne!(bits(&a), bits(&b));
}

#[test]
fn files_it_does_not_compute_are_refused() {
    let path = tiny_model("refuse", &Tiny::default(), 16);
    let mut g = gguf::read(&path).unwrap();
    g.strings.insert("nemochonk.router_bias_space".into(), "logit".into());
    assert!(Nemo::from(&g).err().unwrap().contains("logit"));
    let mut g = gguf::read(&path).unwrap();
    g.ints.insert("nemochonk.ssm.state_size".into(), 64);
    assert!(Nemo::from(&g).is_err());
    let mut g = gguf::read(&path).unwrap();
    g.tensors.remove("blk.1.indexer.proj.weight");
    assert!(Nemo::from(&g).err().unwrap().contains("indexer.proj"));
    let mut g = gguf::read(&path).unwrap();
    g.strings.insert("general.architecture".into(), "qwen4exp".into());
    assert!(Nemo::from(&g).is_err());
}

/// The MTP block's cache is kept as one batch would keep it whatever the passes and the drafts taken back: drafts after a
/// run of passes, some refused (a state restored, the kept tokens run again), are the drafts after the same tokens run
/// at once, and the block's keys the same bits; and the text is the same with the block's drafts as without.
#[test]
fn the_drafting_block_keeps_its_cache_as_one_batch() {
    let path = tiny_model("mtp", &Tiny { mtp: true, ..Tiny::default() }, 31);
    let toks = tokens(40, 32);
    let mut a = Nemo::open(&path).unwrap();
    a.use_mtp(None).unwrap();
    a.run(&toks[..10]);
    let s = a.snapshot();
    a.run(&toks[10..20]);
    a.restore(s);
    a.run(&toks[10..15]);
    a.run(&toks[15..30]);
    let da = a.mtp_drafts(toks[30], 4);
    let mut b = Nemo::open(&path).unwrap();
    b.use_mtp(None).unwrap();
    b.run(&toks[..30]);
    let db = b.mtp_drafts(toks[30], 4);
    assert_eq!(da, db);
    assert_eq!((a.state.mtp_len, a.state.mtp_keys.len()), (29, 29 * 64));
    assert_eq!(bits(&[a.state.mtp_keys.clone(), a.state.mtp_values.clone(), a.state.mtp_ikeys.clone(), a.state.last_h.clone()]), bits(&[b.state.mtp_keys.clone(), b.state.mtp_values.clone(), b.state.mtp_ikeys.clone(), b.state.last_h.clone()]));
    let plain = {
        let mut m = Nemo::open(&path).unwrap();
        crate::copydraft::write(&mut m, &toks[..20], 24, 0)
    };
    let mut m = Nemo::open(&path).unwrap();
    m.use_mtp(None).unwrap();
    let drafted = crate::copydraft::write(&mut m, &toks[..20], 24, 3);
    assert_eq!(plain.tokens, drafted.tokens);
    assert_eq!(bits(&plain.logits), bits(&drafted.logits));
    assert!(drafted.drafted > 0);
}
