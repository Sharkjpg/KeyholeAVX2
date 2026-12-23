//! NemoChonk-Nano (Mistral AI, NemoChonk-Nano-95B-A7B-Preview: 95B with 7B active) on the CPU: the file read and
//! checked, and the whole model computed in f32 in a fixed order, a written token and a prompt's batch alike, so that a
//! batch gives each of its positions the bits of a single step. This is the model's exact path; `lab/nemochonk.py` is
//! its 32-bit reference in Python, and both were held against llama.cpp's CPU backend on small models of the same shape
//! (`tests.rs`, and the record in `results/nemochonk-nano.md`).
//!
//! **The file.** llama.cpp's `nemochonk` architecture (src/models/nemochonk.cpp, PR #35028; conversion/nemochonk.py).
//! The model's 72 Megatron layers are 40 blocks of llama.cpp's, each a mixer and maybe a feed-forward, from the config's
//! `hybrid_layer_pattern`: 'M' is a Gated DeltaProduct mixer (GDP, a recurrent state; `attention.head_count_kv` 0), '*'
//! is attention (one KV head), and after the mixer '-' is a dense feed-forward, 'E' the latent MoE, nothing none. A
//! drafting block (MTP), where the file carries one, is the last block (`nextn_predict_layers`); this path reads the
//! model proper only and leaves it (the drafts are `--mtp`'s, off by default). Every tensor this path does not name is
//! left unread, the vision encoder's among them.
//!
//! **A block, as llama.cpp's graph computes it:**
//!
//! - Three residual streams, each the token's embedding at first. A sub-layer reads them as rmsnorm(sum_s read_s
//!   stream_s) * norm and writes its output u back as stream_s = sum_k mix[s][k] stream_k + write_s u. The converter
//!   stores read, write and the mix with their sigmoids applied (read = sigmoid, write = 2 sigmoid, mix = diag(1 - 0.1
//!   sigmoid(-retention))). A MoE block reads its router's input (`hc_moe_read`, `ffn_pre_exp_norm`) before the mixer
//!   writes, from the streams the mixer read.
//! - GDP: qkv = [W_q x | W_k x | W_v x]: q is h heads of 128, k is 3 updates of h heads of 128, v 3 updates of h heads
//!   of 64, update-major (the converter's `_reorder_updates`). A causal convolution of 4 over each channel (the 3 inputs
//!   before it, oldest first, zeros before the first token), then silu. q and every k l2-normed: x / sqrt(sum x^2 +
//!   1e-6) (ggml's rms_norm with eps / 128, times 1 / sqrt(128)). beta = sigmoid(W_beta x), one a head and update; g =
//!   softplus(W_alpha x + dt_bias) * A, one a head (A = -exp(A_log), stored so), held to [decay_min, 0] where the file
//!   gives decay_min. A head's state S (128 x 64) takes the token's updates in order: the first decays it by exp(g),
//!   then each does delta_j = (v_j - sum_i S[i][j] k_i) beta, S[i][j] += k_i delta_j; after the third the head's
//!   output is sum_i S[i][j] q_i / sqrt(128). The heads' outputs times silu(W_gate x), each head rmsnormed (64 values,
//!   eps rms) times its part of ssm_norm, then W_o. (ggml pads v to 128 values and the state to 128 x 128: the
//!   padding's columns never reach a kept output, so the state here is 128 x 64.)
//! - Attention: q = W_q x (16 heads of 256), one key W_k x and one value W_v x, no rotation (NoPE). DSA's indexer
//!   keeps a key LayerNorm(W_ik x) a position (with bias, eps layer_norm_epsilon); where more than top_k (2,048)
//!   positions are seen, a query sees only top_k of them: score_j = sum_h ReLU(q_h . k_j) w_h with q = W_iqb
//!   LayerNorm(x) (4 heads of 128) and w = W_iproj x / sqrt(128 * 4), and the kept are those ggml's top_k keeps
//!   (`top_k_set`). Scores times 1 / sqrt(256), the softmax over the kept positions.
//! - Feed-forward '-': down(relu2(up h)), relu2(v) = relu(16 tanh(v / 16))^2. 'E': the router's logits W_r r of the
//!   router's input r; the picks are the 10 largest sigmoid(logit) + bias (`router_bias_space` "score"), weighted by
//!   their sigmoids, normalized to sum 1 and times 3.16; each expert is down(relu2(up z)) of the latent z = W_ld r (768),
//!   their weighted sum rmsnormed times routed_norm, then W_lu, plus the shared expert, relu2's feed-forward of h.
//! - The head: rmsnorm(sum_s head_read_s stream_s) * output_norm, then the output matrix.
//!
//! **The order of operations** (where several orders give different bits, this path's):
//! - products: `glm4lite::mat` (16 lanes of fused multiply-adds, then a fixed fold), for every packing, MXFP4 included.
//! - rmsnorm as `glm4lite::rmsnorm`; LayerNorm: mean = sum / n, the sum as `dot16(x, 1)`; y = x - mean; var =
//!   dot16(y, y) / n; out = (y * (1 / sqrt(var + eps))) * w + b. ggml's CPU adds both in double.
//! - a stream read: ((r0 s0) + r1 s1) + r2 s2 by fused multiply-adds from the first product; a write: (mix row's sum
//!   in the same way) then + w u by one fused multiply-add.
//! - the convolution: c = 0; c = x_i w_i + c for the 4 inputs oldest first, by fused multiply-adds.
//! - GDP: S's columns are kept as rows (S[.][j] contiguous, as ggml's state); a column's sums with k and q are
//!   `dot16`, an update S[i][j] = k_i delta_j + S[i][j] one fused multiply-add, the decay a multiply.
//! - the indexer's score: 0, then ReLU(dot16(q_h, k_j)) w_h + score by fused multiply-adds, heads in order.
//! - attention's softmax and values as `glm4lite::attend`'s, over the kept positions in order (lanes by their place
//!   among the kept): m the largest score, e = exp(s - m), the sum in 16 lanes and the fold, p = e / sum, each value
//!   the sum of p_j v_j in chunks of `glm4lite::CHUNK` kept positions.
//! - the experts: as `glm4lite`'s, the picks' outputs times their weights added in the order of the picks.
//!
//! **What llama.cpp's CPU backend does that this path does not**: it rounds the input of every product with an MXFP4
//! (and Q8_0, Q4_0) matrix to Q8_0 first (ggml-cpu `vec_dot_mxfp4_q8_0`), so on an MXFP4 file its logits are not 32-bit
//! ones; `lab/nemochonk.py --like-llama-cpu` copies that rounding to tell it from a fault (results/nemochonk-nano.md).

pub mod command;
pub mod kernels;
#[cfg(test)]
pub(crate) mod tests;

use crate::glm4lite::mat::{self, dot16, Bytes, Mat};
use crate::litegpu::{Act, Placement, Products};
use crate::glm4lite::{attend_rows, rmsnorm, sigmoid, silu, Picks};
use crate::gguf::{self, Gguf};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const ARCH: &str = "nemochonk";

/// A block's mixer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    Gdp,
    Attention,
}

/// A block's feed-forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feed {
    None,
    Dense,
    Moe,
}

/// The settings of the model, from its file.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub layers: usize,
    pub nextn: usize,
    pub width: usize,
    pub blocks: Vec<(Mixer, Feed)>,
    pub ff: usize,
    pub ff_exp: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub gdp_heads: usize,
    pub state: usize,
    pub v_dim: usize,
    pub conv: usize,
    pub updates: usize,
    pub decay_min: Option<f32>,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub top_k: usize,
    pub experts: usize,
    pub used: usize,
    pub latent: usize,
    pub scale: f32,
    pub norm_w: bool,
    pub eps: f32,
    pub ln_eps: f32,
    pub vocab: usize,
}

/// NemoChonk-Nano's layer pattern (mistralai/NemoChonk-Nano-95B-A7B-Preview params.json, `hybrid_layer_pattern`).
pub const NANO_PATTERN: &str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

/// The blocks of a layer pattern, as llama.cpp's converter cuts it (`[M*][-E]?`).
pub fn blocks_of(pattern: &str) -> Option<Vec<(Mixer, Feed)>> {
    let b = pattern.as_bytes();
    let mut out = vec![];
    let mut i = 0;
    while i < b.len() {
        let m = match b[i] {
            b'M' => Mixer::Gdp,
            b'*' => Mixer::Attention,
            _ => return None,
        };
        i += 1;
        let f = match b.get(i) {
            Some(b'-') => Feed::Dense,
            Some(b'E') => Feed::Moe,
            _ => Feed::None,
        };
        if f != Feed::None {
            i += 1;
        }
        out.push((m, f));
    }
    Some(out)
}

/// Whether the file is of llama.cpp's nemochonk architecture.
pub fn runs(g: &Gguf) -> bool {
    g.strings.get("general.architecture").is_some_and(|a| a == ARCH)
}

impl Config {
    /// The settings of a nemochonk file, each checked against what this path computes (llama.cpp's own checks in
    /// load_arch_hparams, and more); an error names what is not.
    pub fn of(g: &Gguf) -> Result<Config, String> {
        if !runs(g) {
            return Err(format!("the file's architecture is {:?}, not {ARCH}", g.strings.get("general.architecture")));
        }
        let key = |k: &str| format!("{ARCH}.{k}");
        let int = |k: &str| g.ints.get(&key(k)).copied();
        let need = |k: &str| int(k).map(|v| v as usize).ok_or_else(|| format!("the file has no {ARCH}.{k}"));
        let float = |k: &str| g.floats.get(&key(k)).copied();
        let all = need("block_count")?;
        // A setting that is a number a layer, or one number for all of them.
        let per = |k: &str| -> Result<Vec<usize>, String> {
            if let Some(a) = g.arrays.get(&key(k)) {
                if a.len() != all {
                    return Err(format!("{ARCH}.{k} has {} values for {all} blocks", a.len()));
                }
                return Ok(a.iter().map(|&v| v as usize).collect());
            }
            Ok(vec![need(k)?; all])
        };
        let nextn = int("nextn_predict_layers").unwrap_or(0) as usize;
        if nextn > 1 {
            return Err(format!("{nextn} drafting blocks; llama.cpp's nemochonk has at most one"));
        }
        let layers = all.checked_sub(nextn).filter(|&l| l > 0).ok_or("no blocks besides the drafting one")?;
        let kv = per("attention.head_count_kv")?;
        let ff = per("feed_forward_length")?;
        let ffe = per("expert_feed_forward_length")?;
        let mut blocks = Vec::with_capacity(layers);
        for il in 0..layers {
            let m = if kv[il] == 0 { Mixer::Gdp } else { Mixer::Attention };
            if m == Mixer::Attention && kv[il] != 1 {
                return Err(format!("block {il} has {} KV heads; NemoChonk's attention has one", kv[il]));
            }
            let f = match (ff[il] > 0, ffe[il] > 0) {
                (false, false) => Feed::None,
                (true, false) => Feed::Dense,
                (false, true) => Feed::Moe,
                (true, true) => return Err(format!("block {il} has both a dense and an expert feed-forward")),
            };
            blocks.push((m, f));
        }
        let widths = |v: &[usize], f: Feed| -> Result<usize, String> {
            let mut w: Vec<usize> = (0..layers).filter(|&il| blocks[il].1 == f).map(|il| v[il]).collect();
            w.dedup();
            match w.len() {
                0 => Ok(0),
                1 => Ok(w[0]),
                _ => Err(format!("feed-forwards of different widths ({w:?}), which this path does not size")),
            }
        };
        let vocab = g.tensors.get("output.weight").map(|t| t.dims[1] as usize).ok_or("the file has no output.weight")?;
        let bias_space = g.strings.get(&key("router_bias_space")).cloned().unwrap_or_default();
        if bias_space != "score" {
            return Err(format!("its router's bias is in the space {bias_space:?}; this path adds it to the scores (\"score\", NemoChonk-Nano's), and the logit space is not checked against llama.cpp"));
        }
        let c = Config {
            layers,
            nextn,
            width: need("embedding_length")?,
            ff: widths(&ff, Feed::Dense)?,
            ff_exp: widths(&ffe, Feed::Moe)?,
            blocks,
            heads: need("attention.head_count")?,
            head_dim: need("attention.key_length")?,
            gdp_heads: need("ssm.group_count")?,
            state: need("ssm.state_size")?,
            v_dim: need("ssm.inner_size")? / need("ssm.group_count")?.max(1),
            conv: need("ssm.conv_kernel")?,
            updates: 3,
            decay_min: float("ssm.decay_min").map(|v| v as f32),
            idx_heads: need("attention.indexer.head_count")?,
            idx_dim: need("attention.indexer.key_length")?,
            top_k: need("attention.indexer.top_k")?,
            experts: need("expert_count")?,
            used: need("expert_used_count")?,
            latent: need("moe_latent_size")?,
            scale: float("expert_weights_scale").unwrap_or(0.0) as f32,
            norm_w: g.bools.get(&key("expert_weights_norm")).copied().unwrap_or(false),
            eps: float("attention.layer_norm_rms_epsilon").ok_or("the file has no rms epsilon")? as f32,
            ln_eps: float("attention.layer_norm_epsilon").ok_or("the file has no layer-norm epsilon")? as f32,
            vocab,
        };
        // llama.cpp's own checks (load_arch_hparams), then what this path's products need.
        if c.state != 128 || need("ssm.time_step_rank")? != c.gdp_heads || c.gdp_heads == 0 || c.v_dim != 64 || need("ssm.inner_size")? != 64 * c.gdp_heads || c.conv != 4 {
            return Err(format!("its GDP is not NemoChonk's shape (state 128, values of 64, a convolution of 4): {c:?}"));
        }
        if need("hyper_connection.count")? != 3 {
            return Err("it has other than 3 residual streams".into());
        }
        if int("expert_gating_func") != Some(2) {
            return Err(format!("its router's gating is {:?}, not sigmoid (2)", int("expert_gating_func")));
        }
        if need("expert_shared_count")? != 1 {
            return Err("it has other than one shared expert".into());
        }
        if c.top_k == 0 || c.heads == 0 || c.head_dim == 0 || need("attention.value_length").unwrap_or(c.head_dim) != c.head_dim {
            return Err(format!("its attention's settings do not fit together: {c:?}"));
        }
        if c.used == 0 || c.used > c.experts {
            return Err(format!("{} experts a token of {}", c.used, c.experts));
        }
        for (what, n) in [("width", c.width), ("head", c.head_dim), ("indexer head", c.idx_dim), ("latent", c.latent), ("expert width", c.ff_exp), ("dense width", c.ff)] {
            if n % 32 != 0 {
                return Err(format!("its {what} of {n} is not a multiple of 32"));
            }
        }
        Ok(c)
    }

    /// Whether these are NemoChonk-Nano's numbers (params.json), the drafting block in the file or not.
    pub fn is_nano(&self) -> bool {
        self.width == 3072
            && Some(&self.blocks) == blocks_of(NANO_PATTERN).as_ref()
            && (self.heads, self.head_dim, self.gdp_heads, self.idx_heads, self.idx_dim, self.top_k) == (16, 256, 24, 4, 128, 2048)
            && (self.experts, self.used, self.latent, self.ff_exp, self.vocab) == (512, 10, 768, 4096, 262_144)
            && self.scale == 3.16
            && self.norm_w
    }

    fn channels(&self) -> usize {
        self.gdp_heads * (self.state + self.updates * (self.state + self.v_dim))
    }
}

/// The tensors the model proper reads, with the shape each must have (innermost first, as the file stores them).
pub fn shapes(c: &Config) -> Vec<(String, Vec<u64>)> {
    let u = |v: usize| v as u64;
    let mut out = vec![
        ("token_embd.weight".to_string(), vec![u(c.width), u(c.vocab)]),
        ("output_norm.weight".into(), vec![u(c.width)]),
        ("output.weight".into(), vec![u(c.width), u(c.vocab)]),
        ("hc_head_read.weight".into(), vec![3]),
    ];
    let (h, d, v, r) = (c.gdp_heads, c.state, c.v_dim, c.updates);
    for (il, &(m, f)) in c.blocks.iter().enumerate() {
        let p = |s: &str| format!("blk.{il}.{s}");
        out.extend([(p("attn_norm.weight"), vec![u(c.width)]), (p("hc_attn_read.weight"), vec![3]), (p("hc_attn_write.weight"), vec![3]), (p("hc_attn_mix.weight"), vec![3, 3])]);
        match m {
            Mixer::Gdp => out.extend([
                (p("attn_q.weight"), vec![u(c.width), u(h * d)]),
                (p("attn_k.weight"), vec![u(c.width), u(h * d * r)]),
                (p("attn_v.weight"), vec![u(c.width), u(h * v * r)]),
                (p("attn_output.weight"), vec![u(h * v), u(c.width)]),
                (p("attn_gate.weight"), vec![u(c.width), u(h * v)]),
                (p("ssm_conv1d.weight"), vec![u(c.conv), u(c.channels())]),
                (p("ssm_alpha.weight"), vec![u(c.width), u(h)]),
                (p("ssm_beta.weight"), vec![u(c.width), u(h * r)]),
                (p("ssm_a.weight"), vec![u(h)]),
                (p("ssm_dt.bias"), vec![u(h)]),
                (p("ssm_norm.weight"), vec![u(h * v)]),
            ]),
            Mixer::Attention => out.extend([
                (p("attn_q.weight"), vec![u(c.width), u(c.heads * c.head_dim)]),
                (p("attn_k.weight"), vec![u(c.width), u(c.head_dim)]),
                (p("attn_v.weight"), vec![u(c.width), u(c.head_dim)]),
                (p("attn_output.weight"), vec![u(c.heads * c.head_dim), u(c.width)]),
                (p("indexer.q_norm.weight"), vec![u(c.width)]),
                (p("indexer.q_norm.bias"), vec![u(c.width)]),
                (p("indexer.k_norm.weight"), vec![u(c.idx_dim)]),
                (p("indexer.k_norm.bias"), vec![u(c.idx_dim)]),
                (p("indexer.attn_q_b.weight"), vec![u(c.width), u(c.idx_dim * c.idx_heads)]),
                (p("indexer.attn_k.weight"), vec![u(c.width), u(c.idx_dim)]),
                (p("indexer.proj.weight"), vec![u(c.width), u(c.idx_heads)]),
            ]),
        }
        if f == Feed::None {
            continue;
        }
        out.extend([(p("ffn_norm.weight"), vec![u(c.width)]), (p("hc_ffn_read.weight"), vec![3]), (p("hc_ffn_write.weight"), vec![3]), (p("hc_ffn_mix.weight"), vec![3, 3])]);
        match f {
            Feed::Dense => out.extend([(p("ffn_up.weight"), vec![u(c.width), u(c.ff)]), (p("ffn_down.weight"), vec![u(c.ff), u(c.width)])]),
            Feed::Moe => out.extend([
                (p("hc_moe_read.weight"), vec![3]),
                (p("ffn_pre_exp_norm.weight"), vec![u(c.width)]),
                (p("ffn_gate_inp.weight"), vec![u(c.width), u(c.experts)]),
                (p("exp_probs_b.bias"), vec![u(c.experts)]),
                (p("ffn_latent_down.weight"), vec![u(c.width), u(c.latent)]),
                (p("ffn_latent_up.weight"), vec![u(c.latent), u(c.width)]),
                (p("ffn_routed_norm.weight"), vec![u(c.latent)]),
                (p("ffn_up_exps.weight"), vec![u(c.latent), u(c.ff_exp), u(c.experts)]),
                (p("ffn_down_exps.weight"), vec![u(c.ff_exp), u(c.latent), u(c.experts)]),
                (p("ffn_up_shexp.weight"), vec![u(c.width), u(c.ff_exp)]),
                (p("ffn_down_shexp.weight"), vec![u(c.ff_exp), u(c.width)]),
            ]),
            Feed::None => unreachable!(),
        }
    }
    out
}

/// A sub-layer's three streams: how it reads them and how it writes its output back.
#[derive(Clone, Copy)]
struct Streams {
    read: [f32; 3],
    write: [f32; 3],
    mix: [[f32; 3]; 3],
}

/// sum_s w_s stream_s, a value at a time: ((w0 s0) + w1 s1) + w2 s2.
fn combine(w: &[f32; 3], s: &[Vec<f32>; 3]) -> Vec<f32> {
    (0..s[0].len()).map(|i| w[2].mul_add(s[2][i], w[1].mul_add(s[1][i], w[0] * s[0][i]))).collect()
}

impl Streams {
    fn read(&self, s: &[Vec<f32>; 3], norm: &[f32], eps: f32) -> Vec<f32> {
        rmsnorm(&combine(&self.read, s), norm, eps)
    }

    fn write(&self, s: &mut [Vec<f32>; 3], u: &[f32]) {
        let mixed: [Vec<f32>; 3] = std::array::from_fn(|k| {
            let row = combine(&self.mix[k], s);
            row.iter().zip(u).map(|(m, u)| self.write[k].mul_add(*u, *m)).collect()
        });
        *s = mixed;
    }
}

struct Gdp {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    gate: Mat,
    conv: Vec<f32>,
    alpha: Mat,
    beta: Mat,
    a: Vec<f32>,
    dt: Vec<f32>,
    norm: Vec<f32>,
}

struct Attn {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    iq_norm: (Vec<f32>, Vec<f32>),
    ik_norm: (Vec<f32>, Vec<f32>),
    iq: Mat,
    ik: Mat,
    iproj: Mat,
}

enum Mix {
    Gdp(Gdp),
    Attn(Attn),
}

enum Ffn {
    None,
    Dense { up: Mat, down: Mat },
    Moe { read: [f32; 3], pre_norm: Vec<f32>, router: Mat, bias: Vec<f32>, down: Mat, up: Mat, routed_norm: Vec<f32>, up_exps: Mat, down_exps: Mat, sh_up: Mat, sh_down: Mat },
}

struct Layer {
    attn_norm: Vec<f32>,
    attn_s: Streams,
    mix: Mix,
    ffn_norm: Vec<f32>,
    ffn_s: Option<Streams>,
    ffn: Ffn,
}

/// What the model keeps of the positions so far, a block at a time: the GDP blocks' convolution inputs and states, the
/// attention blocks' keys, values and indexer keys. It is all a draft needs to be taken back (`Nemo::state`,
/// `Nemo::restore`): a recurrent state is not cut back as a cache of keys is.
#[derive(Clone, Default)]
pub struct State {
    pub len: usize,
    conv: Vec<Vec<f32>>,
    ssm: Vec<Vec<f32>>,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    ikeys: Vec<Vec<f32>>,
    /// With the MTP block in use: its positions (1 on), keys, values and indexer keys, and the model's final normed
    /// state of the last position (what the block reads next).
    mtp_len: usize,
    mtp_keys: Vec<f32>,
    mtp_values: Vec<f32>,
    mtp_ikeys: Vec<f32>,
    last_h: Vec<f32>,
}

/// NemoChonk-Nano's MTP block (llama.cpp's build_mtp): at position p it reads the model's final normed state of
/// position p - 1 and the token at p (each RMS-normed, then joined and projected), runs an attention block with its
/// indexer and a MoE feed-forward on plain residuals, and its state normed again gives the next token's logits through
/// the model's output, and stands for the model's in the next draft. Drafts are checked by the model as every draft is.
pub struct NemoMtp {
    attn_norm: Vec<f32>,
    attn: Attn,
    ffn_norm: Vec<f32>,
    pre_norm: Option<Vec<f32>>,
    router: Mat,
    bias: Vec<f32>,
    down: Mat,
    up: Mat,
    routed_norm: Vec<f32>,
    up_exps: Mat,
    down_exps: Mat,
    sh_up: Mat,
    sh_down: Mat,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: Mat,
    head_norm: Vec<f32>,
    _files: Vec<Arc<Bytes>>,
}

/// The MTP block of block `il` of the file in `g`, checked against the model's settings `c`.
fn mtp_of(g: &Gguf, il: usize, c: &Config) -> Result<NemoMtp, String> {
    let p = |s: &str| format!("blk.{il}.{s}");
    let mut files: HashMap<PathBuf, Arc<Bytes>> = HashMap::new();
    let mut mat = |name: &str| -> Result<Mat, String> {
        let t = g.tensors.get(name).ok_or_else(|| format!("the drafting block has no {name}"))?;
        if !mat::readable(t.typ) {
            return Err(format!("{name} is {}, which this path does not read", gguf::type_name(t.typ)));
        }
        if !files.contains_key(&t.file) {
            files.insert(t.file.clone(), Bytes::open(&t.file).map_err(|e| format!("{}: {e}", t.file.display()))?);
        }
        let cols = t.dims[0] as usize;
        let rows = (t.dims.iter().product::<u64>() / t.dims[0]) as usize;
        Mat::new(files[&t.file].clone(), t.offset as usize, t.typ, rows, cols).map_err(|e| format!("{name}: {e}"))
    };
    let shape = |name: &str, dims: &[usize]| -> Result<(), String> {
        let t = g.tensors.get(name).ok_or_else(|| format!("the drafting block has no {name}"))?;
        let want: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        if t.dims != want {
            return Err(format!("{name} is {:?}, not {want:?}", t.dims));
        }
        Ok(())
    };
    let (w, hd) = (c.width, c.head_dim);
    for (name, dims) in [
        (p("nextn.eh_proj.weight"), vec![2 * w, w]),
        (p("attn_q.weight"), vec![w, c.heads * hd]),
        (p("attn_k.weight"), vec![w, hd]),
        (p("attn_v.weight"), vec![w, hd]),
        (p("attn_output.weight"), vec![c.heads * hd, w]),
        (p("indexer.attn_q_b.weight"), vec![w, c.idx_dim * c.idx_heads]),
        (p("indexer.attn_k.weight"), vec![w, c.idx_dim]),
        (p("ffn_gate_inp.weight"), vec![w, c.experts]),
        (p("ffn_latent_down.weight"), vec![w, c.latent]),
        (p("ffn_up_exps.weight"), vec![c.latent, c.ff_exp, c.experts]),
        (p("ffn_down_exps.weight"), vec![c.ff_exp, c.latent, c.experts]),
    ] {
        shape(&name, &dims)?;
    }
    let mut vec = |name: &str| -> Result<Vec<f32>, String> { Ok(mat(name)?.all()) };
    let m = NemoMtp {
        attn_norm: vec(&p("attn_norm.weight"))?,
        ffn_norm: vec(&p("ffn_norm.weight"))?,
        pre_norm: if g.tensors.contains_key(&p("ffn_pre_exp_norm.weight")) { Some(vec(&p("ffn_pre_exp_norm.weight"))?) } else { None },
        bias: vec(&p("exp_probs_b.bias"))?,
        routed_norm: vec(&p("ffn_routed_norm.weight"))?,
        enorm: vec(&p("nextn.enorm.weight"))?,
        hnorm: vec(&p("nextn.hnorm.weight"))?,
        head_norm: vec(&p("nextn.shared_head_norm.weight"))?,
        attn: Attn {
            iq_norm: (vec(&p("indexer.q_norm.weight"))?, vec(&p("indexer.q_norm.bias"))?),
            ik_norm: (vec(&p("indexer.k_norm.weight"))?, vec(&p("indexer.k_norm.bias"))?),
            q: mat(&p("attn_q.weight"))?,
            k: mat(&p("attn_k.weight"))?,
            v: mat(&p("attn_v.weight"))?,
            o: mat(&p("attn_output.weight"))?,
            iq: mat(&p("indexer.attn_q_b.weight"))?,
            ik: mat(&p("indexer.attn_k.weight"))?,
            iproj: mat(&p("indexer.proj.weight"))?,
        },
        router: mat(&p("ffn_gate_inp.weight"))?,
        down: mat(&p("ffn_latent_down.weight"))?,
        up: mat(&p("ffn_latent_up.weight"))?,
        up_exps: mat(&p("ffn_up_exps.weight"))?,
        down_exps: mat(&p("ffn_down_exps.weight"))?,
        sh_up: mat(&p("ffn_up_shexp.weight"))?,
        sh_down: mat(&p("ffn_down_shexp.weight"))?,
        eh_proj: mat(&p("nextn.eh_proj.weight"))?,
        _files: vec![],
    };
    Ok(NemoMtp { _files: files.into_values().collect(), ..m })
}

/// The model on the CPU.
pub struct Nemo {
    pub cfg: Config,
    embd: Mat,
    out_norm: Vec<f32>,
    head_read: [f32; 3],
    output: Mat,
    layers: Vec<Layer>,
    pub state: State,
    /// Every MoE block's picks of every position run so far, and every attention block's kept positions, when
    /// `record` is set (the gates compare them).
    pub picks: Vec<Vec<Picks>>,
    pub kept: Vec<Vec<Vec<u32>>>,
    /// How many of the indexer's choices so far had a tie at the edge: the last kept score equal to the first left out
    /// (where ggml's heap, copied by `top_k_set`, decides).
    pub ties: usize,
    pub record: bool,
    /// Where the products run (`litegpu`): the exact path's order by default.
    pub prod: Products,
    /// Every expert's picks so far, MoE block by MoE block (the tiers' counts).
    pub counts: Vec<u64>,
    /// The drafting block, where the file has one or `use_mtp` reads one, and whether drafts come from it.
    pub mtp: Option<NemoMtp>,
    pub mtp_on: bool,
    _files: Vec<Arc<Bytes>>,
}

impl Nemo {
    /// The model in `path` (any file of a split one), its weights mapped, not read.
    pub fn open(path: &Path) -> Result<Nemo, String> {
        let g = gguf::read(path).map_err(|e| e.to_string())?;
        Nemo::from(&g)
    }

    pub fn from(g: &Gguf) -> Result<Nemo, String> {
        let cfg = Config::of(g)?;
        for (name, dims) in shapes(&cfg) {
            let t = g.tensors.get(&name).ok_or_else(|| format!("the file has no {name}"))?;
            if t.dims != dims {
                return Err(format!("{name} is {:?}, not {dims:?}", t.dims));
            }
            if !mat::readable(t.typ) {
                return Err(format!("{name} is {}, which this path does not read", gguf::type_name(t.typ)));
            }
        }
        let mut files: HashMap<PathBuf, Arc<Bytes>> = HashMap::new();
        for (name, _) in shapes(&cfg) {
            let t = &g.tensors[&name];
            if !files.contains_key(&t.file) {
                files.insert(t.file.clone(), Bytes::open(&t.file).map_err(|e| format!("{}: {e}", t.file.display()))?);
            }
        }
        let mat = |name: &str| -> Result<Mat, String> {
            let t = &g.tensors[name];
            let cols = t.dims[0] as usize;
            let rows = (t.dims.iter().product::<u64>() / t.dims[0]) as usize;
            Mat::new(files[&t.file].clone(), t.offset as usize, t.typ, rows, cols).map_err(|e| format!("{name}: {e}"))
        };
        let vec = |name: &str| -> Result<Vec<f32>, String> { Ok(mat(name)?.all()) };
        let three = |name: &str| -> Result<[f32; 3], String> { Ok(vec(name)?.try_into().unwrap()) };
        let streams = |p: &str, part: &str| -> Result<Streams, String> {
            let m = vec(&format!("{p}hc_{part}_mix.weight"))?;
            Ok(Streams { read: three(&format!("{p}hc_{part}_read.weight"))?, write: three(&format!("{p}hc_{part}_write.weight"))?, mix: std::array::from_fn(|i| std::array::from_fn(|k| m[i * 3 + k])) })
        };
        let c = &cfg;
        let mut layers = Vec::with_capacity(c.layers);
        for (il, &(m, f)) in c.blocks.iter().enumerate() {
            let p = format!("blk.{il}.");
            let n = |s: &str| format!("{p}{s}");
            let mix = match m {
                Mixer::Gdp => Mix::Gdp(Gdp {
                    q: mat(&n("attn_q.weight"))?,
                    k: mat(&n("attn_k.weight"))?,
                    v: mat(&n("attn_v.weight"))?,
                    o: mat(&n("attn_output.weight"))?,
                    gate: mat(&n("attn_gate.weight"))?,
                    conv: vec(&n("ssm_conv1d.weight"))?,
                    alpha: mat(&n("ssm_alpha.weight"))?,
                    beta: mat(&n("ssm_beta.weight"))?,
                    a: vec(&n("ssm_a.weight"))?,
                    dt: vec(&n("ssm_dt.bias"))?,
                    norm: vec(&n("ssm_norm.weight"))?,
                }),
                Mixer::Attention => Mix::Attn(Attn {
                    q: mat(&n("attn_q.weight"))?,
                    k: mat(&n("attn_k.weight"))?,
                    v: mat(&n("attn_v.weight"))?,
                    o: mat(&n("attn_output.weight"))?,
                    iq_norm: (vec(&n("indexer.q_norm.weight"))?, vec(&n("indexer.q_norm.bias"))?),
                    ik_norm: (vec(&n("indexer.k_norm.weight"))?, vec(&n("indexer.k_norm.bias"))?),
                    iq: mat(&n("indexer.attn_q_b.weight"))?,
                    ik: mat(&n("indexer.attn_k.weight"))?,
                    iproj: mat(&n("indexer.proj.weight"))?,
                }),
            };
            let ffn = match f {
                Feed::None => Ffn::None,
                Feed::Dense => Ffn::Dense { up: mat(&n("ffn_up.weight"))?, down: mat(&n("ffn_down.weight"))? },
                Feed::Moe => Ffn::Moe {
                    read: three(&n("hc_moe_read.weight"))?,
                    pre_norm: vec(&n("ffn_pre_exp_norm.weight"))?,
                    router: mat(&n("ffn_gate_inp.weight"))?,
                    bias: vec(&n("exp_probs_b.bias"))?,
                    down: mat(&n("ffn_latent_down.weight"))?,
                    up: mat(&n("ffn_latent_up.weight"))?,
                    routed_norm: vec(&n("ffn_routed_norm.weight"))?,
                    up_exps: mat(&n("ffn_up_exps.weight"))?,
                    down_exps: mat(&n("ffn_down_exps.weight"))?,
                    sh_up: mat(&n("ffn_up_shexp.weight"))?,
                    sh_down: mat(&n("ffn_down_shexp.weight"))?,
                },
            };
            layers.push(Layer {
                attn_norm: vec(&n("attn_norm.weight"))?,
                attn_s: streams(&p, "attn")?,
                mix,
                ffn_norm: if f == Feed::None { vec![] } else { vec(&n("ffn_norm.weight"))? },
                ffn_s: if f == Feed::None { None } else { Some(streams(&p, "ffn")?) },
                ffn,
            });
        }
        let moe_blocks = cfg.blocks.iter().filter(|b| b.1 == Feed::Moe).count();
        let mut m = Nemo {
            embd: mat("token_embd.weight")?,
            out_norm: vec("output_norm.weight")?,
            head_read: three("hc_head_read.weight")?,
            output: mat("output.weight")?,
            layers,
            state: State::default(),
            picks: vec![],
            kept: vec![],
            ties: 0,
            record: false,
            prod: Products::Exact,
            counts: vec![],
            mtp: None,
            mtp_on: false,
            _files: files.into_values().collect(),
            cfg,
        };
        if m.cfg.nextn == 1 && g.tensors.contains_key(&format!("blk.{}.nextn.eh_proj.weight", m.cfg.layers)) {
            m.mtp = Some(mtp_of(g, m.cfg.layers, &m.cfg)?);
        }
        m.counts = vec![0; moe_blocks * m.cfg.experts];
        m.reset();
        Ok(m)
    }

    /// The model's matrices other than the routed experts (what the GPU holds first), and every routed expert's two.
    pub fn matrices(&self) -> (Vec<Mat>, Vec<Vec<Mat>>) {
        let c = &self.cfg;
        let mut fixed = vec![self.output.clone()];
        let mut experts = vec![];
        for l in &self.layers {
            match &l.mix {
                Mix::Gdp(g) => fixed.extend([g.q.clone(), g.k.clone(), g.v.clone(), g.o.clone(), g.gate.clone(), g.alpha.clone(), g.beta.clone()]),
                Mix::Attn(a) => fixed.extend([a.q.clone(), a.k.clone(), a.v.clone(), a.o.clone(), a.iq.clone(), a.ik.clone(), a.iproj.clone()]),
            }
            match &l.ffn {
                Ffn::None => {}
                Ffn::Dense { up, down } => fixed.extend([up.clone(), down.clone()]),
                Ffn::Moe { router, down, up, up_exps, down_exps, sh_up, sh_down, .. } => {
                    fixed.extend([router.clone(), down.clone(), up.clone(), sh_up.clone(), sh_down.clone()]);
                    experts.extend((0..c.experts).map(|e| vec![up_exps.rows(e * c.ff_exp, c.ff_exp), down_exps.rows(e * c.latent, c.latent)]));
                }
            }
        }
        (fixed, experts)
    }

    /// Runs the products on `prod` from now on; with a GPU, its fixed matrices go to VRAM first and the experts to the
    /// tiers (`ram` bytes for RAM's). Gives the placement, for the moves between requests.
    pub fn use_products(&mut self, prod: Products, ram: usize) -> Placement {
        let (fixed, experts) = self.matrices();
        if let Some(g) = prod.gpu() {
            fixed.iter().for_each(|w| {
                g.upload(w);
            });
        }
        let mut p = Placement::new(experts);
        p.counts = self.counts.clone();
        p.place(prod.gpu(), ram);
        self.prod = prod;
        p
    }

    /// Forgets every position.
    pub fn reset(&mut self) {
        let c = &self.cfg;
        let gdp = |m: Mixer, n: usize| if m == Mixer::Gdp { vec![0f32; n] } else { vec![] };
        self.state = State {
            len: 0,
            conv: c.blocks.iter().map(|b| gdp(b.0, (c.conv - 1) * c.channels())).collect(),
            ssm: c.blocks.iter().map(|b| gdp(b.0, c.gdp_heads * c.v_dim * c.state)).collect(),
            keys: vec![vec![]; c.layers],
            values: vec![vec![]; c.layers],
            ikeys: vec![vec![]; c.layers],
            ..State::default()
        };
        self.picks.clear();
        self.kept.clear();
        self.ties = 0;
    }

    /// Drafts from the MTP block from now on (`propose`): the file's own, or the one in `file` (the converter's
    /// `--mtp` export, a file of its own); an error where there is none. The model starts again from no positions.
    pub fn use_mtp(&mut self, file: Option<&Path>) -> Result<(), String> {
        if let Some(f) = file {
            let g = gguf::read(f).map_err(|e| format!("{}: {e}", f.display()))?;
            if !runs(&g) {
                return Err(format!("{} is not a nemochonk file", f.display()));
            }
            let all = g.ints.get(&format!("{ARCH}.block_count")).copied().unwrap_or(0) as usize;
            let il = all.checked_sub(1).ok_or("the drafting file has no blocks")?;
            for (k, mine) in [("attention.indexer.head_count", self.cfg.idx_heads), ("attention.indexer.key_length", self.cfg.idx_dim), ("attention.indexer.top_k", self.cfg.top_k)] {
                if let Some(&v) = g.ints.get(&format!("{ARCH}.{k}")) {
                    if v as usize != mine {
                        return Err(format!("the drafting file's {k} is {v}, the model's {mine}: this path runs the block with the model's"));
                    }
                }
            }
            self.mtp = Some(mtp_of(&g, il, &self.cfg)?);
        }
        if self.mtp.is_none() {
            return Err("the file has no drafting block (nemochonk.nextn_predict_layers): give the converter's --mtp export with --mtp-file".into());
        }
        self.reset();
        self.mtp_on = true;
        Ok(())
    }

    /// The MTP block over `pairs` (the model's state before each position, and its token), its keys kept in the state:
    /// gives the block's normed states.
    fn mtp_run(&mut self, pairs: &[(Vec<f32>, u32)]) -> Vec<Vec<f32>> {
        let c = self.cfg.clone();
        let prod = self.prod.clone();
        let m = self.mtp.as_ref().unwrap();
        let x: Vec<Vec<f32>> = pairs
            .iter()
            .map(|(h, t)| {
                let mut e = vec![0f32; c.width];
                self.embd.row(*t as usize, &mut e);
                let mut joined = rmsnorm(&e, &m.enorm, c.eps);
                joined.extend(rmsnorm(h, &m.hnorm, c.eps));
                joined
            })
            .collect();
        let x = many(&prod, &m.eh_proj, &x);
        let cur: Vec<Vec<f32>> = x.iter().map(|x| rmsnorm(x, &m.attn_norm, c.eps)).collect();
        let st = &mut self.state;
        let (u, _, _) = attention(&prod, &c, &m.attn, &cur, st.mtp_len, &mut st.mtp_keys, &mut st.mtp_values, &mut st.mtp_ikeys);
        st.mtp_len += pairs.len();
        let residual: Vec<Vec<f32>> = x.iter().zip(&u).map(|(x, u)| x.iter().zip(u).map(|(x, u)| x + u).collect()).collect();
        let h: Vec<Vec<f32>> = residual.iter().map(|r| rmsnorm(r, &m.ffn_norm, c.eps)).collect();
        let routed: Vec<Vec<f32>> = match &m.pre_norm {
            Some(pn) => x.iter().map(|x| rmsnorm(x, pn, c.eps)).collect(),
            None => h.clone(),
        };
        let w = MoeW { router: &m.router, bias: &m.bias, down: &m.down, up: &m.up, routed_norm: &m.routed_norm, up_exps: &m.up_exps, down_exps: &m.down_exps, sh_up: &m.sh_up, sh_down: &m.sh_down };
        let (f, _) = moe(&prod, &c, &h, &routed, &w, None);
        residual.iter().zip(&f).map(|(r, f)| rmsnorm(&r.iter().zip(f).map(|(r, f)| r + f).collect::<Vec<f32>>(), &m.head_norm, c.eps)).collect()
    }

    /// Up to `most` drafts after `next`, the token about to run, from the MTP block (each the largest of its logits, a
    /// tie to the lower token; its own state read in place of the model's for the one after). The state is left as it
    /// was.
    pub fn mtp_drafts(&mut self, next: u32, most: usize) -> Vec<u32> {
        if self.state.len == 0 || most == 0 {
            return vec![];
        }
        let (len, nk, nv, ni) = (self.state.mtp_len, self.state.mtp_keys.len(), self.state.mtp_values.len(), self.state.mtp_ikeys.len());
        let (mut h, mut tok) = (self.state.last_h.clone(), next);
        let mut out = vec![];
        for _ in 0..most {
            let row = self.mtp_run(&[(h, tok)]).pop().unwrap();
            let logits = many(&self.prod.clone(), &self.output, std::slice::from_ref(&row)).pop().unwrap();
            tok = crate::copydraft::pick(&logits);
            out.push(tok);
            h = row;
        }
        let st = &mut self.state;
        st.mtp_len = len;
        st.mtp_keys.truncate(nk);
        st.mtp_values.truncate(nv);
        st.mtp_ikeys.truncate(ni);
        out
    }

    /// What the model keeps now, to go back to (a draft refused).
    pub fn snapshot(&self) -> State {
        self.state.clone()
    }

    /// Goes back to a state `snapshot` gave: the exact state it was.
    pub fn restore(&mut self, s: State) {
        if self.record {
            self.picks.truncate(s.len);
            self.kept.truncate(s.len);
        }
        self.state = s;
    }

    /// Runs `tokens` as the next positions, all of them as one batch, and gives each position's logits. A batch gives
    /// every position the bits of a single step (`tests.rs`), whatever its length.
    pub fn run(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let c = self.cfg.clone();
        let n = tokens.len();
        let start = self.state.len;
        let mut s: Vec<[Vec<f32>; 3]> = tokens
            .iter()
            .map(|&t| {
                let mut row = vec![0f32; c.width];
                self.embd.row(t as usize, &mut row);
                [row.clone(), row.clone(), row]
            })
            .collect();
        let mut picks_here: Vec<Vec<Picks>> = vec![vec![]; n];
        let mut kept_here: Vec<Vec<Vec<u32>>> = vec![vec![]; n];
        let prod = self.prod.clone();
        let prod = &prod;
        let mut counts = std::mem::take(&mut self.counts);
        let mut moe_at = 0;
        for (il, l) in self.layers.iter().enumerate() {
            let cur: Vec<Vec<f32>> = s.iter().map(|s| l.attn_s.read(s, &l.attn_norm, c.eps)).collect();
            let routed: Option<Vec<Vec<f32>>> = match &l.ffn {
                Ffn::Moe { read, pre_norm, .. } => Some(s.iter().map(|s| rmsnorm(&combine(read, s), pre_norm, c.eps)).collect()),
                _ => None,
            };
            let u = match &l.mix {
                Mix::Gdp(g) => gdp(prod, &c, g, &cur, &mut self.state.conv[il], &mut self.state.ssm[il]),
                Mix::Attn(a) => {
                    let (u, kept, ties) = attention(prod, &c, a, &cur, start, &mut self.state.keys[il], &mut self.state.values[il], &mut self.state.ikeys[il]);
                    self.ties += ties;
                    kept.into_iter().enumerate().for_each(|(t, k)| kept_here[t].push(k));
                    u
                }
            };
            s.iter_mut().zip(&u).for_each(|(s, u)| l.attn_s.write(s, u));
            let Some(fs) = &l.ffn_s else { continue };
            let h: Vec<Vec<f32>> = s.iter().map(|s| fs.read(s, &l.ffn_norm, c.eps)).collect();
            let f = match &l.ffn {
                Ffn::None => unreachable!(),
                Ffn::Dense { up, down } => relu2_ffn(prod, up, down, &h),
                Ffn::Moe { router, bias, down, up, routed_norm, up_exps, down_exps, sh_up, sh_down, .. } => {
                    let w = MoeW { router, bias, down, up, routed_norm, up_exps, down_exps, sh_up, sh_down };
                    let (out, picks) = moe(prod, &c, &h, routed.as_ref().unwrap(), &w, Some(&mut counts[moe_at * c.experts..(moe_at + 1) * c.experts]));
                    moe_at += 1;
                    picks.into_iter().enumerate().for_each(|(t, p)| picks_here[t].push(p));
                    out
                }
            };
            s.iter_mut().zip(&f).for_each(|(s, f)| fs.write(s, f));
        }
        self.counts = counts;
        self.state.len += n;
        if self.record {
            self.picks.extend(picks_here);
            self.kept.extend(kept_here);
        }
        let normed: Vec<Vec<f32>> = s.iter().map(|s| rmsnorm(&combine(&self.head_read, s), &self.out_norm, c.eps)).collect();
        if self.mtp_on {
            // The block's own positions for these: (the state before, the token) of every one past the first.
            let pairs: Vec<(Vec<f32>, u32)> = (0..n).filter(|&t| start + t >= 1).map(|t| (if t == 0 { self.state.last_h.clone() } else { normed[t - 1].clone() }, tokens[t])).collect();
            if !pairs.is_empty() {
                self.mtp_run(&pairs);
            }
            self.state.last_h = normed[n - 1].clone();
        }
        many(prod, &self.output, &normed)
    }
}

/// A MoE feed-forward's weights.
struct MoeW<'a> {
    router: &'a Mat,
    bias: &'a [f32],
    down: &'a Mat,
    up: &'a Mat,
    routed_norm: &'a [f32],
    up_exps: &'a Mat,
    down_exps: &'a Mat,
    sh_up: &'a Mat,
    sh_down: &'a Mat,
}

/// The MoE feed-forward of a batch (llama.cpp's build_moe): the router and the latent from `routed`, the picked experts
/// in the latent, their sum normed and projected back, plus the shared expert of `h`. Gives each position's output and
/// picks; `counts`, where given, the experts' counts of picks.
fn moe(prod: &Products, c: &Config, h: &[Vec<f32>], routed: &[Vec<f32>], w: &MoeW, mut counts: Option<&mut [u64]>) -> (Vec<Vec<f32>>, Vec<Picks>) {
    let n = h.len();
    let logits = many(prod, w.router, routed);
    let picks: Vec<Picks> = logits.iter().map(|lg| crate::glm4lite::pick(lg, w.bias, c.used, c.norm_w, c.scale)).collect();
    let z = many(prod, w.down, routed);
    let mut outs: Vec<Vec<Vec<f32>>> = vec![vec![vec![]; c.used]; n];
    let mut jobs = vec![];
    let mut whos = vec![];
    for e in 0..c.experts {
        let who: Vec<(usize, usize)> = picks.iter().enumerate().flat_map(|(t, p)| p.ids.iter().position(|&i| i as usize == e).map(|k| (t, k))).collect();
        if who.is_empty() {
            continue;
        }
        if let Some(counts) = counts.as_deref_mut() {
            counts[e] += who.len() as u64;
        }
        jobs.push((vec![w.up_exps.rows(e * c.ff_exp, c.ff_exp), w.down_exps.rows(e * c.latent, c.latent)], who.iter().map(|&(t, _)| z[t].clone()).collect::<Vec<_>>()));
        whos.push(who);
    }
    // The experts of VRAM on the GPU while the CPU computes the others (litegpu::Products::experts).
    for (who, out) in whos.into_iter().zip(prod.experts(&jobs, Act::Relu2)) {
        for ((t, k), o) in who.into_iter().zip(out) {
            outs[t][k] = o;
        }
    }
    let lat: Vec<Vec<f32>> = picks
        .iter()
        .enumerate()
        .map(|(t, p)| {
            let mut acc: Vec<f32> = outs[t][0].iter().map(|v| v * p.weights[0]).collect();
            for k in 1..c.used {
                acc.iter_mut().zip(&outs[t][k]).for_each(|(a, v)| *a += v * p.weights[k]);
            }
            rmsnorm(&acc, w.routed_norm, c.eps)
        })
        .collect();
    let shared = relu2_ffn(prod, w.sh_up, w.sh_down, h);
    let back = many(prod, w.up, &lat);
    (shared.iter().zip(&back).map(|(s, b)| s.iter().zip(b).map(|(s, b)| s + b).collect()).collect(), picks)
}

/// W xs[i] for every i, where `p` says.
fn many(p: &Products, w: &Mat, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    p.many(w, xs)
}

/// relu(16 tanh(v / 16))^2, as llama.cpp's build_relu_clamp then ggml_sqr.
pub fn relu2(v: f32) -> f32 {
    let r = (16.0 * (v * (1.0 / 16.0)).tanh()).max(0.0);
    r * r
}

/// down(relu2(up h)) for each h.
fn relu2_ffn(p: &Products, up: &Mat, down: &Mat, h: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let act: Vec<Vec<f32>> = many(p, up, h).into_iter().map(|u| u.into_iter().map(relu2).collect()).collect();
    many(p, down, &act)
}

/// ggml's softplus: v where v > 20, else log1p(exp(v)).
pub fn softplus(v: f32) -> f32 {
    if v > 20.0 {
        v
    } else {
        v.exp().ln_1p()
    }
}

/// x / sqrt(sum x^2 + 1e-6), as llama.cpp's build_gdn_l2_norm: rms_norm with eps 1e-6 / n, times 1 / sqrt(n).
pub fn l2norm(x: &[f32]) -> Vec<f32> {
    let n = x.len() as f32;
    let scale = 1.0 / (dot16(x, x) / n + 1e-6 / n).sqrt();
    let after = 1.0 / n.sqrt();
    x.iter().map(|v| (v * scale) * after).collect()
}

/// LayerNorm with weights and bias, in the module's order.
pub fn layernorm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let ones = vec![1f32; x.len()];
    let mean = dot16(x, &ones) / n;
    let y: Vec<f32> = x.iter().map(|v| v - mean).collect();
    let scale = 1.0 / (dot16(&y, &y) / n + eps).sqrt();
    y.iter().zip(w).zip(b).map(|((y, w), b)| (y * scale) * w + b).collect()
}

/// The GDP mixer of every position of a batch, in order, carrying `conv` (the last inputs) and `ssm` (the heads'
/// states, each column of S a row of `state` values) from position to position. The convolution, the norms, beta and
/// the decay first, for every position (none of them reads the state); then the recurrence, on the GPU where the
/// device fuses fma (`kernels::GDP`, the CPU's bits there) and on the CPU otherwise.
fn gdp(p: &Products, c: &Config, g: &Gdp, x: &[Vec<f32>], conv: &mut [f32], ssm: &mut [f32]) -> Vec<Vec<f32>> {
    let (h, d, v, r) = (c.gdp_heads, c.state, c.v_dim, c.updates);
    let ch = c.channels();
    let n = x.len();
    let (q, k, vv) = (many(p, &g.q, x), many(p, &g.k, x), many(p, &g.v, x));
    let (alpha, beta, gate) = (many(p, &g.alpha, x), many(p, &g.beta, x), many(p, &g.gate, x));
    let scale = 1.0 / (d as f32).sqrt();
    // The recurrence's inputs, laid out as kernels::GDP takes them.
    let (mut qs, mut ks, mut vs, mut bs, mut decays) = (Vec::with_capacity(n * h * d), Vec::with_capacity(n * r * h * d), Vec::with_capacity(n * r * h * v), Vec::with_capacity(n * r * h), Vec::with_capacity(n * h));
    for t in 0..n {
        let qkv: Vec<f32> = q[t].iter().chain(&k[t]).chain(&vv[t]).copied().collect();
        // The convolution: the 3 inputs before, oldest first, then this one.
        let mut mixed = vec![0f32; ch];
        for (cc, m) in mixed.iter_mut().enumerate() {
            let w = &g.conv[cc * c.conv..(cc + 1) * c.conv];
            let mut acc = 0f32;
            for i0 in 0..c.conv - 1 {
                acc = conv[i0 * ch + cc].mul_add(w[i0], acc);
            }
            acc = qkv[cc].mul_add(w[c.conv - 1], acc);
            *m = silu(acc);
        }
        conv.copy_within(ch.., 0);
        conv[(c.conv - 2) * ch..].copy_from_slice(&qkv);
        for hd in 0..h {
            qs.extend(l2norm(&mixed[hd * d..(hd + 1) * d]));
            let gg = softplus(alpha[t][hd] + g.dt[hd]) * g.a[hd];
            let gg = match c.decay_min {
                Some(lo) if lo < 0.0 => gg.clamp(lo, 0.0),
                _ => gg,
            };
            decays.push(gg.exp());
        }
        for u in 0..r {
            for hd in 0..h {
                ks.extend(l2norm(&mixed[h * d + (u * h + hd) * d..h * d + (u * h + hd + 1) * d]));
                vs.extend_from_slice(&mixed[h * d * (1 + r) + (u * h + hd) * v..h * d * (1 + r) + (u * h + hd + 1) * v]);
                bs.push(sigmoid(beta[t][u * h + hd]));
            }
        }
    }
    let out: Vec<f32> = match p.gpu().filter(|g| g.fused && d == 128 && v == 64 && r == 3) {
        Some(gpu) => kernels::gdp(gpu, h, n, &qs, &ks, &vs, &bs, &decays, ssm),
        None => {
            let mut out = vec![0f32; n * h * v];
            let mut delta = vec![0f32; v];
            for t in 0..n {
                for hd in 0..h {
                    let s = &mut ssm[hd * v * d..(hd + 1) * v * d];
                    let decay = decays[t * h + hd];
                    s.iter_mut().for_each(|x| *x *= decay);
                    for u in 0..r {
                        let kk = &ks[((t * r + u) * h + hd) * d..((t * r + u) * h + hd + 1) * d];
                        let vsl = &vs[((t * r + u) * h + hd) * v..((t * r + u) * h + hd + 1) * v];
                        let b = bs[(t * r + u) * h + hd];
                        for j in 0..v {
                            delta[j] = (vsl[j] - dot16(&s[j * d..(j + 1) * d], kk)) * b;
                        }
                        for j in 0..v {
                            let col = &mut s[j * d..(j + 1) * d];
                            col.iter_mut().zip(kk).for_each(|(sv, kv)| *sv = kv.mul_add(delta[j], *sv));
                        }
                    }
                    let qh = &qs[(t * h + hd) * d..(t * h + hd + 1) * d];
                    for j in 0..v {
                        out[(t * h + hd) * v + j] = dot16(&s[j * d..(j + 1) * d], qh) * scale;
                    }
                }
            }
            out
        }
    };
    let outs: Vec<Vec<f32>> = (0..n)
        .map(|t| {
            let gated: Vec<f32> = out[t * h * v..(t + 1) * h * v].iter().zip(&gate[t]).map(|(o, g)| o * silu(*g)).collect();
            (0..h).flat_map(|hd| rmsnorm(&gated[hd * v..(hd + 1) * v], &g.norm[hd * v..(hd + 1) * v], c.eps)).collect()
        })
        .collect();
    many(p, &g.o, &outs)
}

/// The positions ggml's CPU top_k keeps of `score` (ggml-cpu ops.cpp, ggml_compute_forward_top_k_f32): std::partial_sort
/// of the indices, a greater score first, as libstdc++ does it: a heap of the first k (std::__make_heap), then each
/// later index taking the heap's top (its least) only where its score is strictly greater (std::__heap_select). Which of
/// equal scores stay is the heap's doing, so this copies it rather than a rule of index order: the indexer's ReLU makes
/// exact ties (scores of 0) common. Sorted ascending, as llama.cpp's attention takes them.
pub fn top_k_set(score: &[f32], k: usize) -> Vec<u32> {
    let comp = |a: u32, b: u32| score[a as usize] > score[b as usize];
    let mut heap: Vec<u32> = (0..k as u32).collect();
    let push = |h: &mut [u32], mut hole: usize, top: usize, value: u32| {
        let mut parent = hole.wrapping_sub(1) / 2;
        while hole > top && comp(h[parent], value) {
            h[hole] = h[parent];
            hole = parent;
            parent = hole.wrapping_sub(1) / 2;
        }
        h[hole] = value;
    };
    let adjust = |h: &mut [u32], mut hole: usize, len: usize, value: u32| {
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
        push(h, hole, top, value);
    };
    if k >= 2 {
        let mut parent = (k - 2) / 2;
        loop {
            let v = heap[parent];
            adjust(&mut heap, parent, k, v);
            if parent == 0 {
                break;
            }
            parent -= 1;
        }
    }
    for i in k..score.len() {
        if comp(i as u32, heap[0]) {
            adjust(&mut heap, 0, k, i as u32);
        }
    }
    heap.sort_unstable();
    heap
}

/// The attention mixer of every position of a batch, its keys, values and indexer keys added to the block's; each
/// position's kept positions beside its output.
fn attention(p: &Products, c: &Config, a: &Attn, x: &[Vec<f32>], start: usize, keys: &mut Vec<f32>, values: &mut Vec<f32>, ikeys: &mut Vec<f32>) -> (Vec<Vec<f32>>, Vec<Vec<u32>>, usize) {
    let (hd, n) = (c.head_dim, x.len());
    let q = many(p, &a.q, x);
    many(p, &a.k, x).into_iter().for_each(|k| keys.extend(k));
    many(p, &a.v, x).into_iter().for_each(|v| values.extend(v));
    many(p, &a.ik, x).into_iter().for_each(|k| ikeys.extend(layernorm(&k, &a.ik_norm.0, &a.ik_norm.1, c.ln_eps)));
    let seen_max = start + n;
    let (iq, iw): (Vec<Vec<f32>>, Vec<Vec<f32>>) = if seen_max > c.top_k {
        let normed: Vec<Vec<f32>> = x.iter().map(|x| layernorm(x, &a.iq_norm.0, &a.iq_norm.1, c.ln_eps)).collect();
        let w_scale = 1.0 / ((c.idx_dim * c.idx_heads) as f32).sqrt();
        (many(p, &a.iq, &normed), many(p, &a.iproj, x).into_iter().map(|w| w.into_iter().map(|v| v * w_scale).collect::<Vec<f32>>()).collect::<Vec<_>>())
    } else {
        (vec![], vec![])
    };
    let scale = 1.0 / (hd as f32).sqrt();
    let mut outs = Vec::with_capacity(n);
    let mut kept_all = Vec::with_capacity(n);
    let mut ties = 0;
    for t in 0..n {
        let seen = start + t + 1;
        let kept: Vec<u32> = if seen > c.top_k {
            let scores: Vec<f32> = (0..seen)
                .map(|j| {
                    let kj = &ikeys[j * c.idx_dim..(j + 1) * c.idx_dim];
                    let mut sc = 0f32;
                    for h in 0..c.idx_heads {
                        let qk = dot16(&iq[t][h * c.idx_dim..(h + 1) * c.idx_dim], kj);
                        sc = qk.max(0.0).mul_add(iw[t][h], sc);
                    }
                    sc
                })
                .collect();
            let kept = top_k_set(&scores, c.top_k);
            let least = kept.iter().map(|&j| scores[j as usize]).fold(f32::INFINITY, f32::min);
            let mut is_kept = vec![false; seen];
            kept.iter().for_each(|&j| is_kept[j as usize] = true);
            if (0..seen).any(|j| !is_kept[j] && scores[j] == least) {
                ties += 1;
            }
            kept
        } else {
            (0..seen as u32).collect()
        };
        let k_rows: Vec<&[f32]> = kept.iter().map(|&j| &keys[j as usize * hd..(j as usize + 1) * hd]).collect();
        let v_rows: Vec<&[f32]> = kept.iter().map(|&j| &values[j as usize * hd..(j as usize + 1) * hd]).collect();
        let mut out = Vec::with_capacity(c.heads * hd);
        for h in 0..c.heads {
            out.extend(attend_rows(&q[t][h * hd..(h + 1) * hd], &k_rows, &v_rows, scale));
        }
        outs.push(out);
        kept_all.push(kept);
    }
    (many(p, &a.o, &outs), kept_all, ties)
}
