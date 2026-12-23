//! GLM-4.7-Flash (Z.ai, `Glm4MoeLiteForCausalLM`, 30B with 3B active) on the CPU: the file read and checked, and the
//! whole model computed in f32 in a fixed order, a written token and a prompt's batch alike, so that a batch gives each
//! of its positions the bits of a single step. This is the model's exact path and the reference the GPU's kernels
//! (`kernels.rs`) are held to; `lab/glm4lite.py` is its 32-bit reference in Python, and both were held against
//! llama.cpp's CPU backend on a small model of the same shape (`tests.rs`, and the record in
//! `results/glm47-flash.md`).
//!
//! **The file.** llama.cpp converts the model to its `deepseek2` architecture (llama.cpp conversion/glm.py,
//! `Glm4MoeLiteModel`), so a GGUF of it says `general.architecture = deepseek2`; what tells it from DeepSeek's own
//! models is its shape, which `Config::of` checks: 47 layers (and a 48th, the drafting head, where the file carries
//! one: `deepseek2.nextn_predict_layers`), width 2,048, 20 heads, MLA with `q_lora_rank` 768 and `kv_lora_rank` 512,
//! heads of 192 + 64 for the keys and 256 for the values, one dense layer first (10,240 wide) and 46 of 64 experts of
//! 1,536, 4 a token, beside one shared expert, a vocabulary of 154,880. The attention's two matrices that make the
//! heads from the latent are stored apart (`attn_k_b`, `attn_v_b`), as llama.cpp's converter writes them since MLA was
//! absorbed; a file with one `attn_kv_b` is refused.
//!
//! **A layer, as llama.cpp's graph computes it** (src/models/deepseek2.cpp, the MLA branch; src/llama-graph.cpp,
//! `build_moe_ffn`):
//!
//! - h = rmsnorm(x) * attn_norm. q = W_qb (rmsnorm(W_qa h) * q_a_norm), 20 heads of [q_nope 192 | q_pe 64].
//! - kvpe = W_kva h: its first 512 values, rmsnormed and times kv_a_norm, are the latent c; its last 64, rotated by the
//!   position, k_pe. The position's key is [c | k_pe] (576 values) and its value is c: a token keeps 576 values a layer,
//!   2,304 bytes, so 202,752 positions are 21.9 GB in f32 for the 47 layers, 10.9 GB in f16 (`Cache`).
//! - Each head's query is [W_kb q_nope (512) | rope(q_pe) (64)]; its score against a key is their product times
//!   1/sqrt(192 + 64); the softmax's weights sum the values into a latent of 512, and W_vb makes it the head's 256
//!   outputs; W_o takes the 20 heads' 5,120 to the width. x += that.
//! - h = rmsnorm(x) * ffn_norm. Layer 0: down(silu(gate h) * up h). The others: the router's logits W_gate h, their
//!   sigmoids p; the picks are the 4 largest of p + bias (`exp_probs_b`), the bias only picking; their weights are
//!   their p, divided by their sum (the sum held at 6.103515625e-5 or more, as llama.cpp's), times 1.8. The picks'
//!   outputs times their weights are added in the order of the picks, then the shared expert's, then x.
//!
//! **The rotation** is ggml's NORM rope (llama-model.cpp `llama_model_rope_type`: deepseek2 is NORM): pairs (2i, 2i + 1),
//! the angle of pair i at position p is p times base^(-2i/64) by ggml's running product in f32 (ggml-cpu
//! `ggml_rope_cache_init`), base 1,000,000; the config has no scaling (`rope_scaling` null), so no YaRN.
//!
//! **The order of operations**, which the GPU's kernels follow where they must give these bits:
//! - products: `mat.rs` (16 lanes of fused multiply-adds, then a fixed fold), for every packing.
//! - rmsnorm: the sum of squares as `dot16(x, x)`, mean = sum / n, scale = 1 / sqrt(mean + eps), then (x * scale) * w.
//!   ggml's CPU adds the squares in double; the difference is in the last bits of the scale.
//! - a score: `dot16` of the query and the key, times the scale. The softmax: m the largest score; e_j = exp(s_j - m);
//!   their sum in 16 lanes by position (lane l adds e_j for j = l mod 16, in order) and the fold; p_j = e_j / sum.
//! - the latent: value d is the sum over positions in chunks of `CHUNK`, each chunk's sum a chain of fused
//!   multiply-adds p_j c_j[d] in order from zero, the chunks' sums added in order. A GPU kernel can take the chunks
//!   apart and keep the bits.
//! - silu(v) = v / (1 + exp(-v)), sigmoid(v) = 1 / (1 + exp(-v)), as ggml's.
//! - the picks: the 4 largest of p + bias, a tie going to the lower expert (ggml's CPU sorts with std::sort, whose
//!   order among equal scores is not fixed; `Picks` says how close the fourth and fifth came).

pub mod command;
pub mod kernels;
pub mod mat;
pub mod plan;
#[cfg(test)]
pub(crate) mod tests;

use crate::gguf::{self, Gguf};
use crate::litegpu::{Act, Placement, Products};
use mat::{dot16, Bytes, Mat};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Positions of a latent's chunk (see the module's header).
pub const CHUNK: usize = 256;

/// The settings of the model, from its file.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// The layers of the model proper, and those of the drafting head the file carries after them.
    pub layers: usize,
    pub nextn: usize,
    pub width: usize,
    pub heads: usize,
    pub q_rank: usize,
    pub kv_rank: usize,
    pub nope: usize,
    pub rope: usize,
    pub v_dim: usize,
    pub dense: usize,
    pub ff: usize,
    pub ff_exp: usize,
    pub experts: usize,
    pub used: usize,
    pub shared: usize,
    pub scale: f32,
    pub norm_w: bool,
    pub eps: f32,
    pub base: f32,
    pub vocab: usize,
}

/// GLM-4.7-Flash's numbers (zai-org/GLM-4.7-Flash config.json), which `Config::is_glm47_flash` holds a file to.
pub const GLM47_FLASH: Config = Config {
    layers: 47,
    nextn: 1,
    width: 2048,
    heads: 20,
    q_rank: 768,
    kv_rank: 512,
    nope: 192,
    rope: 64,
    v_dim: 256,
    dense: 1,
    ff: 10240,
    ff_exp: 1536,
    experts: 64,
    used: 4,
    shared: 1,
    scale: 1.8,
    norm_w: true,
    eps: 1e-5,
    base: 1_000_000.0,
    vocab: 154_880,
};

const ARCH: &str = "deepseek2";

/// Whether the file at `path` is of llama.cpp's deepseek2 architecture, which this path reads.
pub fn runs(g: &Gguf) -> bool {
    g.strings.get("general.architecture").is_some_and(|a| a == ARCH)
}

impl Config {
    /// The settings of a deepseek2 file, each checked against what this path computes; an error names what is not.
    pub fn of(g: &Gguf) -> Result<Config, String> {
        if !runs(g) {
            return Err(format!("the file's architecture is {:?}, not {ARCH} (GLM-4.7-Flash's, as llama.cpp converts it)", g.strings.get("general.architecture")));
        }
        let int = |k: &str| g.ints.get(&format!("{ARCH}.{k}")).copied();
        let need = |k: &str| int(k).map(|v| v as usize).ok_or_else(|| format!("the file has no {ARCH}.{k}"));
        let float = |k: &str| g.floats.get(&format!("{ARCH}.{k}")).copied();
        let all = need("block_count")?;
        let nextn = int("nextn_predict_layers").unwrap_or(0) as usize;
        let key = need("attention.key_length_mla")?;
        let rope = need("rope.dimension_count")?;
        let vocab = g.tensors.get("output.weight").or_else(|| g.tensors.get("token_embd.weight")).map(|t| t.dims[1] as usize).ok_or("the file has no output.weight")?;
        let c = Config {
            layers: all.checked_sub(nextn).ok_or("more drafting layers than layers")?,
            nextn,
            width: need("embedding_length")?,
            heads: need("attention.head_count")?,
            q_rank: int("attention.q_lora_rank").unwrap_or(0) as usize,
            kv_rank: need("attention.kv_lora_rank")?,
            nope: key.checked_sub(rope).ok_or("a key shorter than its rotated part")?,
            rope,
            v_dim: need("attention.value_length_mla")?,
            dense: int("leading_dense_block_count").unwrap_or(0) as usize,
            ff: need("feed_forward_length")?,
            ff_exp: need("expert_feed_forward_length")?,
            experts: need("expert_count")?,
            used: need("expert_used_count")?,
            shared: int("expert_shared_count").unwrap_or(0) as usize,
            scale: float("expert_weights_scale").unwrap_or(0.0) as f32,
            norm_w: g.bools.get(&format!("{ARCH}.expert_weights_norm")).copied().unwrap_or(false),
            eps: float("attention.layer_norm_rms_epsilon").ok_or("the file has no rms epsilon")? as f32,
            base: float("rope.freq_base").unwrap_or(10000.0) as f32,
            vocab,
        };
        // What this path computes, and what a file of another deepseek2 model would need that it does not.
        let gating = int("expert_gating_func");
        // llama.cpp's own rule for a file that does not say (llama-model.cpp, deepseek2's load_arch_hparams): GLM 4.7
        // Lite's 47 or 48 layers and vocabulary of 154,880 are sigmoid, every other softmax.
        let sigmoid = match gating {
            Some(2) => true,
            Some(_) => false,
            None => (c.layers == 47 || c.layers == 48) && c.vocab == 154_880,
        };
        if !sigmoid {
            return Err(format!("its router's gating is {gating:?}, not sigmoid (2): this path computes GLM-4.7-Flash's router only"));
        }
        if c.q_rank == 0 {
            return Err("its queries have no low rank (attention.q_lora_rank): DeepSeek-V2-Lite's shape, which this path does not compute".into());
        }
        if int("attention.head_count_kv").unwrap_or(1) != 1 {
            return Err("its attention is not stored as MLA's one latent head (attention.head_count_kv is not 1)".into());
        }
        if int("expert_group_count").unwrap_or(1) > 1 {
            return Err("its experts are in groups (expert_group_count), which this path does not pick by".into());
        }
        if g.strings.get(&format!("{ARCH}.rope.scaling.type")).is_some_and(|t| t != "none") || float("rope.scaling.yarn_log_multiplier").is_some() {
            return Err("its rotation is scaled (YaRN), and this path has none: GLM-4.7-Flash's config has rope_scaling null".into());
        }
        if float("attention.temperature_scale").is_some_and(|t| t != 0.0) {
            return Err("its attention has a temperature scale, which this path does not compute".into());
        }
        if c.shared > 1 {
            return Err(format!("{} shared experts; this path computes one", c.shared));
        }
        if c.used == 0 || c.used > c.experts || c.rope % 2 != 0 || c.dense > c.layers {
            return Err(format!("settings that do not fit together: {c:?}"));
        }
        Ok(c)
    }

    /// Whether these are GLM-4.7-Flash's numbers (the drafting head may be in the file or not).
    pub fn is_glm47_flash(&self) -> bool {
        let mut c = self.clone();
        c.nextn = GLM47_FLASH.nextn;
        c == GLM47_FLASH
    }

    /// Values a position keeps a layer: its latent and its rotated key.
    pub fn key_len(&self) -> usize {
        self.kv_rank + self.rope
    }

    /// The scale of a score (llama.cpp's kq_scale with no YaRN: 1 / sqrt(the key's head length before absorption)).
    pub fn kq_scale(&self) -> f32 {
        1.0 / ((self.nope + self.rope) as f32).sqrt()
    }
}

/// The tensors the model proper reads, with the shape each must have (innermost first, as the file stores them).
pub fn shapes(c: &Config) -> Vec<(String, Vec<u64>)> {
    let u = |v: usize| v as u64;
    let mut out = vec![("token_embd.weight".to_string(), vec![u(c.width), u(c.vocab)]), ("output_norm.weight".into(), vec![u(c.width)]), ("output.weight".into(), vec![u(c.width), u(c.vocab)])];
    for il in 0..c.layers {
        let p = |s: &str| format!("blk.{il}.{s}");
        out.extend([
            (p("attn_norm.weight"), vec![u(c.width)]),
            (p("attn_q_a_norm.weight"), vec![u(c.q_rank)]),
            (p("attn_kv_a_norm.weight"), vec![u(c.kv_rank)]),
            (p("attn_q_a.weight"), vec![u(c.width), u(c.q_rank)]),
            (p("attn_q_b.weight"), vec![u(c.q_rank), u(c.heads * (c.nope + c.rope))]),
            (p("attn_kv_a_mqa.weight"), vec![u(c.width), u(c.kv_rank + c.rope)]),
            (p("attn_k_b.weight"), vec![u(c.nope), u(c.kv_rank), u(c.heads)]),
            (p("attn_v_b.weight"), vec![u(c.kv_rank), u(c.v_dim), u(c.heads)]),
            (p("attn_output.weight"), vec![u(c.heads * c.v_dim), u(c.width)]),
            (p("ffn_norm.weight"), vec![u(c.width)]),
        ]);
        if il < c.dense {
            out.extend([(p("ffn_gate.weight"), vec![u(c.width), u(c.ff)]), (p("ffn_up.weight"), vec![u(c.width), u(c.ff)]), (p("ffn_down.weight"), vec![u(c.ff), u(c.width)])]);
        } else {
            out.extend([
                (p("ffn_gate_inp.weight"), vec![u(c.width), u(c.experts)]),
                (p("exp_probs_b.bias"), vec![u(c.experts)]),
                (p("ffn_gate_exps.weight"), vec![u(c.width), u(c.ff_exp), u(c.experts)]),
                (p("ffn_up_exps.weight"), vec![u(c.width), u(c.ff_exp), u(c.experts)]),
                (p("ffn_down_exps.weight"), vec![u(c.ff_exp), u(c.width), u(c.experts)]),
            ]);
            if c.shared == 1 {
                out.extend([(p("ffn_gate_shexp.weight"), vec![u(c.width), u(c.ff_exp)]), (p("ffn_up_shexp.weight"), vec![u(c.width), u(c.ff_exp)]), (p("ffn_down_shexp.weight"), vec![u(c.ff_exp), u(c.width)])]);
            }
        }
    }
    out
}

/// A layer's experts: one tensor a matrix, the experts one after another.
struct Experts {
    gate: Mat,
    up: Mat,
    down: Mat,
    ff: usize,
    width: usize,
}

impl Experts {
    fn of(&self, e: usize) -> [Mat; 3] {
        [self.gate.rows(e * self.ff, self.ff), self.up.rows(e * self.ff, self.ff), self.down.rows(e * self.width, self.width)]
    }
}

enum Ffn {
    Dense { gate: Mat, up: Mat, down: Mat },
    Moe { router: Mat, bias: Vec<f32>, experts: Experts, shared: Option<[Mat; 3]> },
}

struct Layer {
    attn_norm: Vec<f32>,
    q_a_norm: Vec<f32>,
    kv_a_norm: Vec<f32>,
    q_a: Mat,
    q_b: Mat,
    kv_a: Mat,
    k_b: Vec<Mat>,
    v_b: Vec<Mat>,
    o: Mat,
    ffn_norm: Vec<f32>,
    ffn: Ffn,
}

/// The keys of every position so far, a layer at a time: [latent | rotated key], `Config::key_len` values each.
pub struct Cache {
    pub layers: Vec<Vec<f32>>,
    pub len: usize,
}

/// One position's picks in one layer, and how far the last pick stood above the first left out (`margin`: 0 is a tie
/// that the lower expert won).
#[derive(Clone, Debug, PartialEq)]
pub struct Picks {
    pub ids: Vec<u32>,
    pub weights: Vec<f32>,
    pub margin: f32,
}

/// The model on the CPU.
pub struct Glm {
    pub cfg: Config,
    embd: Mat,
    out_norm: Vec<f32>,
    output: Mat,
    layers: Vec<Layer>,
    pub cache: Cache,
    /// Every layer's picks of every position run so far, when `record` is set (the gates compare them).
    pub picks: Vec<Vec<Picks>>,
    pub record: bool,
    /// Where the products run (`litegpu`): the exact path's order by default.
    pub prod: Products,
    /// Every expert's picks so far, layer by layer (the tiers' counts).
    pub counts: Vec<u64>,
    /// The drafting block, where the file has one, and whether drafts come from it (`use_mtp`); then every position's
    /// final normed state (`hs`, llama.cpp's h_nextn), which the block reads.
    pub mtp: Option<GlmMtp>,
    pub mtp_on: bool,
    hs: Vec<Vec<f32>>,
    _files: Vec<Arc<Bytes>>,
}

/// GLM-4.7-Flash's MTP block (llama.cpp's llama_model_deepseek2::graph_mtp): at position p it reads the model's final
/// state of position p - 1 and the token at p (each RMS-normed, then joined and projected), runs a layer of the model's
/// kind on a cache of its own, and gives the next token's logits from its state normed again; that state stands for
/// the model's in the next draft. Its drafts are checked by the model as every draft is: they change how many passes a
/// text takes, never the text.
pub struct GlmMtp {
    layer: Layer,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: Mat,
    head_norm: Vec<f32>,
    head: Option<Mat>,
    embd: Option<Mat>,
    /// The block's keys, of positions 1 on (position p at p - 1).
    keys: Vec<f32>,
    len: usize,
}

impl GlmMtp {
    /// The bits of the block's keys (the tests compare caches).
    #[cfg(test)]
    pub fn keys_bits(&self) -> Vec<u32> {
        self.keys.iter().map(|v| v.to_bits()).collect()
    }
}

impl Glm {
    /// The model in `path` (any file of a split one), its weights mapped, not read.
    pub fn open(path: &Path) -> Result<Glm, String> {
        let g = gguf::read(path).map_err(|e| e.to_string())?;
        Glm::from(&g)
    }

    pub fn from(g: &Gguf) -> Result<Glm, String> {
        let cfg = Config::of(g)?;
        for (name, dims) in shapes(&cfg) {
            let t = g.tensors.get(&name).ok_or_else(|| {
                if name.contains("attn_k_b") && g.tensors.contains_key(&name.replace("attn_k_b", "attn_kv_b")) {
                    format!("{name} is missing: the file has attn_kv_b, as llama.cpp's converter wrote MLA before it was absorbed; convert the model again")
                } else {
                    format!("the file has no {name}")
                }
            })?;
            if t.dims != dims {
                return Err(format!("{name} is {:?}, not {dims:?}", t.dims));
            }
            if !mat::readable(t.typ) {
                return Err(format!("{name} is {}, which this path does not read", gguf::type_name(t.typ)));
            }
        }
        let mut files: HashMap<PathBuf, Arc<Bytes>> = HashMap::new();
        for t in g.tensors.values() {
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
        let c = &cfg;
        let layer = |il: usize| -> Result<Layer, String> {
            let p = |s: &str| format!("blk.{il}.{s}");
            let k_b = mat(&p("attn_k_b.weight"))?;
            let v_b = mat(&p("attn_v_b.weight"))?;
            let ffn = if il < c.dense {
                Ffn::Dense { gate: mat(&p("ffn_gate.weight"))?, up: mat(&p("ffn_up.weight"))?, down: mat(&p("ffn_down.weight"))? }
            } else {
                Ffn::Moe {
                    router: mat(&p("ffn_gate_inp.weight"))?,
                    bias: vec(&p("exp_probs_b.bias"))?,
                    experts: Experts { gate: mat(&p("ffn_gate_exps.weight"))?, up: mat(&p("ffn_up_exps.weight"))?, down: mat(&p("ffn_down_exps.weight"))?, ff: c.ff_exp, width: c.width },
                    shared: if c.shared == 1 { Some([mat(&p("ffn_gate_shexp.weight"))?, mat(&p("ffn_up_shexp.weight"))?, mat(&p("ffn_down_shexp.weight"))?]) } else { None },
                }
            };
            Ok(Layer {
                attn_norm: vec(&p("attn_norm.weight"))?,
                q_a_norm: vec(&p("attn_q_a_norm.weight"))?,
                kv_a_norm: vec(&p("attn_kv_a_norm.weight"))?,
                q_a: mat(&p("attn_q_a.weight"))?,
                q_b: mat(&p("attn_q_b.weight"))?,
                kv_a: mat(&p("attn_kv_a_mqa.weight"))?,
                k_b: (0..c.heads).map(|h| k_b.rows(h * c.kv_rank, c.kv_rank)).collect(),
                v_b: (0..c.heads).map(|h| v_b.rows(h * c.v_dim, c.v_dim)).collect(),
                o: mat(&p("attn_output.weight"))?,
                ffn_norm: vec(&p("ffn_norm.weight"))?,
                ffn,
            })
        };
        let layers = (0..c.layers).map(layer).collect::<Result<Vec<_>, _>>()?;
        // The drafting block, where the file has one (MTP: llama.cpp's graph_mtp), mapped and not used until `use_mtp`.
        let mtp = if c.nextn == 1 && g.tensors.contains_key(&format!("blk.{}.nextn.eh_proj.weight", c.layers)) {
            let p = |s: &str| format!("blk.{}.{s}", c.layers);
            let opt = |s: &str| if g.tensors.contains_key(&p(s)) { mat(&p(s)).map(Some) } else { Ok(None) };
            Some(GlmMtp {
                layer: layer(c.layers)?,
                enorm: vec(&p("nextn.enorm.weight"))?,
                hnorm: vec(&p("nextn.hnorm.weight"))?,
                eh_proj: mat(&p("nextn.eh_proj.weight"))?,
                head_norm: if g.tensors.contains_key(&p("nextn.shared_head_norm.weight")) { vec(&p("nextn.shared_head_norm.weight"))? } else { vec("output_norm.weight")? },
                head: opt("nextn.shared_head_head.weight")?,
                embd: opt("nextn.embed_tokens.weight")?,
                keys: vec![],
                len: 0,
            })
        } else {
            None
        };
        Ok(Glm {
            embd: mat("token_embd.weight")?,
            out_norm: vec("output_norm.weight")?,
            output: mat("output.weight")?,
            layers,
            cache: Cache { layers: vec![vec![]; c.layers], len: 0 },
            picks: vec![],
            record: false,
            prod: Products::Exact,
            counts: vec![0; c.layers.saturating_sub(c.dense) * c.experts],
            mtp,
            mtp_on: false,
            hs: vec![],
            _files: files.into_values().collect(),
            cfg,
        })
    }

    /// The model's matrices other than the routed experts (what the GPU holds first), and every routed expert's three.
    pub fn matrices(&self) -> (Vec<Mat>, Vec<Vec<Mat>>) {
        let mut fixed = vec![self.output.clone()];
        let mut experts = vec![];
        for l in &self.layers {
            fixed.extend([l.q_a.clone(), l.q_b.clone(), l.kv_a.clone(), l.o.clone()]);
            fixed.extend(l.v_b.iter().cloned());
            match &l.ffn {
                Ffn::Dense { gate, up, down } => fixed.extend([gate.clone(), up.clone(), down.clone()]),
                Ffn::Moe { router, experts: ex, shared, .. } => {
                    fixed.push(router.clone());
                    if let Some(s) = shared {
                        fixed.extend(s.iter().cloned());
                    }
                    experts.extend((0..ex.gate.rows / ex.ff).map(|e| ex.of(e).to_vec()));
                }
            }
        }
        (fixed, experts)
    }

    /// Runs the products on `prod` from now on; with a GPU, its fixed matrices go to VRAM first and the experts to the
    /// tiers by `place` (`ram` bytes for RAM's). Gives the placement, for the moves between requests.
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
        self.cache.layers.iter_mut().for_each(Vec::clear);
        self.cache.len = 0;
        self.picks.clear();
        self.hs.clear();
        if let Some(m) = &mut self.mtp {
            (m.keys.clear(), m.len = 0);
        }
    }

    /// Goes back to `len` positions (a draft refused): the keys past it are dropped. Exact: the model keeps nothing else.
    pub fn back(&mut self, len: usize) {
        assert!(len <= self.cache.len);
        let k = self.cfg.key_len();
        self.cache.layers.iter_mut().for_each(|l| l.truncate(len * k));
        self.cache.len = len;
        if self.record {
            self.picks.truncate(len);
        }
        if self.mtp_on {
            self.hs.truncate(len);
            let m = self.mtp.as_mut().unwrap();
            m.len = m.len.min(len.saturating_sub(1));
            m.keys.truncate(m.len * k);
        }
    }

    /// Drafts from the MTP block from now on (`propose`), its cache kept beside the model's; an error where the file has
    /// no drafting block. Every position from now on is run by the block too: start it on an empty model.
    pub fn use_mtp(&mut self) -> Result<(), String> {
        if self.mtp.is_none() {
            return Err("the file has no drafting block (deepseek2.nextn_predict_layers with blk.N.nextn.*)".into());
        }
        self.reset();
        self.mtp_on = true;
        Ok(())
    }

    /// The MTP block over `pairs` (the model's state before each position, and its token), in place of positions
    /// `pos0`...: gives the block's normed states, and leaves its keys in its cache.
    fn mtp_run(&mut self, pairs: &[(Vec<f32>, u32)], pos0: usize) -> Vec<Vec<f32>> {
        let c = self.cfg.clone();
        let prod = self.prod.clone();
        let m = self.mtp.as_mut().unwrap();
        let mut x: Vec<Vec<f32>> = pairs
            .iter()
            .map(|(h, t)| {
                let mut e = vec![0f32; c.width];
                m.embd.as_ref().unwrap_or(&self.embd).row(*t as usize, &mut e);
                let mut joined = rmsnorm(&e, &m.enorm, c.eps);
                joined.extend(rmsnorm(h, &m.hnorm, c.eps));
                joined
            })
            .collect();
        x = many(&prod, &m.eh_proj, &x);
        let start = m.len;
        block(&c, &m.layer, &prod, &mut m.keys, start, pos0, &mut x, None);
        m.len += pairs.len();
        x.iter().map(|x| rmsnorm(x, &m.head_norm, c.eps)).collect()
    }

    /// Up to `most` drafts after `next`, the token about to run, from the MTP block: each the largest of the block's
    /// logits (a tie to the lower token), the block's own state read in place of the model's for the one after. The
    /// block's cache is left as it was.
    pub fn mtp_drafts(&mut self, next: u32, most: usize) -> Vec<u32> {
        let p = self.cache.len;
        if p == 0 || most == 0 {
            return vec![];
        }
        let k = self.cfg.key_len();
        let before = self.mtp.as_ref().unwrap().len;
        let (mut h, mut tok) = (self.hs[p - 1].clone(), next);
        let mut out = vec![];
        for i in 0..most {
            let row = self.mtp_run(&[(h, tok)], p + i).pop().unwrap();
            let head = self.mtp.as_ref().unwrap().head.clone().unwrap_or_else(|| self.output.clone());
            let logits = many(&self.prod.clone(), &head, std::slice::from_ref(&row)).pop().unwrap();
            tok = crate::copydraft::pick(&logits);
            out.push(tok);
            h = row;
        }
        let m = self.mtp.as_mut().unwrap();
        m.len = before;
        m.keys.truncate(before * k);
        out
    }

    /// Runs `tokens` as the next positions, all of them as one batch, and gives each position's logits. A batch gives
    /// every position the bits of a single step (`tests.rs`), whatever its length.
    pub fn run(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
        let c = self.cfg.clone();
        let n = tokens.len();
        let start = self.cache.len;
        let mut x: Vec<Vec<f32>> = tokens.iter().map(|&t| {
            let mut row = vec![0f32; c.width];
            self.embd.row(t as usize, &mut row);
            row
        }).collect();
        let mut picks_here: Vec<Vec<Picks>> = vec![vec![]; n];
        let prod = self.prod.clone();
        let prod = &prod;
        let mut counts = std::mem::take(&mut self.counts);
        for (il, l) in self.layers.iter().enumerate() {
            let at = il.checked_sub(c.dense).map(|m| m * c.experts);
            let here = block(&c, l, prod, &mut self.cache.layers[il], start, start, &mut x, at.map(|a| &mut counts[a..a + c.experts]));
            here.into_iter().enumerate().for_each(|(t, p)| picks_here[t].push(p));
        }
        self.counts = counts;
        self.cache.len += n;
        if self.record {
            self.picks.extend(picks_here);
        }
        let normed: Vec<Vec<f32>> = x.iter().map(|x| rmsnorm(x, &self.out_norm, c.eps)).collect();
        if self.mtp_on {
            // The block's own positions for these: (the state before, the token) of every one past the first.
            let pairs: Vec<(Vec<f32>, u32)> = (0..n).filter(|&t| start + t >= 1).map(|t| (if t == 0 { self.hs[start - 1].clone() } else { normed[t - 1].clone() }, tokens[t])).collect();
            if !pairs.is_empty() {
                let pos0 = start.max(1);
                self.mtp_run(&pairs, pos0);
            }
            self.hs.extend(normed.iter().cloned());
        }
        many(prod, &self.output, &normed)
    }
}

/// One layer over a batch of positions, in place on `x`: MLA attention over `keys` (the layer's cache, `start` positions
/// in it before the batch; the batch's rope positions from `pos0`), then the feed-forward. Gives each position's picks
/// (none for a dense layer); `counts`, where given, the layer's experts' counts of picks. The MTP block (`GlmMtp`) is a
/// layer of the same kind on a cache of its own.
fn block(c: &Config, l: &Layer, prod: &Products, keys: &mut Vec<f32>, start: usize, pos0: usize, x: &mut [Vec<f32>], mut counts: Option<&mut [u64]>) -> Vec<Picks> {
    let n = x.len();
    let rope = Rope::new(c.rope, c.base);
    let mut here = vec![];
    // Attention.
    let h: Vec<Vec<f32>> = x.iter().map(|x| rmsnorm(x, &l.attn_norm, c.eps)).collect();
    let qa = many(prod, &l.q_a, &h);
    let qa: Vec<Vec<f32>> = qa.iter().map(|v| rmsnorm(v, &l.q_a_norm, c.eps)).collect();
    let q = many(prod, &l.q_b, &qa);
    let kvpe = many(prod, &l.kv_a, &h);
    for (t, kv) in kvpe.iter().enumerate() {
        let mut row = rmsnorm(&kv[..c.kv_rank], &l.kv_a_norm, c.eps);
        let mut pe = kv[c.kv_rank..].to_vec();
        rope.rotate(&mut pe, pos0 + t);
        row.extend(pe);
        keys.extend(row);
    }
    let kl = c.key_len();
    let qk = c.nope + c.rope;
    let mut heads_out: Vec<Vec<f32>> = vec![vec![0f32; c.heads * c.v_dim]; n];
    // The heads on threads of their own: each head's numbers are computed as alone, so their bits do not depend
    // on how many threads there are.
    let keys: &[f32] = keys;
    let per_head: Vec<Vec<Vec<f32>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..c.heads)
            .map(|hd| {
                let (q, rope, l, c) = (&q, &rope, l, &c);
                let prod = prod;
                scope.spawn(move || {
                    // The head's absorbed queries, a matrix product over the batch.
                    let nopes: Vec<Vec<f32>> = q.iter().map(|q| q[hd * qk..hd * qk + c.nope].to_vec()).collect();
                    let absorbed = many(prod, &l.k_b[hd], &nopes);
                    let mut lat: Vec<Vec<f32>> = Vec::with_capacity(n);
                    for t in 0..n {
                        let mut query = absorbed[t].clone();
                        let mut pe = q[t][hd * qk + c.nope..(hd + 1) * qk].to_vec();
                        rope.rotate(&mut pe, pos0 + t);
                        query.extend(pe);
                        lat.push(attend(&query, &keys[..(start + t + 1) * kl], kl, c.kv_rank, c.kq_scale()));
                    }
                    many(prod, &l.v_b[hd], &lat)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (hd, o) in per_head.iter().enumerate() {
        for t in 0..n {
            heads_out[t][hd * c.v_dim..(hd + 1) * c.v_dim].copy_from_slice(&o[t]);
        }
    }
    let attn = many(prod, &l.o, &heads_out);
    for (x, a) in x.iter_mut().zip(&attn) {
        x.iter_mut().zip(a).for_each(|(x, a)| *x = a + *x);
    }
    // The feed-forward.
    let h: Vec<Vec<f32>> = x.iter().map(|x| rmsnorm(x, &l.ffn_norm, c.eps)).collect();
    let f: Vec<Vec<f32>> = match &l.ffn {
        Ffn::Dense { gate, up, down } => swiglu(prod, gate, up, down, &h),
        Ffn::Moe { router, bias, experts, shared } => {
            let logits = many(prod, router, &h);
            let picks: Vec<Picks> = logits.iter().map(|lg| pick(lg, bias, c.used, c.norm_w, c.scale)).collect();
            // Each expert once over the positions that picked it (a prompt's batch computes each picked expert
            // once); each position's output is the same bits as alone.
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
                jobs.push((experts.of(e).to_vec(), who.iter().map(|&(t, _)| h[t].clone()).collect::<Vec<_>>()));
                whos.push(who);
            }
            // The experts of VRAM on the GPU while the CPU computes the others (litegpu::Products::experts).
            for (who, out) in whos.into_iter().zip(prod.experts(&jobs, Act::SwiGlu)) {
                for ((t, k), o) in who.into_iter().zip(out) {
                    outs[t][k] = o;
                }
            }
            let sh = shared.as_ref().map(|[g, u, d]| swiglu(prod, g, u, d, &h));
            let mut f = Vec::with_capacity(n);
            for (t, p) in picks.into_iter().enumerate() {
                // ggml_mul by the weights, then ggml_add of the picks in their order, then the shared expert.
                let mut acc: Vec<f32> = outs[t][0].iter().map(|v| v * p.weights[0]).collect();
                for k in 1..c.used {
                    acc.iter_mut().zip(&outs[t][k]).for_each(|(a, v)| *a += v * p.weights[k]);
                }
                if let Some(sh) = &sh {
                    acc.iter_mut().zip(&sh[t]).for_each(|(a, s)| *a += s);
                }
                here.push(p);
                f.push(acc);
            }
            f
        }
    };
    for (x, f) in x.iter_mut().zip(&f) {
        x.iter_mut().zip(f).for_each(|(x, f)| *x = f + *x);
    }
    here
}

/// W xs[i] for every i, where `p` says.
fn many(p: &Products, w: &Mat, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    p.many(w, xs)
}

/// down(silu(gate h) * up h) for each h.
fn swiglu(p: &Products, gate: &Mat, up: &Mat, down: &Mat, h: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let g = many(p, gate, h);
    let u = many(p, up, h);
    let act: Vec<Vec<f32>> = g.iter().zip(&u).map(|(g, u)| g.iter().zip(u).map(|(&g, &u)| silu(g) * u).collect()).collect();
    many(p, down, &act)
}

/// ggml's silu: v / (1 + exp(-v)).
pub fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// ggml's sigmoid: 1 / (1 + exp(-v)).
pub fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// (x * (1 / sqrt(mean of squares + eps))) * w, the sum of squares in `dot16`'s order.
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let scale = 1.0 / (dot16(x, x) / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(x, w)| (x * scale) * w).collect()
}

/// The router's picks of one position: the `used` largest sigmoid(logit) + bias, a tie to the lower expert; their
/// weights the sigmoids, normalized where `norm_w`, then times `scale` where it is not 0 or 1 (llama.cpp's
/// build_moe_ffn).
pub fn pick(logits: &[f32], bias: &[f32], used: usize, norm_w: bool, scale: f32) -> Picks {
    let probs: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
    let sel: Vec<f32> = probs.iter().zip(bias).map(|(p, b)| p + b).collect();
    let mut order: Vec<u32> = (0..sel.len() as u32).collect();
    order.sort_by(|&a, &b| sel[b as usize].total_cmp(&sel[a as usize]).then(a.cmp(&b)));
    let ids = order[..used].to_vec();
    let margin = if used < sel.len() { sel[ids[used - 1] as usize] - sel[order[used] as usize] } else { f32::INFINITY };
    let mut weights: Vec<f32> = ids.iter().map(|&i| probs[i as usize]).collect();
    if norm_w {
        // ggml_sum_rows then ggml_clamp then ggml_div: the sum added in order.
        let sum = weights.iter().fold(0f32, |a, w| a + w).max(6.103515625e-5);
        weights.iter_mut().for_each(|w| *w /= sum);
    }
    if scale != 0.0 && scale != 1.0 {
        weights.iter_mut().for_each(|w| *w *= scale);
    }
    Picks { ids, weights, margin }
}

/// The latent of one head's attention: the softmax of query . key times `scale` over the keys so far (rows of `kl`
/// values), summing their first `kv` values (the latents), in the module's order.
pub fn attend(query: &[f32], keys: &[f32], kl: usize, kv: usize, scale: f32) -> Vec<f32> {
    let n = keys.len() / kl;
    let scores: Vec<f32> = (0..n).map(|j| dot16(query, &keys[j * kl..(j + 1) * kl]) * scale).collect();
    let m = scores.iter().fold(f32::NEG_INFINITY, |a, &s| a.max(s));
    let e: Vec<f32> = scores.iter().map(|&s| (s - m).exp()).collect();
    let mut lanes = [0f32; 16];
    e.iter().enumerate().for_each(|(j, &v)| lanes[j % 16] += v);
    let sum = mat::fold(&lanes);
    let p: Vec<f32> = e.iter().map(|v| v / sum).collect();
    let mut out = vec![0f32; kv];
    for chunk in (0..n).step_by(CHUNK) {
        let end = (chunk + CHUNK).min(n);
        for (d, o) in out.iter_mut().enumerate() {
            let mut part = 0f32;
            for j in chunk..end {
                part = p[j].mul_add(keys[j * kl + d], part);
            }
            *o += part;
        }
    }
    out
}

/// `attend`'s order over chosen rows: the softmax of query . key times `scale` over `keys`, summing `values`; lanes and
/// chunks by a row's place in the list (NemoChonk's sparse attention, whose kept positions are listed in order).
pub fn attend_rows(query: &[f32], keys: &[&[f32]], values: &[&[f32]], scale: f32) -> Vec<f32> {
    let n = keys.len();
    let scores: Vec<f32> = keys.iter().map(|k| dot16(query, k) * scale).collect();
    let m = scores.iter().fold(f32::NEG_INFINITY, |a, &s| a.max(s));
    let e: Vec<f32> = scores.iter().map(|&s| (s - m).exp()).collect();
    let mut lanes = [0f32; 16];
    e.iter().enumerate().for_each(|(j, &v)| lanes[j % 16] += v);
    let sum = mat::fold(&lanes);
    let p: Vec<f32> = e.iter().map(|v| v / sum).collect();
    let mut out = vec![0f32; values.first().map_or(0, |v| v.len())];
    for chunk in (0..n).step_by(CHUNK) {
        let end = (chunk + CHUNK).min(n);
        for (d, o) in out.iter_mut().enumerate() {
            let mut part = 0f32;
            for j in chunk..end {
                part = p[j].mul_add(values[j][d], part);
            }
            *o += part;
        }
    }
    out
}

/// ggml's NORM rotation's table: the cos and sin of each pair's angle at a position.
pub struct Rope {
    dims: usize,
    theta_scale: f32,
}

impl Rope {
    pub fn new(dims: usize, base: f32) -> Rope {
        Rope { dims, theta_scale: base.powf(-2.0 / dims as f32) }
    }

    /// The (cos, sin) of each of the `dims / 2` pairs at position `pos`: the angle pos, then times theta_scale a pair,
    /// in f32 (ggml-cpu ggml_rope_cache_init with freq_scale 1, no extrapolation and an attention factor of 1).
    pub fn table(&self, pos: usize) -> Vec<(f32, f32)> {
        let mut theta = pos as f32;
        (0..self.dims / 2)
            .map(|_| {
                let cs = (theta.cos(), theta.sin());
                theta *= self.theta_scale;
                cs
            })
            .collect()
    }

    /// Rotates the pairs (2i, 2i + 1) of `v` (`dims` values) to position `pos`.
    pub fn rotate(&self, v: &mut [f32], pos: usize) {
        for (i, (c, s)) in self.table(pos).into_iter().enumerate() {
            let (x0, x1) = (v[2 * i], v[2 * i + 1]);
            v[2 * i] = x0 * c - x1 * s;
            v[2 * i + 1] = x0 * s + x1 * c;
        }
    }
}
