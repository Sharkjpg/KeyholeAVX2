//! What a file of Muse Glimmer is: the numbers of its header and the packing of each matrix, all checked before anything is loaded.

use super::plan::WEIGHED;
use crate::gguf::{self, BF16, F16, F32, Gguf, Q8_0, Tensor, type_name};
use crate::glimmer_kernels::{attention::HEAD, draft::spans};
use crate::kquants::Kq;
use crate::nemo_kernels::products::{Old, Weights};
use crate::slabs;

pub const ARCH: &str = "muse-glimmer";
/// The norms behind a block's attention and its feed-forward part; no setting of the file says it.
pub const POST_EPS: f32 = 1e-8;

/// A block's matrices.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Matrix {
    Q,
    K,
    V,
    Gate,
    O,
    Open,
    Up,
    Down,
}

impl Matrix {
    pub const ALL: [Matrix; 8] = [Matrix::Q, Matrix::K, Matrix::V, Matrix::Gate, Matrix::O, Matrix::Open, Matrix::Up, Matrix::Down];

    /// Its tensor in block `b`.
    pub fn name(self, b: usize) -> String {
        let name = match self {
            Matrix::Q => "attn_q",
            Matrix::K => "attn_k",
            Matrix::V => "attn_v",
            Matrix::Gate => "attn_gate",
            Matrix::O => "attn_output",
            Matrix::Open => "ffn_gate",
            Matrix::Up => "ffn_up",
            Matrix::Down => "ffn_down",
        };
        format!("blk.{b}.{name}.weight")
    }
}

/// A block's norms: the weights that a normed row is multiplied by.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Norm {
    Attention,
    AfterAttention,
    Feed,
    AfterFeed,
    Q,
    K,
}

impl Norm {
    pub const ALL: [Norm; 6] = [Norm::Attention, Norm::AfterAttention, Norm::Feed, Norm::AfterFeed, Norm::Q, Norm::K];

    pub fn name(self, b: usize) -> String {
        let name = match self {
            Norm::Attention => "attn_norm",
            Norm::AfterAttention => "post_attention_norm",
            Norm::Feed => "ffn_norm",
            Norm::AfterFeed => "post_ffw_norm",
            Norm::Q => "attn_q_norm",
            Norm::K => "attn_k_norm",
        };
        format!("blk.{b}.{name}.weight")
    }
}

#[derive(Clone, Debug)]
pub struct Block {
    /// Whether it sees the last `Shape::window` positions alone, and turns its queries and keys.
    pub windowed: bool,
    /// In the order of `Matrix::ALL`.
    pub packed: [Weights; 8],
}

impl Block {
    pub fn packing(&self, m: Matrix) -> Weights {
        self.packed[Matrix::ALL.iter().position(|&a| a == m).unwrap()]
    }
}

#[derive(Clone, Debug)]
pub struct Shape {
    pub blocks: Vec<Block>,
    pub width: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv: usize,
    pub vocab: usize,
    pub window: usize,
    /// The positions the model was made for.
    pub longest: usize,
    pub eps: f32,
    /// The base of the turning's wavelengths.
    pub base: f64,
    /// A logit is cap * tanh(scale * sum / cap).
    pub scale: f32,
    pub cap: f32,
    /// The output matrix's packing.
    pub output: Weights,
}

/// How the kernels name a tensor's packing; None for one that has no product here. Numbers of 16 and 32 bits that are no BF16 are rounded to 8 at the
/// load (`ROUNDED`).
pub(super) fn packing(typ: u32) -> Option<Weights> {
    let weights = match typ {
        BF16 => Weights::Bf16,
        Q8_0 => Weights::Q8,
        _ if ROUNDED.contains(&typ) => Weights::Q8,
        _ => Kq::of(typ).map(Weights::Kq).or_else(|| Old::of(typ).map(Weights::Old))?,
    };
    slabs::has(weights).then_some(weights)
}

/// What a matrix of the file may be in beside the packings that have a product: the load makes Q8_0 of it.
const ROUNDED: [u32; 2] = [F16, F32];

/// The matrices of the model whose header is `g` that are not computed as the file has them: how many, and in what they are there.
pub fn rounded(g: &Gguf) -> Vec<(usize, String)> {
    let here = |typ: u32| g.tensors.iter().filter(|(name, t)| t.typ == typ && t.dims.len() == 2 && name.as_str() != "token_embd.weight").count();
    ROUNDED.iter().map(|&typ| (here(typ), type_name(typ))).filter(|(n, _)| *n > 0).collect()
}

/// A size that the header has under this name, and a number of its others: none of them is 0.
pub(super) fn int(g: &Gguf, key: &str) -> Result<usize, String> {
    match g.ints.get(key) {
        Some(&v) if v > 0 => Ok(v as usize),
        Some(_) => Err(format!("the file's {key} is 0")),
        None => Err(format!("the file has no {key}")),
    }
}

pub(super) fn float(g: &Gguf, key: &str) -> Result<f64, String> {
    match g.floats.get(key) {
        Some(&v) if v as f32 > 0.0 && (v as f32).is_finite() => Ok(v),
        Some(v) => Err(format!("the file's {key} is {v}, not a number above 0")),
        None => Err(format!("the file has no {key}")),
    }
}

/// The packing of a matrix of the file, if there is a product for it and for rows of that length.
pub(super) fn packed(name: &str, t: &Tensor, packing: Option<Weights>) -> Result<Weights, String> {
    if !slabs::cuts(t.dims[0] as usize) {
        return Err(format!("tensor {name} has rows of {} weights, which the products do not divide into equal parts", t.dims[0]));
    }
    packing.ok_or_else(|| format!("tensor {name} is in {}, which this model has no product for", type_name(t.typ)))
}

impl Shape {
    pub fn of(g: &Gguf) -> Result<Shape, String> {
        let arch = g.strings.get("general.architecture").map(String::as_str).unwrap_or("");
        if arch != ARCH {
            return Err(format!("the file is of the architecture \"{arch}\", not of {ARCH}"));
        }
        let key = |k: &str| format!("{ARCH}.{k}");
        let (int, float) = (|k: &str| int(g, &key(k)), |k: &str| float(g, &key(k)));
        let count = int("block_count")?;
        let (width, hidden, heads, kv) = (int("embedding_length")?, int("feed_forward_length")?, int("attention.head_count")?, int("attention.head_count_kv")?);
        let (head, value) = (int("attention.key_length")?, int("attention.value_length")?);
        if head != HEAD || value != HEAD {
            return Err(format!("the file's heads have {head} and {value} numbers, not {HEAD}"));
        }
        if count > 255 || width % 512 != 0 || hidden % 256 != 0 || heads % kv != 0 || heads / kv % 4 != 0 {
            return Err(format!("{count} blocks of width {width} and {hidden}, {heads} heads on {kv}: not sizes that the kernels take"));
        }
        // Which blocks have the window: a list, or every one but each n-th.
        let windowed: Vec<bool> = match g.arrays.get(&key("attention.sliding_window_pattern")) {
            Some(list) => list.iter().map(|&v| v != 0).collect(),
            None => {
                let every = int("attention.sliding_window_pattern")?;
                (0..count).map(|b| (b + 1) % every != 0).collect()
            }
        };
        if windowed.len() != count {
            return Err(format!("the file says of {} blocks whether they have a window, and has {count}", windowed.len()));
        }
        let sized = |name: &str, dims: &[usize]| -> Result<&Tensor, String> {
            let t = g.tensors.get(name).ok_or_else(|| format!("the file has no tensor {name}"))?;
            if t.dims.iter().map(|&d| d as usize).ne(dims.iter().copied()) {
                return Err(format!("tensor {name} is {:?}, where the header's sizes make it {dims:?}", t.dims));
            }
            Ok(t)
        };
        let matrix = |name: &str, rows: usize, cols: usize| -> Result<Weights, String> {
            let t = sized(name, &[cols, rows])?;
            packed(name, t, packing(t.typ))
        };
        let floats = |name: &str, len: usize| match sized(name, &[len])?.typ {
            F32 => Ok(()),
            typ => Err(format!("tensor {name} is in {}, not in F32", type_name(typ))),
        };
        let Some(vocab) = g.tensors.get("token_embd.weight").and_then(|t| t.dims.get(1)).map(|&v| v as usize) else { return Err("the file has no embedding".into()) };
        let table = sized("token_embd.weight", &[width, vocab])?;
        if !gguf::dequantizes(table.typ) {
            return Err(format!("the embedding is in {}, which is not read here", type_name(table.typ)));
        }
        if vocab % 4 != 0 || !g.tokens.is_empty() && g.tokens.len() != vocab {
            return Err(format!("the embedding has {vocab} rows, the vocabulary {} tokens", g.tokens.len()));
        }
        if !(WEIGHED..=256).contains(&spans(vocab)) {
            return Err(format!("the embedding has {vocab} rows, where the kernels take 64,516 to 262,144"));
        }
        floats("output_norm.weight", width)?;
        let mut shape = Shape {
            blocks: vec![],
            width,
            hidden,
            heads,
            kv,
            vocab,
            window: int("attention.sliding_window")?,
            longest: int("context_length")?,
            eps: float("attention.layer_norm_rms_epsilon")? as f32,
            base: float("rope.freq_base")?,
            scale: float("logit_scale")? as f32,
            cap: float("final_logit_softcapping")? as f32,
            output: matrix("output.weight", vocab, width)?,
        };
        for (b, windowed) in windowed.into_iter().enumerate() {
            let mut packed = [Weights::Bf16; 8];
            for (to, m) in packed.iter_mut().zip(Matrix::ALL) {
                let (rows, cols) = shape.size(m);
                *to = matrix(&m.name(b), rows, cols)?;
            }
            for n in Norm::ALL {
                floats(&n.name(b), shape.length(n))?;
            }
            shape.blocks.push(Block { windowed, packed });
        }
        Ok(shape)
    }

    /// Rows and columns of a matrix.
    pub fn size(&self, m: Matrix) -> (usize, usize) {
        let (inner, keys) = (self.heads * HEAD, self.kv * HEAD);
        match m {
            Matrix::Q | Matrix::Gate => (inner, self.width),
            Matrix::K | Matrix::V => (keys, self.width),
            Matrix::O => (self.width, inner),
            Matrix::Open | Matrix::Up => (self.hidden, self.width),
            Matrix::Down => (self.width, self.hidden),
        }
    }

    pub fn length(&self, n: Norm) -> usize {
        if matches!(n, Norm::Q | Norm::K) { HEAD } else { self.width }
    }

    /// Bytes of a block's matrices in the kernels' layout.
    pub fn block_bytes(&self, b: usize) -> usize {
        Matrix::ALL.iter().map(|&m| self.matrix_bytes(b, m).next_multiple_of(ALIGN)).sum()
    }

    pub fn matrix_bytes(&self, b: usize, m: Matrix) -> usize {
        let (rows, cols) = self.size(m);
        slabs::bytes(self.blocks[b].packing(m), rows, cols)
    }

    pub fn output_bytes(&self) -> usize {
        slabs::bytes(self.output, self.vocab, self.width)
    }
}

/// What a binding's place in a buffer must be a multiple of, in bytes.
pub const ALIGN: usize = 256;
