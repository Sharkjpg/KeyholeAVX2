//! The draft model, DFlash-2: five blocks of the main model's width that guess up to 15 tokens at once. The main model then runs those tokens and
//! keeps the ones it would have written itself, so a guess changes no text, only its speed.
//!
//! ```text
//! fed      g = rms(fc(what five of the main model's blocks took for a position)) * norm;  each block's k and v of g go into its cache
//! a guess  rows: the last token, then masks. A block:   a = rms(x) * norm;  a' = convolution(a);  x += convolution(attention(a'))
//!                                                       f = rms(x) * norm;  f' = convolution(f);  x += convolution(feed-forward(f'))
//!          every row sees the last 2,048 positions fed and all rows of the guess
//! the end  e = rms(x) * norm;  the main model's output matrix of e gives each row's 16 likeliest tokens. A token's score behind the one chosen before
//!          it is its sum plus the sum over 256 numbers of before(chosen) * after(token) * gate(e): the walk takes the greatest, row by row
//! ```
//!
//! Its products take their inputs rounded to a byte (`slabs::coarse`), which the main model's never do in exact mode: another guess would change no text,
//! and as many were right.
//!
//! The turning goes by halves of a head here (number i with number i + 64), where the kernels turn neighbours: the load puts the rows of the queries'
//! and keys' matrices, and their norms, in the kernels' order, which changes no score.

use super::pace;
use super::plan::{Attention, Buf, Inputs, Kernels, List, Plan, Sizes, Slice, Tables};
use super::shape::{ALIGN, Shape, packing};
use crate::gguf::{self, BF16, F32, Gguf, Tensor, type_name};
use crate::glimmer_kernels::attention::{HEAD, Own, Sight};
use crate::glimmer_kernels::draft::{self, Conv, LIST};
use crate::nemo_kernels::products::Weights;
use crate::slabs::{self, Sums};

pub const ARCH: &str = "dflash";

/// A block's matrices, and those that no block has.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Matrix {
    Q,
    K,
    V,
    O,
    Open,
    Up,
    Down,
    /// What makes the convolutions' weights, of the attention and of the feed-forward part.
    Mix,
    FeedMix,
    /// The features' first product, and the gate of the pairs' scores.
    Fuse,
    Gate,
}

impl Matrix {
    pub const OF_A_BLOCK: [Matrix; 9] = [Matrix::Q, Matrix::K, Matrix::V, Matrix::O, Matrix::Open, Matrix::Up, Matrix::Down, Matrix::Mix, Matrix::FeedMix];
    pub const ENDS: [Matrix; 2] = [Matrix::Fuse, Matrix::Gate];

    pub fn name(self, b: usize) -> String {
        let name = match self {
            Matrix::Fuse => return "fc.weight".into(),
            Matrix::Gate => return "selector_hidden.weight".into(),
            Matrix::Q => "attn_q",
            Matrix::K => "attn_k",
            Matrix::V => "attn_v",
            Matrix::O => "attn_output",
            Matrix::Open => "ffn_gate",
            Matrix::Up => "ffn_up",
            Matrix::Down => "ffn_down",
            Matrix::Mix => "attn_conv_proj",
            Matrix::FeedMix => "ffn_conv_proj",
        };
        format!("blk.{b}.{name}.weight")
    }

    /// Whether the load puts its rows in the kernels' order for the turning.
    pub fn turned(self) -> bool {
        matches!(self, Matrix::Q | Matrix::K)
    }
}

/// Numbers that the kernels take as they are: the norms, and the convolutions' own weights.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Norm {
    Attention,
    Feed,
    Q,
    K,
    Base,
    FeedBase,
}

impl Norm {
    pub const ALL: [Norm; 6] = [Norm::Attention, Norm::Feed, Norm::Q, Norm::K, Norm::Base, Norm::FeedBase];

    pub fn name(self, b: usize) -> String {
        match self {
            Norm::Attention => format!("blk.{b}.attn_norm.weight"),
            Norm::Feed => format!("blk.{b}.ffn_norm.weight"),
            Norm::Q => format!("blk.{b}.attn_q_norm.weight"),
            Norm::K => format!("blk.{b}.attn_k_norm.weight"),
            Norm::Base => format!("blk.{b}.attn_conv_base"),
            Norm::FeedBase => format!("blk.{b}.ffn_conv_base"),
        }
    }

    pub fn turned(self) -> bool {
        matches!(self, Norm::Q | Norm::K)
    }
}

/// The norm behind the features' first product, and the one before the output matrix.
pub const ENDS: [&str; 2] = ["enc.output_norm.weight", "output_norm.weight"];
/// The tables of a token's numbers as the one before and as the one after.
pub const PAIRS: [&str; 2] = ["selector_predecessor.weight", "selector_successor.weight"];

#[derive(Clone, Debug)]
pub struct Head {
    pub blocks: Vec<[Weights; 9]>,
    pub ends: [Weights; 2],
    pub width: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv: usize,
    pub window: usize,
    pub eps: f32,
    pub base: f64,
    /// The rows of a guess, the last token's among them.
    pub rows: usize,
    /// The numbers that share a weight of a convolution.
    group: usize,
    /// The numbers of a token in the pairs' tables.
    pub rank: usize,
    /// The blocks of the main model whose inputs it takes.
    pub taps: Vec<usize>,
    /// The token that stands for one not known yet.
    pub mask: u32,
    /// Its products go over the card's matrix units (`Sizes::own`).
    pub own: bool,
}

/// The packing of the draft model whose header is `head` if it fits the model of header `main`, or why not (`crate::drafter`). One made for the first Muse
/// Glimmer or for 1.5 has that one's length of context, and would guess badly for the other.
pub fn fits(main: &Gguf, head: &Gguf) -> Result<u32, String> {
    let shape = Shape::of(main)?;
    let longest = head.ints.get(&format!("{ARCH}.context_length")).map_or(0, |&n| n as usize);
    if longest != shape.longest {
        return Err(format!("it is the draft model of a Muse Glimmer with contexts of {longest} tokens, where this one's are {}", shape.longest));
    }
    Head::of(head, &shape)?;
    Ok(head.tensors[&Matrix::Fuse.name(0)].typ)
}

impl Head {
    /// The draft model of `main` whose header is `g`.
    pub fn of(g: &Gguf, main: &Shape) -> Result<Head, String> {
        let arch = g.strings.get("general.architecture").map(String::as_str).unwrap_or("");
        if arch != ARCH {
            return Err(format!("the file is of the architecture \"{arch}\", not of {ARCH}"));
        }
        let int = |k: &str| g.ints.get(&format!("{ARCH}.{k}")).map(|&v| v as usize).ok_or_else(|| format!("the file has no {ARCH}.{k}"));
        let float = |k: &str| g.floats.get(&format!("{ARCH}.{k}")).copied().ok_or_else(|| format!("the file has no {ARCH}.{k}"));
        let taps: Vec<usize> = g.arrays.get(&format!("{ARCH}.target_layers")).ok_or("the file names no blocks of the main model")?.iter().map(|&v| v as usize).collect();
        let mut head = Head {
            blocks: vec![],
            ends: [Weights::Bf16; 2],
            width: int("embedding_length")?,
            hidden: int("feed_forward_length")?,
            heads: int("attention.head_count")?,
            kv: int("attention.head_count_kv")?,
            window: int("attention.sliding_window")?,
            eps: float("attention.layer_norm_rms_epsilon")? as f32,
            base: float("rope.freq_base")?,
            rows: int("block_size")?,
            group: int("conv_group_size")?,
            rank: int("selector_rank")?,
            taps,
            mask: g.ints.get("tokenizer.ggml.mask_token_id").copied().ok_or("the file names no mask")? as u32,
            own: false,
        };
        let has = |name: &str| g.tensors.contains_key(name);
        if head.width != main.width || int("attention.key_length")? != HEAD || int("conv_kernel_size")? != 2 || int("selector_top_k")? != draft::LEAST {
            return Err("it is no draft model of this one, or of another kind".into());
        }
        if head.taps.is_empty() || head.taps.iter().any(|&b| b >= main.blocks.len()) || !(2..=64).contains(&head.rows) || head.kv == 0 || head.heads % head.kv != 0 || head.heads / head.kv % 4 != 0 {
            return Err("its numbers are none that the kernels take".into());
        }
        // Other models of this family have more: each would change what the kernels here compute.
        for more in ["token_embd.weight", "output.weight", "d2t", "blk.0.post_attention_norm.weight", "blk.0.attn_gate.weight", "blk.0.attn_sinks", "fc_norm.weight", "rope_freqs.weight"] {
            if has(more) {
                return Err(format!("it has a tensor {more}, which this engine's draft model does not know"));
            }
        }
        for key in ["logit_scale", "final_logit_softcapping", "embedding_scale", "attention.scale"] {
            if g.floats.contains_key(&format!("{ARCH}.{key}")) {
                return Err(format!("it has {ARCH}.{key}, which this engine's draft model does not know"));
            }
        }
        let sized = |name: &str, dims: &[usize]| -> Result<&Tensor, String> {
            let t = g.tensors.get(name).ok_or_else(|| format!("the file has no tensor {name}"))?;
            let own: Vec<usize> = t.dims.iter().map(|&d| d as usize).collect();
            if own != dims {
                return Err(format!("tensor {name} is {own:?}, where the header's sizes make it {dims:?}"));
            }
            Ok(t)
        };
        let matrix = |m: Matrix, b: usize, head: &Head| -> Result<Weights, String> {
            let (rows, cols) = head.size(m);
            let t = sized(&m.name(b), &[cols, rows])?;
            // One of 16 bits is rounded to 8 at the load: what it makes is a guess, and its product takes half the time.
            let of = if t.typ == BF16 { Some(Weights::Q8) } else { packing(t.typ) };
            of.ok_or_else(|| format!("tensor {} is in {}, which this model has no product for", m.name(b), type_name(t.typ)))
        };
        let floats = |name: &str, dims: &[usize]| match sized(name, dims)?.typ {
            F32 => Ok(()),
            typ => Err(format!("tensor {name} is in {}, not in F32", type_name(typ))),
        };
        for b in 0..int("block_count")? {
            let mut packed = [Weights::Bf16; 9];
            for (to, m) in packed.iter_mut().zip(Matrix::OF_A_BLOCK) {
                *to = matrix(m, b, &head)?;
            }
            for n in Norm::ALL {
                match n {
                    Norm::Q | Norm::K => floats(&n.name(b), &[HEAD])?,
                    Norm::Base | Norm::FeedBase => floats(&n.name(b), &[head.width, 2, 2])?,
                    _ => floats(&n.name(b), &[head.width])?,
                }
            }
            head.blocks.push(packed);
        }
        head.ends = [matrix(Matrix::Fuse, 0, &head)?, matrix(Matrix::Gate, 0, &head)?];
        ENDS.iter().try_for_each(|name| floats(name, &[head.width]))?;
        for name in PAIRS {
            let typ = sized(name, &[head.rank, main.vocab])?.typ;
            if !gguf::dequantizes(typ) {
                return Err(format!("tensor {name} is in {}, which is not read here", type_name(typ)));
            }
        }
        Ok(head)
    }

    /// Rows and columns of a matrix.
    pub fn size(&self, m: Matrix) -> (usize, usize) {
        let (inner, keys) = (self.heads * HEAD, self.kv * HEAD);
        match m {
            Matrix::Q => (inner, self.width),
            Matrix::K | Matrix::V => (keys, self.width),
            Matrix::O => (self.width, inner),
            Matrix::Open | Matrix::Up => (self.hidden, self.width),
            Matrix::Down => (self.width, self.hidden),
            Matrix::Mix | Matrix::FeedMix => (4 * self.width / self.group, self.width),
            Matrix::Fuse => (self.width, self.taps.len() * self.width),
            Matrix::Gate => (self.rank, self.width),
        }
    }

    fn packing(&self, b: usize, m: Matrix) -> Weights {
        match Matrix::OF_A_BLOCK.iter().position(|&a| a == m) {
            Some(i) => self.blocks[b][i],
            None => self.ends[(m == Matrix::Gate) as usize],
        }
    }

    pub fn packings(&self) -> impl Iterator<Item = Weights> + '_ {
        self.blocks.iter().flatten().copied().chain(self.ends)
    }

    fn matrix_bytes(&self, b: usize, m: Matrix) -> usize {
        let (rows, cols) = self.size(m);
        slabs::bytes(self.packing(b, m), rows, cols)
    }

    pub fn matrix(&self, b: usize, m: Matrix) -> (Weights, Slice) {
        let (buf, all): (Buf, &[Matrix]) = if Matrix::ENDS.contains(&m) { (Buf::HeadEnds, &Matrix::ENDS) } else { (Buf::HeadMatrices(b as u8), &Matrix::OF_A_BLOCK) };
        let before = all.iter().take_while(|&&a| a != m).map(|&a| self.matrix_bytes(b, a).next_multiple_of(ALIGN)).sum();
        (self.packing(b, m), Slice { buf, at: before, bytes: self.matrix_bytes(b, m) })
    }

    fn length(&self, n: Norm) -> usize {
        match n {
            Norm::Q | Norm::K => HEAD,
            Norm::Base | Norm::FeedBase => 4 * self.width,
            _ => self.width,
        }
    }

    pub fn norm(&self, b: usize, n: Norm) -> Slice {
        let size = |n: Norm| (4 * self.length(n)).next_multiple_of(ALIGN);
        let block: usize = Norm::ALL.iter().map(|&n| size(n)).sum();
        let before: usize = Norm::ALL.iter().take_while(|&&a| a != n).map(|&n| size(n)).sum();
        Slice { buf: Buf::HeadNorms, at: b * block + before, bytes: 4 * self.length(n) }
    }

    /// `ENDS`, behind the blocks'.
    pub fn end(&self, i: usize) -> Slice {
        let size = 4 * self.width;
        Slice { buf: Buf::HeadNorms, at: self.norm(self.blocks.len(), Norm::Attention).at + i * size.next_multiple_of(ALIGN), bytes: size }
    }

    pub fn sight(&self, sizes: &Sizes) -> Sight {
        Sight { heads: self.heads, kv: self.kv, window: Some(self.window), own: Own::All, room: self.ring(sizes), span: Sight::spanned(self.window, self.rows) }
    }

    /// The positions that its caches hold: as far back as the main model's go.
    fn ring(&self, sizes: &Sizes) -> usize {
        sizes.ring.max(Sight::spanned(self.window, self.rows))
    }

    fn conv(&self) -> Conv {
        Conv { width: self.width, group: self.group, parts: self.sums(Matrix::Mix) }
    }

    /// What the product of a matrix leaves.
    pub fn sums(&self, m: Matrix) -> Sums {
        let (rows, cols) = self.size(m);
        if self.own { slabs::own::sums(rows, cols) } else { Sums::of(rows, cols) }
    }

    /// Its buffers with their bytes, and those of the main model's runs that it uses as well.
    pub fn buffers(&self, sizes: &Sizes) -> Vec<(Buf, usize)> {
        let (inner, count) = (self.heads * HEAD, self.blocks.len());
        let numbers = |m: Matrix| self.size(m).0 * self.sums(m).count();
        let sight = self.sight(sizes);
        let left = sight.left();
        let mut all: Vec<(Buf, usize)> = (0..count)
            .flat_map(|b| {
                let last = self.matrix(b, Matrix::FeedMix).1;
                [(Buf::HeadMatrices(b as u8), last.at + last.bytes), (Buf::HeadCache(b as u8), 2 * sight.cache_bytes())]
            })
            .collect();
        let (last, end) = (self.matrix(0, Matrix::Gate).1, self.end(1));
        all.extend([(Buf::HeadEnds, last.at + last.bytes), (Buf::HeadNorms, end.at + end.bytes), (Buf::FedPos, 16), (Buf::HeadPos, 16)]);
        // A guess's rows, and the rows of the main model's runs.
        let guess = [
            (Buf::HeadTurns, HEAD),
            (Buf::Noise, self.width),
            (Buf::X, self.width),
            (Buf::A, self.width),
            (Buf::Folded, self.width),
            (Buf::Made, numbers(Matrix::Mix)),
            (Buf::Q, numbers(Matrix::Q)),
            (Buf::K, numbers(Matrix::K)),
            (Buf::V, numbers(Matrix::V)),
            (Buf::Queries, inner),
            (Buf::Values, left[0]),
            (Buf::Sums, left[1]),
            (Buf::Mixed, inner),
            (Buf::Out, numbers(Matrix::O).max(numbers(Matrix::Down))),
            (Buf::Added, self.width),
            (Buf::Open, numbers(Matrix::Open)),
            (Buf::Up, numbers(Matrix::Up)),
            (Buf::Hidden, self.hidden),
            (Buf::Gates, numbers(Matrix::Gate)),
            (Buf::Tops, 256),
            (Buf::Likely, LIST),
        ];
        let fuse = self.size(Matrix::Fuse).1;
        all.push((Buf::Fixed, sizes.fixed(fuse, sizes.rows).max(sizes.fixed(self.width.max(inner).max(self.hidden), self.rows))));
        let fed = [(Buf::FedTurns, HEAD), (Buf::Fused, numbers(Matrix::Fuse)), (Buf::Fed, self.width), (Buf::FedKeys, count * numbers(Matrix::K)), (Buf::FedValues, count * numbers(Matrix::V))];
        all.extend(guess.map(|(buf, a_row)| (buf, 4 * a_row * self.rows)));
        all.extend(fed.map(|(buf, a_row)| (buf, 4 * a_row * sizes.rows)));
        // What a long run leaves is taken in at once, on the card's matrix units, in memory that the main model's run is done with (`fed_places`).
        all.extend([(Buf::Kept, 4 * fuse * sizes.long.max(sizes.rows)), (Buf::FedTurns, 4 * HEAD * sizes.long), (Buf::Fixed, 2 * fuse * sizes.long)]);
        let blocks = count * self.size(Matrix::K).0;
        all.extend([(Buf::Out, self.width), (Buf::Open, self.width), (Buf::Up, blocks), (Buf::A, blocks)].map(|(buf, a_row)| (buf, 4 * a_row * sizes.long)));
        all
    }

    fn attention(&self, sizes: &Sizes, b: usize, turns: Slice) -> Attention {
        let (sight, half) = (self.sight(sizes), self.sight(sizes).cache_bytes());
        Attention {
            sight,
            cache: [0, half].map(|at| Slice { buf: Buf::HeadCache(b as u8), at, bytes: half }),
            old: None,
            norms: [Norm::Q, Norm::K].map(|n| self.norm(b, n)),
            sums: self.sums(Matrix::Q),
            key_sums: self.sums(Matrix::K),
            eps: self.eps,
            turns: Some(turns),
            lines: None,
            gated: false,
            pieces: 1,
            of_rows: 0,
        }
    }

    /// Where the rows taken in stand on their way: through the first product, normed, and each block's keys and values.
    fn fed_places(long: bool) -> [Buf; 4] {
        if long { [Buf::Out, Buf::Open, Buf::Up, Buf::A] } else { [Buf::Fused, Buf::Fed, Buf::FedKeys, Buf::FedValues] }
    }

    /// Its kernels: `fed` rows of the main model's last run taken in, 0 for none, then a guess of `rows`, 0 for none.
    /// Those of a long run are taken in 16 bits.
    pub fn plan(&self, main: &Shape, sizes: &Sizes, fed: usize, rows: usize, tables: &Tables, kernels: &mut Kernels) -> Plan {
        let width = self.width;
        let long = fed > sizes.rows;
        assert!(!long || rows == 0, "a long run's rows are taken in by themselves");
        let mut list = List { kernels, tables, pos: Slice { buf: Buf::FedPos, at: 0, bytes: 16 }, rows: fed, steps: vec![], fixed: None, inputs: if long { Inputs::Halves } else if self.own { Inputs::Own } else { Inputs::Bytes } };
        if fed > 0 {
            let ((_, cols), [fused, normed, keys, values]) = (self.size(Matrix::Fuse), Head::fed_places(long));
            let [of_fuse, of_keys] = [Matrix::Fuse, Matrix::K].map(|m| list.sums(self.size(m)));
            let (kept, fused, g) = (list.all(Buf::Kept, cols), list.all(fused, width * of_fuse.count()), list.all(normed, width));
            let (w, matrix) = self.matrix(0, Matrix::Fuse);
            list.product(w, (width, cols), matrix, kept, fused);
            list.step(format!("normed fused {of_fuse}"), || draft::normed(width, of_fuse, self.eps), vec![list_pos(Buf::FedPos), fused, self.end(0), g], [fed as u32, 1, 1]);
            let bytes = 4 * self.kv * HEAD * of_keys.count() * fed;
            let places = |b: usize| [keys, values].map(|buf| Slice { buf, at: b * bytes.next_multiple_of(ALIGN), bytes });
            for b in 0..self.blocks.len() {
                for (m, to) in [Matrix::K, Matrix::V].into_iter().zip(places(b)) {
                    let (w, matrix) = self.matrix(b, m);
                    list.product(w, self.size(m), matrix, g, to);
                }
            }
            let turns = list.all(Buf::FedTurns, HEAD);
            for b in 0..self.blocks.len() {
                let [k, v] = places(b);
                list.keys(&Attention { key_sums: of_keys, ..self.attention(sizes, b, turns) }, k, v);
            }
        }
        if rows > 0 {
            (list.pos, list.rows) = (list_pos(Buf::HeadPos), rows);
            self.guess(main, sizes, &mut list);
        }
        Plan { steps: list.steps, begins: vec![] }
    }

    fn guess(&self, main: &Shape, sizes: &Sizes, list: &mut List) {
        let (width, inner, rows, pos) = (self.width, self.heads * HEAD, list.rows, list.pos);
        let conv = self.conv();
        let (x, a, folded, made) = (list.all(Buf::X, width), list.all(Buf::A, width), list.all(Buf::Folded, width), list.all(Buf::Made, conv.made() * conv.parts.count()));
        let (noise, by_row, by_number) = (list.all(Buf::Noise, width), [rows as u32, 1, 1], [(width / 256) as u32, rows as u32, 1]);
        list.step("noise".into(), || draft::keep(width, 0, 1), vec![pos, noise, x], by_number);
        list.step("normed 1".into(), || draft::normed(width, Sums::WHOLE, self.eps), vec![pos, noise, self.norm(0, Norm::Attention), a], by_row);
        let turns = list.all(Buf::HeadTurns, HEAD);
        for b in 0..self.blocks.len() {
            let product = |list: &mut List, m: Matrix, x: Slice, y: Buf| {
                let ((w, matrix), (of, cols)) = (self.matrix(b, m), self.size(m));
                let y = list.all(y, of * self.sums(m).count());
                list.product(w, (of, cols), matrix, x, y);
                y
            };
            let fold = |list: &mut List, mix: Matrix, base: Norm| {
                product(list, mix, a, Buf::Made);
                list.step("before".into(), || draft::before(conv), vec![pos, a, made, self.norm(b, base), folded], by_number);
            };
            let behind = |list: &mut List, out: Slice, m: Matrix, base: Norm, next: Slice| {
                let (out, of) = list.whole(width, self.sums(m), out);
                list.step(format!("behind {of}"), || draft::behind(conv, of, self.eps), vec![pos, out, made, self.norm(b, base), next, x, a], by_row);
            };
            fold(list, Matrix::Mix, Norm::Base);
            for (m, y) in [(Matrix::Q, Buf::Q), (Matrix::K, Buf::K), (Matrix::V, Buf::V)] {
                product(list, m, folded, y);
            }
            list.attention(&self.attention(sizes, b, turns), &mut |_| {});
            let mixed = list.all(Buf::Mixed, inner);
            let out = product(list, Matrix::O, mixed, Buf::Out);
            behind(list, out, Matrix::O, Norm::Base, self.norm(b, Norm::Feed));
            fold(list, Matrix::FeedMix, Norm::FeedBase);
            product(list, Matrix::Open, folded, Buf::Open);
            product(list, Matrix::Up, folded, Buf::Up);
            let hidden = list.swiglu(self.hidden, self.sums(Matrix::Open));
            let out = product(list, Matrix::Down, hidden, Buf::Out);
            let next = if b + 1 < self.blocks.len() { self.norm(b + 1, Norm::Attention) } else { self.end(1) };
            behind(list, out, Matrix::Down, Norm::FeedBase, next);
        }
        let (w, matrix) = self.matrix(0, Matrix::Gate);
        let gates = list.all(Buf::Gates, self.rank * self.sums(Matrix::Gate).count());
        list.product(w, (self.rank, width), matrix, a, gates);
        let ends = main.ends(list, a);
        let parts = list.sums((main.vocab, width));
        list.likely(main.vocab, parts, ends, draft::LEAST, 0.0);
    }

    /// What a guess leaves for `Pairs::walk`.
    pub fn left(&self, rows: usize) -> [Slice; 2] {
        let parts = self.sums(Matrix::Gate).count();
        [Slice { buf: Buf::Likely, at: 0, bytes: 4 * LIST * rows }, Slice { buf: Buf::Gates, at: 0, bytes: 4 * self.rank * parts * rows }]
    }
}

fn list_pos(buf: Buf) -> Slice {
    Slice { buf, at: 0, bytes: 16 }
}

/// Where row `i` of a head goes for the kernels, which turn neighbours: number i and its partner i + 64 side by side.
pub fn side_by_side(i: usize) -> usize {
    let (head, j) = (i / HEAD * HEAD, i % HEAD);
    head + if j < HEAD / 2 { 2 * j } else { 2 * (j - HEAD / 2) + 1 }
}

/// The two tables by which a token's score depends on the one before it, in BF16: as the file has them, or made so at the load.
pub struct Pairs {
    pub before: Vec<u8>,
    pub after: Vec<u8>,
    pub rank: usize,
    /// The sums that the gate's product leaves.
    pub sums: Sums,
}

/// Guesses, the likelier ones first: a tree, in which some stand side by side for the same place.
#[derive(Clone, Debug, Default)]
pub struct Guess {
    pub tokens: Vec<u32>,
    /// What each stands behind: 0 the text's last token, n the n-th of the guesses.
    pub behind: Vec<usize>,
    /// How likely it is right, and with it all that it stands behind.
    pub sure: Vec<f64>,
}

impl Guess {
    /// Which of them are the main line: what comes behind its end is likeliest the next of it.
    fn main(&self) -> impl Iterator<Item = bool> + '_ {
        let mut end = 0;
        self.behind.iter().enumerate().map(move |(i, &behind)| {
            let on = behind == end;
            end = if on { i + 1 } else { end };
            on
        })
    }

    /// The main line alone.
    pub fn line(&self) -> Guess {
        let on: Vec<usize> = self.main().enumerate().filter(|m| m.1).map(|m| m.0).collect();
        Guess { tokens: on.iter().map(|&i| self.tokens[i]).collect(), behind: (0..on.len()).collect(), sure: on.iter().map(|&i| self.sure[i]).collect() }
    }

    /// The first `some` as the rows of a run behind the token `last`, and the row that each stands behind: the main line first, so that its rows stand
    /// where they belong if it is right.
    pub fn rows(&self, last: u32, some: usize) -> (Vec<u32>, Vec<usize>) {
        let main: Vec<bool> = self.main().take(some).collect();
        let order: Vec<usize> = (0..some).filter(|&i| main[i]).chain((0..some).filter(|&i| !main[i])).collect();
        let mut row = vec![0; some + 1];
        order.iter().enumerate().for_each(|(at, &i)| row[i + 1] = at + 1);
        let tokens = [last].into_iter().chain(order.iter().map(|&i| self.tokens[i])).collect();
        (tokens, [0].into_iter().chain(order.iter().map(|&i| row[self.behind[i]])).collect())
    }
}

/// The sum of the products, sixteen running sums side by side.
#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0f32; 16];
    for (a, b) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        (0..16).for_each(|i| sums[i] = a[i].mul_add(b[i], sums[i]));
    }
    sums.iter().sum()
}

impl Pairs {
    fn row(&self, table: &[u8], token: u32) -> Vec<f32> {
        table[token as usize * 2 * self.rank..][..2 * self.rank].chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect()
    }

    /// The likeliest `most` guesses behind `last`, from what a run of the draft model of so many rows left at `Head::left`: a row's scores depend on the
    /// token before it, so each guess says anew what comes behind it.
    pub fn walk(&self, last: u32, rows: usize, most: usize, left: &[f32]) -> Guess {
        let (lists, gates) = left.split_at(LIST * rows);
        let mut read: Vec<Option<(Vec<(u32, f32)>, Vec<f32>)>> = vec![None; rows];
        let mut guess = Guess::default();
        // What could be guessed next: how likely it is, its token, what it stands behind, and its row of the draft model's.
        let mut open: Vec<(f64, u32, usize, usize)> = vec![];
        let (mut before, mut all, mut behind, mut row) = (last, 1.0, 0, 0);
        while guess.tokens.len() < most {
            row += 1;
            if row < rows {
                let (some, gate) = read[row].get_or_insert_with(|| {
                    let list: Vec<u32> = lists[row * LIST..(row + 1) * LIST].iter().map(|v| v.to_bits()).collect();
                    let mut some = draft::listed(&list).0;
                    some.truncate(draft::LEAST);
                    let gate = &gates[row * self.sums.count() * self.rank..][..self.sums.count() * self.rank];
                    (some, (0..self.rank).map(|r| self.sums.whole(|p| gate[p * self.rank + r])).collect())
                });
                let mut scores: Vec<(f32, u32)> = crate::nemo_kernels::fast(|| {
                    let mut by = self.row(&self.before, before);
                    by.iter_mut().zip(gate.iter()).for_each(|(b, g)| *b *= g);
                    some.iter().map(|&(token, sum)| (sum + dot(&self.row(&self.after, token), &by), token)).collect()
                });
                scores.sort_by(|a, b| b.0.total_cmp(&a.0));
                let parts: Vec<f32> = scores.iter().map(|s| (s.0 - scores[0].0).exp()).collect();
                let whole: f32 = parts.iter().sum();
                let likely = std::array::from_fn(|i| parts.get(i).map_or(0.0, |p| p / whole));
                open.extend(pace::right(likely).into_iter().zip(&scores).map(|(right, &(_, token))| (all * right, token, behind, row)));
            }
            let Some(next) = (0..open.len()).reduce(|best, i| if open[i].0 > open[best].0 { i } else { best }) else { break };
            (all, before, behind, row) = open.swap_remove(next);
            guess.tokens.push(before);
            guess.behind.push(behind);
            guess.sure.push(all);
            behind = guess.tokens.len();
        }
        guess
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tree_as_rows() {
        // The main line a, b, d; c beside b, e behind c; f beside a.
        let guess = Guess { tokens: vec![10, 11, 12, 13, 14, 15], behind: vec![0, 1, 1, 2, 3, 0], sure: vec![0.9, 0.5, 0.3, 0.28, 0.2, 0.05] };
        assert_eq!(guess.rows(9, 6), (vec![9, 10, 11, 13, 12, 14, 15], vec![0, 0, 1, 2, 1, 4, 0]));
        assert_eq!(guess.rows(9, 3), (vec![9, 10, 11, 12], vec![0, 0, 1, 1]));
        assert_eq!(guess.rows(9, 0), (vec![9], vec![0]));
        let line = guess.line();
        assert_eq!((line.tokens.clone(), line.behind.clone(), line.sure.clone()), (vec![10, 11, 13], vec![0, 1, 2], vec![0.9, 0.5, 0.28]));
        assert_eq!(line.rows(9, 3), (vec![9, 10, 11, 13], vec![0, 0, 1, 2]));
    }
}
