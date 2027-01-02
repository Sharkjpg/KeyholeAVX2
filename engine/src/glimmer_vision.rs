//! Muse Glimmer 1.5's picture encoder (a picture file whose projector is `muse-glimmer-1.5`): a picture in, a row of the text model's width out for
//! each of its tokens of 28 by 28 pixels. It runs as NemoChonk-Nano's does (`crate::pixtral`): its weights stay on the drive and go through one
//! small buffer of VRAM, a block at a time, for each picture. The text model fills the card by itself.
//!
//! ```text
//! begin       the patches' matrix, the learned table's rows added, the norm
//! a block     q, k, v of all patches, a slice at a time, its q and k turned
//!             then for each slice of queries, a round at a time: scores, soft, values; the slice's output, added
//!             then for each slice: up, GELU, down, added
//! end         the norm; four patches gathered to a row; three matrices with GELU between, each read when it is needed
//! ```
//!
//! 50 blocks of width 1,536 with 16 heads, every matrix with a bias and computed in Q8_0, which the load makes of other packings (`Span::made`), every norm about its mean. **Most blocks see windows**: a patch reads
//! the 32 by 32 patches of its own square of the picture. In every fourth block and in the last it reads the whole picture. So the patches stand
//! window behind window in all of the memory (`places::windows`): a window is then some rows one behind another, as a whole picture is, and the
//! same kernels take either.
//!
//! What was read where: the graph and the places in llama.cpp's `tools/mtmd` (`models/muse-glimmer.cpp`, `mtmd-graph.cpp`, `mtmd-subcontext.cpp`,
//! `mtmd-image.cpp`), written down as `lab/glimmer_vision.py`, which this encoder is held against.

use crate::gguf::{self, F32, Gguf, Q8_0};
use crate::gpu::Gpu;
use crate::nemo_kernels::products::{self, End, Weights as Packed};
use crate::nemo_kernels::{Kernel, Pos};
use crate::pixtral::Vision;
use crate::pixtral::encoder::{Laid, List, Make, ROOMS, ROUND, Room, SHAPE, SLICE, Slice, Watch, Work, rows, slices, within};
use crate::pixtral::file::{ALIGN, Span, Weights};
use crate::pixtral::kernels::{self, Places};
use crate::pixtral::size::{self, MERGE, PATCH, UNIT};
use crate::qwen4_vision::{Filter, resize_by};
use crate::vision::decode_rgba;
use std::io;
use std::path::Path;

pub mod places;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) mod tiny;

/// `clip.vision.projector_type` of its files.
pub const PROJECTOR: &str = "muse-glimmer-1.5";
/// Every so many blocks one sees the whole picture. No setting of the file says it.
const EVERY: usize = 4;
/// The most tokens of a picture that can be asked for: the most that llama.cpp takes.
pub const MOST: usize = 4096;

/// The sizes of an encoder.
#[derive(Clone, PartialEq, Debug)]
pub struct Sizes {
    pub width: usize,
    pub heads: usize,
    /// Hidden numbers of a feed-forward part.
    pub hidden: usize,
    /// Numbers of a token between the matrices behind the last block, and of its row: the text model's width.
    pub middle: usize,
    pub out: usize,
    pub blocks: usize,
    /// Patches of a window's side, and places of the learned table's.
    pub side: usize,
    pub eps: f32,
}

/// A block's tensors, in the order that they lie in the memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum In {
    Ln1,
    Ln1Bias,
    Q,
    QBias,
    K,
    KBias,
    V,
    VBias,
    Out,
    OutBias,
    Ln2,
    Ln2Bias,
    Up,
    UpBias,
    Down,
    DownBias,
}

/// A tensor: its name, its columns and, of a matrix, its rows.
type Named = (&'static str, usize, Option<usize>);

impl Sizes {
    fn head(&self) -> usize {
        self.width / self.heads
    }

    /// In the order of `In`.
    fn tensors(&self) -> [Named; 16] {
        let (w, h) = (self.width, self.hidden);
        let (square, line) = (Some(w), None);
        [
            ("ln1.weight", w, line),
            ("ln1.bias", w, line),
            ("attn_q.weight", w, square),
            ("attn_q.bias", w, line),
            ("attn_k.weight", w, square),
            ("attn_k.bias", w, line),
            ("attn_v.weight", w, square),
            ("attn_v.bias", w, line),
            ("attn_out.weight", w, square),
            ("attn_out.bias", w, line),
            ("ln2.weight", w, line),
            ("ln2.bias", w, line),
            ("ffn_up.weight", w, Some(h)),
            ("ffn_up.bias", h, line),
            ("ffn_down.weight", h, square),
            ("ffn_down.bias", w, line),
        ]
    }

    /// Bytes of each room for passes of up to `cap` tokens.
    fn rooms(&self, layout: &Layout, cap: usize) -> [usize; ROOMS] {
        let (s, n, w) = (self, 4 * cap, self.width);
        let slice = n.min(SLICE);
        let numbers = |most: &[usize]| 4 * most.iter().max().expect("some");
        let mut b = [0; ROOMS];
        for (room, bytes) in [
            (Room::Weights, layout.room(s)),
            // The patches' matrix and the four rows of the norms outside the blocks (`open`).
            (Room::Fixed, (4 * w * size::ROW).next_multiple_of(ALIGN) + 4 * (4 * w).next_multiple_of(ALIGN)),
            (Room::Stream, 4 * n * w),
            (Room::Q, numbers(&[n * w, slice * s.hidden, n * size::ROW])),
            (Room::K, numbers(&[n * w, cap * s.middle])),
            (Room::V, numbers(&[n * w, cap * s.middle, cap * s.out])),
            (Room::Y, 4 * slice * w),
            (Room::U, numbers(&[slice * w, ROUND * s.heads * n])),
            (Room::Total, 4 * SLICE * s.heads),
            (Room::Turns, 4 * n * s.head()),
        ] {
            b[room as usize] = bytes;
        }
        b
    }

    /// Whether the patches of block `b` see the whole picture, not their window alone.
    fn whole(&self, b: usize) -> bool {
        (b + 1) % EVERY == 0 || b + 1 == self.blocks
    }

    /// Of the header `g`, or what in it this encoder does not take.
    fn of(g: &Gguf) -> Result<Sizes, String> {
        let int = |key: &str| g.ints.get(&format!("clip.vision.{key}")).map(|&v| v as usize).ok_or_else(|| format!("it has no clip.vision.{key}"));
        let float = |key: &str| g.floats.get(&format!("clip.vision.{key}")).copied().ok_or_else(|| format!("it has no clip.vision.{key}"));
        let dims = |name: &str| g.tensors.get(name).map(|t| t.dims.iter().map(|&d| d as usize).collect::<Vec<_>>()).ok_or_else(|| format!("it has no tensor {name}"));
        let (table, first) = (dims("v.position_embd.weight")?, dims("mm.0.weight")?);
        let s = Sizes {
            width: int("embedding_length")?,
            heads: int("attention.head_count")?,
            hidden: int("feed_forward_length")?,
            middle: first.get(1).copied().unwrap_or(0),
            out: int("projection_dim")?,
            blocks: int("block_count")?,
            side: table.get(1).map_or(0, |n| n.isqrt()),
            eps: float("attention.layer_norm_epsilon")? as f32,
        };
        let plain = ["image_mean", "image_std"].iter().all(|key| (0..3).all(|c| float(&format!("{key}[{c}]")) == Ok(0.5)));
        if (int("patch_size")?, int("spatial_merge_size")?) != (PATCH, MERGE) || !plain {
            return Err(format!("this encoder takes patches of {PATCH} pixels, {MERGE} by {MERGE} of them a token, and pixels about a mean of 0.5 with a deviation of 0.5"));
        }
        let fits = s.width > 0 && s.width % 64 == 0 && s.heads > 0 && s.width % s.heads == 0 && s.head() % 16 == 0 && s.side > 0 && s.side % 2 == 0 && table[1..] == [s.side * s.side];
        if !fits || [s.hidden, s.middle, s.out].iter().any(|&n| n == 0 || n % 64 != 0) || s.blocks == 0 {
            return Err(format!("its sizes are not ones the kernels take: a width of {} in {} heads, {} hidden numbers, rows of {} by way of {}, {} blocks, a table of {:?}", s.width, s.heads, s.hidden, s.out, s.middle, s.blocks, table));
        }
        Ok(s)
    }
}

/// Where the weights lie: in the file, and in the memory that a block's tensors or one matrix behind the last block are read into.
pub struct Layout {
    /// A block's tensors in the memory, in the order of `In`.
    block: Vec<Slice>,
    /// Each block's tensors in the file.
    blocks: Vec<Vec<Span>>,
    /// The three matrices behind the last block, each at the beginning of the memory when its turn comes.
    last: [Span; 3],
    /// The patches' matrix in its two moments, which a still picture fills alike; the learned table; the norms outside the blocks, weight and bias.
    patch: [Span; 2],
    table: Span,
    pre_norm: [Span; 2],
    post_norm: [Span; 2],
}

/// Bytes of a matrix in Q8_0 in VRAM.
fn packed(rows: usize, cols: usize) -> usize {
    products::bytes(Packed::Q8, rows, cols)
}

impl Layout {
    fn of(g: &Gguf, s: &Sizes) -> Result<Layout, String> {
        let find = |name: &str, typ: u32, dims: &[usize]| -> Result<Span, String> {
            let t = g.tensors.get(name).ok_or_else(|| format!("it has no tensor {name}"))?;
            if !gguf::dequantizes(t.typ) || t.dims.iter().map(|&d| d as usize).ne(dims.iter().copied()) {
                return Err(format!("{name} is {} {:?}, where the encoder reads {} {dims:?}", gguf::type_name(t.typ), t.dims, gguf::type_name(typ)));
            }
            let bytes = gguf::row_bytes(typ, dims[0]) * dims[1..].iter().product::<usize>();
            Ok(Span { at: t.offset, to: 0, bytes, apart: typ == Q8_0, made: (t.typ != typ).then_some((t.typ, dims[0])) })
        };
        let mut end = 0;
        let block: Vec<Slice> = s.tensors().iter().map(|&(_, cols, rows)| {
            let (at, bytes) = (end, rows.map_or(4 * cols, |rows| packed(rows, cols)));
            end = (at + bytes).next_multiple_of(ALIGN);
            Slice { room: Room::Weights, at, bytes }
        }).collect();
        let of_block = |b: usize| s.tensors().iter().zip(&block).map(|((name, cols, rows), place)| {
            let name = format!("v.blk.{b}.{name}");
            let span = match rows {
                Some(rows) => find(&name, Q8_0, &[*cols, *rows]),
                None => find(&name, F32, &[*cols]),
            };
            Ok(Span { to: place.at, ..span? })
        }).collect::<Result<Vec<Span>, String>>();
        let norm = |name: &str| Ok::<_, String>([find(&format!("{name}.weight"), F32, &[s.width])?, find(&format!("{name}.bias"), F32, &[s.width])?]);
        let kernel = [PATCH, PATCH, 3, s.width];
        Ok(Layout {
            blocks: (0..s.blocks).map(of_block).collect::<Result<_, _>>()?,
            block,
            last: [find("mm.0.weight", Q8_0, &[MERGE * MERGE * s.width, s.middle])?, find("mm.1.weight", Q8_0, &[s.middle, s.middle])?, find("mm.2.weight", Q8_0, &[s.middle, s.out])?],
            patch: [find("v.patch_embd.weight", F32, &kernel)?, find("v.patch_embd.weight.1", F32, &kernel)?],
            table: find("v.position_embd.weight", F32, &[s.width, s.side * s.side])?,
            pre_norm: norm("v.pre_ln")?,
            post_norm: norm("v.post_ln")?,
        })
    }

    /// The most bytes of weights that are in use at once.
    fn room(&self, s: &Sizes) -> usize {
        let block = self.block.last().expect("a block's tensors");
        [block.at + block.bytes, packed(s.middle, MERGE * MERGE * s.width), packed(s.middle, s.middle), packed(s.out, s.middle)].into_iter().max().expect("four")
    }
}

/// What the file's header says, or why this encoder does not take the file. None of its weights are read.
pub fn header(path: &Path) -> io::Result<(Sizes, Layout)> {
    let g = gguf::read(path)?;
    Sizes::of(&g).and_then(|s| Layout::of(&g, &s).map(|l| (s, l))).map_err(|what| io::Error::new(io::ErrorKind::InvalidData, format!("{}: {what}", path.display())))
}

/// Bytes of VRAM that the encoder of the file at `path` will take for pictures of up to `cap` tokens, by the file's header.
pub fn room(path: &Path, cap: usize) -> io::Result<usize> {
    let (sizes, layout) = header(path)?;
    Ok(sizes.rooms(&layout, cap.clamp(1, MOST)).iter().sum())
}

/// A picture's grid of tokens, at most `cap` of them, and its pixels at that size, [28 ny][28 nx][3] of 8 bits, by Pillow's Lanczos filter; None if it
/// cannot be read. Its transparent parts are laid on white.
pub fn hold(file: &[u8], cap: usize) -> Option<([usize; 2], Vec<u8>)> {
    let (w, h, rgba) = decode_rgba(file).ok()?;
    let grid = places::target(w, h, cap);
    let (rgb, [w2, h2]) = (size::on_white(rgba), grid.map(|n| n * UNIT));
    Some((grid, if [w2, h2] == [w, h] { rgb } else { resize_by(Filter::Lanczos, &rgb, w, h, w2, h2) }))
}

/// The kernels, by their place in `kernels_of`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Run {
    Patch,
    Placed,
    Norm,
    /// A matrix of width by width: q, k, v and the attention's output.
    Square,
    Turn,
    Scores,
    Soft,
    Values,
    Added,
    Up,
    Hidden,
    Down,
    Gathered,
    First,
    Second,
    Third,
    Gelu,
}

pub(crate) fn kernels_of(s: &Sizes) -> Vec<Kernel> {
    let product = |weights: Packed, rows: usize, cols: usize| products::product(weights, rows, cols, End::Plain, SHAPE);
    let (w, heads, head) = (s.width, s.heads, s.head());
    vec![
        product(Packed::F32, w, size::ROW),
        kernels::added(w, false),
        kernels::centred(w, s.eps),
        product(Packed::Q8, w, w),
        kernels::turn(heads, head, Places::Listed),
        kernels::scores(heads, head),
        kernels::soft(heads),
        kernels::values(heads, head, true),
        kernels::added(w, true),
        product(Packed::Q8, s.hidden, w),
        kernels::bent(s.hidden, true),
        product(Packed::Q8, w, s.hidden),
        kernels::gathered(w, Some(s.side)),
        product(Packed::Q8, s.middle, MERGE * MERGE * w),
        product(Packed::Q8, s.middle, s.middle),
        product(Packed::Q8, s.out, s.middle),
        kernels::bent(s.middle, false),
    ]
}

/// The encoder of a file: what its header says, and its small tensors.
struct Glimpse {
    sizes: Sizes,
    layout: Layout,
    /// `Room::Fixed`: the patches' matrix, its rows filled up to whole units, and the two norms outside the blocks.
    small: Vec<f32>,
    patch: Slice,
    pre_norm: [Slice; 2],
    post_norm: [Slice; 2],
    /// The learned table, [side * side][width].
    table: Vec<f32>,
}

/// Opens the encoder of the picture file at `path` for pictures of up to `cap` tokens (`Vision::open`).
pub fn open(path: &Path, gpu: Option<&Gpu>, cap: usize) -> io::Result<Vision> {
    let (sizes, layout) = header(path)?;
    let weights = Weights::open(path)?;
    let (w, mut small) = (sizes.width, vec![]);
    let mut put = |numbers: &[f32]| {
        let slice = Slice { room: Room::Fixed, at: 4 * small.len(), bytes: 4 * numbers.len() };
        small.extend(numbers);
        small.resize(small.len().next_multiple_of(ALIGN / 4), 0.0);
        slice
    };
    let [one, other] = [weights.floats(layout.patch[0])?, weights.floats(layout.patch[1])?];
    let mut patch = vec![0f32; w * size::ROW];
    for ((to, a), b) in patch.chunks_exact_mut(size::ROW).zip(one.chunks_exact(size::NUMBERS)).zip(other.chunks_exact(size::NUMBERS)) {
        to.iter_mut().zip(a.iter().zip(b)).for_each(|(to, (a, b))| *to = a + b);
    }
    let patch = put(&patch);
    let [a, b, c, d] = [layout.pre_norm[0], layout.pre_norm[1], layout.post_norm[0], layout.post_norm[1]].map(|span| weights.floats(span));
    let (pre_norm, post_norm) = ([put(&a?), put(&b?)], [put(&c?), put(&d?)]);
    let table = weights.floats(layout.table)?;
    Vision::of(Box::new(Glimpse { sizes, layout, small, patch, pre_norm, post_norm, table }), weights, gpu, cap)
}

impl Glimpse {
    fn weight(&self, of: In) -> Slice {
        self.layout.block[of as usize].clone()
    }

    fn begin(&self, n: usize, slice: usize) -> List {
        let (mut list, w) = (List::default(), self.sizes.width);
        for part in slices(n, slice) {
            let (count, y, x) = (part.len(), rows(Room::Y, 0..part.len(), w), rows(Room::Stream, part.clone(), w));
            list.product(Run::Patch as usize, "patch", [self.patch.clone(), rows(Room::Q, part, size::ROW), y.clone()], [w, size::ROW], count);
            // The table's rows were written into the stream, whose first numbers this makes.
            list.each(Run::Placed as usize, "placed", vec![x.clone(), y.clone()], w, count);
            let [scale, bias] = self.pre_norm.clone();
            list.norm(Run::Norm as usize, "pre", vec![y, scale, bias, x], w, count);
        }
        list
    }

    /// A block whose patches see those of their span of `seen`: the pictures, or their windows.
    fn block(&self, seen: &[Laid], n: usize, slice: usize, round: usize) -> List {
        let (mut list, w, heads, hidden) = (List::default(), self.sizes.width, self.sizes.heads, self.sizes.hidden);
        let run = |r: Run| r as usize;
        for part in slices(n, slice) {
            let (count, y) = (part.len(), rows(Room::Y, 0..part.len(), w));
            list.norm(run(Run::Norm), "ln1", vec![rows(Room::Stream, part.clone(), w), self.weight(In::Ln1), self.weight(In::Ln1Bias), y.clone()], w, count);
            for (what, of, to) in [("q", In::Q, rows(Room::Q, part.clone(), w)), ("k", In::K, rows(Room::U, 0..count, w)), ("v", In::V, rows(Room::V, part.clone(), w))] {
                list.product(run(Run::Square), what, [self.weight(of), y.clone(), to], [w, w], count);
            }
            for (p, its) in within(seen, &part) {
                let pos = Pos { pos: (its.start - p.first) as u32, count: its.len() as u32, copy: p.patches as u32, to: p.across as u32 };
                let keys = rows(Room::U, its.start - part.start..its.end - part.start, w);
                let slices = vec![rows(Room::Turns, p.all(), self.sizes.head()), rows(Room::Q, its.clone(), w), keys, rows(Room::K, p.all(), w), self.weight(In::QBias), self.weight(In::KBias)];
                list.step(run(Run::Turn), "turn", slices, pos, kernels::turn_groups(heads, its.len()), 4 * its.len() * w);
            }
        }
        for part in slices(n, slice) {
            for (p, its) in within(seen, &part) {
                // As many queries at a time as the scores' memory has room for: it is made for `round` of a picture of all n patches.
                let fit = (round * n / p.patches).min(slice);
                let round = if fit < 16 { fit } else { fit / 16 * 16 };
                list.attention([run(Run::Scores), run(Run::Soft), run(Run::Values)], heads, w, p, its, part.start, round, &[self.weight(In::VBias)]);
            }
            let (count, y, u) = (part.len(), rows(Room::Y, 0..part.len(), w), rows(Room::U, 0..part.len(), w));
            list.product(run(Run::Square), "attention", [self.weight(In::Out), y, u.clone()], [w, w], count);
            list.each(run(Run::Added), "middle", vec![u, rows(Room::Stream, part, w), self.weight(In::OutBias)], w, count);
        }
        for part in slices(n, slice) {
            let (count, y, u) = (part.len(), rows(Room::Y, 0..part.len(), w), rows(Room::U, 0..part.len(), w));
            list.norm(run(Run::Norm), "ln2", vec![rows(Room::Stream, part.clone(), w), self.weight(In::Ln2), self.weight(In::Ln2Bias), y.clone()], w, count);
            let up = rows(Room::Q, 0..count, hidden); // no query is read any more
            list.product(run(Run::Up), "up", [self.weight(In::Up), y, up.clone()], [hidden, w], count);
            list.each(run(Run::Hidden), "hidden", vec![up.clone(), self.weight(In::UpBias)], hidden, count);
            list.product(run(Run::Down), "feed-forward", [self.weight(In::Down), up, u.clone()], [w, hidden], count);
            list.each(run(Run::Added), "block", vec![u, rows(Room::Stream, part, w), self.weight(In::DownBias)], w, count);
        }
        list
    }

    /// Behind the last block, three lists, one for each matrix. The gathered rows stand where the queries were, and what the matrices make goes to and
    /// fro between the values' room and the keys'.
    fn ends(&self, pictures: &[Laid], n: usize, slice: usize) -> [List; 3] {
        let (w, middle, out) = (self.sizes.width, self.sizes.middle, self.sizes.out);
        let mut lists: [List; 3] = Default::default();
        for part in slices(n, slice) {
            let [scale, bias] = self.post_norm.clone();
            lists[0].norm(Run::Norm as usize, "normed", vec![rows(Room::Stream, part.clone(), w), scale, bias, rows(Room::K, part.clone(), w)], w, part.len());
        }
        for p in pictures {
            let (first, tokens) = (p.first / 4, p.patches / 4);
            let pos = Pos { pos: 0, count: tokens as u32, copy: p.patches as u32, to: p.across as u32 };
            lists[0].step(Run::Gathered as usize, "merged", vec![rows(Room::K, p.all(), w), rows(Room::Q, first..first + tokens, 4 * w)], pos, kernels::groups_by_element(w, tokens), 4 * p.patches * w);
        }
        for (list, (run, what, from, to)) in lists.iter_mut().zip([
            (Run::First, "fc0", (Room::Q, 4 * w), (Room::V, middle)),
            (Run::Second, "fc1", (Room::V, middle), (Room::K, middle)),
            (Run::Third, "rows", (Room::K, middle), (Room::V, out)),
        ]) {
            let matrix = Slice { room: Room::Weights, at: 0, bytes: packed(to.1, from.1) };
            for part in slices(n / 4, slice) {
                let count = part.len();
                list.product(run as usize, what, [matrix.clone(), rows(from.0, part.clone(), from.1), rows(to.0, part.clone(), to.1)], [to.1, from.1], count);
                if run != Run::Third {
                    list.each(Run::Gelu as usize, "gelu", vec![rows(to.0, part, to.1)], to.1, count);
                }
            }
        }
        lists
    }
}

impl Make for Glimpse {
    fn out(&self) -> usize {
        self.sizes.out
    }

    fn most(&self) -> usize {
        MOST
    }

    fn kernels(&self) -> Vec<Kernel> {
        kernels_of(&self.sizes)
    }

    fn bytes(&self, cap: usize) -> [usize; ROOMS] {
        self.sizes.rooms(&self.layout, cap)
    }

    fn fixed(&self) -> Vec<f32> {
        self.small.clone()
    }

    fn work(&self, pictures: &[Laid], slice: usize, round: usize) -> Work {
        let n = pictures.iter().map(|p| p.patches).sum();
        let windows: Vec<Laid> = pictures.iter().flat_map(|p| {
            let own = places::windows([p.across, p.patches / p.across], self.sizes.side).1;
            own.into_iter().map(|w| Laid { first: p.first + w.first, ..w })
        }).collect();
        let mut parts = vec![(vec![], 0)];
        parts.extend(self.layout.blocks.iter().enumerate().map(|(b, spans)| (spans.clone(), if self.sizes.whole(b) { 2 } else { 1 })));
        parts.extend(self.layout.last.iter().zip(3..).map(|(span, list)| (vec![*span], list)));
        let [first, second, third] = self.ends(pictures, n, slice);
        Work { lists: vec![self.begin(n, slice), self.block(&windows, n, slice, round), self.block(pictures, n, slice, round), first, second, third], parts }
    }

    fn grid(&self, w: usize, h: usize, cap: usize) -> [usize; 2] {
        places::target(w, h, cap)
    }

    /// A picture is kept as its pixels, resized (`hold`).
    fn ready(&self, grid: [usize; 2], held: &[u8], _cap: usize, watch: Watch) -> Result<Vec<(Room, Vec<f32>)>, String> {
        let [w, h] = grid.map(|n| n * UNIT);
        if held.len() != 3 * w * h {
            return Err(format!("a picture of {} bytes is not one of {grid:?} tokens", held.len()));
        }
        let scaled: [f32; 256] = std::array::from_fn(|v| (v as f32 / 255.0 - 0.5) / 0.5);
        let pixels: Vec<f32> = held.iter().map(|&v| scaled[v as usize]).collect();
        watch("pixels", 0, &pixels);
        let patches = grid.map(|n| n * MERGE);
        let (order, _) = places::windows(patches, self.sizes.side);
        Ok(vec![
            (Room::Q, size::patches_at(&pixels, w, &order)),
            (Room::Stream, places::resampled(&self.table, self.sizes.side, patches, &order)),
            (Room::Turns, places::turns(&order, self.sizes.head())),
        ])
    }

    fn stages(&self) -> fn(&str, usize, usize) -> Option<String> {
        |what, binding, b| {
            Some(match (what, binding) {
                ("pixels" | "patch" | "pre" | "normed" | "merged" | "fc0" | "fc1" | "rows", _) => what.to_string(),
                ("block", _) => format!("block_{b}"),
                ("turn", 2) if b == 0 => "qr0".to_string(),
                ("middle", _) if b == 0 => "mid0".to_string(),
                _ => return None,
            })
        }
    }
}
