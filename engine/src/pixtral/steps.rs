//! NemoChonk-Nano's encoder as `super::encoder` runs it: its rooms, its steps, and a picture's way to them.
//!
//! ```text
//! begin       the patches' matrix, the norm
//! a block     q, k, v of all patches, a slice at a time, its q and k turned
//!             then for each slice of queries, a round at a time: scores, soft, values; the slice's output, added
//!             then for each slice: gate and up, gated, down, added
//! end         the merger's norm; four patches gathered to a row; the merger's matrix, the projection's two with GELU between
//! ```
//!
//! **Memory that is used twice.** Gate and up stand where q and k do, which no query reads any more by then; the patches' pixels where q
//! will be; a slice's keys, until they are turned, and the scores of a round where its output will be; behind the last block the normed
//! patches where k was, the gathered rows where q was, and the rows that are given back where v was. No step reads and writes one
//! buffer but in place.

use super::encoder::{Laid, List, Make, ROOMS, ROUND, Room, SHAPE, SLICE, Slice, Watch, Work, rows, slices, within};
use super::file::{ALIGN, In, Layout, Sizes, Span, Weights};
use super::kernels::{self, Places};
use super::size;
use crate::nemo_kernels::products::{self, End, Weights as Packed};
use crate::nemo_kernels::{Kernel, Pos};
use crate::vision::decode_rgba;
use std::io;
use std::path::Path;

/// The kernels, by their place in `kernels_of`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Run {
    Patch,
    Norm,
    /// A matrix of width by width: q, k, v and the attention's output.
    Square,
    Turn,
    Scores,
    Soft,
    Values,
    Added,
    Wide,
    Gated,
    Down,
    Gathered,
    Merger,
    First,
    Gelu,
    Second,
}

pub(crate) fn kernels_of(s: &Sizes) -> Vec<Kernel> {
    let product = |weights: Packed, rows: usize, cols: usize| products::product(weights, rows, cols, End::Plain, SHAPE);
    let (w, heads, head) = (s.width, s.heads, s.head());
    vec![
        product(Packed::F32, w, size::ROW),
        kernels::norm(w, s.eps),
        product(Packed::Bf16, w, w),
        kernels::turn(heads, head, Places::Grid),
        kernels::scores(heads, head),
        kernels::soft(heads),
        kernels::values(heads, head, false),
        kernels::added(w, false),
        product(Packed::Bf16, s.hidden, w),
        kernels::gated(s.hidden),
        product(Packed::Bf16, w, s.hidden),
        kernels::gathered(w, None),
        product(Packed::F32, w, 4 * w),
        product(Packed::Bf16, s.out, w),
        kernels::bent(s.out, false),
        product(Packed::Bf16, s.out, s.out),
    ]
}

/// Where the fixed tensors stand in their room, and its bytes.
struct Fixed {
    patch: Slice,
    pre_norm: Slice,
    merger_norm: Slice,
    table: Slice,
    bytes: usize,
}

impl Fixed {
    fn of(s: &Sizes) -> Fixed {
        let mut end = 0;
        let mut next = |bytes: usize| {
            let at = end;
            end = (at + bytes).next_multiple_of(ALIGN);
            Slice { room: Room::Fixed, at, bytes }
        };
        let (patch, pre_norm, merger_norm) = (next(4 * s.width * size::ROW), next(4 * s.width), next(4 * s.width));
        let table = next(4 * s.longest / size::PATCH * s.head());
        Fixed { patch, pre_norm, merger_norm, table, bytes: end }
    }
}

/// Bytes of each room for passes of up to `cap` tokens.
fn bytes_of(s: &Sizes, layout: &Layout, fixed: &Fixed, cap: usize) -> [usize; ROOMS] {
    let (n, w) = (4 * cap, s.width);
    let slice = n.min(SLICE);
    let hidden = slice * s.hidden;
    let numbers = |most: &[usize]| 4 * most.iter().max().expect("some");
    let mut b = [0; ROOMS];
    for (room, bytes) in [
        (Room::Weights, layout.room()),
        (Room::Fixed, fixed.bytes),
        (Room::Stream, 4 * n * w),
        (Room::Q, numbers(&[n * w, hidden, n * size::ROW])),
        (Room::K, numbers(&[n * w, hidden, cap * s.out])),
        (Room::V, numbers(&[n * w, cap * s.out])),
        (Room::Y, 4 * slice * w),
        (Room::U, numbers(&[slice * w, ROUND * s.heads * n])),
        (Room::Total, 4 * ROUND * s.heads),
    ] {
        b[room as usize] = bytes;
    }
    b
}


/// The encoder of a file: what its header says, and its small tensors.
pub struct Nemo {
    pub sizes: Sizes,
    layout: Layout,
    fixed: Fixed,
    /// `Room::Fixed`'s.
    small: Vec<f32>,
    /// The row of a break.
    pub row_break: Vec<f32>,
}

impl Nemo {
    pub fn open(path: &Path) -> io::Result<(Nemo, Weights)> {
        let (sizes, layout) = super::file::header(path)?;
        let weights = Weights::open(path)?;
        let fixed = Fixed::of(&sizes);
        let mut small = vec![0f32; fixed.bytes / 4];
        for (row, to) in weights.floats(layout.patch)?.chunks_exact(size::NUMBERS).zip(small.chunks_exact_mut(size::ROW)) {
            to[..size::NUMBERS].copy_from_slice(row);
        }
        for (at, v) in [(&fixed.pre_norm, weights.floats(layout.pre_norm)?), (&fixed.merger_norm, weights.floats(layout.merger_norm)?), (&fixed.table, size::turns(sizes.longest / size::PATCH, sizes.head(), sizes.base))] {
            small[at.at / 4..][..v.len()].copy_from_slice(&v);
        }
        let row_break = weights.floats(layout.row_break)?;
        Ok((Nemo { sizes, layout, fixed, small, row_break }, weights))
    }

    fn weight(&self, of: In) -> Slice {
        let (w, h) = (self.sizes.width, self.sizes.hidden);
        let bytes = match of {
            In::Ln1 | In::Ln2 => 4 * w,
            In::Q | In::K | In::V | In::Out => 2 * w * w,
            In::Gate | In::Up | In::Down => 2 * w * h,
        };
        Slice { room: Room::Weights, at: self.layout.block[of as usize], bytes }
    }

    fn begin(&self, n: usize, slice: usize) -> List {
        let (mut list, w) = (List::default(), self.sizes.width);
        for part in slices(n, slice) {
            let (count, y) = (part.len(), rows(Room::Y, 0..part.len(), w));
            list.product(Run::Patch as usize, "patch", [self.fixed.patch.clone(), rows(Room::Q, part.clone(), size::ROW), y.clone()], [w, size::ROW], count);
            list.norm(Run::Norm as usize, "pre", vec![y, self.fixed.pre_norm.clone(), rows(Room::Stream, part, w)], w, count);
        }
        list
    }

    fn block(&self, pictures: &[Laid], n: usize, slice: usize, round: usize) -> List {
        let (mut list, w, heads, hidden) = (List::default(), self.sizes.width, self.sizes.heads, self.sizes.hidden);
        for part in slices(n, slice) {
            let (count, y) = (part.len(), rows(Room::Y, 0..part.len(), w));
            list.norm(Run::Norm as usize, "ln1", vec![rows(Room::Stream, part.clone(), w), self.weight(In::Ln1), y.clone()], w, count);
            for (what, of, to) in [("q", In::Q, rows(Room::Q, part.clone(), w)), ("k", In::K, rows(Room::U, 0..count, w)), ("v", In::V, rows(Room::V, part.clone(), w))] {
                list.product(Run::Square as usize, what, [self.weight(of), y.clone(), to], [w, w], count);
            }
            for (p, its) in within(pictures, &part) {
                let pos = Pos { pos: (its.start - p.first) as u32, count: its.len() as u32, copy: p.patches as u32, to: p.across as u32 };
                let keys = rows(Room::U, its.start - part.start..its.end - part.start, w);
                list.step(Run::Turn as usize, "turn", vec![self.fixed.table.clone(), rows(Room::Q, its.clone(), w), keys, rows(Room::K, p.all(), w)], pos, kernels::turn_groups(heads, its.len()), 4 * its.len() * w);
            }
        }
        for part in slices(n, slice) {
            for (p, its) in within(pictures, &part) {
                list.attention([Run::Scores as usize, Run::Soft as usize, Run::Values as usize], heads, w, p, its, part.start, round, &[]);
            }
            let (count, y, u) = (part.len(), rows(Room::Y, 0..part.len(), w), rows(Room::U, 0..part.len(), w));
            list.product(Run::Square as usize, "attention", [self.weight(In::Out), y, u.clone()], [w, w], count);
            list.each(Run::Added as usize, "middle", vec![u, rows(Room::Stream, part, w)], w, count);
        }
        for part in slices(n, slice) {
            let (count, y, u) = (part.len(), rows(Room::Y, 0..part.len(), w), rows(Room::U, 0..part.len(), w));
            list.norm(Run::Norm as usize, "ln2", vec![rows(Room::Stream, part.clone(), w), self.weight(In::Ln2), y.clone()], w, count);
            let (gate, up) = (rows(Room::Q, 0..count, hidden), rows(Room::K, 0..count, hidden));
            list.product(Run::Wide as usize, "gate", [self.weight(In::Gate), y.clone(), gate.clone()], [hidden, w], count);
            list.product(Run::Wide as usize, "up", [self.weight(In::Up), y, up.clone()], [hidden, w], count);
            list.each(Run::Gated as usize, "gated", vec![up, gate.clone()], hidden, count);
            list.product(Run::Down as usize, "feed-forward", [self.weight(In::Down), gate, u.clone()], [w, hidden], count);
            list.each(Run::Added as usize, "block", vec![u, rows(Room::Stream, part, w)], w, count);
        }
        list
    }

    fn end(&self, pictures: &[Laid], n: usize, slice: usize) -> List {
        let (mut list, w, out) = (List::default(), self.sizes.width, self.sizes.out);
        for part in slices(n, slice) {
            list.norm(Run::Norm as usize, "normed", vec![rows(Room::Stream, part.clone(), w), self.fixed.merger_norm.clone(), rows(Room::K, part.clone(), w)], w, part.len());
        }
        for p in pictures {
            let (first, tokens) = (p.first / 4, p.patches / 4);
            let pos = Pos { pos: 0, count: tokens as u32, copy: p.patches as u32, to: p.across as u32 };
            list.step(Run::Gathered as usize, "merged", vec![rows(Room::K, p.all(), w), rows(Room::Q, first..first + tokens, 4 * w)], pos, kernels::groups_by_element(w, tokens), 4 * p.patches * w);
        }
        let last = |i: usize| Slice { room: Room::Weights, at: self.layout.last[i].to, bytes: self.layout.last[i].bytes };
        let [merger, first, second] = [last(0), last(1), last(2)];
        // The gathered rows are read whole before what stands in their other rooms is written over.
        for (run, what, matrix, from, to, sizes) in [
            (Run::Merger, "folded", merger, (Room::Q, 4 * w), (Room::V, w), [w, 4 * w]),
            (Run::First, "fc1", first, (Room::V, w), (Room::K, out), [out, w]),
            (Run::Second, "rows", second, (Room::K, out), (Room::V, out), [out, out]),
        ] {
            if run == Run::Second {
                for part in slices(n / 4, slice) {
                    let count = part.len();
                    list.each(Run::Gelu as usize, "act", vec![rows(Room::K, part, out)], out, count);
                }
            }
            for part in slices(n / 4, slice) {
                let count = part.len();
                list.product(run as usize, what, [matrix.clone(), rows(from.0, part.clone(), from.1), rows(to.0, part, to.1)], sizes, count);
            }
        }
        list
    }
}

impl Make for Nemo {
    fn out(&self) -> usize {
        self.sizes.out
    }

    fn most(&self) -> usize {
        (self.sizes.longest / size::UNIT).pow(2)
    }

    fn kernels(&self) -> Vec<Kernel> {
        kernels_of(&self.sizes)
    }

    fn bytes(&self, cap: usize) -> [usize; ROOMS] {
        bytes_of(&self.sizes, &self.layout, &self.fixed, cap)
    }

    fn fixed(&self) -> Vec<f32> {
        self.small.clone()
    }

    fn work(&self, pictures: &[Laid], slice: usize, round: usize) -> Work {
        let side = self.sizes.longest / size::PATCH;
        assert!(pictures.iter().all(|p| p.across <= side && p.patches / p.across <= side), "a picture longer than the table that turns");
        let n = pictures.iter().map(|p| p.patches).sum();
        let mut parts = vec![(vec![], 0)];
        parts.extend(self.layout.blocks.iter().map(|&at| (vec![Span { at, to: 0, bytes: self.layout.block_bytes, apart: false, made: None }], 1)));
        parts.push((self.layout.last.to_vec(), 2));
        Work { lists: vec![self.begin(n, slice), self.block(pictures, n, slice, round), self.end(pictures, n, slice)], parts }
    }

    fn grid(&self, w: usize, h: usize, cap: usize) -> [usize; 2] {
        let (w2, h2) = size::target(w, h, self.sizes.longest, cap);
        [w2 / size::UNIT, h2 / size::UNIT]
    }

    /// A picture is kept as its file: decoded, laid on white, resized and cut into patches here.
    fn ready(&self, grid: [usize; 2], held: &[u8], cap: usize, watch: Watch) -> Result<Vec<(Room, Vec<f32>)>, String> {
        let (w, h, rgba) = decode_rgba(held)?;
        let size = grid.map(|n| n * size::UNIT);
        if self.grid(w, h, cap) != grid {
            return Err(format!("a picture of {w} x {h} pixels is not one of {grid:?} tokens"));
        }
        let pixels = size::pixels(&size::on_white(rgba), [w, h], size, self.sizes.mean, self.sizes.std);
        watch("pixels", 0, &pixels);
        Ok(vec![(Room::Q, size::patches(&pixels, size))])
    }

    /// nx rows of a line of tokens, the row of a break, the next line, and so on, no break behind the last.
    fn lines(&self, tokens: &[f32], [nx, _]: [usize; 2]) -> Vec<f32> {
        tokens.chunks_exact(nx * self.sizes.out).collect::<Vec<_>>().join(&self.row_break[..])
    }

    fn rows(&self, [nx, ny]: [usize; 2]) -> usize {
        ny * (nx + 1) - 1
    }

    fn stages(&self) -> fn(&str, usize, usize) -> Option<String> {
        |what, binding, b| {
            Some(match (what, binding) {
                ("pixels" | "patch" | "pre" | "normed" | "merged" | "folded" | "fc1" | "act" | "rows", _) => what.to_string(),
                ("block", _) => format!("block_{b}"),
                ("q" | "k" | "v", _) if b == 0 => format!("{what}0"),
                ("turn", 2) if b == 0 => "qr0".to_string(),
                ("attention", _) if b == 0 => "att0".to_string(),
                ("middle", _) if b == 0 => "mid0".to_string(),
                ("feed-forward", _) if b == 0 => "ffn0".to_string(),
                _ => return None,
            })
        }
    }
}
