//! A run of the model as data: its kernels in their order, each with the places of the buffers it is bound to. The card carries it out, or the
//! kernels' twins do, with the same bits.

use super::head::Head;
use super::shape::{ALIGN, Matrix, Norm, POST_EPS, Shape};
use crate::glimmer_kernels::attention::{self, BLOCK, HEAD, Piece, Sight, Turn};
use crate::glimmer_kernels::{self, draft};
use crate::nemo_kernels::products::Weights;
use crate::nemo_kernels::{Access, Kernel};
use crate::slabs::{self, Sums};
use std::collections::HashMap;
use std::sync::Arc;

/// The memory of a load.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Buf {
    /// A block's matrices, one behind another (`matrix`), and the output matrix.
    Matrices(u8),
    Output,
    /// Every norm (`norm`), and the output's.
    Norms,
    /// The packings' tables (`Shape::tables`).
    Tables,
    /// A block's keys, then its values; and in RAM those of all positions, where the card holds only the last ones of a block without a window.
    Cache(u8),
    Old(u8),
    /// What the processor writes before a run: the position and the rows; the turning's cosines and sines; x and what the first block takes.
    Pos,
    Turns,
    X,
    A,
    /// The attention's pieces, written once.
    Pieces,
    /// What each row of a run sees of it (`attention::lines`), and which of its rows turned out to be the text (`attention::settle`).
    Lines,
    Path,
    /// The inputs of the next products as whole numbers (`slabs::fix`), the draft model's too.
    Fixed,
    /// What the kernels of a run leave for each other.
    Q,
    Gate,
    K,
    V,
    Queries,
    Values,
    Sums,
    Totals,
    Mixed,
    Out,
    /// `Out` with its parts added up, where they are many.
    Added,
    Open,
    Up,
    Hidden,
    Ends,
    /// [row][vocabulary]
    Logits,
    /// The draft model's: a block's matrices, those that no block has (`Head::matrix`), its norms and the convolutions' weights, a block's keys and values.
    HeadMatrices(u8),
    HeadEnds,
    HeadNorms,
    HeadCache(u8),
    /// What the processor writes before it runs: for the rows that it takes from the main model, and for its own.
    FedPos,
    FedTurns,
    HeadPos,
    HeadTurns,
    /// The embedding of the last token and the masks behind it.
    Noise,
    /// The features that the main model's runs leave for it, [row][slots][width]; the same through its first product, and normed.
    Kept,
    Fused,
    Fed,
    /// Each block's keys and values of those rows.
    FedKeys,
    FedValues,
    /// A block's normed input behind its convolution, and the convolution's weights.
    Folded,
    Made,
    /// [row][part][rank]; each span's greatest; the likely tokens.
    Gates,
    Tops,
    Likely,
}

/// A place of a buffer, in bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Slice {
    pub buf: Buf,
    pub at: usize,
    pub bytes: usize,
}

pub struct Step {
    pub kernel: Arc<Kernel>,
    pub binds: Vec<Slice>,
    pub groups: [u32; 3],
}

/// A run's kernels in their order, and the place where each block's begin.
pub struct Plan {
    pub steps: Vec<Step>,
    pub begins: Vec<usize>,
}

/// What a load is made for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Sizes {
    /// The positions of the context: those that the blocks without a window hold.
    pub ctx: usize,
    /// The positions of theirs that the card holds: all, or a multiple of `PIECE`, two of them at least. A position lies at its number modulo this. The
    /// last pieces are read there but for one: it has room for a context that goes back by less than a piece, whose first piece is then still there.
    pub held: usize,
    /// The blocks, the last ones, whose matrices lie in RAM, where the card reads them for every run.
    pub aside: usize,
    /// The positions that a block with a window holds, a multiple of 256: the window, the longest run and how far a context can go back.
    pub ring: usize,
    /// The rows of the longest run, and of the longest that leaves its logits.
    pub rows: usize,
    pub ends: usize,
}

/// The positions of the attention's pieces in a long context, and in one that is within `SMALL`.
pub const PIECE: usize = 8192;
const SMALL: usize = 2048;

/// A kind of run: what its list of kernels follows from.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Run {
    /// The rows that its kernels have room for.
    pub rows: usize,
    /// The positions that the blocks without a window look at (`Run::of`).
    pub deep: usize,
    pub logits: Logits,
    /// Its products' inputs are rounded to a byte (`slabs::coarse`).
    pub rounded: bool,
}

/// What a run leaves of its rows' logits.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Logits {
    None,
    /// The likely tokens of each row, at least `WEIGHED` (`Buf::Likely`).
    Likely,
    /// All (`Buf::Logits`).
    Whole,
}

/// The greatest logits of a row that a pick can weigh at the most, for the likely ones to be enough; and how far below the last of them the sums
/// of those go that are listed with them, so that none is missing whose logit is the same but for its rounding.
pub const WEIGHED: usize = 64;
const SPARE: f32 = 0.02;

impl Run {
    /// The kind for a run that ends at position `end` of the context.
    pub fn of(rows: usize, end: usize, logits: Logits, sizes: &Sizes) -> Run {
        Run { rows, deep: (if end <= SMALL { SMALL } else { end.next_multiple_of(PIECE) }).min(sizes.ctx), logits, rounded: false }
    }
}

impl Sizes {
    /// The pieces that a run reads in RAM, the oldest ones, of so many that it looks at.
    fn old(&self, pieces: usize) -> usize {
        if self.held < self.ctx { (pieces + 1).saturating_sub(self.held / PIECE) } else { 0 }
    }

    /// The positions that RAM has room for.
    pub fn kept(&self) -> usize {
        self.ctx.next_multiple_of(PIECE)
    }
}

/// Which list of kernels a run is.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Kind {
    /// The main model.
    Main(Run),
    /// The whole logits of a run of so many rows that left the likely ones.
    Whole(usize),
    /// The draft model: rows of the main model taken in, then a guess of so many rows, or none.
    Head { fed: usize, rows: usize },
    /// The rows of a run that turned out to be the text moved to their positions.
    Settle,
}

/// Kernels made, by what they are made from: a load's texts are written once.
#[derive(Default)]
pub struct Kernels(HashMap<String, Arc<Kernel>>);

impl Kernels {
    fn get(&mut self, key: String, make: impl FnOnce() -> Kernel) -> Arc<Kernel> {
        self.0.entry(key).or_insert_with(|| Arc::new(make())).clone()
    }

    /// Those of runs of these lengths, at the beginning of a context and at its end, and of the draft model's; long prompts read `rounded` or not.
    pub fn of(shape: &Shape, sizes: &Sizes, tables: &Tables, head: Option<&Head>, lengths: &[usize], rounded: bool) -> Kernels {
        let mut all = Kernels::default();
        for &rows in lengths {
            for end in [rows, sizes.ctx] {
                let logits = if rows > sizes.ends { Logits::None } else { Logits::Likely };
                shape.plan(sizes, Run { rounded: rounded && rows == super::READ, ..Run::of(rows, end, logits, sizes) }, tables, head.map_or(&[], |h| &h.taps), &mut all);
            }
            if let Some(h) = head {
                h.plan(shape, sizes, rows, if rows > h.rows { 0 } else { rows.max(2) }, tables, &mut all);
            }
        }
        if let Some(h) = head {
            shape.plan_settle(sizes, h.taps.len(), tables, &mut all);
        }
        all
    }

    pub fn all(&self) -> impl Iterator<Item = &Arc<Kernel>> {
        self.0.values()
    }
}

/// The tables of the packings, each once, and where they lie in `Buf::Tables`.
pub struct Tables(pub Vec<(Weights, Slice, Vec<u32>)>);

impl Tables {
    pub fn of(packings: impl Iterator<Item = Weights>) -> Tables {
        let (mut all, mut at): (Vec<(Weights, Slice, Vec<u32>)>, usize) = (vec![], 0);
        for w in packings {
            if all.iter().all(|(have, ..)| *have != w) {
                let table = slabs::table(w);
                let table = if table.is_empty() { vec![0; 4] } else { table };
                let bytes = 4 * table.len();
                all.push((w, Slice { buf: Buf::Tables, at, bytes }, table));
                at += bytes.next_multiple_of(ALIGN);
            }
        }
        Tables(all)
    }

    pub fn bytes(&self) -> usize {
        self.0.last().map_or(0, |(_, s, _)| s.at + s.bytes)
    }
}

/// The kernels of a run while they are listed: `rows` rows, whose position and number stand at `pos`.
pub struct List<'a> {
    pub kernels: &'a mut Kernels,
    pub tables: &'a Tables,
    pub pos: Slice,
    pub rows: usize,
    pub steps: Vec<Step>,
    /// What stands at `Buf::Fixed` as whole numbers.
    pub fixed: Option<Slice>,
    /// These are of one byte, not two.
    pub rounded: bool,
}

/// The attention of a block: its queries, keys and values are made; what it leaves stands in `Buf::Mixed`.
pub struct Attention {
    pub sight: Sight,
    /// Keys and values.
    pub cache: [Slice; 2],
    /// Those of all positions in RAM, the positions there is room for, and the pieces that are read there.
    pub old: Option<([Slice; 2], usize, usize)>,
    /// The norms of the queries and keys.
    pub norms: [Slice; 2],
    /// The sums that the products left which made them: the queries and the gate, the keys and the values.
    pub sums: Sums,
    pub key_sums: Sums,
    pub eps: f32,
    pub turns: Option<Slice>,
    /// What each row sees of the run; None: all of it.
    pub lines: Option<Slice>,
    pub gated: bool,
    /// Pieces of positions.
    pub pieces: usize,
}

impl List<'_> {
    /// The run's rows of a buffer that has so many numbers for each.
    pub fn all(&self, buf: Buf, numbers: usize) -> Slice {
        Slice { buf, at: 0, bytes: 4 * numbers * self.rows }
    }

    pub fn step(&mut self, key: String, make: impl FnOnce() -> Kernel, binds: Vec<Slice>, groups: [u32; 3]) {
        let kernel = self.kernels.get(key, make);
        // Numbers that are written over are no longer those at `Buf::Fixed`.
        self.fixed = self.fixed.filter(|x| kernel.access.iter().zip(&binds).all(|(access, bind)| *access != Access::Write || bind.buf != x.buf));
        self.steps.push(Step { kernel, binds, groups });
    }

    /// The product of a matrix of (rows, columns) with the rows at `x`, in parts to `y`.
    pub fn product(&mut self, w: Weights, (m, n): (usize, usize), matrix: Slice, x: Slice, y: Slice) {
        let (rows, table) = (self.rows, self.tables.0.iter().find(|t| t.0 == w).expect("a table for every packing").1);
        let x = if slabs::whole_inputs(w) { self.fix(x, n) } else { x };
        let rounded = self.rounded && slabs::whole_inputs(w);
        let make = || slabs::few_by(w, m, n, rows, slabs::deep(w, m, n, rows), rounded);
        self.step(format!("few {w} {m} {n} {rows} {rounded}"), make, vec![self.pos, matrix, x, y, table], slabs::few_groups(w, m, n, rows, rows));
    }

    /// The rows at `x` as whole numbers: made, if the last product did not take the same.
    fn fix(&mut self, x: Slice, cols: usize) -> Slice {
        let bytes = if self.rounded { slabs::coarse::fixed_bytes(cols, self.rows) } else { slabs::fixed_bytes(cols, self.rows) };
        let to = Slice { buf: Buf::Fixed, at: 0, bytes };
        if self.fixed != Some(x) {
            let (sums, rounded) = (self.tables.0.iter().any(|t| slabs::takes_sums(t.0)), self.rounded);
            let make = || if rounded { slabs::coarse::fix(cols) } else { slabs::fix(cols, sums) };
            self.step(format!("fix {cols} {rounded}"), make, vec![self.pos, x, to], slabs::fix_groups(cols, self.rows));
            self.fixed = Some(x);
        }
        to
    }

    /// Sums of so many parts at `out`, added up where they are many: what reads them next has one group of threads a row, and would read them all.
    pub fn whole(&mut self, width: usize, of: Sums, out: Slice) -> (Slice, Sums) {
        if of.count() <= 4 {
            return (out, of);
        }
        let added = self.all(Buf::Added, width);
        self.step(format!("whole sums {of}"), || glimmer_kernels::whole_sums(width, of), vec![self.pos, out, added], [(width / 256) as u32, self.rows as u32, 1]);
        (added, Sums::WHOLE)
    }

    /// The rows' keys and values, of products at `k` and `v`, into the cache.
    pub fn keys(&mut self, a: &Attention, k: Slice, v: Slice) {
        let binds = [self.pos, k, v, a.norms[1]].into_iter().chain(a.turns).chain(a.cache).collect();
        let (sight, turned) = (a.sight, a.turns.is_some());
        self.step(format!("keys {} {} {turned}", sight.kv, sight.room), || attention::keys(&sight, a.key_sums, a.eps, turned), binds, [self.rows as u32, 1, 1]);
    }

    /// `beside` lists what may run beside the first step over the positions: one that waits more than it computes.
    pub fn attention(&mut self, a: &Attention, beside: &mut dyn FnMut(&mut List)) {
        let (sight, rows, inner, turned) = (a.sight, self.rows, a.sight.heads * HEAD, a.turns.is_some());
        let binds = [self.pos, self.all(Buf::Q, inner * a.sums.count()), a.norms[0]].into_iter().chain(a.turns).chain([self.all(Buf::Queries, inner)]).collect();
        self.step(format!("heads {} {} {turned}", sight.heads, sight.kv), || attention::heads(&sight, a.sums, a.eps, turned), binds, [sight.kv as u32, rows as u32, 1]);
        let of_keys = sight.kv * HEAD * a.key_sums.count();
        self.keys(a, self.all(Buf::K, of_keys), self.all(Buf::V, of_keys));
        if let Some((cache, room, _)) = a.old {
            self.keys(&Attention { sight: Sight { room, ..sight }, cache, ..*a }, self.all(Buf::K, of_keys), self.all(Buf::V, of_keys));
        }
        let left = sight.left().map(|n| 4 * n * rows);
        let of = |buf: Buf, i: usize| Slice { buf, at: 0, bytes: left[i] };
        for i in 0..a.pieces {
            let piece = Slice { buf: Buf::Pieces, at: i * ALIGN, bytes: 16 };
            let (cache, sight) = match a.old {
                Some((cache, room, pieces)) if i < pieces => (cache, Sight { room, ..sight }),
                _ => (a.cache, sight),
            };
            let binds = [self.pos, piece, self.all(Buf::Queries, inner), cache[0], cache[1], of(Buf::Values, 0), of(Buf::Sums, 1)].into_iter().chain(a.lines).collect();
            let groups = [sight.blocks() as u32, sight.kv as u32, rows as u32];
            self.step(format!("attend {sight:?}"), || attention::attend(&sight), binds, groups);
            if i == 0 {
                beside(self);
            }
            let turn = Turn { goes_on: i > 0, ends: i + 1 == a.pieces, gated: a.gated };
            let binds = [self.pos, piece, of(Buf::Values, 0), of(Buf::Sums, 1)]
                .into_iter()
                .chain((turn.ends && turn.gated).then_some(self.all(Buf::Gate, inner * a.sums.count())))
                .chain((turn.goes_on || !turn.ends).then_some(self.all(Buf::Totals, attention::totals(sight.heads))))
                .chain(turn.ends.then_some(self.all(Buf::Mixed, inner)))
                .collect();
            self.step(format!("join {turn:?} {sight:?}"), || attention::join(&sight, a.sums, turn), binds, [sight.heads as u32, rows as u32, 1]);
        }
    }
}

impl Shape {
    /// Whether a buffer lies in RAM: the older keys and values, and the matrices for which the card has no room.
    pub fn in_ram(&self, sizes: &Sizes, buf: Buf) -> bool {
        match buf {
            Buf::Old(_) => true,
            Buf::Matrices(b) => b as usize + sizes.aside >= self.blocks.len(),
            _ => false,
        }
    }

    /// The packings of the model's matrices.
    pub fn packings(&self) -> impl Iterator<Item = Weights> + '_ {
        self.blocks.iter().flat_map(|b| b.packed).chain([self.output])
    }

    pub fn matrix(&self, b: usize, m: Matrix) -> Slice {
        let before = Matrix::ALL.iter().take_while(|&&a| a != m).map(|&a| self.matrix_bytes(b, a).next_multiple_of(ALIGN)).sum();
        Slice { buf: Buf::Matrices(b as u8), at: before, bytes: self.matrix_bytes(b, m) }
    }

    /// A block's norm; the output's is the first of the block behind the last.
    pub fn norm(&self, b: usize, n: Norm) -> Slice {
        let size = |n: Norm| (4 * self.length(n)).next_multiple_of(ALIGN);
        let block: usize = Norm::ALL.iter().map(|&n| size(n)).sum();
        let before: usize = Norm::ALL.iter().take_while(|&&a| a != n).map(|&n| size(n)).sum();
        Slice { buf: Buf::Norms, at: b * block + before, bytes: 4 * self.length(n) }
    }

    /// What a block's attention sees in a run of `rows`.
    fn sight(&self, sizes: &Sizes, b: usize, run: &Run) -> Sight {
        let (window, room, span) = match self.blocks[b].windowed {
            true => (Some(self.window), sizes.ring, Sight::spanned(self.window, run.rows)),
            false => (None, sizes.held, run.deep.min(PIECE)),
        };
        Sight { heads: self.heads, kv: self.kv, window, ahead: false, room, span }
    }

    fn cache_bytes(&self, sizes: &Sizes, b: usize) -> usize {
        2 * self.kv * HEAD * 2 * if self.blocks[b].windowed { sizes.ring } else { sizes.held }
    }

    /// The bytes of a position in RAM, in all blocks without a window.
    pub fn old_bytes(&self) -> usize {
        self.blocks.iter().filter(|b| !b.windowed).count() * 2 * self.kv * HEAD * 2
    }

    /// Every buffer with its bytes; with a draft model its own among them, and those that both use as long as either needs them.
    pub fn buffers(&self, sizes: &Sizes, tables: &Tables, head: Option<&Head>) -> Vec<(Buf, usize)> {
        let (rows, count) = (sizes.rows, self.blocks.len());
        let inner = self.heads * HEAD;
        let left = |m: Matrix| { let (rows, cols) = self.size(m); rows * Sums::of(rows, cols).count() };
        let ends = self.vocab * Sums::of(self.vocab, self.width).count();
        let spans = [Sight { heads: self.heads, kv: self.kv, window: None, ahead: false, room: sizes.held, span: PIECE.min(sizes.held) }, Sight { heads: self.heads, kv: self.kv, window: Some(self.window), ahead: false, room: sizes.ring, span: Sight::spanned(self.window, rows) }];
        let between: [usize; 2] = std::array::from_fn(|i| spans.iter().map(|s| s.left()[i]).max().unwrap());
        let numbers = [
            (Buf::Turns, HEAD),
            (Buf::X, self.width),
            (Buf::A, self.width),
            (Buf::Q, left(Matrix::Q)),
            (Buf::Gate, left(Matrix::Gate)),
            (Buf::K, left(Matrix::K)),
            (Buf::V, left(Matrix::V)),
            (Buf::Queries, inner),
            (Buf::Values, between[0]),
            (Buf::Sums, between[1]),
            (Buf::Totals, attention::totals(self.heads)),
            (Buf::Mixed, inner),
            (Buf::Out, left(Matrix::O).max(left(Matrix::Down))),
            (Buf::Added, self.width),
            (Buf::Open, left(Matrix::Open)),
            (Buf::Up, left(Matrix::Up)),
            (Buf::Hidden, self.hidden),
        ];
        let ends = [(Buf::Ends, ends), (Buf::Logits, self.vocab), (Buf::Tops, draft::spans(self.vocab)), (Buf::Likely, draft::LIST)];
        let mut all: Vec<(Buf, usize)> = (0..count).map(|b| (Buf::Matrices(b as u8), self.block_bytes(b))).collect();
        all.extend([(Buf::Output, self.output_bytes()), (Buf::Norms, self.norm(count, Norm::Attention).at + 4 * self.width), (Buf::Tables, tables.bytes())]);
        all.extend((0..count).map(|b| (Buf::Cache(b as u8), self.cache_bytes(sizes, b))));
        if sizes.held < sizes.ctx {
            all.extend((0..count).filter(|&b| !self.blocks[b].windowed).map(|b| (Buf::Old(b as u8), 2 * self.kv * HEAD * 2 * sizes.kept())));
        }
        all.extend([(Buf::Pos, 16), (Buf::Lines, 4 * attention::ROWS), (Buf::Path, 4 * attention::PATH), (Buf::Pieces, self.pieces(sizes).len() * ALIGN), (Buf::Fixed, slabs::fixed_bytes(self.width.max(inner).max(self.hidden), rows))]);
        all.extend(numbers.map(|(buf, a_row)| (buf, 4 * a_row * rows)));
        all.extend(ends.map(|(buf, a_row)| (buf, 4 * a_row * sizes.ends)));
        for (buf, bytes) in head.map_or(vec![], |h| h.buffers(sizes)) {
            match all.iter_mut().find(|(have, _)| *have == buf) {
                Some((_, have)) => *have = bytes.max(*have),
                None => all.push((buf, bytes)),
            }
        }
        all
    }

    /// The pieces of the attention, which a run's plan names by their number: all rows, from each multiple of `PIECE` on.
    pub fn pieces(&self, sizes: &Sizes) -> Vec<Piece> {
        (0..sizes.ctx.div_ceil(PIECE)).map(|i| Piece { first: (i * PIECE) as u32, row: 0, rows: 1 << 16 }).collect()
    }

    /// A run's kernels in their order. The inputs of the blocks `taps` are kept for the draft model.
    pub fn plan(&self, sizes: &Sizes, run: Run, tables: &Tables, taps: &[usize], kernels: &mut Kernels) -> Plan {
        assert!(run.rows <= sizes.rows && run.deep <= sizes.ctx && run.deep % BLOCK == 0);
        let (inner, rows, sums) = (self.heads * HEAD, run.rows, |m: Matrix| { let (rows, cols) = self.size(m); Sums::of(rows, cols) });
        let mut list = List { kernels, tables, pos: Slice { buf: Buf::Pos, at: 0, bytes: 16 }, rows, steps: vec![], fixed: None, rounded: run.rounded };
        let (pos, x, a, mut begins) = (list.pos, list.all(Buf::X, self.width), list.all(Buf::A, self.width), vec![]);
        for (b, block) in self.blocks.iter().enumerate() {
            begins.push(list.steps.len());
            for (slot, _) in taps.iter().enumerate().filter(|(_, tap)| **tap == b) {
                let (kept, slots) = (list.all(Buf::Kept, taps.len() * self.width), taps.len());
                list.step(format!("keep {slot}"), || draft::keep(self.width, slot, slots), vec![pos, x, kept], [(self.width / 256) as u32, rows as u32, 1]);
            }
            let product = |list: &mut List, m: Matrix, x: Slice, y: Buf| {
                let (of, cols) = self.size(m);
                let y = list.all(y, of * Sums::of(of, cols).count());
                list.product(block.packing(m), (of, cols), self.matrix(b, m), x, y);
            };
            for (m, y) in [(Matrix::Q, Buf::Q), (Matrix::K, Buf::K), (Matrix::V, Buf::V)] {
                product(&mut list, m, a, y);
            }
            let pieces = if block.windowed { 1 } else { run.deep.div_ceil(PIECE) };
            let half = self.cache_bytes(sizes, b) / 2;
            let attention = Attention {
                sight: self.sight(sizes, b, &run),
                cache: [0, half].map(|at| Slice { buf: Buf::Cache(b as u8), at, bytes: half }),
                old: (sizes.held < sizes.ctx && !block.windowed).then(|| {
                    let half = self.kv * HEAD * 2 * sizes.kept();
                    ([0, half].map(|at| Slice { buf: Buf::Old(b as u8), at, bytes: half }), sizes.kept(), sizes.old(pieces))
                }),
                norms: [Norm::Q, Norm::K].map(|n| self.norm(b, n)),
                sums: sums(Matrix::Q),
                key_sums: sums(Matrix::K),
                eps: self.eps,
                turns: block.windowed.then_some(list.all(Buf::Turns, HEAD)),
                lines: Some(Slice { buf: Buf::Lines, at: 0, bytes: 4 * attention::ROWS }),
                gated: true,
                pieces,
            };
            list.attention(&attention, &mut |list| product(list, Matrix::Gate, a, Buf::Gate));
            let mixed = list.all(Buf::Mixed, inner);
            product(&mut list, Matrix::O, mixed, Buf::Out);
            let after = |list: &mut List, m: Matrix, post: Slice, norm: Slice| {
                let of = sums(m);
                let out = list.all(Buf::Out, self.width * of.count());
                let (out, of) = list.whole(self.width, of, out);
                list.step(format!("after {of}"), || glimmer_kernels::after(self.width, of, [POST_EPS, self.eps]), vec![pos, out, post, norm, x, a], [rows as u32, 1, 1]);
            };
            after(&mut list, Matrix::O, self.norm(b, Norm::AfterAttention), self.norm(b, Norm::Feed));
            product(&mut list, Matrix::Open, a, Buf::Open);
            product(&mut list, Matrix::Up, a, Buf::Up);
            let hidden = list.swiglu(self.hidden, sums(Matrix::Open));
            product(&mut list, Matrix::Down, hidden, Buf::Out);
            after(&mut list, Matrix::Down, self.norm(b, Norm::AfterFeed), self.norm(b + 1, Norm::Attention));
        }
        if run.logits != Logits::None {
            let ends = self.ends(&mut list, a);
            match run.logits {
                Logits::Whole => self.whole(&mut list),
                _ => list.likely(self.vocab, Sums::of(self.vocab, self.width), ends, WEIGHED, SPARE),
            }
        }
        Plan { steps: list.steps, begins }
    }

    /// The logits of the rows whose sums stand at `Buf::Ends`.
    fn whole(&self, list: &mut List) {
        let parts = Sums::of(self.vocab, self.width);
        let (ends, logits) = (list.all(Buf::Ends, self.vocab * parts.count()), list.all(Buf::Logits, self.vocab));
        list.step("logits".into(), || glimmer_kernels::logits(self.vocab, parts, self.scale, self.cap), vec![list.pos, ends, logits], [self.vocab.div_ceil(256) as u32, list.rows as u32, 1]);
    }

    pub fn plan_whole(&self, rows: usize, tables: &Tables, kernels: &mut Kernels) -> Plan {
        let mut list = List { kernels, tables, pos: Slice { buf: Buf::Pos, at: 0, bytes: 16 }, rows, steps: vec![], fixed: None, rounded: false };
        self.whole(&mut list);
        Plan { steps: list.steps, begins: vec![] }
    }

    /// The rows of a run that `Buf::Path` names moved to their positions: every block's keys and values, and what is kept of the blocks `taps`.
    pub fn plan_settle(&self, sizes: &Sizes, taps: usize, tables: &Tables, kernels: &mut Kernels) -> Plan {
        let pos = Slice { buf: Buf::Pos, at: 0, bytes: 16 };
        let mut list = List { kernels, tables, pos, rows: sizes.ends, steps: vec![], fixed: None, rounded: false };
        let path = Slice { buf: Buf::Path, at: 0, bytes: 4 * attention::PATH };
        for (b, block) in self.blocks.iter().enumerate() {
            let old = (sizes.held < sizes.ctx && !block.windowed).then_some((Buf::Old(b as u8), sizes.kept()));
            for (buf, room) in [(Buf::Cache(b as u8), if block.windowed { sizes.ring } else { sizes.held })].into_iter().chain(old) {
                let sight = Sight { heads: self.heads, kv: self.kv, window: None, ahead: false, room, span: BLOCK };
                let [keys, values] = [0, 1].map(|i| Slice { buf, at: i * sight.cache_bytes(), bytes: sight.cache_bytes() });
                list.step(format!("settle {room}"), || attention::settle(&sight), vec![pos, path, keys, values], [self.kv as u32, 1, 1]);
            }
        }
        if taps > 0 {
            let kept = list.all(Buf::Kept, taps * self.width);
            list.step("settle kept".into(), || draft::settle(taps * self.width), vec![pos, path, kept], [(taps * self.width / 256) as u32, 1, 1]);
        }
        Plan { steps: list.steps, begins: vec![] }
    }

    /// The output matrix times the rows at `a`: where the parts of its sums stand.
    pub fn ends(&self, list: &mut List, a: Slice) -> Slice {
        let ends = list.all(Buf::Ends, self.vocab * Sums::of(self.vocab, self.width).count());
        list.product(self.output, (self.vocab, self.width), Slice { buf: Buf::Output, at: 0, bytes: self.output_bytes() }, a, ends);
        ends
    }
}

impl List<'_> {
    /// The likely tokens of the rows whose sums over the vocabulary stand at `ends`, to `Buf::Likely`.
    pub fn likely(&mut self, vocab: usize, parts: Sums, ends: Slice, least: usize, spare: f32) {
        let spans = draft::spans(vocab);
        let (tops, likely, groups) = (self.all(Buf::Tops, spans), self.all(Buf::Likely, draft::LIST), [spans as u32, self.rows as u32, 1]);
        self.step("clear".into(), draft::clear, vec![self.pos, likely], [self.rows as u32, 1, 1]);
        self.step("tops".into(), || draft::tops(vocab, parts), vec![self.pos, ends, tops], groups);
        self.step(format!("likely {least} {spare}"), || draft::likely(vocab, parts, least, spare), vec![self.pos, ends, tops, likely], groups);
    }

    /// silu(gate) * up of the products at `Buf::Open` and `Buf::Up`, what the last product of a feed-forward part takes.
    pub fn swiglu(&mut self, hidden: usize, parts: Sums) -> Slice {
        let (open, up, to) = (self.all(Buf::Open, hidden * parts.count()), self.all(Buf::Up, hidden * parts.count()), self.all(Buf::Hidden, hidden));
        self.step(format!("swiglu {hidden}"), || glimmer_kernels::swiglu(hidden, parts), vec![self.pos, open, up, to], [(hidden / 256) as u32, self.rows as u32, 1]);
        to
    }
}
