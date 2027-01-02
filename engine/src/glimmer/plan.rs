//! A run of the model as data: its kernels in their order, each with the places of the buffers it is bound to. The card carries it out, or the
//! kernels' twins do, with the same bits.

use super::head::Head;
use super::shape::{ALIGN, Matrix, Norm, POST_EPS, Shape};
use crate::glimmer_kernels::attention::{self, BLOCK, HEAD, Own, Piece, ROWS, Sight, Turn};
use crate::glimmer_kernels::{self, draft};
use crate::nemo_kernels::products::{self, Weights};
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
    /// Two pieces of a block's keys and values out of RAM, one on its way while a run of a prompt looks at the other.
    Fetched(u8),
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
    /// The inputs of the next products as whole numbers (`slabs::fix`), the draft model's too, or as 16-bit floats (`Inputs::Halves`).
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

#[derive(Clone)]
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
    /// Those of a run of a long prompt whose products go over the card's matrix units (`Inputs::Halves`); 0: there are none.
    pub long: usize,
    /// Whether those of all other runs do too (`Inputs::Own`), and the draft model's.
    pub own: bool,
}

/// What the products of a run take.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Inputs {
    /// Whole numbers of 16 bits, exact mode's (`slabs::fix`).
    Whole,
    /// Numbers rounded to a byte (`slabs::coarse`): a long prompt that is read faster and not exactly, 32 rows a run or some times as many (`Sizes::rows`).
    Bytes,
    /// 16-bit floats, on the card's matrix units with a row a thread (`slabs::own`): the runs of up to 32 rows of a load that writes so.
    Own,
    /// 16-bit floats, on the card's matrix units (`slabs::units`): the same where the card has them, hundreds of rows a run.
    Halves,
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
    pub inputs: Inputs,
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

/// The positions that a submission of a long run looks at.
const APART: usize = 1 << 18;

impl Run {
    /// The submissions that a run goes in. One of a million positions would keep the card for more than a second, and with it the screen that it draws.
    pub fn parts(&self) -> usize {
        match self.inputs {
            Inputs::Halves => self.deep.div_ceil(APART),
            // As long as a run of 32 keeps the card: on a slow one a system may end what takes some seconds.
            Inputs::Bytes => self.rows.div_ceil(super::READ),
            _ => 1,
        }
    }

    /// The kind for a run that ends at position `end` of the context.
    pub fn of(rows: usize, end: usize, logits: Logits, sizes: &Sizes) -> Run {
        Run { rows, deep: (if end <= SMALL { SMALL } else { end.next_multiple_of(PIECE) }).min(sizes.ctx), logits, inputs: Inputs::Whole }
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

    /// What is left of a row of a matrix of (rows, columns) in a run that is not long.
    fn sums(&self, (m, n): (usize, usize)) -> Sums {
        if self.own { slabs::own::sums(m, n) } else { Sums::of(m, n) }
    }

    /// The bytes of so many rows of `cols` numbers as such a run's products take them (`Buf::Fixed`).
    pub fn fixed(&self, cols: usize, rows: usize) -> usize {
        if self.own { 2 * cols * rows.next_multiple_of(16) } else { slabs::fixed_bytes(cols, rows) }
    }
}

/// Which list of kernels a run is.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Kind {
    /// The main model.
    Main(Run),
    /// The blocks of one of so many parts of such a run (`Run::parts`).
    Part(Run, usize),
    /// The whole logits of a run of so many rows that left the likely ones.
    Whole(usize),
    /// The draft model: rows of the main model's last run taken in, then a guess of so many rows, or none.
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

    /// Those of runs of these lengths, at the beginning of a context and at its end, and of the draft model's; long prompts read by `inputs`.
    pub fn of(shape: &Shape, sizes: &Sizes, tables: &Tables, head: Option<&Head>, lengths: &[usize], inputs: Inputs) -> Kernels {
        let (mut all, taps) = (Kernels::default(), head.map_or(&[][..], |h| &h.taps));
        for end in [sizes.long, sizes.ctx].into_iter().filter(|_| sizes.long > 0) {
            shape.plan(sizes, Run { inputs: Inputs::Halves, ..Run::of(sizes.long, end, Logits::None, sizes) }, tables, taps, &mut all);
        }
        if let Some(h) = head.filter(|_| sizes.long > 0) {
            h.plan(shape, sizes, sizes.long, 0, tables, &mut all);
        }
        for &rows in lengths {
            for end in [rows, sizes.ctx] {
                let logits = if rows > sizes.ends { Logits::None } else { Logits::Likely };
                let inputs = if inputs == Inputs::Bytes && rows < super::READ { Inputs::Whole } else { inputs };
                shape.plan(sizes, Run { inputs, ..Run::of(rows, end, logits, sizes) }, tables, taps, &mut all);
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
    /// What stands at `Buf::Fixed` as the products take it.
    pub fixed: Option<Slice>,
    pub inputs: Inputs,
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
    /// The pieces of all rows that stand before those of 32 of them (`Shape::pieces`).
    pub of_rows: usize,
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

    /// What is left of a row of a matrix of (rows, columns).
    pub fn sums(&self, (m, n): (usize, usize)) -> Sums {
        match self.inputs {
            Inputs::Halves => Sums::WHOLE,
            Inputs::Own => slabs::own::sums(m, n),
            _ => Sums::of(m, n),
        }
    }

    /// The product of a matrix of (rows, columns) with the rows at `x`, in parts to `y` (`sums`); in a long run as 16-bit floats where `y` has room for no more.
    pub fn product(&mut self, w: Weights, (m, n): (usize, usize), matrix: Slice, x: Slice, y: Slice) {
        let (rows, table) = (self.rows, self.tables.0.iter().find(|t| t.0 == w).expect("a table for every packing").1);
        if self.inputs == Inputs::Halves {
            let (x, cut, halves) = (self.halved(x, n), slabs::units::cutting(w, m, n), y.bytes == 2 * m * rows);
            return self.step(format!("units {w} {m} {n} {halves}"), || slabs::units::kernel(w, m, n, cut, halves), vec![self.pos, matrix, x, y, table], cut.groups(m, rows));
        }
        if self.inputs == Inputs::Own {
            let (x, cut) = (self.halved(x, n), slabs::own::cutting(m, n, rows));
            return self.step(format!("own {w} {m} {n} {cut}"), || slabs::own::kernel(w, m, n, cut), vec![self.pos, matrix, x, y, table], cut.groups(m, rows));
        }
        let x = if slabs::whole_inputs(w) { self.fix(x, n) } else { x };
        let rounded = self.inputs == Inputs::Bytes && slabs::whole_inputs(w);
        // The inputs of 32 positions are what the card's cache holds of them: a longer run is more groups of the same kernel.
        let some = slabs::singles::together(rows.min(super::READ));
        let make = || slabs::few_by(w, m, n, some, slabs::deep(w, m, n, some), rounded);
        self.step(format!("few {w} {m} {n} {some} {rounded}"), make, vec![self.pos, matrix, x, y, table], slabs::few_groups(w, m, n, some, rows));
    }

    /// Where rows of `cols` numbers stand as 16-bit floats for the next product.
    fn halves(&self, cols: usize) -> Slice {
        Slice { buf: Buf::Fixed, at: 0, bytes: 2 * cols * self.rows.next_multiple_of(16) }
    }

    /// The rows at `x` as 16-bit floats: made, if the last product did not take the same and no kernel left them so.
    fn halved(&mut self, x: Slice, cols: usize) -> Slice {
        let to = self.halves(cols);
        if self.fixed != Some(x) {
            self.step(format!("halve {cols}"), || products::halve(cols, false), vec![self.pos, x, to], products::tiled_groups(cols, self.rows));
            self.fixed = Some(x);
        }
        to
    }

    /// The rows at `x` as whole numbers: made, if the last product did not take the same.
    fn fix(&mut self, x: Slice, cols: usize) -> Slice {
        let rounded = self.inputs == Inputs::Bytes;
        let bytes = if rounded { slabs::coarse::fixed_bytes(cols, self.rows) } else { slabs::fixed_bytes(cols, self.rows) };
        let to = Slice { buf: Buf::Fixed, at: 0, bytes };
        if self.fixed != Some(x) {
            let sums = self.tables.0.iter().any(|t| slabs::takes_sums(t.0));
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
        self.step(format!("keys {} {} {turned} {}", sight.kv, sight.room, a.key_sums), || attention::keys(&sight, a.key_sums, a.eps, turned), binds, [self.rows as u32, 1, 1]);
    }

    /// `keys` of the products at `Buf::K` and `Buf::V`, for the card and for RAM where that holds the older ones.
    fn keys_filed(&mut self, a: &Attention) {
        let of_keys = a.sight.kv * HEAD * a.key_sums.count();
        let (k, v) = (self.all(Buf::K, of_keys), self.all(Buf::V, of_keys));
        self.keys(a, k, v);
        if let Some((cache, room, _)) = a.old {
            self.keys(&Attention { sight: Sight { room, ..a.sight }, cache, ..*a }, k, v);
        }
    }

    /// `beside` lists what may run beside the first step over the positions: one that waits more than it computes.
    pub fn attention(&mut self, a: &Attention, beside: &mut dyn FnMut(&mut List)) {
        let (sight, rows, inner, turned) = (a.sight, self.rows, a.sight.heads * HEAD, a.turns.is_some());
        let tree = self.inputs == Inputs::Own && attention::tree::takes(&sight);
        let halves = self.inputs == Inputs::Halves || tree;
        let queries = self.all(Buf::Queries, inner / (1 + halves as usize));
        let binds = [self.pos, self.all(Buf::Q, inner * a.sums.count()), a.norms[0]].into_iter().chain(a.turns).chain([queries]).collect();
        self.step(format!("heads {} {} {turned} {} {halves}", sight.heads, sight.kv, a.sums), || attention::heads(&sight, a.sums, a.eps, turned, halves), binds, [sight.kv as u32, rows as u32, 1]);
        self.keys_filed(a);
        let gate = self.all(Buf::Gate, inner * a.sums.count());
        let (totals, mixed) = (self.all(Buf::Totals, attention::totals(sight.heads)), self.all(Buf::Mixed, inner));
        let piece = |i: usize| Slice { buf: Buf::Pieces, at: i * ALIGN, bytes: 16 };
        if tree {
            let all = attention::tree::stretches(&sight, if a.pieces > 1 { a.pieces * PIECE } else { sight.span });
            let kept = Slice { buf: Buf::Totals, at: 0, bytes: 4 * all * rows * attention::totals(sight.heads) };
            let first = a.old.map_or(0, |(_, _, pieces)| attention::tree::before(pieces * PIECE));
            let lines = a.lines.expect("a written run's rows see each other by lines");
            let mut part = |cache: [Slice; 2], room: usize, from: usize, stretches: usize| {
                let sight = Sight { room, ..sight };
                self.step(format!("tree {sight:?} {rows}"), || attention::tree::attend(&sight, rows), vec![self.pos, piece(from), queries, cache[0], cache[1], kept, lines], attention::tree::groups(&sight, rows, stretches));
            };
            // The positions whose keys and values lie in RAM, then the card's.
            if let Some((cache, room, pieces)) = a.old.filter(|o| o.2 > 0) {
                part(cache, room, 0, first);
                part(a.cache, sight.room, pieces, all - first);
            } else {
                part(a.cache, sight.room, 0, all);
            }
            // Left as the next product takes it: at `Buf::Mixed` stands nothing.
            let to = self.halves(inner);
            let binds = vec![self.pos, kept, gate, queries, a.cache[0], a.cache[1], lines, to];
            self.step(format!("gather {sight:?} {all} {rows}"), || attention::tree::gather(&sight, all, rows), binds, [sight.heads as u32, rows as u32, 1]);
            self.fixed = Some(mixed);
            return;
        }
        // The pieces that lie in RAM. Rows of a prompt read them so often that each is brought to the card first, once a run, while the card looks at the one
        // before it; the few rows of a written run read them where they lie, and take no longer.
        let (old, brings) = (a.old.map_or(0, |(_, _, pieces)| pieces), rows >= super::READ);
        let bytes = Sight { room: PIECE, ..sight }.cache_bytes();
        let fetched = |i: usize| [0, bytes].map(|at| Slice { buf: Buf::Fetched(i as u8 % 2), at, bytes });
        let fetch = |list: &mut List, i: usize| {
            if let Some((cache, room, _)) = a.old.filter(|_| i < old && brings) {
                let binds = [list.pos, piece(i)].into_iter().chain(cache).chain(fetched(i)).collect();
                list.step(format!("fetch {room}"), || attention::fetch(sight.kv, room, PIECE), binds, [(PIECE / 16) as u32, sight.kv as u32, 1]);
            }
        };
        fetch(self, 0);
        if halves {
            for i in 0..=old {
                let (cache, sight) = if i < old { (fetched(i), Sight { room: PIECE, span: PIECE, ..sight }) } else { (a.cache, sight) };
                let (piece, turn) = (piece(i), Turn { goes_on: i > 0, ends: i == old, gated: a.gated });
                let binds = [self.pos, piece, queries, cache[0], cache[1]]
                    .into_iter()
                    .chain((turn.ends && turn.gated).then_some(gate))
                    .chain((turn.goes_on || !turn.ends).then_some(totals))
                    .chain(turn.ends.then_some(mixed))
                    .collect();
                self.step(format!("units {turn:?} {sight:?}"), || attention::units::attend(&sight, turn), binds, attention::units::groups(&sight, rows));
                fetch(self, i + 1);
            }
            return;
        }
        let left = sight.left().map(|n| 4 * n * rows.min(ROWS));
        let of = |buf: Buf, i: usize| Slice { buf, at: 0, bytes: left[i] };
        // What `attend` leaves for `join` stands in the same place for each `ROWS` rows of a longer run: more of it would not fit the card's cache, nor its memory.
        let parts = rows.div_ceil(ROWS);
        for (i, part) in (0..a.pieces).flat_map(|i| (0..parts).map(move |part| (i, part))) {
            let piece = if parts == 1 { piece(i) } else { piece(a.of_rows * (1 + part) + i) };
            let some = rows.min(ROWS);
            let (cache, sight) = match a.old {
                Some(_) if i < old && brings => (fetched(i), Sight { room: PIECE, ..sight }),
                Some((cache, room, _)) if i < old => (cache, Sight { room, ..sight }),
                _ => (a.cache, sight),
            };
            let binds = [self.pos, piece, queries, cache[0], cache[1], of(Buf::Values, 0), of(Buf::Sums, 1)].into_iter().chain(a.lines).collect();
            let groups = [sight.blocks() as u32, sight.kv as u32, some as u32];
            self.step(format!("attend {sight:?}"), || attention::attend(&sight), binds, groups);
            if (i, part) == (0, 0) {
                beside(self);
            }
            if part == 0 {
                fetch(self, i + 1);
            }
            let totals = Slice { at: part * some * 4 * attention::totals(sight.heads), bytes: some * 4 * attention::totals(sight.heads), ..totals };
            let turn = Turn { goes_on: i > 0, ends: i + 1 == a.pieces, gated: a.gated };
            let binds = [self.pos, piece, of(Buf::Values, 0), of(Buf::Sums, 1)]
                .into_iter()
                .chain((turn.ends && turn.gated).then_some(gate))
                .chain((turn.goes_on || !turn.ends).then_some(totals))
                .chain(turn.ends.then_some(mixed))
                .collect();
            self.step(format!("join {turn:?} {sight:?} {}", a.sums), || attention::join(&sight, a.sums, turn), binds, [sight.heads as u32, some as u32, 1]);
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
            true => (Some(self.window), sizes.ring, Sight::spanned(self.window, run.rows.min(ROWS))),
            false => (None, sizes.held, run.deep.min(PIECE)),
        };
        let short = Sight { heads: self.heads, kv: self.kv, window, own: Own::Line, room, span };
        match run.inputs {
            Inputs::Halves => Sight { own: Own::Before, span: room, ..short },
            _ if run.rows > ROWS => Sight { own: Own::Before, ..short },
            _ => short,
        }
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
        let left = |m: Matrix| self.size(m).0 * sizes.sums(self.size(m)).count();
        let ends = self.vocab * sizes.sums((self.vocab, self.width)).count();
        let spans = [Sight { heads: self.heads, kv: self.kv, window: None, own: Own::Line, room: sizes.held, span: PIECE.min(sizes.held) }, Sight { heads: self.heads, kv: self.kv, window: Some(self.window), own: Own::Line, room: sizes.ring, span: Sight::spanned(self.window, rows.min(ROWS)) }];
        // What the attention's kernels leave for each other; those on the matrix units (`attention::tree`) a row's totals of each stretch alone. What is written as
        // the next product takes it needs no place of its own there.
        let between: [usize; 2] = std::array::from_fn(|i| if sizes.own { 0 } else { spans.iter().map(|s| s.left()[i]).max().unwrap() });
        let stretches = if sizes.own { spans.iter().map(|s| attention::tree::stretches(s, sizes.kept())).max().unwrap() } else { 1 };
        let passed = |a_row: usize| if sizes.own { 0 } else { a_row };
        let numbers = [
            (Buf::Turns, HEAD),
            (Buf::X, self.width),
            (Buf::A, self.width),
            (Buf::Q, left(Matrix::Q)),
            (Buf::Gate, left(Matrix::Gate)),
            (Buf::K, left(Matrix::K)),
            (Buf::V, left(Matrix::V)),
            (Buf::Queries, inner),
            (Buf::Totals, attention::totals(self.heads) * stretches),
            (Buf::Mixed, passed(inner)),
            (Buf::Out, left(Matrix::O).max(left(Matrix::Down))),
            (Buf::Added, passed(self.width)),
            (Buf::Open, left(Matrix::Open)),
            (Buf::Up, left(Matrix::Up)),
            (Buf::Hidden, passed(self.hidden)),
        ];
        // The same of a long run, whose sums are whole.
        let long = [
            (Buf::Turns, HEAD),
            (Buf::X, self.width),
            (Buf::A, self.width),
            (Buf::Q, inner),
            (Buf::Gate, inner),
            (Buf::K, self.kv * HEAD),
            (Buf::V, self.kv * HEAD),
            (Buf::Queries, inner / 2),
            (Buf::Totals, if sizes.held < sizes.ctx { attention::totals(self.heads) } else { 0 }),
            (Buf::Mixed, inner),
            (Buf::Out, self.width),
            (Buf::Open, self.hidden / 2),
            (Buf::Up, self.hidden / 2),
        ];
        let ends = [(Buf::Ends, ends), (Buf::Logits, self.vocab), (Buf::Tops, draft::spans(self.vocab)), (Buf::Likely, draft::LIST)];
        let mut all: Vec<(Buf, usize)> = (0..count).map(|b| (Buf::Matrices(b as u8), self.block_bytes(b))).collect();
        all.extend([(Buf::Output, self.output_bytes()), (Buf::Norms, self.norm(count, Norm::Attention).at + 4 * self.width), (Buf::Tables, tables.bytes())]);
        all.extend((0..count).map(|b| (Buf::Cache(b as u8), self.cache_bytes(sizes, b))));
        if sizes.held < sizes.ctx {
            all.extend((0..count).filter(|&b| !self.blocks[b].windowed).map(|b| (Buf::Old(b as u8), 2 * self.kv * HEAD * 2 * sizes.kept())));
            all.extend((0..2).map(|i| (Buf::Fetched(i), 2 * self.kv * HEAD * 2 * PIECE)));
        }
        all.extend([(Buf::Pos, 16), (Buf::Lines, 4 * attention::ROWS), (Buf::Path, 4 * attention::PATH), (Buf::Pieces, self.pieces(sizes).len() * ALIGN), (Buf::Fixed, sizes.fixed(self.width.max(inner).max(self.hidden), rows))]);
        all.extend(numbers.map(|(buf, a_row)| (buf, 4 * a_row * rows)));
        all.extend([(Buf::Values, between[0]), (Buf::Sums, between[1])].map(|(buf, a_row)| (buf, 4 * a_row * rows.min(ROWS))));
        all.extend(long.map(|(buf, a_row)| (buf, 4 * a_row * sizes.long)));
        all.push((Buf::Fixed, 2 * self.width.max(inner).max(self.hidden) * sizes.long));
        all.extend(ends.map(|(buf, a_row)| (buf, 4 * a_row * sizes.ends)));
        all.extend(head.map_or(vec![], |h| h.buffers(sizes)));
        // Each once, for whoever needs the most of it.
        let mut each: Vec<(Buf, usize)> = vec![];
        for (buf, bytes) in all {
            match each.iter_mut().find(|(have, _)| *have == buf) {
                Some((_, have)) => *have = bytes.max(*have),
                None => each.push((buf, bytes)),
            }
        }
        each.retain(|b| b.1 > 0);
        each
    }

    /// The pieces of the attention, which a run's plan names by their number: all rows, from each multiple of `PIECE` on; behind them, where a run may have more
    /// than `ROWS`, the same for its first `ROWS`, for the next ones, and so on.
    pub fn pieces(&self, sizes: &Sizes) -> Vec<Piece> {
        let of = |row: usize, rows: usize| (0..sizes.ctx.div_ceil(PIECE)).map(move |i| Piece { first: (i * PIECE) as u32, row: row as u32, rows: rows as u32 });
        let some = (0..sizes.rows.div_ceil(ROWS)).filter(|_| sizes.rows > ROWS).flat_map(|part| of(part * ROWS, ROWS));
        of(0, 1 << 16).chain(some).collect()
    }

    /// Whether the card's matrix units have a kernel for every matrix, and for the attention.
    pub fn on_units(&self) -> bool {
        self.blocks.iter().flat_map(|b| b.packed).all(slabs::units::takes) && self.heads == attention::units::QUERIES * self.kv
    }

    /// A run's kernels in their order. The inputs of the blocks `taps` are kept for the draft model.
    pub fn plan(&self, sizes: &Sizes, run: Run, tables: &Tables, taps: &[usize], kernels: &mut Kernels) -> Plan {
        let long = run.inputs == Inputs::Halves;
        assert!(run.rows <= if long { sizes.long } else { sizes.rows } && run.deep <= sizes.ctx && run.deep % BLOCK == 0);
        let (inner, rows) = (self.heads * HEAD, run.rows);
        let mut list = List { kernels, tables, pos: Slice { buf: Buf::Pos, at: 0, bytes: 16 }, rows, steps: vec![], fixed: None, inputs: run.inputs };
        let (pos, x, a, mut begins) = (list.pos, list.all(Buf::X, self.width), list.all(Buf::A, self.width), vec![]);
        for (b, block) in self.blocks.iter().enumerate() {
            begins.push(list.steps.len());
            for (slot, _) in taps.iter().enumerate().filter(|(_, tap)| **tap == b) {
                let (kept, slots) = (list.all(Buf::Kept, taps.len() * self.width), taps.len());
                list.step(format!("keep {slot}"), || draft::keep(self.width, slot, slots), vec![pos, x, kept], [(self.width / 256) as u32, rows as u32, 1]);
            }
            let product = |list: &mut List, m: Matrix, x: Slice, y: Buf| {
                let (of, cols) = self.size(m);
                // What `swiglu` takes of a long run is in 16 bits.
                let halves = long && matches!(y, Buf::Open | Buf::Up);
                let y = list.all(y, of * list.sums((of, cols)).count() / (1 + halves as usize));
                list.product(block.packing(m), (of, cols), self.matrix(b, m), x, y);
            };
            // Where nobody reads what comes out of the last block, its keys and values are all that is ever asked of it.
            let keys_alone = run.logits == Logits::None && b + 1 == self.blocks.len();
            for (m, y) in [(Matrix::Q, Buf::Q), (Matrix::K, Buf::K), (Matrix::V, Buf::V)].into_iter().skip(keys_alone as usize) {
                product(&mut list, m, a, y);
            }
            let early = matches!(run.inputs, Inputs::Halves | Inputs::Own) && !keys_alone;
            if early {
                product(&mut list, Matrix::Gate, a, Buf::Gate); // beside those, whose small ones leave most of the card to it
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
                sums: list.sums(self.size(Matrix::Q)),
                key_sums: list.sums(self.size(Matrix::K)),
                eps: self.eps,
                turns: block.windowed.then_some(list.all(Buf::Turns, HEAD)),
                lines: (rows <= ROWS).then_some(Slice { buf: Buf::Lines, at: 0, bytes: 4 * ROWS }),
                gated: true,
                pieces,
                of_rows: sizes.ctx.div_ceil(PIECE),
            };
            if keys_alone {
                list.keys_filed(&attention);
                break;
            }
            list.attention(&attention, &mut |list| if !early { product(list, Matrix::Gate, a, Buf::Gate) });
            let mixed = list.all(Buf::Mixed, inner);
            product(&mut list, Matrix::O, mixed, Buf::Out);
            let after = |list: &mut List, m: Matrix, post: Slice, norm: Slice| {
                let of = list.sums(self.size(m));
                let out = list.all(Buf::Out, self.width * of.count());
                let (out, of) = list.whole(self.width, of, out);
                let halves = matches!(list.inputs, Inputs::Own | Inputs::Halves);
                let to = if halves { list.halves(self.width) } else { a };
                list.step(format!("after {of} {halves}"), || glimmer_kernels::after(self.width, of, [POST_EPS, self.eps], halves), vec![pos, out, post, norm, x, to], [rows as u32, 1, 1]);
                list.fixed = halves.then_some(a);
            };
            after(&mut list, Matrix::O, self.norm(b, Norm::AfterAttention), self.norm(b, Norm::Feed));
            product(&mut list, Matrix::Open, a, Buf::Open);
            product(&mut list, Matrix::Up, a, Buf::Up);
            let of = list.sums(self.size(Matrix::Open));
            let hidden = list.swiglu(self.hidden, of);
            product(&mut list, Matrix::Down, hidden, Buf::Out);
            after(&mut list, Matrix::Down, self.norm(b, Norm::AfterFeed), self.norm(b + 1, Norm::Attention));
        }
        if run.logits != Logits::None {
            let ends = self.ends(&mut list, a);
            match run.logits {
                Logits::Whole => self.whole(&mut list),
                _ => {
                    let parts = list.sums((self.vocab, self.width));
                    list.likely(self.vocab, parts, ends, WEIGHED, SPARE)
                }
            }
        }
        Plan { steps: list.steps, begins }
    }

    /// The logits of the rows whose sums stand at `Buf::Ends`.
    fn whole(&self, list: &mut List) {
        let parts = list.sums((self.vocab, self.width));
        let (ends, logits) = (list.all(Buf::Ends, self.vocab * parts.count()), list.all(Buf::Logits, self.vocab));
        list.step(format!("logits of {parts}"), || glimmer_kernels::logits(self.vocab, parts, self.scale, self.cap), vec![list.pos, ends, logits], [self.vocab.div_ceil(256) as u32, list.rows as u32, 1]);
    }

    pub fn plan_whole(&self, rows: usize, inputs: Inputs, tables: &Tables, kernels: &mut Kernels) -> Plan {
        let mut list = List { kernels, tables, pos: Slice { buf: Buf::Pos, at: 0, bytes: 16 }, rows, steps: vec![], fixed: None, inputs };
        self.whole(&mut list);
        Plan { steps: list.steps, begins: vec![] }
    }

    /// The rows of a run that `Buf::Path` names moved to their positions: every block's keys and values, and what is kept of the blocks `taps`.
    pub fn plan_settle(&self, sizes: &Sizes, taps: usize, tables: &Tables, kernels: &mut Kernels) -> Plan {
        let pos = Slice { buf: Buf::Pos, at: 0, bytes: 16 };
        let mut list = List { kernels, tables, pos, rows: sizes.ends, steps: vec![], fixed: None, inputs: Inputs::Whole };
        let path = Slice { buf: Buf::Path, at: 0, bytes: 4 * attention::PATH };
        for (b, block) in self.blocks.iter().enumerate() {
            let old = (sizes.held < sizes.ctx && !block.windowed).then_some((Buf::Old(b as u8), sizes.kept()));
            for (buf, room) in [(Buf::Cache(b as u8), if block.windowed { sizes.ring } else { sizes.held })].into_iter().chain(old) {
                let sight = Sight { heads: self.heads, kv: self.kv, window: None, own: Own::Line, room, span: BLOCK };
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
        let ends = list.all(Buf::Ends, self.vocab * list.sums((self.vocab, self.width)).count());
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
        self.step(format!("tops of {parts}"), || draft::tops(vocab, parts), vec![self.pos, ends, tops], groups);
        self.step(format!("likely {least} {spare} of {parts}"), || draft::likely(vocab, parts, least, spare), vec![self.pos, ends, tops, likely], groups);
    }

    /// silu(gate) * up of the products at `Buf::Open` and `Buf::Up`, what the last product of a feed-forward part takes.
    pub fn swiglu(&mut self, hidden: usize, parts: Sums) -> Slice {
        let halves = self.inputs == Inputs::Halves;
        if halves || self.inputs == Inputs::Own {
            // Written as the product takes it: at `Buf::Hidden` stands nothing.
            let [open, up] = [Buf::Open, Buf::Up].map(|buf| self.all(buf, hidden / (1 + halves as usize)));
            let to = self.halves(hidden);
            self.step(format!("swiglu {hidden} in 16 bits, {halves}"), || slabs::units::swiglu(hidden, halves), vec![self.pos, open, up, to], products::tiled_groups(hidden, self.rows));
            let hidden = self.all(Buf::Hidden, hidden);
            self.fixed = Some(hidden);
            return hidden;
        }
        let (open, up, to) = (self.all(Buf::Open, hidden * parts.count()), self.all(Buf::Up, hidden * parts.count()), self.all(Buf::Hidden, hidden));
        self.step(format!("swiglu {hidden} {parts}"), || glimmer_kernels::swiglu(hidden, parts), vec![self.pos, open, up, to], [(hidden / 256) as u32, self.rows as u32, 1]);
        to
    }
}
