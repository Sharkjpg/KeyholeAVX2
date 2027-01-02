//! Muse Glimmer 1.5: a dense model of 28 billion weights, 52 blocks of width 6,656, every weight used for every token. All of it lies in the card's
//! memory but the embedding, whose rows are read from the drive as tokens need them.
//!
//! `shape` says what a file is, `plan` what a run is, as data; `card` carries a plan out on the GPU, `twin` on the processor by the kernels' twins,
//! with the same bits; `open` loads. The kernels are `crate::slabs` (the products) and `crate::glimmer_kernels` (all others). Exact: a token's
//! logits are the same bits whichever way a text is cut into runs.

mod card;
mod commands;
pub(crate) mod head;
mod open;
mod pace;
mod park;
mod picture;
mod plan;
mod saved;
mod served;
pub mod shape;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) mod tiny;
mod twin;

pub use commands::{COMMANDS, command};
pub use open::{Opening, open};

use crate::functions::rsqrt;
use crate::glimmer_kernels::attention::{self, HEAD, ROWS, TILE, Turns};
use crate::glimmer_kernels::draft::{LIST, listed};
use crate::glimmer_kernels::{begin, squares, tanh};
use crate::nemo::embed::Embedding;
use crate::nemo_kernels::{Kernel, Pos};
use crate::sampling::Row;
use head::{Guess, Head, Pairs};
use plan::{Buf, Inputs, Kernels, Kind, Logits, Plan, Run, Sizes, Slice, Step, Tables};
use shape::Shape;
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// The lengths of runs that there are kernels for; a run takes the next one that has room for it.
const LENGTHS: [usize; 7] = [1, 2, 4, 6, 8, 12, 16];
/// The rows of a run of a prompt that leaves no logits.
const READ: usize = 32;
/// The most rows of one that is read in 8 bits (`Inputs::Bytes`), which goes in as many parts as it has 32 of them: each group of a product's threads reads and
/// decodes the same weights, and those of the others find them in the card's cache. An RX 6800 XT multiplied 12.9 T weights a second of IQ3_XXS with 128 rows, 12.0
/// with 64 and 11.2 with 32.
const READ_BYTES: usize = 4 * READ;
/// The most rows of one that is read in 16 bits on the card's matrix units, and the fewest: a run reads all matrices from the card's memory once, which takes
/// as long as computing some twenty rows.
const LONG: usize = 512;
const LONG_FROM: usize = 2 * READ;

/// The rows of such a run on a card of so many compute units (`Sizes::long`). Its attention has a group of threads for every four rows of a key/value head, which goes
/// over all positions, and a compute unit has room for two: what stands behind a full round of them leaves units idle. Behind 60,000 tokens an RX 7900 GRE (80
/// units) read 320 rows at 910 tok/s, 512 at 890.
fn long(units: Option<usize>, kv: usize) -> usize {
    let Some(units) = units else { return LONG };
    let round = 2 * units * attention::units::ROWS / kv;
    let idle = |rows: usize| rows.next_multiple_of(round) - rows;
    (LONG / LONG_FROM / 2..=LONG / LONG_FROM).rev().map(|n| n * LONG_FROM).min_by(|&a, &b| (idle(a) * b).cmp(&(idle(b) * a))).unwrap()
}

/// The guesses of the draft model that a run takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Guesses {
    /// As many as bring the most tokens for their time (`pace`).
    Best,
    /// So many, where there are as many.
    Fixed(usize),
}

/// What carries a plan out.
trait Exec {
    /// Kernels that runs are going to want, made while something else goes on: else the first run of each kind waits for them.
    fn make(&mut self, _: Vec<Arc<Kernel>>) {}
    fn write(&mut self, to: Slice, bytes: &[u8]);
    fn read(&mut self, from: Slice) -> Vec<f32>;
    /// Some steps now, one behind another.
    fn steps(&mut self, steps: &[Step]);
    /// A whole plan, of which it may keep what it made of it for the next run of its kind; then what stands at `outs`, one behind another. With nothing there it
    /// may still be under way when this returns, and whatever comes next finds what it leaves.
    fn run(&mut self, kind: Kind, plan: &Plan, outs: &[Slice]) -> Vec<f32>;
    /// A whole plan, and in nanoseconds of the card's clock when each step could begin and when it was done; nothing where there is no such clock.
    fn timed(&mut self, _: &Plan) -> Vec<[u64; 2]> {
        vec![]
    }
    /// Waits for all that is under way and lets go of what it recorded for later runs, so that it can be dropped (`Glimmer::close`).
    fn rest(&mut self) {}
    /// The card it runs on.
    fn gpu(&self) -> Option<&crate::gpu::Gpu> {
        None
    }
}

pub struct Glimmer {
    shape: Arc<Shape>,
    sizes: Sizes,
    /// It lives as long as the program, unless `close` ends it: dropped as it stands, it would take the kernels from under the commands recorded ahead (`card::Card`), which a
    /// driver need not bear (`gpu::stop::leave`).
    exec: std::mem::ManuallyDrop<Box<dyn Exec>>,
    kernels: Kernels,
    tables: Tables,
    plans: std::collections::HashMap<Kind, Arc<Plan>>,
    drafter: Option<Drafter>,
    embed: Embedding,
    /// The last run's first rows, their norms and turns: memory for the next one's.
    handed: [Vec<f32>; 3],
    /// The text's pictures (`picture`), and the token of their places where the vocabulary has one.
    pictures: Vec<crate::model::Picture>,
    patch: Option<u32>,
    turns: Turns,
    /// The first block's norm.
    norm: Vec<f32>,
    /// The positions the context holds, and the most it ever held since it last went back to 0: a block with a window holds the last
    /// `Sizes::ring` of those.
    pos: usize,
    most: usize,
    /// The first position whose rows the rings hold, but for those that were written over since: not 0 where a text was taken back from the drive.
    from: usize,
    /// The first position that the context went back to since that was last asked (`Model::went_back`).
    back: Option<usize>,
    /// What the calls of `write` since the last prompt came to.
    wrote: Vec<Wrote>,
    /// How many of a position's greatest logits a pick weighs, and how far below the greatest of them it looks; None: it may ask for any.
    weighs: Option<usize>,
    reach: Option<f64>,
    pace: pace::Pace,
    rounds: bool,
}

/// The draft model beside it.
struct Drafter {
    head: Head,
    pairs: Pairs,
    turns: Turns,
    /// What the last run left for it and it has not taken in: the position of the first row, and the rows that the context keeps.
    waiting: (usize, usize),
}

impl Drafter {
    /// Its turning's numbers for positions from `first` on.
    fn turned(&self, first: usize, count: usize) -> Vec<f32> {
        let mut all = vec![0f32; count * HEAD];
        all.chunks_exact_mut(HEAD).enumerate().for_each(|(t, row)| self.turns.row(first + t, row));
        all
    }
}

/// What a call of `write` came to.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wrote {
    /// Guesses made, those that the run had room for, and those that were right.
    pub guessed: usize,
    pub ran: usize,
    pub right: usize,
    /// Seconds: the draft model's run, the main model's, and the picks.
    pub took: [f64; 3],
}

/// Whether the file is of this model.
pub fn runs(model: &Path) -> io::Result<bool> {
    Ok(crate::sources::read_model(model)?.strings.get("general.architecture").is_some_and(|a| a == shape::ARCH))
}

fn bytes(v: &[f32]) -> &[u8] {
    crate::gpu::bytes(v)
}

fn words(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// The length of the kernels for a run of so many rows.
fn room(count: usize) -> usize {
    LENGTHS.into_iter().chain([READ]).find(|&n| n >= count).expect("a run of the length that there are kernels for")
}

/// The rows that a long run of so many is planned for: its kernels are the same whatever it has, and only their groups follow from it.
fn long_room(count: usize) -> usize {
    count.next_multiple_of(LONG_FROM)
}

impl Glimmer {
    /// Gives the card's memory back, for another load in the same program. An engine that ends does without (`gpu::stop::leave`).
    fn close(mut self) {
        self.exec.rest();
        // Safety: `self` ends here, and nothing else drops it.
        unsafe { std::mem::ManuallyDrop::drop(&mut self.exec) };
    }

    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The positions the context has room for, and those it holds.
    pub fn ctx(&self) -> usize {
        self.sizes.ctx
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    /// The positions whose keys and values the card holds: fewer than the context has where RAM holds the older ones.
    pub fn held(&self) -> usize {
        self.sizes.held
    }

    /// What a load says of itself, in lines that the app reads (app/engine/load.mjs, app/host/status.mjs).
    pub fn loaded(&self, seconds: f64) -> String {
        let (place, with) = (if self.exec.gpu().is_none() { "on the processor" } else { "in VRAM" }, if self.guesses().is_some() { "; it writes with the draft model" } else { "" });
        let old = if self.held() < self.ctx() { format!("; those of all but the last {} lie in RAM", self.held()) } else { String::new() };
        let aside = match self.aside() {
            (0, _) => String::new(),
            (blocks, bytes) => format!("; {blocks} of the blocks lie in RAM, {:.1} GB", bytes as f64 / 1e9),
        };
        let rounds = match (self.rounds, self.sizes.long) {
            (false, _) => "",
            (_, 0) => "\n  long prompts are read in 8 bits, faster (KEYHOLE_READ16=1)",
            _ => "\n  long prompts are read in 16 bits, faster (KEYHOLE_READ16=1)",
        };
        let writes = if self.writes_short() { "\n  replies are written in 16 bits, faster (KEYHOLE_WRITE16=0: without)" } else { "" };
        format!("loaded in {seconds:.1} s: {} blocks {place}, keys and values for {} positions{with}{old}{aside}{rounds}{writes}", self.shape.blocks.len(), self.ctx())
    }

    /// The blocks whose matrices lie in RAM, and their bytes.
    pub fn aside(&self) -> (usize, usize) {
        let blocks = self.shape.blocks.len();
        (self.sizes.aside, (blocks - self.sizes.aside..blocks).map(|b| self.shape.block_bytes(b)).sum())
    }

    /// The rows of a guess, the last token's among them; None without a draft model.
    pub fn guesses(&self) -> Option<usize> {
        self.drafter.as_ref().map(|d| d.head.rows)
    }

    /// The most tokens of a run of a prompt.
    pub fn reads(&self) -> usize {
        if self.rounds { self.sizes.long.max(self.sizes.rows) } else { READ }
    }

    /// The most tokens of a run that leaves its logits.
    pub fn longest(&self) -> usize {
        self.sizes.ends
    }

    /// Whether long prompts are read faster and not exactly: their products' inputs rounded to 16-bit floats on the card's matrix units (`slabs::units`), or
    /// to a byte where it has none (`slabs::coarse`).
    pub fn rounds(&self) -> bool {
        self.rounds
    }

    /// Whether replies are written in 16-bit floats on the card's matrix units (`slabs::own`), and prompts shorter than `LONG_FROM` are read so.
    pub fn writes_short(&self) -> bool {
        self.sizes.own
    }

    /// Where `rewind` would go for position `pos`, one that the context holds or its end.
    fn reaches(&self, pos: usize) -> usize {
        // A token at `pos` sees the window - 1 positions before it, and the ring has the last ones written.
        let seen = pos.saturating_sub(self.shape.window - 1);
        if seen + self.sizes.ring >= self.most && (seen >= self.from || self.from == 0) { pos } else { 0 }
    }

    /// Goes back to position `pos`, or as far back as the blocks with a window hold what they saw there: 0 otherwise. Returns the position.
    pub fn rewind(&mut self, pos: usize) -> usize {
        if pos >= self.pos {
            return self.pos;
        }
        self.pos = self.reaches(pos);
        self.back = Some(self.back.unwrap_or(usize::MAX).min(self.pos));
        if self.pos == 0 {
            (self.most, self.from) = (0, 0);
        }
        if let Some(d) = &mut self.drafter {
            d.waiting.1 = d.waiting.1.min(self.pos.saturating_sub(d.waiting.0));
        }
        self.pos
    }

    /// The rows that the first block takes for these tokens, the turning's, and what each sees of the others: written where the kernels read them. `behind`:
    /// the row that each stands behind; None: the one before it.
    fn hand_over(&mut self, tokens: &[u32], behind: Option<&[usize]>) -> io::Result<()> {
        let (width, count) = (self.shape.width, tokens.len());
        let [mut x, mut a, mut turns] = std::mem::take(&mut self.handed);
        x.resize(count * width, 0.0);
        a.resize(count * width, 0.0);
        turns.resize(count * HEAD, 0.0);
        // Rows that are in RAM already are made floats beside the rest.
        let there = self.pictures.is_empty() && self.embed.at_hand(tokens).is_some();
        if !there {
            // Safety: floats as bytes; every pattern of bits is one.
            self.embed.rows(tokens, unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut u8, 4 * x.len()) })?;
            self.laid_over(&mut x);
        }
        let stored = self.embed.at_hand(tokens).filter(|_| there);
        // A long run's rows are a prompt's, one behind another, and no list says so.
        let lines = (count <= ROWS).then(|| attention::lines((0..count).map(|row| behind.map_or(row.saturating_sub(1), |b| b[row]))));
        {
            let tasks: Vec<_> = x.chunks_exact_mut(width).zip(a.chunks_exact_mut(width)).zip(turns.chunks_exact_mut(HEAD)).map(Mutex::new).collect();
            crate::cpu::run(count, &|t| {
                let ((x, a), turn) = &mut *tasks[t].lock().unwrap();
                if let Some(stored) = &stored {
                    self.embed.row_of(stored[t], x);
                }
                crate::nemo_kernels::fast(|| {
                    let f = rsqrt(squares(x).mul_add(1.0 / width as f32, self.shape.eps));
                    x.iter_mut().for_each(|v| *v *= f);
                    begin(x, &self.norm, self.shape.eps, a);
                });
                self.turns.row(self.pos + lines.map_or(t, |lines| lines[t].count_ones() as usize - 1), turn);
            });
        }
        let at = |buf: Buf, v: &[f32]| Slice { buf, at: 0, bytes: 4 * v.len() };
        self.exec.write(at(Buf::X, &x), bytes(&x));
        self.exec.write(at(Buf::A, &a), bytes(&a));
        self.exec.write(at(Buf::Turns, &turns), bytes(&turns));
        self.handed = [x, a, turns];
        if let Some(lines) = lines {
            self.exec.write(Slice { buf: Buf::Lines, at: 0, bytes: 4 * lines.len() }, &words(&lines));
        }
        self.exec.write(Slice { buf: Buf::Pos, at: 0, bytes: 16 }, &Pos { pos: self.pos as u32, count: count as u32, ..Default::default() }.bytes());
        Ok(())
    }

    fn plan(&mut self, count: usize, logits: Logits, inputs: Inputs) -> (Kind, Arc<Plan>) {
        let long = inputs == Inputs::Halves;
        let inputs = if self.sizes.own && !long { Inputs::Own } else { inputs };
        assert!(count > 0 && count <= if long { self.sizes.long } else { self.sizes.rows } && self.pos + count <= self.sizes.ctx, "{count} tokens from position {} on", self.pos);
        assert!(logits == Logits::None || count <= self.sizes.ends, "logits of {count} tokens");
        self.planned(Kind::Main(Run { inputs, ..Run::of(if long { long_room(count) } else if count > READ { count } else { room(count) }, self.pos + count, logits, &self.sizes) }))
    }

    /// What the products take of a run of so many tokens of a prompt whose logits nobody reads.
    fn inputs(&self, count: usize) -> Inputs {
        match count {
            _ if !self.rounds => Inputs::Whole,
            READ.. if count % READ == 0 && count <= self.sizes.rows => Inputs::Bytes,
            LONG_FROM.. if count <= self.sizes.long => Inputs::Halves,
            _ => Inputs::Whole,
        }
    }

    fn planned(&mut self, kind: Kind) -> (Kind, Arc<Plan>) {
        if !self.plans.contains_key(&kind) {
            let taps = self.drafter.as_ref().map_or(&[][..], |d| &d.head.taps);
            let plan = match kind {
                Kind::Main(run) => self.shape.plan(&self.sizes, run, &self.tables, taps, &mut self.kernels),
                Kind::Part(run, part) => {
                    let whole = self.planned(Kind::Main(run)).1;
                    let begin = |part: usize| whole.begins.get(part * self.shape.blocks.len() / run.parts()).copied().unwrap_or(whole.steps.len());
                    Plan { steps: whole.steps[begin(part)..begin(part + 1)].to_vec(), begins: vec![] }
                }
                Kind::Whole(rows) => self.shape.plan_whole(rows, if self.sizes.own { Inputs::Own } else { Inputs::Whole }, &self.tables, &mut self.kernels),
                Kind::Settle => self.shape.plan_settle(&self.sizes, taps.len(), &self.tables, &mut self.kernels),
                Kind::Head { fed, rows } => self.drafter.as_ref().expect("a draft model").head.plan(&self.shape, &self.sizes, fed, rows, &self.tables, &mut self.kernels),
            };
            self.plans.insert(kind, Arc::new(plan));
        }
        (kind, self.plans[&kind].clone())
    }

    fn went_on(&mut self, count: usize) {
        if let Some(d) = &mut self.drafter {
            d.waiting = (self.pos, count);
        }
        self.pos += count;
        self.most = self.most.max(self.pos);
    }

    /// The draft model takes in what the last run left for it, and with `last`, the token at the context's end that no run has had yet, guesses those
    /// behind it: `rows` of them with itself.
    fn head_run(&mut self, last: Option<(u32, usize)>) -> io::Result<Guess> {
        let Some(d) = &self.drafter else { return Ok(Guess::default()) };
        let (first, fed) = d.waiting;
        let rows = last.map_or(0, |(_, rows)| rows.min(d.head.rows).min(self.sizes.ctx - self.pos));
        if fed == 0 && rows == 0 {
            return Ok(Guess::default());
        }
        let at = |buf: Buf, bytes: usize| Slice { buf, at: 0, bytes };
        let said = |pos: usize, count: usize| Pos { pos: pos as u32, count: count as u32, ..Default::default() }.bytes();
        let turned = d.turned(self.pos, rows);
        if fed > 0 {
            let turned = d.turned(first, fed);
            self.exec.write(at(Buf::FedPos, 16), &said(first, fed));
            self.exec.write(at(Buf::FedTurns, 4 * turned.len()), bytes(&turned));
        }
        // What a long run left is taken in by itself.
        let long = fed > READ;
        if long {
            let (kind, plan) = self.planned(Kind::Head { fed: long_room(fed), rows: 0 });
            self.exec.run(kind, &plan, &[]);
        }
        let mut outs = vec![];
        if let Some((token, _)) = last {
            let mut row = vec![0u8; 4 * self.shape.width];
            self.embed.rows(&[token], &mut row)?;
            self.exec.write(at(Buf::Noise, row.len()), &row);
            self.exec.write(at(Buf::HeadPos, 16), &said(self.pos, rows));
            self.exec.write(at(Buf::HeadTurns, 4 * rows * HEAD), bytes(&turned));
            outs = self.drafter.as_ref().expect("asked above").head.left(rows).to_vec();
        }
        let fed = if fed == 0 || long { 0 } else { room(fed) };
        let mut left = vec![];
        if fed + rows > 0 {
            let (kind, plan) = self.planned(Kind::Head { fed, rows });
            left = self.exec.run(kind, &plan, &outs);
        }
        let d = self.drafter.as_mut().unwrap();
        d.waiting.1 = 0;
        Ok(last.map_or_else(Guess::default, |(token, _)| d.pairs.walk(token, rows, self.sizes.ends - 1, &left)))
    }

    /// The likely tokens of each row of the last run, which left them at `left`, with their logits; whole rows where one has more than there was room for.
    fn weighed(&mut self, rows: usize, left: &[f32]) -> Result<Vec<Vec<(u32, f32)>>, Vec<f32>> {
        let within = self.shape.scale / self.shape.cap;
        let enough = self.weighs.is_some_and(|k| k <= plan::WEIGHED);
        let mut rows_: Vec<Vec<(u32, f32)>> = vec![];
        for list in left.chunks_exact(LIST) {
            let (some, all) = listed(&list.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            let row: Vec<(u32, f32)> = some.into_iter().map(|(token, sum)| (token, tanh(sum * within) * self.shape.cap)).collect();
            // No token that is not among them has a greater logit than the last of them.
            let far = |r: f64| row.last().is_some_and(|last| row[0].1 as f64 - last.1 as f64 >= r);
            if !all || row.is_empty() || !(enough || self.reach.is_some_and(far)) {
                break;
            }
            rows_.push(row);
        }
        if rows_.len() == rows {
            return Ok(rows_);
        }
        let (kind, plan) = self.planned(Kind::Whole(room(rows)));
        Err(self.exec.run(kind, &plan, &[Slice { buf: Buf::Logits, at: 0, bytes: 4 * rows * self.shape.vocab }]))
    }

    /// Runs `token` and gives `pick` the logits behind it; `pick` answers with the next token and whether to go on. While it does, and the next
    /// token is the one that the draft model guessed, whose run was the same, it is asked again. The last token picked is not run.
    pub fn write(&mut self, token: u32, guesses: Guesses, pick: &mut dyn FnMut(Row) -> (u32, bool)) -> io::Result<Wrote> {
        let (from, room, began) = (self.pos, self.sizes.ctx - self.pos, Instant::now());
        let guess = match &self.drafter {
            // Rows of no more guesses than the run takes: each of them sees all the others, so fewer are other guesses, and take less time.
            Some(d) if guesses != Guesses::Fixed(0) && room > 1 => {
                let rows = match guesses {
                    Guesses::Best => self.pace.rows(d.head.rows),
                    Guesses::Fixed(most) => self::room((most + 1).min(self.sizes.ends)).min(d.head.rows),
                };
                self.head_run(Some((token, rows)))?
            }
            _ => Guess::default(),
        };
        let guessed = began.elapsed().as_secs_f64();
        let some = |guess: &Guess| {
            let most = guess.tokens.len().min(room - 1).min(self.sizes.ends - 1);
            match guesses {
                Guesses::Best => self.pace.guesses(&guess.sure, most),
                Guesses::Fixed(n) => n.min(most),
            }
        };
        // Guesses side by side only where the run's positions lie in one tile, whose sums go over its positions one by one: elsewhere a row could stand in
        // another tile than its position does, and its sums would have other bits. (`attention::tree` finds each row's line itself.)
        let line = if self.sizes.own || from / TILE == (from + some(&guess)) / TILE { None } else { Some(guess.line()) };
        let guess = line.unwrap_or(guess);
        let (some, made) = (some(&guess), guess.tokens.len());
        let (tokens, behind) = guess.rows(token, some);
        let few = self.weighs.is_some_and(|k| k <= plan::WEIGHED) || self.reach.is_some_and(|r| r < 8.0);
        let left = self.ran(&tokens, Some(&behind), if few { Logits::Likely } else { Logits::Whole }, Inputs::Whole)?;
        let ran = began.elapsed().as_secs_f64();
        let rows = if few { self.weighed(tokens.len(), &left) } else { Err(left) };
        // The rows of the guesses that are right, one behind another.
        let mut path: Vec<usize> = vec![];
        loop {
            let at = path.last().copied().unwrap_or(0);
            let (next, on) = pick(match &rows {
                Ok(lists) => Row { logits: &[], few: Some(&lists[at]) },
                Err(whole) => Row { logits: &whole[at * self.shape.vocab..][..self.shape.vocab], few: None },
            });
            match (1..tokens.len()).find(|&row| on && behind[row] == at && tokens[row] == next) {
                Some(row) => path.push(row),
                None => break,
            }
        }
        let right = path.len();
        if path.iter().enumerate().any(|(i, &row)| row != i + 1) {
            let mut said = [0u32; attention::PATH];
            said[0] = right as u32;
            said[1..].iter_mut().zip(&path).for_each(|(word, &row)| *word = row as u32);
            self.exec.write(Slice { buf: Buf::Path, at: 0, bytes: 4 * said.len() }, &words(&said));
            let (kind, plan) = self.planned(Kind::Settle);
            self.exec.run(kind, &plan, &[]);
        }
        self.pace.wrote(some, right, 1e3 * guessed, 1e3 * (ran - guessed));
        self.rewind(from + 1 + right);
        Ok(Wrote { guessed: made, ran: some, right, took: [guessed, ran - guessed, began.elapsed().as_secs_f64() - ran] })
    }

    /// Runs at most `longest` tokens at the context's end; with `logits` those behind each of them, [token][vocabulary].
    pub fn run(&mut self, tokens: &[u32], logits: bool) -> io::Result<Vec<f32>> {
        self.ran(tokens, None, if logits { Logits::Whole } else { Logits::None }, Inputs::Whole)
    }

    /// A run, its rows one behind another or each behind the one that `behind` says, and what it leaves of its logits: [token][vocabulary], or [token][`LIST`].
    fn ran(&mut self, tokens: &[u32], behind: Option<&[usize]>, logits: Logits, inputs: Inputs) -> io::Result<Vec<f32>> {
        self.head_run(None)?; // what the run before left for it, which this one writes over
        self.hand_over(tokens, behind)?;
        let (mut kind, mut plan) = self.plan(tokens.len(), logits, inputs);
        if let Kind::Main(run) = kind {
            for part in (0..run.parts()).filter(|_| run.parts() > 1) {
                (kind, plan) = self.planned(Kind::Part(run, part));
                if part + 1 < run.parts() {
                    self.exec.run(kind, &plan, &[]);
                }
            }
        }
        let out = match logits {
            Logits::None => None,
            Logits::Likely => Some((Buf::Likely, LIST)),
            Logits::Whole => Some((Buf::Logits, self.shape.vocab)),
        };
        let out = out.map(|(buf, numbers)| Slice { buf, at: 0, bytes: 4 * tokens.len() * numbers });
        let got = self.exec.run(kind, &plan, out.as_slice());
        self.went_on(tokens.len());
        Ok(got)
    }

    /// `run` a block at a time, `see` given each block's number and its input rows before it.
    fn seen(&mut self, tokens: &[u32], see: &mut dyn FnMut(usize, &[f32])) -> io::Result<Vec<f32>> {
        self.hand_over(tokens, None)?;
        let (_, plan) = self.plan(tokens.len(), Logits::Whole, Inputs::Whole);
        let x = Slice { buf: Buf::X, at: 0, bytes: 4 * tokens.len() * self.shape.width };
        for (b, from) in plan.begins.iter().enumerate() {
            see(b, &self.exec.read(x));
            self.exec.steps(&plan.steps[*from..plan.begins.get(b + 1).copied().unwrap_or(plan.steps.len())]);
        }
        self.went_on(tokens.len());
        Ok(self.exec.read(Slice { buf: Buf::Logits, at: 0, bytes: 4 * tokens.len() * self.shape.vocab }))
    }

    /// A run of these tokens that leaves the context where it was, by the card's clock: each kernel's name and its times (`Exec::timed`).
    fn timed(&mut self, tokens: &[u32]) -> io::Result<Vec<(String, [u64; 2])>> {
        self.hand_over(tokens, None)?;
        let logits = if tokens.len() > self.sizes.ends { Logits::None } else { Logits::Whole };
        let (_, plan) = self.plan(tokens.len(), logits, if logits == Logits::None { self.inputs(tokens.len()) } else { Inputs::Whole });
        let times = self.exec.timed(&plan);
        self.most = self.most.max(self.pos + tokens.len());
        Ok(plan.steps.iter().map(|s| s.kernel.name.clone()).zip(times).collect())
    }

    /// The draft model's run behind one of the main model's of `fed` tokens, by the card's clock (`timed`).
    fn timed_guess(&mut self, fed: usize) -> Vec<(String, [u64; 2])> {
        let Some(rows) = self.guesses() else { return vec![] };
        let said = |pos: usize, count: usize| Pos { pos: pos as u32, count: count as u32, ..Default::default() }.bytes();
        self.exec.write(Slice { buf: Buf::FedPos, at: 0, bytes: 16 }, &said(self.pos - fed, fed));
        self.exec.write(Slice { buf: Buf::HeadPos, at: 0, bytes: 16 }, &said(self.pos, rows));
        let (_, plan) = self.planned(Kind::Head { fed: room(fed), rows });
        let times = self.exec.timed(&plan);
        plan.steps.iter().map(|s| s.kernel.name.clone()).zip(times).collect()
    }

    /// A text of any length, in runs of `by` tokens; the logits behind its last token.
    pub fn read(&mut self, tokens: &[u32], by: usize) -> io::Result<Vec<f32>> {
        let last = (tokens.len() - 1) % by.min(self.sizes.ends) + 1;
        let (before, last) = tokens.split_at(tokens.len() - last);
        self.read_on(before, by)?;
        let mut got = self.run(last, true)?;
        Ok(got.split_off(got.len() - self.shape.vocab))
    }

    /// `read` for tokens that others follow: nobody reads their logits.
    pub fn read_on(&mut self, tokens: &[u32], by: usize) -> io::Result<()> {
        let mut left = tokens;
        while !left.is_empty() {
            let most = left.len().min(by);
            // As long a run as there is, where the card's units read it; what is too short for that, or has none, in runs of 32 or some times as many.
            let long = most.min(self.sizes.long);
            let short = if self.rounds && most > READ { most.min(self.sizes.rows) / READ * READ } else { most.min(READ) };
            let (some, rest) = left.split_at(if self.inputs(long) == Inputs::Halves { long } else { short });
            self.ran(some, None, Logits::None, self.inputs(some.len()))?;
            left = rest;
        }
        Ok(())
    }
}
