//! A run, from tokens to logits, and a prompt's pieces, which are runs all of whose tokens stand; `draft` makes the others.
//!
//! Every number follows from the file and the tokens alone: not from how the tokens were cut into runs, nor from where an
//! expert lay.

use super::Nemo;
use super::exec::{Exec, Finished, Hand, Next, Seen};
use super::hand::{Cpu, Times};
use super::ledger;
use super::mend;
use super::moves::{Chosen, Due, PIECE};
use super::plan::{self, Buf, Plan, Rows, Run, SHORT, Slice};
use super::shape::Moe;
use super::state::EVERY;
use crate::nemo_kernels::{NONE, few, host_words};
use crate::progress;
use crate::report::Stats;
use crate::store::Store;
use std::cell::Cell;
use std::io;
use std::ops::Range;
use std::time::Instant;

/// What a run is for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    /// The text's next tokens as they are written, `plan::SHORT` at most.
    Written,
    /// A piece of a prompt that goes on, and a prompt's last.
    Piece,
    Prompt,
}

/// The CPU's side of a run: what the model has beside what carries the plan out.
pub(super) struct Side<'a> {
    m: Moe,
    cpu: &'a mut Cpu,
    store: &'a mut Store,
    stats: &'a mut Stats,
    /// What they were before the run.
    counted: Stats,
    kind: Kind,
    routed: &'a mut [u32],
    /// With `Sizes::record` the experts' input, [row][stage][latent].
    z: &'a mut [f32],
    /// Whether what left VRAM is in `Buf::Leaving`, and whether the GPU is done with `Buf::Coming` (`Nemo`).
    landed: &'a Cell<bool>,
    free: &'a Cell<bool>,
    chosen: &'a mut Chosen,
    /// `Buf::Coming`, and the bytes of a place there.
    coming: (*mut u8, usize),
    /// For a long run: by stage the bytes of an expert in VRAM and how its helpings are laid out; experts that `Buf::Scratch` has room for and
    /// pairs that a helping has.
    ones: Vec<(u64, crate::nemo_kernels::by_expert::Laid)>,
    room: (usize, usize),
}

impl Hand for Side<'_> {
    fn stage(&mut self, s: usize, rows: &[u32], back: &mut [f32]) -> io::Result<()> {
        let m = &self.m;
        let words = host_words(m.latent, m.used);
        let stages = self.routed.len() / (rows.len() / words * m.used);
        // Every copy given before this run is done, but that a step of the head's, whose stage is behind all of the model's, may have gone before
        // those that bring experts in (`Exec::copy_late`), which are then the only ones.
        if !self.landed.replace(true) || s < stages {
            self.free.set(true);
        }
        if s % stages == 0 {
            self.stats.clone_from(&self.counted); // a run that goes once more is counted once
        }
        for (row, z) in self.z.chunks_exact_mut(stages * m.latent).enumerate() {
            let own = &rows[row * words..][..m.latent];
            z[s * m.latent..][..m.latent].iter_mut().zip(own).for_each(|(z, &w)| *z = f32::from_bits(w));
        }
        let (landed, chosen, coming) = ([self.landed, self.free], &mut *self.chosen, self.coming);
        self.cpu.stage(m, self.store, self.stats, self.kind, s, rows, back, self.routed, &mut |cpu, store| spare(m, landed, chosen, coming, store) || cpu.turn_next(m, store))
    }

    /// What came into RAM is turned while the drive is waited for, which takes longer than an expert's turning does. Here that would
    /// often keep the GPU waiting, so it is done only if the drive leaves too little time.
    fn idle(&mut self) -> bool {
        spare(&self.m, [self.landed, self.free], self.chosen, self.coming, self.store) || self.landed.get() && self.cpu.fresh.len() > UNTURNED && self.cpu.turn_next(&self.m, self.store)
    }

    /// Nothing is laid out for a trade or turned meanwhile: a long run has work for the whole processor.
    fn next(&mut self, s: usize, seen: &mut Seen, done: Finished) -> io::Result<Next> {
        self.landed.set(true);
        self.free.set(true);
        self.cpu.next(&self.m, self.store, self.stats, s, seen, done, self.routed, self.ones[s], self.room)
    }
}

/// The CPU's side of a run that asks before each stage whether to go on, with the share of the stages done. Told not to, it fails.
struct Asked<'a> {
    side: Side<'a>,
    on: &'a mut dyn FnMut(f64) -> bool,
    stages: usize,
    /// The last one asked for.
    stage: Option<usize>,
    /// Whether the run tells which stage it is at (`progress`): a prompt's, where that is asked for.
    told: bool,
}

impl Asked<'_> {
    fn begins(&mut self, s: usize) -> io::Result<()> {
        if self.stage.replace(s) != Some(s) {
            if self.told {
                progress::layer(s, self.stages, self.side.stats);
            }
            if !(self.on)(s as f64 / self.stages as f64) {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "told to stop"));
            }
        }
        Ok(())
    }
}

impl Hand for Asked<'_> {
    fn stage(&mut self, s: usize, rows: &[u32], back: &mut [f32]) -> io::Result<()> {
        self.begins(s)?;
        self.side.stage(s, rows, back)
    }

    fn idle(&mut self) -> bool {
        self.side.idle()
    }

    fn next(&mut self, s: usize, seen: &mut Seen, done: Finished) -> io::Result<Next> {
        self.begins(s)?;
        self.side.next(s, seen, done)
    }
}

/// Experts that wait to be turned at most, before the GPU's waits are used for it.
const UNTURNED: usize = if cfg!(test) { 2 } else { 24 };

/// The last trades' leavers into RAM, then the next trades' comers out of it, a piece at a time. False: nothing was to do.
fn spare(m: &Moe, [landed, free]: [&Cell<bool>; 2], chosen: &mut Chosen, coming: (*mut u8, usize), store: &mut Store) -> bool {
    // Safety: the GPU is done with `Coming`, and it has room for every trade of a pass.
    landed.get() && store.copy_some(8 * PIECE) || free.get() && unsafe { chosen.lay(store, m, coming, PIECE) }
}

impl Nemo {
    /// What carries a plan out, and the CPU's side of a run of `count` positions, whose picks go into `routed`.
    pub(super) fn sides(&mut self, kind: Kind, count: usize) -> (&mut dyn Exec, Side<'_>) {
        let room = (self.sizes.scratch, ledger::pairs(&self.shape, &self.sizes));
        let coming = self.exec.host(Slice { buf: Buf::Coming, at: 0, bytes: ledger::bytes(&self.shape, &self.sizes, Buf::Coming) }).as_mut_ptr();
        let ones = self.shape.all_stages().map(|s| (ledger::expert_bytes(&self.shape, s), ledger::laid(&self.shape, &self.sizes, s, count))).collect();
        self.cpu.long.start();
        let side = Side { m: self.shape.moe, cpu: &mut self.cpu, store: &mut self.store, counted: self.stats.clone(), stats: &mut self.stats, kind, routed: &mut self.routed, z: &mut self.z, landed: &self.landed, free: &self.free, chosen: &mut self.chosen, coming: (coming, ledger::largest_expert(&self.shape) as usize), ones, room };
        (&mut *self.exec, side)
    }

    /// Runs `tokens` from the text's end on, in pieces, and gives the logits asked for: a row of the vocabulary behind each
    /// token, behind the last, or none, where others follow at once. An error leaves the text at the end of the last piece
    /// that went well.
    pub fn batch(&mut self, tokens: &[u32], logits: Rows) -> io::Result<Vec<f32>> {
        self.batch_while(tokens, logits, &mut |_| true)
    }

    /// `batch` that asks `on` before each stage of a run whether to go on, with the share of the tokens done. Told not to, the run ends
    /// there as one that fails does.
    pub fn batch_while(&mut self, tokens: &[u32], logits: Rows, on: &mut dyn FnMut(f64) -> bool) -> io::Result<Vec<f32>> {
        self.takes(tokens)?;
        let most = if logits == Rows::All { self.sizes.long.min(ledger::logit_rows(&self.sizes)) } else { self.sizes.long };
        let (mut out, mut done) = (vec![], 0);
        while done < tokens.len() {
            let (piece, before) = (&tokens[done..tokens.len().min(done + most)], done);
            done += piece.len();
            let over = done == tokens.len();
            let (kind, at) = (if over && logits != Rows::None { Kind::Prompt } else { Kind::Piece }, self.pos);
            progress::reading(before, tokens.len(), &[piece.len()], &self.stats, || self.held_by_stage());
            let went = self.goes_on(piece, if logits == Rows::Last && !over { Rows::None } else { logits }, kind, &mut |share| on((before as f64 + share * piece.len() as f64) / tokens.len() as f64));
            if let Err(e) = went {
                return Err(self.mended(e));
            }
            self.lookup.iter_mut().for_each(|lookup| lookup.put(at, piece));
            // At a prompt's end, where the next one will most likely part from it, and now and then inside a long one.
            self.keep(if over && logits != Rows::None { 0 } else { EVERY });
            match logits {
                Rows::All => out.extend_from_slice(self.logits(0..piece.len())),
                Rows::Last if over => {
                    if !mend::numbers(self.logits(0..1)) {
                        return Err(self.mends());
                    }
                    out.extend_from_slice(self.logits(0..1));
                }
                _ => {}
            }
        }
        Ok(out)
    }

    pub(super) fn takes(&self, tokens: &[u32]) -> io::Result<()> {
        let refused = |what: String| Err(io::Error::new(io::ErrorKind::InvalidInput, what));
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= self.shape.vocab) {
            return refused(format!("token {t} of a vocabulary of {}", self.shape.vocab));
        }
        if self.pos + tokens.len() > self.sizes.ctx {
            return refused(format!("{} tokens behind {} in a context of {} positions", tokens.len(), self.pos, self.sizes.ctx));
        }
        Ok(())
    }

    /// These of the rows of logits that the last run left, once the GPU has them.
    pub(super) fn logits(&mut self, rows: Range<usize>) -> &[f32] {
        self.exec.given();
        let row = 4 * self.shape.vocab as u64;
        let these = Slice { buf: Buf::HostLogits, at: rows.start as u64 * row, bytes: rows.len() as u64 * row };
        // Safety: every pattern of bits is a float.
        let (before, rows, after) = unsafe { self.exec.host(these).align_to() };
        assert!(before.is_empty() && after.is_empty());
        rows
    }

    /// Of each of the `count` rows of logits that a run with `Rows::Few` left what a pick can weigh, once the card has it. None: that row is to be
    /// looked through whole (`whole_row`).
    pub(super) fn few(&mut self, count: usize) -> Vec<Option<Vec<(u32, f32)>>> {
        self.exec.given();
        let words = few::words(self.shape.vocab);
        let these = Slice { buf: Buf::Few, at: 0, bytes: 4 * (count * words) as u64 };
        // Safety: every pattern of bits is a word.
        let (before, rows, after) = unsafe { self.exec.host(these).align_to::<u32>() };
        assert!(before.is_empty() && after.is_empty());
        rows.chunks_exact(words).map(few::read).collect()
    }

    /// A row of the logits that such a run left on the card.
    pub(super) fn whole_row(&mut self, row: usize) -> Vec<f32> {
        let (bytes, mut held) = (4 * self.shape.vocab as u64, vec![]);
        self.exec.read(&[Slice { buf: Buf::Logits, at: row as u64 * bytes, bytes }], &mut held);
        held.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().expect("four bytes"))).collect()
    }

    /// The plan of a run. A short one's is made once for each list of steps there is, and only told its position.
    fn plan(&mut self, run: Run) -> Plan {
        match self.plans.iter().position(|p| p.has_steps_of(&self.shape, &self.sizes, run)) {
            Some(at) => {
                let mut plan = self.plans.swap_remove(at);
                plan.goes_to(run);
                plan
            }
            None => plan::plan(&self.shape, &self.sizes, &self.kernels, run),
        }
    }

    /// One run, all of whose tokens stand. If it fails the text is as it was before, and the run is not counted.
    pub(super) fn goes_on(&mut self, tokens: &[u32], logits: Rows, kind: Kind, on: &mut dyn FnMut(f64) -> bool) -> io::Result<()> {
        let (counted, pos, copy) = (self.stats.clone(), self.pos, self.copy);
        self.run(tokens, logits, kind, on)?;
        let moved = self.ends(tokens.len(), tokens.len(), kind);
        if moved.is_err() {
            // An expert that VRAM cannot take, for its bytes are wrong: a text that used it does not stand either.
            (self.pos, self.copy, self.places.last) = (pos, copy, None);
            self.stats = counted;
        }
        moved
    }

    /// One run from the text's end on, which leaves its picks, and its logits for `logits`. The text itself stays where it was:
    /// `ends` says how many of the tokens stand. If the run fails it is not counted, and what the text goes on from is whole. `on` is
    /// asked before each stage whether to go on.
    pub(super) fn run(&mut self, tokens: &[u32], logits: Rows, kind: Kind, on: &mut dyn FnMut(f64) -> bool) -> io::Result<()> {
        let (t0, count, m) = (Instant::now(), tokens.len(), self.shape.moe);
        self.what_is_due()?;
        self.makes_room(self.pos + count, count)?;
        self.embedded(tokens)?;
        self.head.iter_mut().for_each(|head| head.seen.takes(tokens, &self.sizes));
        let plan = self.plan(Run { pos: self.pos, count, copy: self.copy, logits });
        self.routed.clear();
        self.routed.resize(count * self.shape.stages.len() * m.used, 0);
        self.places.last = None; // its copies of the state are written now
        let others = self.stats.ssd + self.stats.cpu_experts;
        self.z.clear();
        self.z.resize(if self.sizes.record { count * self.shape.stages.len() * m.latent } else { 0 }, 0.0);
        let done = self.carry(&plan, kind, on);
        if count <= SHORT {
            self.plans.push(plan);
        } else if done.is_ok() {
            self.exec.given();
        }
        done?;
        self.stats.gpu += t0.elapsed().as_secs_f64() - (self.stats.ssd + self.stats.cpu_experts - others);
        if plan::goes_long(&self.sizes, count) && std::env::var_os("KEYHOLE_TIMES").is_some() {
            self.said(count, t0.elapsed().as_secs_f64());
        }
        Ok(())
    }

    /// Carries a plan out, the picks into `routed`, which has room for them; `on` as in `run`. If it fails nothing is left on its way, and
    /// it is not counted.
    pub(super) fn carry(&mut self, plan: &Plan, kind: Kind, on: &mut dyn FnMut(f64) -> bool) -> io::Result<()> {
        let (counted, stages, clock) = (self.stats.clone(), self.shape.stages.len(), self.clock);
        let (exec, side) = self.sides(kind, plan.run.count);
        let mut hand = Asked { side, on, stages, stage: None, told: kind != Kind::Written && progress::on() };
        let ran = if clock { exec.clocked(plan, &mut hand) } else { exec.run(plan, &mut hand).map(|()| None) };
        self.worked = *ran.as_ref().unwrap_or(&None);
        if let Err(e) = ran {
            // The other reads of the stage may still be on their way, or have failed too: the next run is not told of them.
            self.exec.settle();
            self.landed.set(true);
            self.free.set(true);
            while self.store.settled().is_err() {}
            self.stats = counted;
            return Err(e);
        }
        Ok(())
    }

    /// The text goes on by the first `stand` tokens of the run of `count` just done, and they alone are counted, as tokens and by
    /// the experts they picked, some of which may trade places now, by what the run was. An error is one of these trades: the text
    /// has gone on.
    pub(super) fn ends(&mut self, count: usize, stand: usize, kind: Kind) -> io::Result<()> {
        let t0 = Instant::now();
        self.stands(count, stand);
        self.routed.truncate(stand * self.shape.stages.len() * self.shape.moe.used);
        self.stats.tokens += stand;
        if let Some(Ok(gave)) = self.gave.take_if(|gave| gave.is_ok()) {
            // The card has nothing to do until it gets the next draft's commands: the rest is done beside it.
            self.due = Some(Due { stand, routed: self.routed.clone(), gave, wanted: self.wanted_by_the_head() });
            return Ok(());
        }
        let routed = std::mem::take(&mut self.routed);
        self.counts(stand, &routed);
        self.routed = routed;
        // Behind a written token's last stage the GPU has some two milliseconds left, in which this is done.
        let moved = self.follow(stand, kind);
        self.exec.given();
        *(if kind == Kind::Written { &mut self.stats.gpu } else { &mut self.stats.cpu_experts }) += t0.elapsed().as_secs_f64();
        moved
    }

    /// What was put off when the last pass ended, until now, when the processor would else wait for the card: the pass's picks are counted, and the
    /// next trades chosen by them.
    pub(super) fn what_is_due(&mut self) -> io::Result<()> {
        let Some(Due { stand, routed, gave, wanted }) = self.due.take() else { return Ok(()) };
        self.counts(stand, &routed);
        self.chooses(gave, stand, wanted)
    }

    /// Counts the picks of `stand` positions, for what VRAM and RAM keep.
    fn counts(&mut self, stand: usize, routed: &[u32]) {
        let (m, slot) = (self.shape.moe, &self.slot);
        self.recent.tokens(stand, self.shape.stages.len(), m.used, m.experts, routed);
        self.store.touch_run(stand, routed, Some(&|id| slot[id as usize] == NONE));
    }

    /// Where a long run's time went.
    fn said(&self, count: usize, seconds: f64) {
        let t: Times = self.cpu.long.times;
        let ms = |s: f64| 1e3 * s;
        eprintln!(
            "  a long run of {count}: {:.1} ms; waited {:.1} for the picks, {:.1} for copies and helpings, {:.1} for the drive; {:.1} packing, {:.1} computing, {:.1} sorting; {} experts at home, {} sent, {} by the CPU, {} of the two read, {} helpings",
            ms(seconds), ms(t.picks), ms(t.card), ms(t.drive), ms(t.packing), ms(t.computing), ms(t.sorting), t.home, t.sent, t.own, t.read, t.helpings
        );
    }
}
