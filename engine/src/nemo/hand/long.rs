//! The CPU's side of a stage of a long run. Every expert that VRAM lacks is laid out in a slot of
//! `Buf::Scratch` as soon as RAM holds it; of these and of the stage's own in VRAM the CPU puts helpings together, by expert, until
//! every pick stands in one. Where the CPU cannot write VRAM an expert is laid out in `Buf::Passing`, and the card copies it.
//!
//! But those that few of the run's positions picked it computes itself. The link takes as long for an expert whoever picked it, the CPU
//! a little longer for each position: what either takes the last ones say (`Prices`). Three threads fill the link, and the others compute
//! meanwhile, as many experts as they are through with by the time the rest is laid out. The outputs go into `Buf::Back`, and the card
//! copies them to the others'.
//!
//! What makes it safe is kept here alone: a slot of `Scratch` and a place of `Lists` are written again only when every helping that
//! named them is done, a place of `Passing` when its copy is, and a helping names no expert that has not landed or whose copy could
//! still come after it.

use super::super::exec::{Finished, Next, Seen};
use super::super::moves::packed;
use super::{job, refused};
use super::super::plan::{Buf, PLACES, Slice};
use super::super::shape::Moe;
use crate::lanes;
use crate::nemo_kernels::by_expert::{self, COLUMNS, Laid, Pair};
use crate::nemo_kernels::{NONE, host_words};
use crate::report::Stats;
use crate::store::Store;
use std::cmp::Reverse;
use std::collections::VecDeque;
use std::io;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

#[cfg(test)]
mod tests;

#[cfg(test)]
thread_local! {
    /// For the tests of the whole model: the CPU computes the experts of so many positions at most, whatever the prices are.
    pub(in super::super) static FEW: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Experts laid out at a time, a task each. Few at a time keep the card at work; the RAM's own rate, not the number of threads, says how
/// fast they are laid out.
const TOGETHER: usize = 4;
/// Helpings given and not yet done behind which no further one of the stage's own experts goes: a queue of those would stand before
/// the experts that are on their way.
const AHEAD: usize = 3;
/// A helping of experts sent waits for no more of them than one in so many of the places of `Scratch`: the CPU lays the next ones out while
/// the card is at these. Where it waited for all 48 places, pieces of 180 to 1,500 tokens took 10 to 25% longer than for 16.
const PART: usize = 3;
/// Experts that the CPU computes at a time: work for all of its threads for half a millisecond.
const COMPUTED: usize = 8;
/// Threads that lay experts out while the others compute some: three fill the link (`kbench nemo direct`: 21.9 GB/s, two 20.5, all 22.5).
const LAYING: usize = 3;
/// What each further position that picked an expert takes the CPU, of what the first one does: the weights are read and decoded once.
const FURTHER: f64 = 0.26;

/// What an expert takes, in seconds, by the last ones; 0: none said so yet.
#[derive(Default, Clone, Copy)]
struct Prices {
    /// One laid out for the card.
    link: f64,
    /// One that the CPU computes for one position.
    own: f64,
}

impl Prices {
    /// What the CPU takes for an expert that so many positions picked, on all of its threads.
    fn of(self, positions: usize) -> f64 {
        self.own * (1.0 + FURTHER * (positions - 1) as f64)
    }

    /// How many of the experts that a stage lacks in VRAM the CPU computes itself: the last of them, which so many positions `picked` each, those
    /// of the most first. As many as the threads that the link leaves it are through with by the time the others are laid out, and as `rows` has
    /// room for their outputs. So that both prices go on being learned the first is laid out whatever it costs, and the last computed if a single
    /// position picked it. Before there are both prices, those of four positions at most.
    fn own(self, picked: &[usize], mut rows: usize, threads: usize) -> usize {
        let few = if self.link == 0.0 || self.own == 0.0 { Some(4) } else { None };
        #[cfg(test)]
        let few = FEW.get().or(few);
        let share = threads.saturating_sub(LAYING) as f64 / threads as f64;
        let (mut laid, mut computed) = (self.link * picked.len() as f64, 0.0);
        let mut count = 0;
        for &positions in picked.iter().skip(1).rev() {
            (laid, computed) = (laid - self.link, computed + self.of(positions) / share);
            let sooner = few.map_or(computed <= laid, |few| positions <= few);
            if positions > rows || !(sooner || count == 0 && positions == 1) {
                break;
            }
            (rows, count) = (rows - positions, count + 1);
        }
        count
    }
}

/// A price after one more of its kind. One that took more than four times as long as the last ones counts as four: the PC slept, or another
/// program had it.
fn learned(price: &mut f64, one: f64) {
    *price = if *price > 0.0 { *price + (one.min(4.0 * *price) - *price) / 8.0 } else { one };
}

/// An expert that lies in VRAM from vec4 `at` of its buffer on, and those of its pairs that stand in no helping yet.
struct Left {
    at: u32,
    pairs: Range<usize>,
}

/// An expert that VRAM lacks and that was not laid out yet.
struct Away {
    id: u32,
    pairs: Range<usize>,
    /// Whether the drive reads it for this stage.
    read: bool,
    /// Whether the CPU computes it.
    own: bool,
}

/// Where the time of a long run went, in seconds of the thread that hands it to the card.
#[derive(Default, Clone, Copy)]
pub(in super::super) struct Times {
    /// Waiting for a stage's picks, for a copy or a helping to be done, for the drive; laying experts out; computing some; sorting the picks.
    pub picks: f64,
    pub card: f64,
    pub drive: f64,
    pub packing: f64,
    pub computing: f64,
    pub sorting: f64,
    /// Experts computed in their slots, sent over the link, computed by the CPU, and of these two read from the drive.
    pub home: usize,
    pub sent: usize,
    pub own: usize,
    pub read: usize,
    pub helpings: usize,
}

#[derive(Default)]
pub(in super::super) struct Long {
    /// The stage that all below is of; None before a stage's first call.
    stage: Option<usize>,
    /// Every pick of the stage, by expert, an expert's in the order of the run's rows.
    pairs: Vec<Pair>,
    home: VecDeque<Left>,
    /// Asked of the store, and those that wait until RAM has places for them.
    away: Vec<Away>,
    later: Vec<Away>,
    /// In `Scratch`, each with the number of its copy, 0 if the CPU laid it out there itself, and its place.
    sent: VecDeque<(usize, usize, Left)>,
    /// How many copies, or helpings, have to be done before the place may be written again: of `Passing`, `Scratch`, `Lists`.
    passing: Vec<usize>,
    scratch: Vec<usize>,
    places: [usize; 2 * PLACES],
    /// Given so far, and whether some of it since the card was last told to begin.
    copies: usize,
    helps: usize,
    unsent: bool,
    /// The stage's outputs that the CPU computed, row by row of `Back`, and where the card is to copy each: all at once at the stage's end.
    outputs: Vec<(Slice, Slice)>,
    /// The inputs of the experts that it computes.
    z: Vec<f32>,
    prices: Prices,
    /// When the last answer was given that has the CPU wait for the card.
    waits: Option<(Instant, bool)>,
    pub(in super::super) times: Times,
}

impl Long {
    /// Before a run: nothing of one that failed is left.
    pub(in super::super) fn start(&mut self) {
        (self.stage, self.waits, self.times) = (None, None, Times::default());
    }

    /// The next answer for stage `s` (`exec::Hand::next`). `routed` is the run's, [row][stage][pick]; an expert of the stage has so many bytes in VRAM, and
    /// its helpings are laid out so; `room`: the experts of `Scratch` and the pairs of a helping.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn next(&mut self, m: &Moe, store: &mut Store, stats: &mut Stats, work: &mut lanes::Work, s: usize, seen: &mut Seen, done: Finished, routed: &mut [u32], (one, laid): (u64, Laid), room: (usize, usize)) -> io::Result<Next> {
        if let Some((since, picks)) = self.waits.take() {
            *(if picks { &mut self.times.picks } else { &mut self.times.card }) += since.elapsed().as_secs_f64();
        }
        let (scratch, pairs) = room;
        if self.stage != Some(s) {
            let t = Instant::now();
            self.begin(m, store, stats, s, seen, routed, (seen.passing.len() / one as usize, scratch))?;
            self.times.sorting += t.elapsed().as_secs_f64();
        }
        loop {
            store.prefetch(&[])?; // takes the drive's reports and waits for none
            let sent = self.send(m, store, stats, seen, work, done, one)?;
            if let Some(copies) = sent.as_ref().filter(|copies| !copies.is_empty()) {
                return Ok(Next::Copy(copies.clone()));
            }
            if let Some(place) = self.help(seen.lists, done, pairs, laid) {
                return Ok(Next::Help(place));
            }
            if sent.is_some() {
                return Ok(Next::Again);
            }
            let own = self.there(store);
            if !own.is_empty() {
                // The card goes on meanwhile with all that it was given.
                if std::mem::take(&mut self.unsent) {
                    return Ok(Next::Send);
                }
                let experts: Vec<Away> = own.iter().rev().map(|&i| self.away.remove(i)).collect();
                self.compute(m, store, stats, seen.rows, seen.back, work, &experts, crate::cpu::run)?;
                self.are_done(store, stats, &experts)?;
                return Ok(Next::Again);
            }
            if self.home.is_empty() && self.away.is_empty() && self.later.is_empty() && self.sent.is_empty() {
                if !self.outputs.is_empty() {
                    self.copies += 1;
                    return Ok(Next::Copy(std::mem::take(&mut self.outputs)));
                }
                (self.stage, self.waits) = (None, Some((Instant::now(), true)));
                return Ok(Next::Done);
            }
            if std::mem::take(&mut self.unsent) {
                return Ok(Next::Send);
            }
            // With room for an expert it is the drive that is behind, else the card.
            let room = |of: &[usize], done: usize| of.iter().any(|&until| until <= done);
            if self.away.is_empty() || !(self.passing.is_empty() || room(&self.passing, done.copies)) || !room(&self.scratch, done.helps) {
                self.waits = Some((Instant::now(), false));
                return Ok(Next::Wait);
            }
            let t = Instant::now();
            static WAIT_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *WAIT_ON.get_or_init(|| std::env::var_os("KEYHOLE_NEMO_WAIT_ON").is_none_or(|v| v != "0")) {
                let ids: Vec<u32> = self.away.iter().map(|a| a.id).collect();
                store.wait_on(&ids)?;
            } else {
                store.wait(&[self.away[0].id])?;
            }
            let took = t.elapsed().as_secs_f64();
            (self.times.drive, stats.ssd) = (self.times.drive + took, stats.ssd + took);
        }
    }

    /// The stage's picks sorted by expert, and every expert that VRAM lacks asked of the store.
    #[allow(clippy::too_many_arguments)]
    fn begin(&mut self, m: &Moe, store: &mut Store, stats: &mut Stats, s: usize, seen: &Seen, routed: &mut [u32], (passing, scratch): (usize, usize)) -> io::Result<()> {
        let words = host_words(m.latent, m.used);
        let (count, stages) = (seen.rows.len() / words, routed.len() / (seen.rows.len() / words * m.used));
        let (mut slot, mut ends) = (vec![NONE; m.experts], vec![0; m.experts + 1]);
        for (row, words) in seen.rows.chunks_exact(words).enumerate() {
            let picked = &words[m.latent..];
            routed[(row * stages + s) * m.used..][..m.used].copy_from_slice(&picked[..m.used]);
            for (&e, &own) in picked[..m.used].iter().zip(&picked[2 * m.used..]) {
                slot[e as usize] = own;
                ends[e as usize + 1] += 1;
            }
        }
        (0..m.experts).for_each(|e| ends[e + 1] += ends[e]);
        let mut at = ends.clone();
        self.pairs.clear();
        self.pairs.resize(count * m.used, [0; 2]);
        for row in 0..count {
            for (j, &e) in routed[(row * stages + s) * m.used..][..m.used].iter().enumerate() {
                self.pairs[at[e as usize]] = [row as u32, (row * m.used + j) as u32];
                at[e as usize] += 1;
            }
        }
        let mut picked: Vec<(usize, Range<usize>)> = (0..m.experts).map(|e| (e, ends[e]..ends[e + 1])).filter(|(_, pairs)| !pairs.is_empty()).collect();
        picked.sort_by_key(|(_, pairs)| Reverse(pairs.len()));

        // What last left VRAM is there by now: RAM has it before anything is asked of the drive.
        store.copy_all();
        let (home, away): (Vec<_>, Vec<_>) = picked.into_iter().partition(|(e, _)| slot[*e] != NONE);
        self.home = home.into_iter().map(|(e, pairs)| Left { at: slot[e], pairs }).collect();
        let mut away: Vec<Away> = away.into_iter().map(|(e, pairs)| (((s * m.experts) + e) as u32, pairs)).map(|(id, pairs)| Away { id, pairs, read: !store.holds(id), own: false }).collect();
        // Those of the fewest positions stand last.
        let picked: Vec<usize> = away.iter().map(|a| a.pairs.len()).collect();
        let own = self.prices.own(&picked, seen.back.len() / m.latent, crate::cpu::threads());
        let sent = away.len() - own;
        away[sent..].iter_mut().for_each(|a| a.own = true);
        away.sort_by_key(|a| a.read); // where RAM has fewer places than the stage needs, none it holds is let go of before its turn
        let picks = |read: bool| away.iter().filter(|a| a.read == read).map(|a| a.pairs.len()).sum::<usize>();
        let (from_ram, from_ssd) = (picks(false), picks(true));
        stats.from_ram += from_ram;
        stats.from_ssd += from_ssd;
        stats.from_vram += count * m.used - from_ram - from_ssd;
        (self.times.home, self.times.sent, self.times.own) = (self.times.home + self.home.len(), self.times.sent + sent, self.times.own + own);
        self.times.read += away.iter().filter(|a| a.read).count();

        self.sent.clear();
        (self.passing, self.scratch, self.places) = (vec![0; passing], vec![0; scratch], [0; 2 * PLACES]);
        self.outputs.clear();
        (self.copies, self.helps, self.unsent, self.stage) = (0, 0, false, Some(s));
        (self.away, self.later) = (vec![], away);
        self.ask(store, stats)
    }

    /// Asks the store for as many of the experts left as RAM has places for.
    fn ask(&mut self, store: &mut Store, stats: &mut Stats) -> io::Result<()> {
        let after = self.later.split_off(self.later.len().min(store.unpinned()));
        self.away = std::mem::replace(&mut self.later, after);
        let late = store.late;
        store.ask(&self.away.iter().map(|a| a.id).collect::<Vec<_>>())?;
        stats.late += store.late - late;
        Ok(())
    }

    /// Lays out experts that have arrived, where there are places for them, those most picked first, and says how the card copies them:
    /// not at all where they lie in `Scratch` already. None if there was nothing to lay out. The threads that the link has no use for
    /// compute some of the CPU's own meanwhile (`beside`).
    #[allow(clippy::too_many_arguments)]
    fn send(&mut self, m: &Moe, store: &mut Store, stats: &mut Stats, seen: &mut Seen, work: &mut lanes::Work, done: Finished, one: u64) -> io::Result<Option<Vec<(Slice, Slice)>>> {
        let free = |of: &[usize], done: usize| (0..of.len()).filter(|&i| of[i] <= done).take(TOGETHER).collect::<Vec<_>>();
        let direct = self.passing.is_empty();
        let to = free(&self.scratch, done.helps);
        let from = if direct { to.clone() } else { free(&self.passing, done.copies) };
        let most = from.len().min(to.len());
        let here: Vec<usize> = (0..self.away.len()).filter(|&i| !self.away[i].own && store.arrived(self.away[i].id)).take(most).collect();
        if here.is_empty() {
            return Ok(None);
        }
        let t = Instant::now();
        let mut taken = [&here[..], &self.beside(store, here.len())].concat();
        taken.sort_unstable();
        let (own, experts): (Vec<Away>, Vec<Away>) = taken.into_iter().rev().map(|i| self.away.remove(i)).partition(|a| a.own);
        let ids: Vec<u32> = experts.iter().map(|a| a.id).collect();
        let rooms = if direct { &mut *seen.scratch } else { &mut *seen.passing };
        let rooms = rooms.chunks_exact_mut(one as usize).enumerate().filter(|(place, _)| from[..ids.len()].contains(place)).map(|(_, room)| room).collect();
        let (laid, mut computed, held) = (AtomicU64::new(0), Ok(()), &*store);
        packed(held, m, &ids, rooms, |tasks, lay| {
            let lay = |task| {
                lay(task);
                laid.fetch_max(t.elapsed().as_nanos() as u64, Relaxed);
            };
            if own.is_empty() {
                return crate::cpu::run(tasks, &lay);
            }
            computed = self.compute(m, held, stats, seen.rows, seen.back, work, &own, |others, compute| crate::cpu::run_both((tasks, &lay), LAYING, (others, compute)));
        })?;
        computed?;
        self.are_done(store, stats, own.iter().chain(&experts))?;
        let took = laid.into_inner() as f64 * 1e-9;
        let place = |buf: Buf, i: usize| Slice { buf, at: i as u64 * one, bytes: one };
        let mut copies = vec![];
        if !direct {
            self.copies += 1;
            self.unsent = true;
        }
        for (expert, (&from, &to)) in experts.into_iter().zip(from.iter().zip(&to)) {
            if !direct {
                self.passing[from] = self.copies;
                copies.push((place(Buf::Passing, from), place(Buf::Scratch, to)));
            }
            self.scratch[to] = usize::MAX;
            self.sent.push_back((if direct { 0 } else { self.copies }, to, Left { at: (to as u64 * one / 16) as u32, pairs: expert.pairs }));
        }
        (self.times.packing, stats.cpu_experts) = (self.times.packing + took, stats.cpu_experts + took);
        learned(&mut self.prices.link, took / ids.len() as f64);
        Ok(Some(copies))
    }

    /// These have been laid out or computed. One read for a single row would count as used just now, and push out those that later stages pick a hundred
    /// times.
    fn are_done<'a>(&mut self, store: &mut Store, stats: &mut Stats, experts: impl IntoIterator<Item = &'a Away>) -> io::Result<()> {
        store.age(&experts.into_iter().filter(|a| a.read).map(|a| a.id).collect::<Vec<_>>());
        if self.away.is_empty() && !self.later.is_empty() {
            self.ask(store, stats)?;
        }
        Ok(())
    }

    /// Which of the experts that the CPU computes and that have arrived it computes while it lays out so many, by their places in `away`: as many as
    /// the threads that the link leaves it have time for. None before there are both prices: each kind is then timed alone.
    fn beside(&self, store: &Store, laid: usize) -> Vec<usize> {
        let (threads, Prices { link, own }) = (crate::cpu::threads(), self.prices);
        if threads <= LAYING || link == 0.0 || own == 0.0 {
            return vec![];
        }
        let mut left = link * laid as f64 * (threads - LAYING) as f64 / threads as f64;
        let fits = |&i: &usize| {
            let fits = left > 0.0;
            left -= self.prices.of(self.away[i].pairs.len());
            fits
        };
        self.there(store).into_iter().take_while(fits).collect()
    }

    /// Some of the experts that the CPU computes and that have arrived, by their places in `away`.
    fn there(&self, store: &Store) -> Vec<usize> {
        (0..self.away.len()).filter(|&i| self.away[i].own && store.arrived(self.away[i].id)).take(COMPUTED).collect()
    }

    /// Computes these of the experts that few positions picked (`there`), by tasks that the caller `runs`, all of them.
    #[allow(clippy::too_many_arguments)]
    fn compute(&mut self, m: &Moe, store: &Store, stats: &mut Stats, inputs: &[u32], back: &mut [f32], work: &mut lanes::Work, experts: &[Away], runs: impl FnOnce(usize, &(dyn Fn(usize) + Sync))) -> io::Result<()> {
        let spent = AtomicU64::new(0);
        let (words, bytes, first) = (host_words(m.latent, m.used), 4 * m.latent as u64, self.outputs.len());
        let row = |buf: Buf, row: usize| Slice { buf, at: row as u64 * bytes, bytes };
        self.z.clear();
        for &[from, to] in experts.iter().flat_map(|a| &self.pairs[a.pairs.clone()]) {
            self.z.extend(inputs[from as usize * words..][..m.latent].iter().map(|&w| f32::from_bits(w)));
            self.outputs.push((row(Buf::Back, self.outputs.len()), row(Buf::Outs, to as usize)));
        }
        // An output's row is its input's.
        let (rows, mut at): (Vec<u32>, _) = ((0..(self.outputs.len() - first) as u32).collect(), 0);
        let jobs: Vec<lanes::Job> = experts
            .iter()
            .map(|a| {
                let own = &rows[at..at + a.pairs.len()];
                at += own.len();
                job(store, m, a.id, own, own)
            })
            .collect();
        let done = lanes::experts_beside(&jobs, &self.z, &mut back[first * m.latent..self.outputs.len() * m.latent], work, |tasks, f| {
            runs(tasks, &|task| {
                let t = Instant::now();
                f(task);
                spent.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            })
        });
        if let Err(at) = done {
            return Err(refused(store, m, experts[at].id));
        }
        // What it takes all threads, whether it had them all or not.
        let took = spent.into_inner() as f64 * 1e-9 / crate::cpu::threads() as f64;
        (self.times.computing, stats.cpu_experts) = (self.times.computing + took, stats.cpu_experts + took);
        learned(&mut self.prices.own, took / experts.iter().map(|a| Prices { link: 0.0, own: 1.0 }.of(a.pairs.len())).sum::<f64>());
        Ok(())
    }

    /// Puts the next helping together: of experts sent, or else of the stage's own. The card goes through a full helping faster than through
    /// the same pairs in several, so those sent wait for others until they fill one, but where it has nothing else to do, no other is on
    /// its way or they hold a third of the places (`PART`): a prompt of 6,579 tokens was read at 1,129 a second so for 1,090 on an RX 7900 GRE, in 1,550
    /// helpings for 2,763.
    fn help(&mut self, lists: &mut [u32], done: Finished, room: usize, laid: Laid) -> Option<u8> {
        let free = |of: Range<usize>, places: &[usize]| of.into_iter().find(|&p| places[p] <= done.helps);
        let there = self.sent.iter().take_while(|(copy, ..)| *copy <= done.ready).count();
        let pairs = self.sent.iter().take(there).map(|(.., left)| left.pairs.len()).sum::<usize>();
        let (place, sent) = match free(PLACES..2 * PLACES, &self.places) {
            Some(place) if there > 0 && (pairs >= room || self.helps == done.helps || PART * (there + TOGETHER) > self.scratch.len() || there == self.sent.len() && self.away.iter().all(|a| a.own) && self.later.is_empty()) => (place, true),
            _ if self.home.is_empty() || self.helps - done.helps >= AHEAD => return None,
            _ => (free(0..PLACES, &self.places)?, false),
        };
        self.helps += 1;
        let (mut columns, mut left, mut there): (Vec<(u32, Range<usize>)>, _, _) = (vec![], room, there);
        while columns.len() < COLUMNS && left > 0 {
            let first = if sent { self.sent.front_mut().filter(|_| there > 0).map(|(.., left)| left) } else { self.home.front_mut() };
            let Some(expert) = first else { break };
            let end = expert.pairs.end.min(expert.pairs.start + laid.deep().min(left));
            columns.push((expert.at, expert.pairs.start..end));
            left -= laid.places(end - expert.pairs.start);
            expert.pairs.start = end;
            if !expert.pairs.is_empty() {
                continue;
            }
            match sent {
                true => {
                    let (_, place, _) = self.sent.pop_front().expect("its first");
                    self.scratch[place] = self.helps;
                    there -= 1;
                }
                false => _ = self.home.pop_front(),
            }
        }
        let each = lists.len() / (2 * PLACES);
        by_expert::fill(&mut lists[place * each..][..by_expert::words(room)], columns.iter().map(|(at, own)| (*at, &self.pairs[own.clone()])), laid);
        self.places[place] = self.helps;
        self.times.helpings += 1;
        self.unsent = true;
        Some(place as u8)
    }
}
