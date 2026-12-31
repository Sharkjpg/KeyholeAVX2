//! Conversations parked in RAM (KEYHOLE_PARK=N, N of them; off by default): a client that interleaves
//! conversations (Claude Code's main agent and its side requests, two sessions in turn) no longer has each
//! switch read the whole prompt again. In a real session on the 35B two conversations that differed at
//! token 11, before the checkpoint at the system text's end, were read from zero 14 times: 433 s of its
//! 585 s of prompt reading (results/long-context.md).
//!
//! Before a request's read (`switch`): where the prompt would go on from a parked conversation LEAST tokens
//! further than from the context, the context is parked and that one taken back (qwen4/park.rs: the same bytes
//! into the same places, so exact); else, where the prompt would throw away LEAST tokens of the context
//! or more, the context is parked as it goes back, the oldest parked one leaving where all N are taken and the
//! context fits (`room`): one that does not fit is not parked, and those that are stay.
//! Further is by where each can go on from (`Parked::goes_on_from`: its end, or a checkpoint), not by the tokens
//! it shares with the prompt. A conversation parked for a prompt that kept a part of it has no checkpoint in that
//! part: of two side requests of VS Code's that shared 4,139 tokens with the next one, the one parked so was
//! taken back for being the first, and the 6,299 tokens were read whole where the other went on from 4,109.
//! What the context shares with the prompt stays where it is either way. The model's own turns of a
//! parked conversation render its requests as they do the context's (`own`).
//!
//! A conversation with pictures parks as any other, with each picture's place and hash (`Slot::pictured`), so that a
//! prompt that has another picture at the same place, whose tokens are the same, leaves it there (`until`). Not parked:
//! any where the engine refuses (`Model::park_refused`: the never-waiting mode); nothing is with --shed, whose edge is of
//! the conversation the context holds. With KEYHOLE_KVRAM a context past the positions its VRAM cache holds parks
//! the cache's slots and the pools' blocks too (qwen4/park.rs). Each parked conversation takes its keys and values in the process's pageable RAM (of Qwen4-35B-A3B, fitted on the
//! parks of a served session with the head, results/long-context.md: some 50 KB a position with 32-bit keys and 30 with
//! KEYHOLE_KV16, beside some 0.4 GB; of NemoChonk-Nano 20.5 KB a position, beside 32 MB for each place it can go back to); all of them together at most KEYHOLE_PARK_GB
//! (8), and a park leaves MARGIN of RAM free, the oldest parked leaving first where it would not (`room`);
//! where even that is not enough the context is not parked, which the log says.

use super::pictures::until;
use super::repeats::Turn;
use super::*;
use crate::model::Parked;

/// A conversation parked: its tokens, turns and pictures as the context held them, and the engine's copy of it.
pub(super) struct Slot {
    pub(super) held: Vec<u32>,
    pub(super) turns: Vec<Turn>,
    pictured: Vec<(usize, u64)>, // its pictures: each one's first place and hash (`Server::pictured`)
    parked: Parked,
    used: Instant,
    pub(super) live: Option<super::saved::Live>, // the chat it is on the drive too, with what the drive has of it
}

impl Slot {
    /// Where a read of `prompt` goes on from it: its end, or its latest checkpoint at or before the place where the two part.
    pub(super) fn begins(&self, prompt: &[u32], marks: &[(usize, u64)]) -> usize {
        self.parked.goes_on_from(holds(&self.held, &self.pictured, prompt, marks))
    }
}

/// How many conversations stay parked at most: KEYHOLE_PARK=N; 0 (the default), none. In the tests two, for the models that park.
pub(super) fn slots() -> usize {
    if cfg!(test) {
        return 2;
    }
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("KEYHOLE_PARK").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// The most RAM all parked conversations take together: KEYHOLE_PARK_GB (GB of 1e9 bytes); 8 unless set.
pub(super) fn cap() -> u64 {
    static GB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GB.get_or_init(|| (std::env::var("KEYHOLE_PARK_GB").ok().and_then(|v| v.parse::<f64>().ok()).filter(|g| *g >= 0.0).unwrap_or(8.0) * 1e9) as u64)
}

/// The physical RAM a park must leave free beside what it takes: past it Windows pages the engine's own
/// store, and a 32 GB PC serving the 35B had 0.4 to 0.6 GB available at its lowest without parking.
pub(super) const MARGIN: u64 = if cfg!(test) { 0 } else { 1_500_000_000 };

/// The PC's physical RAM as Windows counts it, all of it and what is available now (GlobalMemoryStatusEx).
#[cfg(windows)]
fn physical() -> Option<[u64; 2]> {
    #[repr(C)]
    struct Status {
        length: u32,
        load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_file: u64,
        avail_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended: u64,
    }
    extern "system" {
        fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
    }
    let mut status: Status = unsafe { std::mem::zeroed() };
    status.length = std::mem::size_of::<Status>() as u32;
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some([status.total_phys, status.avail_phys])
}
/// The physical RAM available now, or None where it cannot be asked.
#[cfg(windows)]
pub(crate) fn available() -> Option<u64> {
    physical().map(|[_, available]| available)
}
/// The bytes of RAM that the BIOS set aside for an integrated GPU, which the system does not count as the PC's: what is installed less what
/// Windows counts. That is a little more, for the hardware keeps some 100 MB of any PC. 0 where it cannot be asked.
#[cfg(windows)]
pub(crate) fn set_aside() -> u64 {
    extern "system" {
        fn GetPhysicallyInstalledSystemMemory(kb: *mut u64) -> i32;
    }
    let mut kb = 0u64;
    let known = unsafe { GetPhysicallyInstalledSystemMemory(&mut kb) } != 0;
    physical().filter(|_| known).map_or(0, |[total, _]| (kb << 10).saturating_sub(total))
}
/// The same on Linux, by the count of amdgpu's driver; for a PC whose only GPU is the integrated one.
#[cfg(target_os = "linux")]
pub(crate) fn set_aside() -> u64 {
    let of = |device: std::fs::DirEntry| std::fs::read_to_string(device.path().join("mem_info_vram_total")).ok()?.trim().parse::<u64>().ok();
    std::fs::read_dir("/sys/bus/pci/devices").map_or(0, |all| all.flatten().filter_map(of).max().unwrap_or(0))
}
#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) fn set_aside() -> u64 {
    0
}
/// The same on Linux, /proc/meminfo's MemAvailable.
#[cfg(target_os = "linux")]
pub(crate) fn available() -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo").ok().and_then(|m| m.lines().find_map(|l| l.strip_prefix("MemAvailable:")).and_then(|v| v.split_whitespace().next()).and_then(|v| v.parse::<u64>().ok())).map(|kb| kb * 1024)
}
#[cfg(not(any(windows, target_os = "linux")))]
pub(crate) fn available() -> Option<u64> {
    None
}

/// What a park must keep to: the slots, the most RAM of all parked conversations, and the physical RAM available now, of which
/// `margin` stays free.
#[derive(Clone, Copy)]
pub(super) struct Limits {
    pub(super) slots: usize,
    pub(super) cap: u64,
    pub(super) available: Option<u64>,
    pub(super) margin: u64,
}

impl Limits {
    fn now() -> Limits {
        Limits { slots: slots(), cap: cap(), available: available(), margin: MARGIN }
    }
}

/// How many of the parked conversations, the oldest first, leave for a park (`room`).
#[derive(Debug, PartialEq)]
pub(super) struct Leaving {
    /// Before the copy is made, which needs the RAM they give back.
    pub(super) before: usize,
    /// In all: the others only once the copy is there, so that a park that finds no RAM after all loses none of them.
    pub(super) all: usize,
}

/// Which of the parked conversations (their bytes, oldest first) must leave so that a park of `need` bytes keeps to `limits`: a slot
/// for it, all of them within the cap, and the margin of RAM free (each that leaves gives its bytes back); or None where even all of
/// them leaving is not enough: the context is then not parked, and none leaves. Where the RAM available is not known, all that leave
/// do so before the copy.
pub(super) fn room(parked: &[u64], need: u64, limits: Limits) -> Option<Leaving> {
    let bytes = |of: &[u64]| of.iter().sum::<u64>();
    let copies = |gone: usize| limits.available.is_none_or(|a| a + bytes(&parked[..gone]) >= need + limits.margin);
    let stays = |gone: usize| parked.len() - gone < limits.slots && bytes(&parked[gone..]) + need <= limits.cap;
    let all = (0..=parked.len()).find(|&gone| copies(gone) && stays(gone))?;
    let before = if limits.available.is_some() { (0..=all).find(|&gone| copies(gone)).unwrap_or(all) } else { all };
    Some(Leaving { before, all })
}

/// A context is parked, or a parked one taken back, only for this many tokens of a prompt or more: a
/// shorter one reads in about a second.
pub(super) const LEAST: usize = 1024;

/// The tokens `held` and `prompt` share from their start.
pub(super) fn common(held: &[u32], prompt: &[u32]) -> usize {
    held.iter().zip(prompt).take_while(|(a, b)| a == b).count()
}

/// How many of a prompt's first tokens a conversation holds, by its tokens `held` and its pictures `pictured`, where the
/// prompt's are `marks`: at most all but the prompt's last token, which is always run.
pub(super) fn holds(held: &[u32], pictured: &[(usize, u64)], prompt: &[u32], marks: &[(usize, u64)]) -> usize {
    until(common(held, prompt).min(prompt.len() - 1), marks, pictured)
}

/// Which parked conversation to take back for a prompt, if any (`switch`), of `parked`, each one's index and where the
/// prompt would go on from with it: the furthest, where that is LEAST tokens further than with the context (`live`); of
/// equals the first.
pub(super) fn best(parked: &[(usize, usize)], live: usize) -> Option<usize> {
    let &(i, from) = parked.iter().max_by_key(|&&(i, from)| (from, std::cmp::Reverse(i)))?;
    (from >= live + LEAST).then_some(i)
}

/// Why parking is off for a whole server, or None: no slots asked for (`slots`), --shed (its edge is of
/// the conversation the context holds, and a parked one would come back with another's), or the engine's
/// own refusal (`Model::park_refused`). Said once in the log where slots were asked for.
pub(super) fn off(slots: usize, shed: bool, engine: Option<&'static str>) -> Option<String> {
    match (slots, shed, engine) {
        (0, _, _) => Some("KEYHOLE_PARK is not set".into()),
        (_, true, _) => Some("--shed is on (its edge is the context's own conversation's)".into()),
        (_, _, Some(why)) => Some(why.into()),
        _ => None,
    }
}

/// What a switch does before a read (`plan`).
#[derive(Debug, PartialEq)]
pub(super) struct Plan {
    /// Take back the parked conversation of this index.
    pub(super) back: Option<usize>,
    /// Park the context first.
    pub(super) park: bool,
    /// Why a context the prompt throws away was not parked, for the log: it is overwritten as without parking.
    pub(super) not_parked: Option<&'static str>,
}

/// The switch before a prompt's read (the module's documentation), from the context's `held` tokens, the `kept` of
/// them the prompt shares and where it would go on from with them (`live`), and each parked conversation's index and
/// where the prompt would go on from with that one (`parked`). `why`: why the context itself cannot be parked (the engine
/// is not where its tokens end), or None.
pub(super) fn plan(parked: &[(usize, usize)], held: usize, kept: usize, live: usize, why: Option<&'static str>) -> Plan {
    let away = held >= LEAST && held - kept.min(held) >= LEAST;
    Plan { back: best(parked, live), park: away && why.is_none(), not_parked: why.filter(|_| away) }
}

impl Server {
    /// Says once, at the start, why KEYHOLE_PARK is off where it was asked for.
    pub(super) fn park_said(&self) {
        if slots() > 0 {
            match off(slots(), self.shed.is_some(), self.m.park_refused()) {
                Some(why) => eprintln!("KEYHOLE_PARK={} asked for, but no conversation will be parked: {why}", slots()),
                None => eprintln!("KEYHOLE_PARK={}: up to {} conversations parked in RAM (server/park.rs)", slots(), slots()),
            }
        }
    }

    /// Before the read of `prompt` (the module's documentation): parks the context and takes back a parked
    /// conversation where that holds more of it, or parks the context where the prompt throws much of it away.
    /// Where parking is off it does nothing. Returns a line for the log, or None.
    pub(super) fn switch(&mut self, prompt: &[u32], marks: &[(usize, u64)], chat: Option<&str>) -> io::Result<Option<String>> {
        if off(slots(), self.shed.is_some(), self.m.park_refused()).is_some() {
            return Ok(None);
        }
        let kept = self.kept(prompt, marks);
        let why = (self.m.pos() != self.held.len()).then_some("the engine is not where the context's tokens end");
        let listed: Vec<(usize, usize)> = self.parked.iter().enumerate().map(|(i, s)| (i, s.begins(prompt, marks))).collect();
        let Plan { back, park, not_parked } = plan(&listed, self.held.len(), kept, self.m.goes_on_from(kept), why);
        let mut said = vec![];
        if let Some(why) = not_parked {
            said.push(format!("the context's {} tokens are not parked ({why}) and the prompt goes on from token {kept}", self.held.len()));
        }
        if back.is_none() && !park {
            return Ok((!said.is_empty()).then(|| said.join("; ")));
        }
        let t0 = Instant::now();
        let taken = back.map(|i| self.parked.remove(i));
        if park {
            self.parked.sort_by_key(|p| p.used); // oldest first
            let need = self.m.park_need(kept);
            let sizes: Vec<u64> = self.parked.iter().map(|p| p.parked.bytes).collect();
            let limits = Limits::now();
            // Whether the context is parked at all first: one that does not fit makes no other conversation leave.
            match room(&sizes, need.bytes, limits) {
                None => said.push(format!(
                    "the context's {} tokens are not parked: {:.2} GB would pass KEYHOLE_PARK_GB {:.1} or leave less than {:.1} GB of RAM free ({} GB available)",
                    self.held.len(),
                    need.bytes as f64 / 1e9,
                    limits.cap as f64 / 1e9,
                    limits.margin as f64 / 1e9,
                    limits.available.map_or("?".into(), |a| format!("{:.2}", a as f64 / 1e9))
                )),
                Some(Leaving { before, all }) => {
                    for old in self.parked.drain(..before) {
                        said.push(format!("the one parked with {} tokens leaves for RAM", old.held.len()));
                    }
                    match self.m.park(kept, need) {
                        Some(parked) => {
                            for old in self.parked.drain(..all - before) {
                                said.push(format!("the one parked with {} tokens leaves", old.held.len()));
                            }
                            said.push(format!("the context's {} tokens parked ({:.2} GB)", self.held.len(), parked.bytes as f64 / 1e9));
                            let live = self.set_aside(chat);
                            self.parked.push(Slot { held: self.held.clone(), turns: self.turns.clone(), pictured: self.pictured.clone(), parked, used: Instant::now(), live });
                        }
                        None => said.push(format!("the context's {} tokens are not parked: no RAM for {:.2} GB", self.held.len(), need.bytes as f64 / 1e9)),
                    }
                }
            }
        }
        if let Some(slot) = taken {
            let n = holds(&slot.held, &slot.pictured, prompt, marks);
            let len = slot.held.len();
            // `unpark` refuses before it changes anything; the context then goes on as it is.
            match self.m.unpark(slot.parked, &slot.held) {
                Ok(()) => {
                    said.push(format!("a parked conversation of {len} tokens taken back, which holds {n} of the prompt where the context held {kept}"));
                    (self.held, self.turns, self.pictured) = (slot.held, slot.turns, slot.pictured);
                    self.live = slot.live;
                }
                Err(e) => said.push(format!("a parked conversation of {len} tokens let go, not taken back: {e}")),
            }
        }
        Ok(Some(format!("{} in {:.3} s", said.join("; "), t0.elapsed().as_secs_f64())))
    }

    /// The most tokens of `prompt` any conversation the server holds shares with it, the context's, a parked one's or a
    /// chat's kept on the drive: where programs that send one long head with many endings part (`Stay::Branch`).
    pub(super) fn shared(&self, prompt: &[u32], marks: &[(usize, u64)]) -> usize {
        let kept = self.shelf.as_ref().map_or(0, |shelf| shelf.shared(prompt, marks));
        self.parked.iter().map(|s| holds(&s.held, &s.pictured, prompt, marks)).fold(self.kept(prompt, marks).max(kept), usize::max)
    }

    /// The model's own turn for message `m` after `before`: the context's, a parked conversation's or a chat's kept on the
    /// drive (`repeats::own`), so that a request of any of them renders as the context would have it.
    pub(super) fn own_turn(&self, before: &[u32], m: &conversation::Message) -> Option<Vec<u32>> {
        let own = |turns: &[Turn], held: &[u32]| super::repeats::own_of(self.format.parts(), turns, held, before, m);
        let parked = || self.parked.iter().find_map(|s| own(&s.turns, &s.held));
        own(&self.turns, &self.held).or_else(parked).or_else(|| self.shelf.as_ref()?.own(before, m))
    }
}

#[cfg(test)]
mod tests {
    use super::super::scripted::{self, Script, Scripted};
    use super::super::{Format, Server};
    use super::{best, common, holds, off, plan, room, Leaving, Limits, Plan, LEAST};
    use std::sync::{atomic::Ordering::Relaxed, Arc};

    /// A server of the scripted model whose every slot (`slots`, two in the tests) holds a parked conversation of `bytes`, and whose
    /// context holds a third; the prompt that comes next shares nothing with any of them.
    fn full(bytes: u64) -> (Server, Arc<Script>, Vec<u32>) {
        let (script, g) = (Arc::new(Script::default()), scripted::head_of(Format::Qwen));
        let mut server = Server::new(Box::new(Scripted::new(&g, 100_000, script.clone())), &g, Format::Qwen, "scripted".into());
        script.parks.store(bytes, Relaxed);
        for n in 0..3u32 {
            server.switch(&talk(n), &[], None).unwrap();
            server.m.rewind(0);
            server.m.batch(&talk(n)).unwrap();
            server.held = talk(n);
        }
        assert_eq!(first(&server), [0, 1], "both slots taken");
        (server, script, talk(3))
    }

    /// A conversation of its own from its first token on, of LEAST tokens and `n`.
    fn talk(n: u32) -> Vec<u32> {
        vec![n; LEAST + n as usize]
    }

    /// Which conversations (`talk`) are parked, in their order.
    fn first(server: &Server) -> Vec<u32> {
        server.parked.iter().map(|p| p.held[0]).collect()
    }

    /// With every slot taken the oldest conversation left before the engine asked whether the context fits at all: one that did not
    /// was not parked, and the oldest was lost for nothing.
    #[test]
    fn a_context_too_large_to_park_leaves_the_parked_as_they_are() {
        let (mut server, script, prompt) = full(1000);
        script.parks.store(1 << 40, Relaxed);
        let said = server.switch(&prompt, &[], None).unwrap().unwrap();
        assert!(said.contains("are not parked") && !said.contains("leaves"), "{said}");
        assert_eq!(first(&server), [0, 1]);
        // One that fits takes the oldest's slot.
        script.parks.store(1000, Relaxed);
        let said = server.switch(&prompt, &[], None).unwrap().unwrap();
        assert!(said.contains("tokens parked"), "{said}");
        assert_eq!(first(&server), [1, 2]);
    }

    /// A park that finds no RAM after all, though there seemed enough: whoever would have left only for the slot stays.
    #[test]
    fn a_park_that_finds_no_ram_leaves_the_parked_as_they_are() {
        let (mut server, script, prompt) = full(1000);
        script.no_ram.store(true, Relaxed);
        let said = server.switch(&prompt, &[], None).unwrap().unwrap();
        assert!(said.contains("no RAM"), "{said}");
        assert_eq!(first(&server), [0, 1]);
    }

    #[test]
    fn a_park_never_passes_the_cap_or_the_free_ram() {
        let gb = 1_000_000_000u64;
        let to = |slots: usize, available: Option<u64>| Limits { slots, cap: 8 * gb, available, margin: gb };
        let leaving = |before: usize, all: usize| Some(Leaving { before, all });
        // Room enough: nothing leaves.
        assert_eq!(room(&[2 * gb], gb, to(2, Some(10 * gb))), leaving(0, 0));
        // Past the cap: the oldest leaves first, as many as it takes, and once the copy is there where the RAM has room for both.
        assert_eq!(room(&[3 * gb, 3 * gb], 3 * gb, to(3, Some(20 * gb))), leaving(0, 1));
        // The slots taken: the same.
        assert_eq!(room(&[gb, gb], gb, to(2, Some(20 * gb))), leaving(0, 1));
        // Short of free RAM: leaving gives its bytes back (0.6 GB free, as the served session had), which the copy needs.
        assert_eq!(room(&[2 * gb, 2 * gb], 2 * gb, to(3, Some(600_000_000))), leaving(2, 2));
        // One leaves for the RAM and another for its slot.
        assert_eq!(room(&[2 * gb, gb, gb], gb, to(2, Some(gb))), leaving(1, 2));
        // Never enough, even with all gone: not parked, whatever the slots.
        assert_eq!(room(&[], 2 * gb, to(2, Some(600_000_000))), None);
        assert_eq!(room(&[gb], 9 * gb, to(2, None)), None);
        assert_eq!(room(&[gb, gb], 9 * gb, to(2, Some(20 * gb))), None);
        // A cap of 0 parks nothing; free RAM unknown: the cap and the slots alone, and all that leave do so first.
        assert_eq!(room(&[], 1, Limits { cap: 0, ..to(2, None) }), None);
        assert_eq!(room(&[], gb, to(2, None)), leaving(0, 0));
        assert_eq!(room(&[gb, gb], gb, to(2, None)), leaving(1, 1));
    }

    #[test]
    fn parking_is_off_where_it_cannot_be_exact() {
        assert_eq!(off(1, false, None), None);
        assert!(off(0, false, None).is_some());
        assert!(off(2, true, None).unwrap().contains("--shed"));
        assert!(off(1, false, Some("the never-waiting mode")).unwrap().contains("never-waiting"));
    }

    /// Two pictures of one size are the same tokens: a conversation holds a prompt up to a picture that it has not, or
    /// another of, at that place.
    #[test]
    fn a_conversation_with_pictures_holds_a_prompt_up_to_another_picture() {
        let (text, pad) = (|n: usize| (0..n as u32).collect::<Vec<u32>>(), vec![7_777u32; 300]);
        let with = |tail: u32| -> Vec<u32> { [text(2000), pad.clone(), vec![tail; 50]].concat() };
        let (held, a, b) = (with(1), (2000, 0xaaaa), (2000, 0xbbbb));
        assert_eq!(holds(&held, &[a], &with(1), &[a]), 2349, "the same conversation: all but the last token, which is run");
        assert_eq!(holds(&held, &[a], &with(2), &[a]), 2300, "another end behind the same picture");
        assert_eq!(holds(&held, &[a], &with(1), &[b]), 2000, "another picture");
        assert_eq!(holds(&held, &[], &with(1), &[a]), 2000, "a picture the conversation has not");
        assert_eq!(holds(&held, &[a], &text(2500), &[]), 2000, "a text without one");
    }

    #[test]
    fn a_context_the_engine_is_not_at_the_end_of_is_not_parked() {
        // The prompt throws the context's 5,000 tokens away: parked where they can be,
        assert_eq!(plan(&[], 5000, 0, 0, None), Plan { back: None, park: true, not_parked: None });
        // and not where the engine is elsewhere, which is said: the context is overwritten as without parking.
        let p = plan(&[], 5000, 0, 0, Some("the engine is not where the context's tokens end"));
        assert_eq!(p, Plan { back: None, park: false, not_parked: Some("the engine is not where the context's tokens end") });
        // A short context, or one the prompt keeps, is neither parked nor said.
        assert_eq!(plan(&[], LEAST - 1, 0, 0, Some("x")), Plan { back: None, park: false, not_parked: None });
        assert_eq!(plan(&[], 5000, 4999, 4096, None), Plan { back: None, park: false, not_parked: None });
        // A parked one is taken back with the context parked; not where it goes no further than the context.
        assert_eq!(plan(&[(0, 5000)], 3000, 0, 0, None), Plan { back: Some(0), park: true, not_parked: None });
        assert_eq!(plan(&[(0, 100)], 3000, 0, 0, None).back, None);
    }

    #[test]
    fn a_parked_conversation_is_taken_back_where_the_prompt_goes_on_further_from_it() {
        let a: Vec<u32> = (0..5000).collect();
        let mut b = a.clone();
        b[11] = 99_999; // another conversation from token 11, as Claude Code's side requests are
        let prompt_a: Vec<u32> = a.iter().copied().chain([7, 7, 7]).collect();
        assert_eq!((common(&a, &prompt_a), common(&b, &prompt_a)), (5000, 11));
        // The parked a goes on from its end, the context, which shares 11 tokens, from none: not for fewer than LEAST more.
        assert_eq!((best(&[(0, 5000)], 0), best(&[(0, 5000)], 5000 - LEAST), best(&[(0, 5000)], 5000 - LEAST + 1)), (Some(0), Some(0), None));
        // Of two, the one it goes on from further; of equals, the first; of none, none.
        assert_eq!((best(&[(0, 2000), (1, 5000)], 0), best(&[(0, 5000), (1, 5000)], 0), best(&[], 0)), (Some(1), Some(0), None));
        // Two side requests that share 4,139 tokens each with the prompt, the first without its checkpoints there.
        assert_eq!(best(&[(0, 0), (1, 4109)], 0), Some(1));
        // One that shares a long head whose only checkpoint is at 13, where the context goes on from too; and with a
        // checkpoint where the two part (`Stay::Branch`).
        assert_eq!((best(&[(0, 13)], 13), best(&[(0, 1579)], 13)), (None, Some(0)));
    }
}
