//! What becomes of a reply whose next token has scores that are no numbers. Sound weights and a sound text give none, so most likely an expert in memory is no longer what
//! the file has, and every reply that uses it would be as broken, or wrong without a word. So all experts in VRAM and in RAM are held against the file, those that differ are
//! named in the log and loaded anew, and the reply ends with an error, behind which the server forgets all that was computed so far (`model::Broken`). The engine goes on.
//! Of the real model 37 GB are read for it, in 28 s on the reference PC (results/exactness.md).

use super::hand::{self, DOWN, Part, UP, kind, together};
use super::moves::lay_out;
use super::plan::{Buf, Slice};
use super::shape::Moe;
use super::{Nemo, embed::Pages, ledger};
use crate::kquant_kernels::vram_bytes;
use crate::kquants::Kq;
use crate::lanes::{columns, lines};
use crate::model::Broken;
use crate::nemo_kernels::NONE;
use crate::store::{Store, open_unbuffered};
use std::io;
use std::sync::Mutex;
use std::time::Instant;

/// Experts held against the file at a time.
const AT_ONCE: usize = if cfg!(test) { 5 } else { 32 };
/// Of the experts that differ so many are named.
const NAMED: usize = 12;

/// Whether all scores are numbers.
pub(super) fn numbers(scores: &[f32]) -> bool {
    scores.chunks(256).all(|some| some.iter().fold(true, |all, v| all & v.is_finite()))
}

/// The two matrices of these experts as the file has them.
fn from_file(store: &Store, ids: &[u32]) -> io::Result<Vec<[Vec<u8>; 2]>> {
    let there: Vec<_> = ids.iter().flat_map(|&id| [UP, DOWN].map(|part| store.in_file(id, part))).collect();
    let got: Vec<Mutex<io::Result<Vec<u8>>>> = there.iter().map(|_| Mutex::new(Ok(vec![]))).collect();
    crate::cpu::run(there.len(), &|i| {
        let (path, at, bytes) = there[i];
        *got[i].lock().unwrap() = open_unbuffered(path).and_then(|file| Pages::default().read(&file, at, bytes).map(<[u8]>::to_vec));
    });
    let mut all = got.into_iter().map(|one| one.into_inner().unwrap());
    ids.iter().map(|_| Ok([all.next().expect("two an expert")?, all.next().expect("two an expert")?])).collect()
}

/// A matrix `down` of the file's as RAM has it once it is turned (`hand::Cpu::turn`).
fn turned(kq: Kq, m: &Moe, stored: &[u8]) -> Vec<u8> {
    let (piece, mut out) = (stored.len() / (m.latent / together(kq, m).expect("one that was turned")), vec![0; stored.len()]);
    for (from, to) in stored.chunks_exact(piece).zip(out.chunks_exact_mut(piece)) {
        match kq {
            Kq::Mxfp4 => _ = columns::turn(from, to),
            _ => lines::turn(from, to),
        }
    }
    out
}

/// How two copies of the same bytes differ, in words; None: they do not.
fn apart(got: &[u8], right: &[u8]) -> Option<String> {
    let first = got.iter().zip(right).position(|(a, b)| a != b)?;
    Some(format!("{} of {} bytes, the first at {first}", got.iter().zip(right).filter(|(a, b)| a != b).count(), right.len()))
}

impl Nemo {
    /// For scores that are no numbers: what in memory is not the file's is put right, the log is told of it, and this is the error that the reply ends with. The text is not to be gone on with.
    pub(super) fn mends(&mut self) -> io::Error {
        self.looks("the next token has scores that are no numbers").1
    }

    /// The error that a run ended with. One of an expert that cannot be computed is the file's own, and stands; but where memory has that expert otherwise than the file, it is as above.
    pub(super) fn mended(&mut self, e: io::Error) -> io::Error {
        if e.kind() != io::ErrorKind::InvalidData || self.unsound {
            return e;
        }
        let (damaged, broken) = self.looks(&format!("a run ended with an expert that cannot be computed ({e})"));
        self.unsound = !damaged;
        if damaged { broken } else { e }
    }

    /// Looks for what is damaged in memory behind `what`, puts it right and tells the log: whether there was any, and the error that says so.
    fn looks(&mut self, what: &str) -> (bool, io::Error) {
        let began = Instant::now();
        self.all_landed();
        (self.gave, self.due) = (None, None);
        self.chosen.forget(&mut self.store);
        let (any, log, client) = match self.held_against_the_file() {
            Err(e) => (false, format!("the experts in memory could not be held against the file: {e}"), "its experts in memory could not be checked".to_string()),
            Ok((looked, damaged)) if damaged.is_empty() => (false, format!("all {looked} experts in memory are as the file has them"), "its experts in memory are sound".into()),
            Ok((looked, damaged)) => {
                let (named, more) = (damaged[..damaged.len().min(NAMED)].join("; "), damaged.len().saturating_sub(NAMED));
                (true, format!("{} of {looked} experts in memory were not as the file has them, and are loaded anew: {named}{}", damaged.len(), if more > 0 { format!("; and {more} more") } else { String::new() }), format!("{} experts in memory were damaged and are loaded anew", damaged.len()))
            }
        };
        let blocks = self.blocks_without_numbers();
        let state = if blocks.is_empty() { "the text's state is made of numbers".to_string() } else { format!("the text's state has what is no number in blocks {blocks:?}") };
        let read = if self.sizes.sixteen.is_some() { ", long prompts read in 16 bits" } else { "" };
        eprintln!("  BROKEN behind {} positions{read}: {what}; {log}; {state}. It took {:.1} s. Please report this line (github.com/iTroy0/Keyhole/issues)", self.pos, began.elapsed().as_secs_f64());
        (any, io::Error::other(Broken(format!("{what}; {client}: send the request again"))))
    }

    /// Holds every expert that VRAM or RAM has against the file and puts right those that differ: how many there are, and of each that differed what it was.
    pub(super) fn held_against_the_file(&mut self) -> io::Result<(usize, Vec<String>)> {
        self.store.settled()?;
        let (m, stages, mut looked, mut damaged) = (self.shape.moe, self.shape.all_stages().len(), 0, vec![]);
        for s in 0..stages {
            let first = (s * m.experts) as u32;
            let [up, down] = [UP, DOWN].map(|part| kind(&self.store, first, part));
            let (one, bytes) = (ledger::expert_bytes(&self.shape, s) as usize, [up, down].map(|kq| vram_bytes(kq, m.ff, m.latent)).iter().sum::<usize>());
            let here: Vec<u32> = (first..first + m.experts as u32).filter(|&id| self.slot[id as usize] != NONE || self.store.holds(id)).collect();
            looked += here.len();
            for ids in here.chunks(AT_ONCE) {
                let right = from_file(&self.store, ids)?;
                let mut say = |id: u32, whose: &str, what: Vec<String>| damaged.push(format!("stage {s}'s expert {} in {whose}, {}", id - first, what.join(", ")));
                // VRAM's, as the card has them.
                let there: Vec<usize> = (0..ids.len()).filter(|&i| self.slot[ids[i] as usize] != NONE).collect();
                let places: Vec<Slice> = there.iter().map(|&i| Slice { buf: Buf::Experts(s as u8), at: self.room.at(s, self.slot[ids[i] as usize]), bytes: one as u64 }).collect();
                let (mut got, mut want) = (vec![], vec![0; there.len() * one]);
                if !there.is_empty() {
                    self.exec.read(&places, &mut got);
                    let experts: Vec<_> = there.iter().map(|&i| [(Part::Stored(&right[i][0]), up), (Part::Stored(&right[i][1]), down)]).collect();
                    lay_out(&experts, &m, want.chunks_exact_mut(one).collect(), crate::cpu::run);
                }
                for (k, &i) in there.iter().enumerate() {
                    let (got, want) = (&got[k * one..][..one], &want[k * one..][..one]);
                    if let Some(how) = apart(&got[..bytes], &want[..bytes]) {
                        self.exec.write(&places[k..k + 1], want);
                        say(ids[i], "VRAM", vec![how]);
                    }
                }
                // RAM's, either matrix as it stands there.
                let held: Vec<usize> = (0..ids.len()).filter(|&i| self.store.holds(ids[i])).collect();
                for i in held {
                    let (id, [right_up, right_down]) = (ids[i], &right[i]);
                    let of_up = apart(self.store.matrix(id, UP), right_up).map(|how| format!("its first matrix {how}"));
                    let of_down = if self.store.formed(id) { apart(hand::turned(&self.store, &m, id), &turned(down, &m, right_down)).map(|how| format!("its second, by columns, {how}")) } else { apart(self.store.matrix(id, DOWN), right_down).map(|how| format!("its second {how}")) };
                    let what: Vec<String> = of_up.into_iter().chain(of_down).collect();
                    if !what.is_empty() {
                        self.store.put_right(id, [(UP, right_up), (DOWN, right_down)]);
                        say(id, "RAM", what);
                    }
                }
            }
        }
        self.exec.settle();
        Ok((looked, damaged))
    }

    /// The blocks whose state, in the copy that the text goes on from, has what is no number.
    fn blocks_without_numbers(&mut self) -> Vec<u8> {
        let (mut blocks, mut bytes) = (vec![], vec![]);
        for slice in self.carried(self.copy) {
            let (Buf::State(b) | Buf::Window(b)) = slice.buf else { continue };
            self.exec.read(&[slice], &mut bytes);
            if !bytes.chunks_exact(4).all(|v| f32::from_le_bytes(v.try_into().expect("four bytes")).is_finite()) && blocks.last() != Some(&b) {
                blocks.push(b);
            }
        }
        blocks
    }
}
