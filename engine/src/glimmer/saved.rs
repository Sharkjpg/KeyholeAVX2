//! A conversation as the files of a chat kept on the drive, and back (server/saved.rs keeps them). In one file, by chunks of positions, the keys and values of
//! the blocks without a window, so that of a text that has grown the new ones alone are written; in another what its end needs of the others: the last
//! positions that they and the draft model see.
//!
//! What the bytes are is decided by the model files alone, which the server remembers beside them, and by `layout`: not by the context's length, nor by
//! how the text was cut into runs, nor by what lies in RAM. A text taken back goes on from its end; it goes back only as far as its windows then hold.

use super::Glimmer;
use super::park::{Cache, PLACE, TILE};
use super::plan::{PIECE, Slice};
use crate::model::{CHUNK, Piece, Plan, Saved, serial};
use std::io;
use std::ops::Range;

impl Glimmer {
    pub(super) fn layout(&self) -> Plan {
        let (all, _, rings) = self.caches(0, 0);
        let heads: usize = all.iter().map(|c| 2 * c.heads).sum();
        Plan { units: vec![4 * PLACE as u64; heads], state: rings.iter().flat_map(|(c, _)| vec![(self.end_tiles() * TILE * PLACE) as u64; 2 * c.heads]).collect() }
    }

    /// The tiles of a ring that a text's end needs: all that it sees, wherever in a tile it ends.
    fn end_tiles(&self) -> usize {
        let window = self.drafter.as_ref().map_or(0, |d| d.head.sight(&self.sizes).window.unwrap()).max(self.shape.window);
        window.div_ceil(TILE) + 1
    }

    /// The places of a ring that hold a text's end at `pos`, in the order of the positions: in two parts where they go over the ring's end.
    fn end_places(&self, cache: &Cache, pos: usize) -> Vec<Range<usize>> {
        let count = self.end_tiles() * TILE;
        let first = pos.next_multiple_of(TILE).saturating_sub(count) % cache.room;
        let before = count.min(cache.room - first);
        [first..first + before, 0..count - before].into_iter().filter(|r| !r.is_empty()).collect()
    }

    /// The text's end, under a number of its own.
    pub(super) fn end(&self) -> Saved {
        Saved { serial: serial(), pos: self.pos, before: [None; 2], stay: None }
    }

    /// The keys and values of these blocks of four positions, whole chunks but for the text's last, to `put` with their places in the file.
    pub(super) fn rows_out(&mut self, plan: &Plan, blocks: Range<usize>, put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<()> {
        assert!(4 * blocks.start % CHUNK == 0 && blocks.len() <= CHUNK / 4);
        let (all, old, _) = self.caches(self.pos, self.most);
        let from = if old.is_empty() { all } else { old };
        let places = 4 * blocks.start..(4 * blocks.end).next_multiple_of(TILE);
        for (unit, slice) in from.into_iter().flat_map(|c| c.at(places.clone())).enumerate() {
            let bytes = self.exec.read(slice);
            put(plan.at(unit, blocks.start), super::bytes(&bytes))?;
        }
        Ok(())
    }

    /// What the text's end needs of the rings to `put`. False for any other place: none is kept.
    pub(super) fn state_out(&mut self, serial: Option<u64>, put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<bool> {
        if serial.is_some() {
            return Ok(false);
        }
        self.head_run(None)?; // the draft model takes in what the last run left for it
        let (_, _, rings) = self.caches(self.pos, self.most);
        let mut bytes = Vec::with_capacity(self.layout().state_bytes() as usize);
        for (cache, _) in &rings {
            for head in 0..2 * cache.heads {
                for places in self.end_places(cache, self.pos) {
                    let slice = cache.at(places).nth(head).unwrap();
                    let some = self.exec.read(slice);
                    bytes.extend_from_slice(super::bytes(&some));
                }
            }
        }
        put(0, &bytes).map(|()| true)
    }

    /// Takes a kept text back in the place of the one that is held: `tokens` are its own, `fill` gives the bytes of its files. An error leaves none.
    pub(super) fn take_saved(&mut self, plan: &Plan, states: &[Saved], tokens: &[u32], fill: &mut dyn FnMut(Piece, &mut [u8]) -> io::Result<()>) -> io::Result<()> {
        let pos = tokens.len();
        assert!(*plan == self.layout() && pos <= self.sizes.ctx && states.last().is_some_and(|s| s.pos == pos), "a text of {pos} positions laid out for this model");
        self.rewind(0);
        let (all, old, rings) = self.caches(0, 0);
        let mut chunk = vec![0u8; plan.chunk() as usize];
        for from in (0..pos).step_by(CHUNK) {
            let first = plan.at(0, from / 4);
            fill(Piece::Rows(first), &mut chunk)?;
            let to = (from + CHUNK).min(pos.next_multiple_of(TILE));
            let slices = |caches: &[Cache], places: Range<usize>| -> Vec<Slice> { caches.iter().flat_map(|c| c.at(places.clone())).collect() };
            let mut into = if old.is_empty() { slices(&all, from..to) } else { slices(&old, from..to) };
            // The last pieces have their places on the card too.
            let held = all[0].room / PIECE;
            if !old.is_empty() && from / PIECE + held >= pos.div_ceil(PIECE) {
                into.extend(slices(&all, from % all[0].room..from % all[0].room + to - from));
            }
            for (i, slice) in into.into_iter().enumerate() {
                let at = (plan.at(i % plan.units.len(), from / 4) - first) as usize;
                self.exec.write(slice, &chunk[at..at + slice.bytes]);
            }
        }
        let mut state = vec![0u8; plan.state_bytes() as usize];
        fill(Piece::State(states.len() - 1, 0), &mut state)?;
        let mut left = &state[..];
        for (cache, _) in &rings {
            for head in 0..2 * cache.heads {
                for places in self.end_places(cache, pos) {
                    let slice = cache.at(places).nth(head).unwrap();
                    let (some, rest) = left.split_at(slice.bytes);
                    self.exec.write(slice, some);
                    left = rest;
                }
            }
        }
        self.holds(pos, pos, pos.next_multiple_of(TILE).saturating_sub(self.end_tiles() * TILE));
        Ok(())
    }
}
