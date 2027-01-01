//! What the server and `chat` ask of this model (`Model`).

use super::Glimmer;
use crate::gpu::Gpu;
use crate::model::{Model, Need, Parked, Picture, Piece, Plan, Saved, Stay};
use crate::sampling::Row;
use crate::tune::State;
use std::io;
use std::ops::Range;

/// The tokens of a prompt that a call takes, cut into runs within it; where long runs are read (`Sizes::long`) one of these.
const CALL: usize = 512;

impl Model for Glimmer {
    fn ctx(&self) -> usize {
        Glimmer::ctx(self)
    }

    fn vocab(&self) -> usize {
        self.shape().vocab
    }

    fn pos(&self) -> usize {
        Glimmer::pos(self)
    }

    fn tune(&self) -> State {
        State::None
    }

    fn batch(&mut self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        self.told();
        self.shown(tokens)?;
        self.read(tokens, tokens.len())
    }

    fn batch_on(&mut self, tokens: &[u32]) -> io::Result<()> {
        self.told();
        self.shown(tokens)?;
        self.read_on(tokens, tokens.len())
    }

    fn write(&mut self, token: u32, pick: &mut dyn FnMut(Row, Option<u32>) -> (u32, bool)) -> io::Result<()> {
        let wrote = Glimmer::write(self, token, super::Guesses::Best, &mut |row| pick(row, None))?;
        self.wrote.push(wrote);
        Ok(())
    }

    fn rounds(&self) -> bool {
        Glimmer::rounds(self) || self.writes_short()
    }

    fn has_head(&self) -> bool {
        self.guesses().is_some()
    }

    fn looking(&mut self, reach: Option<f64>) {
        self.reach = reach;
    }

    fn weighing(&mut self, most: Option<usize>) {
        self.weighs = most;
    }

    fn rewind(&mut self, pos: usize) -> usize {
        Glimmer::rewind(self, pos)
    }

    fn goes_on_from(&self, shared: usize) -> usize {
        self.reaches(shared.min(Glimmer::pos(self)))
    }

    /// One call at a time, and none so long that it would go in a pair.
    fn call_pieces(&self) -> (usize, usize, usize) {
        let call = if self.reads() < CALL / 2 { CALL } else { self.reads() };
        (1, call, call + 1)
    }

    /// A context goes back to any position that its windows still hold: nothing is kept for it.
    fn pin(&mut self, _: Stay) {}

    fn pictures(&self) -> Option<(usize, u32)> {
        self.patch.map(|token| (self.shape().width, token))
    }

    fn see(&mut self, pictures: Vec<Picture>) {
        Glimmer::see(self, pictures)
    }

    fn park_refused(&self) -> Option<&'static str> {
        None
    }

    fn park_need(&self, _shared: usize) -> Need {
        Need::of(Glimmer::park_bytes(self))
    }

    fn park(&mut self, _shared: usize, _need: Need) -> Option<Parked> {
        Glimmer::park(self)
    }

    fn unpark(&mut self, parked: Parked, tokens: &[u32]) -> io::Result<()> {
        Glimmer::unpark(self, parked.context(), tokens.len())
    }

    fn plan(&self) -> Result<Plan, &'static str> {
        Ok(self.layout())
    }

    fn went_back(&mut self) -> Option<usize> {
        self.back.take()
    }

    fn end(&self) -> Saved {
        Glimmer::end(self)
    }

    fn pictures_held(&self) -> Vec<[usize; 3]> {
        self.pictures.iter().filter(|p| p.at < Glimmer::pos(self)).map(|p| [p.at, p.nx, p.ny]).collect()
    }

    fn rows_whole(&self) -> io::Result<()> {
        Ok(())
    }

    fn rows_out(&mut self, plan: &Plan, blocks: Range<usize>, put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<()> {
        Glimmer::rows_out(self, plan, blocks, put)
    }

    fn state_out(&mut self, serial: Option<u64>, put: &mut dyn FnMut(u64, &[u8]) -> io::Result<()>) -> io::Result<bool> {
        Glimmer::state_out(self, serial, put)
    }

    fn take_saved(&mut self, plan: &Plan, states: &[Saved], _: &[[usize; 3]], tokens: &[u32], fill: &mut dyn FnMut(Piece, &mut [u8]) -> io::Result<()>) -> io::Result<()> {
        Glimmer::take_saved(self, plan, states, tokens, fill)
    }

    fn gpu(&self) -> Option<&Gpu> {
        self.exec.gpu()
    }
}

impl Glimmer {
    /// Before a prompt, with KEYHOLE_TURNS, what became of the guesses since the one before: the app reads the line.
    fn told(&mut self) {
        let wrote = std::mem::take(&mut self.wrote);
        if wrote.is_empty() || std::env::var_os("KEYHOLE_TURNS").is_none() {
            return;
        }
        let sum = |of: fn(&super::Wrote) -> usize| wrote.iter().map(of).sum::<usize>();
        let (ran, right) = (sum(|w| w.ran), sum(|w| w.right));
        eprintln!("  the {} tokens written before this prompt: {} passes, {ran} drafts made, {right} kept", wrote.len() + right, wrote.len());
    }
}
