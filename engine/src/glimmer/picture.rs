//! Pictures in the text: at a picture's places the rows that its encoder made of it (`crate::glimmer_vision`) stand where the embeddings of the
//! places' tokens would, and are normed as those are. Nothing else of the model knows of them: every place has a position of its own and sees those
//! before it, as in a text. So the bits are the same however the runs cut a picture, and going back into one needs its rows again and no more. The
//! draft model takes what the main one makes of those places as it takes that of any others.

use super::Glimmer;
use crate::model::Picture;
use std::io;
use std::ops::Range;

/// The token of a picture's places.
pub(super) const PATCH: &str = "<|patch|>";

impl Glimmer {
    /// The pictures of the text, in order and apart, for the runs from here on, until the next call. A place already run keeps what it was run with,
    /// and a picture all of whose places are run may come without its rows.
    pub fn see(&mut self, pictures: Vec<Picture>) {
        let apart = pictures.windows(2).all(|w| w[0].at + w[0].nx * w[0].ny <= w[1].at);
        let whole = |p: &Picture| {
            let places = p.nx * p.ny;
            p.rows.len() == places * self.shape.width || p.rows.is_empty() && p.at + places <= self.pos
        };
        assert!(apart && pictures.iter().all(whole), "pictures out of order, or rows of another size than their grids");
        self.pictures = pictures;
    }

    /// The places of a picture that have a row.
    fn places(&self, p: &Picture) -> Range<usize> {
        p.at..p.at + p.rows.len() / self.shape.width
    }

    /// Refuses tokens of a prompt that stand from the text's end on where they are not what its pictures have there: a picture's token without a row
    /// above all, for the model would then describe a picture that it was never given.
    pub(super) fn shown(&self, tokens: &[u32]) -> io::Result<()> {
        for (&token, s) in tokens.iter().zip(self.pos..) {
            let before = self.pictures.partition_point(|p| p.at <= s);
            let row = before > 0 && self.places(&self.pictures[before - 1]).contains(&s);
            if row != (Some(token) == self.patch) {
                let what = if row { format!("a row of a picture stands at position {s}, and token {token} there") } else { format!("a picture's token stands at position {s}, and no picture") };
                return Err(io::Error::new(io::ErrorKind::InvalidInput, what));
            }
        }
        Ok(())
    }

    /// The pictures' rows over the embeddings `x` of a run from the text's end on, [token][width].
    pub(super) fn laid_over(&self, x: &mut [f32]) {
        let (width, run) = (self.shape.width, self.pos..self.pos + x.len() / self.shape.width);
        for p in &self.pictures {
            let places = self.places(p);
            let (from, to) = (places.start.max(run.start), places.end.min(run.end));
            if from < to {
                x[(from - run.start) * width..(to - run.start) * width].copy_from_slice(&p.rows[(from - p.at) * width..(to - p.at) * width]);
            }
        }
    }
}
