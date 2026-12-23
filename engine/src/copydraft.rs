//! Greedy writing with drafts copied from the context, for the exact CPU paths of GLM-4.7-Flash (`glm4lite`) and
//! NemoChonk-Nano (`nemochonk`): the context's tokens after the latest earlier place where its last few tokens also
//! end are proposed, the model runs the written token and the drafts as one batch, and a draft is kept while it is the
//! token the model picks there. A batch gives each of its positions the bits of a single step on both paths, so the
//! text, and every logit it was picked from, are the bits of writing one token at a time (`tests` below; the paths'
//! own tests hold their batches to it): drafts change how many passes a text takes, never the text.
//!
//! The pick is the largest logit, a tie to the lower token. The match: the longest of `RUNS` of the context's last
//! tokens that also ends at an earlier place, the latest such place; the drafts are the tokens that followed it, at
//! most `most` of them. This is qwen4/lookup.rs's copying without its guard of how often copies were the text; the
//! guard decides how far a pass copies on the GPU, where a position has a cost to weigh, which these paths do not
//! measure yet.

/// The runs of the context's last tokens looked up, longest first.
pub const RUNS: [usize; 4] = [16, 8, 4, 2];

/// A model the drafts can be checked on: a batch of positions run, and the state before a pass taken back.
pub trait Drafted {
    /// What the model keeps now, to go back to.
    type Mark;
    fn mark(&self) -> Self::Mark;
    /// Back to `mark` with `kept` of the pass's tokens kept: the state after those tokens and no others.
    fn keep(&mut self, mark: Self::Mark, kept: &[u32]);
    fn run(&mut self, tokens: &[u32]) -> Vec<Vec<f32>>;
    /// Drafts of the model's own after `context` (its last token the one about to run), where it has a drafting head
    /// in use; None: drafts are copied from the context.
    fn propose(&mut self, _context: &[u32], _most: usize) -> Option<Vec<u32>> {
        None
    }
}

/// The drafts for a context: the tokens after the latest earlier place where the longest run of its last tokens ends.
pub fn copy(context: &[u32], most: usize) -> Vec<u32> {
    let n = context.len();
    for &run in RUNS.iter() {
        if run >= n {
            continue;
        }
        let tail = &context[n - run..];
        // The latest earlier end of the same run: an end at e means context[e - run..e] == tail, e < n.
        if let Some(e) = (run..n).rev().find(|&e| &context[e - run..e] == tail) {
            return context[e..n.min(e + most)].to_vec();
        }
    }
    vec![]
}

/// The largest logit's token, a tie to the lower token.
pub fn pick(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// What a run of writing did.
#[derive(Default, Debug)]
pub struct Written {
    /// The tokens written, and the logits each was picked from.
    pub tokens: Vec<u32>,
    pub logits: Vec<Vec<f32>>,
    /// Passes the model made after the prompt's, drafts proposed and drafts kept.
    pub passes: usize,
    pub drafted: usize,
    pub kept: usize,
}

/// Writes `count` tokens after `prompt` greedily, copying up to `most` drafts a pass (0: one token a pass).
pub fn write<M: Drafted>(m: &mut M, prompt: &[u32], count: usize, most: usize) -> Written {
    write_each(m, prompt, count, most, true, &mut |_| true).0
}

/// `write`, each token given to `on` as it is written, in order; writing stops after a token `on` gives false for (a
/// stop token, a client gone). `logits`: whether to keep every token's logits. Also gives how many of the written tokens
/// the model has run, its state then the prompt's and theirs: the last token written is run only when drafts after it
/// were (and stays, the state being cut back to the kept tokens).
pub fn write_each<M: Drafted>(m: &mut M, prompt: &[u32], count: usize, most: usize, logits: bool, on: &mut dyn FnMut(u32) -> bool) -> (Written, usize) {
    assert!(!prompt.is_empty());
    let mut w = Written::default();
    if count == 0 {
        return (w, 0);
    }
    let first = m.run(prompt).pop().unwrap();
    let mut context = prompt.to_vec();
    let mut next = pick(&first);
    w.tokens.push(next);
    if logits {
        w.logits.push(first);
    }
    if !on(next) {
        return (w, 0);
    }
    while w.tokens.len() < count {
        context.push(next);
        let room = most.min(count - w.tokens.len());
        let drafts = if most > 0 { m.propose(&context, room).unwrap_or_else(|| copy(&context, room)) } else { vec![] };
        let mark = m.mark();
        let mut pass = vec![next];
        pass.extend(&drafts);
        let rows = m.run(&pass);
        w.passes += 1;
        w.drafted += drafts.len();
        // Keep each draft while it is the token the model picks after the one before it.
        let (mut kept, mut stop) = (0, false);
        while kept < drafts.len() && pick(&rows[kept]) == drafts[kept] && w.tokens.len() < count {
            w.tokens.push(drafts[kept]);
            if logits {
                w.logits.push(rows[kept].clone());
            }
            context.push(drafts[kept]);
            kept += 1;
            if !on(drafts[kept - 1]) {
                stop = true;
                break;
            }
        }
        w.kept += kept;
        if kept < drafts.len() {
            m.keep(mark, &pass[..kept + 1]);
        }
        if stop || w.tokens.len() >= count {
            let ran = w.tokens.len();
            return (w, ran);
        }
        next = pick(&rows[kept]);
        w.tokens.push(next);
        if logits {
            w.logits.push(rows[kept].clone());
        }
        if !on(next) {
            break;
        }
    }
    let ran = w.tokens.len() - 1;
    (w, ran)
}

impl Drafted for crate::glm4lite::Glm {
    type Mark = usize;
    fn mark(&self) -> usize {
        self.cache.len
    }
    fn keep(&mut self, mark: usize, kept: &[u32]) {
        // MLA keeps nothing but the keys of the positions: dropping the refused ones is the state without them.
        self.back(mark + kept.len());
    }
    fn run(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
        crate::glm4lite::Glm::run(self, tokens)
    }
    fn propose(&mut self, context: &[u32], most: usize) -> Option<Vec<u32>> {
        self.mtp_on.then(|| self.mtp_drafts(*context.last().unwrap(), most))
    }
}

impl Drafted for crate::nemochonk::Nemo {
    type Mark = crate::nemochonk::State;
    fn mark(&self) -> crate::nemochonk::State {
        self.snapshot()
    }
    fn keep(&mut self, mark: crate::nemochonk::State, kept: &[u32]) {
        // A recurrent state is not cut back: the state before the pass, then the kept tokens again (their bits are the
        // pass's, a batch giving a step's).
        self.restore(mark);
        crate::nemochonk::Nemo::run(self, kept);
    }
    fn run(&mut self, tokens: &[u32]) -> Vec<Vec<f32>> {
        crate::nemochonk::Nemo::run(self, tokens)
    }
    fn propose(&mut self, context: &[u32], most: usize) -> Option<Vec<u32>> {
        self.mtp_on.then(|| self.mtp_drafts(*context.last().unwrap(), most))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_copy_is_what_followed_the_latest_match() {
        let c = [1, 2, 3, 9, 1, 2, 3, 7, 5, 1, 2, 3];
        assert_eq!(copy(&c, 4), vec![7, 5, 1, 2]);
        assert_eq!(copy(&c, 1), vec![7]);
        assert_eq!(copy(&[4, 5, 6], 3), Vec::<u32>::new());
        assert_eq!(pick(&[1.0, 3.0, 3.0, 2.0]), 1);
    }

    fn same(a: &Written, b: &Written) {
        assert_eq!(a.tokens, b.tokens);
        let bits = |w: &Written| w.logits.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert!(bits(a) == bits(b), "the logits' bits");
    }

    /// A prompt that repeats itself, so that copies are drafted and some are kept.
    fn prompt() -> Vec<u32> {
        let mut p: Vec<u32> = (0..24).map(|i| (i * 37 % 500) as u32).collect();
        let again = p[4..18].to_vec();
        p.extend(again);
        p
    }

    #[test]
    fn glm_writes_the_same_text_with_drafts() {
        let path = crate::glm4lite::tests::tiny_model("drafts", &Default::default(), 21);
        let mut m = crate::glm4lite::Glm::open(&path).unwrap();
        let plain = write(&mut m, &prompt(), 24, 0);
        m.reset();
        let drafted = write(&mut m, &prompt(), 24, 6);
        same(&plain, &drafted);
        assert!(drafted.drafted > 0, "{drafted:?}");
    }

    #[test]
    fn nemochonk_writes_the_same_text_with_drafts() {
        let path = crate::nemochonk::tests::tiny_model("drafts", &Default::default(), 22);
        let mut m = crate::nemochonk::Nemo::open(&path).unwrap();
        let plain = write(&mut m, &prompt(), 24, 0);
        m.reset();
        let drafted = write(&mut m, &prompt(), 24, 6);
        same(&plain, &drafted);
        assert!(drafted.drafted > 0);
    }
}
