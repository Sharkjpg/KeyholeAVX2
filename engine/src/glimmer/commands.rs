//! The engine's commands for this model.
//!
//! ```text
//! verify  MODEL CHECK.bin [--ways 1,8,16] [--tokens N]    a text against the lab's reference (`lab/glimmer.py check`): each block's input, each token's likelihoods; one hash a way
//! run     MODEL TOKENS.bin [--tokens N] [--batch N] [--drafts 7] [--times 2] [--hash]    reads a text and writes N tokens behind it, the likeliest each time, --times
//!         over, or with --temperature T [--seed S] drawn as the file's makers would have it; as many guesses a run as pay, or with --drafts 3,7 so many, one time for each; with --hash one hash of the logits behind every token written, which takes the processor some ms a run
//! guess   MODEL TOKENS.bin --head DRAFT.gguf              what the draft model guesses behind the text's last token
//! park    MODEL TOKENS.bin OTHER.bin [--tokens 48] [--drive]    writes behind a text, parks it (with --drive as the files of a kept chat, in memory), reads another
//!         one, takes the first back and writes again: the same bits
//! close   MODEL TOKENS.bin [--tokens 200]                how far the same reply, computed exactly, lies apart behind a text read exactly and read rounded; or with
//!         --with FILE[,FILE] [--rows KEPT.bin]   how far other files of the model lie from this one, which writes the reply: each reads the text and computes the same reply, exactly
//! kernels MODEL DIR [--lengths 1,8,16,32] [--split]        the SPIR-V of every kernel of such runs and of the draft model's into DIR, for the compilers of other cards; --split: as an RX 9000 card gets them
//! passes  MODEL TOKENS.bin [--at N] [--deep N] [--ways 1,6,8] [--times 8]    what a run of so many tokens costs behind N of the text (again and again from its beginning), kernel by kernel
//! ```
//!
//! All take --ctx N, the positions of the context, --held N, those of them that the card holds, --aside N, the blocks whose matrices lie in RAM, --room GB, the VRAM that the load may take, --rounded, long prompts read faster and not exactly, --head DRAFT.gguf, the draft model, and --twin, the pass on the processor.
//! `verify` and `run` take --picture ROWS.bin --at N, a picture in the text from position N on, by the rows that `engine vision --out` wrote.

use super::{Glimmer, Guesses, Opening, open};
use crate::model::Picture;
use crate::progress;
use crate::report::Stats;
use crate::sampling::Sampler;
use std::io;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

pub const COMMANDS: [&str; 7] = ["verify", "run", "passes", "guess", "park", "close", "kernels"];

fn wrong(what: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what.into())
}

struct Words<'a>(&'a [String]);

impl Words<'_> {
    fn path(&self, at: usize, what: &str) -> io::Result<&Path> {
        self.0.get(at).filter(|w| !w.starts_with("--")).map(Path::new).ok_or_else(|| wrong(format!("{} needs {what}", self.0[0])))
    }

    fn word(&self, name: &str) -> io::Result<Option<&str>> {
        match self.0.iter().position(|a| a == name) {
            None => Ok(None),
            Some(i) => self.0.get(i + 1).map(|w| Some(w.as_str())).ok_or_else(|| wrong(format!("{name} needs a value after it"))),
        }
    }

    fn list(&self, name: &str, usual: &str) -> io::Result<Vec<usize>> {
        let word = self.word(name)?.unwrap_or(usual);
        word.split(',').map(|w| w.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| wrong(format!("{name} has {w}: it takes whole numbers of 1 or more")))).collect()
    }

    fn count(&self, name: &str, usual: usize) -> io::Result<usize> {
        Ok(self.list(name, &usual.to_string())?[0])
    }

    fn model(&self, least: usize) -> io::Result<Glimmer> {
        self.written(least, None)
    }

    /// The same, its replies written in 16 bits or not (`Opening::writes`).
    fn written(&self, least: usize, writes: Option<bool>) -> io::Result<Glimmer> {
        self.opened(self.path(1, "a model")?, least, writes)
    }

    /// The same of the file at `path`, whichever the command names.
    fn opened(&self, path: &Path, least: usize, writes: Option<bool>) -> io::Result<Glimmer> {
        let g = crate::sources::read_model(path)?;
        let began = Instant::now();
        let ctx = self.count("--ctx", 8192)?.max(least);
        let model = open(path, &g, Opening { ctx, held: self.word("--held")?.map(|n| n.parse().expect("positions")), aside: self.word("--aside")?.map(|n| n.parse().expect("blocks")), room: self.word("--room")?.map(|n| (1e9 * n.parse::<f64>().expect("GB")) as u64), left: 0, rounds: self.0.iter().any(|a| a == "--rounded") || crate::mma::rounded::asked(), writes, twin: self.0.iter().any(|a| a == "--twin"), head: self.word("--head")?.map(Into::into) })?;
        println!("{}", model.loaded(began.elapsed().as_secs_f64()));
        Ok(model)
    }

    /// The picture behind --picture, if one is given, stands in the text from --at on, where `text` has its token. The file: u32 columns and rows of
    /// tokens, then a row of f32 for each.
    fn picture(&self, model: &mut Glimmer, text: &[u32]) -> io::Result<()> {
        let Some(path) = self.word("--picture")? else { return Ok(()) };
        let (file, at) = (std::fs::read(path)?, self.word("--at")?.and_then(|n| n.parse::<usize>().ok()).ok_or_else(|| wrong("--picture needs --at N, the position of its first token"))?);
        let word = |i: usize| file.get(4 * i..4 * i + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()) as usize);
        let (nx, ny, rows) = (word(0), word(1), crate::gguf::f32s(&file[file.len().min(8)..]));
        if nx * ny == 0 || rows.len() != nx * ny * model.shape().width || at + nx * ny > text.len() {
            return Err(wrong(format!("{path} is not a picture's rows for this model and text: {nx} x {ny} tokens, and {} numbers", rows.len())));
        }
        model.see(vec![Picture { at, nx, ny, rows: Rc::new(rows) }]);
        model.shown(text)
    }
}

pub fn command(args: &[String]) -> io::Result<()> {
    let words = Words(args);
    match args[0].as_str() {
        "verify" => verify(&words),
        "run" => run(&words),
        "passes" => passes(&words),
        "guess" => guess(&words),
        "park" => park(&words),
        "close" => close(&words),
        "kernels" => kernels(&words),
        other => Err(wrong(format!("{other} is no command of this model: {}", COMMANDS.join(", ")))),
    }
}

/// FNV-1a over the bits of numbers.
struct Hash(u64);

impl Hash {
    fn new() -> Hash {
        Hash(0xcbf2_9ce4_8422_2325)
    }

    fn of(&mut self, v: &[f32]) {
        for b in v.iter().flat_map(|v| v.to_bits().to_le_bytes()) {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn likeliest(logits: &[f32]) -> u32 {
    logits.iter().enumerate().fold((0, f32::NEG_INFINITY), |best, (i, &v)| if v > best.1 { (i, v) } else { best }).0 as u32
}

/// The natural log-softmax, in 64 bits.
fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let most = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&v| (v as f64 - most).exp()).sum();
    logits.iter().map(|&v| v as f64 - most - sum.ln()).collect()
}

/// How far some positions of a text lie from the reference's.
struct Far {
    blocks: Vec<[f64; 2]>, // the squares of the differences of each block's input, and of the input
    kl: Vec<f64>,
    same: usize,
    furthest: f64,
}

impl Far {
    fn new(blocks: usize) -> Far {
        Far { blocks: vec![[0.0; 2]; blocks], kl: vec![], same: 0, furthest: 0.0 }
    }

    fn input(&mut self, b: usize, got: &[f32], want: impl Iterator<Item = f32>) {
        for (got, want) in got.iter().zip(want.map(|v| v as f64)) {
            self.blocks[b][0] += (*got as f64 - want).powi(2);
            self.blocks[b][1] += want * want;
        }
    }

    fn likelihoods(&mut self, got: &[f64], want: &[f64]) {
        let top = |v: &[f64]| v.iter().enumerate().fold((0, f64::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0;
        self.kl.push(want.iter().zip(got).map(|(w, g)| w.exp() * (w - g)).sum());
        self.same += (top(got) == top(want)) as usize;
        self.furthest = want.iter().zip(got).filter(|(w, _)| **w > -12.0).fold(self.furthest, |m, (w, g)| m.max((w - g).abs()));
    }

    fn told(&self) -> String {
        let (far, count): (Vec<f64>, _) = (self.blocks.iter().map(|o| (o[0] / o[1]).sqrt()).collect(), self.kl.len());
        let most = |v: &[f64]| v.iter().fold(0f64, |m, &v| m.max(v));
        format!("  the blocks' inputs lie off the reference's by {:.1e} of their size in the first block, {:.1e} in the last, {:.1e} at most\n", far[0], far[far.len() - 1], most(&far))
            + &format!("  likelihoods: KL {:.2e} on average, {:.2e} at most; the likeliest token is the same at {} of {count}; ", self.kl.iter().sum::<f64>() / count as f64, most(&self.kl), self.same)
            + &format!("the furthest number of any that matters {:.1e} off", self.furthest)
    }
}

fn verify(words: &Words) -> io::Result<()> {
    let file = std::fs::read(words.path(2, "a check file of lab/glimmer.py")?)?;
    let word = |i: usize| u32::from_le_bytes(file[4 * i..4 * i + 4].try_into().unwrap()) as usize;
    let (blocks, count, width, vocab) = (word(0), word(1), word(2), word(3));
    let tokens: Vec<u32> = (0..count).map(|t| word(8 + t) as u32).collect();
    if file.len() != 4 * (8 + count + count * blocks * width + count * vocab) {
        return Err(wrong("the check file is not as long as it says"));
    }
    let float = |i: usize| f32::from_le_bytes(file[4 * i..4 * i + 4].try_into().unwrap());
    let (inputs, likely) = (8 + count, 8 + count + count * blocks * width);
    let count = count.min(words.count("--tokens", count)?);
    let mut model = words.model(count)?;
    if (model.shape().blocks.len(), model.shape().width, model.shape().vocab) != (blocks, width, vocab) {
        return Err(wrong("the check file is of another model"));
    }
    words.picture(&mut model, &tokens)?;
    // The places of a picture apart: no one asks for what stands behind one of them.
    let pictured: Vec<bool> = (0..count).map(|t| model.pictures.iter().any(|p| (p.at..p.at + p.nx * p.ny).contains(&t))).collect();
    let mut hashes = vec![];
    for by in words.list("--ways", "1,8,16")? {
        model.rewind(0);
        let mut far = [Far::new(blocks), Far::new(blocks)];
        let (mut hash, mut done) = (Hash::new(), 0);
        for some in tokens[..count].chunks(by.min(model.longest())) {
            let logits = model.seen(some, &mut |b, x| {
                for (t, x) in (done..).zip(x.chunks_exact(width)) {
                    far[pictured[t] as usize].input(b, x, (0..width).map(|c| float(inputs + (t * blocks + b) * width + c)));
                }
            })?;
            hash.of(&logits);
            for (t, logits) in (done..).zip(logits.chunks_exact(vocab)) {
                let want: Vec<f64> = (0..vocab).map(|c| float(likely + t * vocab + c) as f64).collect();
                far[pictured[t] as usize].likelihoods(&log_softmax(logits), &want);
            }
            done += some.len();
        }
        println!("in runs of {by}: hash {:016x}", hash.0);
        println!("{}", far[0].told());
        if !far[1].kl.is_empty() {
            println!("  at the {} places of its pictures:\n{}", far[1].kl.len(), far[1].told());
        }
        hashes.push(hash.0);
    }
    if hashes.iter().any(|h| *h != hashes[0]) {
        return Err(io::Error::other("the ways give different bits"));
    }
    println!("every way gives the same bits");
    Ok(())
}

fn guess(words: &Words) -> io::Result<()> {
    let tokens = crate::nemo::record::tokens(words.path(2, "a file of tokens")?)?;
    let mut model = words.model(tokens.len() + 16)?;
    let (last, text) = tokens.split_last().ok_or_else(|| wrong("a text of two tokens or more"))?;
    model.read(text, model.longest())?;
    let rows = model.guesses().ok_or_else(|| wrong("guess needs --head and a draft model"))?;
    let guess = model.head_run(Some((*last, rows)))?;
    println!("guessed {:?}", guess.tokens);
    println!("behind {:?}", guess.behind);
    println!("sure {:?}", guess.sure.iter().map(|s| (s * 1e3).round() / 1e3).collect::<Vec<_>>());
    Ok(())
}

fn passes(words: &Words) -> io::Result<()> {
    let text = crate::nemo::record::tokens(words.path(2, "a file of tokens")?)?;
    let (at, times, ways) = (words.count("--at", 64)?, words.count("--times", 8)?, words.list("--ways", "1,6,8")?);
    let most = *ways.iter().max().unwrap();
    let tokens: Vec<u32> = text.iter().copied().cycle().take(at + most).collect();
    let mut model = words.model(at + most)?;
    model.read(&tokens[..at], model.longest())?;
    let (from, at) = match words.word("--deep")? {
        None => (at, at),
        Some(_) => {
            let deep = words.count("--deep", at)?;
            // As behind so many positions, whose keys and values are whatever stands there: for the time alone.
            assert!(deep + most <= model.ctx(), "a context of fewer positions");
            (model.pos, model.most) = (deep, deep);
            if let Some(d) = &mut model.drafter {
                d.waiting = (deep, 0);
            }
            (at, deep)
        }
    };
    for &by in &ways {
        let some = &tokens[from..from + by];
        let mut wall = vec![];
        for _ in 0..times + 1 {
            let began = Instant::now();
            if by > model.longest() { model.read_on(some, by)? } else { model.run(some, true).map(drop)? }
            wall.push(1e3 * began.elapsed().as_secs_f64());
            model.rewind(at);
        }
        wall.remove(0);
        let mut runs = vec![];
        for _ in 0..times {
            runs.push(model.timed(some)?);
        }
        println!("a run of {by} behind {at}: {:.2} ms by the processor's clock", median(&mut wall));
        told(&runs);
    }
    if model.guesses().is_some() {
        let (last, fed) = (tokens[0], ways[0].min(at));
        model.run(&tokens[..fed], false)?;
        let mut wall = vec![];
        for _ in 0..times + 1 {
            let began = Instant::now();
            model.head_run(Some((last, 64)))?;
            wall.push(1e3 * began.elapsed().as_secs_f64());
        }
        println!("a guess: {:.2} ms by the processor's clock, nothing fed", median(&mut wall));
        let runs: Vec<_> = (0..times).map(|_| model.timed_guess(fed)).collect();
        println!("a guess with {fed} rows fed");
        told(&runs);
    }
    Ok(())
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// What each kernel of a run adds to it, by some runs' times: the time from when all before it were done, or from when it could begin, to its end.
fn told(runs: &[Vec<(String, [u64; 2])>]) {
    if runs[0].is_empty() {
        return;
    }
    {
        let mut parts: Vec<(String, usize, Vec<f64>)> = vec![];
        let (mut between, mut whole) = (vec![], vec![]);
        for run in runs {
            let (mut done, mut idle) = (run[0].1[0], 0);
            let mut sums: Vec<(String, usize, f64)> = vec![];
            for (name, [begin, end]) in run {
                idle += begin.saturating_sub(done);
                let own = end.saturating_sub(done.max(*begin)) as f64 / 1e3;
                done = done.max(*end);
                let name = name.split(',').next().unwrap().to_string();
                match sums.iter_mut().find(|s| s.0 == name) {
                    Some(s) => (s.1, s.2) = (s.1 + 1, s.2 + own),
                    None => sums.push((name, 1, own)),
                }
            }
            between.push(idle as f64 / 1e6);
            whole.push((done - run[0].1[0]) as f64 / 1e6);
            for (name, count, sum) in sums {
                match parts.iter_mut().find(|p| p.0 == name) {
                    Some(p) => p.2.push(sum),
                    None => parts.push((name, count, vec![sum])),
                }
            }
        }
        println!("  {:.2} ms by the card's; {:.2} ms of it between the kernels", median(&mut whole), median(&mut between));
        let mut lines: Vec<(f64, String)> = parts.into_iter().map(|(name, count, mut sums)| { let sum = median(&mut sums); (sum, format!("  {:>8.3} ms  {count:>3} x {:>7.1} us  {name}", sum / 1e3, sum / count as f64)) }).collect();
        lines.sort_by(|a, b| b.0.total_cmp(&a.0));
        lines.iter().for_each(|l| println!("{}", l.1));
    }
}

fn run(words: &Words) -> io::Result<()> {
    progress::begin(); // KEYHOLE_PROGRESS: what the run tells of itself while it goes on
    let mut told = progress::Text::of(words.path(1, "a model file")?)?;
    let (stats, none) = (Stats::default(), || progress::held(0, 0, &[], 0, |_| false));
    let tokens = crate::nemo::record::tokens(words.path(2, "a file of tokens")?)?;
    let (count, ways) = (words.count("--tokens", 64)?, words.word("--drafts")?.map(|_| words.list("--drafts", "")).transpose()?);
    let ways = ways.map_or(vec![Guesses::Best; words.count("--times", 1)?], |all| all.into_iter().map(Guesses::Fixed).collect());
    let hashed = words.0.iter().any(|a| a == "--hash");
    let mut model = words.model(tokens.len() + count + 16)?;
    let longest = model.reads();
    let by = words.count("--batch", longest)?;
    model.weighs = (!hashed).then_some(1); // the hash is over whole rows
    words.picture(&mut model, &tokens)?;
    // Once through, so that no kernel is made within the time taken.
    model.read(&tokens[..tokens.len().min(by)], by)?;
    for some in super::LENGTHS {
        model.write(tokens[0], Guesses::Fixed(some - 1), &mut |_| (u32::MAX, true))?;
    }
    let (temperature, seed) = (words.word("--temperature")?.map(|t| t.parse::<f64>().expect("a temperature")), words.count("--seed", 1)? as u64);
    // Past a run's rows `--batch` is how the prompt comes: in pieces of so many tokens, each read to its end as a tool's result is. A prompt in one goes in parts all
    // the same, so that it can tell how far it is.
    let (pieces, each) = if by > longest { (true, by) } else { (false, 512usize.next_multiple_of(longest)) };
    // A reply is over at its end's mark, but for a hash of so many tokens.
    let ends: Vec<u32> = crate::sources::read_model(words.path(1, "a model file")?)?.tokens.iter().enumerate().filter(|(_, t)| ["<|eot|>", "<|end_of_text|>"].contains(&t.as_str())).map(|(i, _)| i as u32).collect();
    let over = |token: u32| !hashed && ends.contains(&token);
    let mut before: Option<Vec<u32>> = None;
    for drafts in ways {
        // As a request is drawn that says nothing: with the file's own top-k and top-p.
        let mut sampler = Sampler::new(Some(temperature.unwrap_or(0.0)), Some(0.95), Some(64), seed);
        if temperature.is_some() {
            (model.weighs, model.reach) = (sampler.most(), sampler.reach());
        }
        model.rewind(0);
        let (began, mut done) = (Instant::now(), 0);
        // Each part is told before it is read, the first with nothing read yet: the clock of what is told starts there.
        while tokens.len() - done > each {
            progress::reading(done, tokens.len(), &[each], &stats, none);
            let part = &tokens[done..done + each];
            if pieces {
                model.read(part, longest)?;
            } else {
                model.read_on(part, by)?;
            }
            done += each;
        }
        progress::reading(done, tokens.len(), &[tokens.len() - done], &stats, none);
        let first = likeliest(&model.read(&tokens[done..], by)?);
        let reading = began.elapsed().as_secs_f64();
        println!("prompt, in batches of up to {by}: {} tokens in {reading:.2} s = {:.1} tok/s", tokens.len(), tokens.len() as f64 / reading);
        progress::read(tokens.len(), reading, &stats, none);
        let (mut hash, mut written, mut runs, began) = (Hash::new(), vec![first], vec![], Instant::now());
        while written.len() < count && !over(written[written.len() - 1]) {
            let token = *written.last().unwrap();
            runs.push(model.write(token, drafts, &mut |row| {
                if hashed {
                    hash.of(row.logits);
                }
                written.push(if temperature.is_some() { sampler.pick_row(row).0 } else { row.most_likely() });
                (written[written.len() - 1], written.len() < count && !over(written[written.len() - 1]))
            })?);
            if let Some(text) = &mut told {
                let newest = written.len() - 1 - runs.last().map_or(0, |r: &super::Wrote| r.right);
                progress::wrote(progress::Reply { tokens: written.len(), of: count, passes: runs.len(), seconds: began.elapsed().as_secs_f64(), written: &written, newest }, false, text, &stats, none);
            }
        }
        // The first token came with the prompt.
        let (writing, wrote) = (began.elapsed().as_secs_f64(), written.len() - 1);
        println!("written: {wrote} tokens in {writing:.2} s = {:.1} tok/s{}", wrote as f64 / writing, if drafts == Guesses::Best { String::new() } else { format!(" ({drafts:?})") });
        if let Some(text) = &mut told {
            progress::wrote(progress::Reply { tokens: count, of: count, passes: runs.len(), seconds: writing, written: &written, newest: count }, true, text, &stats, none);
        }
        if !runs.is_empty() {
            let sum = |of: fn(&super::Wrote) -> usize| runs.iter().map(of).sum::<usize>();
            let ms: Vec<f64> = (0..3).map(|i| 1e3 * runs.iter().map(|r| r.took[i]).sum::<f64>() / runs.len() as f64).collect();
            println!("  {} passes, {:.2} tokens a pass; {} drafts made, {} kept", runs.len(), wrote as f64 / runs.len() as f64, sum(|r| r.ran), sum(|r| r.right));
            println!("  ms a pass: {:.2}, of it the drafts {:.2}, the run {:.2}, the picks {:.2}", 1e3 * writing / runs.len() as f64, ms[0], ms[1], ms[2]);
        }
        if hashed {
            println!("  hash {:016x}", hash.0);
        }
        match &before {
            None => println!("{written:?}"),
            Some(text) if *text == written => println!("the same text"),
            Some(_) => return Err(io::Error::other("another text")),
        }
        before = Some(written);
    }
    Ok(())
}

/// Parks a text in RAM, reads another one in its place, takes it back: what is written behind it has to have the same bits as before.
fn park(words: &Words) -> io::Result<()> {
    let texts = [2, 3].map(|i| words.path(i, "a file of tokens").and_then(crate::nemo::record::tokens));
    let [text, other] = texts;
    let (text, other, count) = (text?, other?, words.count("--tokens", 48)?);
    let mut model = words.model(text.len().max(other.len()) + count + 16)?;
    model.read(&text[..text.len() - 1], text.len())?;
    let write = |model: &mut Glimmer| -> io::Result<u64> {
        let (mut hash, mut written, mut token) = (Hash::new(), 0, text[text.len() - 1]);
        while written < count {
            model.write(token, Guesses::Best, &mut |row| {
                hash.of(row.logits);
                (token, written) = (row.most_likely(), written + 1);
                (token, written < count)
            })?;
        }
        Ok(hash.0)
    };
    let before = write(&mut model)?;
    model.rewind(text.len() - 1);
    let (tokens, drive) = (&text[..text.len() - 1], words.0.iter().any(|a| a == "--drive"));
    let began = Instant::now();
    let (bytes, there, back);
    if drive {
        use crate::model::{CHUNK, Piece};
        let plan = model.layout();
        let (mut rows, mut state) = (vec![0u8; plan.rows(tokens.len()) as usize], vec![0u8; plan.state_bytes() as usize]);
        let blocks = tokens.len().div_ceil(4);
        for from in (0..blocks).step_by(CHUNK / 4) {
            model.rows_out(&plan, from..(from + CHUNK / 4).min(blocks), &mut |at, some| Ok(rows[at as usize..][..some.len()].copy_from_slice(some)))?;
        }
        let end = model.end();
        model.state_out(None, &mut |at, some| Ok(state[at as usize..][..some.len()].copy_from_slice(some)))?;
        (bytes, there) = ((rows.len() + state.len()) as u64, began.elapsed().as_secs_f64());
        model.rewind(0);
        model.read(&other, other.len())?;
        let began = Instant::now();
        model.take_saved(&plan, &[end], tokens, &mut |piece, to| {
            let from = match piece {
                Piece::Rows(at) => &rows[at as usize..],
                Piece::State(_, at) => &state[at as usize..],
            };
            Ok(to.copy_from_slice(&from[..to.len()]))
        })?;
        back = began.elapsed().as_secs_f64();
    } else {
        let parked = model.park().ok_or_else(|| wrong("there is no RAM for a parked text"))?;
        (bytes, there) = (parked.bytes, began.elapsed().as_secs_f64());
        model.rewind(0);
        model.read(&other, other.len())?;
        let began = Instant::now();
        model.unpark(parked.context(), tokens.len())?;
        back = began.elapsed().as_secs_f64();
    }
    let behind = write(&mut model)?;
    println!("{} positions, {:.0} MB: {} in {:.0} ms, taken back in {:.0} ms; what was written before and behind: {before:016x} {behind:016x}", text.len() - 1, bytes as f64 / 1e6, if drive { "kept" } else { "parked" }, 1e3 * there, 1e3 * back);
    if before == behind { Ok(()) } else { Err(io::Error::other("another text")) }
}

/// Two computations of the same positions, `vocab` scores each: the KL of the second from the first on average and at most, and at how many of them the likeliest token
/// is the same.
fn apart(first: &[f32], second: &[f32], vocab: usize) -> (f64, f64, usize) {
    let (mut all, mut most, mut same, mut count) = (0f64, 0f64, 0, 0);
    for (a, b) in first.chunks_exact(vocab).zip(second.chunks_exact(vocab)) {
        let kl: f64 = log_softmax(a).iter().zip(&log_softmax(b)).map(|(p, q)| p.exp() * (p - q)).sum();
        (all, most, count) = (all + kl, most.max(kl), count + 1);
        same += (likeliest(a) == likeliest(b)) as usize;
    }
    (all / count as f64, most, same)
}

/// The likeliest reply that the model writes behind the text, and the same one computed by each of these files. With --rows FILE what the model computed is kept there, and taken
/// from there by a later call: on Windows a card gets half the PC's RAM at the most, and what a file had of it comes back only as the process ends.
fn beside(words: &Words, text: &[u32], files: &str) -> io::Result<()> {
    let (count, kept) = (words.count("--tokens", 200)?, words.word("--rows")?.map(Path::new));
    let least = text.len() + count + 16;
    let read = |model: &mut Glimmer| -> io::Result<Vec<f32>> {
        model.rounds = false;
        model.read(text, text.len())
    };
    let (reply, rows): (Vec<u32>, Vec<f32>) = match kept.filter(|path| path.is_file()) {
        Some(path) => {
            let all = std::fs::read(path)?;
            let (reply, rows) = all.split_at((4 * count).min(all.len()));
            (reply.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect(), crate::gguf::f32s(rows))
        }
        None => {
            let mut model = words.written(least, Some(false))?;
            let (mut reply, mut rows, vocab) = (vec![], read(&mut model)?, model.shape().vocab);
            while reply.len() < count {
                reply.push(likeliest(&rows[rows.len() - vocab..]));
                if reply.len() < count {
                    rows.extend(model.run(&reply[reply.len() - 1..], true)?);
                }
            }
            model.close();
            if let Some(path) = kept {
                let all: Vec<u8> = reply.iter().flat_map(|t| t.to_le_bytes()).chain(rows.iter().flat_map(|v| v.to_le_bytes())).collect();
                std::fs::write(path, all)?;
            }
            (reply, rows)
        }
    };
    for file in files.split(',').map(Path::new) {
        let mut model = words.opened(file, least, Some(false))?;
        let mut other = read(&mut model)?;
        for some in reply[..count - 1].chunks(model.longest().min(32)) {
            other.extend(model.run(some, true)?);
        }
        let vocab = model.shape().vocab;
        model.close();
        if other.len() != rows.len() {
            return Err(wrong(format!("{} numbers are kept, and {count} tokens of this model have {}", rows.len(), other.len())));
        }
        let (kl, most, same) = apart(&rows, &other, vocab);
        println!("{}: a reply of {count} tokens, KL {kl:.3e} on average, {most:.2e} at most; the likeliest token is the same at {same}", crate::sources::display_name(file));
    }
    Ok(())
}

/// Writes a reply behind a text that was read exactly, the likeliest token each time, and computes the same reply behind the text read rounded; with --own N the text's last
/// N tokens stand in for the reply. With --writes what follows the text is computed in 16 bits the second time too, by a load that writes so.
fn close(words: &Words) -> io::Result<()> {
    let (mut text, own) = (crate::nemo::record::tokens(words.path(2, "a file of tokens")?)?, words.word("--own")?.is_some());
    if let Some(files) = words.word("--with")? {
        return beside(words, &text, files);
    }
    let count = words.count(if own { "--own" } else { "--tokens" }, 200)?;
    let mut reply = if own { text.split_off(text.len() - count) } else { vec![] };
    let least = text.len() + count + 16;
    let mut model = words.written(least, Some(false))?;
    let mut seconds = [0f64; 2];
    let mut read = |model: &mut Glimmer, rounded: bool| -> io::Result<Vec<f32>> {
        model.rewind(0);
        model.rounds = rounded;
        let began = Instant::now();
        let last = model.read(&text, text.len())?;
        seconds[rounded as usize] = began.elapsed().as_secs_f64();
        Ok(last)
    };
    let mut rows = read(&mut model, false)?;
    while reply.len() < count {
        reply.push(likeliest(&rows[rows.len() - model.shape().vocab..]));
        if reply.len() < count {
            rows.extend(model.run(&reply[reply.len() - 1..], true)?);
        }
    }
    let rest = |model: &mut Glimmer, rows: &mut Vec<f32>| -> io::Result<()> {
        for some in reply[..count - 1].chunks(model.longest().min(32)) {
            rows.extend(model.run(some, true)?);
        }
        Ok(())
    };
    if own {
        rest(&mut model, &mut rows)?;
    }
    let vocab = model.shape().vocab;
    if words.0.iter().any(|a| a == "--writes") {
        model.close(); // a card of 16 GB has no room for two
        model = words.written(least, Some(true))?;
    }
    let mut other = read(&mut model, true)?;
    rest(&mut model, &mut other)?;
    let (kl, most, same) = apart(&rows, &other, vocab);
    println!("{} tokens read in {:.1} s exactly ({:.0} tok/s) and in {:.1} s rounded ({:.0} tok/s)", text.len(), seconds[0], text.len() as f64 / seconds[0], seconds[1], text.len() as f64 / seconds[1]);
    println!("{} of {count} tokens behind them: KL {:.2e} on average, {most:.2e} at most; the likeliest token is the same at {same}", if own { "the text's own rest" } else { "a reply" }, kl);
    if own {
        // The text was not written by the model: how likely it makes the tokens that do stand there, in nats a token.
        let cost = |row: &[f32], token: u32| -log_softmax(row)[token as usize];
        let less: Vec<(f64, f64)> = rows.chunks_exact(vocab).zip(other.chunks_exact(vocab)).zip(&reply).map(|((a, b), &token)| (cost(a, token), cost(b, token) - cost(a, token))).collect();
        let mean = |of: fn(&(f64, f64)) -> f64| less.iter().map(of).sum::<f64>() / count as f64;
        let (first, more) = (mean(|l| l.0), mean(|l| l.1));
        let spread = (less.iter().map(|l| (l.1 - more).powi(2)).sum::<f64>() / (count as f64 * (count as f64 - 1.0))).sqrt();
        println!("  these tokens cost it {first:.4} nats each, and {more:+.5} +- {spread:.5} more the second time");
    }
    Ok(())
}

/// The kernels of runs of these lengths, short and deep in a context, and of the draft model's, as a driver gets them: a file each, and `index.tsv` with their names.
/// With --split as an RX 9000 card gets them, whose matrix units hold a matrix's numbers in another order.
fn kernels(words: &Words) -> io::Result<()> {
    use super::plan::{Inputs, Kernels, Sizes, Tables};
    if words.0.iter().any(|a| a == "--split") {
        crate::mma::lay::take(crate::mma::lay::Lay::Split);
    }
    let (path, dir) = (words.path(1, "a model file")?, words.path(2, "a folder")?);
    let g = crate::sources::read_model(path)?;
    let shape = super::shape::Shape::of(&g).map_err(wrong)?;
    let mut head = match words.word("--head")? {
        None => None,
        Some(path) => Some(super::head::Head::of(&crate::sources::read_model(Path::new(path))?, &shape).map_err(wrong)?),
    };
    let tables = Tables::of(shape.packings().chain(head.iter().flat_map(|h| h.packings())));
    let sizes = Sizes { ctx: 131_072, held: 131_072, aside: 0, ring: 4 * shape.window, rows: super::READ_BYTES, ends: 16, long: if shape.on_units() { super::LONG } else { 0 }, own: false };
    let lengths = words.list("--lengths", "1,8,16,32,128")?;
    let mut all = vec![Inputs::Whole, Inputs::Bytes];
    all.extend(shape.on_units().then_some(Inputs::Own));
    let all: Vec<Kernels> = all
        .into_iter()
        .map(|inputs| {
            let own = inputs == Inputs::Own;
            head.iter_mut().for_each(|h| h.own = own);
            let lengths: Vec<usize> = lengths.iter().copied().filter(|&n| inputs == Inputs::Bytes || n <= super::READ).collect(); // only those go further
            Kernels::of(&shape, &Sizes { own, ..sizes }, &tables, head.as_ref(), &lengths, inputs)
        })
        .collect();
    std::fs::create_dir_all(dir)?;
    let mut index = String::new();
    let mut list: Vec<_> = all.iter().flat_map(Kernels::all).collect();
    list.sort_by_key(|k| &k.name);
    list.dedup_by_key(|k| &k.name);
    for (i, k) in list.iter().enumerate() {
        let spirv = match crate::mma::from_marker(&k.text) {
            Some((words, _)) => words,
            None => crate::precise::spirv(&k.text, &k.constants, true).map_err(|e| io::Error::other(format!("{}: {e}", k.name)))?,
        };
        std::fs::write(dir.join(format!("k{i:03}.spv")), spirv.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>())?;
        index += &format!("k{i:03}\t{}\n", k.name);
    }
    std::fs::write(dir.join("index.tsv"), index)?;
    println!("{} kernels", list.len());
    Ok(())
}
