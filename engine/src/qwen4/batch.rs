//! A prompt in batches (`batch`): its pieces through the model, the experts read ahead, and
//! a long piece's experts on the GPU by expert (`Grouped`), through the scratch for those
//! VRAM does not hold.

use super::*;

/// Experts a batch's CPU part waits for at a time: it computes those while the SSD reads the next.
const CHUNK: usize = 16;

/// A batch reads ahead, of every position, the experts the next layer's router ranks first
/// on this layer's h′, this many; a long piece (`long`) more: its CPU has less to compute
/// while the SSD reads, so what is not asked for a layer ahead is waited for (the 1,354-token
/// code prompt: 123 tok/s with one, 145 with ten, of which 9% were read for nothing).
const GUESSES: usize = 1;
const LONG_GUESSES: usize = 10;

/// What a long batch's experts on the GPU need (`grouped`): the kernels (k::experts_many for
/// gate, up and down, many_act, many_sum), their runs on a layer's VRAM experts and on the
/// scratch, their tables, and how much fits. The scratch and the pairs' results are in buffers
/// of the mixers that nothing else uses between a layer's router and the next layer.
pub(super) struct Grouped {
    pub(super) kernels: [usize; 5],          // gate, up, down, the activation, the sum
    pub(super) parts: Vec<[usize; 3]>,       // [layer]: its gate's, up's and down's kernels (of K-quants by the layer's packings)
    pub(super) hot: Vec<[BindGroup; 3]>,     // [layer]: gate, up and down on the layer's VRAM experts
    pub(super) scratch: Vec<[BindGroup; 3]>, // [layer]: the same on the experts sent to the scratch
    pub(super) act: BindGroup,
    pub(super) sum: BindGroup,
    pub(super) columns: Buffer,      // [column of workgroups]: its expert's first word (or vec4, `unit`), its first pair, its pairs, 0
    pub(super) xrow: Buffer,         // [pair]: its position
    pub(super) take: Buffer,         // [position][used]: the pair of that pick, or NONE
    pub(super) tiles: [[u32; 2]; 2], // a product's workgroups for all the rows in y and z: of gate and up, of down
    pub(super) unit: u32,            // a slot's first word (IQ4_NL, Q8_0) or vec4 (K-quants, kquant_kernels::experts_many) in its buffer
    pub(super) column: usize,        // most pairs a column of workgroups takes
    /// A round of pairs holds every pair of its positions, so that a position's experts are
    /// added in the order of its picks in one run of the sum, as a step adds them (K-quants'
    /// kernels); otherwise rounds of `room` pairs by expert, whatever their positions (qwen4exp's).
    pub(super) whole: bool,
    pub(super) room: usize,     // pairs at a time: what the buffer of their outputs holds
    pub(super) slots: usize,    // experts the scratch holds
    pub(super) to: Buffer,      // the scratch
    pub(super) sums: Buffer,    // moe_gpu: [position][d], every position's sum of the experts the GPU computes
    /// The scratch's way in: two buffers in RAM, each as large as the scratch, that the experts
    /// are packed into and the GPU copies from, taken in turn; an event the GPU sets once it
    /// has copied one, and whether that copy was ever asked for.
    pub(super) from: [(Buffer, *mut u8, vk::Event, bool); 2],
    pub(super) rounds: usize, // how many times the scratch was filled
}

/// What an expert's place in VRAM is worth to a batch's piece of `positions` (`piece`'s trades,
/// tiers::bulk): how many of them picked it, and before any of that the tokens written with it
/// (module documentation): one written use leads every count of picks by more than tiers::LEAD.
/// tiers::bulk compares as f32, so written uses count as far as every score stays exact there
/// (below 2^24: 8,000 uses for a piece of 2,048). The one place to change if what VRAM should
/// hold while the model writes comes to be ranked otherwise.
pub(super) fn standing(written: u32, picked: usize, positions: usize) -> usize {
    let step = positions + 1 + tiers::LEAD as usize;
    (written as usize).min((1 << 24) / step - 1) * step + picked
}

/// A piece on its way through the layers (`piece`), or one of a pair's two (`pair`).
pub(super) struct Part {
    pub(super) who: usize,   // 0: on the run's buffers; 1: a pair's second piece, on its own where it has them (`Pair`)
    pub(super) pos: usize,   // its first position
    pub(super) count: usize, // its positions
    pub(super) first: usize, // its first position among the call's, in `routed`, `inputs` and the record
    embedding: Vec<f32>,     // its rows for the first layer, and for the n-gram layer (E)
    ngram: Vec<f32>,
    rows_due: bool,      // its n-gram rows are still on their way (`rows_due`)
    x: Vec<f32>,         // [position][d]: h′ of the layer
    picks: Vec<u32>,     // [position][3 used]: the layer's picks, their weights, the wanted
    sums: Vec<f32>,      // [position][d]: the CPU's experts' sum
    guessed: Vec<u32>,   // what the layer before read ahead for this one
    laps: [f64; 10],     // with KEYHOLE_TIMES: where its layers spend their time, and the VRAM experts' pairs
    split: [f64; 2],     // of the CPU's experts (laps[6]): its waits for the drive, and `settle`
    since: Instant,      // when its layer before was done
}

/// How a run's layer makes RAM's room once its experts are computed (`layer_experts`).
pub(super) enum Settle {
    Alone,
    /// A pair's first piece: its moves only, and what it used kept for the second.
    First,
    /// A pair's second: RAM's room by what both used.
    Second(FirstUsed),
}

/// What a pair's first piece used of a layer: how many of its positions picked each expert,
/// the experts its CPU computed, those its scratch took, those its moves sent back to RAM, and
/// what was read ahead for it.
pub(super) struct FirstUsed {
    uses: Vec<usize>,
    ids: Vec<u32>,
    sent: Vec<bool>,
    left: Vec<u32>,
    guessed: Vec<u32>,
}

impl Qwen4 {
    /// Runs `tokens` through the model from the current position on, `batch_max` at a time
    /// (module documentation), and returns the logits after the last, or with `all` after every
    /// one ([position][vocab]): the server's call for a prompt. `routed` is then
    /// [position][layer][used], and with `record`, `inputs` and `mixed` [position][layer][d].
    pub fn batch(&mut self, tokens: &[u32], all: bool) -> io::Result<Vec<f32>> {
        if tokens.is_empty() {
            return Ok(vec![]);
        }
        // What a caller can send wrong is refused before anything changes.
        self.fits(tokens)?;
        // The moves a pass left to the next one's first draft step (`moves_made`), by its own picks,
        // before a piece's picks take their place in `routed`.
        self.moves_made()?;
        self.copied(); // copies a pass left on the copy engine (`moves_dma`), which its run would have waited for
        // With KEYHOLE_TURNS, where the tokens written since the last prompt found their experts.
        // Never waiting, also the share of their picks that the mode stood in for (wanted, not
        // held and not waited for): how approximate the replies were. The line's beginning is
        // read by the app (app/host/status.mjs): append, do not change it.
        let [written, vram, ram, ssd, stood, passes, made, kept] = std::mem::take(&mut self.turn);
        // Of those drafts, the ones copied from the context and kept since the last prompt (lookup.rs).
        let copied = self.lookup.as_mut().map(|lookup| {
            let [now, then] = [lookup.counts, std::mem::replace(&mut lookup.told, lookup.counts)];
            (now[2] - then[2], now[3] - then[3])
        });
        if written > 0 && std::env::var_os("KEYHOLE_TURNS").is_some() {
            let share = |n: usize| 100.0 * n as f64 / (vram + ram + ssd).max(1) as f64;
            let stood = if self.no_wait { format!("; {:.1}% stood in for", share(stood)) } else { String::new() };
            // With the head: the passes that wrote them, and of the drafts those checked, the ones that were the text.
            let drafted = match (passes > 0, copied) {
                (true, Some((copies, stayed))) => format!("; {passes} passes, {made} drafts made, {kept} kept; of them {copies} copied from the context, {stayed} kept"),
                (true, None) => format!("; {passes} passes, {made} drafts made, {kept} kept"),
                _ => String::new(),
            };
            eprintln!("  the {written} tokens written before this prompt: VRAM {:.1}%, RAM {:.1}%, SSD {:.1}% of their picks{stood}{drafted}", share(vram), share(ram), share(ssd));
        }
        // With KEYHOLE_TIMES, where all the tokens written so far spent their time: `run` says
        // it at its end, a server here, before each prompt after the first.
        if let Some(times) = self.times.as_mut().filter(|times| times.tokens > 0) {
            times.report(self.layers);
            times.left = None; // a prompt is not the caller's time between two written tokens
        }
        self.switch_on()?; // never waiting, what `restart` goes back to is what the mode found
        self.begin()?;
        let start = self.pos;
        let (mut logits, mut routed, mut inputs, mut mixed) = (vec![], vec![], vec![], vec![]);
        // Pieces as long as the buffers hold, and with `record` as the record buffer holds. A
        // short one goes as a step does (`step_inner`): a piece pays some 24 ms of hand-offs
        // that a step does not (48 round trips of a layer).
        let most = self.batch_max.clamp(1, if self.record { RECORDED.min(self.made) } else { self.made });
        let runs: Vec<&[u32]> = tokens.chunks(most).collect();
        let mut next = 0;
        while next < runs.len() {
            // Two pieces as a pair (`pair`, KEYHOLE_PAIRS) where both are long; the head's run
            // below is then the second's, the first's having been made inside `pair`.
            let paired = runs.get(next + 1).copied().filter(|&b| self.pairs_with(runs[next], b));
            let run = paired.unwrap_or(runs[next]);
            next += 1 + paired.is_some() as usize;
            let out = match (paired, run.len() <= self.short) {
                (Some(b), _) => self.pair(runs[next - 2], b, all)?,
                (None, true) => {
                    // A prompt is routed exactly, never waiting too.
                    let never = std::mem::replace(&mut self.no_wait, false);
                    let times = self.times.take(); // KEYHOLE_TIMES is of the written tokens
                    let done = self.step_inner(run, all, false);
                    (self.no_wait, self.times) = (never, times);
                    done?;
                    self.logits.clone()
                }
                (None, false) => self.piece(run, all)?,
            };
            // The head, if it is loaded, keeps up with the run: its positions' entries in its
            // cache. Only a short run with every output has written the last layer back on its rows.
            if self.head.is_some() {
                let back = if all && run.len() > 1 && run.len() <= self.short { 0 } else { run.len() };
                self.head_run(self.pos - run.len(), run, 1, false, Some(run.len() - 1), back);
            }
            if all || logits.is_empty() {
                logits.extend(out);
            } else {
                logits = out;
            }
            routed.extend_from_slice(&self.routed);
            inputs.extend_from_slice(&self.inputs);
            mixed.extend_from_slice(&self.mixed);
        }
        if !all {
            logits.drain(..logits.len() - self.vocab);
        }
        (self.routed, self.inputs, self.mixed) = (routed, inputs, mixed);
        if let Some(lookup) = &mut self.lookup {
            lookup.put(start, tokens); // the context's tokens, for copies out of them (lookup.rs)
        }
        self.keep(0); // where a reply starts, and each piece of a server's prompt ends
        self.broken = false;
        Ok(logits)
    }

    /// Whether these tokens can go on from the current position: in the vocabulary, and room in
    /// the context.
    pub(super) fn fits(&self, tokens: &[u32]) -> io::Result<()> {
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= self.vocab) {
            return Err(io::Error::other(format!("token {t} is not in the vocabulary")));
        }
        if self.pos + tokens.len() > self.ctx {
            return Err(io::Error::other(format!("{} tokens at position {} do not fit a context of {}", tokens.len(), self.pos, self.ctx)));
        }
        Ok(())
    }

    /// One piece of a batch, at most `batch_max` tokens: every layer for all of them, then the
    /// output for the last (or with `all` for each).
    fn piece(&mut self, tokens: &[u32], all: bool) -> io::Result<Vec<f32>> {
        let mut parts = self.pieces_begin(&[tokens])?;
        let p = &mut parts[0];
        for l in 0..self.layers {
            if l == self.hist.0 {
                self.rows_due(&mut [&mut *p])?;
            }
            self.layer_up(p, l);
            let (ahead, uses) = self.layer_picks(p, l)?;
            self.layer_experts(p, l, ahead, &uses, Settle::Alone)?;
        }
        self.pieces_touch(p.count);
        self.piece_times(p, &format!("a piece of {}", p.count));
        let count = p.count;
        let logits = self.outputs(count, all, self.record.then_some(count))?;
        self.stats.tokens += count;
        self.pos += count;
        self.ring = k::ring(self.ring, count, count, self.copies);
        Ok(logits)
    }

    /// What a piece, or a pair of them (`pair`), does before its first layer: the room its
    /// positions need, its tokens' rows, the order in which RAM gives up experts; and each
    /// run's state, its `Pos` written.
    pub(super) fn pieces_begin(&mut self, runs: &[&[u32]]) -> io::Result<Vec<Part>> {
        let count: usize = runs.iter().map(|run| run.len()).sum();
        let (d, layers, used, experts) = (self.d, self.layers, self.used, self.experts);
        let begun = Instant::now();
        assert!(runs.iter().all(|run| run.len() <= self.made) && self.pos + count <= self.ctx, "{count} tokens at position {} do not fit a batch of {} in a context of {}", self.pos, self.made, self.ctx);
        let recorded = self.recorded(); // positions a layer has in the record buffer
        assert!(!self.record || count <= recorded, "a batch records at most {recorded} positions");
        self.moves_made()?; // a pass's, if no draft step came after it
        self.record_room();
        self.make_room(self.pos + count)?;
        self.lend_out(count)?; // the rows lent: before their next writes, which this piece's are
        assert!(runs.iter().all(|run| run.len() <= self.rows_room()), "a piece of {count} where the batch's rows have room for {}: they would be written over experts", self.rows_room());
        self.exact_mask(); // never waiting too, a batch routes exactly and waits for what it reads
        let t0 = Instant::now();
        let embedding = self.rows_ask(&runs.concat())?;
        let asked = Instant::now();
        // The n-gram rows are taken where the n-gram layer is next (`rows_due`), read meanwhile
        // while the layers before it run; or here, where it is the first.
        let due = self.hist.0 > 0;
        let ngram = if due { vec![] } else { self.rows_take()? };
        self.stats.ssd += t0.elapsed().as_secs_f64();
        let rows_at = Instant::now();
        self.send_back()?; // what a step's moves took out of VRAM
        self.store.copy_all(); // a piece's calls of the store find none on its way from VRAM's copies
        // With a read rule, the piece's uses count at their positions only, in `pieces_touch`.
        self.store.quiet(self.read_rule.is_some());
        let since = Instant::now();
        if self.times.is_some() {
            println!("  before the first layer of {count} positions, ms: the room, the rows lent and the mask {:.1}, the embedding's rows and the n-gram layer's asked for {:.1}, the n-gram layer's read and decoded (if its layer is the first) {:.1}, the moves' leavers and the store {:.1}", 1e3 * (t0 - begun).as_secs_f64(), 1e3 * (asked - t0).as_secs_f64(), 1e3 * (rows_at - asked).as_secs_f64(), 1e3 * (since - rows_at).as_secs_f64());
        }
        assert!(self.has_room(self.pos + count), "a piece of {count} at position {} without room for its keys: they would be written over experts", self.pos);
        (self.routed.clear(), self.inputs.clear(), self.mixed.clear());
        self.routed.resize(count * layers * used, 0);
        if self.record {
            self.inputs.resize(count * layers * d, 0.0);
        }
        // RAM gives room first to the experts of layers the batch is done with (`settle` ages
        // them), then to those of the layers furthest ahead. Kept by worth, a touch is a use and
        // would count one for all that RAM holds: not then.
        for l in (0..layers).rev().filter(|_| !self.by_worth) {
            let held: Vec<u32> = (0..experts).map(|e| (l * experts + e) as u32).filter(|&id| self.store.holds(id)).collect();
            self.store.touch(&held);
        }
        let (mut parts, mut first, mut ring) = (vec![], 0, self.ring);
        for (who, run) in runs.iter().enumerate() {
            let n = run.len();
            let params = if who == 0 { &self.params } else { &self.pair.as_ref().expect("a pair's second piece").params };
            self.gpu.queue.write_buffer(params, 0, &k::run(self.pos + first, n, 0, ring));
            let rows = |all: &[f32]| if all.is_empty() { vec![] } else { all[first * d..][..n * d].to_vec() };
            let (embedding, ngram) = (rows(&embedding), rows(&ngram));
            parts.push(Part { who, pos: self.pos + first, count: n, first, embedding, ngram, rows_due: due, x: vec![0.0; n * d], picks: vec![0; n * 3 * used], sums: vec![0.0; n * d], guessed: vec![], laps: [0.0; 10], split: [0.0; 2], since });
            ring = k::ring(ring, n, n, self.copies);
            first += n;
        }
        Ok(parts)
    }

    /// The n-gram rows of `parts` (a piece, or a pair's two), asked for by `pieces_begin` and read
    /// since, while the layers before the n-gram layer ran, taken before that layer is submitted:
    /// each part its rows. A pair of Qwen4-35B-A3B's pieces of 1,024 waited 180 to 320 ms for its
    /// 32,768 rows before its first layer, the GPU idle, where its first layer takes some 90.
    pub(super) fn rows_due(&mut self, parts: &mut [&mut Part]) -> io::Result<()> {
        if !parts.iter().any(|p| p.rows_due) {
            return Ok(());
        }
        let (t0, d) = (Instant::now(), self.d);
        let ngram = self.rows_take()?;
        for p in parts.iter_mut() {
            (p.ngram, p.rows_due) = (if ngram.is_empty() { vec![] } else { ngram[p.first * d..][..p.count * d].to_vec() }, false);
        }
        self.stats.ssd += t0.elapsed().as_secs_f64();
        if self.times.is_some() {
            println!("  waited for the n-gram layer's rows {:.1} ms, after the layers before it", 1e3 * t0.elapsed().as_secs_f64());
        }
        Ok(())
    }

    /// Each position's experts count as used in RAM in the order of the positions, as one
    /// token at a time leaves them: what follows needs those of the last positions most. And
    /// as used lately, for the moves of the steps that follow (`trade`).
    pub(super) fn pieces_touch(&mut self, count: usize) {
        let (layers, used, experts) = (self.layers, self.used, self.experts);
        self.store.quiet(false);
        for t in 0..count {
            let ids: Vec<u32> = (0..layers * used).map(|i| (i / used * experts) as u32 + self.routed[t * layers * used + i]).collect();
            self.store.touch(&ids);
            if self.read_rule.is_some() {
                // The rule reads by counts of every use outside VRAM, as lab/qdrive.py counts them:
                // also of the experts the piece computed and RAM has let go since.
                self.store.count_unheld(&ids.iter().copied().filter(|&id| self.slot[id as usize] == NONE).collect::<Vec<u32>>());
            }
            self.store.token();
            self.recent.token(ids.iter().copied());
        }
    }

    /// Layer `l` of a run up to its picks, submitted: its mixer, the rest, the next layer's
    /// router on its h′ (the guesses), and the picks, h′ and the guesses copied where the CPU
    /// reads them. The first layer takes the run's embeddings, the n-gram layer its rows E.
    pub(super) fn layer_up(&mut self, p: &Part, l: usize) {
        let (count, d, layers, used, experts) = (p.count, self.d, self.layers, self.used, self.experts);
        // With KEYHOLE_TIMES, the GPU's clock at four places a layer (`Times::piece_pool`), of a
        // piece or a pair's first.
        let clock = if p.who == 0 { self.times.as_mut().map(|t| *t.piece_pool.get_or_insert_with(|| self.gpu.stamps(4 * layers as u32))) } else { None };
        let queue = &self.gpu.queue;
        if l == 0 {
            queue.write_buffer(&self.cpu_in, 0, bytes(&p.embedding));
        }
        if l == self.hist.0 && !p.ngram.is_empty() {
            queue.write_buffer(&self.ple_in, 0, bytes(&p.ngram));
        }
        let (jobs, picked, hm, staging) = match p.who {
            0 => (&self.layer[l], &self.picked, &self.hm, [&self.rows.picked_staging, &self.rows.x_staging, &self.rows.guess_staging]),
            _ => {
                let pair = self.pair.as_ref().expect("a pair's second piece");
                (&pair.jobs[l], &pair.picked, &pair.hm[l], [&pair.staging[0], &pair.staging[1], &pair.staging[2]])
            }
        };
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        if let Some(pool) = clock {
            self.gpu.stamp(&mut enc, pool, 4 * l as u32, (l == 0).then_some(4 * layers as u32));
        }
        dispatch(&mut enc.begin_compute_pass(&Default::default()), &self.pipes, &jobs.mixer, count);
        if self.record {
            enc.copy_buffer_to_buffer(&self.h, 0, &self.record_buffer, ((l * self.recorded() + p.first) * d * 4) as u64, (count * d * 4) as u64);
        }
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            dispatch(&mut pass, &self.pipes, &jobs.rest, count);
            dispatch(&mut pass, &self.pipes, &jobs.guess, count);
        }
        if let Some(pool) = clock {
            self.gpu.stamp(&mut enc, pool, 4 * l as u32 + 1, None);
        }
        // A pair's second piece's x, to where it waits after the n-gram layer (`Pair::moved`).
        if let Some((_, from, to, bytes)) = self.pair.as_ref().map(|pair| &pair.moved).filter(|moved| p.who > 0 && moved.0 == l) {
            enc.copy_buffer_to_buffer(from, 0, to, 0, count as u64 * bytes);
        }
        // The picks, h′ and the guesses back to the CPU.
        enc.copy_buffer_to_buffer(picked, 0, staging[0], 0, (count * 3 * used * 4) as u64);
        enc.copy_buffer_to_buffer(hm, 0, staging[1], 0, (count * d * 4) as u64);
        if !jobs.guess.is_empty() {
            enc.copy_buffer_to_buffer(&self.rows.guess, 0, staging[2], 0, (count * (experts + 1) * 4) as u64);
        }
        self.gpu.queue.submit([enc.finish()]);
    }

    /// The picks of a run's layer `l`, h′ and the guesses, read back once the GPU has them: what
    /// to read ahead for the next layer, and how many positions picked each expert.
    pub(super) fn layer_picks(&mut self, p: &mut Part, l: usize) -> io::Result<(Vec<u32>, Vec<usize>)> {
        let (count, d, layers, used, experts) = (p.count, self.d, self.layers, self.used, self.experts);
        let staging = match p.who {
            0 => [&self.rows.picked_staging, &self.rows.x_staging, &self.rows.guess_staging],
            _ => {
                let s = &self.pair.as_ref().expect("a pair's second piece").staging;
                [&s[0], &s[1], &s[2]]
            }
        };
        let guessing = !self.layer[l].guess.is_empty();
        let (picks, x, mut guess) = (&mut p.picks, &mut p.x, vec![]);
        self.gpu.read(&staging[..2 + guessing as usize], |i, back| {
            let words = back.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
            match i {
                0 => picks.iter_mut().zip(words).for_each(|(o, w)| *o = w),
                1 => x.iter_mut().zip(words).for_each(|(o, w)| *o = f32::from_bits(w)),
                _ => guess.extend(words.take(count * (experts + 1)).map(f32::from_bits)),
            }
        });
        // What to read ahead: of every position, the first GUESSES experts the next layer's
        // router picks on this layer's h′ (a guess, computed by the GPU).
        let guesses = if count >= self.long { LONG_GUESSES } else { GUESSES };
        let mut ahead = vec![];
        let mut seen = vec![false; experts];
        for row in guess.chunks_exact(experts + 1) {
            let mut best: Vec<usize> = (0..experts).collect();
            best.select_nth_unstable_by(guesses - 1, |&a, &b| row[b].total_cmp(&row[a]));
            for &e in &best[..guesses] {
                let id = ((l + 1) * experts + e) as u32;
                if self.slot[id as usize] == NONE && !std::mem::replace(&mut seen[e], true) && !self.store.holds(id) {
                    ahead.push(id);
                }
            }
        }
        let mut uses = vec![0; experts]; // how many positions picked each of the layer's experts
        for t in 0..count {
            let picks = &p.picks[t * 3 * used..][..used];
            picks.iter().for_each(|&e| uses[e as usize] += 1);
            self.routed[((p.first + t) * layers + l) * used..][..used].copy_from_slice(picks);
            if self.record {
                self.inputs[((p.first + t) * layers + l) * d..][..d].copy_from_slice(&p.x[t * d..][..d]);
            }
        }
        if let Some(scores) = self.scores.as_mut() {
            scores.layer(l, &p.x, &p.picks, count)?;
        }
        self.stats.gpu += p.since.elapsed().as_secs_f64();
        p.laps[0] += p.since.elapsed().as_secs_f64();
        Ok((ahead, uses))
    }

    /// The experts of a run's layer `l`, once its picks are in hand: the moves, the GPU's
    /// experts (the shared one and VRAM's; a long piece's by expert, with RAM's most picked
    /// through the scratch), the CPU's, then RAM's room as `with` says, and the CPU's sum where
    /// the next layer takes it. A pair's first piece returns what it used of the layer, for its
    /// second's `settle`.
    pub(super) fn layer_experts(&mut self, p: &mut Part, l: usize, ahead: Vec<u32>, uses: &[usize], with: Settle) -> io::Result<Option<FirstUsed>> {
        let (count, d, experts) = (p.count, self.d, self.experts);
        let clock = if p.who == 0 { self.times.as_ref().and_then(|t| t.piece_pool) } else { None };
        let mark = Instant::now();
        // The moves (module documentation): now, or once the layer is computed.
        let (now, later): (Vec<_>, Vec<_>) = match self.still || count < self.trades {
            true => (vec![], vec![]),
            false => {
                let vram: Vec<bool> = (0..experts).map(|e| self.slot[l * experts + e] != NONE).collect();
                let written = |e: usize| if self.written_first { self.written[l * experts + e] } else { 0 };
                let score: Vec<usize> = (0..experts).map(|e| standing(written(e), uses[e], count)).collect();
                tiers::bulk(&score, &vram).into_iter().partition(|&(up, down)| uses[down] == 0 || uses[up] > uses[down] + AGAIN)
            }
        };
        self.move_up(l, &now)?;
        // The GPU's experts, while the CPU computes its own. A long piece's by expert, and
        // with them the most picked of RAM's (`long_experts`): no longer a step's bits.
        let since = Instant::now();
        let long = count >= self.long;
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        if let Some(pool) = clock {
            self.gpu.stamp(&mut enc, pool, 4 * l as u32 + 2, None);
        }
        if long {
            enc.clear_buffer(&self.grouped.sums, 0, Some((count * d * 4) as u64));
        }
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            let layer = match p.who {
                0 => &self.layer[l],
                _ => &self.pair.as_ref().expect("a pair's second piece").jobs[l],
            };
            let jobs = &layer.vram; // the shared expert's, then the VRAM experts' two
            if !now.is_empty() && !long {
                // The same picks again, with the experts that came among the GPU's.
                dispatch(&mut pass, &self.pipes, &layer.rest[layer.rest.len() - 1..], count);
            }
            dispatch(&mut pass, &self.pipes, &jobs[..jobs.len() - 2 * long as usize], count);
        }
        if let Some(pool) = clock {
            self.gpu.stamp(&mut enc, pool, 4 * l as u32 + 3, None);
        }
        self.gpu.queue.submit([enc.finish()]);
        self.stats.gpu += since.elapsed().as_secs_f64();
        p.laps[1] += mark.elapsed().as_secs_f64();
        let (sent, late) = if long { self.long_experts(p.who, l, count, &p.picks, uses, &mut p.laps)? } else { (vec![], vec![]) };
        let (mark, drive) = (Instant::now(), self.stats.ssd);
        let ids = self.cpu_layer(l, &p.x, &p.picks, count, &ahead, &sent, &mut p.sums)?;
        p.laps[6] += mark.elapsed().as_secs_f64();
        p.split[0] += self.stats.ssd - drive;
        // Those of the scratch's experts that were still to be read, now that the CPU's are
        // done; their picks were the drive's (`cpu_layer` counted all the scratch's as RAM's).
        // Before the moves that waited for the layer: a move takes its expert out of RAM, and
        // one of these moved first would be read a second time.
        let mark = Instant::now();
        self.through_scratch(p.who, l, count, &p.picks, &late, &mut p.laps)?;
        p.laps[7] += mark.elapsed().as_secs_f64();
        let read: usize = late.iter().map(|&e| uses[e]).sum();
        (self.stats.from_ram, self.stats.from_ssd) = (self.stats.from_ram - read, self.stats.from_ssd + read);
        let mark = Instant::now();
        let first = match with {
            Settle::Alone => {
                self.settle(l, uses, &later, &ids, &sent, true)?;
                (p.laps[6], p.split[1]) = (p.laps[6] + mark.elapsed().as_secs_f64(), p.split[1] + mark.elapsed().as_secs_f64());
                // A long piece guesses ten a position: what it read for nothing makes room first.
                if long {
                    self.store.age(&p.guessed.iter().copied().filter(|&id| uses[id as usize % experts] == 0).collect::<Vec<u32>>());
                }
                None
            }
            // A pair's first piece makes its moves; RAM makes room once the second is done with
            // the layer too, which needs most of the same experts.
            Settle::First => {
                self.settle(l, uses, &later, &ids, &sent, false)?;
                (p.laps[6], p.split[1]) = (p.laps[6] + mark.elapsed().as_secs_f64(), p.split[1] + mark.elapsed().as_secs_f64());
                let left = later.iter().map(|&(_, down)| (l * experts + down) as u32).collect();
                Some(FirstUsed { uses: uses.to_vec(), ids, sent, left, guessed: std::mem::take(&mut p.guessed) })
            }
            Settle::Second(first) => {
                let uses: Vec<usize> = first.uses.iter().zip(uses).map(|(a, b)| a + b).collect();
                let sent: Vec<bool> = match (first.sent.is_empty(), sent.is_empty()) {
                    (false, false) => first.sent.iter().zip(&sent).map(|(a, b)| *a || *b).collect(),
                    (true, _) => sent,
                    (false, true) => first.sent,
                };
                let ids: Vec<u32> = first.ids.iter().chain(&first.left).chain(&ids).copied().collect();
                self.settle(l, &uses, &later, &ids, &sent, true)?;
                (p.laps[6], p.split[1]) = (p.laps[6] + mark.elapsed().as_secs_f64(), p.split[1] + mark.elapsed().as_secs_f64());
                if long {
                    let mut idle: Vec<u32> = first.guessed.iter().chain(&p.guessed).copied().filter(|&id| uses[id as usize % experts] == 0).collect();
                    (idle.sort_unstable(), idle.dedup());
                    self.store.age(&idle);
                }
                None
            }
        };
        p.guessed = ahead;
        if self.trace.is_some() {
            let (moved, xh, ph, sh, pos) = ((now.len(), later.len()), fnv_f(&p.x), fnv(p.picks.iter().copied()), fnv_f(&p.sums), p.pos);
            self.traced(|m| {
                let (slot, ram) = (fnv(m.slot[l * experts..][..experts].iter().copied()), fnv((0..experts).map(|e| m.store.holds((l * experts + e) as u32) as u32)));
                format!("B {pos} {l} x {xh:016x} picks {ph:016x} sums {sh:016x} slot {slot:016x} ram {ram:016x} moves {moved:?}")
            });
        }
        self.gpu.queue.write_buffer(&self.cpu_in, 0, bytes(&p.sums));
        p.since = Instant::now();
        Ok(first)
    }

    /// With KEYHOLE_TIMES, where a run's layers spent their time (`name` says which run).
    pub(super) fn piece_times(&mut self, p: &Part, name: &str) {
        let layers = self.layers;
        if let Some(t) = self.times.as_ref() {
            let [read, moves, hot, reads, pack, sent, cpu, late, pairs, room] = p.laps.map(|s| s / layers as f64);
            let [drive, settled] = p.split.map(|s| 1e3 * s / layers as f64);
            println!("  {name}, ms a layer: until the picks are read {:.1}, the moves and the shared expert {:.1}, the VRAM experts' tables {:.1}, for the scratch: reads {:.1}, until the GPU has copied what was packed before {:.1}, packing {:.1}, the copy and tables {:.1} (of all four {:.1} for experts that were still to be read); the CPU's experts {:.1} (waiting for the drive {drive:.1}, computing and adding {:.1}, the moves that waited for the layer and RAM's room {settled:.1})", 1e3 * read, 1e3 * moves, 1e3 * hot, 1e3 * reads, 1e3 * room, 1e3 * pack, 1e3 * sent, 1e3 * late, 1e3 * cpu, 1e3 * cpu - drive - settled);
            if p.who > 0 {
                return; // the GPU's clock is of a pair's first piece
            }
            if let Some(pool) = t.piece_pool {
                let at = self.gpu.stamped(pool, 4 * layers as u32);
                let part = |a: usize, b: usize| at.chunks_exact(4).map(|s| (s[b] - s[a]) as f64 / 1e9).sum::<f64>() / layers as f64;
                println!("  on the GPU's clock, ms a layer: up to the picks {:.1}, the shared and VRAM experts {:.1}", 1e3 * part(0, 1), 1e3 * part(2, 3));
            }
            if let Some(pool) = t.pool.filter(|_| pairs > 0.0) {
                self.gpu.wait();
                let at = self.gpu.stamped(pool, 2 * layers as u32);
                let seconds = at.chunks_exact(2).map(|pair| (pair[1] - pair[0]) as f64 / 1e9).sum::<f64>() / layers as f64;
                println!("  on the GPU's clock: the VRAM experts by expert {:.1} ms a layer, {:.2} us a pair of {pairs:.0}", 1e3 * seconds, 1e6 * seconds / pairs);
                // The GPU's whole time from a layer's start to the next's, in the parts between
                // these stamps: each is written once all before it is done, so the parts add up
                // to the layer, the second piece's work of a pair, copies and idle included.
                if let Some(piece) = t.piece_pool {
                    let s = self.gpu.stamped(piece, 4 * layers as u32);
                    let mut parts = [0.0f64; 6];
                    for l in 0..layers - 1 {
                        let marks = [s[4 * l], s[4 * l + 1], s[4 * l + 2], s[4 * l + 3], at[2 * l], at[2 * l + 1], s[4 * l + 4]];
                        marks.windows(2).zip(parts.iter_mut()).for_each(|(w, part)| *part += w[1].saturating_sub(w[0]) as f64 / 1e9);
                    }
                    let [up, before, shared, tables, by_expert, after] = parts.map(|s| 1e3 * s / (layers - 1) as f64);
                    println!("  on the GPU's clock, ms from a layer's start to the next's: up to the picks {up:.1}, until the shared expert {before:.1} (copies, and a pair's second piece's experts and layer), the shared and VRAM experts {shared:.1}, until the experts by expert {tables:.1}, those {by_expert:.1}, until the next layer {after:.1}: {:.1}", up + before + shared + tables + by_expert + after);
                }
            }
        }
    }

    /// The output for the last of the `count` positions on the run's rows, or with `all` for
    /// each; and with `record` (the call's positions) h of every layer read back into `mixed`.
    pub(super) fn outputs(&mut self, count: usize, all: bool, record: Option<usize>) -> io::Result<Vec<f32>> {
        let (since, layers, d, recorded) = (Instant::now(), self.layers, self.d, self.recorded());
        let mut logits = Vec::with_capacity(if all { count } else { 1 } * self.vocab);
        for at in if all { 0 } else { count - 1 }..count {
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            self.output(&mut enc, at);
            enc.copy_buffer_to_buffer(&self.logits_buffer, 0, &self.logits_staging, 0, self.vocab as u64 * 4);
            let record = record.filter(|_| at + 1 == count);
            if record.is_some() {
                enc.copy_buffer_to_buffer(&self.record_buffer, 0, &self.rows.record_staging, 0, self.record_buffer.size());
            }
            self.gpu.queue.submit([enc.finish()]);
            let (mixed, vocab) = (&mut self.mixed, self.vocab);
            self.gpu.read(&[&self.logits_staging, &self.rows.record_staging][..1 + record.is_some() as usize], |i, back| {
                let floats = |bytes: &[u8]| bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<f32>>();
                match i {
                    0 => logits.extend(floats(&back[..vocab * 4])), // the staging buffer has room for a short run's positions
                    // [layer][recorded][d] -> [position][layer][d]
                    _ => {
                        let words = floats(back);
                        (0..record.unwrap_or(0)).for_each(|t| (0..layers).for_each(|l| mixed.extend_from_slice(&words[(l * recorded + t) * d..][..d])))
                    }
                }
            });
        }
        self.stats.gpu += since.elapsed().as_secs_f64();
        self.traced(|m| format!("P {} logits {:016x}", m.pos, fnv_f(&logits)));
        Ok(logits)
    }

    /// The experts of layer `l` of a long piece that the GPU computes by expert: those VRAM
    /// holds, then through the scratch those of RAM and the SSD that `scratch_from` positions or
    /// more picked, the most picked first. The ones RAM lacks are asked for and left for later.
    /// Returns which of the layer's experts go through the scratch (the CPU computes the
    /// others, `cpu_layer`), and of those the ones that are left. `who`: as `Part`'s.
    fn long_experts(&mut self, who: usize, l: usize, count: usize, picks: &[u32], uses: &[usize], laps: &mut [f64; 10]) -> io::Result<(Vec<bool>, Vec<usize>)> {
        let experts = self.experts;
        let since = Instant::now();
        let hot: Vec<(usize, u32)> = (0..experts).filter(|&e| uses[e] > 0 && self.slot[l * experts + e] != NONE).map(|e| (e, self.slot[l * experts + e])).collect();
        // With KEYHOLE_TIMES, the GPU's clock before and after the VRAM experts (2 l, 2 l + 1),
        // of a piece or a pair's first.
        let pool = self.times.as_mut().filter(|_| who == 0).map(|t| *t.pool.get_or_insert_with(|| self.gpu.stamps(3 * self.layers as u32 + 2)));
        let stamp = |m: &Qwen4, index: usize| {
            if let Some(pool) = pool {
                let mut enc = m.gpu.device.create_command_encoder(&Default::default());
                m.gpu.stamp(&mut enc, pool, index as u32, (index == 0).then_some(3 * m.layers as u32 + 2));
                m.gpu.queue.submit([enc.finish()]);
            }
        };
        stamp(self, 2 * l);
        laps[8] += self.grouped(who, l, count, picks, &hot, false) as f64;
        stamp(self, 2 * l + 1);
        self.stats.gpu += since.elapsed().as_secs_f64();
        laps[2] += since.elapsed().as_secs_f64();
        let mut sent = vec![false; experts];
        if self.grouped.slots == 0 {
            return Ok((sent, vec![]));
        }
        let mut rest: Vec<usize> = (0..experts).filter(|&e| uses[e] >= self.scratch_from.max(1) && self.slot[l * experts + e] == NONE).collect();
        rest.sort_by_key(|&e| (std::cmp::Reverse(uses[e]), e));
        rest.iter().for_each(|&e| sent[e] = true);
        // By what RAM holds, a read on its way too, not by what has arrived: that follows from the
        // calls alone, and so do the order of a position's sum and its bits.
        let (there, late): (Vec<usize>, Vec<usize>) = rest.into_iter().partition(|&e| self.store.holds((l * experts + e) as u32));
        self.store.prefetch(&late.iter().map(|&e| (l * experts + e) as u32).collect::<Vec<u32>>())?;
        self.through_scratch(who, l, count, picks, &there, laps)?;
        Ok((sent, late))
    }

    /// `these` experts of layer `l` of a long piece through the scratch, as many at a time as it
    /// holds: read if RAM lacks them (waited for), packed into memory the GPU copies from, and
    /// computed there for the positions that picked them (`grouped`). A pair's second piece
    /// packs into memory of its own (`Pair::from`), so that neither waits for the other's copies.
    fn through_scratch(&mut self, who: usize, l: usize, count: usize, picks: &[u32], these: &[usize], laps: &mut [f64; 10]) -> io::Result<()> {
        if these.is_empty() {
            return Ok(()); // a piece that is not long, or a layer with none
        }
        let (experts, one) = (self.experts, self.store.expert_bytes());
        for round in these.chunks(self.grouped.slots.max(1)) {
            let ids: Vec<u32> = round.iter().map(|&e| (l * experts + e) as u32).collect();
            let t0 = Instant::now();
            self.store.get(&ids)?;
            let t1 = Instant::now();
            let (rounds, from) = match who {
                0 => (self.grouped.rounds, &self.grouped.from),
                _ => self.pair.as_ref().map(|pair| (pair.rounds, &pair.from)).expect("a pair's second piece"),
            };
            let turn = rounds % 2;
            let (from, at, copied, asked) = from[turn].clone();
            // The memory is free once the GPU has copied what it held the time before.
            if asked {
                self.gpu.wait_for_gpu(copied);
            }
            self.gpu.reset(copied);
            let (waited, t1) = (t1.elapsed().as_secs_f64(), Instant::now());
            // Safety: `from` holds as many experts as the scratch, is mapped for the program's
            // life, and the GPU reads it only in the copy below, waited for before the next use.
            pack(&self.store, &ids, unsafe { std::slice::from_raw_parts_mut(at, ids.len() * one) });
            let t2 = Instant::now();
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            enc.copy_buffer_to_buffer(&from, 0, &self.grouped.to, 0, (ids.len() * one) as u64);
            self.gpu.signal_cpu(&mut enc, copied);
            self.gpu.queue.submit([enc.finish()]);
            match who {
                0 => {
                    let g = &mut self.grouped;
                    (g.from[turn].3, g.rounds) = (true, g.rounds + 1);
                }
                _ => {
                    let pair = self.pair.as_mut().expect("a pair's second piece");
                    (pair.from[turn].3, pair.rounds) = (true, pair.rounds + 1);
                }
            }
            let places: Vec<(usize, u32)> = round.iter().enumerate().map(|(i, &e)| (e, i as u32)).collect();
            self.grouped(who, l, count, picks, &places, true);
            self.stats.ssd += (t1 - t0).as_secs_f64() - waited;
            self.stats.gpu += waited;
            self.stats.cpu_experts += t1.elapsed().as_secs_f64();
            (laps[3], laps[9], laps[4], laps[5]) = (laps[3] + (t1 - t0).as_secs_f64() - waited, laps[9] + waited, laps[4] + (t2 - t1).as_secs_f64(), laps[5] + t2.elapsed().as_secs_f64());
        }
        Ok(())
    }

    /// `these` experts of layer `l` for the positions of a long piece that picked them, on the
    /// GPU (k::experts_many, kquant_kernels::experts_many): each (expert, where its weights are:
    /// its slot in the layer's VRAM buffer, or with `scratch` its place there) is read once for up
    /// to `column` of its (position, pick) pairs, `room` pairs at a time, and each position's
    /// weighted sum of them is added to its sum of experts, in the order of its picks. A pair's
    /// numbers are its own, however the pairs are grouped; a position's sum still follows which
    /// of its experts the GPU computes, and in which of these calls, unless its pairs are all in
    /// one (`whole`): then VRAM's experts give a position by expert the bits they give it by
    /// position (kquant_kernels.rs, the test `experts_for_a_run_alone_and_by_expert`).
    fn grouped(&self, who: usize, l: usize, count: usize, picks: &[u32], these: &[(usize, u32)], scratch: bool) -> usize {
        let (used, g) = (self.used, &self.grouped);
        let mut place = vec![NONE; self.experts];
        these.iter().for_each(|&(e, at)| place[e] = at);
        // Every pair of theirs: (where its expert is, its position, which of the position's picks),
        // in rounds of at most `room`, each by expert, then by position: of `room` pairs whatever
        // their positions, or with `whole` of whole positions, in their order.
        let mut pairs: Vec<(u32, usize, usize)> = vec![];
        for t in 0..count {
            let row = &picks[t * 3 * used..][..used];
            pairs.extend((0..used).filter(|&j| row[j] != NONE && place[row[j] as usize] != NONE).map(|j| (place[row[j] as usize], t, j)));
        }
        let total = pairs.len();
        let rounds: Vec<Vec<(u32, usize, usize)>> = match g.whole {
            true => {
                let (mut rounds, mut start) = (vec![], 0);
                while start < pairs.len() {
                    let mut end = (start + g.room).min(pairs.len());
                    while end < pairs.len() && end > start && pairs[end].1 == pairs[end - 1].1 {
                        end -= 1; // back to the first pair of the position the room ends in
                    }
                    let mut round = pairs[start..end].to_vec();
                    round.sort_by_key(|pair| pair.0);
                    (rounds.push(round), start = end);
                }
                rounds
            }
            false => {
                pairs.sort_by_key(|pair| pair.0);
                pairs.chunks(g.room).map(|chunk| chunk.to_vec()).collect()
            }
        };
        // A pair's second piece's own: its h′ and its picks' weights.
        let (binds, sum) = match (who, self.pair.as_ref()) {
            (0, _) | (_, None) => (if scratch { &g.scratch[l] } else { &g.hot[l] }, &g.sum),
            (_, Some(pair)) => (if scratch { &pair.scratch[l] } else { &pair.hot[l] }, &pair.sum),
        };
        for chunk in &rounds {
            let (mut columns, mut take, mut first) = (vec![], vec![NONE; count * used], 0);
            for expert in chunk.chunk_by(|a, b| a.0 == b.0) {
                for start in (0..expert.len()).step_by(g.column) {
                    columns.extend([expert[0].0 * g.unit, (first + start) as u32, (expert.len() - start).min(g.column) as u32, 0]);
                }
                first += expert.len();
            }
            chunk.iter().enumerate().for_each(|(pair, &(_, t, j))| take[t * used + j] = pair as u32);
            let xrow: Vec<u32> = chunk.iter().map(|pair| pair.1 as u32).collect();
            self.gpu.queue.write_buffer(&g.columns, 0, &slot_bytes(&columns));
            self.gpu.queue.write_buffer(&g.xrow, 0, &slot_bytes(&xrow));
            self.gpu.queue.write_buffer(&g.take, 0, &slot_bytes(&take));
            let mut enc = self.gpu.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                let mut run = |kernel: usize, bind: &BindGroup, x: usize, [y, z]: [u32; 2]| {
                    pass.set_pipeline(&self.pipes[kernel]);
                    pass.set_bind_group(0, bind, &[]);
                    pass.dispatch_workgroups(x as u32, y, z);
                };
                let columns = columns.len() / 4;
                run(g.parts[l][0], &binds[0], columns, g.tiles[0]);
                run(g.parts[l][1], &binds[1], columns, g.tiles[0]);
                run(g.kernels[3], &g.act, self.store.ff / 64, [chunk.len() as u32, 1]);
                run(g.parts[l][2], &binds[2], columns, g.tiles[1]);
                run(g.kernels[4], sum, self.d / 64, [count as u32, 1]);
            }
            self.gpu.queue.submit([enc.finish()]);
        }
        total
    }

    /// The CPU's part of a batch's layer `l`: the picked experts VRAM does not hold, each read
    /// from RAM once for all the positions that picked it (cpu::experts_many, which gives each
    /// what cpu::experts gives it alone), and their weighted sums per position in the order of
    /// the picks, as a step adds them. First those RAM holds, while the SSD reads the others
    /// and then `ahead` (the next layer's), then the others CHUNK at a time as they arrive.
    /// Returns the experts it computed, for `settle`.
    #[allow(clippy::too_many_arguments)]
    fn cpu_layer(&mut self, l: usize, x: &[f32], picks: &[u32], count: usize, ahead: &[u32], sent: &[bool], sums: &mut [f32]) -> io::Result<Vec<u32>> {
        let (d, used, experts) = (self.d, self.used, self.experts);
        let t1 = Instant::now();
        // The experts, those RAM holds and then those it lacks, each in the order first picked,
        // each with its positions; and every (position, pick) the CPU computes: its expert's
        // job, its place there, its weight.
        let (mut ids, mut seen): (Vec<u32>, _) = (vec![], vec![false; experts]);
        for t in 0..count {
            for &e in &picks[t * 3 * used..][..used] {
                let id = (l * experts + e as usize) as u32;
                let gone = sent.get(e as usize).is_some_and(|&s| s); // the GPU computes it from the scratch
                if self.slot[id as usize] == NONE && !gone && !std::mem::replace(&mut seen[e as usize], true) {
                    ids.push(id);
                }
            }
        }
        ids.sort_by_key(|&id| !self.store.holds(id)); // stable: each kind stays in the order first picked
        let held = ids.iter().filter(|&&id| self.store.holds(id)).count();
        let mut job_of = vec![usize::MAX; experts];
        ids.iter().enumerate().for_each(|(k, &id)| job_of[id as usize % experts] = k);
        let mut jobs: Vec<(u32, Vec<usize>)> = ids.iter().map(|&id| (id, vec![])).collect();
        let mut pairs = vec![];
        for t in 0..count {
            let row = &picks[t * 3 * used..][..3 * used];
            for j in 0..used {
                let k = job_of[row[j] as usize];
                if k == usize::MAX {
                    match sent.get(row[j] as usize) {
                        Some(true) => self.stats.from_ram += 1,
                        _ => self.stats.from_vram += 1,
                    }
                    continue;
                }
                pairs.push((t, k, jobs[k].1.len(), f32::from_bits(row[used + j])));
                jobs[k].1.push(t);
            }
        }
        let late = self.store.late;
        let mut ssd = Instant::now();
        self.store.get(&ids[..held])?;
        self.store.prefetch(&ids[held..])?;
        self.store.prefetch(ahead)?;
        let mut waited = ssd.elapsed();
        let groups: Vec<std::ops::Range<usize>> = std::iter::once(0..held).chain((held..ids.len()).step_by(CHUNK).map(|s| s..(s + CHUNK).min(ids.len()))).collect();
        if self.many.len() < groups.len() {
            self.many.resize_with(groups.len(), Default::default);
        }
        for (g, range) in groups.iter().enumerate() {
            if g > 0 {
                ssd = Instant::now();
                self.store.get(&ids[range.clone()])?;
                waited += ssd.elapsed();
            }
            cpu::experts_many(&self.store, &jobs[range.clone()], x, &mut self.many[g]);
        }
        // Each position's sum in the order of its picks, as a step adds them: a pair's output is
        // in its group's results, after those of the group's experts before its own.
        let mut place = vec![(0, 0); jobs.len()];
        for (g, range) in groups.iter().enumerate() {
            range.clone().fold(0, |at, k| {
                place[k] = (g, at);
                at + jobs[k].1.len()
            });
        }
        sums.fill(0.0);
        for &(t, k, i, w) in &pairs {
            let (g, first) = place[k];
            let out = &self.many[g].out[(first + i) * d..][..d];
            for (sum, o) in sums[t * d..][..d].iter_mut().zip(out) {
                *sum += w * o;
            }
        }
        let s = &mut self.stats;
        s.ssd += waited.as_secs_f64();
        s.cpu_experts += (t1.elapsed() - waited).as_secs_f64();
        s.from_ram += pairs.iter().filter(|p| p.1 < held).count();
        s.from_ssd += pairs.iter().filter(|p| p.1 >= held).count();
        s.late += self.store.late - late;
        Ok(ids)
    }
}
