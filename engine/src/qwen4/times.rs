//! Where the time goes: a token's parts with KEYHOLE_TIMES (`Times`), the GPU's memory with
//! KEYHOLE_BUDGET (`Watch`), and the GPU's runs timed alone (`time_gpu`).

use super::*;

/// With KEYHOLE_TIMES set, where a step's time goes, on the GPU's clock (timestamps between a
/// layer's parts) and on the CPU's: sums over the tokens stepped, which `run` prints (`report`).
#[derive(Default)]
pub(super) struct Times {
    pub(super) pool: Option<vk::QueryPool>,
    pub(super) split_pool: Option<vk::QueryPool>, // a checking run in halves: seven places a layer (`encode_split`)
    /// Checking runs in halves, seconds: on the GPU's clock A up to its router, the wait for the
    /// mask, A's picks and hand-off, B's join, B, both halves' experts, A's join; on the CPU's,
    /// idle until A's picks, A's part, idle until B's picks, B's part; and the runs.
    pub(super) halves: [f64; 12],
    pub(super) tokens: usize,
    /// Seconds on the GPU: a layer up to its picks; its shared expert and VRAM experts; idle
    /// until the CPU's sum is there; the output.
    pub(super) gpu: [f64; 4],
    /// Seconds on the CPU: encoding and submitting; idle until the picks; asking the store; the
    /// experts that are there; waiting for reads; the experts read, the sum and the event.
    pub(super) cpu: [f64; 6],
    pub(super) late: usize,             // layers whose picks were there before the CPU looked for them
    pub(super) copying: f64,            // of the idle until the picks, seconds putting the moves' leavers into RAM from `back`
    pub(super) moving: f64,             // seconds of the CPU making the steps' moves (`trade`)
    pub(super) passes: Vec<(f64, f64)>, // every layer of every token: its VRAM experts, the seconds of its shared and VRAM experts
    pub(super) calls: Vec<(f64, f64)>,  // the same on the CPU: the experts that were there, the seconds computing them
    /// Seconds on the CPU around a run's layers: outside the engine (the caller, between one
    /// `step` or `write` and the next); the tokens' rows from the SSD (asking for them, and the
    /// wait for the n-gram rows where the layer before theirs ends); the read-ahead; from
    /// there to the first layer's submission; from that to the end of the last layer's part
    /// (the layers); then, the moves made, until the logits are in RAM; copying them out.
    pub(super) around: [f64; 7],
    pub(super) left: Option<Instant>, // when the engine last returned to its caller
    /// The last of `cpu` in its parts: the experts read meanwhile; the positions' sums; asking
    /// for the admitted; the next layer's mask; the sums copied out and the event.
    pub(super) last: [f64; 5],
    /// Writing with the head: its draft steps on the GPU's clock, in seconds, and how many;
    /// and the passes by the positions of their checking run (`Qwen4::write`).
    pub(super) head_pool: Option<vk::QueryPool>,
    pub(super) head: [f64; 2],
    /// A pass's drafting (`Qwen4::drafts`), seconds: planning the moves; the waits for the first
    /// draft step, the second and the later ones; the wait for the moves' packer; the checking
    /// run's wait for the copy engine (`Qwen4::copied`); and the passes.
    pub(super) drafting: [f64; 7],
    pub(super) laps: [Lap; SHORT + 1],
    /// A batch's piece on the GPU's clock: four places a layer, where it starts, where its
    /// picks are done, where its shared and VRAM experts start and where they end (`piece`).
    pub(super) piece_pool: Option<vk::QueryPool>,
    /// The cache warm-up's reads (`WarmUp::tally`): MiB read, reads the CPU's word stopped,
    /// reads, the watcher's looks at the word, MiB the stopped ones read.
    pub(super) warm: [f64; 5],
}

/// The passes whose checking run had as many positions, in sums: how many, the tokens they
/// wrote, their seconds in all and of them the drafting's, the caller's picks' and the taking
/// back's, and of `Times`' sums their part.
#[derive(Default, Clone, Copy)]
pub(super) struct Lap {
    pub(super) passes: usize,
    pub(super) kept: usize,
    pub(super) whole: f64,
    pub(super) drafting: f64,
    pub(super) picking: f64,
    pub(super) back: f64,
    pub(super) gpu: [f64; 4],
    pub(super) cpu: [f64; 6],
    pub(super) head: [f64; 2],
    pub(super) around: [f64; 7],
    pub(super) moving: f64,
}

impl Times {
    /// y = a + b x by least squares, as (a, b).
    fn fit(samples: &[(f64, f64)]) -> (f64, f64) {
        let n = samples.len().max(1) as f64;
        let (sx, sy) = samples.iter().fold((0.0, 0.0), |(sx, sy), &(x, y)| (sx + x, sy + y));
        let (sxx, sxy) = samples.iter().fold((0.0, 0.0), |(sxx, sxy), &(x, y)| (sxx + (x - sx / n) * (x - sx / n), sxy + (x - sx / n) * (y - sy / n)));
        let b = if sxx > 0.0 { sxy / sxx } else { 0.0 };
        (sy / n - b * sx / n, b)
    }

    pub(super) fn report(&self, layers: usize) {
        let ms = |s: f64| 1e3 * s / self.tokens.max(1) as f64;
        let ((pass, expert), (call, cpu_expert)) = (Times::fit(&self.passes), Times::fit(&self.calls));
        let [up, vram, idle, output] = self.gpu.map(ms);
        println!("  on the GPU's clock, ms a token: the layers up to their picks {up:.2}, their shared and VRAM experts {vram:.2} ({:.0} us a layer and {:.1} us a VRAM expert), idle until the CPU's sums {idle:.2}, the output {output:.2}: {:.2}", pass * 1e6, expert * 1e6, up + vram + idle + output);
        let [mib, stopped, reads, looks, stopped_mib] = self.warm;
        if reads > 0.0 {
            println!("    of the idle, the cache warm-up's reads of the next layer's weights: {:.1} MiB a layer; the CPU's word stopped {:.0}% of them, those after {:.1} MiB; the watcher looked at the word {:.0} times a read", mib / reads, 1e2 * stopped / reads, stopped_mib / stopped.max(1.0), looks / reads);
        }
        let [encode, wait, ask, there, reads, rest] = self.cpu.map(ms);
        println!("  on the CPU's clock, ms a token: encoding and submitting {encode:.2}, idle until the picks {wait:.2} (the picks of {:.1} of {layers} layers were there first; {:.2} of it putting the moves' leavers into RAM from VRAM's copies), asking the store {ask:.2}, the experts that are there {there:.2} ({:.0} us a call and {:.1} us an expert), waiting for reads {reads:.2}, the experts read, the sum and the event {rest:.2}, the moves {:.2}", self.late as f64 / self.tokens.max(1) as f64, ms(self.copying), call * 1e6, cpu_expert * 1e6, ms(self.moving));
        let around = |[outside, rows, ahead, first, run, logits, copy]: [f64; 7], moving: f64| format!("outside the engine {outside:.2}, the rows {rows:.2}, the read-ahead {ahead:.2}, to the first submission {first:.2}, the layers {run:.2}, the moves {moving:.2}, then until the logits are in RAM {logits:.2}, copying them out {copy:.2}: {:.2}", outside + rows + ahead + first + run + moving + logits + copy);
        let [read, sums, admits, mask, event] = self.last.map(ms);
        println!("    the last of those: the experts read meanwhile {read:.2}, the positions' sums {sums:.2}, asking for the admitted {admits:.2}, the next layer's mask {mask:.2}, the sums copied out and the event {event:.2}");
        if self.halves[11] > 0.0 {
            let h = self.halves.map(|s| 1e3 * s / self.halves[11]);
            println!("  {:.0} checking runs in halves, ms a run: on the GPU's clock A up to its router {:.2}, the wait for the mask {:.2}, A's picks and hand-off {:.2}, B's join {:.2}, B {:.2}, both halves' experts {:.2}, A's join {:.2}; on the CPU's, idle until A's picks {:.2}, A's part {:.2}, idle until B's picks {:.2}, B's part {:.2}", self.halves[11], h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], h[8], h[9], h[10]);
        }
        println!("  around the layers, ms a token on the CPU's clock: {}", around(self.around.map(ms), ms(self.moving)));
        if self.drafting[6] > 0.0 {
            let d = self.drafting.map(|s| 1e3 * s / self.drafting[6]);
            println!("  drafting, ms a pass: planning the moves {:.2}; waiting for the first draft step {:.2}, the second {:.2}, the later ones {:.2}; for the moves' packer {:.2}; the checking run's wait for the copy engine {:.2} ({:.0} passes)", d[0], d[1], d[2], d[3], d[4], d[5], self.drafting[6]);
        }
        // Written with the head: a token above is a position run, kept or not. A pass by the positions it checked, ms a pass.
        for (positions, lap) in self.laps.iter().enumerate().filter(|(_, lap)| lap.passes > 0) {
            let ms = |s: f64| 1e3 * s / lap.passes as f64;
            let ([up, vram, idle, output], [encode, wait, ask, there, reads, rest]) = (lap.gpu.map(ms), lap.cpu.map(ms));
            println!("  {} passes that checked {positions} positions wrote {:.2} tokens a pass in {:.1} ms: drafting {:.2} ({:.2} steps of the head, {:.2} ms a step on the GPU's clock); on the GPU's clock the layers up to their picks {up:.2}, their shared and VRAM experts {vram:.2}, idle until the CPU's sums {idle:.2}, the output {output:.2}; on the CPU's, encoding and submitting {encode:.2}, idle until the picks {wait:.2}, asking the store {ask:.2}, the experts that are there {there:.2}, waiting for reads {reads:.2}, the rest {rest:.2}", lap.passes, lap.kept as f64 / lap.passes as f64, ms(lap.whole), ms(lap.drafting), lap.head[1] / lap.passes as f64, 1e3 * lap.head[0] / lap.head[1].max(1.0));
            println!("    around its layers, ms a pass: {}; the caller's picks {:.2}, taking back and the moves {:.2}", around(lap.around.map(ms), ms(lap.moving)), ms(lap.picking), ms(lap.back));
        }
    }

    /// The engine is entered from its caller: the time since it last returned was the caller's.
    pub(super) fn enter(&mut self) {
        if let Some(left) = self.left.take() {
            self.around[0] += left.elapsed().as_secs_f64();
        }
    }
}

/// With KEYHOLE_BUDGET set, once a second at the end of a written token (`watched`), a line of
/// what the driver says of this process's GPU memory (VK_EXT_memory_budget: its budget of VRAM,
/// its use, and what of it is in RAM) and of the tokens written since the line before: how
/// many, the longest, and a token's parts. The line starts with the time of day in seconds since
/// 1970, so that it can be put beside Windows' counters (`vramtake`).
pub(super) struct Watch {
    pub(super) since: Instant,
    pub(super) last: Instant, // when the last token ended
    pub(super) tokens: usize,
    pub(super) longest: f64,
    pub(super) parts: [f64; 3], // stats.gpu, ssd and cpu_experts at the line before
    pub(super) clock: [f64; 2], // with KEYHOLE_TIMES: the GPU's clock at the line before, working and idle
}

impl Qwen4 {
    /// With KEYHOLE_BUDGET (`Watch`): counts `tokens` written by a call that began at `began`,
    /// and once a second says so. The first line of a reply counts from the token before it.
    pub(super) fn watched(&mut self, tokens: usize, began: Instant) {
        let Some(w) = &mut self.watch else { return };
        let now = Instant::now();
        if now.duration_since(w.last).as_secs_f64() > 5.0 {
            w.since = began; // a prompt or a pause came between: the seconds start with this call
        }
        w.longest = w.longest.max(now.duration_since(began).as_secs_f64());
        (w.last, w.tokens) = (now, w.tokens + tokens);
        let seconds = now.duration_since(w.since).as_secs_f64();
        if seconds < 1.0 {
            return;
        }
        let s = &self.stats;
        let parts = [s.gpu, s.ssd, s.cpu_experts];
        let ms = |i: usize| 1e3 * (parts[i] - w.parts[i]) / w.tokens.max(1) as f64;
        let clock = self.times.as_ref().map(|t| [t.gpu[0] + t.gpu[1] + t.gpu[3], t.gpu[2]]);
        let on_clock = clock.map_or(String::new(), |c| format!("; on the GPU's clock {:.1} ms working, {:.1} idle", 1e3 * (c[0] - w.clock[0]) / w.tokens.max(1) as f64, 1e3 * (c[1] - w.clock[1]) / w.tokens.max(1) as f64));
        let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
        let gb = |b: u64| b as f64 / 1e9;
        let memory = self.gpu.heaps().map_or("the driver reports no budget".to_string(), |[budget, used, ram]| format!("budget {:.3} GB, used {:.3}, in RAM {:.3}", gb(budget), gb(used), gb(ram)));
        eprintln!(
            "budget at {unix:.3}: pid {}; {memory}; {} tokens in {seconds:.2} s, {:.1} tok/s, the longest {:.3} s; a token {:.1} ms GPU, {:.1} SSD, {:.1} CPU{on_clock}",
            std::process::id(),
            w.tokens,
            w.tokens as f64 / seconds,
            w.longest,
            ms(0),
            ms(1),
            ms(2)
        );
        (w.since, w.tokens, w.longest, w.parts) = (now, 0, 0.0, parts);
        w.clock = clock.unwrap_or_default();
    }

    /// The GPU's part of a run of `count` positions from `pos` alone: every layer's runs (and
    /// for one position the output) in one submission with no hand-off, `runs` times; then each
    /// kind of run alone. Prints the milliseconds a position, and for the products the weights
    /// read and their GB/s. The state it leaves is meaningless: `reset` after.
    pub fn time_gpu(&mut self, pos: usize, count: usize, runs: usize) {
        self.make_room(pos + count).expect("making room for the run's keys");
        self.lend_out(count).expect("taking the rows' whole room for the run");
        assert!(self.has_room(pos + count) && count <= self.rows_room(), "a run of {count} at position {pos} without room for its keys or its rows");
        self.gpu.queue.write_buffer(&self.params, 0, &k::pos(pos, count));
        let output = if count == 1 { &self.output[..] } else { &[] };
        let all: Vec<&Job> = self.layer.iter().flat_map(|l| l.mixer.iter().chain(&l.rest).chain(&l.vram)).chain(output).collect();
        let time = |jobs: &[&Job]| {
            let t0 = Instant::now();
            for _ in 0..runs {
                let mut enc = self.gpu.device.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    for j in jobs {
                        dispatch(&mut pass, &self.pipes, std::slice::from_ref(*j), count);
                    }
                }
                self.gpu.queue.submit([enc.finish()]);
            }
            self.gpu.wait();
            t0.elapsed().as_secs_f64() / (runs * count) as f64
        };
        time(&all); // the first runs compile and page in
        let whole = time(&all);
        println!("the GPU's part of a run of {count} from position {pos} alone: {} runs, {:.2} ms a position", all.len(), whole * 1e3);
        let mut kinds = self.kinds.clone();
        (kinds.sort(), kinds.dedup());
        for kind in kinds {
            let these: Vec<&Job> = all.iter().filter(|j| self.kinds[j.kernel] == kind).copied().collect();
            let (t, bytes) = (time(&these), these.iter().map(|j| j.bytes).sum::<u64>() as f64);
            let weights = if kind.ends_with("products") || kind == "router" { format!(", {:.3} GB of weights at {:.0} GB/s", bytes / 1e9, bytes / t / 1e9) } else { String::new() };
            println!("  {kind}: {} runs, {:.2} ms{weights}", these.len(), t * 1e3);
        }
        // And each pipeline, the products by their shape.
        for p in 0..self.pipes.len() {
            let these: Vec<&Job> = all.iter().filter(|j| j.kernel == p).copied().collect();
            if these.is_empty() || !self.kinds[p].ends_with("products") {
                continue;
            }
            let (t, bytes) = (time(&these), these.iter().map(|j| j.bytes).sum::<u64>() as f64);
            println!("    {} {}: {} runs, {:.3} ms, {:.0} GB/s", self.kinds[p], self.labels[p], these.len(), t * 1e3, bytes / t / 1e9);
        }
    }
}
