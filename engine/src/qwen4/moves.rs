//! The moves: experts that trade places between RAM and VRAM as the tokens use them.

use super::*;

/// A call of `trade` settled but for its packing and its GPU commands (`Qwen4::trade_plan`):
/// where the matrices of the ones that come are in RAM, three each, as (address, bytes), and
/// each one's place in `moved_host`; and the copies in order, each (layer, slot, place).
///
/// `pack`'s safety: the sources stay as they are until it returns. RAM let go of the experts
/// they hold, and fills such slots first, but nothing fills a slot before `send_back`, which
/// comes after `trade_apply`, and so after the packing; every place is its own.
pub(super) struct TradePlan {
    sources: Vec<(usize, usize)>,
    places: Vec<usize>,
    copies: Vec<(usize, u32, usize)>,
    counts: bool, // moves were made (not `still`): the call counts as the CPU's time
    took: f64,    // seconds of the plan
    matrix: usize,
    head: usize,
    body: usize,
    kinds: Vec<[crate::kquants::Kq; 3]>, // of K-quants, each one's packings (`pack_from`); empty otherwise
    cols: usize,
    ff: usize,
}

/// The moves' buffers as the copy engine takes them (`Gpu::dma`): each layer's experts in VRAM
/// (the shared buffer or the rows' block its experts are in), `moved_host`, and `back`'s memory.
/// And where the CPU writes VRAM (Resizable BAR, `Gpu::vram_mapped`), the address of each layer's
/// buffer of experts in the CPU's view, for a pass's moves to be packed straight into their slots;
/// empty otherwise (KEYHOLE_BAR=0, the rows' block lent, or no such memory).
pub(super) struct Copier {
    pub(super) hot: Vec<vk::Buffer>,
    pub(super) moved: vk::Buffer,
    pub(super) back: Option<vk::Buffer>,
    pub(super) at: Vec<usize>,
}

/// Copies for the copy engine (`gpu::Dma::copy`), each (from, its byte, to, its byte, bytes).
pub(super) type Regions = Vec<(vk::Buffer, u64, vk::Buffer, u64, u64)>;

/// Moves a chunk has (`Qwen4::moves_dma`): packed into RAM, its copies into VRAM go once it is
/// packed, the first some 0.7 ms after the planning where all of them waited for the whole packing
/// (3 to 4 ms); packed into VRAM, it is packed once the ones it replaces are copied out.
const CHUNK: usize = 7;

/// A chunk of a plan's moves (`Qwen4::moves_dma`): the moves; packed into `moved_host`
/// (`TradePlan::pack_part`), their copies into VRAM, for the copy engine; or packed into VRAM
/// (`TradePlan::pack_into`), the places of their slots in the CPU's view, and the copies out of
/// those slots to wait for first, where the ones that leave go into `back`.
pub(super) struct Chunk {
    pub(super) moves: std::ops::Range<usize>,
    pub(super) regions: Regions,
    pub(super) places: Vec<usize>,
    pub(super) out: Option<crate::gpu::Copying>,
}

impl TradePlan {
    /// The packings of the moves `moves`, of K-quants (`pack_from`).
    fn kq(&self, moves: std::ops::Range<usize>) -> super::Kinds<'_> {
        (!self.kinds.is_empty()).then(|| (&self.kinds[moves], self.cols, self.ff))
    }

    /// Packs the ones that come into their places (`pack_from`), on whatever thread calls it.
    ///
    /// Safety: as the type says.
    pub(super) unsafe fn pack(&self) {
        if !self.places.is_empty() {
            pack_from(&self.sources, &self.places, self.matrix, self.head, self.body, self.kq(0..self.places.len()));
        }
    }

    /// `pack` of the moves `moves` alone: a chunk of `Qwen4::moves_dma`'s.
    ///
    /// Safety: as the type says.
    pub(super) unsafe fn pack_part(&self, moves: std::ops::Range<usize>) {
        if !self.places.is_empty() {
            pack_from(&self.sources[3 * moves.start..3 * moves.end], &self.places[moves.clone()], self.matrix, self.head, self.body, self.kq(moves));
        }
    }

    /// `pack_part` into `places`, each an expert's slot in VRAM as the CPU sees it (`Copier::at`),
    /// instead of `moved_host`: a chunk of `Qwen4::moves_dma`'s packed straight into its slots.
    ///
    /// Safety: as the type says; and nothing reads or writes the slots until the caller is done,
    /// the copies out of them included.
    pub(super) unsafe fn pack_into(&self, moves: std::ops::Range<usize>, places: &[usize]) {
        pack_from(&self.sources[3 * moves.start..3 * moves.end], places, self.matrix, self.head, self.body, self.kq(moves));
    }
}

impl Qwen4 {
    /// `moves_made`, its packing left to the caller and its GPU part to `moves_apply`: for a
    /// pass's first draft step, while a thread of its own packs them (`drafts`). None if no
    /// moves are due.
    pub(super) fn moves_planned(&mut self) -> io::Result<Option<TradePlan>> {
        if self.moves_due == 0 {
            return Ok(None);
        }
        let kept = std::mem::take(&mut self.moves_due);
        let plan = self.trade_plan(true)?;
        (0..kept).for_each(|_| self.store.token());
        Ok(Some(plan))
    }

    /// `moves_planned`'s plan counted, once it is packed and submitted (`trade_commands`):
    /// `waited` the seconds the caller waited for that.
    pub(super) fn moves_counted(&mut self, plan: &TradePlan, waited: f64) {
        let moving = self.trade_counted(plan, waited);
        if let Some(t) = &mut self.times {
            t.moving += moving;
        }
    }

    /// The moves and RAM's count of the positions a checking run kept (`take_back`), left to be
    /// made while the next pass's first draft step runs on the GPU, where a step makes its own
    /// while its output does (`step_inner`); or first thing in the next run of the model, if
    /// that comes first. Up to two moves a position, each packed from RAM at some 0.13 ms of the
    /// CPU: in the pass itself they kept the GPU idle about a millisecond a pass of four.
    pub(super) fn moves_made(&mut self) -> io::Result<()> {
        if self.moves_due == 0 {
            return Ok(());
        }
        let kept = std::mem::take(&mut self.moves_due);
        let moving = self.trade(true)?;
        (0..kept).for_each(|_| self.store.token());
        if let Some(t) = &mut self.times {
            t.moving += moving;
        }
        Ok(())
    }

    /// Counts a recorded routing's tokens as written ones: for a warm-up recorded from what the
    /// model wrote (`run --learn-written`), so that a session's first prompt already leaves
    /// those experts their places in VRAM.
    pub fn written_from(&mut self, warm: &Trace) {
        for t in 0..warm.tokens {
            for l in 0..warm.layers {
                warm.ids(t, l).for_each(|id| (self.written[id as usize], self.seeded[id as usize]) = (self.written[id as usize] + 1, self.seeded[id as usize] + 1));
            }
        }
    }

    /// A step's moves, once its layers are done and while the GPU computes the output: counts the
    /// token's picks as used (`recent`) and trades up to `moves` experts between RAM and VRAM
    /// (tiers::trades): in the layers where it gains most, the pick
    /// of this token in RAM that was used most lately takes the place of the layer's VRAM expert
    /// used least lately, if it leads by more than tiers' lead. The one that leaves VRAM takes
    /// the other's place in RAM once the next run's rows are asked for (`left`): from the copy
    /// the GPU makes of it into `back` before the other takes its slot, or read. Nothing moves
    /// with `still`. A prompt's short run moves as an exact step does, never waiting too:
    /// `batch` runs it exact, as it runs a piece, whose own moves are many. With `each`, a
    /// pass's positions that stay (`take_back`): each moves as the step it stands for would,
    /// one after another, by its own picks, so that a pass of four tokens moves what four steps
    /// move. Returns the seconds it took, counted as the CPU's.
    pub(super) fn trade(&mut self, each: bool) -> io::Result<f64> {
        let plan = self.trade_plan(each)?;
        let t0 = Instant::now();
        // Safety: as `TradePlan` says.
        unsafe { plan.pack() };
        if let Some(commands) = self.trade_commands(&plan) {
            self.gpu.queue.submit([commands]);
        }
        Ok(self.trade_counted(&plan, t0.elapsed().as_secs_f64()))
    }

    /// `trade` but for its packing and its GPU commands, which `TradePlan::pack` and
    /// `trade_apply` make: what moves where is settled, in the CPU's tables and the GPU's (the
    /// tables reach the GPU with its next submission), and RAM has let go of the ones that come.
    /// Their bytes stay in their slots of RAM until RAM is next filled (`send_back`), which comes
    /// after `trade_apply`. Of K-quants too: each by its packings (`pack_from`). Packed here, as
    /// they were before, a pass's moves of UD-Q4_K_M (docs/quants.md) took its drafting 0.1 to 0.6 ms
    /// a pass more than the IQ4_NL-experts file's.
    pub(super) fn trade_plan(&mut self, each: bool) -> io::Result<TradePlan> {
        let t0 = Instant::now();
        let (experts, layers) = (self.experts, self.layers);
        // [position][layer][used] -> each position's experts, by their numbers among all layers'.
        let picks: Vec<Vec<u32>> = self.routed.chunks(layers * self.used).map(|token| token.chunks(self.used).enumerate().flat_map(|(l, row)| row.iter().filter(|&&e| e != NONE).map(move |&e| (l * experts) as u32 + e)).collect()).collect();
        let moves = if self.moves == BY_MODE { MOVES[self.no_wait as usize] } else { self.moves };
        let (matrix, head, body) = (self.store.matrix_bytes(), self.store.format.head(), self.store.format.body());
        let mut plan = TradePlan { sources: vec![], places: vec![], copies: vec![], counts: !self.still && moves != 0, took: 0.0, matrix, head, body, kinds: vec![], cols: self.store.cols, ff: self.store.ff };
        let mut moved = 0; // by this call: each mover has a place of its own in the memory they go through
        for group in picks.chunks(if each { 1 } else { picks.len().max(1) }) {
            group.iter().for_each(|token| self.recent.token(token.iter().copied()));
            if self.still || moves == 0 {
                continue;
            }
            let picks = group.concat();
            let up: Vec<u32> = picks.iter().copied().filter(|&id| self.slot[id as usize] == NONE && self.store.holds(id)).collect();
            let down: Vec<u32> = (0..self.slot.len() as u32).filter(|&id| self.slot[id as usize] != NONE).collect();
            let pairs = tiers::trades(&self.recent, &up, &down, experts, moves.min(self.moved_room - moved));
            if !pairs.is_empty() {
                // Each one that comes is packed from RAM straight into memory the GPU copies from, and
                // copied into the slot of the one that leaves behind the output, between two tokens.
                let (one, ups) = (self.store.expert_bytes(), pairs.iter().map(|&(up, _)| up).collect::<Vec<u32>>());
                self.store.get(&ups)?; // all are in RAM (a read on its way is waited for); past this nothing fails
                let places: Vec<usize> = (0..ups.len()).map(|k| self.moved_out as usize + (moved + k) * one).collect();
                // Where each one's matrices are in RAM, while RAM still has them, and of K-quants their packings.
                (plan.sources.extend(pack_sources(&self.store, &ups)), plan.places.extend(places));
                if !self.store.kinds.is_empty() {
                    plan.kinds.extend(ups.iter().map(|&id| self.store.kinds[id as usize / experts]));
                }
                // `back` is free once the copies the moves before made are in RAM, and its event says when these are.
                if let Some(back) = self.back.as_ref().filter(|_| moved == 0) {
                    self.store.copy_all();
                    self.gpu.reset(back.event);
                }
                for (k, &(up, down)) in pairs.iter().enumerate() {
                    let (l, slot) = (up as usize / experts, self.slot[down as usize]);
                    plan.copies.push((l, slot, moved + k));
                    (self.slot[up as usize], self.slot[down as usize]) = (slot, NONE);
                    // Not pinned, as `give` would have it: no call since `get` could hand its slot to another,
                    // and none fills it before `send_back`.
                    self.store.give(up);
                    self.gpu.queue.write_buffer(&self.slots[l], 0, &slot_bytes(&self.slot[l * experts..][..experts]));
                }
                // The ones that left VRAM go back into the places in RAM the others left, not
                // waited for: left out of memory, each came back as a read waited for often enough to
                // cost more than the moves gain (the SSD's share of a 500-token reply 6.3% for 6.1%).
                // Not now but once the next run's rows are asked for (`left`): read from the file and
                // asked for here, eight of them held the drive while the next token read its 17 rows
                // (0.4 ms of rows became 2.2). Nor later, where the rows are taken: there they are in
                // the way of the layers' own reads (a token waited 1.51 ms for reads and 0.70 for its
                // rows; as it is, 1.09 and 0.36). From `back`, they are not the drive's at all.
                let copied = self.back.is_some();
                self.left.extend(pairs.iter().enumerate().map(|(k, &(_, down))| (down, copied.then_some(moved + k))));
                self.stats.moves += pairs.len();
                moved += pairs.len();
            }
        }
        plan.took = t0.elapsed().as_secs_f64();
        Ok(plan)
    }

    /// The GPU's part of a `trade_plan`, to be submitted once it is packed (`TradePlan::pack`),
    /// and before the next run of the model: for each move, the one that leaves, as VRAM holds
    /// it, into memory RAM takes it from (`left`), and then the one that comes into its slot;
    /// then `back`'s event, behind every copy of the call's. None if nothing moves.
    pub(super) fn trade_commands(&self, plan: &TradePlan) -> Option<wgpu::CommandBuffer> {
        if plan.copies.is_empty() {
            return None;
        }
        let one = self.store.expert_bytes() as u64;
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        for &(l, slot, k) in &plan.copies {
            if let Some(back) = &self.back {
                enc.copy_buffer_to_buffer(&self.hot[l], slot as u64 * one, &back.buffer, k as u64 * one, one);
            }
            enc.copy_buffer_to_buffer(&self.moved_host, k as u64 * one, &self.hot[l], slot as u64 * one, one);
        }
        if let Some(back) = &self.back {
            self.gpu.signal_cpu(&mut enc, back.event);
        }
        Some(enc.finish())
    }

    /// `trade_commands` on the copy engine (`copier`, `gpu::Dma`), where there is one, in chunks of
    /// CHUNK moves for the caller to pack one after another, so that the copies run while later
    /// chunks are packed. The copies of the ones that leave VRAM go into `back`, with `back`'s
    /// event behind the last of them. Where the CPU writes VRAM (`Copier::at`), each chunk's copies
    /// out are given on their own, and the caller packs the chunk straight into the slots they
    /// free once they are done (`TradePlan::pack_into`): the copy engine carries only the ones
    /// that leave. Otherwise the copies out are given at once, and the caller packs a chunk into
    /// `moved_host` (`TradePlan::pack_part`) and gives the engine its copies from there into the
    /// slots; the engine runs them all in the order it is given them, so a slot is copied out
    /// before it is filled. Until the checking run waits for them (`copied`) nothing reads the
    /// slots: a pass's draft steps touch neither the model's experts nor RAM. None without the
    /// engine, or if nothing moves.
    pub(super) fn moves_dma(&mut self, plan: &TradePlan) -> Option<Vec<Chunk>> {
        let (copier, dma) = (self.copier.as_ref()?, self.gpu.dma.as_ref()?);
        if plan.copies.is_empty() {
            return None;
        }
        let (one, count) = (self.store.expert_bytes() as u64, plan.copies.len());
        let chunks: Vec<std::ops::Range<usize>> = (0..count).step_by(CHUNK).map(|a| a..(a + CHUNK).min(count)).collect();
        let back = copier.back.zip(self.back.as_ref().map(|b| b.event));
        let out = |moves: std::ops::Range<usize>, back: vk::Buffer| -> Regions { plan.copies[moves].iter().map(|&(l, slot, k)| (copier.hot[l], slot as u64 * one, back, k as u64 * one, one)).collect() };
        // Into VRAM where the caller packs them (`plan.sources`).
        if !copier.at.is_empty() && !plan.sources.is_empty() {
            let last = chunks.len() - 1;
            let chunk = |(c, moves): (usize, std::ops::Range<usize>)| Chunk {
                // Safety: as this function says; `back`'s places are free (`trade_plan`).
                out: back.map(|(back, event)| unsafe { dma.copy(&out(moves.clone(), back), (c == last).then_some(event)) }),
                places: plan.copies[moves.clone()].iter().map(|&(l, slot, _)| copier.at[l] + slot as usize * one as usize).collect(),
                regions: vec![],
                moves,
            };
            return Some(chunks.into_iter().enumerate().map(chunk).collect());
        }
        if let Some((back, event)) = back {
            // Safety: as this function says; `back`'s places are free (`trade_plan`).
            self.copying.push(unsafe { dma.copy(&out(0..count, back), Some(event)) });
        }
        let chunk = |moves: std::ops::Range<usize>| Chunk {
            regions: plan.copies[moves.clone()].iter().map(|&(l, slot, k)| (copier.moved, k as u64 * one, copier.hot[l], slot as u64 * one, one)).collect(),
            places: vec![],
            out: None,
            moves,
        };
        Some(chunks.into_iter().map(chunk).collect())
    }

    /// Waits for the copies given to the copy engine (`moves_dma`), and has what they wrote seen by
    /// all that wgpu's queue runs after: before a run reads the slots they fill.
    pub(super) fn copied(&mut self) {
        if self.copying.is_empty() {
            return;
        }
        let (dma, t0) = (self.gpu.dma.as_ref().expect("copies given to a copy engine"), Instant::now());
        self.copying.drain(..).for_each(|work| dma.wait(work));
        if let Some(t) = &mut self.times {
            t.drafting[5] += t0.elapsed().as_secs_f64();
        }
        let mut enc = self.gpu.device.create_command_encoder(&Default::default());
        self.gpu.barrier(&mut enc);
        self.gpu.queue.submit([enc.finish()]);
    }

    /// A call of `trade` counted as the CPU's time, its plan's and `more` (the packing and the
    /// submission, or the wait for them): returns its seconds, 0 where nothing could move.
    pub(super) fn trade_counted(&mut self, plan: &TradePlan, more: f64) -> f64 {
        if !plan.counts {
            return 0.0;
        }
        let took = plan.took + more;
        self.stats.cpu_experts += took;
        took
    }

    /// Once layer `l` of a batch is computed, the scratch's experts too: the moves that waited
    /// for it (`later`: their experts are in RAM now). Then the experts the layer is done with
    /// make room first, but for those it picked most, which stay for what follows: of each layer
    /// as many as RAM holds beside two layers' experts. Of those, the ones that just
    /// left VRAM are read back, not waited for. `ids`: the experts the CPU computed; `sent`:
    /// the scratch's, the most picked of all, which count here as the CPU's do. One that a move
    /// just took into VRAM is done with RAM.
    pub(super) fn settle(&mut self, l: usize, uses: &[usize], later: &[(usize, usize)], ids: &[u32], sent: &[bool], room: bool) -> io::Result<()> {
        let (experts, layers) = (self.experts, self.layers);
        if !later.is_empty() {
            // The layer's VRAM experts read the slots these moves fill, and nothing waits for them
            // here: the moves are written through the queue (`move_up`, `write_buffer_with`), after
            // everything submitted before, behind a barrier wgpu puts between those reads and the
            // copies. So the GPU still runs the layer while the CPU packs the moves and submits what
            // comes next, where waiting for it left the card idle until the next layer was submitted
            // (a pair of the 35B's pieces of 1,024: 108.7 ms a layer, of which the GPU's clock
            // counted some 83).
            self.move_up(l, later)?;
        }
        if !room {
            return Ok(()); // a pair's first piece: RAM makes room once its second is done with the layer (pairs.rs)
        }
        let left = later.iter().map(|&(_, down)| (l * experts + down) as u32);
        let through = (0..experts).filter(|&e| sent.get(e).is_some_and(|&s| s)).map(|e| (l * experts + e) as u32);
        let mut done: Vec<u32> = ids.iter().copied().chain(left).chain(through).filter(|&id| self.slot[id as usize] == NONE).collect();
        done.sort_by_key(|&id| (std::cmp::Reverse(uses[id as usize % experts]), id));
        done.dedup(); // a pair's: an expert both pieces used comes once
        let keep = (self.store.slots.saturating_sub(2 * experts) / layers).min(done.len());
        let back: Vec<u32> = done[..keep].iter().copied().filter(|&id| !self.store.holds(id)).collect();
        self.store.prefetch(&back)?;
        self.store.age(&done[keep..]);
        Ok(())
    }

    /// Moves into VRAM in layer `l` of a batch (module documentation): of each (up, down) pair
    /// of the layer's experts, up is read into RAM if it is not there, packed over the CPU's
    /// threads and written into the slot of down. The one that came leaves RAM
    /// and the one that left leaves memory.
    pub(super) fn move_up(&mut self, l: usize, pairs: &[(usize, usize)]) -> io::Result<()> {
        const MOVES: usize = 32; // packed at a time
        if pairs.is_empty() {
            return Ok(());
        }
        let (experts, one) = (self.experts, self.store.expert_bytes());
        let ups: Vec<u32> = pairs.iter().map(|&(up, _)| (l * experts + up) as u32).collect();
        // Every read first: past it nothing fails, so that the CPU's table of where experts are
        // and the GPU's cannot come to disagree. (At most the layer's VRAM experts, and RAM
        // holds two layers'.)
        let t0 = Instant::now();
        self.store.get(&ups)?;
        let t1 = Instant::now();
        for (ups, pairs) in ups.chunks(MOVES).zip(pairs.chunks(MOVES)) {
            // Each packed over the threads straight into the memory wgpu copies it into its slot
            // from (`write_buffer_with`), where a packing of its own and a write had the main
            // thread copy it once more (some 100 MB a layer of a long piece of the 35B).
            let mut views: Vec<wgpu::QueueWriteBufferView> = pairs
                .iter()
                .map(|&(_, down)| {
                    let at = self.slot[l * experts + down] as u64 * one as u64;
                    self.gpu.queue.write_buffer_with(&self.hot[l], at, wgpu::BufferSize::new(one as u64).expect("an expert has bytes")).expect("staging memory for an expert")
                })
                .collect();
            let places: Vec<usize> = views.iter_mut().map(|view| view.as_mut_ptr() as usize).collect();
            // Safety: each view is `one` bytes of memory of its own, kept until the packing is done.
            unsafe { pack_to(&self.store, ups, &places) };
            drop(views);
            for &(up, down) in pairs {
                let (up, down) = (l * experts + up, l * experts + down);
                (self.slot[up], self.slot[down]) = (self.slot[down], NONE);
                self.store.give(up as u32);
            }
        }
        self.gpu.queue.write_buffer(&self.slots[l], 0, &slot_bytes(&self.slot[l * experts..][..experts]));
        self.stats.ssd += (t1 - t0).as_secs_f64();
        self.stats.cpu_experts += t1.elapsed().as_secs_f64();
        self.stats.moves += pairs.len();
        Ok(())
    }
}
