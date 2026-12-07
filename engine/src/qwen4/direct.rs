//! The scratch's experts read from RAM by the GPU itself (`Direct`). The store's RAM is memory the
//! GPU reaches over its link (`gpu::Importer`), so an expert of a long piece that goes through the
//! scratch (batch.rs `scratch_plan`, `through_scratch`) is copied from its slot in RAM by the copy
//! engine (`Staged`) or read by a kernel, and laid out as the scratch holds it by that kernel
//! (`SPLIT`), where the main thread used to pack it into memory the GPU then copied from (`pack`):
//! 2.2 to 3.3 ms a piece-layer of 1,024 positions at a full context's experts, beside the CPU's
//! experts on the same thread (results/qwen-read.md, "A read where VRAM holds few experts";
//! results/qwen4-35b.md, "The scratch's experts from RAM without the CPU's packing").
//!
//! On unless KEYHOLE_SCRATCH_RAM=0, which turns it off to compare: then nothing of it runs. On, nothing is taken at the load
//! either, and no VRAM set aside: the driver's taking of the RAM costs a thread some 5 to 7 s, so
//! it begins only when a long piece first meets VRAM holding less than a third of the experts
//! (`Qwen4::scratch_take`), on a thread of its own; the read goes on packing the scratch as before
//! meanwhile, and the pieces after the thread is done take the scratch's experts from RAM. A
//! session that never reads a long prompt at such a load takes nothing. The pairs of pieces that
//! run beside the taking take 4 to 5% longer (some 0.25 s in all, once), and a reply written beside
//! it is 5% slower: taken more slowly, in smaller pieces with rests, the cost was spread thinner
//! but no smaller, and a read of 20,000 tokens ended before the taking; at a lower priority, or
//! held to one hardware thread, it was no smaller either (results/qwen4-35b.md, "The scratch's
//! RAM taken when a read first needs it").
//!
//! The scratch gets the bytes `pack` gives it, to the bit, and the same kernels compute from there:
//! at a given threshold every output is as before. The GPU reads a slot when it runs the copy or the
//! kernel, which may be some milliseconds after the CPU has gone on: the store writes nothing into a
//! slot the GPU may still read until an event says it has (`Store::gpu_reading`). Which expert takes
//! which slot is as it was, so RAM holds what it held; only a write into such a slot waits. A long
//! piece's scratch is laid out among the indexer's scores before its layer's VRAM experts, so that
//! the GPU reads RAM within some milliseconds of the picks.
//!
//! Only IQ4_NL experts as the file has them (`Store::ram_pieces`), and only where RAM holds three
//! quarters of the model's experts or more (Qwen4-35B-A3B's at 16 GB, where this was measured):
//! another file's scratch, and Flash-Next's, is packed as before. Windows lets the GPU take about
//! half of the PC's RAM as its own: the store's RAM is
//! taken in pieces of a GiB from its first byte until RAM_GB or the driver's refusal, and an expert
//! in a slot past them is packed as before.

use super::*;

/// GB of the store's RAM the GPU takes at most: the driver of this PC's card took 16.1 GB of a 24 GB
/// store before it refused a piece (a measurement of 2026-11-30 that took RAM for the moves), and the
/// engine's own memory in RAM for the GPU counts against the same half of RAM.
const RAM_GB: f64 = 14.0;

/// The kernel: an expert's three matrices from a piece of RAM, as the model file has them (each
/// block of 32 weights two bytes of scale, then sixteen of weights), into its slot of the scratch
/// as `kernels::split` lays a matrix out (all the bodies, then all the heads). A workgroup takes 64
/// pairs of blocks, nine whole words of the file's form each; z is the matrix. `at`: the word of the
/// piece where each matrix starts (x, y, z) and the word of the scratch where the slot starts (w).
/// The workgroup reads its 576 words of RAM a word a thread, so that each read of the wave is 256
/// bytes in a row over the card's link, and writes its bodies and heads so too: a thread that read
/// its own nine words, 36 bytes from its neighbour's, laid the chat prompt's scratch out at about
/// half the rate the copy from packed memory had (the GPU's clock, 4.2 ms a pair-layer for 2.4).
const SPLIT: &str = r#"
override PAIRS: u32; // pairs of blocks in a matrix: nine words of it in either form

@group(0) @binding(0) var<storage, read> ram: array<u32>;
@group(0) @binding(1) var<storage, read_write> to: array<u32>;
@group(0) @binding(2) var<uniform> at: vec4<u32>;

var<workgroup> words: array<u32, 576>; // the workgroup's pairs: as the file has them, then as laid out

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = 64u * group.x; // the workgroup's first pair
    let pairs = min(64u, PAIRS - first);
    let src = at[group.z] + 9u * first;
    for (var k = 0u; k < 9u; k++) {
        let i = lane + 64u * k;
        if (i < 9u * pairs) {
            words[i] = ram[src + i];
        }
    }
    workgroupBarrier();
    var w: array<u32, 9>;
    for (var i = 0u; i < 9u; i++) {
        w[i] = words[9u * lane + i];
    }
    workgroupBarrier();
    // The first block's body is bytes 2 to 17 of the nine words, the second's bytes 20 to 35;
    // their heads are bytes 0 and 1 and bytes 18 and 19.
    let body = 8u * lane;
    words[body] = (w[0] >> 16u) | (w[1] << 16u);
    words[body + 1u] = (w[1] >> 16u) | (w[2] << 16u);
    words[body + 2u] = (w[2] >> 16u) | (w[3] << 16u);
    words[body + 3u] = (w[3] >> 16u) | (w[4] << 16u);
    words[body + 4u] = w[5];
    words[body + 5u] = w[6];
    words[body + 6u] = w[7];
    words[body + 7u] = w[8];
    words[512u + lane] = (w[0] & 0xffffu) | (w[4] & 0xffff0000u);
    workgroupBarrier();
    let matrix = at.w + group.z * 9u * PAIRS;
    for (var k = 0u; k < 8u; k++) {
        let i = lane + 64u * k;
        if (i < 8u * pairs) {
            to[matrix + 8u * first + i] = words[i];
        }
    }
    if (lane < pairs) {
        to[matrix + 8u * PAIRS + first + lane] = words[512u + lane];
    }
}
"#;

/// Experts a run's copy-engine room holds (`Staged`), 99 MB of VRAM each for Qwen4-35B-A3B's: a long
/// piece's scratch at a full context's experts takes some 30 a layer from 32 positions on
/// (results/qwen-read.md, "A read where VRAM holds few experts"), more from a lower threshold
/// (SCRATCH_FROM_COPIED); a layer's others are laid out from RAM by the kernel. The chat prompt read
/// at 971.80 tok/s with rooms of 56 from 24 positions, 908.75 with rooms of 32 (results/qwen4-35b.md).
const STAGED: usize = 56;

/// The copy engine's part (`Gpu::dma`): it copies a long piece's scratch experts from the store's RAM
/// into VRAM of each run's own as the file has them, beside the kernels of wgpu's queue, and the
/// kernel lays them out from there; so the queue spends no time on the card's link for them, and
/// RAM's slots are read within some milliseconds of the picks. A thread waits for each copy and sets
/// the run's event, which the queue waits for before the kernel (`Gpu::wait_for_copies`).
struct Staged {
    dma: crate::gpu::Dma,
    rooms: [(Buffer, vk::Buffer, vk::DeviceMemory); 2], // [run]: STAGED experts as the file has them
    binds: [BindGroup; 2],                              // [run]: the kernel from there into the indexer's scores
    done: [vk::Event; 2],                               // [run]: set once its copies are in VRAM
    copies: Option<std::sync::mpsc::Sender<(crate::gpu::Copying, vk::Event)>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Staged {
    /// The copy engine's rooms, their kernel's bindings (`bind`) and the thread that waits for
    /// their copies: None where there is no copy engine (KEYHOLE_DMA=0) or VRAM has no room.
    fn new(gpu: &Gpu, one: usize, bind: impl Fn(&Buffer) -> BindGroup) -> Option<Staged> {
        let dma = gpu.dma.clone()?;
        let rooms = match [0, 1].map(|_| gpu.vram_raw((STAGED * one) as u64)) {
            [Some(a), Some(b)] => [a, b],
            rooms => {
                // Only where VRAM has no room for both: the GPU may still clear the one made.
                for (buffer, _, memory) in rooms.into_iter().flatten() {
                    drop(buffer);
                    gpu.wait();
                    gpu.free(memory);
                }
                return None;
            }
        };
        let binds = [0, 1].map(|who| bind(&rooms[who].0));
        let done = [gpu.event(), gpu.event()];
        let (copies, waiting) = std::sync::mpsc::channel::<(crate::gpu::Copying, vk::Event)>();
        let (engine, raw) = (dma.clone(), gpu.raw());
        let thread = std::thread::spawn(move || {
            for (copying, event) in waiting {
                engine.wait(copying);
                unsafe { raw.set_event(event) }.expect("setting an event");
            }
        });
        Some(Staged { dma, rooms, binds, done, copies: Some(copies), thread: Some(thread) })
    }
}

/// What the GPU takes of the store's RAM (`Direct::begin`): its pieces, each (where it starts, its
/// bytes), the device as the taking needs it, and the store's lock, which moves off each piece.
struct Asked {
    importer: crate::gpu::Importer,
    pieces: Vec<(usize, usize)>,
    holder: crate::store::Holder,
}

/// What a thread of the taking gives back: the pieces the driver took, each with its raw buffer and
/// memory, and whether the store's lock moved off each as asked.
type Made = (Vec<(Buffer, vk::Buffer, vk::DeviceMemory)>, bool);

/// The store's RAM as the GPU takes it: not yet (what to take), on a thread of its own since a
/// read's position, or done with (taken, or never to be).
enum Taking {
    Not(Box<Asked>),
    Going { thread: std::thread::JoinHandle<Made>, stop: std::sync::Arc<std::sync::atomic::AtomicBool>, began: Instant, at: usize, vram: Option<(u64, u64)> },
    Done,
}

/// What `Direct::adopt` reports of a taking that is done: its seconds, the position of the read
/// that began it, the GB taken in how many pieces, and the VRAM the process used more since it
/// began, in MB, where the driver says (its tables of RAM's pages).
pub(super) struct Took {
    pub secs: f64,
    pub at: usize,
    pub gb: f64,
    pub pieces: usize,
    pub vram_mb: Option<f64>,
}

/// What a run of a pair (`Part::who`) has the GPU still read from RAM: the slots (`Store::gpu_reading`),
/// and the events after its kernels, the last of them set once the GPU has read them all (the
/// kernels run in the queue's order).
#[derive(Default)]
struct Reading {
    slots: Vec<u32>,
    events: Vec<vk::Event>,     // made as they are first needed, and kept
    used: usize,                // of `events`, set by kernels not yet seen done
    staged: Option<vk::Event>, // the copy engine's, where it read RAM for the run since
}

/// The store's RAM as the GPU's own memory, and what the scratch needs to lay experts out from it.
pub(super) struct Direct {
    pieces: Vec<(Buffer, vk::Buffer, vk::DeviceMemory)>, // none until the taking is done (`adopt`)
    piece: usize, // bytes of every piece but the last
    reach: usize, // bytes of them all, from the store's first byte
    kernel: ComputePipeline,
    layout: wgpu::BindGroupLayout,
    binds: Vec<[BindGroup; 2]>, // [piece][the scratch, the indexer's scores]: it, that, and the experts' `at`
    params: Buffer,        // each expert's `at`, `stride` bytes apart, `room` of them
    stride: u64,
    room: usize,
    pairs: u32,
    reading: [Reading; 2],
    /// Of each run, the event its last kernels that read RAM set: what the store's writes into
    /// those slots wait for (`Store::gpu_reads_from`).
    last: std::sync::Arc<std::sync::Mutex<[Option<vk::Event>; 2]>>,
    staged: Option<Staged>, // the copy engine's part, made as the taking begins, where VRAM had the room
    taking: Taking,
}

impl Direct {
    /// At the load: the kernel and its table, and what the GPU is to take of the store's RAM, a GiB
    /// at most a piece (and no more than a kernel binds), up to RAM_GB. Nothing is taken here, and
    /// no VRAM set aside: a read takes it on a thread of its own once it needs it (`begin`). None
    /// with KEYHOLE_SCRATCH_RAM=0, and where the store holds experts the kernel cannot take as
    /// they are or the device cannot take RAM. `room`: the most experts the kernel lays out at a
    /// time, in the scratch or among the indexer's scores (`Grouped::big`).
    pub(super) fn new(gpu: &Gpu, store: &mut Store, room: usize) -> Option<Direct> {
        // Not with KEYHOLE_SCRATCH_RAM=0, and only where RAM holds most of the model's experts
        // (Qwen4-35B-A3B's files: 8,979 of 10,240 in 16 GB), where this was measured; Flash-Next's 24 GB
        // hold a third of its, and its long reads wait on the drive.
        if std::env::var_os("KEYHOLE_SCRATCH_RAM").is_some_and(|v| v == "0") || 4 * store.slots < 3 * store.layers * store.experts {
            return None;
        }
        let importer = gpu.importer()?;
        let most = (1usize << 30).min(gpu.device.limits().max_storage_buffer_binding_size as usize);
        let mut pieces: Vec<(usize, usize)> = store.ram_pieces(most)?.into_iter().map(|(at, bytes)| (at as usize, bytes)).collect();
        let piece = pieces.first()?.1;
        let keep = pieces.iter().scan(0usize, |sum, p| {
            *sum += p.1;
            Some(*sum as f64 <= RAM_GB * 1e9)
        });
        let keep = keep.take_while(|&k| k).count();
        pieces.truncate(keep);
        if pieces.is_empty() {
            return None;
        }
        let pairs = (store.matrix_bytes() / 36) as u32;
        let (kernel, layout) = split_kernel(gpu, pairs);
        let stride = (gpu.device.limits().min_uniform_buffer_offset_alignment as u64).max(16);
        let room = room.max(1);
        let params = gpu.buffer(room as u64 * stride, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        // A write into a slot the GPU may still read waits for the last event of each run.
        let last: std::sync::Arc<std::sync::Mutex<[Option<vk::Event>; 2]>> = Default::default();
        let (events, raw) = (last.clone(), gpu.raw());
        store.gpu_reads_from(Box::new(move || {
            for event in events.lock().unwrap().iter().flatten() {
                while !unsafe { raw.get_event_status(*event) }.expect("reading an event") {
                    std::hint::spin_loop();
                }
            }
        }));
        let taking = Taking::Not(Box::new(Asked { importer, pieces, holder: store.holder() }));
        Some(Direct { pieces: vec![], piece, reach: 0, kernel, layout, binds: vec![], params, stride, room, pairs, reading: Default::default(), last, staged: None, taking })
    }

    /// The kernel's bindings: from `from` (RAM the GPU took, or a run's room) into `to`.
    fn bind(&self, gpu: &Gpu, from: &Buffer, to: &Buffer) -> BindGroup {
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: from.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: to.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.params, offset: 0, size: wgpu::BufferSize::new(16) }) },
            ],
        })
    }

    /// The GB of the store's RAM the GPU is to take, and in how many pieces: what `new` asked for,
    /// until the taking begins.
    pub(super) fn asked(&self) -> Option<(f64, usize)> {
        match &self.taking {
            Taking::Not(asked) => Some((asked.pieces.iter().map(|p| p.1).sum::<usize>() as f64 / 1e9, asked.pieces.len())),
            _ => None,
        }
    }

    /// The copy engine's rooms (`Staged`), unless they are made: whether they are.
    fn rooms(&mut self, gpu: &Gpu, one: usize, big: &Buffer) -> bool {
        if self.staged.is_none() {
            self.staged = Staged::new(gpu, one, |room| self.bind(gpu, room, big));
        }
        self.staged.is_some()
    }

    /// Begins the taking of the store's RAM, unless it has begun: first the copy engine's rooms in
    /// VRAM (`Staged`; without them nothing is taken), then a thread of its own has the driver take
    /// the RAM a piece at a time, the store's lock let go of each piece just before (`Holder`:
    /// the driver keeps what it takes in place, and the lock would count it twice), and taken back
    /// for one the driver refuses. Meanwhile the scratch is packed as before, and nothing waits for
    /// the thread: `adopt` takes what it took once it is done. `one`: an expert's bytes; `big`: the
    /// indexer's scores, where the rooms' experts are laid out; `at`: the read's position. Returns
    /// whether it began now.
    pub(super) fn begin(&mut self, gpu: &Gpu, one: usize, big: &Buffer, at: usize) -> bool {
        if !matches!(self.taking, Taking::Not(_)) {
            return false;
        }
        let Taking::Not(asked) = std::mem::replace(&mut self.taking, Taking::Done) else { return false };
        if !self.rooms(gpu, one, big) {
            return false;
        }
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stopped = stop.clone();
        let thread = std::thread::spawn(move || {
            let Asked { importer, pieces, holder } = *asked;
            let (mut made, mut before) = (vec![], 0);
            for (at, bytes) in pieces {
                if stopped.load(std::sync::atomic::Ordering::Relaxed) {
                    break;
                }
                // Without this, a submission failed for want of memory soon after (results/qwen4-35b.md).
                if !holder.holds(before, before + bytes) {
                    let _ = holder.holds(before + bytes, before);
                    return (made, false);
                }
                // Safety: the store's RAM lives, at the same place, until the model is dropped, and
                // `free` waits for this thread, and gives the memory back, before the store goes
                // (`Qwen4`'s Drop).
                match unsafe { importer.import(&[(at, bytes)]) }.pop() {
                    Some(taken) => {
                        made.push(taken);
                        before += bytes;
                    }
                    // The driver refused it: the lock takes it back, and the taking ends.
                    None => return (made, holder.holds(before + bytes, before)),
                }
            }
            (made, true)
        });
        self.taking = Taking::Going { thread, stop, began: Instant::now(), at, vram: gpu.vram() };
        true
    }

    /// Where the thread `begin` started is done: the kernel's tables for the RAM it took, so that
    /// from now on the scratch's experts there are laid out from RAM (`ready`). `to`: the scratch
    /// and the indexer's scores. Waits for nothing: None while the thread goes on, and where it
    /// never began.
    pub(super) fn adopt(&mut self, gpu: &Gpu, to: [&Buffer; 2]) -> Option<Took> {
        match &self.taking {
            Taking::Going { thread, .. } if thread.is_finished() => {}
            _ => return None,
        }
        let Taking::Going { thread, began, at, vram, .. } = std::mem::replace(&mut self.taking, Taking::Done) else { return None };
        let (made, moved) = thread.join().unwrap_or_default();
        if !moved {
            println!("  the scratch: the store's lock could not be moved off the RAM the GPU took; the store goes on as it is");
        }
        self.binds = made.iter().map(|(p, ..)| to.map(|to| self.bind(gpu, p, to))).collect();
        (self.reach, self.pieces) = (made.iter().map(|(p, ..)| p.size() as usize).sum(), made);
        let vram_mb = vram.zip(gpu.vram()).map(|(before, now)| (now.1 as f64 - before.1 as f64) / 1e6);
        Some(Took { secs: began.elapsed().as_secs_f64(), at, gb: self.reach as f64 / 1e9, pieces: self.pieces.len(), vram_mb })
    }

    /// Whether the scratch takes its experts from RAM through the GPU: the taking is done, it took
    /// some RAM, and the copy engine has its rooms.
    pub(super) fn ready(&self) -> bool {
        self.staged.is_some() && !self.pieces.is_empty()
    }

    /// Whether the copy engine copies experts for the scratch, and how many a run's room holds.
    pub(super) fn staged(&self) -> usize {
        self.staged.as_ref().map_or(0, |_| STAGED)
    }

    /// Records into `enc` what lays out experts of run `who` among the indexer's scores through the
    /// copy engine (`Staged`): each (where its three matrices start in the store's RAM, in bytes; the
    /// byte among the scores where its slot starts), at most STAGED. The copy engine copies them
    /// from RAM into the run's room at once, a thread sets the run's event once they are there, and
    /// the queue waits for it before the kernel lays them out from the room. Returns that event, set
    /// once the copy engine has read RAM: what the store's writes into their slots wait for.
    ///
    /// The run's room and event are free again: the kernels of its previous layer that read them
    /// came before that layer's next one in the queue, whose picks are in hand.
    pub(super) fn encode_staged(&mut self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, who: usize, experts: &[([usize; 3], u64)]) -> vk::Event {
        let s = self.staged.as_ref().expect("the copy engine's part");
        assert!(experts.len() <= STAGED, "more experts than the copy engine's room holds");
        let who = who.min(1);
        let matrix = (self.pairs * 36) as u64;
        let mut regions = vec![];
        for (k, &(ram_at, _)) in experts.iter().enumerate() {
            let p = ram_at[0] / self.piece;
            for (part, &at) in ram_at.iter().enumerate() {
                regions.push((self.pieces[p].1, (at - p * self.piece) as u64, s.rooms[who].1, k as u64 * 3 * matrix + part as u64 * matrix, matrix));
            }
        }
        gpu.reset(s.done[who]);
        // Safety: the copies read RAM that stays as it is until the event is set (`Store::gpu_reading`)
        // and write the run's room, which nothing else uses until the kernel below has read it.
        let copying = unsafe { s.dma.copy(&regions, None) };
        s.copies.as_ref().expect("the copy engine's thread").send((copying, s.done[who])).expect("the copy engine's thread");
        gpu.wait_for_copies(enc, s.done[who]);
        let word = |bytes: u64| (bytes / 4) as u32;
        let mut params = vec![0u8; experts.len() * self.stride as usize];
        for (k, &(_, slot_at)) in experts.iter().enumerate() {
            let first = k as u64 * 3 * matrix;
            let at = [word(first), word(first + matrix), word(first + 2 * matrix), word(slot_at)];
            params[k * self.stride as usize..][..16].copy_from_slice(&at.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        }
        gpu.queue.write_buffer(&self.params, 0, &params);
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.kernel);
        for k in 0..experts.len() {
            pass.set_bind_group(0, &s.binds[who], &[(k as u64 * self.stride) as u32]);
            pass.dispatch_workgroups(self.pairs.div_ceil(64), 1, 3);
        }
        s.done[who]
    }

    /// Whether the GPU reaches the expert whose matrices start these bytes into the store's RAM: its
    /// pieces are the first of RAM's, of whole slots, so its three matrices are in one piece.
    pub(super) fn reaches(&self, ram_at: usize) -> bool {
        ram_at < self.reach
    }

    /// Records into `enc` the kernels that lay out experts from RAM into the scratch (`to` 0) or the
    /// indexer's scores (1): each (where its three matrices start in the store's RAM, in bytes; the
    /// byte there where its slot starts), with their `at` from entry `first` of the table on (the
    /// kernels of one submission each have entries of their own). At most `room` at a time.
    pub(super) fn encode(&self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, to: usize, first: usize, experts: &[([usize; 3], u64)]) {
        assert!(first + experts.len() <= self.room, "more experts than the scratch holds");
        let word = |bytes: usize| (bytes / 4) as u32;
        let mut params = vec![0u8; experts.len() * self.stride as usize];
        for (k, &(ram_at, slot_at)) in experts.iter().enumerate() {
            let p = ram_at[0] / self.piece;
            assert!(ram_at.iter().all(|&at| at / self.piece == p), "an expert's matrices in two pieces of RAM");
            let at = [word(ram_at[0] - p * self.piece), word(ram_at[1] - p * self.piece), word(ram_at[2] - p * self.piece), (slot_at / 4) as u32];
            params[k * self.stride as usize..][..16].copy_from_slice(&at.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        }
        gpu.queue.write_buffer(&self.params, first as u64 * self.stride, &params);
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.kernel);
        for (k, &(ram_at, _)) in experts.iter().enumerate() {
            pass.set_bind_group(0, &self.binds[ram_at[0] / self.piece][to], &[((first + k) as u64 * self.stride) as u32]);
            pass.dispatch_workgroups(self.pairs.div_ceil(64), 1, 3);
        }
    }

    /// Tells the store that the kernels recorded next read `ids` (RAM holds them) for run `who`
    /// (`Store::gpu_reading`), and returns the event that `Gpu::kernels_done` should set after them:
    /// one of the run's own, not set by anything since it was last reset.
    pub(super) fn reading(&mut self, gpu: &Gpu, store: &mut Store, who: usize, ids: &[u32]) -> vk::Event {
        self.free_events(gpu, store, who);
        let r = &mut self.reading[who.min(1)];
        r.slots.extend(store.gpu_reading(ids));
        if r.used == r.events.len() {
            r.events.push(gpu.event());
        }
        r.used += 1;
        let event = r.events[r.used - 1];
        self.last.lock().unwrap()[who.min(1)] = Some(event);
        event
    }

    /// `reading` of experts the copy engine reads (`encode_staged`), with `done`, its event, set once
    /// it has. Before any kernels that read RAM for the same run in that submission.
    pub(super) fn reading_staged(&mut self, gpu: &Gpu, store: &mut Store, who: usize, ids: &[u32], done: vk::Event) {
        self.free_events(gpu, store, who);
        let r = &mut self.reading[who.min(1)];
        r.slots.extend(store.gpu_reading(ids));
        r.staged = Some(done);
        if r.used == 0 {
            self.last.lock().unwrap()[who.min(1)] = Some(done);
        }
    }

    /// What the GPU has read since frees its events; a run that keeps many waits, rarely.
    fn free_events(&mut self, gpu: &Gpu, store: &mut Store, who: usize) {
        self.read(gpu, store, who, false);
        if self.reading[who.min(1)].used >= 32 {
            self.read(gpu, store, who, true);
        }
    }

    /// If the GPU has read every expert run `who` had it read from RAM, tells the store so and makes
    /// the run's events ready again; or with `wait`, waits for that first. Without, a write into one
    /// of those slots waits instead (`Store::gpu_reading`). The copy engine's event is the run's own
    /// to reset (`encode_staged`): the queue may still have to pass its wait for it.
    pub(super) fn read(&mut self, gpu: &Gpu, store: &mut Store, who: usize, wait: bool) {
        let r = &mut self.reading[who.min(1)];
        // The kernels run in the queue's order, and after the copy engine's copies: the last is set last.
        let Some(last) = r.events[..r.used].last().copied().or(r.staged) else { return };
        match wait {
            true => gpu.wait_for_gpu(last),
            false if !gpu.is_set(last) => return,
            false => {}
        }
        for &event in &r.events[..r.used] {
            gpu.reset(event);
        }
        (r.used, r.staged) = (0, None);
        store.gpu_read(&std::mem::take(&mut r.slots));
        self.last.lock().unwrap()[who.min(1)] = None;
    }

    /// Gives back the memory of the RAM the GPU took, and of the copy engine's rooms, once the GPU is
    /// idle. The buffers go with `Direct`; the store's RAM goes after it (`Qwen4`'s Drop). A taking
    /// still under way stops after its piece, and what it took goes too.
    pub(super) fn free(&mut self, gpu: &Gpu) {
        if let Taking::Going { thread, stop, .. } = std::mem::replace(&mut self.taking, Taking::Done) {
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            let (made, _) = thread.join().unwrap_or_default();
            self.pieces.extend(made);
        }
        gpu.wait();
        self.binds.clear();
        for (buffer, _, memory) in self.pieces.drain(..) {
            drop(buffer);
            gpu.free(memory);
        }
        if let Some(mut s) = self.staged.take() {
            drop(s.copies.take()); // the thread ends once it has waited for every copy
            if let Some(thread) = s.thread.take() {
                let _ = thread.join();
            }
            let Staged { rooms, binds, .. } = s;
            drop(binds);
            for (buffer, _, memory) in rooms {
                drop(buffer);
                gpu.wait();
                gpu.free(memory);
            }
        }
    }
}

/// `SPLIT` for matrices of `pairs` pairs of blocks, and its bindings' layout: the RAM it reads, where
/// it writes, and each expert's `at` at a dynamic offset.
fn split_kernel(gpu: &Gpu, pairs: u32) -> (ComputePipeline, wgpu::BindGroupLayout) {
    let entry = |binding: u32, ty: wgpu::BindingType| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty, count: None };
    let storage = |read_only: bool| wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None };
    let uniform = wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(16) };
    let layout = gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &[entry(0, storage(true)), entry(1, storage(false)), entry(2, uniform)] });
    let pipeline_layout = gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: None, bind_group_layouts: &[&layout], push_constant_ranges: &[] });
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(SPLIT.into()) });
    let constants: std::collections::HashMap<String, f64> = [("PAIRS".to_string(), pairs as f64)].into();
    let kernel = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions { constants: &constants, ..Default::default() },
        cache: None,
    });
    (kernel, layout)
}

impl Qwen4 {
    /// How many positions must have picked an expert of RAM for a long piece's scratch to take it now:
    /// --scratch-from N's; SCRATCH_FROM_COPIED where the copy engine copies the scratch's experts
    /// (`scratch_copied`); SCRATCH_FROM otherwise. Both are 32: a lower one moves a long read's last
    /// bits. A count of experts in VRAM, so what each piece takes follows from the calls alone.
    pub(super) fn scratch_threshold(&self) -> usize {
        self.scratch_from.unwrap_or(if self.scratch_copied() { SCRATCH_FROM_COPIED } else { SCRATCH_FROM }).max(1)
    }

    /// Whether a long piece's scratch takes its experts from RAM through the GPU now (`Direct`): where
    /// the GPU has taken the store's RAM (`Direct::ready`) and VRAM holds less than a third of the
    /// model's experts. Elsewhere the GPU is what a pair waits on (at the default load the read lost
    /// 1.6 and 3.5% with it, results/qwen4-35b.md), and the scratch is packed as before.
    pub(super) fn scratch_copied(&self) -> bool {
        self.direct.as_ref().is_some_and(|d| d.ready()) && 3 * self.in_vram < self.layers * self.experts
    }

    /// Before a piece, or a pair of them, of `count` positions (`pieces_begin`), once VRAM is made
    /// room in: where the GPU's taking of the store's RAM is done (`Direct::adopt`), the scratch
    /// takes its experts from RAM from this piece on; and the first long piece while VRAM holds
    /// less than a third of the experts begins it (`Direct::begin`), while the read goes on packing
    /// the scratch as before. Only here, so that a piece's layers, and a pair's halves, all go one
    /// way. Waits for nothing.
    pub(super) fn scratch_take(&mut self, count: usize) {
        let few = 3 * self.in_vram < self.layers * self.experts;
        let (at, one, times) = (self.pos, self.store.expert_bytes(), std::env::var_os("KEYHOLE_TIMES").is_some());
        let Some(direct) = self.direct.as_mut() else { return };
        if let Some(took) = direct.adopt(&self.gpu, [&self.grouped.to, &self.grouped.big]).filter(|_| times) {
            let vram = took.vram_mb.map_or(String::new(), |mb| format!("; the process's VRAM {mb:+.0} MB since"));
            println!("  the scratch: the GPU took {:.1} GB of the store's RAM in {} pieces in {:.2} s, from the read at position {}, beside it{vram}; laid out from RAM from position {at}", took.gb, took.pieces, took.secs, took.at);
        }
        if count >= self.long && few && direct.begin(&self.gpu, one, &self.grouped.big, at) && times {
            println!("  the scratch: the GPU takes the store's RAM from the read at position {at}, on a thread of its own");
        }
    }

    /// If the GPU has read from RAM every expert that run `who`'s scratch had it lay out (`Direct`),
    /// frees their slots for writing at once and the run's events for its next kernels. Waits for
    /// nothing: a write into such a slot waits instead (`Store::gpu_reading`).
    pub(super) fn scratch_read(&mut self, who: usize) {
        if let Some(direct) = self.direct.as_mut() {
            direct.read(&self.gpu, &mut self.store, who, false);
        }
    }
}

impl Drop for Qwen4 {
    /// The RAM the GPU took (`Direct`) is given back before any field goes, the store's RAM with it.
    fn drop(&mut self) {
        if let Some(direct) = self.direct.as_mut() {
            direct.free(&self.gpu);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernel lays an expert's three matrices out from RAM the GPU took as `kernels::split` lays
    /// them out, to the byte: what `pack` gives the scratch.
    #[test]
    fn the_kernel_lays_out_what_split_does() {
        let gpu = Gpu::new().unwrap();
        let Some(importer) = gpu.importer() else { return }; // a device that cannot take RAM: nothing to check
        // Three matrices of 64 rows of 256 IQ4_NL weights (18 bytes a block of 32), after a page's
        // first 640 bytes, in RAM of whole pages.
        let (matrix, skew): (usize, usize) = (64 * 256 / 32 * 18, 640);
        let bytes = (skew + 3 * matrix).div_ceil(4096) * 4096;
        let layout = std::alloc::Layout::from_size_align(bytes, 4096).unwrap();
        let ram = unsafe { std::alloc::alloc_zeroed(layout) };
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        // Safety: `bytes` bytes from `ram`, allocated above.
        let held = unsafe { std::slice::from_raw_parts_mut(ram, bytes) };
        for b in held.iter_mut() {
            (s ^= s << 13, s ^= s >> 7, s ^= s << 17);
            *b = (s >> 32) as u8;
        }
        // Safety: the RAM stays allocated until the memory made of it is given back below.
        let made = unsafe { importer.import(&[(ram as usize, bytes)]) };
        assert!(made.len() == 1, "the driver took the RAM");
        let (piece, _, memory) = made.into_iter().next().unwrap();
        let (kernel, binds) = split_kernel(&gpu, (matrix / 36) as u32);
        let to = gpu.storage(3 * matrix as u64);
        let at = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
        let words = [skew / 4, (skew + matrix) / 4, (skew + 2 * matrix) / 4, 0].map(|w| w as u32);
        gpu.queue.write_buffer(&at, 0, &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>());
        let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &binds,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: piece.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: to.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &at, offset: 0, size: wgpu::BufferSize::new(16) }) },
            ],
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&kernel);
            pass.set_bind_group(0, &bind, &[0]);
            pass.dispatch_workgroups(((matrix / 36) as u32).div_ceil(64), 1, 3);
        }
        let mut got = vec![0f32; 3 * matrix / 4];
        gpu.finish(enc, &to, &gpu.staging(3 * matrix as u64), &mut got);
        let got: Vec<u8> = got.iter().flat_map(|w| w.to_bits().to_le_bytes()).collect();
        let mut want = vec![0u8; 3 * matrix];
        for part in 0..3 {
            kernels::split(&held[skew + part * matrix..][..matrix], &mut want[part * matrix..][..matrix], 2, 16);
        }
        (drop(bind), drop(piece), gpu.wait(), gpu.free(memory));
        unsafe { std::alloc::dealloc(ram, layout) };
        assert!(got == want, "the kernel's layout differs from split's");
    }
}
