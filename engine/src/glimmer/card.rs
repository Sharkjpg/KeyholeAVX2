//! A plan carried out on the GPU. A run's commands are the same every time for its kind, but for what the processor writes before it: they are kept
//! as the driver's own (`crate::reel`) and recorded anew for each run. Where the device's functions are not watched, they go through wgpu.

use super::plan::{Buf, Kind, Logits, Plan, Run, Slice, Step};
use super::Exec;
use crate::gpu::{self, Gpu};
use crate::nemo_kernels::Kernel;
use crate::reel::{Act, Reel};
use std::collections::{HashMap, VecDeque};
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use wgpu::BufferUsages as U;

/// Reels kept: a kind of run for each length and depth.
const REELS: usize = 48;
/// Kinds of runs whose commands are recorded ahead, each in some 2 MiB of the driver's memory, and the steps from which on that is worth it: a run of
/// the model has some 1,100, which take the processor 0.4 ms.
const AHEAD: usize = 6;
const LONG: usize = 400;
/// Submissions of a prompt that are under way at once: a run, what the draft model takes in of it, and the next run. So the card goes from one to the next
/// while the processor makes what the one behind them takes.
const UNDER_WAY: usize = 3;

pub(super) struct Card {
    gpu: Arc<Gpu>,
    buffers: HashMap<Buf, wgpu::Buffer>,
    /// Where the processor writes those of them that it writes before a run, where the card has memory for that; and those that lie in RAM.
    seen: HashMap<Buf, *mut u8>,
    pipelines: HashMap<String, wgpu::ComputePipeline>,
    /// More of them, being made on other threads (`Exec::make`).
    making: Option<JoinHandle<Pipelines>>,
    reels: Vec<(Kind, Reel)>,
    /// The long kinds run lately, the last one first; and the commands of the next run of each, as far as they are recorded.
    lately: Vec<Kind>,
    ahead: Vec<(Kind, wgpu::CommandEncoder)>,
    /// RAM that runs copy their results into, its bytes, and the event that says they are there.
    back: Option<(wgpu::Buffer, *mut u8, usize)>,
    done: ash::vk::Event,
    /// The events of the submissions that nobody has waited for, the oldest first; and those that are free.
    under_way: VecDeque<ash::vk::Event>,
    free: Vec<ash::vk::Event>,
}

/// What the processor writes before a run.
const HANDED: [Buf; 11] = [Buf::Pos, Buf::Lines, Buf::Path, Buf::X, Buf::A, Buf::Turns, Buf::FedPos, Buf::FedTurns, Buf::HeadPos, Buf::HeadTurns, Buf::Noise];

type Pipelines = Vec<(String, wgpu::ComputePipeline)>;

/// These kernels made, on several threads: a driver takes some tens of milliseconds for one that it has not made before.
fn made(gpu: &Gpu, mut kernels: Vec<Arc<Kernel>>) -> Pipelines {
    kernels.sort_by(|a, b| a.name.cmp(&b.name));
    kernels.dedup_by(|a, b| a.name == b.name);
    let made: Vec<OnceLock<wgpu::ComputePipeline>> = kernels.iter().map(|_| OnceLock::new()).collect();
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get()).min(8).min(kernels.len()) {
            scope.spawn(|| {
                while let Some((k, made)) = { let i = next.fetch_add(1, Relaxed); kernels.get(i).zip(made.get(i)) } {
                    let _ = made.set(crate::precise::kernel(gpu, &k.text, &k.constants, &k.access));
                }
            });
        }
    });
    kernels.iter().zip(made).map(|(k, made)| (k.name.clone(), made.into_inner().expect("made above"))).collect()
}

impl Card {
    /// It lives as long as the program: the driver's memory behind it is not given back.
    pub fn new(mut gpu: Gpu, buffers: &[(Buf, usize)], in_ram: impl Fn(Buf) -> bool) -> Card {
        gpu.own = true; // else what is under 32 MiB takes the next power of two
        let mut seen = HashMap::new();
        let make = |&(buf, bytes): &(Buf, usize)| {
            let (bytes, uniform) = (bytes.next_multiple_of(4) as u64, matches!(buf, Buf::Pos | Buf::Pieces | Buf::Lines | Buf::Path | Buf::FedPos | Buf::HeadPos));
            let aside = in_ram(buf).then(|| gpu.host_storage(bytes, false));
            let mapped = HANDED.contains(&buf).then(|| if uniform { gpu.uniforms_mapped(bytes) } else { gpu.vram_mapped(bytes).map(|m| (m.0, m.3)) }).flatten();
            let buffer = match aside.or(mapped) {
                Some((buffer, at)) => {
                    seen.insert(buf, at);
                    buffer
                }
                None if uniform => gpu.buffer(bytes, U::UNIFORM | U::COPY_DST),
                None => gpu.storage(bytes),
            };
            (buf, buffer)
        };
        let buffers: HashMap<Buf, wgpu::Buffer> = buffers.iter().map(make).collect();
        // wgpu zeroes a buffer at the first use that it sees, and sees nothing of what a reel does.
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        buffers.values().for_each(|b| encoder.clear_buffer(b, 0, None));
        gpu.submit([encoder.finish()]);
        gpu.wait();
        let done = gpu.event();
        let free = (0..=UNDER_WAY).map(|_| gpu.event()).collect();
        Card { gpu: Arc::new(gpu), buffers, seen, pipelines: HashMap::new(), making: None, reels: vec![], lately: vec![], ahead: vec![], back: None, done, under_way: VecDeque::new(), free }
    }

    /// Those of the kernels that are not made yet, once the ones being made are there.
    pub fn compile<'a>(&mut self, kernels: impl Iterator<Item = &'a Arc<Kernel>>) {
        if let Some(making) = self.making.take() {
            self.pipelines.extend(making.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
        }
        let new = kernels.filter(|k| !self.pipelines.contains_key(&k.name)).cloned().collect();
        self.pipelines.extend(made(&self.gpu, new));
    }

    fn bound(&self, step: &Step) -> (&wgpu::ComputePipeline, wgpu::BindGroup) {
        let pipeline = &self.pipelines[&step.kernel.name];
        let entries: Vec<_> = step
            .binds
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let resource = wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &self.buffers[&s.buf], offset: s.at as u64, size: NonZeroU64::new(s.bytes.next_multiple_of(4) as u64) });
                wgpu::BindGroupEntry { binding: i as u32, resource }
            })
            .collect();
        let bind = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pipeline.get_bind_group_layout(0), entries: &entries });
        (pipeline, bind)
    }

    /// Submits, with copies of `outs` behind it, waits, and returns what they hold, one behind another.
    fn finish(&mut self, mut encoder: wgpu::CommandEncoder, outs: &[Slice]) -> Vec<f32> {
        let bytes: usize = outs.iter().map(|s| s.bytes).sum();
        if self.back.as_ref().is_none_or(|b| b.2 < bytes) {
            // It lives as long as the program, as the smaller one before it does.
            let room = bytes.max(1 << 20).next_power_of_two();
            let (buffer, at) = self.gpu.host(room as u64, true);
            self.back = Some((buffer, at, room));
        }
        let (back, seen) = self.back.as_ref().map(|b| (&b.0, b.1)).unwrap();
        let mut at = 0;
        for out in outs {
            encoder.copy_buffer_to_buffer(&self.buffers[&out.buf], out.at as u64, back, at, out.bytes as u64);
            at += out.bytes as u64;
        }
        gpu::wrote_host();
        self.gpu.reset(self.done);
        self.gpu.signal_cpu_written(&mut encoder, self.done);
        self.gpu.submit([encoder.finish()]);
        self.record_ahead();
        self.settle(0); // one after another: each has a wait's limit to itself
        self.gpu.wait_polling(self.done);
        // Safety: the run is done, and what it copied there is seen.
        unsafe { std::slice::from_raw_parts(seen as *const f32, bytes / 4) }.to_vec()
    }

    /// Submits and goes on, but for the oldest of more than `UNDER_WAY`. What the next run is handed meanwhile goes through the queue (`write`).
    fn let_go(&mut self, mut encoder: wgpu::CommandEncoder) {
        let done = self.free.pop().expect("an event for each submission under way");
        gpu::wrote_host();
        self.gpu.reset(done);
        self.gpu.signal_cpu_written(&mut encoder, done);
        self.gpu.submit([encoder.finish()]);
        self.under_way.push_back(done);
        self.settle(UNDER_WAY);
    }

    /// Waits until no more than so many submissions are under way.
    fn settle(&mut self, most: usize) {
        while self.under_way.len() > most {
            let oldest = self.under_way.pop_front().unwrap();
            self.gpu.wait_polling(oldest);
            self.free.push(oldest);
        }
    }

    /// Records, while the card works, the next run of each kind that came lately.
    fn record_ahead(&mut self) {
        self.ahead.retain(|(kind, _)| self.lately.contains(kind));
        for kind in &self.lately {
            if self.gpu.is_set(self.done) {
                return;
            }
            if let (None, Some((_, reel))) = (self.ahead.iter().find(|a| a.0 == *kind), self.reels.iter().find(|r| r.0 == *kind)) {
                let mut encoder = self.encoder();
                self.gpu.play(&mut encoder, reel);
                self.ahead.push((*kind, encoder));
            }
        }
    }

    fn encoder(&self) -> wgpu::CommandEncoder {
        self.gpu.device.create_command_encoder(&Default::default())
    }

    fn recorded(&self, steps: &[Step]) -> wgpu::CommandEncoder {
        let mut encoder = self.encoder();
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            for step in steps {
                let (pipeline, bind) = self.bound(step);
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(step.groups[0], step.groups[1], step.groups[2]);
            }
        }
        encoder
    }
}

impl Exec for Card {
    fn make(&mut self, kernels: Vec<Arc<Kernel>>) {
        let gpu = self.gpu.clone();
        self.making = Some(std::thread::spawn(move || made(&gpu, kernels)));
    }

    fn write(&mut self, to: Slice, bytes: &[u8]) {
        assert!(bytes.len() <= to.bytes);
        if !self.under_way.is_empty() && HANDED.contains(&to.buf) {
            return self.gpu.queue.write_buffer(&self.buffers[&to.buf], to.at as u64, bytes); // behind the runs that the queue has, in front of the next
        }
        self.settle(0);
        if let Some(at) = self.seen.get(&to.buf) {
            // Safety: inside the buffer, which no run uses now.
            return unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), at.add(to.at), bytes.len()) };
        }
        let buffer = &self.buffers[&to.buf];
        if bytes.len() > 1 << 20 {
            return self.gpu.load(buffer, to.at as u64, bytes);
        }
        self.gpu.queue.write_buffer(buffer, to.at as u64, bytes);
    }

    fn read(&mut self, from: Slice) -> Vec<f32> {
        let encoder = self.encoder();
        self.finish(encoder, &[from])
    }

    fn steps(&mut self, steps: &[Step]) {
        self.compile(steps.iter().map(|s| &s.kernel));
        let encoder = self.recorded(steps);
        self.finish(encoder, &[]);
    }

    fn run(&mut self, kind: Kind, plan: &Plan, outs: &[Slice]) -> Vec<f32> {
        if plan.steps.len() >= LONG {
            self.lately.retain(|k| *k != kind);
            self.lately.insert(0, kind);
            self.lately.truncate(AHEAD);
        }
        // A prompt's: nobody waits for what it leaves.
        let goes_on = outs.is_empty() && matches!(kind, Kind::Main(Run { logits: Logits::None, .. }) | Kind::Part(..) | Kind::Head { rows: 0, .. });
        if let Some(i) = self.ahead.iter().position(|a| a.0 == kind) {
            let encoder = self.ahead.swap_remove(i).1;
            return if goes_on { self.let_go(encoder); vec![] } else { self.finish(encoder, outs) };
        }
        let at = self.reels.iter().position(|(have, _)| *have == kind).or_else(|| {
            self.compile(plan.steps.iter().map(|s| &s.kernel));
            let acts = plan.steps.iter().map(|step| {
                let (pipeline, bind) = self.bound(step);
                Act::Run(pipeline.clone(), bind, step.groups)
            });
            let reel = self.gpu.reel(acts.collect())?;
            if self.reels.len() == REELS {
                // A run of its kind may be under way, and the driver gives the memory of its commands to the next kind at once.
                self.settle(0);
                let gone = self.reels.remove(0).0;
                self.ahead.retain(|a| a.0 != gone);
            }
            self.reels.push((kind, reel));
            Some(self.reels.len() - 1)
        });
        let encoder = match at {
            Some(at) => {
                let mut encoder = self.encoder();
                self.gpu.play(&mut encoder, &self.reels[at].1);
                encoder
            }
            None => self.recorded(&plan.steps),
        };
        if goes_on {
            self.let_go(encoder);
            return vec![];
        }
        self.finish(encoder, outs)
    }

    fn rest(&mut self) {
        self.settle(0);
        if let Some(making) = self.making.take() {
            let _ = making.join(); // it has the card too
        }
        // The commands first, then the kernels that they name, which go with the card.
        self.lately.clear();
        self.ahead.clear();
        self.reels.clear();
        self.gpu.wait();
    }

    fn gpu(&self) -> Option<&Gpu> {
        Some(&self.gpu)
    }

    fn timed(&mut self, plan: &Plan) -> Vec<[u64; 2]> {
        self.compile(plan.steps.iter().map(|s| &s.kernel));
        let places = 2 * plan.steps.len() as u32;
        let pool = self.gpu.stamps(places);
        let mut acts = vec![];
        for (i, step) in plan.steps.iter().enumerate() {
            let (pipeline, bind) = self.bound(step);
            acts.extend([Act::Timed(pool, 2 * i as u32), Act::Run(pipeline.clone(), bind, step.groups)]);
        }
        let Some(reel) = self.gpu.reel(acts) else { return vec![] };
        let mut encoder = self.encoder();
        self.gpu.clear_stamps(&mut encoder, pool, 0, places);
        self.gpu.play(&mut encoder, &reel);
        self.finish(encoder, &[]);
        let all = self.gpu.stamped(pool, places);
        // Safety: the run is done.
        unsafe { self.gpu.raw().destroy_query_pool(pool, None) };
        all.chunks_exact(2).map(|t| [t[0], t[1]]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glimmer_kernels::draft;
    use crate::nemo_kernels::Pos;

    /// A run that the card has not begun goes by the commands that it was submitted with, though its kind has given way since to others.
    #[test]
    fn a_run_under_way_keeps_its_commands() {
        let Some(gpu) = Gpu::of_a_test() else { return };
        const ROW: usize = 1024;
        let all = ROW * (REELS + UNDER_WAY);
        let mut card = Card::new(gpu, &[(Buf::Pos, 16), (Buf::Q, all), (Buf::K, all)], |_| false);
        let row = |buf: Buf, i: usize| Slice { buf, at: i * ROW, bytes: ROW };
        let kernel = Arc::new(draft::keep(ROW / 4, 0, 1));
        let pos = Slice { buf: Buf::Pos, at: 0, bytes: 16 };
        // Each kind copies a row of its own.
        let go = |card: &mut Card, i: usize| {
            let plan = Plan { steps: vec![Step { kernel: kernel.clone(), binds: vec![pos, row(Buf::Q, i), row(Buf::K, i)], groups: [1; 3] }], begins: vec![] };
            let run = Run { rows: 32, deep: 2048, logits: Logits::None, inputs: super::super::plan::Inputs::Bytes };
            card.run(Kind::Part(run, i), &plan, &[]);
        };
        card.write(pos, &Pos { count: 1, ..Default::default() }.bytes());
        (0..REELS).for_each(|i| go(&mut card, i));
        card.write(row(Buf::Q, 0), gpu::bytes(&[7.0; ROW / 4]));
        // The card waits, and with it the first kind's second run, while others are made.
        let held = card.gpu.event();
        let mut encoder = card.encoder();
        card.gpu.wait_for_cpu_kernels(&mut encoder, held);
        card.gpu.submit([encoder.finish()]);
        let gpu = card.gpu.clone();
        let frees = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            gpu.set(held);
        });
        go(&mut card, 0);
        (REELS..REELS + UNDER_WAY - 1).for_each(|i| go(&mut card, i));
        frees.join().unwrap();
        assert_eq!(card.read(row(Buf::K, 0)), [7.0; ROW / 4]);
        card.rest();
    }
}
