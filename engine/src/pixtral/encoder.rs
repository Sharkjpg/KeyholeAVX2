//! An encoder's work as lists of steps, each a kernel with its slices of memory, and their running: by the card, or by the kernels' twins on
//! the CPU with the same bits. What the steps are the encoder says itself (`Make`): NemoChonk-Nano's stand in `steps`, Muse Glimmer's in
//! `crate::glimmer_vision`.
//!
//! **Several pictures** go through one pass over the file: they stand one behind another in the memory, the products take them
//! together, and turning, attention and gathering take each by itself. A slice or a round changes no bit: a row's numbers depend on
//! nothing but its own picture's.

use super::file::{ALIGN, Span, Weights};
use super::kernels;
use crate::gpu::{self, Gpu, Owned};
use crate::nemo_kernels::products::{self, Shape};
use crate::nemo_kernels::{Access, Bound, Kernel, Pos};
use std::io;
use std::num::NonZeroU64;
use std::ops::Range;
use std::time::{Duration, Instant};
use wgpu::BufferUsages as U;

/// Rows a product takes at a time, and the queries of a whole picture that the attention does: rounds of 64, 80 and 96 took 33.3, 29.1 and
/// 29.5 ms a block on a full HD picture of NemoChonk-Nano's, one of 112 took 41.4 (RX 7900 GRE).
pub const SLICE: usize = 1024;
pub const ROUND: usize = 80;
/// Multiply-adds of a submission: under 0.1 s on an RX 7900 GRE. Windows resets a card whose work runs for 2 s.
const MOST: u64 = 200_000_000_000;
/// The shape of every product.
pub const SHAPE: Shape = Shape::Many { positions: 16, ahead: true };
/// How long the encoder waits for its VRAM before the picture is refused: a program that has just ended gives its VRAM back within
/// some seconds.
const VRAM_WAIT: Duration = Duration::from_secs(3);

/// The memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Room {
    /// The weights that are in use: a block's, or those of the matrices behind the last block.
    Weights,
    /// What every pass reads: the patches' matrix, the norms outside the blocks and their like.
    Fixed,
    /// The rows that every part adds to, [patch][width].
    Stream,
    Q,
    K,
    V,
    /// A slice's rows, normed; what the attention reads out of the values.
    Y,
    /// What a part leaves; before that a slice's keys, and the scores of a round.
    U,
    /// The softmax's factors of a round.
    Total,
    /// By what each patch turns its queries and keys, where the encoder has a row of its own for each (`kernels::Places::Listed`).
    Turns,
}

pub const ROOMS: usize = Room::Turns as usize + 1;

/// Bytes of a room.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Slice {
    pub room: Room,
    pub at: usize,
    pub bytes: usize,
}

/// Rows `rows` of `cols` numbers.
pub fn rows(room: Room, rows: Range<usize>, cols: usize) -> Slice {
    Slice { room, at: 4 * rows.start * cols, bytes: 4 * rows.len() * cols }
}

pub struct Step {
    /// The kernel, by its place in `Make::kernels`.
    pub kernel: usize,
    /// What it makes: the name of its time, and of the numbers that are held against a reference's.
    pub what: &'static str,
    slices: Vec<Slice>,
    pos: Pos,
    groups: [u32; 3],
    /// Multiply-adds, near enough.
    work: u64,
}

/// Patches that see one another: a picture of a pass, or a window of one. How many are across it, how many they are, and where they begin
/// among all patches of the pass.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Laid {
    pub across: usize,
    pub patches: usize,
    pub first: usize,
}

impl Laid {
    /// Its patches among all.
    pub fn all(self) -> Range<usize> {
        self.first..self.first + self.patches
    }
}

/// 0 to n - 1 in slices.
pub fn slices(n: usize, slice: usize) -> impl Iterator<Item = Range<usize>> {
    (0..n).step_by(slice).map(move |from| from..n.min(from + slice))
}

/// Those of `spans` that have patches in a slice, and which.
pub fn within(spans: &[Laid], part: &Range<usize>) -> Vec<(Laid, Range<usize>)> {
    spans.iter().map(|&p| (p, part.start.max(p.first)..part.end.min(p.all().end))).filter(|(_, its)| !its.is_empty()).collect()
}

/// Steps as they are made, one behind another.
#[derive(Default)]
pub struct List(pub Vec<Step>);

impl List {
    pub fn step(&mut self, kernel: usize, what: &'static str, slices: Vec<Slice>, pos: Pos, groups: [u32; 3], work: usize) {
        self.0.push(Step { kernel, what, slices, pos, groups, work: work as u64 });
    }

    /// y = W x for `count` rows; W of so many rows and columns.
    pub fn product(&mut self, kernel: usize, what: &'static str, [w, x, y]: [Slice; 3], [to, from]: [usize; 2], count: usize) {
        let pos = Pos { count: count as u32, ..Pos::default() };
        self.step(kernel, what, vec![w, x, y], pos, products::groups(to, count, SHAPE), count * to * from);
    }

    /// A kernel of a workgroup a row.
    pub fn norm(&mut self, kernel: usize, what: &'static str, slices: Vec<Slice>, width: usize, count: usize) {
        self.step(kernel, what, slices, Pos { count: count as u32, ..Pos::default() }, [count as u32, 1, 1], 4 * count * width);
    }

    /// A kernel that takes rows of `cols` numbers one by one.
    pub fn each(&mut self, kernel: usize, what: &'static str, slices: Vec<Slice>, cols: usize, count: usize) {
        self.step(kernel, what, slices, Pos { count: count as u32, ..Pos::default() }, kernels::groups_by_element(cols, count), 32 * count * cols);
    }

    /// What the queries `its` read, those of `p`'s patches: `round` of them at a time, the scores, their softmax and the sums of the values, by these
    /// three kernels of `heads` heads. It goes into the rows of `Room::Y`, the first of which is patch `first`'s; `more` is bound behind it.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(&mut self, [scores, soft, values]: [usize; 3], heads: usize, width: usize, p: Laid, its: Range<usize>, first: usize, round: usize, more: &[Slice]) {
        let n = p.patches;
        for from in its.clone().step_by(round) {
            let round = from..(from + round).min(its.end);
            let (count, own) = (round.len(), round.start - first..round.end - first);
            let pos = Pos { pos: (round.start - p.first) as u32, count: count as u32, copy: n as u32, to: p.across as u32 };
            let (z, t) = (rows(Room::U, 0..count, heads * n), rows(Room::Total, 0..count, heads));
            self.step(scores, "scores", vec![rows(Room::Q, round, width), rows(Room::K, p.all(), width), z.clone()], pos, kernels::scores_groups(heads, count, n), count * n * width);
            self.step(soft, "soft", vec![z.clone(), t.clone()], pos, [heads as u32, count as u32, 1], 32 * count * heads * n);
            let slices = [&[z, t, rows(Room::V, p.all(), width), rows(Room::Y, own, width)][..], more].concat();
            self.step(values, "values", slices, pos, kernels::values_groups(heads, count), count * n * width);
        }
    }
}

/// A pass: its lists of steps, and its parts in their order, each the weights that it reads out of the file first (none: it needs none that are not
/// there) and the list that it then runs, by its place.
pub struct Work {
    pub lists: Vec<List>,
    pub parts: Vec<(Vec<Span>, usize)>,
}

/// What an encoder has of its own.
pub trait Make: Send {
    /// Numbers of a token's row, which its last steps leave in `Room::V`.
    fn out(&self) -> usize;

    /// The most tokens of a picture, whatever is asked for.
    fn most(&self) -> usize;

    fn kernels(&self) -> Vec<Kernel>;

    /// Bytes of each room for passes of up to `cap` tokens; 0 of one that it has not.
    fn bytes(&self, cap: usize) -> [usize; ROOMS];

    /// The numbers of `Room::Fixed`.
    fn fixed(&self) -> Vec<f32>;

    /// A pass over some pictures, by slices of `slice` rows and rounds of the attention's memory for `round` queries of a whole picture.
    fn work(&self, pictures: &[Laid], slice: usize, round: usize) -> Work;

    /// The tokens across and down of a picture of `w` by `h` pixels, `cap` of them at the most.
    fn grid(&self, w: usize, h: usize, cap: usize) -> [usize; 2];

    /// What a pass reads of a picture, out of what `Kind::hold` kept of it: into which rooms, and there its patches' rows. `watch` is shown its pixels,
    /// [28 ny][28 nx][3]. An error for a picture that cannot be read, or that is not of these tokens at a limit of `cap`.
    fn ready(&self, grid: [usize; 2], held: &[u8], cap: usize, watch: Watch) -> Result<Vec<(Room, Vec<f32>)>, String>;

    /// A picture's rows as the text model takes them, out of those of its tokens, and how many they are.
    fn lines(&self, tokens: &[f32], _grid: [usize; 2]) -> Vec<f32> {
        tokens.to_vec()
    }

    fn rows(&self, [nx, ny]: [usize; 2]) -> usize {
        nx * ny
    }

    /// The reference's name of the numbers that a step makes, if it has them: by what it makes, the binding that it writes, and the block.
    fn stages(&self) -> fn(&str, usize, usize) -> Option<String>;
}

/// Who computes: the card, or the twins on memory of their own.
enum Hand {
    Card { rooms: Vec<Owned>, pipelines: Vec<wgpu::ComputePipeline> },
    Twin { rooms: Vec<Vec<u32>> },
}

/// Receives what a step has written: its name and the binding's numbers.
pub type Watch<'a> = &'a mut dyn FnMut(&str, usize, &[f32]);

pub struct Encoder {
    pub make: Box<dyn Make>,
    weights: Weights,
    kernels: Vec<Kernel>,
    hand: Hand,
    cap: usize,
    /// Bytes of its buffers.
    pub memory: usize,
    slice: usize,
    round: usize,
}

/// What a pass took: seconds from its beginning to the rows, and with KEYHOLE_VISION_PROFILE each kind of kernel's seconds
/// by the card's clock ("between": from a submission's end to the next one's begin).
pub struct Took {
    pub seconds: f64,
    pub profile: Vec<(&'static str, f64)>,
}

fn no_ram(bytes: usize) -> io::Error {
    io::Error::new(io::ErrorKind::OutOfMemory, format!("the PC has no RAM for the {:.0} MB that the picture encoder needs for its next step", bytes as f64 / 1e6))
}

/// Memory of `bytes` bytes that the queue copies to the beginning of `buffer` in front of its next submission. Where the system has none,
/// an error: wgpu's own answer to that would end the program. It says so as an error of memory or as one of validation.
fn upload<'a>(gpu: &'a Gpu, buffer: &'a wgpu::Buffer, bytes: usize) -> io::Result<wgpu::QueueWriteBufferView<'a>> {
    gpu.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let view = gpu.queue.write_buffer_with(buffer, 0, NonZeroU64::new(bytes as u64).expect("some bytes"));
    let (invalid, short) = (pollster::block_on(gpu.device.pop_error_scope()), pollster::block_on(gpu.device.pop_error_scope()));
    match (view, invalid, short) {
        (Some(view), None, None) => Ok(view),
        (_, Some(e), _) if !e.to_string().to_lowercase().contains("memory") => panic!("wgpu error: {e}"),
        _ => Err(no_ram(bytes)),
    }
}

/// The commands under way of a pass on the card.
struct Card<'a> {
    gpu: &'a Gpu,
    rooms: &'a [Owned],
    pipelines: &'a [wgpu::ComputePipeline],
    pos: wgpu::Buffer,
    /// The clock's places, with what each ends.
    clock: Option<(ash::vk::QueryPool, Vec<&'static str>)>,
}

impl Card<'_> {
    /// Each step's bindings; `first` is the place of the first one's `Pos`.
    fn bound(&self, steps: &[Step], first: usize) -> Vec<wgpu::BindGroup> {
        let part = |buffer, at: usize, bytes: usize| wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: at as u64, size: NonZeroU64::new(bytes as u64) });
        let of = |(i, step): (usize, &Step)| {
            let pos = part(&self.pos, (first + i) * ALIGN, 16);
            let slices = step.slices.iter().map(|s| part(&self.rooms[s.room as usize], s.at, s.bytes));
            let entries: Vec<_> = std::iter::once(pos).chain(slices).enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect();
            self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.pipelines[step.kernel].get_bind_group_layout(0), entries: &entries })
        };
        steps.iter().enumerate().map(of).collect()
    }

    /// Submits the steps, `MOST` of work at a time; the last submission.
    fn submit(&mut self, steps: &[Step], bound: &[wgpu::BindGroup]) -> wgpu::SubmissionIndex {
        let (mut from, mut last) = (0, None);
        while from < steps.len() {
            let mut work = 0;
            let fits = steps[from..].iter().take_while(|s| {
                work += s.work;
                work <= MOST
            });
            let to = from + fits.count().max(1);
            let mut encoder = self.gpu.device.create_command_encoder(&Default::default());
            if let Some((pool, ends)) = &mut self.clock {
                self.gpu.stamp(&mut encoder, *pool, ends.len() as u32, None);
                ends.push("between");
            }
            // One pass for all, or where the clock is read behind every kernel one for each.
            let each = if self.clock.is_some() { 1 } else { to - from };
            for at in (from..to).step_by(each) {
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    for (step, bind) in steps[at..at + each].iter().zip(&bound[at..]) {
                        pass.set_pipeline(&self.pipelines[step.kernel]);
                        pass.set_bind_group(0, bind, &[]);
                        pass.dispatch_workgroups(step.groups[0], step.groups[1], step.groups[2]);
                    }
                }
                if let Some((pool, ends)) = &mut self.clock {
                    self.gpu.stamp(&mut encoder, *pool, ends.len() as u32, None);
                    ends.push(steps[at].what);
                }
            }
            last = Some(self.gpu.submit([encoder.finish()]));
            from = to;
        }
        last.expect("a list of steps")
    }

    /// Reads `spans` into the weights' room for the next submission, while the card computes what was submitted.
    fn weights(&self, from: &Weights, spans: &[Span]) -> io::Result<()> {
        let bytes = spans.iter().map(|s| s.to + s.bytes).max().expect("some");
        from.read(spans, &mut upload(self.gpu, &self.rooms[Room::Weights as usize], bytes)?)
    }
}

/// The twins, one step behind another.
fn by_twins(kernels: &[Kernel], rooms: &mut [Vec<u32>], steps: &[Step], watch: Watch) {
    let at: Vec<(*mut u8, usize)> = rooms.iter_mut().map(|r| (r.as_mut_ptr() as *mut u8, 4 * r.len())).collect();
    for step in steps {
        let Pos { pos, count, copy, to } = step.pos;
        let mut pos = [pos, count, copy, to];
        let mut bindings = vec![(pos.as_mut_ptr() as *mut u8, 16)];
        for s in &step.slices {
            let (room, bytes) = at[s.room as usize];
            assert!(s.at + s.bytes <= bytes, "{}: {s:?} of {bytes}", step.what);
            // Safety: inside the room.
            bindings.push((unsafe { room.add(s.at) }, s.bytes));
        }
        let kernel = &kernels[step.kernel];
        // Safety: this thread alone uses the rooms, and the rooms that a kernel writes are bound once.
        let bound = unsafe { Bound::new(bindings) };
        (kernel.twin)(&bound, step.groups);
        for (i, _) in kernel.access.iter().enumerate().filter(|(_, a)| **a == Access::Write) {
            watch(step.what, i, bound.f32s(i));
        }
    }
}

impl Encoder {
    /// Makes the kernels and all memory for passes of up to `cap` tokens; without a card for the twins. Where VRAM has no room, an error that says
    /// so, and nothing of it is kept.
    pub fn open(make: Box<dyn Make>, weights: Weights, gpu: Option<&Gpu>, cap: usize) -> io::Result<Encoder> {
        let cap = cap.clamp(1, make.most());
        let (kernels, fixed, bytes) = (make.kernels(), make.fixed(), make.bytes(cap));
        assert_eq!(4 * fixed.len(), bytes[Room::Fixed as usize]);
        let memory = bytes.iter().sum();
        let hand = match gpu {
            None => {
                let mut rooms: Vec<Vec<u32>> = bytes.iter().map(|b| vec![0; b.div_ceil(4)]).collect();
                rooms[Room::Fixed as usize].iter_mut().zip(&fixed).for_each(|(to, v)| *to = v.to_bits());
                Hand::Twin { rooms }
            }
            Some(gpu) => {
                let rooms = bytes.iter().map(|&b| gpu.try_owned(b as u64, VRAM_WAIT)).collect::<Option<Vec<_>>>().ok_or_else(|| {
                    let of = gpu.vram().map_or(String::new(), |(budget, used)| format!(" (in use {:.2} GB of a budget of {:.2})", used as f64 / 1e9, budget as f64 / 1e9));
                    io::Error::new(io::ErrorKind::OutOfMemory, format!("VRAM has no room for the picture encoder's {:.0} MB{of}", memory as f64 / 1e6))
                })?;
                upload(gpu, &rooms[Room::Fixed as usize], 4 * fixed.len())?.copy_from_slice(gpu::bytes(&fixed));
                gpu.submit([]);
                let pipelines = std::thread::scope(|scope| {
                    let made: Vec<_> = kernels.iter().map(|k| scope.spawn(move || crate::precise::kernel(gpu, &k.text, &k.constants, &k.access))).collect();
                    made.into_iter().map(|k| k.join().expect("a kernel of this engine")).collect()
                });
                Hand::Card { rooms, pipelines }
            }
        };
        Ok(Encoder { make, weights, kernels, hand, cap, memory, slice: SLICE, round: ROUND })
    }

    /// The most tokens of a pass.
    pub fn cap(&self) -> usize {
        self.cap
    }

    /// Slices and rounds of other sizes, which change no bit.
    #[cfg(test)]
    pub fn cut(&mut self, slice: usize, round: usize) {
        assert!(slice <= SLICE && round <= ROUND);
        (self.slice, self.round) = (slice, round);
    }

    /// The rows of the tokens of all pictures, one picture behind another: [token][out]. `pictures` has the patches across and down of each,
    /// `given` what `Make::ready` made of them, one picture's behind another's. An error leaves the encoder as it was: the next pass writes all
    /// that it reads.
    pub fn pass(&mut self, gpu: Option<&Gpu>, pictures: &[[usize; 2]], given: &[(Room, Vec<f32>)], watch: Watch) -> io::Result<(Vec<f32>, Took)> {
        let start = Instant::now();
        let mut n = 0;
        let laid: Vec<Laid> = pictures.iter().map(|&[across, down]| {
            n += across * down;
            Laid { across, patches: across * down, first: n - across * down }
        }).collect();
        assert!(n > 0 && n <= 4 * self.cap && pictures.iter().flatten().all(|side| side % 2 == 0), "a pass of {n} patches, and the memory is for {}", 4 * self.cap);
        let Work { lists, parts } = self.make.work(&laid, self.slice, self.round);
        let mut out = vec![0f32; n / 4 * self.make.out()];
        let mut profile: Vec<(&'static str, f64)> = vec![];
        match (&mut self.hand, gpu) {
            (Hand::Twin { rooms }, _) => {
                for (room, numbers) in given {
                    assert!(numbers.len() <= rooms[*room as usize].len());
                    rooms[*room as usize].iter_mut().zip(numbers).for_each(|(to, v)| *to = v.to_bits());
                }
                for (spans, list) in &parts {
                    self.weights.read(spans, words(&mut rooms[Room::Weights as usize]))?;
                    by_twins(&self.kernels, rooms, &lists[*list].0, watch);
                }
                out.iter_mut().zip(&rooms[Room::V as usize]).for_each(|(to, v)| *to = f32::from_bits(*v));
            }
            (Hand::Card { .. }, None) => return Err(io::Error::new(io::ErrorKind::InvalidInput, "the picture encoder was opened on a card and is asked to run without it")),
            (Hand::Card { rooms, pipelines }, Some(gpu)) => {
                let steps = || lists.iter().flat_map(|list| &list.0);
                let uniform = (steps().count() * ALIGN) as u64;
                let pos = gpu.try_buffer(uniform, U::UNIFORM | U::COPY_DST, VRAM_WAIT).ok_or_else(|| no_ram(uniform as usize))?;
                let back = gpu.try_buffer(4 * out.len() as u64, U::MAP_READ | U::COPY_DST, VRAM_WAIT).ok_or_else(|| no_ram(4 * out.len()))?;
                {
                    let mut view = upload(gpu, &pos, uniform as usize)?;
                    for (step, to) in steps().zip(view.chunks_exact_mut(ALIGN)) {
                        to[..16].copy_from_slice(&step.pos.bytes());
                    }
                }
                let clock = std::env::var_os("KEYHOLE_VISION_PROFILE").map(|_| {
                    let most = (2 * parts.iter().map(|(_, list)| lists[*list].0.len()).sum::<usize>()) as u32;
                    let pool = gpu.stamps(most);
                    let mut encoder = gpu.device.create_command_encoder(&Default::default());
                    gpu.stamp(&mut encoder, pool, 0, Some(most));
                    gpu.submit([encoder.finish()]);
                    (pool, vec!["between"])
                });
                let mut card = Card { gpu, rooms, pipelines, pos, clock };
                for (room, numbers) in given {
                    upload(gpu, &rooms[*room as usize], 4 * numbers.len())?.copy_from_slice(gpu::bytes(numbers));
                }
                let mut first = 0;
                let bound: Vec<Vec<wgpu::BindGroup>> = lists.iter().map(|list| {
                    first += list.0.len();
                    card.bound(&list.0, first - list.0.len())
                }).collect();
                // A part is submitted behind the one that the card is still at, so that the card does not wait; and the next part's weights are read
                // when the one before that has ended, so that no more than two parts' stand in RAM.
                let (mut before, mut last) = (None, None);
                for (spans, list) in &parts {
                    if !spans.is_empty() {
                        if let Some(before) = before {
                            gpu.device.poll(wgpu::Maintain::WaitForSubmissionIndex(before));
                        }
                        card.weights(&self.weights, spans)?;
                    }
                    before = last.replace(card.submit(&lists[*list].0, &bound[*list]));
                }
                gpu.finish(gpu.device.create_command_encoder(&Default::default()), &rooms[Room::V as usize], &back, &mut out);
                if let Some((pool, ends)) = card.clock {
                    let at = gpu.stamped(pool, ends.len() as u32);
                    for (i, what) in ends.iter().enumerate().skip(1) {
                        let took = at[i].saturating_sub(at[i - 1]) as f64 / 1e9;
                        match profile.iter_mut().find(|(name, _)| name == what) {
                            Some(kind) => kind.1 += took,
                            None => profile.push((what, took)),
                        }
                    }
                }
            }
        }
        Ok((out, Took { seconds: start.elapsed().as_secs_f64(), profile }))
    }
}

/// Words as the bytes they are.
fn words(v: &mut [u32]) -> &mut [u8] {
    // Safety: any bytes are words, and the slice is borrowed alone.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, 4 * v.len()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The memory of an upload that the system does not have, here 2^40 bytes, is an error in words, and the device goes on. The buffer
    /// it is for only says that it is so large, and nothing is written to it.
    #[test]
    fn an_upload_without_ram_is_an_error() {
        use wgpu::hal::{api::Vulkan, vulkan::Device};
        let Some(gpu) = Gpu::of_a_test() else { return };
        let bytes = 1usize << 40;
        let info = ash::vk::BufferCreateInfo::default().size(256).usage(ash::vk::BufferUsageFlags::TRANSFER_DST);
        // Safety: a new buffer that wgpu destroys with its own.
        let buffer = unsafe {
            let raw = gpu.raw().create_buffer(&info, None).unwrap();
            gpu.device.create_buffer_from_hal::<Vulkan>(Device::buffer_from_raw(raw), &wgpu::BufferDescriptor { label: None, size: bytes as u64, usage: U::COPY_DST, mapped_at_creation: false })
        };
        let e = upload(&gpu, &buffer, bytes).map(|_| ()).unwrap_err();
        assert!(e.kind() == io::ErrorKind::OutOfMemory && e.to_string().contains("no RAM for the 1099512 MB"), "{e}");
        let small = gpu.storage(256);
        upload(&gpu, &small, 256).unwrap().fill(3);
        let mut back = [0f32; 64];
        gpu.finish(gpu.device.create_command_encoder(&Default::default()), &small, &gpu.staging(256), &mut back);
        assert!(back.iter().all(|v| v.to_bits() == 0x0303_0303));
    }
}
