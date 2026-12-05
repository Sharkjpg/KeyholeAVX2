//! A run's commands for the GPU: each layer's kernels in order, the commands made ahead, the
//! clock's stamps and the output.

use super::*;

/// What a run's commands made ahead (`Qwen4::ahead`) depend on beside the model and its
/// buffers: the position they were made for, the run's length and whether it is a pass's
/// checking run (its every output, and what it leaves to `take_back`), whether they copy the
/// routers' masks in (never waiting), the GPU's clock they stamp (KEYHOLE_TIMES) with its places,
/// and whether they copy every layer's h out (`record`). A run that finds others makes its own.
/// Everything else that changes from one run to the next is read by the kernels when they run
/// (`params`: the position, the run's length, the ring's copy; the masks; VRAM's slots), and a
/// run's grids follow its length alone (`Job::groups`, `dispatch`). So commands made where the
/// next run's position is not known yet (after a checking run, whose next position follows how
/// many of its drafts stay) serve any position (`pos` None); were a grid to follow the position,
/// those runs would make their own. A command that comes to depend on something else makes it
/// part of this.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Ahead {
    pub(super) pos: Option<usize>,
    pub(super) count: usize,
    pub(super) checked: bool,
    pub(super) no_wait: bool,
    pub(super) clock: Option<(vk::QueryPool, u32)>,
    pub(super) record: bool,
}

/// Runs jobs for `count` positions inside a compute pass: for more than one, a product's
/// kernel for a short run (up to SHORT positions) or for a batch.
pub(super) fn dispatch(pass: &mut wgpu::ComputePass, pipes: &[ComputePipeline], jobs: &[Job], count: usize) {
    for j in jobs {
        let (kernel, bind, [x, y, z]) = match &j.batch {
            Some(many) if count > 1 => {
                let (_, kernel, bind, [t, y, z]) = many.iter().find(|m| count <= m.0).expect("a product's kernel for every length of run");
                (*kernel, bind, [count.div_ceil(*t as usize) as u32, *y, *z])
            }
            _ => (j.kernel, &j.bind, j.groups(count)),
        };
        if x == 0 || y == 0 || z == 0 {
            continue; // Per::Short: not for a run of this length
        }
        pass.set_pipeline(&pipes[kernel]);
        pass.set_bind_group(0, bind, &[]);
        pass.dispatch_workgroups(x, y, z);
    }
}

impl Qwen4 {
    /// What a run of `count` positions (`checked`: a pass's checking run) makes the commands of
    /// while its CPU waits for its picks (`Qwen4::ahead`): the next step's, for the position
    /// after its own, which a checking run does not know (any position, `Ahead`). A prompt's runs
    /// of several positions make none. A checking run's commands are not made ahead: made so for
    /// each length a pass may have, they cost the CPU more than their one submission saved
    /// (results/archive/ornith-draft.md, "Built").
    pub(super) fn ahead_for(&self, count: usize, checked: bool) -> Vec<(Option<usize>, usize, bool)> {
        match count > 1 && !checked {
            true => vec![],
            false => vec![((!checked).then_some(self.pos + count), 1, false)],
        }
    }

    /// The next runs' commands (`ahead_for`) up to layer `l`: the first always, as a step made
    /// the next step's before, the others only while layer `ready`'s picks are not yet there for
    /// the CPU, so that its part of that layer never waits for them; what they lack is made at
    /// the run's end.
    pub(super) fn ahead_to(&self, next: &mut [(Ahead, wgpu::CommandEncoder, usize)], l: usize, ready: usize, clock: Option<(vk::QueryPool, u32)>) {
        for (i, (a, enc, done)) in next.iter_mut().enumerate() {
            if i > 0 && self.gpu.is_set(self.events[ready][0]) {
                break;
            }
            while *done <= l {
                self.encode_layer(enc, *done, a.count, a.checked, clock);
                self.encode_join(enc, *done, (a.count * self.d * 4) as u64, clock);
                *done += 1;
            }
        }
    }

    /// With KEYHOLE_TIMES (`clock`: the pool and its places), the GPU's clock into place `index`
    /// once all before it is done; the first place empties the pool first.
    fn stamp(&self, enc: &mut wgpu::CommandEncoder, clock: Option<(vk::QueryPool, u32)>, index: usize) {
        if let Some((pool, stamps)) = clock {
            self.gpu.stamp(enc, pool, index as u32, (index == 0).then_some(stamps));
        }
    }

    /// A run's commands before its first layer: the embeddings into the first layer's input,
    /// `rows` bytes (and, with `early`, the n-gram rows where the first layer is the n-gram one),
    /// never waiting the first router's mask, the clock's first place.
    pub(super) fn encode_start(&self, enc: &mut wgpu::CommandEncoder, rows: u64, early: bool, clock: Option<(vk::QueryPool, u32)>) {
        enc.copy_buffer_to_buffer(&self.start_host, 0, &self.cpu_in, 0, rows);
        if early {
            enc.copy_buffer_to_buffer(&self.start_host, rows, &self.ple_in, 0, rows);
        }
        if self.no_wait {
            enc.copy_buffer_to_buffer(&self.mask_host, 0, &self.mask, 0, MASK);
        }
        if let Some(w) = &self.warm_up {
            w.encode_start(enc);
        }
        self.stamp(enc, clock, 0);
    }

    /// Layer `l`'s commands for a run of `count` positions, up to the join: its mixer, the rest up
    /// to the picks, the hand-off (every position's h′, then every position's picks, to RAM, and
    /// the CPU's event), then the shared expert and the picked experts VRAM holds, and the cache
    /// warm-up's read of the next layer's weights (`WarmUp`) while the CPU's sum is not there.
    pub(super) fn encode_layer(&self, enc: &mut wgpu::CommandEncoder, l: usize, count: usize, checked: bool, clock: Option<(vk::QueryPool, u32)>) {
        let (d, rows, recorded) = (self.d, (count * self.d * 4) as u64, self.recorded());
        {
            // A checking run leaves the n-gram history as it found it (`take_back` moves it on).
            let (mixer, mut pass) = (&self.layer[l].mixer, enc.begin_compute_pass(&Default::default()));
            let skip = if checked && l == self.hist.0 { self.hist.1 } else { mixer.len() };
            dispatch(&mut pass, &self.pipes, &mixer[..skip], count);
            dispatch(&mut pass, &self.pipes, &mixer[(skip + 1).min(mixer.len())..], count);
        }
        if self.record {
            enc.copy_buffer_to_buffer(&self.h, 0, &self.record_buffer, (l * recorded * d * 4) as u64, rows);
        }
        dispatch(&mut enc.begin_compute_pass(&Default::default()), &self.pipes, &self.layer[l].rest, count);
        enc.copy_buffer_to_buffer(&self.hm, 0, &self.x_host, 0, rows);
        enc.copy_buffer_to_buffer(&self.picked, 0, &self.x_host, rows, (count * 12 * self.used) as u64);
        self.stamp(enc, clock, 3 * l + 1);
        self.gpu.signal_cpu(enc, self.events[l][0]);
        dispatch(&mut enc.begin_compute_pass(&Default::default()), &self.pipes, &self.layer[l].vram, count);
        self.stamp(enc, clock, 3 * l + 2);
        if let Some(w) = &self.warm_up {
            w.encode(enc, l);
        }
    }

    /// The join of layer `l`: the GPU waits for the CPU's sum and copies its `rows` bytes in for
    /// the next layer's first kernel; behind the same event, the n-gram rows where the next layer
    /// is the n-gram one (`cpu_part` wrote them before it), and never waiting the next router's mask.
    pub(super) fn encode_join(&self, enc: &mut wgpu::CommandEncoder, l: usize, rows: u64, clock: Option<(vk::QueryPool, u32)>) {
        self.gpu.wait_for_cpu(enc, self.events[l][1]);
        enc.copy_buffer_to_buffer(&self.cpu_host, 0, &self.cpu_in, 0, rows);
        if l + 1 == self.hist.0 {
            enc.copy_buffer_to_buffer(&self.start_host, rows, &self.ple_in, 0, rows);
        }
        if self.no_wait && l + 1 < self.layers {
            let at = (l + 1) as u64 * MASKS;
            enc.copy_buffer_to_buffer(&self.mask_host, at, &self.mask, at, MASK);
        }
        self.stamp(enc, clock, 3 * l + 3);
    }

    /// The output's commands, the logits of the last of `count` positions, or of `wanted` of
    /// them: of one position as a batch's piece computes it, of several all at once on the run's
    /// own rows, a checking run's on its rows whatever its length; then into RAM.
    pub(super) fn encode_end(&self, enc: &mut wgpu::CommandEncoder, count: usize, wanted: usize, checked: bool, clock: Option<(vk::QueryPool, u32)>) {
        let vocab = self.vocab;
        match wanted == 1 && !checked {
            true => {
                self.output(enc, count - 1);
                enc.copy_buffer_to_buffer(&self.logits_buffer, 0, &self.logits_staging, 0, vocab as u64 * 4);
            }
            false => {
                let mut pass = enc.begin_compute_pass(&Default::default());
                dispatch(&mut pass, &self.pipes, &self.output_all, count);
                drop(pass);
                enc.copy_buffer_to_buffer(&self.logits_all, 0, &self.logits_staging, 0, (count * vocab * 4) as u64);
            }
        }
        if let Some((_, places)) = clock {
            self.stamp(enc, clock, places as usize - 1); // the clock's last place
        }
        if self.record {
            enc.copy_buffer_to_buffer(&self.record_buffer, 0, &self.rows.record_staging, 0, self.record_buffer.size());
        }
        if let (Some(WarmUp { state, staging: Some(staging), .. }), Some(_)) = (&self.warm_up, clock) {
            enc.copy_buffer_to_buffer(state, 0, staging, 0, state.size()); // what the warm-up read (`WarmUp::tally`)
        }
    }

    /// Encodes the output (section 4.3) for position `at` of the run: its rows of the run's
    /// buffers copied to the output's own, then the output mixer and the output matrix.
    pub(super) fn output(&self, enc: &mut wgpu::CommandEncoder, at: usize) {
        for (from, to, size) in &self.rows.last {
            enc.copy_buffer_to_buffer(from, at as u64 * size, to, 0, *size);
        }
        dispatch(&mut enc.begin_compute_pass(&Default::default()), &self.pipes, &self.output, 1);
    }
}
