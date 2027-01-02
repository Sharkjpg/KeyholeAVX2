//! The reader threads: each with its own unbuffered handle on every file, taking reads from one line.

use super::copy::{carry_out, ns, Read};
use crate::mxfp4::Format;
use super::PAGE;
use std::collections::VecDeque;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// Reads the drive is given at once. Qwen's file, a matrix of 0.92 MB a read (`ssdprobe rawN`, 2026-11-27): alone
/// 1.15 GB/s and 0.80 ms a read; 3 in flight 3.14 and 0.88; 5, 3.93 and 1.17; 8, 4.4 to 4.7 and 1.6 to 1.7; 12 to
/// 32, 4.8 (2.3 ms a read at 12). The rate needs the depth and a read's time grows with it: fewer in flight
/// starve what is read ahead, more give nothing (results/archive/placement-history.md, "What a read that a token waits for costs").
const READERS: usize = 8;
/// Maximum readers in flight for multi-expert bursts on slower drives (KEYHOLE_DEEP_QD).
const READERS_MAX: usize = 16;
/// Drives that read under this rate (GB/s) while loading automatically raise burst depth to READERS_MAX unless KEYHOLE_DEEP_QD says otherwise.
const SLOW_DRIVE_GBPS: f64 = 4.0;
/// Shortest load reading time (seconds) before auto-selecting burst depth from measured drive speed.
const AUTO_MIN_BUSY_S: f64 = 0.2;

/// Parsed KEYHOLE_DEEP_QD: `None` means auto (pick from the drive speed measured while loading).
fn deep_qd_setting() -> Option<usize> {
    match std::env::var("KEYHOLE_DEEP_QD").as_deref() {
        Ok("auto") | Err(_) => None,
        Ok(v) => v.parse::<usize>().ok().map(|n| n.clamp(1, READERS_MAX)),
    }
}

/// A read's kind: pushed at the front of the line; moved there later (`hurry`); and, in the log
/// only, reported while the main thread waited for its slot (`wait_for`).
const FRONT: u64 = 1;
const HURRIED: u64 = 2;
pub(super) const WAITED: u64 = 4;
/// And read behind what is waited for: no thread takes it while the line is held (`Readers::hold`).
pub(super) const BEHIND: u64 = 8;

/// A finished read's slot, result, and when it was queued, taken by a thread and done, its kind,
/// the bytes of its matrix, and which one that is.
type Report = (u32, io::Result<()>, [u64; 6]);

/// Blocking reads at a queue depth: each thread has its own unbuffered handle on each file, because
/// Windows serializes the reads made through one synchronous handle. Each finished read
/// reports its slot.
pub(super) struct Readers {
    line: Arc<(Mutex<Line>, Condvar)>,
    pub(super) done: Receiver<Report>,
    pub(super) drive: Arc<Mutex<Drive>>,
    report: Sender<Report>,
    pub(super) files: Vec<PathBuf>,
    other: Option<PathBuf>,
    format: Format,
    t0: Instant,
    auto: bool,
    threads: Mutex<usize>,
}

/// What the drive has given the reader threads since the store opened: the bytes of their matrices, and the time
/// in which at least one read was in a thread's hands (`busy`; `flying` of them now, the first since `since`), in
/// ns from the store's `t0`. Bytes over that time is the rate "while reading" that ssdprobe/ssdlog.py reckons from
/// KEYHOLE_SSD_LOG, kept here without a log: `Store::loaded` says it.
#[derive(Default)]
pub(super) struct Drive {
    flying: usize,
    since: u64,
    pub(super) busy: u64,
    pub(super) bytes: u64,
}

impl Drive {
    /// A read is taken: returns when, read under the lock so that every thread's times are in one order.
    fn take(&mut self, t0: Instant) -> u64 {
        let now = ns(t0);
        if self.flying == 0 {
            self.since = now;
        }
        self.flying += 1;
        now
    }

    /// A read of `bytes` is done (0 if it failed): returns when.
    fn done(&mut self, t0: Instant, bytes: u64) -> u64 {
        let now = ns(t0);
        self.flying -= 1;
        self.bytes += bytes;
        if self.flying == 0 {
            self.busy += now.saturating_sub(self.since);
        }
        now
    }
}

/// The reads no thread has taken yet, in the order they will be taken, and whether the
/// store is gone. The lock is held only to push, take or reorder, never while a thread reads.
struct Line {
    waiting: VecDeque<Read>,
    closed: bool,
    held: bool, // the reads of kind BEHIND stay in the line
    in_flight: usize,
    deep_limit: usize,
}

impl Line {
    /// Allowed concurrency right now: `deep_limit` when a multi-expert burst (>= 9 non-BEHIND reads)
    /// is queued or in flight, otherwise `READERS` so 1-token decode keeps low latency.
    fn limit(&self) -> usize {
        if self.deep_limit <= READERS {
            return self.deep_limit;
        }
        let urgent = self.in_flight + self.waiting.iter().filter(|r| r.kind & BEHIND == 0).count();
        if urgent > READERS { self.deep_limit } else { READERS }
    }

    /// Enqueues one expert's reads in the exact order `push` uses: for `front`, each expert's
    /// matrices stay in order `[0, 1, 2]` and the last expert enqueued lands at the very front.
    fn enqueue(&mut self, reads: [Option<Read>; 3], front: bool) -> usize {
        let mut n = 0usize;
        if front {
            reads.into_iter().flatten().rev().for_each(|r| {
                self.waiting.push_front(Read { kind: FRONT, ..r });
                n += 1;
            });
        } else {
            reads.into_iter().flatten().for_each(|r| {
                self.waiting.push_back(r);
                n += 1;
            });
        }
        n
    }

    /// The next read a thread may take.
    fn next(&mut self) -> Option<Read> {
        if self.in_flight >= self.limit() {
            return None;
        }
        let job = match self.held {
            true => self.waiting.iter().position(|r| r.kind & BEHIND == 0).and_then(|at| self.waiting.remove(at)),
            false => self.waiting.pop_front(),
        };
        if job.is_some() {
            self.in_flight += 1;
        }
        job
    }
}

#[repr(C, align(4096))]
pub(super) struct Page(pub(super) [u8; PAGE]);

impl Readers {
    pub(super) fn new(files: &[PathBuf], other: Option<&Path>, format: Format, t0: Instant) -> io::Result<Readers> {
        let asked = deep_qd_setting();
        let deep_limit = asked.unwrap_or(READERS);
        let threads = deep_limit.max(READERS);
        let line = Arc::new((Mutex::new(Line { waiting: VecDeque::new(), closed: false, held: false, in_flight: 0, deep_limit }), Condvar::new()));
        let (report, done) = channel();
        let drive = Arc::new(Mutex::new(Drive::default()));
        let readers = Readers {
            line,
            done,
            drive,
            report,
            files: files.to_vec(),
            other: other.map(Path::to_path_buf),
            format,
            t0,
            auto: asked.is_none(),
            threads: Mutex::new(0),
        };
        readers.spawn_to(threads)?;
        Ok(readers)
    }

    /// Spawns reader threads until at least `want` exist.
    fn spawn_to(&self, want: usize) -> io::Result<()> {
        let mut have = self.threads.lock().unwrap();
        let open = |path: &Path| super::open_unbuffered(path);
        while *have < want {
            let files = self.files.iter().map(|path| open(path)).collect::<io::Result<Vec<_>>>()?;
            let other = self.other.as_deref().map(open).transpose()?; // KEYHOLE_MIX's other file
            let (line, report, drive, format, t0) = (self.line.clone(), self.report.clone(), self.drive.clone(), self.format, self.t0);
            let (mut own, mut narrow) = (vec![], vec![]); // where a read that is converted lands first; one widened, before that
            let work = move || loop {
                let job = {
                    let (lock, wake) = &*line;
                    let mut line = lock.lock().unwrap();
                    loop {
                        if let Some(job) = line.next() {
                            break job;
                        }
                        if line.closed {
                            return;
                        }
                        line = wake.wait(line).unwrap();
                    }
                };
                let started = drive.lock().unwrap().take(t0);
                let result = carry_out(&files[job.file], other.as_ref(), format, &job, &mut own, &mut narrow);
                let bytes = (job.need - job.skew) as u64;
                let ended = drive.lock().unwrap().done(t0, if result.is_ok() { bytes } else { 0 });
                {
                    let (lock, wake) = &*line;
                    let mut guard = lock.lock().unwrap();
                    guard.in_flight -= 1;
                    if !guard.waiting.is_empty() && guard.in_flight < guard.limit() {
                        wake.notify_all();
                    }
                }
                if report.send((job.slot, result, [job.queued, started, ended, job.kind, bytes, job.part as u64])).is_err() {
                    return;
                }
            };
            std::thread::Builder::new().name("expert reads".into()).spawn(work)?; // stop::CRITICAL
            *have += 1;
        }
        Ok(())
    }

    /// When KEYHOLE_DEEP_QD is unset/auto, raises burst depth to `READERS_MAX` if the load measured
    /// a slower drive (below `SLOW_DRIVE_GBPS` over at least `AUTO_MIN_BUSY_S` of reading).
    pub(super) fn maybe_deepen(&self, rate: f64, busy: f64) {
        if !self.auto || busy < AUTO_MIN_BUSY_S || rate <= 0.0 || rate >= SLOW_DRIVE_GBPS {
            return;
        }
        if self.spawn_to(READERS_MAX).is_err() {
            return;
        }
        self.line.0.lock().unwrap().deep_limit = READERS_MAX;
        println!("  readers: {READERS_MAX} in flight for multi-expert bursts (load measured {rate:.2} GB/s; KEYHOLE_DEEP_QD={READERS}: keep {READERS})");
    }

    /// Queues an expert's reads, one for each matrix it has, at the back of the line, or in their own order at the front.
    pub(super) fn push(&self, reads: [Option<Read>; 3], front: bool) {
        let (lock, wake) = &*self.line;
        lock.lock().unwrap().enqueue(reads, front);
        wake.notify_all();
    }

    /// Queues a batch of experts' reads in one lock acquisition, keeping the exact same order as
    /// calling `push` for each expert in sequence (for `front`, the last expert asked for lands at
    /// the front with its matrices in order).
    pub(super) fn push_many(&self, experts: Vec<[Option<Read>; 3]>, front: bool) {
        if experts.is_empty() {
            return;
        }
        let (lock, wake) = &*self.line;
        let wake_n = {
            let mut line = lock.lock().unwrap();
            let n: usize = experts.into_iter().map(|reads| line.enqueue(reads, front)).sum();
            n.min(line.limit().saturating_sub(line.in_flight))
        };
        if wake_n >= 4 {
            wake.notify_all();
        } else {
            (0..wake_n).for_each(|_| wake.notify_one());
        }
    }

    /// From now on the threads leave the reads of kind BEHIND in the line, or take them again.
    pub(super) fn hold(&self, on: bool) {
        let (lock, wake) = &*self.line;
        if std::mem::replace(&mut lock.lock().unwrap().held, on) && !on {
            wake.notify_all();
        }
    }

    /// Moves the reads into these slots that no thread has taken yet to the front of the line,
    /// keeping their order. Returns how many it moved.
    pub(super) fn hurry(&self, slots: &[u32]) -> usize {
        let mut line = self.line.0.lock().unwrap();
        if line.waiting.is_empty() {
            return 0;
        }
        // Fast path: if every waiting read for `slots` is already at the front (e.g. repeated wait_on),
        // avoid allocating two VecDeques on every completion wakeup.
        let needs_move = line.waiting.iter().any(|r| slots.contains(&r.slot) && r.kind & FRONT == 0);
        if !needs_move {
            let at_front = line.waiting.iter().take_while(|r| slots.contains(&r.slot)).count();
            if line.waiting.iter().skip(at_front).all(|r| !slots.contains(&r.slot)) {
                return at_front;
            }
        }
        let (mut first, rest): (VecDeque<Read>, VecDeque<Read>) = std::mem::take(&mut line.waiting).into_iter().partition(|r| slots.contains(&r.slot));
        let moved = first.len();
        first.iter_mut().filter(|r| r.kind & FRONT == 0).for_each(|r| r.kind = HURRIED);
        first.extend(rest);
        line.waiting = first;
        if line.held {
            self.line.1.notify_all(); // a thread may sleep beside reads that were held
        }
        moved
    }
}

impl Drop for Readers {
    fn drop(&mut self) {
        self.line.0.lock().unwrap().closed = true;
        self.line.1.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::copy::Form;

    fn dummy(slot: u32, part: usize) -> Read {
        Read { file: 0, offset: 0, len: 0, skew: 0, need: 0, to: 0, slot, part, form: Form::File, queued: 0, kind: 0, other: None, hold: 0 }
    }

    #[test]
    fn enqueue_keeps_push_order() {
        let make = || [
            [Some(dummy(0, 0)), Some(dummy(0, 1)), Some(dummy(0, 2))],
            [Some(dummy(1, 0)), Some(dummy(1, 1)), Some(dummy(1, 2))],
            [Some(dummy(2, 0)), None, Some(dummy(2, 2))],
        ];
        let mut front = Line { waiting: VecDeque::new(), closed: false, held: false, in_flight: 0, deep_limit: READERS };
        make().into_iter().for_each(|e| { front.enqueue(e, true); });
        assert_eq!(
            front.waiting.iter().map(|r| (r.slot, r.part)).collect::<Vec<_>>(),
            vec![(2, 0), (2, 2), (1, 0), (1, 1), (1, 2), (0, 0), (0, 1), (0, 2)]
        );
        let mut back = Line { waiting: VecDeque::new(), closed: false, held: false, in_flight: 0, deep_limit: READERS };
        make().into_iter().for_each(|e| { back.enqueue(e, false); });
        assert_eq!(
            back.waiting.iter().map(|r| (r.slot, r.part)).collect::<Vec<_>>(),
            vec![(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0), (2, 2)]
        );
    }
}
