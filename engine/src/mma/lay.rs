//! Which numbers of a 16 x 16 matrix a thread of a subgroup of 64 holds. SPIR-V leaves it to the driver, and how many there are of them too
//! (SPV_KHR_cooperative_matrix: both are implementation-dependent), so the kernels that take a matrix's numbers one by one (`rounded`, `delta16`, `index16`) ask the
//! device (`probe`) and are written for the two answers known:
//!
//! - `Whole`, RDNA3's: thread l holds all 16 numbers of row l % 16 of a left factor and of column l % 16 of a right one, as the 3 others of the same l % 16 do, and
//!   the sums of rows 4 j + l / 16 at column l % 16.
//! - `Split`, RDNA4's: nothing is held twice. Thread l holds four neighbours, from number 0, 8, 4 or 12 on by l / 16, of its row of a left factor, of its column of
//!   a right one and of its column of the sums.

use super::{op, Spv};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lay {
    Whole,
    Split,
}

static LAY: std::sync::OnceLock<Option<Lay>> = std::sync::OnceLock::new();

static THREADS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();

/// The threads of the subgroups that a kernel written for either takes: 32 where the units take their matrices from so few threads too, each of which then has
/// the factors' numbers that a thread of 64 has: they are read twice, not four times. Else 64, and with `Split`, where nothing is read twice.
pub fn threads() -> u32 {
    THREADS.get().copied().unwrap_or(if split() { 64 } else { 32 })
}

/// The device's, None where it is neither; `Whole` before a device was asked.
pub fn lay() -> Option<Lay> {
    LAY.get().copied().unwrap_or(Some(Lay::Whole))
}

/// Asks the device, once a process (`super::as_written`).
pub fn ask(gpu: &crate::gpu::Gpu) -> Option<Lay> {
    let lay = *LAY.get_or_init(|| read(gpu));
    THREADS.get_or_init(|| if lay == Some(Lay::Whole) && gpu.reels && holds_in_32(gpu) { 32 } else { 64 });
    lay
}

/// Takes it for `lay`, to write kernels for another card's compiler (`kbench nemo kernels`), before a device is asked.
pub fn take(lay: Lay) {
    assert!(LAY.set(Some(lay)).is_ok(), "a device was asked before");
}

/// Whether the device is known to split them.
pub fn split() -> bool {
    lay() == Some(Lay::Split)
}

/// `Split`: which four of a tile's 16 numbers threads of l / 16 = `g` hold: 0, 2, 1, 3.
fn quarter(s: &mut Spv, g: u32) -> u32 {
    let u = s.u32t();
    let (c1, c2) = (s.cu(1), s.cu(2));
    let (odd, upper) = (s.umod(g, c2), s.udiv(g, c2));
    let twice = s.op(op::SHIFT_LEFT_LOGICAL, u, &[odd, c1]);
    s.iadd(twice, upper)
}

/// The row of a tile whose sum is component `j` of what a thread of l / 16 = `g` holds, in subgroups of `threads`.
pub fn row_in(s: &mut Spv, threads: u32, g: u32, j: u32) -> u32 {
    if threads == 32 {
        let twice = s.cu(2 * j);
        return s.iadd(twice, g);
    }
    let (a, b) = row(s, g, j);
    let four = s.cu(4);
    let a = s.imul(a, four);
    s.iadd(a, b)
}

/// The row 4 a + b of a tile whose sum is component `j` of what a thread of l / 16 = `g` holds: (a, b).
pub fn row(s: &mut Spv, g: u32, j: u32) -> (u32, u32) {
    let j = s.cu(j);
    if split() { (quarter(s, g), j) } else { (j, g) }
}

/// A factor of type `mat` from the 16 numbers `v` of the thread's row or column: those of them the thread holds.
pub fn factor(s: &mut Spv, mat: u32, g: u32, v: &[u32]) -> u32 {
    assert_eq!(v.len(), 16);
    let h = s.f16t();
    let zero = s.konst(op::CONSTANT, h, &[0]);
    let mut m = s.fill(mat, zero);
    if !split() {
        for (j, &v) in v.iter().enumerate() {
            m = s.op(op::COMPOSITE_INSERT, mat, &[v, m, j as u32]);
        }
        return m;
    }
    let (c1, c2) = (s.cu(1), s.cu(2));
    let (odd, upper) = (s.umod(g, c2), s.udiv(g, c2));
    let (odd, upper) = (s.ieq(odd, c1), s.ieq(upper, c1));
    for j in 0..4 {
        let (low, high) = (s.select(h, odd, v[8 + j], v[j]), s.select(h, odd, v[12 + j], v[4 + j]));
        let one = s.select(h, upper, high, low);
        m = s.op(op::COMPOSITE_INSERT, mat, &[one, m, j as u32]);
    }
    m
}

/// `Split`: a factor of type `mat` from the four numbers `v` that the thread is to hold. Which of a tile's 16 they are is the thread's place (`quarter`); a product does not ask, as long as
/// both its factors have the same number there.
pub fn four(s: &mut Spv, mat: u32, v: &[u32]) -> u32 {
    assert!(split() && v.len() == 4);
    let h = s.f16t();
    let zero = s.konst(op::CONSTANT, h, &[0]);
    let none = s.fill(mat, zero);
    v.iter().enumerate().fold(none, |m, (j, &v)| s.op(op::COMPOSITE_INSERT, mat, &[v, m, j as u32]))
}

/// Whether each half of a subgroup of 32 makes its sums of what its own 16 threads hold: `crate::slabs::own` gives the halves other right factors, and to a thread
/// a row of the left one only where its half makes that row's sums. No specification says so of a card: it is asked, once a process, by such a product of
/// whole numbers.
pub fn halves_apart(gpu: &crate::gpu::Gpu) -> bool {
    static APART: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *APART.get_or_init(|| threads() == 32 && !split() && apart(gpu))
}

fn apart(gpu: &crate::gpu::Gpu) -> bool {
    // Number `i` of row `r` of the left factor, and of column `c` of the right one that half `g` has.
    let (left, right) = (|r: u32, i: u32| (3 * r + 5 * i + 1) % 8, |g: u32, c: u32, i: u32| (7 * c + 3 * i + 5 * g + 3) % 8);
    let mut s = Spv::new([32, 1, 1], &[op::FLOAT16, op::GROUP_NON_UNIFORM, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, f, h) = (s.u32t(), s.f32t(), s.f16t());
    let out = s.storage(0, u, 4);
    let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
    let (ma, mb, mc) = (s.mat(h, op::USE_A), s.mat(h, op::USE_B), s.mat(f, op::USE_ACC));
    let [c2, c8, c16] = [2, 8, 16].map(|v| s.cu(v));
    let (g, column) = (s.udiv(lane, c16), s.umod(lane, c16));
    // (by[0] column + by[1] g + more) % 8 as a 16-bit float.
    let number = |s: &mut Spv, by: [u32; 2], more: u32| {
        let mut all = s.cu(more);
        for (v, by) in [column, g].into_iter().zip(by) {
            let by = s.cu(by);
            let v = s.imul(v, by);
            all = s.iadd(all, v);
        }
        let v = s.umod(all, c8);
        s.op(op::CONVERT_U_TO_F, h, &[v])
    };
    let needed = { let odd = s.umod(column, c2); s.ieq(odd, g) };
    let wrong = s.konst(op::CONSTANT, h, &[super::rounded::half_bits(1000.0)]);
    let rows: Vec<u32> = (0..16).map(|i| { let v = number(&mut s, [3, 0], 5 * i + 1); s.select(h, needed, v, wrong) }).collect();
    let columns: Vec<u32> = (0..16).map(|i| number(&mut s, [7, 5], 3 * i + 3)).collect();
    let (a, b) = (factor(&mut s, ma, g, &rows), factor(&mut s, mb, g, &columns));
    let zero = s.cf(0.0);
    let zero = s.fill(mc, zero);
    let once = s.mma(mc, a, b, zero, 0);
    let twice = s.mma(mc, a, b, once, 0);
    let base = s.imul(lane, c8);
    for j in 0..8 {
        let v = s.op(op::COMPOSITE_EXTRACT, f, &[twice, j]);
        let v = s.bitcast(u, v);
        let j = s.cu(j);
        let at = s.iadd(base, j);
        let p = s.at(op::STORAGE_BUFFER, u, out, at);
        s.store(p, v);
    }
    let kernel = crate::reel::in_subgroups_of(32, || gpu.spirv_kernel(&s.finish(), &[false]));
    let got = told(gpu, &kernel, 32 * 8);
    let sum = |l: u32, j: u32| (0..16).map(|i| 2 * left(2 * j + l / 16, i) * right(l / 16, l % 16, i)).sum::<u32>() as f32;
    (0..32).all(|l| (0..8).all(|j| got[(8 * l + j) as usize] == sum(l, j)))
}

/// What one group of such a kernel writes.
fn told(gpu: &crate::gpu::Gpu, kernel: &wgpu::ComputePipeline, words: usize) -> Vec<f32> {
    let out = gpu.storage(words as u64 * 4);
    let bind = gpu.bind(kernel, &[&out]);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    crate::gpu::run(&mut encoder.begin_compute_pass(&Default::default()), kernel, &bind, (1, 1));
    let mut got = vec![0f32; words];
    gpu.finish(encoder, &out, &gpu.staging(words as u64 * 4), &mut got);
    got
}

/// u32s a thread writes of each matrix: how many numbers it holds, and up to 16 of them.
const EACH: usize = 17;

/// Thread l's components of a left factor, a right one and a matrix of sums whose number (r, c) is 16 r + c, at EACH (3 l + which), for `threads` of them; and
/// behind these the same of the product of the two and the third.
fn probe(threads: u32) -> Vec<u32> {
    let mut s = Spv::new([threads, 1, 1], &[op::FLOAT16, op::GROUP_NON_UNIFORM, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, i, f, h) = (s.u32t(), s.i32t(), s.f32t(), s.f16t());
    let out = s.storage(0, u, 4);
    let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
    let [c0, c1, c4, c16] = [0, 1, 4, 16].map(|v| s.cu(v));
    let tables = [h, f].map(|of| (of, s.shared(of, 256)));
    for part in 0..256 / threads {
        let o = s.cu(threads * part);
        let at = s.iadd(lane, o);
        for (of, table) in tables {
            let v = s.op(op::CONVERT_U_TO_F, of, &[at]);
            let p = s.at(op::WORKGROUP, of, table, at);
            s.store(p, v);
        }
    }
    s.barrier();
    for (which, usage) in [op::USE_A, op::USE_B, op::USE_ACC].into_iter().enumerate() {
        let (of, table) = tables[(usage == op::USE_ACC) as usize];
        let ty = s.mat(of, usage);
        let p = s.at(op::WORKGROUP, of, table, c0);
        let m = s.mload(ty, p, op::ROW_MAJOR, c16);
        let held = s.local(ty);
        s.store(held, m);
        let each = s.cu(3 * EACH as u32);
        let base = s.imul(lane, each);
        let over = s.cu((EACH * which) as u32);
        let base = s.iadd(base, over);
        let len = s.op(op::COOPERATIVE_MATRIX_LENGTH, u, &[ty]);
        let p = s.at(op::STORAGE_BUFFER, u, out, base);
        s.store(p, len);
        let some = s.umin(len, c16);
        let first = s.iadd(base, c1);
        let tell = |s: &mut Spv, j: u32, v: u32| {
            let v = s.op(op::CONVERT_F_TO_S, i, &[v]);
            let v = s.bitcast(u, v);
            let at = s.iadd(first, j);
            let p = s.at(op::STORAGE_BUFFER, u, out, at);
            s.store(p, v);
        };
        // The first four by name: every thread of 64 holds as many. An RX 9000 card's driver under Windows reads a kernel's own array wrong where a loop's
        // counter indexes it (`crate::unroll`), and there these are all.
        for j in 0..4 {
            let v = s.op(op::COMPOSITE_EXTRACT, of, &[m, j]);
            let j = s.cu(j);
            tell(&mut s, j, v);
        }
        s.range(c4, some, c1, |s, j| {
            let p = s.at(op::FUNCTION_CLASS, of, held, j);
            let v = s.load(of, p);
            tell(s, j, v);
        });
    }
    s.finish()
}

/// What `probe` finds, in subgroups of `threads`.
fn probed(gpu: &crate::gpu::Gpu, threads: usize) -> Vec<f32> {
    let kernel = crate::reel::in_subgroups_of(if threads == 32 { 32 } else { 0 }, || gpu.spirv_kernel(&probe(threads as u32), &[false]));
    told(gpu, &kernel, threads * 3 * EACH)
}

/// Whether in subgroups of 32 thread l holds the 16 numbers of row l % 16 of a left factor, those of column l % 16 of a right one, and the sums of rows
/// 2 j + l / 16 at column l % 16.
fn holds_in_32(gpu: &crate::gpu::Gpu) -> bool {
    let got = probed(gpu, 32);
    let bits = |l: usize, which: usize| got[EACH * (3 * l + which)..][..EACH].iter().map(|v| v.to_bits() as usize).collect::<Vec<_>>();
    (0..32).all(|l| {
        let (row, column, sums) = (bits(l, 0), bits(l, 1), bits(l, 2));
        [row[0], column[0], sums[0]] == [16, 16, 8] && (0..16).all(|j| row[1 + j] == 16 * (l % 16) + j && column[1 + j] == 16 * j + l % 16) && (0..8).all(|j| sums[1 + j] == 16 * (2 * j + l / 16) + l % 16)
    })
}

fn read(gpu: &crate::gpu::Gpu) -> Option<Lay> {
    let got = probed(gpu, 64);
    // Whether every thread l holds `count` numbers of matrix `which`, component j that of (row, column) `of(l, j)`.
    let holds = |which: usize, count: usize, of: &dyn Fn(usize, usize) -> (usize, usize)| {
        (0..64).all(|l| {
            let own = &got[EACH * (3 * l + which)..][..EACH];
            own[0].to_bits() as usize == count
                && (0..count).all(|j| {
                    let (r, c) = of(l, j);
                    own[1 + j].to_bits() as usize == 16 * r + c
                })
        })
    };
    let begins = |l: usize| [0, 8, 4, 12][l / 16];
    if holds(0, 16, &|l, j| (l % 16, j)) && holds(1, 16, &|l, j| (j, l % 16)) && holds(2, 4, &|l, j| (4 * j + l / 16, l % 16)) {
        return Some(Lay::Whole);
    }
    let split = holds(0, 4, &|l, j| (l % 16, begins(l) + j)) && [1, 2].iter().all(|&which| holds(which, 4, &|l, j| (begins(l) + j, l % 16)));
    split.then_some(Lay::Split)
}
