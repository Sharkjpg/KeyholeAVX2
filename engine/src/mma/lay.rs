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

/// The device's, None where it is neither; `Whole` before a device was asked.
pub fn lay() -> Option<Lay> {
    LAY.get().copied().unwrap_or(Some(Lay::Whole))
}

/// Asks the device, once a process (`super::as_written`).
pub fn ask(gpu: &crate::gpu::Gpu) -> Option<Lay> {
    *LAY.get_or_init(|| read(gpu))
}

/// Takes it for `lay`, to write kernels for another card's compiler (`kbench nemo kernels`), before a device is asked.
pub fn take(lay: Lay) {
    assert!(LAY.set(Some(lay)).is_ok(), "a device was asked before");
}

/// SPIR-V's OpCompositeInsert.
const COMPOSITE_INSERT: u32 = 82;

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
            m = s.op(COMPOSITE_INSERT, mat, &[v, m, j as u32]);
        }
        return m;
    }
    let (c1, c2) = (s.cu(1), s.cu(2));
    let (odd, upper) = (s.umod(g, c2), s.udiv(g, c2));
    let (odd, upper) = (s.ieq(odd, c1), s.ieq(upper, c1));
    for j in 0..4 {
        let (low, high) = (s.select(h, odd, v[8 + j], v[j]), s.select(h, odd, v[12 + j], v[4 + j]));
        let one = s.select(h, upper, high, low);
        m = s.op(COMPOSITE_INSERT, mat, &[one, m, j as u32]);
    }
    m
}

/// u32s a thread writes of each matrix: how many numbers it holds, and up to 16 of them.
const EACH: usize = 17;

/// Thread l's components of a left factor, a right one and a matrix of sums whose number (r, c) is 16 r + c, at EACH (3 l + which).
fn probe() -> Vec<u32> {
    let mut s = Spv::new([64, 1, 1], &[op::FLOAT16, op::GROUP_NON_UNIFORM, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, i, f, h) = (s.u32t(), s.i32t(), s.f32t(), s.f16t());
    let out = s.storage(0, u, 4);
    let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
    let [c0, c1, c4, c16] = [0, 1, 4, 16].map(|v| s.cu(v));
    let tables = [h, f].map(|of| (of, s.shared(of, 256)));
    for part in 0..4 {
        let o = s.cu(64 * part);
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

fn read(gpu: &crate::gpu::Gpu) -> Option<Lay> {
    let kernel = gpu.spirv_kernel(&probe(), &[false]);
    let words = 64 * 3 * EACH;
    let out = gpu.storage(words as u64 * 4);
    let bind = gpu.bind(&kernel, &[&out]);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    crate::gpu::run(&mut encoder.begin_compute_pass(&Default::default()), &kernel, &bind, (1, 1));
    let mut got = vec![0f32; words];
    gpu.finish(encoder, &out, &gpu.staging(words as u64 * 4), &mut got);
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
