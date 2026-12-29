//! NemoChonk-Nano's DeltaProduct (nemo_kernels/delta.rs) by chunks of `CHUNK` positions, its walk on AMD's matrix units with 16-bit factors and its sums and the
//! state in f32 (KEYHOLE_READ16). **The arithmetic is not the engine's**, as `rounded`'s is not.
//!
//! A position makes three updates of a head's state S, so a chunk has 30: rows of K, the keys normed. With gamma_u the decays from the chunk's start to update u's
//! position, kappa_u those from there to its end, and rho those between two positions:
//!
//! ```text
//! P = K S            Y = Q S
//! D = T (V - gamma P)            T = (I + B (rho o K K') below the diagonal)^-1 B, in two halves of 16 updates and what is between them
//! o = gamma Y + M D              M = rho o Q K' up to the position's own updates
//! S = gamma_end S + K' (kappa D)
//! ```
//!
//! `nemo_kernels::delta::sixteen::prep` makes what the walk multiplies by, once for each chunk and head; the walk goes through a head's chunks in their order, a
//! subgroup for 16 of its 64 columns.

use super::super::{lay, op, Spv};
use super::{COMPOSITE_INSERT, DK, Kit, SHUFFLE};

/// Positions of a chunk, and its updates; both factors have whole tiles of 16 rows, the last of zeros.
pub const CHUNK: u32 = 10;
pub const UPDATES: u32 = 3 * CHUNK;
/// Columns of a head's state.
pub const DV: u32 = 64;
/// Where a chunk's numbers for one head lie, in vec4 of 16 bytes: K, K turned, Q, T and M as 16-bit floats in tiles of 16 rows, [tile][16 bytes of a row][row], which
/// the walk has in workgroup memory; then in f32 gamma and kappa by update and gamma by position, [tile][l / 16], the four rows that a thread's sums are of, and
/// gamma at the end; V [column][l / 16] and silu(gate) [l / 16][two columns] as 16-bit floats, for the same rows.
pub const K_AT: u32 = 0;
pub const TURNED_AT: u32 = 512;
pub const Q_AT: u32 = 1024;
pub const T_AT: u32 = 1280;
pub const M_AT: u32 = 1408;
pub const SHARED: u32 = 1472;
pub const GAMMA_AT: u32 = SHARED;
pub const KAPPA_AT: u32 = GAMMA_AT + 8;
pub const BY_POSITION_AT: u32 = KAPPA_AT + 8;
pub const END_AT: u32 = BY_POSITION_AT + 4;
pub const V_AT: u32 = END_AT + 4;
pub const GATE_AT: u32 = V_AT + 4 * DV;
/// Vec4 of a chunk and head.
pub const EACH: u32 = GATE_AT + 2 * DV;

pub const MARKER: &str = "mma product16 ";

/// Subgroups of a workgroup, each with 16 of the state's columns.
const WAVES: u32 = DV / 16;

/// The walk of every chunk of a run for one of so many heads. Bindings: the run's `Pos`, the prep's numbers [chunk][head][EACH], the state
/// [copy][head][key][value], the heads before their norm [row][head][value]. Dispatch (heads, 1, 1).
pub fn walk(heads: u32) -> Vec<u32> {
    let threads = 64 * WAVES;
    let mut s = Spv::new([threads, 1, 1], &[op::FLOAT16, op::GROUP_NON_UNIFORM, SHUFFLE, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, f, h) = (s.u32t(), s.f32t(), s.f16t());
    let h2 = s.ty(op::TYPE_VECTOR, &[h, 2]);
    let u3 = s.ty(op::TYPE_VECTOR, &[u, 3]);
    let u4 = s.ty(op::TYPE_VECTOR, &[u, 4]);
    let pp = s.uniform4(0);
    let numbers = s.storage(1, u4, 16);
    s.decorate(numbers, &[op::NON_WRITABLE]);
    let state = s.storage(2, f, 4);
    let out = s.storage(3, f, 4);
    let group = s.builtin(u3, op::WORKGROUP_ID);
    let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let wave = s.builtin(u, op::SUBGROUP_ID);
    let share = SHARED.div_ceil(threads);
    let lds = s.shared(u4, share * threads);
    let (ma, mb, mc) = (s.mat(h, op::USE_A), s.mat(h, op::USE_B), s.mat(f, op::USE_ACC));
    let (zero, zero_h) = (s.cf(0.0), s.konst(op::CONSTANT, h, &[0]));
    let (zero_b, zero_c) = (s.fill(mb, zero_h), s.fill(mc, zero));
    let [c0, c1, c2, c4, c16] = [0, 1, 2, 4, 16].map(|v| s.cu(v));
    let (chunk, heads_c, dv, dk) = (s.cu(CHUNK), s.cu(heads), s.cu(DV), s.cu(DK));
    let head = s.op(op::COMPOSITE_EXTRACT, u, &[group, 0]);
    let (g, own) = (s.udiv(lane, c16), s.umod(lane, c16));
    let column = s.imul(wave, c16);
    let column = s.iadd(column, own);
    let (bit0, bit1) = (s.op(op::BITWISE_AND, u, &[g, c1]), s.op(op::BITWISE_AND, u, &[g, c2]));
    let (odd, upper) = (s.ieq(bit0, c1), s.ieq(bit1, c2));
    let kit = Kit { u, f, h, h2, mb, mc, zero_b, zero_c, g, odd, upper };
    let (count, copy, to) = (s.field(pp, 1), s.field(pp, 2), s.field(pp, 3));
    let nine = s.cu(CHUNK - 1);
    let total = s.iadd(count, nine);
    let total = s.udiv(total, chunk);
    let last_chunk = s.op(op::I_SUB, u, &[total, c1]);
    // The rows of a tile whose sums a thread holds.
    let rows = [0, 1, 2, 3].map(|e| {
        let (a, b) = lay::row(&mut s, g, e);
        let a = s.imul(a, c4);
        s.iadd(a, b)
    });
    let state_at = |s: &mut Spv, copy: u32, m: u32, e: usize| -> u32 {
        let at = s.imul(copy, heads_c);
        let at = s.iadd(at, head);
        let at = s.imul(at, dk);
        let row = s.cu(16 * m);
        let at = s.iadd(at, row);
        let at = s.iadd(at, rows[e]);
        let at = s.imul(at, dv);
        let at = s.iadd(at, column);
        s.at(op::STORAGE_BUFFER, f, state, at)
    };
    let held: Vec<u32> = (0..DK / 16).map(|_| s.local(mc)).collect();
    for (m, &var) in held.iter().enumerate() {
        let v = [0, 1, 2, 3].map(|e| {
            let p = state_at(&mut s, copy, m as u32, e);
            s.load(f, p)
        });
        let v = kit.sum_of(&mut s, v);
        s.store(var, v);
    }
    let words = |s: &mut Spv, v: &[u32]| -> Vec<u32> { v.iter().flat_map(|&v| (0..4).map(|e| s.op(op::COMPOSITE_EXTRACT, u, &[v, e])).collect::<Vec<_>>()).collect() };
    // The 16 numbers from `line` on of this thread's row of the tile that begins at `from` of workgroup memory.
    let row_of = |s: &mut Spv, from: u32, line: u32| -> Vec<u32> {
        let v: Vec<u32> = (0..2)
            .map(|e| {
                let o = s.cu(from + 16 * (2 * line + e));
                let at = s.iadd(own, o);
                let p = s.at(op::WORKGROUP, u4, lds, at);
                s.load(u4, p)
            })
            .collect();
        words(s, &v)
    };
    // What a thread holds of the next chunk: its share of workgroup memory, and the numbers of its rows and columns.
    let next: Vec<u32> = (0..share).map(|_| s.local(u4)).collect();
    let next_own: Vec<u32> = (0..8).map(|_| s.local(u4)).collect();
    let by_g = [GAMMA_AT, GAMMA_AT + 4, KAPPA_AT, KAPPA_AT + 4, BY_POSITION_AT];
    let each = s.cu(EACH);
    let conditions = std::cell::Cell::new(0u32);
    let ask = |s: &mut Spv, k: u32| {
        let base = s.imul(k, heads_c);
        let base = s.iadd(base, head);
        let base = s.imul(base, each);
        conditions.set(conditions.get() + 1);
        let other = s.cu(0xffff_f000 + conditions.get());
        let boolean = s.boolean();
        let holds = s.op(op::I_NOT_EQUAL, boolean, &[count, other]); // always, which the compiler cannot know: the loads stay in a block of their own
        s.when(holds, |s| {
            let take = |s: &mut Spv, var: u32, at: u32| {
                let at = s.iadd(base, at);
                let p = s.at(op::STORAGE_BUFFER, u4, numbers, at);
                let v = s.load(u4, p);
                s.store(var, v);
            };
            for (e, &var) in next.iter().enumerate() {
                let o = s.cu(e as u32 * threads);
                let at = s.iadd(tid, o);
                take(s, var, at);
            }
            for (&var, from) in next_own.iter().zip(by_g) {
                let from = s.cu(from);
                let at = s.iadd(from, g);
                take(s, var, at);
            }
            let end = s.cu(END_AT);
            take(s, next_own[5], end);
            let (from, at) = (s.cu(V_AT), s.imul(column, c4));
            let at = s.iadd(at, g);
            let at = s.iadd(at, from);
            take(s, next_own[6], at);
            let (from, half) = (s.cu(GATE_AT), s.cu(DV / 2));
            let at = s.imul(g, half);
            let two = s.udiv(column, c2);
            let at = s.iadd(at, two);
            let at = s.iadd(at, from);
            take(s, next_own[7], at);
        });
    };
    ask(&mut s, c0);
    s.range(c0, total, c1, |s, k| {
        s.barrier();
        for (e, &var) in next.iter().enumerate() {
            let v = s.load(u4, var);
            let o = s.cu(e as u32 * threads);
            let at = s.iadd(tid, o);
            let p = s.at(op::WORKGROUP, u4, lds, at);
            s.store(p, v);
        }
        s.barrier();
        let mine: Vec<u32> = next_own.iter().map(|&var| s.load(u4, var)).collect();
        let then = s.iadd(k, c1);
        let then = s.umin(then, last_chunk);
        ask(s, then);
        let floats = |s: &mut Spv, v: u32| -> [u32; 4] {
            [0, 1, 2, 3].map(|e| {
                let bits = s.op(op::COMPOSITE_EXTRACT, u, &[v, e]);
                s.bitcast(f, bits)
            })
        };
        // Four 16-bit floats in two words.
        let four = |s: &mut Spv, two: [u32; 2]| -> [u32; 4] {
            let pairs = two.map(|w| s.bitcast(h2, w));
            [0, 1, 2, 3].map(|e| {
                let v = s.op(op::COMPOSITE_EXTRACT, h, &[pairs[e / 2], e as u32 % 2]);
                s.op(op::F_CONVERT, f, &[v])
            })
        };
        let gamma = [floats(s, mine[0]), floats(s, mine[1])];
        let kappa = [floats(s, mine[2]), floats(s, mine[3])];
        let by_position = floats(s, mine[4]);
        let decay = floats(s, mine[5])[0];
        let w = words(s, &[mine[6]]);
        let v = [four(s, [w[0], w[1]]), four(s, [w[2], w[3]])];
        let w = words(s, &[mine[7]]);
        let second = s.umod(column, c2);
        let second = s.ieq(second, c1);
        let w = [s.select(u, second, w[2], w[0]), s.select(u, second, w[3], w[1])];
        let gate = four(s, w);
        // P and Y, 16 numbers of the keys a step.
        let mut p = [zero_c; 2];
        let mut y = zero_c;
        for (m, &var) in held.iter().enumerate() {
            let left = [K_AT, K_AT + 256, Q_AT].map(|at| row_of(s, at, m as u32));
            let sum = s.load(mc, var);
            let sum = kit.four(s, sum);
            let right = kit.to_b(s, sum);
            let left = left.map(|row| kit.factor(s, ma, &row));
            p = [0, 1].map(|a| s.mma(mc, left[a], right, p[a], 0));
            y = s.mma(mc, left[2], right, y, 0);
        }
        // D = T (V - gamma P).
        let t = [0, 2, 3].map(|line| {
            let row = row_of(s, T_AT, line);
            kit.factor(s, ma, &row)
        });
        let [r0, r1] = [0, 1].map(|a| {
            let p = kit.four(s, p[a]);
            [0, 1, 2, 3].map(|e| {
                let minus = s.fneg(gamma[a][e]);
                s.fma(minus, p[e], v[a][e])
            })
        });
        let r0 = kit.to_b(s, r0);
        // By halves: what the first 16 updates did is taken from the others' values.
        let d0 = s.mma(mc, t[0], r0, zero_c, 0);
        let d0 = kit.four(s, d0);
        let first = kit.to_b(s, d0);
        let took = s.mma(mc, t[1], first, zero_c, 0);
        let took = kit.four(s, took);
        let r1 = [0, 1, 2, 3].map(|e| s.op(op::F_SUB, f, &[r1[e], took[e]]));
        let r1 = kit.to_b(s, r1);
        let d1 = s.mma(mc, t[2], r1, zero_c, 0);
        let d1 = kit.four(s, d1);
        let d = [d0, d1];
        // The outputs.
        let right = [first, kit.to_b(s, d1)];
        let y = kit.four(s, y);
        let y = [0, 1, 2, 3].map(|e| s.fmul(y[e], by_position[e]));
        let mut o = kit.sum_of(s, y);
        for (b, &right) in right.iter().enumerate() {
            let row = row_of(s, M_AT, b as u32);
            let left = kit.factor(s, ma, &row);
            o = s.mma(mc, left, right, o, 0);
        }
        let o = kit.four(s, o);
        let start = s.imul(k, chunk);
        let left = s.op(op::I_SUB, u, &[count, start]);
        let n = s.umin(left, chunk);
        let scale = s.cf((1.0 / 128f64.sqrt()) as f32);
        for (e, &o) in o.iter().enumerate() {
            let live = s.ult(rows[e], n);
            s.when(live, |s| {
                let at = s.iadd(start, rows[e]);
                let at = s.imul(at, heads_c);
                let at = s.iadd(at, head);
                let at = s.imul(at, dv);
                let at = s.iadd(at, column);
                let p = s.at(op::STORAGE_BUFFER, f, out, at);
                let o = s.fmul(o, scale);
                let o = s.fmul(o, gate[e]);
                s.store(p, o);
            });
        }
        // The state behind the chunk.
        let right = [0, 1].map(|a| {
            let d = [0, 1, 2, 3].map(|e| s.fmul(d[a][e], kappa[a][e]));
            kit.to_b(s, d)
        });
        for (m, &var) in held.iter().enumerate() {
            let left = [0, 1].map(|b| {
                let row = row_of(s, TURNED_AT + 64 * m as u32, b);
                kit.factor(s, ma, &row)
            });
            let before = s.load(mc, var);
            let mut sum = s.op(op::MATRIX_TIMES_SCALAR, mc, &[before, decay]);
            for (&left, &right) in left.iter().zip(&right) {
                sum = s.mma(mc, left, right, sum, 0);
            }
            s.store(var, sum);
        }
    });
    for (m, &var) in held.iter().enumerate() {
        let sum = s.load(mc, var);
        let v = kit.four(&mut s, sum);
        for (e, v) in v.into_iter().enumerate() {
            let p = state_at(&mut s, to, m as u32, e);
            s.store(p, v);
        }
    }
    let _ = COMPOSITE_INSERT;
    s.finish()
}
