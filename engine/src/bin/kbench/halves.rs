//! A long piece's product on AMD's matrix units with every number of the input as two halves of 16 bits (`kbench halves`): is it faster than
//! the kernels of f32 that NemoChonk-Nano's products take, and is its error no larger?
//!
//!   kbench halves [count=1024] [rounds=5] [size=ROWSxCOLS,...] [packings=Q8_0,IQ4_XS] [forms=64x64x4x4,...] [cut=N]
//!
//! The arithmetic. A position's numbers are scaled by one power of two so that the largest lies in [2^14, 2^15); a number is then
//! hi + lo, hi the nearest 16-bit float and lo the nearest one to what is left, together some 22 bits of its 24 (`CUT`, one pass over
//! the input, whose time counts). A weight's code (int8, or one of IQ4_XS's levels) is a 16-bit float exactly. The units add the products of a block of 32
//! weights with all hi and then with all lo into an f32; the sum times the block's scale goes into the output by a fused multiply-add, block
//! after block. The product of two 16-bit floats is exact in f32, but the units do not add as f32 does (`kbench mma probe`), so the
//! CPU cannot repeat these sums: the error is held against f64, beside that of the kernel in use.
//!
//! It was not taken: 12.2 T multiply-adds a second at best on 4,096 x 3,072 in Q8_0, below what the f32 kernels make since (11.5 to 12.1 T with the
//! CPU's bits), and a mean error of 1.6e-8 for 9.0e-9 (docs/negative-results.md, "NemoChonk-Nano").
//!
//! A form is ROWSxPOSITIONSxTILESxTILES as `mma::Shape`'s, with a 2 behind it for two stages of workgroup memory. `cut`: 1 leaves out the
//! weights' loads and decoding, 2 the input's, 4 the sums' end (timing only).

use crate::kq::{alternation, pass, read_back};
use crate::model::Rng;
use keyhole_engine::gpu::Gpu;
use keyhole_engine::kquants::Kq;
use keyhole_engine::mma::{self, Spv, op};
use keyhole_engine::nemo_kernels::products::{self, End, Weights};
use keyhole_engine::precise;
use wgpu::BufferUsages;

const LEVELS: [i32; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// Where number i % 4 of each four lies: the even ones side by side, then the odd ones, as the bytes of a word are taken apart.
const SLOT: [u32; 4] = [0, 2, 1, 3];

#[derive(Clone, Copy, Debug)]
struct Form {
    rt: u32,
    pt: u32,
    tr: u32,
    tp: u32,
    two: bool,
}

impl std::str::FromStr for Form {
    type Err = String;
    fn from_str(s: &str) -> Result<Form, String> {
        let n: Vec<u32> = s.split('x').map(|n| n.parse().map_err(|_| format!("{s}: ROWSxPOSITIONSxTILESxTILES[x2]"))).collect::<Result<_, _>>()?;
        match n[..] {
            [rt, pt, tr, tp] => Ok(Form { rt, pt, tr, tp, two: false }),
            [rt, pt, tr, tp, 2] => Ok(Form { rt, pt, tr, tp, two: true }),
            _ => Err(format!("{s}: ROWSxPOSITIONSxTILESxTILES[x2]")),
        }
    }
}

impl Form {
    fn threads(&self) -> u32 {
        64 * (self.rt / (16 * self.tr)) * (self.pt / (16 * self.tp))
    }
    fn bytes(&self) -> u32 {
        (1 + self.two as u32) * (self.rt * 64 + self.pt * 128 + self.rt * 4)
    }
    fn grid(&self, rows: usize, count: usize) -> (u32, u32, u32) {
        (count.div_ceil(self.pt as usize) as u32, rows.div_ceil(self.rt as usize) as u32, 1)
    }
}

/// The input's halves: [position][block of 32][hi: 16 words, lo: 16 words], a word two numbers of 16 bits; and by position the power of two that
/// undoes the scaling.
const CUT: &str = "
struct Pos { pos: u32, count: u32, copy: u32, to: u32 }
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read_write> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> halves: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read_write> down: array<f32>;
override ROW: u32;
var<workgroup> most: atomic<u32>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    if (lane == 0u) {
        atomicStore(&most, 0u);
    }
    workgroupBarrier();
    let p = group.x;
    if (p >= pp.count) {
        return;
    }
    var m = vec4<u32>();
    for (var i = lane; i < ROW; i += 256u) {
        m = max(m, bitcast<vec4<u32>>(x[p * ROW + i]) & vec4<u32>(0x7fffffffu));
    }
    atomicMax(&most, max(max(m.x, m.y), max(m.z, m.w)));
    workgroupBarrier();
    let e = i32(atomicLoad(&most) >> 23u);
    let up = u32(clamp(268 - e, 1, 253));
    let by = bitcast<f32>(up << 23u);
    if (lane == 0u) {
        down[p] = bitcast<f32>((254u - up) << 23u);
    }
    for (var i = lane; i < ROW; i += 256u) {
        let v = x[p * ROW + i] * by;
        let hi = vec2<u32>(pack2x16float(v.xz), pack2x16float(v.yw));
        let a = unpack2x16float(hi.x);
        let b = unpack2x16float(hi.y);
        let left = v - vec4<f32>(a.x, b.x, a.y, b.y);
        let at = p * ROW * 2u + (i / 8u) * 16u + i % 8u;
        halves[at] = hi;
        halves[at + 8u] = vec2<u32>(pack2x16float(left.xz), pack2x16float(left.yw));
    }
}
";

/// The product y = W x for `rows` rows of `blocks` blocks of 32 weights, in Q8_0 or with `nibbles` in IQ4_XS as VRAM holds them. Bindings: the
/// run's uniform, w, the input's halves, y, and the positions' powers of two (`CUT`).
fn product(rows: u32, blocks: u32, nibbles: bool, sh: Form, cut: u32) -> Vec<u32> {

    let Form { rt, pt, tr, tp, two } = sh;
    let (wr, wp) = (rt / (16 * tr), pt / (16 * tp));
    let threads = sh.threads();
    assert!(threads >= rt && rt % (16 * tr) == 0 && pt % (16 * tp) == 0 && wr * wp > 0, "{sh:?}");
    let stages = 1 + two as u32;
    let mut s = Spv::new([threads, 1, 1], &[op::FLOAT16, op::GROUP_NON_UNIFORM, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, i, f, h) = (s.u32t(), s.i32t(), s.f32t(), s.f16t());
    let h2 = s.ty(op::TYPE_VECTOR, &[h, 2]);
    let u3 = s.ty(op::TYPE_VECTOR, &[u, 3]);
    let u4 = s.ty(op::TYPE_VECTOR, &[u, 4]);
    let v4 = s.ty(op::TYPE_VECTOR, &[f, 4]);
    let pp = s.uniform4(0);
    let w = s.storage(1, u4, 16);
    let x = s.storage(2, u4, 16);
    let y = s.storage(3, f, 4);
    let down = s.storage(4, f, 4);
    let group = s.builtin(u3, op::WORKGROUP_ID);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let wave = s.builtin(u, op::SUBGROUP_ID);
    let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
    // Workgroup memory: the weights [16 of a block][row][16], the halves [half][16 of a block][position][16], the rows' scales as a thread
    // holds its tiles' components (`mma::placed`), and IQ4_XS's levels for the two codes of a byte.
    let aq = s.shared(h, stages * rt * 32);
    let bq = s.shared(h, stages * pt * 64);
    let dl = s.shared(v4, stages * rt / 4);
    let (level, pairs) = if nibbles { (s.shared(h, 16), s.shared(h2, 256)) } else { (0, 0) };
    let (ma, mb, mc) = (s.mat(h, op::USE_A), s.mat(h, op::USE_B), s.mat(f, op::USE_ACC));
    let zero = s.cf(0.0);
    let zc = s.fill(mc, zero);
    let (c0, c1, c2, c4, c8, c16) = (s.cu(0), s.cu(1), s.cu(2), s.cu(4), s.cu(8), s.cu(16));
    let minus = s.konst(op::CONSTANT, h, &[0xe480]); // -1152
    let minus = s.konst(op::CONSTANT_COMPOSITE, h2, &[minus, minus]);
    let gx = s.op(op::COMPOSITE_EXTRACT, u, &[group, 0]);
    let gy = s.op(op::COMPOSITE_EXTRACT, u, &[group, 1]);
    let (rt_c, pt_c, blocks_c) = (s.cu(rt), s.cu(pt), s.cu(blocks));
    let rbase = s.imul(gy, rt_c);
    let first = s.imul(gx, pt_c);
    let count = s.field(pp, 1);
    let last_row = s.cu(rows - 1);
    let last_pos = s.op(op::I_SUB, u, &[count, c1]);
    let (wr_c, tr_c, tp_c) = (s.cu(wr), s.cu(tr), s.cu(tp));
    let wrow = s.umod(wave, wr_c);
    let wpos = s.udiv(wave, wr_c);
    let g = s.udiv(lane, c16);
    let n = s.umod(lane, c16);
    let tot: Vec<Vec<Vec<u32>>> = (0..tr).map(|_| (0..tp).map(|_| (0..4).map(|_| s.local(f)).collect()).collect()).collect();
    let aw = if nibbles { 1 } else { 2 }; // vec4s of a row's block
    let (an, xn) = ((rt * aw).div_ceil(threads), (pt * 8).div_ceil(threads));
    let next_a: Vec<u32> = (0..an).map(|_| s.local(u4)).collect();
    let next_x: Vec<u32> = (0..xn).map(|_| s.local(u4)).collect();
    let next_d = [s.local(u), s.local(u)];
    let held: Vec<Vec<u32>> = (0..tr).map(|_| (0..tp).map(|_| s.local(mc)).collect()).collect();
    if nibbles {
        let few = s.ult(tid, c16);
        s.when(few, |s| {
            let half_of = |s: &mut Spv, v: i32| {
                let one = s.cf(v as f32);
                s.op(op::F_CONVERT, h, &[one])
            };
            let mut value = half_of(s, LEVELS[15]);
            for (at, &v) in LEVELS.iter().enumerate().take(15) {
                let c = s.cu(at as u32);
                let is = s.ieq(tid, c);
                let v = half_of(s, v);
                value = s.select(h, is, v, value);
            }
            let p = s.at(op::WORKGROUP, h, level, tid);
            s.store(p, value);
        });
        s.barrier();
        for own in 0..256u32.div_ceil(threads) {
            let o = s.cu(own * threads);
            let at = s.iadd(tid, o);
            let c15 = s.cu(15);
            let low = s.op(op::BITWISE_AND, u, &[at, c15]);
            let high = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[at, c4]);
            let high = s.op(op::BITWISE_AND, u, &[high, c15]);
            let (pl, ph) = (s.at(op::WORKGROUP, h, level, low), s.at(op::WORKGROUP, h, level, high));
            let (vl, vh) = (s.load(h, pl), s.load(h, ph));
            let both = s.op(op::COMPOSITE_CONSTRUCT, h2, &[vl, vh]);
            let c256 = s.cu(256);
            let inside = s.ult(at, c256);
            s.when(inside, |s| {
                let p = s.at(op::WORKGROUP, h2, pairs, at);
                s.store(p, both);
            });
        }
        s.barrier();
    }
    for &v in tot.iter().flatten().flatten() {
        s.store(v, zero);
    }
    // Word `at` of a buffer of vec4s of words.
    let word = |s: &mut Spv, of: u32, at: u32| -> u32 {
        let p = s.ptr(op::STORAGE_BUFFER, u);
        let (v, c) = (s.udiv(at, c4), s.umod(at, c4));
        let at = s.op(op::ACCESS_CHAIN, p, &[of, c0, v, c]);
        s.load(u, at)
    };
    // `work` for the thread's k-th of `all` places, where there is one.
    let mine = |s: &mut Spv, k: u32, all: u32, work: &mut dyn FnMut(&mut Spv, u32)| {
        let o = s.cu(threads * k);
        let at = s.iadd(tid, o);
        if threads * (k + 1) <= all {
            return work(s, at);
        }
        let all = s.cu(all);
        let inside = s.ult(at, all);
        s.when(inside, |s| work(s, at));
    };
    let fetch = |s: &mut Spv, b: u32| {
        if cut & 1 == 0 {
            for (k, &var) in next_a.iter().enumerate() {
                mine(s, k as u32, rt * aw, &mut |s, at| {
                    let aw_c = s.cu(aw);
                    let (row, part) = (s.udiv(at, aw_c), s.umod(at, aw_c));
                    let r = s.iadd(rbase, row);
                    let r = s.umin(r, last_row);
                    let unit = s.imul(r, blocks_c);
                    let unit = s.iadd(unit, b);
                    let v = s.imul(unit, aw_c);
                    let v = s.iadd(v, part);
                    let p = s.at(op::STORAGE_BUFFER, u4, w, v);
                    let v = s.load(u4, p);
                    s.store(var, v);
                });
            }
        }
        mine(s, 0, rt, &mut |s, row| {
            let r = s.iadd(rbase, row);
            let r = s.umin(r, last_row);
            if nibbles {
                let nb = s.cu(blocks / 8);
                let blk = s.imul(r, nb);
                let b8 = s.udiv(b, c8);
                let blk = s.iadd(blk, b8);
                let at = s.imul(blk, c2);
                let tails = s.cu(rows * blocks * 4);
                let at = s.iadd(at, tails);
                let one = word(s, w, at);
                let at = s.iadd(at, c1);
                let two = word(s, w, at);
                s.store(next_d[0], one);
                s.store(next_d[1], two);
            } else {
                let unit = s.imul(r, blocks_c);
                let unit = s.iadd(unit, b);
                let at = s.udiv(unit, c2);
                let scales = s.cu(rows * blocks * 8);
                let at = s.iadd(at, scales);
                let one = word(s, w, at);
                s.store(next_d[0], one);
            }
        });
        if cut & 2 == 0 {
            for (k, &var) in next_x.iter().enumerate() {
                mine(s, k as u32, pt * 8, &mut |s, at| {
                    let (pos, part) = (s.udiv(at, c8), s.umod(at, c8));
                    let p = s.iadd(first, pos);
                    let p = s.umin(p, last_pos);
                    let unit = s.imul(p, blocks_c);
                    let unit = s.iadd(unit, b);
                    let v = s.imul(unit, c8);
                    let v = s.iadd(v, part);
                    let p = s.at(op::STORAGE_BUFFER, u4, x, v);
                    let v = s.load(u4, p);
                    s.store(var, v);
                });
            }
        }
    };
    let put = |s: &mut Spv, to: u32, base: u32, at: u32, value: u32| {
        let c = s.cu(at);
        let at = s.iadd(base, c);
        let p = s.at(op::WORKGROUP, h, to, at);
        s.store(p, value);
    };
    let stage = |s: &mut Spv, b: u32, st: u32| {
        if cut & 1 == 0 {
            for (k, &var) in next_a.iter().enumerate() {
                mine(s, k as u32, rt * aw, &mut |s, at| {
                    let aw_c = s.cu(aw);
                    let (row, part) = (s.udiv(at, aw_c), s.umod(at, aw_c));
                    let size = s.cu(rt * 32);
                    let base = s.imul(st, size);
                    let r16 = s.imul(row, c16);
                    let base = s.iadd(base, r16);
                    let region = s.cu(rt * 16);
                    let own = s.imul(part, region);
                    let own = s.iadd(base, own);
                    let v = s.load(u4, var);
                    for m in 0..4u32 {
                        let one = s.op(op::COMPOSITE_EXTRACT, u, &[v, m]);
                        if nibbles {
                            for e in 0..4u32 {
                                let byte = s.byte(one, 8 * e);
                                let p = s.at(op::WORKGROUP, h2, pairs, byte);
                                let pair = s.load(h2, p);
                                for ks in 0..2u32 {
                                    let value = s.op(op::COMPOSITE_EXTRACT, h, &[pair, ks]);
                                    put(s, aq, base, ks * rt * 16 + 4 * m + SLOT[e as usize], value);
                                }
                            }
                            continue;
                        }
                        // An unsigned byte c in the low bits of 1024's 16-bit float is 1024 + c.
                        let (flip, low, big) = (s.cu(0x8080_8080), s.cu(0x00ff_00ff), s.cu(0x6400_6400));
                        let t = s.op(op::BITWISE_XOR, u, &[one, flip]);
                        let up = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[t, c8]);
                        for (j, two) in [t, up].into_iter().enumerate() {
                            let two = s.op(op::BITWISE_AND, u, &[two, low]);
                            let two = s.op(op::BITWISE_OR, u, &[two, big]);
                            let two = s.bitcast(h2, two);
                            let two = s.op(op::F_ADD, h2, &[two, minus]);
                            for c in 0..2u32 {
                                let value = s.op(op::COMPOSITE_EXTRACT, h, &[two, c]);
                                put(s, aq, own, 4 * m + 2 * j as u32 + c, value);
                            }
                        }
                    }
                });
            }
        }
        mine(s, 0, rt, &mut |s, row| {
            let one = s.load(u, next_d[0]);
            let pair = s.bitcast(h2, one);
            let lo = s.op(op::COMPOSITE_EXTRACT, h, &[pair, 0]);
            let d = if nibbles {
                let two = s.load(u, next_d[1]);
                let j = s.umod(b, c8);
                let d = s.op(op::F_CONVERT, f, &[lo]);
                let high = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[one, c16]);
                let at = s.imul(j, c4);
                let low = s.op(op::BIT_FIELD_U_EXTRACT, u, &[two, at, c4]);
                let at = s.imul(j, c2);
                let top = s.op(op::BIT_FIELD_U_EXTRACT, u, &[high, at, c2]);
                let top = s.op(op::SHIFT_LEFT_LOGICAL, u, &[top, c4]);
                let ls = s.op(op::BITWISE_OR, u, &[low, top]);
                let ls = s.bitcast(i, ls);
                let k32 = s.ci(32);
                let ls = s.op(op::I_SUB, i, &[ls, k32]);
                let ls = s.op(op::CONVERT_S_TO_F, f, &[ls]);
                s.fmul(d, ls)
            } else {
                let hi = s.op(op::COMPOSITE_EXTRACT, h, &[pair, 1]);
                let r = s.iadd(rbase, row);
                let r = s.umin(r, last_row);
                let unit = s.imul(r, blocks_c);
                let unit = s.iadd(unit, b);
                let odd = s.umod(unit, c2);
                let odd = s.ieq(odd, c1);
                let d = s.select(h, odd, hi, lo);
                s.op(op::F_CONVERT, f, &[d])
            };
            let quarter = s.cu(rt / 4);
            let base = s.imul(st, quarter);
            let tile = s.udiv(row, c16);
            let slot = s.imul(tile, c4);
            let within = s.umod(row, c4);
            let slot = s.iadd(slot, within);
            let slot = s.iadd(base, slot);
            let comp = s.umod(row, c16);
            let comp = s.udiv(comp, c4);
            let p = s.ptr(op::WORKGROUP, f);
            let at = s.op(op::ACCESS_CHAIN, p, &[dl, slot, comp]);
            s.store(at, d);
        });
        if cut & 2 == 0 {
            for (k, &var) in next_x.iter().enumerate() {
                mine(s, k as u32, pt * 8, &mut |s, at| {
                    let (pos, part) = (s.udiv(at, c8), s.umod(at, c8));
                    // Part 0 to 3 are hi's words, 4 to 7 lo's: two parts to 16 of the block.
                    let size = s.cu(pt * 64);
                    let base = s.imul(st, size);
                    let of16 = s.udiv(part, c2);
                    let region = s.cu(pt * 16);
                    let over = s.imul(of16, region);
                    let base = s.iadd(base, over);
                    let p16 = s.imul(pos, c16);
                    let base = s.iadd(base, p16);
                    let odd = s.umod(part, c2);
                    let odd = s.imul(odd, c8);
                    let base = s.iadd(base, odd);
                    let v = s.load(u4, var);
                    for c in 0..4u32 {
                        let one = s.op(op::COMPOSITE_EXTRACT, u, &[v, c]);
                        let two = s.bitcast(h2, one);
                        for e in 0..2u32 {
                            let value = s.op(op::COMPOSITE_EXTRACT, h, &[two, e]);
                            put(s, bq, base, 2 * c + e, value);
                        }
                    }
                });
            }
        }
    };
    let rowt0 = s.imul(wrow, tr_c);
    let post0 = s.imul(wpos, tp_c);
    let four = s.field(pp, 2); // 4, which the compiler cannot know
    let products = |s: &mut Spv, st: u32| {
        // Where tile `tile` of part `which` of a stage's halves or weights begins, a part of `each` numbers and a stage of `size`.
        let at = |s: &mut Spv, size: u32, each: u32, which: u32, tile: u32| {
            let (size, each, c256) = (s.cu(size), s.cu(each), s.cu(256));
            let base = s.imul(st, size);
            let over = s.imul(which, each);
            let base = s.iadd(base, over);
            let t = s.imul(tile, c256);
            s.iadd(base, t)
        };
        for &v in held.iter().flatten() {
            s.store(v, zc);
        }
        // The four products of a block, hi's and lo's of each 16 weights, in a loop that the compiler cannot write out: it would load all their matrices
        // first, more than the registers hold. The units take a matrix of 512 bytes as 2 KB over the subgroup's threads.
        s.range(c0, four, c1, |s, part| {
            let ks = s.umod(part, c2);
            let a: Vec<u32> = (0..tr)
                .map(|t| {
                    let tc = s.cu(t);
                    let tile = s.iadd(rowt0, tc);
                    let at = at(s, rt * 32, rt * 16, ks, tile);
                    let p = s.at(op::WORKGROUP, h, aq, at);
                    s.mload(ma, p, op::ROW_MAJOR, c16)
                })
                .collect();
            for q in 0..tp {
                let qc = s.cu(q);
                let tile = s.iadd(post0, qc);
                let at = at(s, pt * 64, pt * 16, part, tile);
                let p = s.at(op::WORKGROUP, h, bq, at);
                let b = s.mload(mb, p, op::COLUMN_MAJOR, c16);
                for t in 0..tr as usize {
                    let before = s.load(mc, held[t][q as usize]);
                    let after = s.mma(mc, a[t], b, before, 0);
                    s.store(held[t][q as usize], after);
                }
            }
        });
        for t in 0..tr {
            let tc = s.cu(t);
            let tile = s.iadd(rowt0, tc);
            let quarter = s.cu(rt / 4);
            let base = s.imul(st, quarter);
            let slot = s.imul(tile, c4);
            let slot = s.iadd(slot, g);
            let slot = s.iadd(base, slot);
            let p = s.at(op::WORKGROUP, v4, dl, slot);
            let d = s.load(v4, p);
            for q in 0..tp as usize {
                let sum = s.load(mc, held[t as usize][q]);
                for c in 0..4u32 {
                    let var = tot[t as usize][q][c as usize];
                    let before = s.load(f, var);
                    let one = s.op(op::COMPOSITE_EXTRACT, f, &[sum, c]);
                    let after = if cut & 4 != 0 {
                        let (one, before) = (s.bitcast(u, one), s.bitcast(u, before));
                        let both = s.op(op::BITWISE_XOR, u, &[one, before]);
                        s.bitcast(f, both)
                    } else {
                        let dc = s.op(op::COMPOSITE_EXTRACT, f, &[d, c]);
                        s.fma(dc, one, before)
                    };
                    s.store(var, after);
                }
            }
        }
    };
    fetch(&mut s, c0);
    s.range(c0, blocks_c, c1, |s, b| {
        let st = if two { s.umod(b, c2) } else { c0 };
        stage(s, b, st);
        let next = s.iadd(b, c1);
        let more = s.ult(next, blocks_c);
        s.when(more, |s| fetch(s, next));
        s.barrier();
        products(s, st);
        if !two {
            s.barrier();
        }
    });
    for q in 0..tp {
        let qc = s.cu(q);
        let tile = s.iadd(post0, qc);
        let p16 = s.imul(tile, c16);
        let p = s.iadd(first, p16);
        let p = s.iadd(p, n);
        let live = s.ult(p, count);
        s.when(live, |s| {
            let pd = s.at(op::STORAGE_BUFFER, f, down, p);
            let e = s.load(f, pd);
            let rows_c = s.cu(rows);
            let base = s.imul(p, rows_c);
            for t in 0..tr {
                for c in 0..4u32 {
                    let tc = s.cu(t);
                    let tile = s.iadd(rowt0, tc);
                    let r = s.imul(tile, c16);
                    let c4c = s.cu(4 * c);
                    let r = s.iadd(r, c4c);
                    let r = s.iadd(r, g);
                    let r = s.iadd(rbase, r);
                    let inside = s.ult(r, rows_c);
                    s.when(inside, |s| {
                        let v = s.load(f, tot[t as usize][q as usize][c as usize]);
                        let v = s.fmul(v, e);
                        let at = s.iadd(base, r);
                        let p = s.at(op::STORAGE_BUFFER, f, y, at);
                        s.store(p, v);
                    });
                }
            }
        });
    }
    s.finish()
}

fn half(h: u16) -> f64 {
    let (sign, e, m) = (if h >> 15 == 1 { -1.0 } else { 1.0 }, (h >> 10 & 31) as i32, (h & 1023) as f64);
    sign * if e == 0 { m * 2f64.powi(-24) } else { (1024.0 + m) * 2f64.powi(e - 25) }
}

pub fn halves(args: &[String]) {
    let word = |name: &str| args.iter().find_map(|a| a.strip_prefix(name)?.strip_prefix('=').map(str::to_string));
    let number = |name: &str, usual: usize| word(name).map_or(usual, |v| v.parse().expect("a number"));
    let (count, rounds, cut) = (number("count", 1024), number("rounds", 5), number("cut", 0) as u32);
    let sizes: Vec<(usize, usize)> = word("size").unwrap_or("12288x3072,4096x3072,3072x12288".into()).split(',').map(|v| v.split_once('x').map(|(r, c)| (r.parse().unwrap(), c.parse().unwrap())).expect("ROWSxCOLS")).collect();
    let packings: Vec<Weights> = word("packings").unwrap_or("Q8_0,IQ4_XS".into()).split(',').map(|v| v.parse().unwrap_or_else(|e| panic!("{e}"))).collect();
    let forms: Vec<Form> = word("forms").unwrap_or("128x64x4x4,64x64x4x4,64x64x2x4,64x32x2x2".into()).split(',').map(|v| v.parse().unwrap_or_else(|e| panic!("{e}"))).collect();
    if args.iter().any(|a| a == "isa") {
        let (rows, cols) = sizes[0];
        crate::mma::isa_of(&product(rows as u32, cols as u32 / 32, packings[0] != Weights::Q8, forms[0], cut), 5, &format!("{:?}", forms[0]));
        return;
    }
    let gpu = Gpu::new().expect("a GPU");
    assert!(gpu.mma && mma::way().units == mma::AMD, "AMD's matrix units are not enabled on this device");
    println!("{}: {count} positions, {rounds} rounds there and back; us at the median (the best), T multiply-adds a second; the error against f64 over the sum of the products' sizes{}", gpu.name, if cut != 0 { ", PARTS LEFT OUT: the bits are wrong" } else { "" });
    let stamps = gpu.stamps(2);
    let params = gpu.buffer(16, BufferUsages::UNIFORM | BufferUsages::COPY_DST);
    gpu.queue.write_buffer(&params, 0, &[0u32, count as u32, 4, 0].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    for (seed, &(rows, cols)) in sizes.iter().enumerate() {
        let blocks = cols / 32;
        let mut r = Rng::new(31 + seed as u64);
        let mut xs = vec![0f32; count * cols];
        for p in 0..count {
            let spread = (2f32).powf(r.unit() * 12.0 - 6.0);
            for v in xs[p * cols..(p + 1) * cols].iter_mut() {
                let big = if r.next().is_multiple_of(64) { 30.0 } else { 1.0 };
                *v = (r.unit() * 2.0 - 1.0) * spread * big;
            }
        }
        let x = gpu.weights(&xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let y = gpu.storage((count * rows * 4) as u64);
        let halves = gpu.storage((count * cols * 4) as u64);
        let down = gpu.storage((count * 4) as u64);
        let cutter = gpu.kernel(CUT, &[("ROW", (cols / 4) as f64)]);
        let cutter_bind = gpu.bind(&cutter, &[&params, &x, &halves, &down]);
        let cutter_grid = (count as u32, 1, 1);
        for &weights in &packings {
            let nibbles = weights == Weights::Kq(Kq::Iq4xs);
            assert!(nibbles || weights == Weights::Q8, "Q8_0 or IQ4_XS");
            // The matrix as VRAM holds it, and row r of it in f64.
            let mut scale = || (0x1c00u16 | (r.next() >> 54) as u16 & 0x3ff).to_le_bytes();
            let mut random = Rng::new(7 + seed as u64);
            let mut bytes = vec![0u8; products::bytes(weights, rows, cols)];
            bytes.iter_mut().for_each(|b| *b = (random.next() >> 56) as u8);
            if nibbles {
                let tails = rows * cols / 2;
                (0..rows * cols / 256).for_each(|b| bytes[tails + 8 * b..][..2].copy_from_slice(&scale()));
            } else {
                (0..rows * blocks).for_each(|b| bytes[rows * cols + 2 * b..][..2].copy_from_slice(&scale()));
            }
            let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
            let row_of = |row: usize| -> Vec<f64> {
                (0..blocks)
                    .flat_map(|b| {
                        let unit = row * blocks + b;
                        if nibbles {
                            let tail = rows * cols / 2 + 8 * (unit / 8);
                            let j = unit % 8;
                            let low = (bytes[tail + 4 + j / 2] >> (4 * (j % 2))) & 15;
                            let ls = low as i32 | ((u16_at(tail + 2) >> (2 * j)) as i32 & 3) << 4;
                            let d = half(u16_at(tail)) * (ls - 32) as f64;
                            let of = &bytes[unit * 16..][..16];
                            (0..32).map(|e| d * LEVELS[(of[e % 16] >> (4 * (e / 16)) & 15) as usize] as f64).collect::<Vec<_>>()
                        } else {
                            let d = half(u16_at(rows * cols + 2 * unit));
                            bytes[unit * 32..][..32].iter().map(|&c| d * (c as i8) as f64).collect()
                        }
                    })
                    .collect()
            };
            let w = gpu.weights(&bytes);
            let shape = products::shape(weights, rows, cols, count);
            let now = products::product(weights, rows, cols, End::Plain, shape);
            let now_pipe = precise::kernel(&gpu, &now.text, &now.constants, &now.access);
            let now_bind = gpu.bind(&now_pipe, &[&params, &w, &x, &y]);
            let now_grid: (u32, u32, u32) = { let g = products::groups(rows, count, shape); (g[0], g[1], g[2]) };
            let pipes: Vec<wgpu::ComputePipeline> = forms.iter().map(|&sh| gpu.spirv_kernel(&product(rows as u32, blocks as u32, nibbles, sh, cut), &[true, false, false, false, false])).collect();
            let binds: Vec<wgpu::BindGroup> = pipes.iter().map(|p| gpu.bind(p, &[&params, &w, &halves, &y, &down])).collect();
            let mut got = vec![read_back(&gpu, &[(&now_pipe, &now_bind, now_grid)], &y, count * rows)];
            for (i, sh) in forms.iter().enumerate() {
                got.push(read_back(&gpu, &[(&cutter, &cutter_bind, cutter_grid), (&pipes[i], &binds[i], sh.grid(rows, count))], &y, count * rows));
            }
            let again = read_back(&gpu, &[(&cutter, &cutter_bind, cutter_grid), (&pipes[0], &binds[0], forms[0].grid(rows, count))], &y, count * rows);
            let check: Vec<usize> = [0, 5, 16, 63, count / 2, count - 1].into_iter().filter(|&p| p < count).collect();
            let some: Vec<usize> = (0..rows).step_by((rows / 1024).max(1)).collect();
            let mut worst = vec![0f64; got.len()];
            let mut mean = vec![0f64; got.len()];
            let mut lean = vec![0f64; got.len()];
            for &row in &some {
                let of = row_of(row);
                for &p in &check {
                    let (mut sum, mut size) = (0f64, 0f64);
                    for (a, b) in of.iter().zip(&xs[p * cols..][..cols]) {
                        let v = a * *b as f64;
                        (sum, size) = (sum + v, size + v.abs());
                    }
                    for (c, g) in got.iter().enumerate() {
                        let off = (f32::from_bits(g[p * rows + row]) as f64 - sum) / size;
                        worst[c] = worst[c].max(off.abs());
                        mean[c] += off.abs() / (some.len() * check.len()) as f64;
                        lean[c] += off * sum.signum() / (some.len() * check.len()) as f64;
                    }
                }
            }
            let job = |enc: &mut wgpu::CommandEncoder, i: usize| match i {
                0 => pass(enc, &[(&now_pipe, &now_bind, now_grid)]),
                _ if i <= forms.len() => pass(enc, &[(&cutter, &cutter_bind, cutter_grid), (&pipes[i - 1], &binds[i - 1], forms[i - 1].grid(rows, count))]),
                _ => pass(enc, &[(&cutter, &cutter_bind, cutter_grid)]),
            };
            let t = alternation(&gpu, stamps, rounds, forms.len() + 2, job, job);
            let macs = (rows * cols * count) as f64;
            println!("{rows} x {cols} in {weights}: the cut alone {:.0} us; run again the bits are {}", t[forms.len() + 1].0 * 1e6, if again == got[1] { "the same" } else { "OTHERS" });
            for c in 0..=forms.len() {
                let name = if c == 0 { format!("as it is, {shape}") } else { let sh = forms[c - 1]; format!("halves {}x{}x{}x{}{}, {} threads, {} KB", sh.rt, sh.pt, sh.tr, sh.tp, if sh.two { " two stages" } else { "" }, sh.threads(), sh.bytes() >> 10) };
                println!("  {name:<52} {:>7.0} ({:>7.0}) us {:>6.2} T   error: largest {:.2e}, mean {:.2e}, toward the sum's own side {:+.1e}{}", t[c].0 * 1e6, t[c].1 * 1e6, macs / t[c].0 / 1e12, worst[c], mean[c], lean[c], if c > 1 && got[c] != got[1] { "   OTHER BITS than the first form" } else { "" });
            }
        }
    }
}
