//! The indexer's scores of a long piece (qwen4_kernels/long_scores.rs) on AMD's matrix units, queries and keys as 16-bit floats (KEYHOLE_READ16): each head's
//! products of 16 positions by 16 blocks in f32, then the sum of the four heads' positive ones. The choice after it is the engine's own.

use super::{op, Spv};

/// SPIR-V's OpCompositeInsert, and GLSL.std.450's FMax.
const COMPOSITE_INSERT: u32 = 82;
const F_MAX: u32 = 40;

/// The queries as `scores` reads them: [16 positions][head][16 bytes of a row][position], two numbers a word. Bindings: the run's `Pos`, the queries in f32
/// [position][4][128], these. Dispatch (count over 16, rounded up).
pub const QUERIES: &str = "
struct Pos { pos: u32, count: u32, copy: u32, to: u32 }
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> iq: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> halves: array<vec4<u32>>;

fn nearest(v: vec2<f32>) -> u32 {
    return pack2x16float(bitcast<vec2<f32>>((bitcast<vec2<u32>>(v) + vec2<u32>(0x1000u)) & vec2<u32>(0xffffe000u)));
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let tile = group.x + group.y; // one of them 0: a job may count its positions in either
    for (var i = lane; i < 1024u; i += 256u) {
        let p = min(tile * 16u + i % 16u, pp.count - 1u);
        let at = p * 128u + i / 16u * 2u;
        let a = iq[at];
        let b = iq[at + 1u];
        halves[tile * 1024u + i] = vec4<u32>(nearest(a.xy), nearest(a.zw), nearest(b.xy), nearest(b.zw));
    }
}
";

/// `scores` as the kernel maker takes it (mma::from_marker), in its shape on an RX 7900 GRE (`kbench indexerunits`), and the positions a workgroup takes.
pub fn marker(row: usize, budget: usize) -> (String, usize) {
    (format!("{MARKER}{row} {budget} 1 {PER}"), PER)
}

pub const MARKER: &str = "mma index16 ";
const PER: usize = 256;

/// The scores as k::idx_scores_long writes them, for blocks and positions the run sees and some past them, which the choice does not read. A subgroup alone a
/// workgroup: 16 `bt` blocks, whose keys it holds, by `per` positions. `row`: blocks a row of the scores holds; `budget`: those the indexer keeps. Bindings: the run's
/// `Pos`, `QUERIES`' numbers, the pooled keys in f32 [block][128], the scores. Dispatch (`row` / (16 `bt`), count over `per` rounded up, 1).
pub fn scores(row: u32, budget: u32, bt: u32, per: u32) -> Vec<u32> {
    assert!(per.is_multiple_of(16) && row.is_multiple_of(16 * bt));
    let mut s = Spv::new([64, 1, 1], &[op::FLOAT16, op::GROUP_NON_UNIFORM, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, f, h) = (s.u32t(), s.f32t(), s.f16t());
    let h2 = s.ty(op::TYPE_VECTOR, &[h, 2]);
    let u3 = s.ty(op::TYPE_VECTOR, &[u, 3]);
    let u4 = s.ty(op::TYPE_VECTOR, &[u, 4]);
    let v4 = s.ty(op::TYPE_VECTOR, &[f, 4]);
    let pp = s.uniform4(0);
    let (queries, pooled, out) = (s.storage(1, u4, 16), s.storage(2, v4, 16), s.storage(3, u, 4));
    let group = s.builtin(u3, op::WORKGROUP_ID);
    let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
    let (ma, mb, mc) = (s.mat(h, op::USE_A), s.mat(h, op::USE_B), s.mat(f, op::USE_ACC));
    let (zero, zero_h) = (s.cf(0.0), s.konst(op::CONSTANT, h, &[0]));
    let (zero_a, zero_b, zero_c) = (s.fill(ma, zero_h), s.fill(mb, zero_h), s.fill(mc, zero));
    let [c0, c1, c4, c16, c32] = [0, 1, 4, 16, 32].map(|v| s.cu(v));
    let [gx, gy] = [0, 1].map(|e| s.op(op::COMPOSITE_EXTRACT, u, &[group, e]));
    let (g, column) = (s.udiv(lane, c16), s.umod(lane, c16));
    let (pos, count) = (s.field(pp, 0), s.field(pp, 1));
    let per_c = s.cu(per);
    let first = s.imul(gy, per_c);
    let end = s.iadd(first, per_c);
    let end = s.umin(end, count);
    let wide = s.cu(16 * bt);
    let tile = s.imul(gx, wide);
    let seen = s.iadd(pos, end);
    let seen = s.udiv(seen, c4);
    let budget = s.cu(budget);
    let (some, enough, here) = (s.ult(first, count), s.ult(budget, seen), s.ult(tile, seen));
    let live = s.and(some, enough);
    let live = s.and(live, here);
    s.when(live, |s| {
        let last = s.op(op::I_SUB, u, &[seen, c1]);
        // Its column's key of each tile of blocks: [tile][16 dims].
        let keys: Vec<Vec<u32>> = (0..bt)
            .map(|q| {
                let over = s.cu(16 * q);
                let b = s.iadd(tile, over);
                let b = s.iadd(b, column);
                let b = s.umin(b, last);
                let at = s.imul(b, c32);
                (0..8u32)
                    .map(|m| {
                        let mut key = zero_b;
                        for e in 0..4u32 {
                            let o = s.cu(4 * m + e);
                            let at = s.iadd(at, o);
                            let p = s.at(op::STORAGE_BUFFER, v4, pooled, at);
                            let v = s.load(v4, p);
                            for x in 0..4u32 {
                                let v = s.op(op::COMPOSITE_EXTRACT, f, &[v, x]);
                                let v = s.op(op::F_CONVERT, h, &[v]);
                                key = s.op(COMPOSITE_INSERT, mb, &[v, key, 4 * e + x]);
                            }
                        }
                        key
                    })
                    .collect()
            })
            .collect();
        let tiles = s.cu(per / 16);
        s.range(c0, tiles, c1, |s, t| {
            let p16 = s.imul(t, c16);
            let p16 = s.iadd(first, p16);
            let within = s.ult(p16, count);
            s.when(within, |s| {
                let from = s.udiv(p16, c16);
                let size = s.cu(1024);
                let from = s.imul(from, size);
                let from = s.iadd(from, column);
                let mut sums = vec![[zero; 4]; bt as usize];
                for head in 0..4u32 {
                    let mut held = vec![zero_c; bt as usize];
                    for m in 0..8usize {
                        let mut left = zero_a;
                        for half in 0..2u32 {
                            let o = s.cu(head * 256 + 16 * (2 * m as u32 + half));
                            let at = s.iadd(from, o);
                            let p = s.at(op::STORAGE_BUFFER, u4, queries, at);
                            let v = s.load(u4, p);
                            for w in 0..4u32 {
                                let word = s.op(op::COMPOSITE_EXTRACT, u, &[v, w]);
                                let two = s.bitcast(h2, word);
                                for c in 0..2u32 {
                                    let v = s.op(op::COMPOSITE_EXTRACT, h, &[two, c]);
                                    left = s.op(COMPOSITE_INSERT, ma, &[v, left, 8 * half + 2 * w + c]);
                                }
                            }
                        }
                        for (held, keys) in held.iter_mut().zip(&keys) {
                            *held = s.mma(mc, left, keys[m], *held, 0);
                        }
                    }
                    for (sums, held) in sums.iter_mut().zip(held) {
                        for (e, sum) in sums.iter_mut().enumerate() {
                            let v = s.op(op::COMPOSITE_EXTRACT, f, &[held, e as u32]);
                            let v = s.glsl(F_MAX, f, &[v, zero]);
                            *sum = s.fadd(*sum, v);
                        }
                    }
                }
                for e in 0..4u32 {
                    let over = s.cu(4 * e);
                    let p = s.iadd(p16, over);
                    let p = s.iadd(p, g);
                    let within = s.ult(p, count);
                    s.when(within, |s| {
                        let row = s.cu(row);
                        let at = s.imul(p, row);
                        let at = s.iadd(at, tile);
                        let at = s.iadd(at, column);
                        for (q, sums) in sums.iter().enumerate() {
                            let over = s.cu(16 * q as u32);
                            let at = s.iadd(at, over);
                            let scale = s.cf((1.0 / 128f64.sqrt()) as f32);
                            let v = s.fmul(sums[e as usize], scale);
                            let v = s.bitcast(u, v);
                            let all = s.cu(0x7fff_ffff);
                            let v = s.op(op::BITWISE_AND, u, &[v, all]);
                            let p = s.at(op::STORAGE_BUFFER, u, out, at);
                            s.store(p, v);
                        }
                    });
                }
            });
        });
    });
    s.finish()
}
