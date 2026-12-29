//! A long piece's delta rule by chunks (qwen4_kernels/delta_chunk.rs) with the walk on AMD's matrix units, its factors as 16-bit floats and its sums and the
//! state in f32 (KEYHOLE_READ16). **The arithmetic is not the engine's**, as `rounded`'s is not.
//!
//! What the walk does to a head's state S for a chunk of 32 positions is all products of matrices: P = K S and Y = Q S (32 x 128 by 128 x 128),
//! D = T (V - G P), the outputs G Y + M D (32 x 32), and S = g S + K' D. The prep makes what they multiply by, k and q normed, T = (I + A)^-1 B, M, once for each chunk;
//! the shader's walk had W = T B G K made for each value head and read it whole beside K.
//!
//! A subgroup of 64 holds 16 or 32 columns of S as the units' own sums: thread l has numbers 4 j + l / 16 of the rows at column l % 16. As a factor of the
//! next product it has to hold its column's 16 numbers: it gets them from the three other threads of its column (`to_b`), in the order (l / 16, j), and
//! everything a factor of the left side holds lies in memory in that order (`WORDS`). That is RDNA3's layout; on RDNA4 (`lay::Lay::Split`) its four sums are the four
//! numbers of the factor it holds, none are fetched, and the left side's numbers lie in their own order (`SPLIT_KEYS`, `SPLIT_VALUES`).

use super::{lay, op, Spv};

pub mod product; // NemoChonk-Nano's, three updates a position

/// Positions a chunk, as delta_chunk::DELTA_CHUNK.
pub const CHUNK: u32 = 32;
/// Numbers of a head's keys.
const DK: u32 = 128;
/// Vec4 of a chunk's numbers for each key head: q, k [32][128], k turned [128][32], 16-bit floats, all in tiles of 16 rows: [tile][16 bytes of a row][row].
const BY_KEY: u32 = 3 * 512;
/// And for each value head: T B and M [32][32], then g and k's factor by a thread's rows, then the chunk's decay.
const BY_VALUE: u32 = 128 + 128 + 24;

/// Vec4 of 16 bytes a chunk takes of the buffer between the two kernels.
pub fn room(keys: u32, values: u32) -> u32 {
    keys * BY_KEY + values * BY_VALUE
}

/// Vec4 of a chunk's numbers that a workgroup of the walk shares.
const SHARED: u32 = 3 * 512 + 2 * 128;

/// The chunks a run of `count` positions has at most, with `copies` of the state.
pub fn chunks(count: usize, copies: usize) -> usize {
    count.div_ceil(CHUNK as usize) + copies
}

/// SPIR-V's OpCompositeInsert and OpGroupNonUniformShuffleXor, and the capability of the second.
const COMPOSITE_INSERT: u32 = 82;
const SHUFFLE_XOR: u32 = 346;
const SHUFFLE: u32 = 65;

/// Two f32 as the 16-bit floats nearest to them, in a word (`rounded::nearest`).
fn nearest(s: &mut Spv, a: u32, b: u32) -> u32 {
    let (u, h) = (s.u32t(), s.f16t());
    let h2 = s.ty(op::TYPE_VECTOR, &[h, 2]);
    let two = [a, b].map(|v| s.op(op::F_CONVERT, h, &[v]));
    let two = s.op(op::COMPOSITE_CONSTRUCT, h2, &two);
    s.bitcast(u, two)
}

/// What the kernel's parts share.
struct Kit {
    u: u32,
    f: u32,
    h: u32,
    h2: u32,
    mb: u32,
    mc: u32,
    zero_b: u32,
    zero_c: u32,
    g: u32,
    odd: u32,
    upper: u32,
}

impl Kit {
    /// A factor from the 8 words of the thread's row or column: numbers 2 w and 2 w + 1 of its 16.
    fn factor(&self, s: &mut Spv, mat: u32, words: &[u32]) -> u32 {
        let mut numbers = vec![];
        for &word in words {
            let two = s.bitcast(self.h2, word);
            for c in 0..2u32 {
                numbers.push(s.op(op::COMPOSITE_EXTRACT, self.h, &[two, c]));
            }
        }
        lay::factor(s, mat, self.g, &numbers)
    }

    /// The thread's four numbers of a sum, as f32.
    fn four(&self, s: &mut Spv, sum: u32) -> [u32; 4] {
        [0, 1, 2, 3].map(|j| s.op(op::COMPOSITE_EXTRACT, self.f, &[sum, j]))
    }

    fn sum_of(&self, s: &mut Spv, v: [u32; 4]) -> u32 {
        let mut m = self.zero_c;
        for (j, v) in v.into_iter().enumerate() {
            m = s.op(COMPOSITE_INSERT, self.mc, &[v, m, j as u32]);
        }
        m
    }

    /// The right factor of a product from a tile's numbers as the sums hold them, `v` this thread's: rounded, and the column's others fetched.
    /// Where nothing is held twice (`lay::Lay::Split`) the thread's own four are the factor's.
    fn to_b(&self, s: &mut Spv, v: [u32; 4]) -> u32 {
        if lay::split() {
            let mut m = self.zero_b;
            for (j, v) in v.into_iter().enumerate() {
                let v = s.op(op::F_CONVERT, self.h, &[v]);
                m = s.op(COMPOSITE_INSERT, self.mb, &[v, m, j as u32]);
            }
            return m;
        }
        let own = [nearest(s, v[0], v[1]), nearest(s, v[2], v[3])];
        let (scope, c16, c32) = (s.cu(3), s.cu(16), s.cu(32));
        let u = self.u;
        let near = own.map(|w| s.op(SHUFFLE_XOR, u, &[scope, w, c16]));
        let low = [0, 1].map(|i| s.select(u, self.odd, near[i], own[i]));
        let high = [0, 1].map(|i| s.select(u, self.odd, own[i], near[i]));
        let four = [low[0], low[1], high[0], high[1]];
        let far = four.map(|w| s.op(SHUFFLE_XOR, u, &[scope, w, c32]));
        let first: Vec<u32> = (0..4).map(|i| s.select(u, self.upper, far[i], four[i])).collect();
        let second: Vec<u32> = (0..4).map(|i| s.select(u, self.upper, four[i], far[i])).collect();
        self.factor(s, self.mb, &[first, second].concat())
    }
}

/// `walk` as the kernel maker takes it (mma::from_marker), in its shape on an RX 7900 GRE (`kbench walk`), and its workgroups.
pub fn marker(keys: usize, values: usize, copies: usize, slot_of: usize) -> (String, u32) {
    let (ct, waves) = (1, 4);
    (format!("{MARKER}{keys} {values} {copies} {slot_of} {ct} {waves}"), values as u32 * DK / (16 * ct * waves))
}

pub const MARKER: &str = "mma delta16 ";

/// The walk: a subgroup a value head and `ct` tiles of 16 of its columns, all chunks in order; `waves` of them, of one head, a workgroup, which has a chunk's
/// numbers in workgroup memory for all of them. While a chunk is computed each thread asks for its share of the next one's, in a basic block of its own, so
/// that the driver's compiler leaves the loads there. `copies`, `slot_of`: the state's, as RING takes them. Bindings: the
/// run's `Pos`, the convolved channels (v read), the prep's numbers, the state, the outputs before their norm. Dispatch (values 128 / (16 `ct` `waves`), 1, 1).
pub fn walk(keys: u32, values: u32, copies: u32, slot_of: u32, ct: u32, waves: u32) -> Vec<u32> {
    assert!([1, 2, 4].contains(&ct) && [1, 2, 4, 8].contains(&waves) && 16 * ct * waves <= DK);
    let threads = 64 * waves;
    let mut s = Spv::new([threads, 1, 1], &[op::FLOAT16, op::GROUP_NON_UNIFORM, SHUFFLE, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, f, h) = (s.u32t(), s.f32t(), s.f16t());
    let h2 = s.ty(op::TYPE_VECTOR, &[h, 2]);
    let u3 = s.ty(op::TYPE_VECTOR, &[u, 3]);
    let u4 = s.ty(op::TYPE_VECTOR, &[u, 4]);
    let pp = s.uniform4(0);
    let channels = s.storage(1, f, 4);
    let sc = s.storage(2, u4, 16);
    let state = s.storage(3, f, 4);
    let out = s.storage(4, f, 4);
    let group = s.builtin(u3, op::WORKGROUP_ID);
    let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let wave = s.builtin(u, op::SUBGROUP_ID);
    let lds = s.shared(u4, SHARED); // a chunk's q, k, k turned [512 vec4 each], T B and M [128 each]
    let (ma, mb, mc) = (s.mat(h, op::USE_A), s.mat(h, op::USE_B), s.mat(f, op::USE_ACC));
    let (zero, zero_h) = (s.cf(0.0), s.konst(op::CONSTANT, h, &[0]));
    let (zero_b, zero_c) = (s.fill(mb, zero_h), s.fill(mc, zero));
    let [c0, c1, c2, c16, c31, c32] = [0, 1, 2, 16, 31, 32].map(|v| s.cu(v));
    let dk = s.cu(DK);
    let gx = s.op(op::COMPOSITE_EXTRACT, u, &[group, 0]);
    let blocks = s.cu(DK / (16 * ct * waves));
    let j = s.udiv(gx, blocks);
    let block = s.umod(gx, blocks);
    let waves_c = s.cu(waves);
    let block = s.imul(block, waves_c);
    let block = s.iadd(block, wave);
    let wide = s.cu(16 * ct);
    let cb = s.imul(block, wide);
    let keys_c = s.cu(keys);
    let i = s.umod(j, keys_c);
    let (g, column) = (s.udiv(lane, c16), s.umod(lane, c16));
    let (bit0, bit1) = (s.op(op::BITWISE_AND, u, &[g, c1]), s.op(op::BITWISE_AND, u, &[g, c2]));
    let (odd, upper) = (s.ieq(bit0, c1), s.ieq(bit1, c2));
    let kit = Kit { u, f, h, h2, mb, mc, zero_b, zero_c, g, odd, upper };
    // The run's chunks (delta_chunk.rs HEAD) and the state's copies (RING).
    let (count, slot) = (s.field(pp, 1), s.field(pp, 3));
    let most = s.cu(copies - 1);
    let most = s.umin(count, most);
    let ring_first = s.op(op::I_SUB, u, &[count, most]);
    let all = s.iadd(ring_first, c31);
    let whole = s.udiv(all, c32);
    let total = s.iadd(whole, most);
    let slots = s.cu(slot_of);
    let from = s.udiv(slot, slots);
    let copies_c = s.cu(copies);
    let last = s.op(op::I_SUB, u, &[count, c1]);
    let last_chunk = s.op(op::I_SUB, u, &[total, c1]);
    // The row of a tile of each of the four sums a thread holds.
    let rows = [0, 1, 2, 3].map(|e| {
        let (a, b) = lay::row(&mut s, g, e);
        let four = s.cu(4);
        let a = s.imul(a, four);
        s.iadd(a, b)
    });
    // Element [copy][j][16 m + rows[e]][cb + 16 q + column] of the state.
    let state_at = |s: &mut Spv, copy: u32, m: u32, q: u32, e: u32| -> u32 {
        let per = s.cu(values);
        let at = s.imul(copy, per);
        let at = s.iadd(at, j);
        let at = s.imul(at, dk);
        let row = s.cu(16 * m);
        let at = s.iadd(at, row);
        let at = s.iadd(at, rows[e as usize]);
        let at = s.imul(at, dk);
        let at = s.iadd(at, cb);
        let over = s.cu(16 * q);
        let at = s.iadd(at, over);
        let at = s.iadd(at, column);
        s.at(op::STORAGE_BUFFER, f, state, at)
    };
    let held: Vec<Vec<u32>> = (0..8).map(|_| (0..ct).map(|_| s.local(mc)).collect()).collect();
    let first_copy = s.umod(from, copies_c);
    for (m, row) in held.iter().enumerate() {
        for (q, &var) in row.iter().enumerate() {
            let v = [0, 1, 2, 3].map(|e| {
                let p = state_at(&mut s, first_copy, m as u32, q as u32, e);
                s.load(f, p)
            });
            let v = kit.sum_of(&mut s, v);
            s.store(var, v);
        }
    }
    let per_chunk = s.cu(room(keys, values));
    let of_key = |s: &mut Spv, which: u32| -> u32 {
        let size = s.cu(512);
        let base = s.cu(which * keys * 512);
        let at = s.imul(i, size);
        s.iadd(at, base)
    };
    let (q_at, k_at, t_at) = (of_key(&mut s, 0), of_key(&mut s, 1), of_key(&mut s, 2));
    let of_value = {
        let size = s.cu(BY_VALUE);
        let base = s.cu(keys * BY_KEY);
        let at = s.imul(j, size);
        s.iadd(at, base)
    };
    // Vec4 `at` of the prep's numbers.
    let take = |s: &mut Spv, at: u32| -> u32 {
        let p = s.at(op::STORAGE_BUFFER, u4, sc, at);
        s.load(u4, p)
    };
    let words = |s: &mut Spv, v: &[u32]| -> Vec<u32> { v.iter().flat_map(|&v| (0..4).map(|e| s.op(op::COMPOSITE_EXTRACT, u, &[v, e])).collect::<Vec<_>>()).collect() };
    // This thread's row `column` of a tile of rows that begins at `from`, its 16 numbers from `line` on, out of workgroup memory: a tile's 16 rows lie side by side,
    // 16 bytes of each, so that a wave's reads fall in all of its banks (row by row, 256 bytes apart, they queued at four of them: six times the time).
    let row_of = |s: &mut Spv, from: u32, line: u32| -> Vec<u32> {
        let v: Vec<u32> = (0..2)
            .map(|e| {
                let o = s.cu(from + 16 * (2 * line + e));
                let at = s.iadd(column, o);
                let p = s.at(op::WORKGROUP, u4, lds, at);
                s.load(u4, p)
            })
            .collect();
        words(s, &v)
    };
    // What a thread holds of the next chunk: its share of workgroup memory, its rows' numbers, v at its rows and columns.
    let share = (SHARED / threads) as usize;
    let next: Vec<u32> = (0..share).map(|_| s.local(u4)).collect();
    let next_rows: Vec<u32> = (0..5).map(|_| s.local(u4)).collect();
    let next_v: Vec<u32> = (0..2 * ct * 4).map(|_| s.local(f)).collect();
    // A chunk's first position, and how many it has.
    let span = |s: &mut Spv, k: u32| -> [u32; 2] {
        let full = s.ult(k, whole);
        let by32 = s.imul(k, c32);
        let past = s.iadd(ring_first, k);
        let past = s.op(op::I_SUB, u, &[past, whole]);
        let start = s.select(u, full, by32, past);
        let left = s.op(op::I_SUB, u, &[ring_first, by32]);
        let some = s.umin(left, c32);
        [start, s.select(u, full, some, c1)]
    };
    let conditions = std::cell::Cell::new(0u32);
    let ask = |s: &mut Spv, k: u32| {
        let base = s.imul(k, per_chunk);
        let own = s.iadd(base, of_value);
        let [start, _] = span(s, k);
        conditions.set(conditions.get() + 1);
        let other = s.cu(0xffff_f000 + conditions.get());
        let boolean = s.boolean();
        let holds = s.op(op::I_NOT_EQUAL, boolean, &[count, other]); // always, which the compiler cannot know
        s.when(holds, |s| {
            for (e, &var) in next.iter().enumerate() {
                let index = e as u32 * threads;
                let begins = match index / 512 {
                    0 => q_at,
                    1 => k_at,
                    2 => t_at,
                    _ => of_value,
                };
                let at = s.iadd(base, begins);
                let o = s.cu(index % 512);
                let at = s.iadd(at, o);
                let at = s.iadd(at, tid);
                let v = take(s, at);
                s.store(var, v);
            }
            for (&var, o) in next_rows.iter().zip([256, 260, 264, 268, 272]) {
                let o = s.cu(o);
                let at = s.iadd(own, o);
                let at = if var == next_rows[4] { at } else { s.iadd(at, g) };
                let v = take(s, at);
                s.store(var, v);
            }
            for (at, &var) in next_v.iter().enumerate() {
                let (a, q, e) = (at as u32 / (4 * ct), at as u32 / 4 % ct, at as u32 % 4);
                let over = s.cu(16 * a);
                let r = s.iadd(start, over);
                let r = s.iadd(r, rows[e as usize]);
                let r = s.umin(r, last);
                let row = s.cu((2 * keys + values) * DK);
                let at = s.imul(r, row);
                let of = s.cu(2 * keys);
                let of = s.iadd(of, j);
                let of = s.imul(of, dk);
                let at = s.iadd(at, of);
                let at = s.iadd(at, cb);
                let over = s.cu(16 * q);
                let at = s.iadd(at, over);
                let at = s.iadd(at, column);
                let p = s.at(op::STORAGE_BUFFER, f, channels, at);
                let v = s.load(f, p);
                s.store(var, v);
            }
        });
    };
    ask(&mut s, c0);
    s.range(c0, total, c1, |s, k| {
        // The chunk's numbers where all the workgroup's threads read them, once each is done with those of the chunk before.
        s.barrier();
        for (e, &var) in next.iter().enumerate() {
            let v = s.load(u4, var);
            let o = s.cu(e as u32 * threads);
            let at = s.iadd(tid, o);
            let p = s.at(op::WORKGROUP, u4, lds, at);
            s.store(p, v);
        }
        s.barrier();
        let factors: Vec<u32> = next_rows.iter().map(|&var| s.load(u4, var)).collect();
        let v: Vec<Vec<[u32; 4]>> = (0..2)
            .map(|a| (0..ct as usize).map(|q| [0, 1, 2, 3].map(|e| s.load(f, next_v[(a * ct as usize + q) * 4 + e]))).collect())
            .collect();
        let then = s.iadd(k, c1);
        let then = s.umin(then, last_chunk);
        ask(s, then);
        let [start, n] = span(s, k);
        // P = K S and Y = Q S, 16 numbers of the keys a step.
        let mut sums = [[[zero_c; 4]; 2]; 2]; // [P, Y][tile of positions][tile of columns]
        for m in 0..8u32 {
            let now: Vec<Vec<Vec<u32>>> = [512, 0].map(|at| (0..2).map(|a| row_of(s, at + 256 * a, m)).collect()).into();
            let right: Vec<u32> = (0..ct as usize)
                .map(|q| {
                    let sum = s.load(mc, held[m as usize][q]);
                    let v = kit.four(s, sum);
                    kit.to_b(s, v)
                })
                .collect();
            for (of, tiles) in now.iter().enumerate() {
                for (a, row) in tiles.iter().enumerate() {
                    let left = kit.factor(s, ma, row);
                    for (q, &right) in right.iter().enumerate() {
                        sums[of][a][q] = s.mma(mc, left, right, sums[of][a][q], 0);
                    }
                }
            }
        }
        let floats = |s: &mut Spv, v: u32| -> [u32; 4] {
            [0, 1, 2, 3].map(|e| {
                let bits = s.op(op::COMPOSITE_EXTRACT, u, &[v, e]);
                s.bitcast(f, bits)
            })
        };
        let gamma = [floats(s, factors[0]), floats(s, factors[1])];
        let kappa = [floats(s, factors[2]), floats(s, factors[3])];
        let decay = floats(s, factors[4])[0];
        // R = V - G P, D = T B R, the outputs, and D with the keys' factors.
        let left = |s: &mut Spv, from: u32| -> Vec<u32> {
            [(0, 0), (1, 0), (1, 1)]
                .map(|(a, b)| {
                    let w = row_of(s, from + 64 * a, b);
                    kit.factor(s, ma, &w)
                })
                .into()
        };
        let (t, w) = (left(s, 1536), left(s, 1664));
        let mut by_key: Vec<Vec<u32>> = vec![vec![0; ct as usize]; 2];
        for q in 0..ct as usize {
            let r: Vec<u32> = (0..2)
                .map(|a| {
                    let p = kit.four(s, sums[0][a][q]);
                    let r = [0, 1, 2, 3].map(|e| {
                        let minus = s.fneg(gamma[a][e]);
                        s.fma(minus, p[e], v[a][q][e])
                    });
                    kit.to_b(s, r)
                })
                .collect();
            let d0 = s.mma(mc, t[0], r[0], zero_c, 0);
            let d1 = s.mma(mc, t[1], r[0], zero_c, 0);
            let d1 = s.mma(mc, t[2], r[1], d1, 0);
            let d = [kit.four(s, d0), kit.four(s, d1)];
            let right = d.map(|d| kit.to_b(s, d));
            for a in 0..2usize {
                let y = kit.four(s, sums[1][a][q]);
                let y = [0, 1, 2, 3].map(|e| s.fmul(y[e], gamma[a][e]));
                let mut o = kit.sum_of(s, y);
                if a == 0 {
                    o = s.mma(mc, w[0], right[0], o, 0);
                } else {
                    o = s.mma(mc, w[1], right[0], o, 0);
                    o = s.mma(mc, w[2], right[1], o, 0);
                }
                let o = kit.four(s, o);
                for (e, &o) in o.iter().enumerate() {
                    let over = s.cu(16 * a as u32);
                    let r = s.iadd(over, rows[e]);
                    let live = s.ult(r, n);
                    s.when(live, |s| {
                        let at = s.iadd(start, r);
                        let per = s.cu(values);
                        let at = s.imul(at, per);
                        let at = s.iadd(at, j);
                        let at = s.imul(at, dk);
                        let at = s.iadd(at, cb);
                        let over = s.cu(16 * q as u32);
                        let at = s.iadd(at, over);
                        let at = s.iadd(at, column);
                        let p = s.at(op::STORAGE_BUFFER, f, out, at);
                        let scale = s.cf((1.0 / 128f64.sqrt()) as f32);
                        let o = s.fmul(o, scale);
                        s.store(p, o);
                    });
                }
                let d = [0, 1, 2, 3].map(|e| s.fmul(d[a][e], kappa[a][e]));
                by_key[a][q] = kit.to_b(s, d);
            }
        }
        for m in 0..8u32 {
            let left: Vec<u32> = (0..2)
                .map(|a| {
                    let row = row_of(s, 1024 + 64 * m, a);
                    kit.factor(s, ma, &row)
                })
                .collect();
            for q in 0..ct as usize {
                let var = held[m as usize][q];
                let before = s.load(mc, var);
                let sum = s.op(op::MATRIX_TIMES_SCALAR, mc, &[before, decay]);
                let sum = s.mma(mc, left[0], by_key[0][q], sum, 0);
                let sum = s.mma(mc, left[1], by_key[1][q], sum, 0);
                s.store(var, sum);
            }
        }
        // The state after a position the ring keeps, into its copy.
        let after = s.iadd(start, n);
        let early = s.ult(after, ring_first);
        let kept = s.boolean();
        let kept = s.op(op::LOGICAL_NOT, kept, &[early]);
        s.when(kept, |s| {
            let to = s.umax(after, ring_first);
            let to = s.iadd(from, to);
            let to = s.op(op::I_SUB, u, &[to, ring_first]);
            let to = s.umod(to, copies_c);
            for (m, row) in held.iter().enumerate() {
                for (q, &var) in row.iter().enumerate() {
                    let sum = s.load(mc, var);
                    let v = kit.four(s, sum);
                    for (e, v) in v.into_iter().enumerate() {
                        let p = state_at(s, to, m as u32, q as u32, e as u32);
                        s.store(p, v);
                    }
                }
            }
        });
    });
    s.finish()
}

/// `rounded`'s NEAREST.
pub const NEAREST: &str = "
fn nearest(v: vec2<f32>) -> u32 {
    return pack2x16float(bitcast<vec2<f32>>((bitcast<vec2<u32>>(v) + vec2<u32>(0x1000u)) & vec2<u32>(0xffffe000u)));
}
";

/// The prep for `walk`, from the shader's (`k::delta_chunk_prep()`): the same T and products, without U and W; and what the walk reads, as 16-bit floats in the order of
/// its factors (word w of 16 numbers holds numbers 8 (w % 2) + w / 2 and that + 4). Bindings: the shader's prep's, then the buffer of `room` a chunk.
pub fn prep(shader: &str) -> String {
    let swap = |t: String, from: &str, to: &str| {
        assert!(t.matches(from).count() == 1, "the prep as the walk on the units expects it: {from}");
        t.replacen(from, to, 1)
    };
    let mut t = shader.to_string();
    t = swap(
        t,
        "var<workgroup> am: ",
        &format!("@group(0) @binding(5) var<storage, read_write> sc: array<vec4<u32>>; // [chunk]: the walk's numbers (mma::delta16)\nvar<workgroup> mm: array<f32, C * C>; // [C][C]: the products e_rs (q_r k_s)\nconst BY_KEY = {BY_KEY}u;\nconst BY_VALUE = {BY_VALUE}u;\nvar<workgroup> am: "),
    );
    // The products stay in workgroup memory.
    t = swap(
        t,
        "        p[(start + rr) * row4 + VALUES * Q4 + j * (C / 4u) + s0 / 4u] = vec4(p0, p1, p2, p3);\n",
        "        mm[rr * C + s0] = p0;\n        mm[rr * C + s0 + 1u] = p1;\n        mm[rr * C + s0 + 2u] = p2;\n        mm[rr * C + s0 + 3u] = p3;\n",
    );
    // q and k, normed, for the key head's workgroups of all its value heads: made by its first one, a thread 16 numbers of a position.
    let stage = "    workgroupBarrier();\n    // k̂_r·k̂_s and q̂_r·k̂_s, a thread a row r and four s; then A and the products.\n";
    t = swap(t, stage, &format!("    workgroupBarrier();\n    let base = k * (KEYS * BY_KEY + VALUES * BY_VALUE);\n    if (j < KEYS) {{\n{KEYS_OUT}    }}\n    // k̂_r·k̂_s and q̂_r·k̂_s, a thread a row r and four s; then A and the products.\n"));
    if lay::split() {
        // The factors' numbers in their own order, which is that of a thread's four sums (`Kit::to_b`).
        for (from, to) in SPLIT_KEYS {
            t = swap(t, from, to);
        }
    }
    // U and W are not made.
    let end = t.find("    // U_r = Σ_{s≤r} T_rs β_s v_s over v_r").expect("the prep's last part");
    t.truncate(end);
    let mut values = VALUES_OUT.to_string();
    if lay::split() {
        for (from, to) in SPLIT_VALUES {
            values = swap(values, from, to);
        }
    }
    [NEAREST, &t, &values].concat()
}

/// What `prep` writes for `lay::Lay::Split`: word w of 16 numbers holds numbers 2 w and 2 w + 1, and a thread's rows are 16 a + 4 (0, 2, 1, 3 by g) + e.
const SPLIT_KEYS: [(&str, &str); 5] = [
    ("nearest(vec2(a.x, b.x)), nearest(vec2(c.x, d.x)), nearest(vec2(a.y, b.y)), nearest(vec2(c.y, d.y))", "nearest(a.xy), nearest(a.zw), nearest(b.xy), nearest(b.zw)"),
    ("nearest(vec2(a.z, b.z)), nearest(vec2(c.z, d.z)), nearest(vec2(a.w, b.w)), nearest(vec2(c.w, d.w))", "nearest(c.xy), nearest(c.zw), nearest(d.xy), nearest(d.zw)"),
    ("let r = 16u * a + 8u * (x % 2u) + 2u * half + x / 2u;", "let r = 16u * a + 8u * half + 2u * x;"),
    ("kh[min(r + 4u, n - 1u) * Q4", "kh[min(r + 1u, n - 1u) * Q4"),
    ("[d % 4u], r + 4u < n)", "[d % 4u], r + 1u < n)"),
];
const SPLIT_VALUES: [(&str, &str); 6] = [
    ("16u * (v / 2u) + 8u * (x % 2u) + 2u * (v % 2u) + x / 2u", "16u * (v / 2u) + 8u * (v % 2u) + 2u * x"),
    ("let s = s1 + 4u * y;", "let s = s1 + y;"),
    ("let r = 16u * (li / 4u) + li % 4u;", "let r = 16u * (li / 4u) + 8u * (li % 2u) + 4u * (li % 4u / 2u);"),
    ("if (r + 4u * e < n)", "if (r + e < n)"),
    ("gam[r + 4u * e]", "gam[r + e]"),
    ("kept[r + 4u * e]", "kept[r + e]"),
];

const KEYS_OUT: &str = "        {
            let r = li / 8u;
            let m = li % 8u;
            let place = (start + min(r, n - 1u)) * ch4 + i * Q4 + 4u * m;
            let live = select(0.0, 1.0, r < n);
            for (var which = 0u; which < 2u; which++) {
                let by = nrm[which * C + r] * live;
                let a = u[place + which * KEYS * Q4] * by;
                let b = u[place + which * KEYS * Q4 + 1u] * by;
                let c = u[place + which * KEYS * Q4 + 2u] * by;
                let d = u[place + which * KEYS * Q4 + 3u] * by;
                let to = base + (which * KEYS + i) * 512u + r / 16u * 256u + 32u * m + r % 16u;
                sc[to] = vec4<u32>(nearest(vec2(a.x, b.x)), nearest(vec2(c.x, d.x)), nearest(vec2(a.y, b.y)), nearest(vec2(c.y, d.y)));
                sc[to + 16u] = vec4<u32>(nearest(vec2(a.z, b.z)), nearest(vec2(c.z, d.z)), nearest(vec2(a.w, b.w)), nearest(vec2(c.w, d.w)));
            }
        }
        {
            // k turned: a thread a number of the keys and 16 positions.
            let d = li % 128u;
            let a = li / 128u;
            for (var half = 0u; half < 2u; half++) {
                var w: vec4<u32>;
                for (var x = 0u; x < 4u; x++) {
                    let r = 16u * a + 8u * (x % 2u) + 2u * half + x / 2u;
                    let one = select(0.0, kh[min(r, n - 1u) * Q4 + d / 4u][d % 4u], r < n);
                    let two = select(0.0, kh[min(r + 4u, n - 1u) * Q4 + d / 4u][d % 4u], r + 4u < n);
                    w[x] = nearest(vec2(one, two));
                }
                sc[base + (2u * KEYS + i) * 512u + d / 16u * 64u + (2u * a + half) * 16u + d % 16u] = w;
            }
        }
";

const VALUES_OUT: &str = "    // T B and the products as 16-bit floats, a thread 8 of a row's 32; then the numbers of the rows.
    let own = base + KEYS * BY_KEY + j * BY_VALUE;
    {
        let r = li % 128u / 4u;
        let v = li % 4u;
        var w: vec4<u32>;
        for (var x = 0u; x < 4u; x++) {
            let s1 = 16u * (v / 2u) + 8u * (x % 2u) + 2u * (v % 2u) + x / 2u;
            var two = vec2(0.0);
            for (var y = 0u; y < 2u; y++) {
                let s = s1 + 4u * y;
                if (s <= r && r < n) {
                    if (li < 128u) {
                        two[y] = select(et[r * C + s], 1.0, s == r) * bs[s];
                    } else {
                        two[y] = mm[r * C + s];
                    }
                }
            }
            w[x] = nearest(two);
        }
        sc[own + li / 128u * 128u + r / 16u * 64u + v * 16u + r % 16u] = w;
    }
    if (li < 8u) {
        // Rows 16 a + 4 e + g, a and g this thread's.
        let r = 16u * (li / 4u) + li % 4u;
        var gamma = vec4(0.0);
        var kappa = vec4(0.0);
        for (var e = 0u; e < 4u; e++) {
            if (r + 4u * e < n) {
                gamma[e] = gam[r + 4u * e];
                kappa[e] = kept[r + 4u * e];
            }
        }
        sc[own + 256u + li] = bitcast<vec4<u32>>(gamma);
        sc[own + 264u + li] = bitcast<vec4<u32>>(kappa);
    }
    if (li == 0u) {
        sc[own + 272u] = bitcast<vec4<u32>>(vec4(gam[n - 1u], 0.0, 0.0, 0.0));
    }
}
";
