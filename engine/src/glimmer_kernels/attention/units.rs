//! The attention of a long prompt that is read faster and not exactly, on AMD's matrix units, as `crate::slabs::units` has its products: queries, keys, values and
//! the exponentials of the scores are 16-bit floats, which the units multiply 16 x 16 x 16 at a time, adding up in f32.
//!
//! **A group** takes four rows of a run, their 16 queries of a key/value head, and every position that they see, 128 after 128. Its four subgroups share a block's
//! work twice over. First each has 32 of the positions, multiplies their keys by all the queries and leaves the exponentials of these scores in workgroup memory.
//! Then each has 32 of a value's 128 numbers and multiplies those of all 128 positions by the exponentials of all four. So no score leaves the group, and a
//! subgroup has a quarter of the sums, few enough for its registers.
//!
//! **The greatest score.** A 16-bit float is less than 2^16 and has all its 11 bits down to 2^-14, while the exponentials of a row's scores lie up to 2^126 apart
//! (`super::safe`). So a query's are made relative to the greatest score that it has met, its `top`: e = 2^(x - top + 14), x the score as a power of two. A score
//! may lie up to `SLACK` above it; where one lies further, what the query has summed is made smaller by 2^(top - x), and x is its `top`. What lies more than 28
//! powers of two below the greatest has fewer bits, and what lies 38 below it counts as nothing.
//!
//! What a query comes to follows from its position alone, for the blocks begin at multiples of 128: it is the same in every run.

use super::{BLOCK, Bound, HEAD, Own, Sight, TILE, Turn, key_word, pair, value_word};
use crate::mma::{Spv, WAVE, lay, op};
use crate::nemo_kernels::{Access, Kernel, fast};
use std::sync::Arc;

/// What the kernel's text begins with: its words are made from it (`from_marker`).
pub const MARKER: &str = "mma attention ";

/// The rows of a group, and its subgroups.
pub const ROWS: usize = 4;
const WAVES: u32 = 4;
/// The queries of a key/value head: a side of the units' matrices.
pub const QUERIES: usize = 16;
/// The exponential of a query's `top`, and how far above that a score may lie, as powers of two: a 16-bit float has room for both.
const HIGH: f32 = 14.0;
const SLACK: f32 = 1.9;

/// Whether there is a kernel for it.
pub fn takes(sight: &Sight) -> bool {
    sight.per() == QUERIES && sight.own == Own::Before
}

/// The words of the kernel, given what stands behind MARKER in its text.
pub fn from_marker(rest: &str) -> Option<Vec<u32>> {
    let n: Vec<usize> = rest.split(' ').map(|n| n.parse().ok()).collect::<Option<_>>()?;
    let &[kv, window, room, span, goes_on, ends, gated] = &n[..] else { return None };
    let sight = Sight { heads: kv * QUERIES, kv, window: (window > 0).then_some(window), own: Own::Before, room, span };
    Some(walk(&sight, Turn { goes_on: goes_on == 1, ends: ends == 1, gated: gated == 1 }))
}

/// The attention of a run's rows over the positions of a piece, `Sight::span` of them from `Piece::first` on, or with a window over all that a row sees; what
/// `super::attend` and `super::join` do for a short run.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0, 1 | `Pos`, `Piece` | uniform |
/// | 2 | the queries as 16-bit floats (`super::heads`) | read |
/// | 3, 4 | the block's keys, and its values | read |
/// | 5 | where `ends` and `gated`: the gate, [row][heads][128] | read |
/// | then | unless one piece is all: the totals, [row][head][128 sums, `top`, the sum of the exponentials] | read where `ends`, else write (read too) |
/// | then | where `ends`: the product's input, [row][heads][128] | write |
///
/// Dispatch [rows / 4, kv, 1].
pub fn attend(sight: &Sight, turn: Turn) -> Kernel {
    use Access::*;
    assert!(takes(sight) && sight.room.is_multiple_of(BLOCK) && sight.span.is_multiple_of(BLOCK), "{sight:?} on the units");
    let Turn { goes_on, ends, gated } = turn;
    let (carries, gated) = (goes_on || !ends, gated && ends);
    let Sight { heads, kv, window, room, span, .. } = *sight;
    let text = format!("{MARKER}{kv} {} {room} {span} {} {} {}", window.unwrap_or(0), goes_on as u8, ends as u8, gated as u8);
    let sight = *sight;
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        // The formula, in 64 bits: near what the card makes, not its bits.
        let (at, first) = (b.pos(), b.u32s(1)[0] as usize);
        let kept = 5 + gated as usize;
        let out = kept + carries as usize;
        crate::cpu::run(at.count as usize, &|row| {
            fast(|| {
                let own = at.pos as usize + row;
                let seen = match window {
                    Some(w) => (own + 1).saturating_sub(w)..own + 1,
                    None => first..(own + 1).min(first + span),
                };
                for h in 0..heads {
                    let q: Vec<f32> = (0..HEAD / 2).flat_map(|i| pair(b.u32s(2)[(((row * kv + h / QUERIES) * 8 + i / 8) * QUERIES + h % QUERIES) * 8 + i % 8])).collect();
                    let held = (row * heads + h) * (HEAD + 2);
                    let mut sums: Vec<f64> = if goes_on { b.f32s(kept)[held..held + HEAD + 2].iter().map(|&v| v as f64).collect() } else { vec![0.0; HEAD + 2] };
                    let mut top = if goes_on { sums[HEAD] } else { f64::NEG_INFINITY };
                    for p in seen.clone() {
                        let keys = (0..HEAD / 2).flat_map(|i| pair(b.u32s(3)[key_word(&sight, h / QUERIES, p % room, i)]));
                        let x = keys.zip(&q).map(|(k, q)| k as f64 * *q as f64).sum::<f64>() * std::f64::consts::LOG2_E / (HEAD as f64).sqrt();
                        if x > top {
                            let by = (top - x).exp2();
                            sums.iter_mut().for_each(|s| *s *= by);
                            top = x;
                        }
                        let e = (x - top + HIGH as f64).exp2();
                        for i in 0..HEAD / 2 {
                            let v = pair(b.u32s(4)[value_word(&sight, h / QUERIES, p % room, i)]);
                            (0..2).for_each(|c| sums[2 * i + c] += e * v[c] as f64);
                        }
                        sums[HEAD + 1] += e;
                    }
                    if !ends {
                        sums[HEAD] = top.max(-1e20);
                        // Safety: numbers of this row alone.
                        unsafe { b.f32s_mut(kept, held..held + HEAD + 2) }.iter_mut().zip(&sums).for_each(|(to, v)| *to = *v as f32);
                        continue;
                    }
                    let place = (row * heads + h) * HEAD;
                    // Safety: as above.
                    let to = unsafe { b.f32s_mut(out, place..place + HEAD) };
                    for (j, to) in to.iter_mut().enumerate() {
                        let open = if gated { 1.0 + (-b.f32s(5)[place + j] as f64).exp() } else { 1.0 };
                        *to = (sums[j] / sums[HEAD + 1] / open) as f32;
                    }
                }
            })
        });
    });
    let access = [Uniform, Uniform, Read, Read, Read].into_iter().chain(gated.then_some(Read)).chain(carries.then_some(if ends { Read } else { Write })).chain(ends.then_some(Write)).collect();
    let name = if window.is_some() { "attention in a window on the units" } else { "attention on the units" };
    Kernel { name: format!("{name}, {turn:?}, {sight:?}"), text, constants: vec![], access, twin }
}

/// The dispatch for a run of so many rows.
pub fn groups(sight: &Sight, rows: usize) -> [u32; 3] {
    [rows.div_ceil(ROWS) as u32, sight.kv as u32, 1]
}

/// The kernel's words.
fn walk(sight: &Sight, turn: Turn) -> Vec<u32> {
    /// A block's steps by keys and by values, 16 numbers of the keys or 16 positions each: a thread loads four vec4 for one, so many steps ahead.
    const STEPS: u32 = 8;
    const AHEAD: u32 = 2;
    /// The vec4 of a row's queries, and of 16 numbers of them.
    const ROW: u32 = 256;
    const PART: u32 = 32;
    /// The vec2 of the exponentials of a row's queries for 16 positions.
    const TILES: u32 = 64;
    let (kv, room, window) = (sight.kv as u32, sight.room as u32, sight.window.map(|w| w as u32));
    let heads = sight.heads as u32;
    let Turn { goes_on, ends, gated } = turn;
    let (carries, gated) = (goes_on || !ends, gated && ends);
    let mut s = Spv::new([WAVE * WAVES, 1, 1], &[op::FLOAT16, op::GROUP_NON_UNIFORM, op::GROUP_NON_UNIFORM_BALLOT, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, f, h, truth) = (s.u32t(), s.f32t(), s.f16t(), s.boolean());
    let [u2, u3, u4] = [2, 3, 4].map(|n| s.ty(op::TYPE_VECTOR, &[u, n]));
    let [f2, f4] = [2, 4].map(|n| s.ty(op::TYPE_VECTOR, &[f, n]));
    let [h2, h4] = [2, 4].map(|n| s.ty(op::TYPE_VECTOR, &[h, n]));
    let truth4 = s.ty(op::TYPE_VECTOR, &[truth, 4]);
    let (pp, piece) = (s.uniform4(0), s.uniform4(1));
    let mut binding = 1;
    let mut bound = |s: &mut Spv, (ty, bytes): (u32, u32), there: bool, written: bool| -> u32 {
        if !there {
            return 0;
        }
        binding += 1;
        let v = s.storage(binding, ty, bytes);
        if !written {
            s.decorate(v, &[op::NON_WRITABLE]);
        }
        v
    };
    let [q, k, v] = [0; 3].map(|_| bound(&mut s, (u4, 16), true, false));
    let gate = bound(&mut s, (f2, 8), gated, false);
    let kept = bound(&mut s, (f2, 8), carries, !ends);
    let out = bound(&mut s, (f2, 8), ends, true);
    let group = s.builtin(u3, op::WORKGROUP_ID);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let wave = s.builtin(u, op::SUBGROUP_ID);
    let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
    // Workgroup memory, of which a card has 32 KB for a group: the queries, [row][16 numbers][query], without the last 16 numbers of the last row, which stand in
    // registers; the exponentials, [row][16 positions][query]; and one word.
    let asked = s.shared(u4, ROWS as u32 * ROW - PART);
    let es = s.shared(u2, ROWS as u32 * STEPS * TILES);
    let word = s.shared(u, 1);
    let (ma, mb, mc) = (s.mat(h, op::USE_A), s.mat(h, op::USE_B), s.mat(f, op::USE_ACC));
    let zero = s.cf(0.0);
    let zc = s.fill(mc, zero);
    let [c0, c1, c2, c4, c16] = [0, 1, 2, 4, 16].map(|v| s.cu(v));
    let [gx, head] = [0, 1].map(|n| s.op(op::COMPOSITE_EXTRACT, u, &[group, n]));
    let (base, count) = (s.field(pp, 0), s.field(pp, 1));
    let row0 = s.imul(gx, c4);
    let live = s.ult(row0, count);
    // Of each row: its sums, [the even numbers of a value and the odd ones]; a block's scores, [16 positions], and these as powers of two; its `top`, and the
    // thread's part of the sum of the exponentials.
    let [held, scores] = [0; 2].map(|_| [0; ROWS].map(|_| [0; 2].map(|_| s.local(mc))));
    let xs = [0; ROWS].map(|_| [0; 2].map(|_| s.local(f4)));
    let [tops, sums] = [0; 2].map(|_| [0; ROWS].map(|_| s.local(f)));
    let last_part = s.local(mb);
    let slots = [0; AHEAD as usize].map(|_| [0; 4].map(|_| s.local(u4)));
    let both = [0; 2].map(|_| s.local(f2)); // `together`
    s.when(live, |s| {
        let (g, column) = (s.udiv(lane, c16), s.umod(lane, c16));
        // True, which the compiler cannot know: what stands behind such a question it leaves where it is.
        let nothing = { let c24 = s.cu(24); s.op(op::SHIFT_RIGHT_LOGICAL, u, &[count, c24]) };
        let open = s.ieq(nothing, c0);
        let plus = |s: &mut Spv, a: u32, n: u32| { let n = s.cu(n); s.iadd(a, n) };
        let times = |s: &mut Spv, a: u32, n: u32| { let n = s.cu(n); s.imul(a, n) };
        let less = |s: &mut Spv, a: u32, b: u32| s.op(op::I_SUB, u, &[a, b]);
        let part = |s: &mut Spv, ty: u32, v: u32, n: usize| s.op(op::COMPOSITE_EXTRACT, ty, &[v, n as u32]);
        let get = |s: &mut Spv, class: u32, ty: u32, var: u32, at: u32| { let p = s.at(class, ty, var, at); s.load(ty, p) };
        let put = |s: &mut Spv, class: u32, ty: u32, var: u32, at: u32, v: u32| { let p = s.at(class, ty, var, at); s.store(p, v) };
        // The 16-bit floats of a vec4 of words, two of each.
        let halves = |s: &mut Spv, v: u32| -> Vec<u32> {
            (0..4).flat_map(|e| { let word = part(s, u, v, e); let two = s.bitcast(h2, word); [0, 1].map(|c| part(s, h, two, c)) }).collect()
        };
        // The rows, the last one again for those past the run's end, and their positions.
        let last = less(s, count, c1);
        let rows: Vec<u32> = (0..ROWS as u32).map(|t| { let row = plus(s, row0, t); s.umin(row, last) }).collect();
        let own: Vec<u32> = rows.iter().map(|&row| s.iadd(base, row)).collect();
        // What row of a tile a component of the thread's sums is of; and the quarter of a tile's 16 positions where its exponentials stand.
        let of_tile: Vec<u32> = (0..4).map(|j| { let (a, b) = lay::row(s, g, j); let a = s.imul(a, c4); s.iadd(a, b) }).collect();
        let quarter = { let (a, b) = lay::row(s, g, 0); if lay::split() { a } else { b } };
        let query = { let first = s.imul(head, c16); s.iadd(first, column) };
        // The thread's four pairs of a value's numbers.
        let pairs: Vec<u32> = { let own = s.imul(wave, c16); of_tile.iter().map(|&r| s.iadd(own, r)).collect() };
        for (t, &row) in rows.iter().enumerate() {
            let from = times(s, row, kv);
            let from = s.iadd(from, head);
            let from = times(s, from, ROW);
            let copy = |s: &mut Spv| {
                let at = s.iadd(from, tid);
                let v = get(s, op::STORAGE_BUFFER, u4, q, at);
                let to = plus(s, tid, ROW * t as u32);
                put(s, op::WORKGROUP, u4, asked, to, v);
            };
            if t + 1 < ROWS {
                copy(s);
                continue;
            }
            let there = { let most = s.cu(ROW - PART); s.ult(tid, most) };
            s.when(there, copy);
            let at = plus(s, from, ROW - PART);
            let own = s.imul(column, c2);
            let at = s.iadd(at, own);
            let numbers: Vec<u32> = (0..2).flat_map(|e| { let at = plus(s, at, e); let v = get(s, op::STORAGE_BUFFER, u4, q, at); halves(s, v) }).collect();
            let m = lay::factor(s, mb, g, &numbers);
            s.store(last_part, m);
        }
        // Where a row's totals stand: 65 pairs, the last one `top` and the sum of the exponentials, which the first of the query's 16 threads takes over.
        let kept_at = |s: &mut Spv, row: u32| { let at = times(s, row, heads); let at = s.iadd(at, query); times(s, at, HEAD as u32 / 2 + 1) };
        let place = { let four = s.imul(wave, c4); s.iadd(four, g) };
        let first = s.ieq(place, c0);
        for t in 0..ROWS {
            if !goes_on {
                held[t].iter().for_each(|&m| s.store(m, zc));
                let low = s.cf(-1e20);
                s.store(tops[t], low);
                s.store(sums[t], zero);
                continue;
            }
            let from = kept_at(s, rows[t]);
            let two = { let at = plus(s, from, HEAD as u32 / 2); get(s, op::STORAGE_BUFFER, f2, kept, at) };
            let (top, sum) = (part(s, f, two, 0), part(s, f, two, 1));
            s.store(tops[t], top);
            let sum = s.select(f, first, sum, zero);
            s.store(sums[t], sum);
            let mut both = [zc; 2];
            for (j, &pair) in pairs.iter().enumerate() {
                let at = s.iadd(from, pair);
                let two = get(s, op::STORAGE_BUFFER, f2, kept, at);
                both = [0, 1].map(|e| { let one = part(s, f, two, e); s.op(op::COMPOSITE_INSERT, mc, &[one, both[e], j as u32]) });
            }
            held[t].iter().zip(both).for_each(|(&m, v)| s.store(m, v));
        }
        s.barrier();
        let (begin, end) = {
            let end = s.iadd(own[ROWS - 1], c1);
            match window {
                Some(w) => {
                    let before = s.cu(w - 1);
                    let from = s.umax(own[0], before);
                    let from = less(s, from, before);
                    let blocks = s.cu(!(BLOCK as u32 - 1));
                    (s.op(op::BITWISE_AND, u, &[from, blocks]), end)
                }
                None => {
                    let from = s.field(piece, 0);
                    let to = plus(s, from, sight.span as u32);
                    (from, s.umin(end, to))
                }
            }
        };
        // The thread's place in the cache behind a block's: position 32 w + n of the subgroup's 32, and pair 16 w + n of a value.
        let k_own = {
            let (tile, odd) = (s.udiv(wave, c2), s.umod(wave, c2));
            let (tile, odd, own) = (times(s, tile, 16 * TILE as u32), times(s, odd, 32), times(s, head, room * 16));
            let at = s.iadd(tile, odd);
            let at = s.iadd(at, own);
            s.iadd(at, column)
        };
        let v_own = {
            let (pair, own) = (s.imul(wave, c16), times(s, head, room * 16));
            let at = s.iadd(pair, own);
            s.iadd(at, column)
        };
        // What step `step` of the block at position `p0` takes, asked for.
        let ask = |s: &mut Spv, step: u32, p0: u32| {
            let at = { let room = s.cu(room); let at = s.umod(p0, room); s.imul(at, c16) };
            let by_keys = step < STEPS;
            let at = s.iadd(at, if by_keys { k_own } else { v_own });
            for (i, &slot) in slots[(step % AHEAD) as usize].iter().enumerate() {
                let i = i as u32;
                let at = plus(s, at, if by_keys { TILE as u32 * (2 * step + i % 2) + 16 * (i / 2) } else { TILE as u32 * (4 * (step - STEPS) + i) });
                let v = get(s, op::STORAGE_BUFFER, u4, if by_keys { k } else { v }, at);
                s.store(slot, v);
            }
        };
        // The scores' next 16 numbers.
        let by_keys = |s: &mut Spv, step: u32| {
            let slot = slots[(step % AHEAD) as usize];
            let a = [0, 1].map(|n| {
                let numbers: Vec<u32> = (0..2).flat_map(|e| { let v = s.load(u4, slot[2 * n + e]); halves(s, v) }).collect();
                lay::factor(s, ma, g, &numbers)
            });
            for (t, scores) in scores.iter().enumerate() {
                let b = if (t + 1, step + 1) == (ROWS, STEPS) {
                    s.load(mb, last_part)
                } else {
                    let at = s.cu(t as u32 * ROW + step * PART);
                    let p = s.at(op::WORKGROUP, u4, asked, at);
                    s.mload(mb, p, op::COLUMN_MAJOR, c2)
                };
                for (a, &sum) in a.iter().zip(scores) {
                    let before = if step == 0 { zc } else { s.load(mc, sum) };
                    let v = s.mma(mc, *a, b, before, 0);
                    s.store(sum, v);
                }
            }
        };
        // The values of the block's next 16 positions. A tile's stand in the order in which a thread has their exponentials side by side.
        let by_values = |s: &mut Spv, step: u32| {
            let numbers: Vec<Vec<u32>> = slots[(step % AHEAD) as usize].map(|slot| { let v = s.load(u4, slot); halves(s, v) }).into();
            let a = [0, 1].map(|e| {
                let own: Vec<u32> = (0..16).map(|i| if lay::split() { i } else { 4 * (i % 4) + i / 4 }).map(|p| numbers[p / 4][2 * (p % 4) + e]).collect();
                lay::factor(s, ma, g, &own)
            });
            for (t, held) in held.iter().enumerate() {
                let at = s.cu((t as u32 * STEPS + step) * TILES);
                let p = s.at(op::WORKGROUP, u2, es, at);
                let b = s.mload(mb, p, op::COLUMN_MAJOR, c4);
                for (a, &sum) in a.iter().zip(held) {
                    let before = s.load(mc, sum);
                    let v = s.mma(mc, *a, b, before, 0);
                    s.store(sum, v);
                }
            }
        };
        // What the 16 threads of a query have for each row, put together by `with` from `none` on, in the memory of the exponentials, which nobody may read
        // meanwhile. In a loop whose length the compiler cannot know: written out, with all of it asked for at once, it would take the most registers of the
        // kernel.
        let together = |s: &mut Spv, have: &[u32], none: f32, with: &dyn Fn(&mut Spv, u32, u32) -> u32| -> Vec<u32> {
            let own = s.imul(column, c2);
            let mine = times(s, place, 32);
            let mine = s.iadd(mine, own);
            for (e, two) in have.chunks(2).enumerate() {
                let two = s.op(op::COMPOSITE_CONSTRUCT, f2, two);
                let two = s.bitcast(u2, two);
                let at = plus(s, mine, e as u32);
                put(s, op::WORKGROUP, u2, es, at, two);
            }
            s.barrier();
            let none = s.cf(none);
            let none = s.konst(op::CONSTANT_COMPOSITE, f2, &[none; 2]);
            for all in both {
                s.store(all, none);
            }
            let (end, step) = (plus(s, nothing, 16 * 32), s.cu(4 * 32));
            s.range(c0, end, step, |s, i| {
                let from = s.iadd(own, i);
                for (e, all) in both.into_iter().enumerate() {
                    let some: Vec<u32> = (0..4u32).map(|i| { let at = plus(s, from, 32 * i + e as u32); let two = get(s, op::WORKGROUP, u2, es, at); s.bitcast(f2, two) }).collect();
                    let had = s.load(f2, all);
                    let new = some.into_iter().fold(had, |a, b| with(s, a, b));
                    s.store(all, new);
                }
            });
            both.into_iter().flat_map(|all| { let two = s.load(f2, all); [0, 1].map(|c| part(s, f, two, c)) }).collect()
        };
        let most = |s: &mut Spv, ty: u32, a: u32, b: u32| s.glsl(op::GLSL_F_MAX, ty, &[a, b]);
        // Whether a score lies too far above a row's `top`.
        let over = |s: &mut Spv, t: usize, x: u32| { let (top, by) = (s.load(f, tops[t]), s.cf(SLACK)); let end = s.fadd(top, by); s.op(op::F_ORD_GREATER_THAN, truth, &[x, end]) };
        // The exponentials of a block's scores.
        let raise = |s: &mut Spv, p0: u32| {
            let by = { let by = s.cf(std::f32::consts::LOG2_E / (HEAD as f32).sqrt()); s.konst(op::CONSTANT_COMPOSITE, f4, &[by; 4]) };
            for (&score, &x) in scores.iter().flatten().zip(xs.iter().flatten()) {
                let sum = s.load(mc, score);
                let four = [0, 1, 2, 3].map(|j| part(s, f, sum, j));
                let four = s.op(op::COMPOSITE_CONSTRUCT, f4, &four);
                let four = s.op(op::F_MUL, f4, &[four, by]);
                s.store(x, four);
            }
            // What a row does not see: only the blocks where a row's sight begins or ends have such positions.
            let border = {
                let end = plus(s, p0, BLOCK as u32 - 1);
                let behind = s.op(op::U_GREATER_THAN, truth, &[end, own[0]]);
                match window {
                    Some(w) => { let end = plus(s, p0, w); let before = s.op(op::U_LESS_THAN_EQUAL, truth, &[end, own[ROWS - 1]]); s.op(op::LOGICAL_OR, truth, &[behind, before]) }
                    None => behind,
                }
            };
            s.when(border, |s| {
                let from = times(s, wave, 32);
                let from = s.iadd(from, p0);
                let none = { let none = s.cf(-1e30); s.konst(op::CONSTANT_COMPOSITE, f4, &[none; 4]) };
                for n in 0..2 {
                    let tile = plus(s, from, 16 * n as u32);
                    let p: Vec<u32> = of_tile.iter().map(|&r| s.iadd(tile, r)).collect();
                    let p = s.op(op::COMPOSITE_CONSTRUCT, u4, &p);
                    for (own, xs) in own.iter().zip(&xs) {
                        let own = s.op(op::COMPOSITE_CONSTRUCT, u4, &[*own; 4]);
                        let mut sees = s.op(op::U_LESS_THAN_EQUAL, truth4, &[p, own]);
                        if let Some(w) = window {
                            let w = s.cu(w);
                            let w = s.konst(op::CONSTANT_COMPOSITE, u4, &[w; 4]);
                            let end = s.op(op::I_ADD, u4, &[p, w]);
                            let inside = s.op(op::U_GREATER_THAN, truth4, &[end, own]);
                            sees = s.op(op::LOGICAL_AND, truth4, &[sees, inside]);
                        }
                        let x = s.load(f4, xs[n]);
                        let x = s.select(f4, sees, x, none);
                        s.store(xs[n], x);
                    }
                }
            });
            let best: Vec<u32> = xs.iter().map(|xs| {
                let [a, b] = xs.map(|x| s.load(f4, x));
                let four = most(s, f4, a, b);
                let [a, b, c, d] = [0, 1, 2, 3].map(|j| part(s, f, four, j));
                let (a, b) = (most(s, f, a, b), most(s, f, c, d));
                most(s, f, a, b)
            }).collect();
            // A thread that has one too far above its query's `top` says so; the barrier waits for those who still read the exponentials of the block before, too.
            let any = best.iter().enumerate().map(|(t, &x)| over(s, t, x)).collect::<Vec<_>>().into_iter().reduce(|a, b| s.op(op::LOGICAL_OR, truth, &[a, b])).unwrap();
            let this = s.iadd(p0, c1);
            let said = s.at(op::WORKGROUP, u, word, c0);
            s.when(any, |s| s.store(said, this));
            s.barrier();
            let said = s.load(u, said);
            let said = { let subgroup = s.cu(3); s.op(op::GROUP_NON_UNIFORM_BROADCAST_FIRST, u, &[subgroup, said]) };
            let grown = s.ieq(said, this);
            s.when(grown, |s| {
                let best = together(s, &best, -1e30, &|s, a, b| most(s, f2, a, b));
                for (t, &x) in best.iter().enumerate() {
                    let over = over(s, t, x);
                    let old = s.load(f, tops[t]);
                    let new = s.select(f, over, x, old);
                    s.store(tops[t], new);
                    let one = s.cf(1.0);
                    let by = s.fsub(old, new);
                    let by = s.glsl(op::GLSL_EXP2, f, &[by]);
                    let by = s.select(f, over, by, one);
                    let sum = s.load(f, sums[t]);
                    let sum = s.fmul(sum, by);
                    s.store(sums[t], sum);
                    for &m in &held[t] {
                        let mut all = s.load(mc, m);
                        for j in 0..4 {
                            let v = part(s, f, all, j);
                            let v = s.fmul(v, by);
                            all = s.op(op::COMPOSITE_INSERT, mc, &[v, all, j as u32]);
                        }
                        s.store(m, all);
                    }
                }
                s.barrier();
            });
            // Behind the question the compiler adds the sums up here, and does not keep the exponentials until the block's end.
            s.when(open, |s| for (t, xs) in xs.iter().enumerate() {
                let (high, top) = (s.cf(HIGH), s.load(f, tops[t]));
                let by = s.fsub(high, top);
                let by = s.op(op::COMPOSITE_CONSTRUCT, f4, &[by; 4]);
                let mut sum = s.load(f, sums[t]);
                for (n, &x) in xs.iter().enumerate() {
                    let x = s.load(f4, x);
                    let x = s.op(op::F_ADD, f4, &[x, by]);
                    let e = s.glsl(op::GLSL_EXP2, f4, &[x]);
                    let e = s.op(op::F_CONVERT, h4, &[e]);
                    let own = { let tile = times(s, wave, 2 * TILES); let query = s.imul(column, c4); let at = s.iadd(tile, query); s.iadd(at, quarter) };
                    let at = plus(s, own, (t as u32 * STEPS + n as u32) * TILES);
                    let two = s.bitcast(u2, e);
                    put(s, op::WORKGROUP, u2, es, at, two);
                    // The sum is that of the rounded ones, by which the values are multiplied.
                    let e = s.op(op::F_CONVERT, f4, &[e]);
                    for j in 0..4 {
                        let e = part(s, f, e, j);
                        sum = s.fadd(sum, e);
                    }
                }
                s.store(sums[t], sum);
            });
            s.barrier();
        };
        (0..AHEAD).for_each(|step| ask(s, step, begin));
        let block = s.cu(BLOCK as u32);
        s.range(begin, end, block, |s, p0| {
            let next = s.iadd(p0, block);
            let more = s.ult(next, end);
            for step in 0..2 * STEPS {
                if step == STEPS {
                    raise(s, p0);
                }
                if step < STEPS { by_keys(s, step) } else { by_values(s, step - STEPS) }
                match step + AHEAD {
                    behind if behind < 2 * STEPS => s.when(open, |s| ask(s, behind, p0)),
                    behind => s.when(more, |s| ask(s, behind - 2 * STEPS, next)),
                }
            }
        });
        s.barrier();
        let have = sums.map(|sum| s.load(f, sum));
        let whole = together(s, &have, 0.0, &|s, a, b| s.op(op::F_ADD, f2, &[a, b]));
        for (t, &sum) in whole.iter().enumerate() {
            let there = { let row = plus(s, row0, t as u32); s.ult(row, count) };
            s.when(there, |s| {
                let both = held[t].map(|m| s.load(mc, m));
                let two = |s: &mut Spv, j: usize| { let two = both.map(|m| part(s, f, m, j)); s.op(op::COMPOSITE_CONSTRUCT, f2, &two) };
                if !ends {
                    let to = kept_at(s, rows[t]);
                    for (j, &pair) in pairs.iter().enumerate() {
                        let (two, at) = (two(s, j), s.iadd(to, pair));
                        put(s, op::STORAGE_BUFFER, f2, kept, at, two);
                    }
                    s.when(first, |s| {
                        let top = s.load(f, tops[t]);
                        let two = s.op(op::COMPOSITE_CONSTRUCT, f2, &[top, sum]);
                        let at = plus(s, to, HEAD as u32 / 2);
                        put(s, op::STORAGE_BUFFER, f2, kept, at, two);
                    });
                    return;
                }
                let one = s.cf(1.0);
                let one = s.konst(op::CONSTANT_COMPOSITE, f2, &[one; 2]);
                let sum = s.op(op::COMPOSITE_CONSTRUCT, f2, &[sum; 2]);
                let to = times(s, rows[t], heads);
                let to = s.iadd(to, query);
                let to = times(s, to, HEAD as u32 / 2);
                for (j, &pair) in pairs.iter().enumerate() {
                    let (two, at) = (two(s, j), s.iadd(to, pair));
                    // The mean by the exponentials, times sigmoid(gate): over (1 + exp(-gate)).
                    let by = if gated {
                        let g = get(s, op::STORAGE_BUFFER, f2, gate, at);
                        let g = s.op(op::F_NEGATE, f2, &[g]);
                        let g = s.glsl(op::GLSL_EXP, f2, &[g]);
                        let g = s.op(op::F_ADD, f2, &[g, one]);
                        s.op(op::F_MUL, f2, &[g, sum])
                    } else {
                        sum
                    };
                    let two = s.op(op::F_DIV, f2, &[two, by]);
                    put(s, op::STORAGE_BUFFER, f2, out, at, two);
                }
            });
        }
    });
    s.finish()
}

#[cfg(test)]
mod tests {
    use super::super::{fetch, half};
    use super::*;
    use crate::gpu::Gpu;
    use crate::nemo_kernels::Pos;
    use crate::nemo_kernels::testing::{Room, floats, numbers};

    /// In one piece and in two, with a window whose ring goes round and without one, for runs that end inside a group's rows: near the formula.
    #[test]
    fn the_attention_on_the_units() {
        let Some(gpu) = Gpu::of_a_test().filter(crate::mma::rounded::fits) else { return };
        let packed = |v: Vec<f32>| v.chunks_exact(2).map(|v| half(v[0]) as u32 | (half(v[1]) as u32) << 16).collect::<Vec<u32>>();
        for (kv, window, pos, count, pieces) in [(2, None, 1000, 70, vec![0]), (2, None, 0, 5, vec![0]), (2, Some(300), 1979, 34, vec![0]), (1, Some(300), 100, 9, vec![0]), (2, None, 1000, 70, vec![0, 1024])] {
            let (room, heads) = (2048, 16 * kv);
            let sight = Sight { heads, kv, window, own: Own::Before, room, span: if pieces.len() > 1 { 1024 } else { room } };
            let at = Pos { pos, count, ..Default::default() };
            // Keys near some of the queries, so that a row's greatest score grows on the way and lies far above the others.
            let rows = count as usize;
            let q = packed(numbers(1, rows * heads * HEAD, 1.5));
            let mut keys = packed(numbers(2, sight.cache_bytes() / 2, 1.0));
            for (n, p) in (0..room).step_by(37).enumerate() {
                for (h, i) in (0..kv).flat_map(|h| (0..HEAD / 2).map(move |i| (h, i))) {
                    keys[key_word(&sight, h, p, i)] = q[((n % rows * kv + h) * 8 + i / 8) * 128 + n % 16 * 8 + i % 8];
                }
            }
            let (values, gate) = (packed(numbers(3, sight.cache_bytes() / 2, 4.0)), floats(&numbers(4, rows * heads * HEAD, 2.0)));
            let run = |card: bool| {
                let mut kept = vec![0u32; rows * heads * (HEAD + 2)];
                for (i, &first) in pieces.iter().enumerate() {
                    let turn = Turn { goes_on: i > 0, ends: i + 1 == pieces.len(), gated: true };
                    let (mut sight, mut cache, piece) = (sight, [keys.clone(), values.clone()], vec![first, 0, 1 << 16, 0]);
                    if !turn.ends {
                        // As out of RAM: a piece into a room of its own.
                        sight.room = sight.span;
                        let kernel = fetch(kv, room, sight.span);
                        let mut all = Room::new(at, [vec![piece.clone()], cache.to_vec(), vec![vec![0; sight.cache_bytes() / 4]; 2]].concat());
                        let groups = [sight.span as u32 / 16, kv as u32, 1];
                        if card { all.card(&gpu, &kernel, groups) } else { all.twin(&kernel, groups) }
                        cache = [all.0[4].clone(), all.0[5].clone()];
                    }
                    let kernel = attend(&sight, turn);
                    let carries = turn.goes_on || !turn.ends;
                    let mut all = Room::new(at, [piece, q.clone()].into_iter().chain(cache).chain(turn.ends.then(|| gate.clone())).chain(carries.then(|| kept.clone())).chain(turn.ends.then(|| vec![0; rows * heads * HEAD])));
                    if card { all.card(&gpu, &kernel, groups(&sight, rows)) } else { all.twin(&kernel, groups(&sight, rows)) }
                    if turn.ends {
                        return all.f32s(all.0.len() - 1);
                    }
                    kept = all.0.pop().unwrap();
                }
                unreachable!("the last piece ends")
            };
            let (want, got) = (run(false), run(true));
            let size = (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
            let (at, far) = got.iter().zip(&want).map(|(a, b)| (*a as f64 - *b as f64).abs()).enumerate().fold((0, 0.0), |most, one| if one.1 > most.1 || one.1.is_nan() { one } else { most });
            assert!(size > 0.0 && far < 4e-3 * size, "{sight:?} in {pieces:?}: number {at} is {} for {}, {far} off, of numbers of {size}", got[at], want[at]);
        }
    }
}
