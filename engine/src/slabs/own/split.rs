//! The walk on a card that splits a matrix's numbers among its threads (`lay::Lay::Split`, RDNA4's). Nothing is held twice there: thread l of a subgroup of 64 has four of
//! the 16 numbers of its row l % 16 of a left factor, four of its column l % 16 of a right one, and the sums of four positions.
//!
//! So four threads share a row of the matrix, and each makes a quarter of its weights: 32 of a half-block's 128, which lie one behind another. In a step it
//! gives the units four of them, and the inputs of its position that go with these. Which of the 16 numbers they are called does not matter, for both factors call
//! them the same. Eight steps are a half-block. No weight is made twice, and no input is read twice.
//!
//! **A quarter's bits** are words of their own where 32 codes fill whole ones. Elsewhere, and where small fields follow one another, a thread reads the words that hold
//! its own and moves them to the right by what stands in front of them. They then lie where the first quarter's would, and `Maker` finds them there.

use super::*;

/// Bits of a half-block's own words (`half`) or of its block's that every quarter has some of: the first quarter's `bits` lie from bit `at` on, those of quarter g of a block's first
/// or second half from `from[half][g]` on.
struct Window {
    half: bool,
    at: usize,
    bits: usize,
    from: [[usize; 4]; 2],
}

impl Window {
    /// Bits of a half-block's own words, `step` from a quarter's first one to the next quarter's.
    fn own(at: usize, bits: usize, step: usize) -> Window {
        Window { half: true, at, bits, from: [std::array::from_fn(|g| at + g * step); 2] }
    }

    /// The word of each that its bits begin in, `i` words further on, but none that has nothing of them.
    fn word(&self, i: usize) -> [[usize; 4]; 2] {
        self.from.map(|from| from.map(|from| (from / 32 + i).min((from + self.bits - 1) / 32)))
    }

    /// What stands in front of them in that word.
    fn shift(&self) -> [[usize; 4]; 2] {
        self.from.map(|from| from.map(|from| from % 32))
    }

    /// The words that any quarter has to read for them.
    fn words(&self) -> usize {
        self.shift().iter().flatten().map(|shift| (shift + self.bits).div_ceil(32)).max().unwrap()
    }

    /// Whether they are whole vec4s, of a half-block with so many of these.
    fn is_vecs(&self, vecs: usize) -> bool {
        self.half && self.bits % 128 == 0 && self.from[0].iter().all(|from| from % 128 == 0 && from + self.bits <= 128 * vecs)
    }
}

/// What a quarter has of a half-block in this layout.
fn windows(form: &Form) -> Vec<Window> {
    let mut all = vec![];
    match form.quads {
        Quads::Signed => all.push(Window::own(0, 96, 96)),
        Quads::Coded { width, per, signs } => {
            let codes = 32 / per * width;
            all.extend([Window::own(0, codes, codes), Window::own(32 * signs, 32, 32)]);
        }
        Quads::Moved { width, per, shift, each } => {
            let (codes, shifts) = (32 / per * width, 32 / each);
            all.extend([Window::own(0, codes, codes), Window::own(shift, shifts, shifts)]);
        }
        Quads::Pairs => all.push(Window::own(0, 128, 128)),
        Quads::Planes { bits, .. } => {
            let mut at = 0;
            for b in bits {
                all.push(Window::own(at, 32 * b, 32 * b));
                at += HALF * b;
            }
        }
        Quads::Bf16 => unreachable!("floats"),
    }
    if let Some((scale, width, stride)) = form.scale {
        let step = 32 / form.group * stride;
        for at in [Some(scale), form.low].into_iter().flatten() {
            all.push(match at {
                Half(bit) => Window::own(bit, step - stride + width, step),
                Own(bit, far) => Window { half: false, at: bit, bits: step - stride + width, from: [bit, bit + far].map(|bit| std::array::from_fn(|g| bit + g * step)) },
                other => unreachable!("scales in {other:?}"),
            });
        }
    }
    // The half float, one for the half-block or for some quarters; of a block's the first ones read as they are (`Maker::shared`).
    for at in [Some(form.d.0), form.dmin] {
        if let Some(Half(bit)) = at {
            all.push(Window { half: true, at: bit, bits: 16, from: [std::array::from_fn(|g| bit + 32 * g / form.d.1 * 16); 2] });
        }
    }
    all
}

/// A load: word `at[half][quarter]` of the half-block or of its block, or so the vec4.
struct Load {
    half: bool,
    vec: bool,
    at: [[usize; 4]; 2],
    /// Where it stands behind the half-block's or the block's first word or vec4, for either half.
    place: [u32; 2],
    var: u32,
}

/// The kernel's words (`super::product`).
pub(super) fn walk(mut s: Spv, weights: Weights, on: &Ground) -> Vec<u32> {
    let Ground { form, by, cols, u, f, h, h2, u2, u4, ma, mb, mc, zero, zc, w, single, x, lane, gy, part, row, slab, place, grid, .. } = *on;
    let Cutting { tiles, parts, .. } = by;
    let team = by.rows();
    assert!(parts * team * 16 <= ROOM, "{by}: no room for the parts' sums");
    let (half_words, block_words) = (form.half() as u32, form.block() as u32);
    let [c1, c2, c4, c16] = [1, 2, 4, 16].map(|v| s.cu(v));
    let open = on.open(&mut s);
    let (g, column) = (s.udiv(lane, c16), s.umod(lane, c16));
    let (odd, upper) = { let (a, b) = (s.umod(g, c2), s.udiv(g, c2)); (s.ieq(a, c1), s.ieq(b, c1)) };
    // What the thread's quarter has of four.
    let pick = |s: &mut Spv, v: [u32; 4]| -> u32 {
        if v.iter().all(|one| *one == v[0]) {
            return v[0];
        }
        let (low, high) = (s.select(u, odd, v[1], v[0]), s.select(u, odd, v[3], v[2]));
        s.select(u, upper, high, low)
    };
    // Every word that the quarters' bits lie in, once.
    let place4 = s.imul(place, c4);
    let mut loads: Vec<Load> = vec![];
    let mut load = |s: &mut Spv, half: bool, vec: bool, at: [[usize; 4]; 2]| -> u32 {
        if let Some(there) = loads.iter().find(|l| (l.half, l.vec, l.at) == (half, vec, at)) {
            return there.var;
        }
        let behind = |s: &mut Spv, n: usize| {
            let (o, own) = match (half, vec) {
                (_, true) => (ROWS * n, place),
                (true, _) if n < 4 * form.vecs => (4 * ROWS * (n / 4) + n % 4, place4),
                (true, _) => (ROWS * n, place),
                (false, _) => (ROWS * (2 * form.half() + n), place),
            };
            let o = s.cu(o as u32);
            s.iadd(own, o)
        };
        let of = |s: &mut Spv, at: [usize; 4]| { let all = at.map(|n| behind(s, n)); if at.iter().all(|n| *n == at[0]) { all[0] } else { pick(s, all) } };
        let first = of(s, at[0]);
        let place = [first, if at[1] == at[0] { first } else { of(s, at[1]) }];
        let var = s.local(if vec { u4 } else { u });
        loads.push(Load { half, vec, at, place, var });
        var
    };
    // The quarters' bits: in the words as they are read, or moved (`Moved`) to begin at bit 0.
    struct Moved {
        raw: Vec<u32>,
        shift: [u32; 2],
        to: Vec<u32>,
    }
    let (mut quarter, mut moved) = (vec![], vec![]);
    for window in windows(&form) {
        let Window { half, at, bits, .. } = window;
        if window.is_vecs(form.vecs) {
            let vecs: Vec<u32> = (0..bits / 128).map(|i| load(&mut s, true, true, window.from.map(|from| from.map(|from| from / 128 + i)))).collect();
            quarter.push(Bits { half, at, bits, off: 0, words: vecs.into_iter().flat_map(|v| (0..4).map(move |part| (v, Some(part)))).collect() });
            continue;
        }
        let raw: Vec<u32> = (0..window.words()).map(|i| load(&mut s, half, false, window.word(i))).collect();
        let shift = window.shift();
        if shift.iter().flatten().all(|n| *n == shift[0][0]) {
            quarter.push(Bits { half, at, bits, off: shift[0][0], words: raw.iter().map(|&v| (v, None)).collect() });
            continue;
        }
        let shift = shift.map(|of| { let of = of.map(|n| s.cu(n as u32)); pick(&mut s, of) });
        let to: Vec<u32> = (0..bits.div_ceil(32)).map(|_| s.local(u)).collect();
        quarter.push(Bits { half, at, bits, off: 0, words: to.iter().map(|&v| (v, None)).collect() });
        moved.push(Moved { raw, shift, to });
    }
    // Of the block's words those that are the same for all quarters.
    let shared: Vec<u32> = (0..form.shared).map(|_| s.local(u)).collect();
    let mut of_all: Vec<usize> = [Some(form.d.0), form.dmin].into_iter().flatten().flat_map(|at| match at { Shared(bit) => vec![bit / 32], Split(a, b) => vec![a / 32, b / 32], _ => vec![] }).collect();
    of_all.sort();
    of_all.dedup();
    let maker = Maker { form, own: vec![], shared: shared.clone(), upper: 0, quarter, grid, f, h, h2, u, u2, u4 };
    on.fill(&mut s, &maker);
    let (begins, ends) = on.own_part(&mut s);
    // Where the inputs of the thread's position of each tile begin, its quarter's of the first half-block.
    let xs: Vec<u32> = (0..tiles)
        .map(|q| {
            let n = s.cu(tiles);
            let tile = s.imul(gy, n);
            let q = s.cu(q);
            let tile = s.iadd(tile, q);
            let size = s.cu(cols / 8 * 16);
            let at = s.imul(tile, size);
            let own = { let c64 = s.cu(64); let own = s.imul(g, c64); s.iadd(own, column) };
            s.iadd(at, own)
        })
        .collect();
    // Of each tile: the thread's 32 inputs, eight a vec4, the sums of a half-block, and those of all before it.
    let taken: Vec<[u32; 4]> = (0..tiles).map(|_| [0; 4].map(|_| s.local(u4))).collect();
    let made: Vec<u32> = (0..tiles).map(|_| { let v = s.local(mc); s.store(v, zc); v }).collect();
    let all: Vec<[u32; 4]> = (0..tiles).map(|_| [0; 4].map(|_| { let v = s.local(f); s.store(v, zero); v })).collect();
    // What half-block `b` takes, asked for.
    let ask = |s: &mut Spv, b: u32| {
        let (block, half) = (s.udiv(b, c2), s.umod(b, c2));
        let second = s.ieq(half, c1);
        let size = s.cu(16 * block_words);
        let block = s.imul(block, size);
        let block = s.iadd(slab, block);
        let size = s.cu(16 * half_words);
        let half = s.imul(half, size);
        let near = s.iadd(block, half);
        let (block4, near4) = (s.imul(block, c4), s.imul(near, c4));
        for l in &loads {
            let place = if l.place[0] == l.place[1] { l.place[0] } else { s.select(u, second, l.place[1], l.place[0]) };
            let from = match (l.half, l.vec) { (_, true) => near, (true, _) => near4, (false, _) => block4 };
            let at = s.iadd(from, place);
            let (ty, of) = if l.vec { (u4, w) } else { (u, single) };
            let p = s.at(op::STORAGE_BUFFER, ty, of, at);
            let v = s.load(ty, p);
            s.store(l.var, v);
        }
        for &k in &of_all {
            let o = s.cu(ROWS as u32 * (2 * half_words + k as u32));
            let at = s.iadd(block4, place);
            let at = s.iadd(at, o);
            let p = s.at(op::STORAGE_BUFFER, u, single, at);
            let v = s.load(u, p);
            s.store(shared[k], v);
        }
        let size = s.cu(256);
        let of = s.imul(b, size);
        for (&at, vars) in xs.iter().zip(&taken) {
            let at = s.iadd(at, of);
            for (e, &var) in vars.iter().enumerate() {
                let o = s.cu(16 * e as u32);
                let at = s.iadd(at, o);
                let p = s.at(op::STORAGE_BUFFER, u4, x, at);
                let v = s.load(u4, p);
                s.store(var, v);
            }
        }
    };
    let scale = [0; 3].map(|_| s.local(h2));
    ask(&mut s, begins);
    s.range(begins, ends, c1, |s, b| {
        let behind = s.iadd(b, c1);
        let more = s.ult(behind, ends);
        for Moved { raw, shift, to } in &moved {
            let shift = if shift[0] == shift[1] { shift[0] } else { let half = s.umod(b, c2); let second = s.ieq(half, c1); s.select(u, second, shift[1], shift[0]) };
            let raw: Vec<u32> = raw.iter().map(|&var| s.load(u, var)).collect();
            for (i, &to) in to.iter().enumerate() {
                let mut v = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[raw[i], shift]);
                if let Some(&next) = raw.get(i + 1) {
                    // By 32 less the shift in two steps, for that may be 32.
                    let (c31, next) = (s.cu(31), s.op(op::SHIFT_LEFT_LOGICAL, u, &[next, c1]));
                    let left = s.op(op::I_SUB, u, &[c31, shift]);
                    let next = s.op(op::SHIFT_LEFT_LOGICAL, u, &[next, left]);
                    v = s.op(op::BITWISE_OR, u, &[v, next]);
                }
                s.store(to, v);
            }
        }
        let d = if whole_numbers(&form) { maker.d(s) } else { s.cf(1.0 / 256.0) };
        for step in 0..8usize {
            s.when(open, |s| {
                if 4 * step % form.group == 0 {
                    let new = maker.scale(s, weights, 4 * step / form.group);
                    for (&var, v) in scale.iter().zip([Some(new.a), Some(new.from_flipped), new.less]) {
                        if let Some(v) = v {
                            s.store(var, v);
                        }
                    }
                }
                let [a, from_flipped, less] = scale.map(|var| s.load(h2, var));
                let now = Scale { a, from_flipped, less: form.dmin.map(|_| less) };
                let halves = |s: &mut Spv, two: [u32; 2]| -> Vec<u32> { two.iter().flat_map(|&two| [0, 1].map(|c| s.op(op::COMPOSITE_EXTRACT, h, &[two, c]))).collect() };
                let own = maker.quad(s, step, &now);
                let own = halves(s, own);
                let right = lay::four(s, mb, &own);
                for (vars, &sum) in taken.iter().zip(&made) {
                    let v = s.load(u4, vars[step / 2]);
                    let two = [0, 1].map(|e| { let word = s.op(op::COMPOSITE_EXTRACT, u, &[v, (step % 2 * 2 + e) as u32]); s.bitcast(h2, word) });
                    let own = halves(s, two);
                    let left = lay::four(s, ma, &own);
                    let before = s.load(mc, sum);
                    let v = s.mma(mc, left, right, before, 0);
                    s.store(sum, v);
                }
            });
        }
        s.when(more, |s| ask(s, behind));
        for (&sum, all) in made.iter().zip(&all) {
            let v = s.load(mc, sum);
            for (j, &t) in all.iter().enumerate() {
                let v = s.op(op::COMPOSITE_EXTRACT, f, &[v, j as u32]);
                let before = s.load(f, t);
                let v = s.fma(v, d, before);
                s.store(t, v);
            }
            s.store(sum, zc);
        }
    });
    // The parts' sums through workgroup memory, whose table is done with.
    s.barrier();
    for (q, all) in all.iter().enumerate() {
        for (j, &t) in all.iter().enumerate() {
            let position = lay::row_in(&mut s, SPLIT_LANES, g, j as u32);
            let at = { let at = s.imul(part, c16); s.iadd(at, position) };
            let at = { let n = s.cu(team); let at = s.imul(at, n); s.iadd(at, row) };
            let v = s.load(f, t);
            let v = s.bitcast(u, v);
            let p = on.cell(&mut s, at);
            s.store(p, v);
        }
        on.add_up(&mut s, q as u32, 0, 16);
    }
    s.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::slabs::tests::ALL;

    /// In every packing the four quarters have each bit of the codes and the signs once, and what they read lies in the half-block's words or its block's.
    #[test]
    fn the_quarters_have_every_bit_once() {
        for w in ALL.into_iter().filter(|w| units::takes(*w)) {
            let form = Form::of(w);
            for window in windows(&form) {
                let Window { half, at, bits, from } = &window;
                let all = 32 * if *half { form.half() } else { form.shared };
                assert!(from[0][0] == *at && from.iter().flatten().all(|from| from + bits <= all), "{w}: {from:?}, {bits} of {all}");
                let step = from[0][1] - from[0][0];
                assert!(step == 0 || from.iter().all(|from| from.windows(2).all(|two| two[1] - two[0] == step)) || w == Weights::Kq(Kq::Q20), "{w}: {from:?}");
                // Fields side by side: codes, signs and planes. Scales and least weights take turns with one another, and some quarters share a half float.
                assert!(step == 0 || step >= *bits || w == Weights::Kq(Kq::Q20), "{w}: {from:?} of {bits}");
                assert!(window.word(window.words() - 1).iter().zip(from).all(|(word, from)| word.iter().zip(from).all(|(word, from)| 32 * word + 32 >= from + bits)), "{w}: the last word");
            }
            let codes: usize = windows(&form).iter().filter(|w| w.half && w.bits >= 32).map(|w| 4 * (w.from[0][1] - w.from[0][0])).sum();
            let weights = match form.quads {
                Quads::Signed => 12 * 32,
                Quads::Coded { width, per, .. } => HALF / per * width + HALF,
                Quads::Moved { width, per, .. } => HALF / per * width,
                Quads::Pairs => 4 * HALF,
                Quads::Planes { bits, .. } => HALF * bits.iter().sum::<usize>(),
                Quads::Bf16 => unreachable!(),
            };
            assert_eq!(codes, weights, "{w}");
        }
    }
}
