//! The products of a long prompt that is read faster and not exactly (KEYHOLE_READ16=1), on AMD's matrix units: a card that has them reads one so, in
//! place of `coarse`'s bytes. Weights and inputs become the 16-bit floats nearest to them, which the units multiply 16 x 16 x 16 at a time, adding up
//! in f32.
//!
//! **A group** has the 64 rows of a slab, and each of its subgroups 64 positions of its own. In a step 64 threads make 32 weights of each row into 16-bit floats in
//! workgroup memory, a thread a row as the layout has it, then every subgroup multiplies them by its positions. So a weight is made once for all of a group's
//! positions, and a run of hundreds of them reads a matrix's bytes from the card's memory once.
//!
//! **Subgroups of 32 threads** where the card takes matrices from them (`lay::threads`): a thread has a factor's 16 numbers in its registers, whether 32 threads
//! or 64 make the product, and to bring them there takes the registers' time from the units.
//!
//! What is left is a row's whole sum (`Sums::WHOLE`), added in the units' order: other bits than the exact products have, and the same ones for a
//! position wherever it lies in a run.
//!
//! The kernels are SPIR-V that the engine writes itself (`crate::mma`), for no shading language that it uses knows the units.

use super::*;
use crate::mma::rounded::{NEAREST, half_bits as whole_half};
use crate::nemo_kernels::products::{tiled_row, tiled_word, to_sixteen};
use crate::glimmer_kernels::attention::half as nearest_half;
use crate::mma::{Spv, lay, op};

/// What a product's text begins with: the kernel's words are made from it (`from_marker`).
pub const MARKER: &str = "mma slabs ";

/// How a product is cut: a group has `waves` subgroups, each with so many `positions`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Cutting {
    pub positions: u32,
    pub waves: u32,
}

/// "64x4".
impl std::str::FromStr for Cutting {
    type Err = String;
    fn from_str(text: &str) -> Result<Cutting, String> {
        let n: Vec<u32> = text.split('x').filter_map(|n| n.parse().ok()).collect();
        match n[..] {
            [positions, waves] if positions > 0 && positions % 16 == 0 && [1, 2, 4].contains(&waves) => Ok(Cutting { positions, waves }),
            _ => Err(format!("{text}: POSITIONSxSUBGROUPS, as 64x4")),
        }
    }
}

impl std::fmt::Display for Cutting {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}x{}", self.positions, self.waves)
    }
}

impl Cutting {
    /// The workgroups for a run of so many positions.
    pub fn groups(&self, rows: usize, count: usize) -> [u32; 3] {
        [count.div_ceil((self.positions * self.waves) as usize) as u32, (rows / ROWS) as u32, 1]
    }
}

/// Whether there is a product for it here: every packing of whole numbers.
pub fn takes(weights: Weights) -> bool {
    has(weights) && whole_inputs(weights)
}

/// How the product of such a matrix is cut: the fastest on an RX 7900 GRE for runs of 320 positions. There every cut of the large matrices comes to the card's power
/// limit; what is left is how well its units are filled, and by a small matrix best with small groups.
pub fn cutting(_: Weights, rows: usize, _: usize) -> Cutting {
    match lay::threads() {
        32 => Cutting { positions: 32, waves: if rows > 4096 { 4 } else { 2 } },
        _ => Cutting { positions: 64, waves: 2 },
    }
}

/// The words of a kernel, given what stands behind MARKER in its text.
pub fn from_marker(rest: &str) -> Option<Vec<u32>> {
    let v: Vec<&str> = rest.split(' ').collect();
    let n = |i: usize| v.get(i).and_then(|t| t.parse::<u32>().ok());
    Some(product(named(v[0])?, n(1)?, n(2)?, v.get(3)?.parse().ok()?, v.get(4) == Some(&"halves")))
}

/// silu(gate) up of two products, [position][hidden], in 16 bits where these left them so (`kernel`), as the next one takes its inputs (`products::halve`).
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `count` positions | uniform |
/// | 1, 2 | gate, up | read |
/// | 3 | the inputs | write |
///
/// Dispatch `products::tiled_groups`.
pub fn swiglu(hidden: usize, of_halves: bool) -> Kernel {
    use Access::*;
    // Four numbers of the eight, as [0, 1] and [2, 3].
    let (of, pair) = if of_halves { ("vec4<u32>", "unpack2x16float") } else { ("mat2x4<f32>", "vec2<f32>") };
    let four = |k: usize| if of_halves { format!("act(g.{0}, u.{0})", ["x", "y", "z", "w"][k]) } else { format!("act(g[{}].{1}, u[{0}].{1})", k / 2, ["xy", "zw"][k % 2]) };
    let given = if of_halves { "u32" } else { "vec2<f32>" };
    let text = format!(
        "{POS}{}{NEAREST}
@group(0) @binding(1) var<storage, read> gate: array<{of}>;
@group(0) @binding(2) var<storage, read> up: array<{of}>;
@group(0) @binding(3) var<storage, read_write> halves: array<vec4<u32>>;

fn act(g: {given}, u: {given}) -> vec2<f32> {{
    let v = {pair}(g);
    return vec2<f32>(silu_(v.x), silu_(v.y)) * {pair}(u);
}}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let position = group.y * 16u + lane / 16u;
    if (position >= pp.count) {{
        return;
    }}
    let eight = group.x * 16u + lane % 16u;
    let g = gate[position * {eights}u + eight];
    let u = up[position * {eights}u + eight];
    let a = {};
    let b = {};
    let c = {};
    let d = {};
    halves[(group.y * {eights}u + eight) * 16u + lane / 16u] = vec4<u32>(nearest(vec2<f32>(a.x, b.x)), nearest(vec2<f32>(a.y, b.y)), nearest(vec2<f32>(c.x, d.x)), nearest(vec2<f32>(c.y, d.y)));
}}
",
        crate::functions::wgsl(),
        four(0),
        four(1),
        four(2),
        four(3),
        eights = hidden / 8,
    );
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        let of = |i: usize, at: usize| if of_halves { whole((b.u32s(i)[at / 2] >> (16 * (at % 2))) as u16) } else { b.f32s(i)[at] };
        for t in 0..b.pos().count as usize {
            for c in (0..hidden).step_by(4) {
                let four = [0, 1, 2, 3].map(|k| { let at = t * hidden + c + k; to_sixteen(crate::functions::silu(of(1, at)) * of(2, at)) as u32 });
                let at = tiled_word(hidden, t, c / 2);
                // Safety: this call alone writes.
                let to = unsafe { b.u32s_mut(3, at..at + 2) };
                (0..2).for_each(|e| to[e] = four[e] | four[2 + e] << 16);
            }
        }
    });
    Kernel { name: format!("swiglu {hidden} in 16 bits{}", if of_halves { ", of such" } else { "" }), text, constants: vec![], access: vec![Uniform, Read, Read, Write], twin }
}

/// y = W x for a run of any length.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `count` positions | uniform |
/// | 1 | the matrix (`lay`) | read |
/// | 2 | the inputs (`products::halve`, not for tables) | read |
/// | 3 | y, [position][rows]; with `halves` as 16-bit floats, two a word | write |
/// | 4 | the packing's `table` | read |
///
/// Dispatch `Cutting::groups`.
pub fn kernel(weights: Weights, rows: usize, cols: usize, cut: Cutting, halves: bool) -> Kernel {
    use Access::*;
    assert!(takes(weights), "{weights} has no product on the units");
    Kernel {
        name: format!("slabs {weights} {rows}x{cols} on the units by {cut}{}", if halves { " to 16 bits" } else { "" }),
        text: format!("{MARKER}{weights} {rows} {cols} {cut}{}", if halves { " halves" } else { "" }),
        constants: vec![],
        access: vec![Uniform, Read, Read, Write, Read],
        twin: Arc::new(move |b, _| {
            // The inputs as they were rounded, the weights as they are: near what the card makes, not its bits.
            let count = b.pos().count as usize;
            let x: Vec<Vec<f32>> = (0..count).map(|t| tiled_row(b.u32s(2), cols, t, false)).collect();
            // Two rows at a time, which share a word where the sums are halves.
            crate::cpu::run(rows / 2, &|pair| {
                fast(|| {
                    let mut own = vec![0f32; 2 * cols];
                    own.chunks_exact_mut(cols).enumerate().for_each(|(e, own)| row(weights, cols, b.u32s(1), 2 * pair + e, own));
                    for (t, x) in x.iter().enumerate() {
                        let sums = [0, 1].map(|e| own[e * cols..].iter().zip(x).fold(0.0, |sum, (w, x)| w.mul_add(*x, sum)));
                        // Safety: numbers of these rows alone.
                        unsafe {
                            if halves {
                                let at = (t * rows + 2 * pair) / 2;
                                b.u32s_mut(3, at..at + 1)[0] = nearest_half(sums[0]) as u32 | (nearest_half(sums[1]) as u32) << 16;
                            } else {
                                let at = t * rows + 2 * pair;
                                b.f32s_mut(3, at..at + 2).copy_from_slice(&sums);
                            }
                        }
                    }
                })
            });
        }),
    }
}

/// A group's factor is d (scale + the first) times the second, and its scale a signed byte where the third says so: `factor` in three numbers.
pub(super) fn scaling(weights: Weights) -> (f32, f32, bool) {
    match weights {
        Weights::Kq(Kq::Iq3xxs) => (0.5, 0.5, false),
        Weights::Kq(Kq::Iq2s | Kq::Iq2xs | Kq::Iq2xxs | Kq::Iq1s | Kq::Iq1m) => (0.5, 0.25, false),
        Weights::Kq(Kq::Iq3s) => (0.5, 2.0, false),
        Weights::Kq(Kq::Iq4xs) => (-32.0, 1.0, false),
        Weights::Kq(Kq::Q3k) => (-32.0, 0.03125, false),
        Weights::Kq(Kq::Q6k) => (0.0, 0.25, true),
        Weights::Kq(Kq::Q20) | Weights::Old(_) | Weights::Q8 => (0.0, Form::of(weights).bare(), false), // they have no scale: d alone
        _ => (0.0, 1.0, false),
    }
}

/// What a thread loads of a block of its row: vec4 k or single word k of a half, or a word that the block has once.
#[derive(Clone, Copy, PartialEq)]
enum Cell {
    Vec(u32, u32),
    Word(u32, u32),
    Shared(u32),
}

impl Cell {
    /// The half with which it is asked for.
    fn half(self) -> u32 {
        match self {
            Cell::Vec(half, _) | Cell::Word(half, _) => half,
            Cell::Shared(_) => 0,
        }
    }
}

/// The kernel's words.
pub fn product(weights: Weights, rows: u32, cols: u32, cut: Cutting, halves: bool) -> Vec<u32> {
    const TR: u32 = ROWS as u32 / 16;
    /// Units of 32 weights of a block, and vec4 of workgroup memory for one of a slab: [2 lines of 16 weights][row][2].
    const UNITS: u32 = 8;
    const UNIT: u32 = 2 * ROWS as u32 * 2;
    let form = Form::of(weights);
    let Cutting { positions, waves } = cut;
    let lanes = lay::threads();
    // The subgroups that make a unit's rows together, and the units that a group makes at once; the sums of a matrix that a thread has.
    let crew = ROWS as u32 / lanes;
    let (share, sums) = (waves / crew, 256 / lanes);
    let (tp, blocks, threads) = (positions / 16, cols / 256, lanes * waves);
    assert!(takes(weights) && rows % ROWS as u32 == 0 && cols % 256 == 0 && share > 0, "{weights} {rows} x {cols} by {cut}");
    let (half_words, block_words) = (form.half() as u32, form.block() as u32);
    let mut s = Spv::new([threads, 1, 1], &[op::FLOAT16, op::GROUP_NON_UNIFORM, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, i, f, h) = (s.u32t(), s.i32t(), s.f32t(), s.f16t());
    let h2 = s.ty(op::TYPE_VECTOR, &[h, 2]);
    let [u2, u3, u4] = [2, 3, 4].map(|n| s.ty(op::TYPE_VECTOR, &[u, n]));
    let pp = s.uniform4(0);
    let (w, single) = (s.storage(1, u4, 16), s.storage(1, u, 4)); // the matrix by vec4 and by words
    let x = s.storage(2, u4, 16);
    let f4 = s.ty(op::TYPE_VECTOR, &[f, 4]);
    let y = s.storage(3, if halves { u4 } else { f4 }, 16);
    let asked = s.storage(4, u, 4);
    for read in [w, single, x, asked] {
        s.decorate(read, &[op::NON_WRITABLE]);
    }
    let group = s.builtin(u3, op::WORKGROUP_ID);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let wave = s.builtin(u, op::SUBGROUP_ID);
    let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
    let aq = s.shared(u4, share * UNIT);
    // The packing's table: each entry of four weights as 16-bit floats, its even and its odd ones; a long one as the bytes that it has, which take half the
    // memory: a compute unit has 64 KB for all of its groups.
    let (count, each) = entries(weights);
    let entries = (count * each) as u32;
    let bytes = entries > 512;
    let grid = if entries > 0 { s.shared(if bytes { u } else { u2 }, entries) } else { 0 };
    let (ma, mb, mc) = (s.mat(h, op::USE_A), s.mat(h, op::USE_B), s.mat(f, op::USE_ACC));
    let zero = s.cf(0.0);
    let zc = s.fill(mc, zero);
    let [c0, c1, c2, c4, c16] = [0, 1, 2, 4, 16].map(|v| s.cu(v));
    let [gx, slab] = [0, 1].map(|n| s.op(op::COMPOSITE_EXTRACT, u, &[group, n]));
    let count = s.field(pp, 1);
    let first = { let p = s.cu(positions * waves); s.imul(gx, p) };
    let live = s.ult(first, count);
    let first = { let p = s.cu(positions); let p = s.imul(wave, p); s.iadd(first, p) }; // the subgroup's
    let held: Vec<Vec<u32>> = (0..TR).map(|_| (0..tp).map(|_| s.local(mc)).collect()).collect();
    let cells: Vec<Cell> = (0..2)
        .flat_map(|half| (0..form.vecs as u32).map(move |k| Cell::Vec(half, k)).chain((0..form.words as u32).map(move |k| Cell::Word(half, k))))
        .chain((0..form.shared as u32).map(Cell::Shared))
        .collect();
    let now: Vec<u32> = cells.iter().map(|c| s.local(if matches!(c, Cell::Vec(..)) { u4 } else { u })).collect();
    // The inputs of a line of 16 weights, [tile of positions][vec4], and where the thread's position of each tile begins in x.
    let bs: Vec<[u32; 2]> = (0..tp).map(|_| [0; 2].map(|_| s.local(u4))).collect();
    let xs: Vec<u32> = (0..tp).map(|_| s.local(u)).collect();
    let lines = [0; TR as usize].map(|_| s.local(ma)); // a line's weights, [tile of rows]
    s.when(live, |s| {
        let (g, column) = (s.udiv(lane, c16), s.umod(lane, c16));
        // The thread's row of the slab, and the unit of a step that it makes.
        let (row, unit_of) = { let n = s.cu(crew); let (first, unit) = (s.umod(wave, n), s.udiv(wave, n)); let lanes = s.cu(lanes); let first = s.imul(first, lanes); (s.iadd(first, lane), unit) };
        // True, which the compiler cannot know: what stands behind such a question it leaves where it is.
        let open = { let c24 = s.cu(24); let high = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[count, c24]); s.ieq(high, c0) };
        // A barrier of a subgroup alone, whose threads run together: it waits for what they wrote.
        let alone = |s: &mut Spv| {
            let (sub, sem) = (s.cu(3), s.cu(0x108));
            s.act(op::CONTROL_BARRIER, &[sub, sub, sem]);
        };
        let meet = |s: &mut Spv| if waves > 1 { s.barrier() } else { alone(s) };
        let and = |s: &mut Spv, a: u32, mask: u32| { let mask = s.cu(mask); s.op(op::BITWISE_AND, u, &[a, mask]) };
        let left = |s: &mut Spv, a: u32, by: u32| { let by = s.cu(by); s.op(op::SHIFT_LEFT_LOGICAL, u, &[a, by]) };
        let right = |s: &mut Spv, a: u32, by: u32| { let by = s.cu(by); s.op(op::SHIFT_RIGHT_LOGICAL, u, &[a, by]) };
        let or = |s: &mut Spv, a: u32, b: u32| s.op(op::BITWISE_OR, u, &[a, b]);
        let xor = |s: &mut Spv, a: u32, b: u32| s.op(op::BITWISE_XOR, u, &[a, b]);
        // Four numbers of 0 to 255, a byte each, less `less`: the even and the odd ones as pairs of 16-bit floats.
        let floats = |s: &mut Spv, bytes: u32, less: i32| -> [u32; 2] {
            [0, 8].map(|by| {
                let two = if by > 0 { right(s, bytes, by) } else { bytes };
                let two = and(s, two, 0x00ff_00ff);
                let big = s.cu(0x6400_6400); // 1,024 and the number, whose steps there are 1
                let two = or(s, two, big);
                let two = s.bitcast(h2, two);
                let back = s.konst(op::CONSTANT, h, &[whole_half(-1024.0 - less as f32)]);
                let back = s.konst(op::CONSTANT_COMPOSITE, h2, &[back, back]);
                s.op(op::F_ADD, h2, &[two, back])
            })
        };
        const FLIP: u32 = 0x8080_8080;
        let (flip, less) = match form.quads {
            Quads::Pairs => (FLIP, 128),
            Quads::Moved { .. } => (0, MOVED),
            _ => (0, 0),
        };
        if entries > 0 {
            for turn in 0..entries.div_ceil(threads) {
                let from = s.cu(turn * threads);
                let at = s.iadd(tid, from);
                let p = s.at(op::STORAGE_BUFFER, u, asked, at);
                let four = s.load(u, p);
                let flip = s.cu(flip);
                let four = xor(s, four, flip);
                if bytes {
                    let p = s.at(op::WORKGROUP, u, grid, at);
                    s.store(p, four);
                    continue;
                }
                let two = floats(s, four, less).map(|v| s.bitcast(u, v));
                let two = s.op(op::COMPOSITE_CONSTRUCT, u2, &two);
                let p = s.at(op::WORKGROUP, u2, grid, at);
                s.store(p, two);
            }
            s.barrier();
        }
        for &v in held.iter().flatten() {
            s.store(v, zc);
        }
        let first4 = { let size = s.cu(blocks * 16 * block_words); s.imul(slab, size) }; // the slab's first vec4
        // Whether the subgroup has a position of the run: one behind the last only makes its share of the weights.
        let busy = s.ult(first, count);
        for (q, &to) in xs.iter().enumerate() {
            let tile = s.udiv(first, c16);
            let o = s.cu(q as u32);
            let tile = s.iadd(tile, o);
            let size = s.cu(cols / 8 * 16);
            let at = s.imul(tile, size);
            let at = s.iadd(at, column);
            s.store(to, at);
        }
        // What the thread's row has of a half of block `b`, asked for.
        let ask = |s: &mut Spv, b: u32, half: u32| {
            let size = s.cu(16 * block_words);
            let at = s.imul(b, size);
            let at = s.iadd(first4, at);
            let word = { let of = s.imul(at, c4); s.iadd(of, row) };
            let at = s.iadd(at, row);
            for (n, &c) in cells.iter().enumerate().filter(|(_, c)| c.half() == half) {
                let v = match c {
                    Cell::Vec(half, k) => {
                        let o = s.cu(16 * half * half_words + ROWS as u32 * k);
                        let at = s.iadd(at, o);
                        let p = s.at(op::STORAGE_BUFFER, u4, w, at);
                        s.load(u4, p)
                    }
                    Cell::Word(..) | Cell::Shared(_) => {
                        let place = if let Cell::Word(half, k) = c { half * half_words + 4 * form.vecs as u32 + k } else if let Cell::Shared(k) = c { 2 * half_words + k } else { unreachable!() };
                        let o = s.cu(ROWS as u32 * place);
                        let at = s.iadd(word, o);
                        let p = s.at(op::STORAGE_BUFFER, u, single, at);
                        s.load(u, p)
                    }
                };
                s.store(now[n], v);
            }
        };
        // The inputs of a line (a value: its number in the row) for the thread's position of tile `q`.
        let fetch = |s: &mut Spv, line: u32, q: usize| {
            let at = s.load(u, xs[q]);
            let c32 = s.cu(32);
            let of = s.imul(line, c32);
            let at = s.iadd(at, of);
            for (e, &var) in bs[q].iter().enumerate() {
                let o = s.cu(16 * e as u32);
                let at = s.iadd(at, o);
                let p = s.at(op::STORAGE_BUFFER, u4, x, at);
                let v = s.load(u4, p);
                s.store(var, v);
            }
        };
        // Word `n` of a half's own, or of the block's.
        let word = |s: &mut Spv, half: Option<u32>, n: usize| -> u32 {
            let vecs = 4 * form.vecs;
            let (cell, part) = match half {
                Some(half) if n < vecs => (Cell::Vec(half, n as u32 / 4), Some(n as u32 % 4)),
                Some(half) => (Cell::Word(half, (n - vecs) as u32), None),
                None => (Cell::Shared(n as u32), None),
            };
            let var = now[cells.iter().position(|&c| c == cell).expect("a cell of the form")];
            match part {
                Some(part) => { let v = s.load(u4, var); s.op(op::COMPOSITE_EXTRACT, u, &[v, part]) }
                None => s.load(u, var),
            }
        };
        let bits = |s: &mut Spv, half: Option<u32>, bit: usize, width: usize| -> u32 {
            let (low, off) = (word(s, half, bit / 32), bit % 32);
            if off + width <= 32 {
                let (off, width) = (s.cu(off as u32), s.cu(width as u32));
                return s.op(op::BIT_FIELD_U_EXTRACT, u, &[low, off, width]);
            }
            let high = word(s, half, bit / 32 + 1);
            let (low, high) = (right(s, low, off as u32), left(s, high, 32 - off as u32));
            let both = or(s, low, high);
            and(s, both, (1 << width) - 1)
        };
        let field = |s: &mut Spv, at: At, half: u32, n: usize, stride: usize, width: usize| -> u32 {
            match at {
                Half(bit) => bits(s, Some(half), bit + n * stride, width),
                Shared(bit) => bits(s, None, bit + n * stride, width),
                Own(bit, far) => bits(s, None, bit + half as usize * far + n * stride, width),
                Split(a, b) => {
                    let (low, high) = (bits(s, None, a, 8), bits(s, None, b, 8));
                    let high = left(s, high, 8);
                    or(s, low, high)
                }
            }
        };
        let float = |s: &mut Spv, half: u32| -> u32 {
            let two = s.bitcast(h2, half);
            let one = s.op(op::COMPOSITE_EXTRACT, h, &[two, 0]);
            s.op(op::F_CONVERT, f, &[one])
        };
        // 256 times a number as a 16-bit float, twice: `ending` takes the 256 away.
        let twice = |s: &mut Spv, v: u32| -> u32 {
            let by = s.cf(256.0);
            let v = s.fmul(v, by);
            let v = s.op(op::F_CONVERT, h, &[v]);
            s.op(op::COMPOSITE_CONSTRUCT, h2, &[v, v])
        };
        // What the weights of group `n` of a half are multiplied by, and what is added to them.
        let group = |s: &mut Spv, half: u32, n: usize| -> (u32, Option<u32>) {
            let d = field(s, form.d.0, half, form.half_of(n), 16, 16);
            let d = float(s, d);
            let (plus, by, signed) = scaling(weights);
            let by = s.cf(by);
            let Some((at, width, stride)) = form.scale else {
                let a = s.fmul(d, by);
                let more = form.dmin.map(|at| { let m = field(s, at, half, form.half_of(n), 16, 16); let m = float(s, m); twice(s, m) });
                return (twice(s, a), more);
            };
            let scale = field(s, at, half, n, stride, width);
            let scale = if signed {
                let (scale, width) = (s.bitcast(i, scale), s.cu(width as u32));
                let scale = s.op(op::BIT_FIELD_S_EXTRACT, i, &[scale, c0, width]);
                s.op(op::CONVERT_S_TO_F, f, &[scale])
            } else {
                s.op(op::CONVERT_U_TO_F, f, &[scale])
            };
            let plus = s.cf(plus);
            let a = s.fadd(scale, plus);
            let a = s.fmul(a, by);
            let a = s.fmul(d, a);
            let less = form.low.zip(form.dmin).map(|(low, dmin)| {
                let (low, least) = (field(s, low, half, n, stride, width), field(s, dmin, half, 0, 0, 16));
                let (low, least) = (s.op(op::CONVERT_U_TO_F, f, &[low]), float(s, least));
                let less = s.fmul(least, low);
                let less = s.fneg(less);
                twice(s, less)
            });
            (twice(s, a), less)
        };
        // The four weights of quad `q` of a half, without their scale: the even and the odd ones.
        let quad = |s: &mut Spv, half: u32, q: usize| -> [u32; 2] {
            let own = Some(half);
            let entry = |s: &mut Spv, at: u32| -> [u32; 2] {
                if bytes {
                    let p = s.at(op::WORKGROUP, u, grid, at);
                    let four = s.load(u, p);
                    return floats(s, four, less).map(|v| s.bitcast(u, v));
                }
                let p = s.at(op::WORKGROUP, u2, grid, at);
                let two = s.load(u2, p);
                [0, 1].map(|e| s.op(op::COMPOSITE_EXTRACT, u, &[two, e]))
            };
            // An entry of four weights by the code of four or of eight.
            let coded = |s: &mut Spv, width: usize, per: usize| -> [u32; 2] {
                let code = bits(s, own, q * 4 / per * width, width);
                let at = if per == 8 { let two = left(s, code, 1); let odd = s.cu(q as u32 % 2); or(s, two, odd) } else { code };
                entry(s, at)
            };
            let v = match form.quads {
                Quads::Signed => {
                    let both = bits(s, own, 12 * q, 12);
                    let code = and(s, both, 255);
                    let two = entry(s, code);
                    // Weight k's sign at bit 8 + k: those of weights 0 and 2 to bits 15 and 31, then of 1 and 3.
                    let signs = [7, 6].map(|by| {
                        let (low, high) = (left(s, both, by), left(s, both, by + 14));
                        let (low, high) = (and(s, low, 0x8000), and(s, high, 0x8000_0000));
                        or(s, low, high)
                    });
                    [0, 1].map(|e| xor(s, two[e], signs[e]))
                }
                Quads::Coded { width, per, signs } => {
                    let two = coded(s, width, per);
                    let signs = word(s, own, signs + q / 8);
                    // Weight k's at bit q % 8 + 8 k.
                    [15, 7].map(|to| {
                        let signs = left(s, signs, to - q as u32 % 8);
                        let signs = and(s, signs, 0x8000_8000);
                        xor(s, two[(to == 7) as usize], signs)
                    })
                }
                Quads::Moved { width, per, shift, each } => {
                    let two = coded(s, width, per);
                    let moved = bits(s, own, shift + 4 * q / each, 1);
                    let moved = s.ieq(moved, c1);
                    let down = s.cu(whole_half(-2.0) * 0x1_0001);
                    let by = s.select(u, moved, down, c0);
                    let by = s.bitcast(h2, by);
                    return two.map(|v| { let v = s.bitcast(h2, v); s.op(op::F_ADD, h2, &[v, by]) });
                }
                Quads::Pairs => {
                    let two = [0, 8].map(|o| { let code = bits(s, own, 16 * q + o, 8); entry(s, code) });
                    [0, 1].map(|e| {
                        let (low, high) = (and(s, two[0][e], 0xffff), left(s, two[1][e], 16));
                        or(s, low, high)
                    })
                }
                Quads::Planes { bits: planes, up } => {
                    let (mut at, mut below, mut all) = (0, up, None);
                    for &b in planes {
                        let (plane, from) = (word(s, own, at + q / (8 / b)), b * (q % (8 / b)));
                        let there = match from.cmp(&below) {
                            std::cmp::Ordering::Greater => right(s, plane, (from - below) as u32),
                            std::cmp::Ordering::Equal => plane,
                            std::cmp::Ordering::Less => left(s, plane, (below - from) as u32),
                        };
                        let there = if b == 8 { there } else { and(s, there, (((1u32 << b) - 1) << below) * 0x0101_0101) };
                        all = Some(all.map_or(there, |all| or(s, all, there)));
                        at += 4 * b;
                        below += b;
                    }
                    // Numbers that reach a byte's upper end have a sign there.
                    let signed = below == 8;
                    let bytes = if signed { let flip = s.cu(FLIP); xor(s, all.unwrap(), flip) } else { all.unwrap() };
                    return floats(s, bytes, if signed { 128 } else { 0 });
                }
                Quads::Bf16 => unreachable!("floats"),
            };
            v.map(|v| s.bitcast(h2, v))
        };
        // Unit `j` of the block that the thread's cells hold, into its place of a step.
        let make = |s: &mut Spv, j: u32| {
            let (half, unit) = (j / 4, j as usize % 4);
            let mut scaled = None;
            for line in 0..2usize {
                let n = (32 * unit + 16 * line) / form.group;
                if scaled.is_none_or(|(have, _)| have != n) {
                    scaled = Some((n, group(s, half, n)));
                }
                let (a, less) = scaled.unwrap().1;
                let words: Vec<u32> = (0..4)
                    .flat_map(|k| {
                        quad(s, half, 8 * unit + 4 * line + k).map(|v| {
                            let v = match less {
                                Some(less) => s.glsl(op::GLSL_FMA, h2, &[v, a, less]),
                                None => s.op(op::F_MUL, h2, &[v, a]),
                            };
                            s.bitcast(u, v)
                        })
                    })
                    .collect();
                let from = s.cu(j % share * UNIT + line as u32 * UNIT / 2);
                let row = s.imul(row, c2);
                let from = s.iadd(from, row);
                for (e, four) in words.chunks(4).enumerate() {
                    let v = s.op(op::COMPOSITE_CONSTRUCT, u4, four);
                    let o = s.cu(e as u32);
                    let at = s.iadd(from, o);
                    let p = s.at(op::WORKGROUP, u4, aq, at);
                    s.store(p, v);
                }
            }
        };
        // The weights of line `n` of a step and of tile `t` of its rows.
        let line_of = |s: &mut Spv, n: u32, t: usize| {
            let at = s.cu(n * UNIT / 2 + 32 * t as u32);
            let p = s.at(op::WORKGROUP, u4, aq, at);
            let a = s.mload(ma, p, op::ROW_MAJOR, c2);
            s.store(lines[t], a);
        };
        let blocks_c = s.cu(blocks);
        // What follows half `half` of block `b` is asked for once that one is taken.
        let ask_behind = |s: &mut Spv, b: u32, half: u32| {
            if half == 0 {
                return ask(s, b, 1);
            }
            let behind = s.iadd(b, c1);
            let more = s.ult(behind, blocks_c);
            s.when(more, |s| ask(s, behind, 0));
        };
        ask(s, c0, 0);
        (0..tp as usize).for_each(|q| fetch(s, c0, q));
        s.range(c0, blocks_c, c1, |s, b| {
            let first = s.imul(b, c16); // its lines in the row
            for from in (0..UNITS).step_by(share as usize) {
                s.when(open, |s| {
                    for n in 0..share {
                        let n_ = s.cu(n);
                        let mine = s.ieq(unit_of, n_);
                        s.when(mine, |s| make(s, from + n));
                    }
                    // What the next half of a block brings, once this one is made.
                    if (from + share) % 4 == 0 {
                        ask_behind(s, b, from / 4);
                    }
                });
                meet(s);
                // A tile of positions at a time: once a line's products of it are made, its registers take the next line's inputs, and at the last tile the weights'
                // the next line's. Each behind a question: else the compiler asks for all at once, and has no registers for it.
                s.when(busy, |s| {
                    (0..TR as usize).for_each(|t| line_of(s, 0, t));
                    for n in 0..2 * share {
                        let last = 2 * from + n + 1 == 2 * UNITS;
                        let next = { let o = s.cu(2 * from + n + 1); s.iadd(first, o) };
                        for (q, vars) in bs.iter().enumerate() {
                            s.when(open, |s| {
                                let mut numbers = vec![];
                                for &var in vars {
                                    let v = s.load(u4, var);
                                    for e in 0..4 {
                                        let word = s.op(op::COMPOSITE_EXTRACT, u, &[v, e]);
                                        let two = s.bitcast(h2, word);
                                        numbers.extend([0, 1].map(|c| s.op(op::COMPOSITE_EXTRACT, h, &[two, c])));
                                    }
                                }
                                let b = lay::factor(s, mb, g, &numbers);
                                for (t, held) in held.iter().enumerate() {
                                    let a = s.load(ma, lines[t]);
                                    let before = s.load(mc, held[q]);
                                    let sum = s.mma(mc, a, b, before, 0);
                                    s.store(held[q], sum);
                                    if q + 1 == bs.len() && n + 1 < 2 * share {
                                        line_of(s, n + 1, t);
                                    }
                                }
                                if !last {
                                    fetch(s, next, q);
                                }
                            });
                        }
                        if last {
                            let next_b = s.iadd(b, c1);
                            let more = s.ult(next_b, blocks_c);
                            s.when(more, |s| (0..bs.len()).for_each(|q| fetch(s, next, q)));
                        }
                    }
                });
                meet(s);
            }
        });
        // The sums, 16 positions at a time, through the subgroup's part of the weights' memory: so many of its rows at once as that has room for.
        let (at_once, own) = (TR / crew, { let size = s.cu(UNIT / crew); s.imul(wave, size) });
        let fours = 4 * at_once; // vec4 of a position there
        let rbase = { let size = s.cu(ROWS as u32 / 4 / (1 + halves as u32)); s.imul(slab, size) }; // the slab's first vec4 of y
        let down = s.cf(1.0 / 256.0);
        let parts: Vec<u32> = (0..sums).map(|j| lay::row_in(s, lanes, g, j)).collect();
        for (q, from) in (0..tp).flat_map(|q| (0..TR).step_by(at_once as usize).map(move |from| (q, from))) {
            for t in 0..at_once {
                let sum = s.load(mc, held[(from + t) as usize][q as usize]);
                for (j, &part) in parts.iter().enumerate() {
                    let v = s.op(op::COMPOSITE_EXTRACT, f, &[sum, j as u32]);
                    let v = s.fmul(v, down);
                    let v = s.bitcast(u, v);
                    let place = { let n = s.cu(16 * at_once); let at = s.imul(column, n); let tile = s.cu(16 * t); let at = s.iadd(at, tile); s.iadd(at, part) };
                    let (four, one) = (s.udiv(place, c4), s.umod(place, c4));
                    let at = s.iadd(own, four);
                    let p = s.ptr(op::WORKGROUP, u);
                    let p = s.op(op::ACCESS_CHAIN, p, &[aq, at, one]);
                    s.store(p, v);
                }
            }
            alone(s);
            // A thread takes a vec4 of them, or two, which come to one of halves.
            let (each, h4) = (1 + halves as u32, s.ty(op::TYPE_VECTOR, &[h, 4]));
            for k in 0..16 * fours / each / lanes {
                let o = s.cu(k * lanes);
                let l = s.iadd(lane, o);
                let v: Vec<u32> = (0..each)
                    .map(|e| {
                        let at = { let n = s.cu(each); let at = s.imul(l, n); let e = s.cu(e); let at = s.iadd(at, e); s.iadd(own, at) };
                        let p = s.at(op::WORKGROUP, u4, aq, at);
                        let v = s.load(u4, p);
                        s.bitcast(f4, v)
                    })
                    .collect();
                let v = if halves {
                    let two = [0, 1].map(|e| { let v = s.op(op::F_CONVERT, h4, &[v[e]]); s.bitcast(u2, v) });
                    let of: Vec<u32> = two.into_iter().flat_map(|two| [0, 1].map(|c| (two, c))).map(|(two, c)| s.op(op::COMPOSITE_EXTRACT, u, &[two, c])).collect();
                    s.op(op::COMPOSITE_CONSTRUCT, u4, &of)
                } else {
                    v[0]
                };
                let n = s.cu(fours / each);
                let (position, four) = (s.udiv(l, n), s.umod(l, n));
                let to = { let tile = s.cu(16 * q); let to = s.iadd(first, tile); s.iadd(to, position) };
                let there = s.ult(to, count);
                s.when(there, |s| {
                    let n = s.cu(rows / 4 / each);
                    let at = s.imul(to, n);
                    let at = s.iadd(at, rbase);
                    let tile = s.cu(4 * from / each);
                    let at = s.iadd(at, tile);
                    let at = s.iadd(at, four);
                    let p = s.at(op::STORAGE_BUFFER, if halves { u4 } else { f4 }, y, at);
                    s.store(p, v);
                });
            }
            alone(s);
        }
    });
    s.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::Gpu;
    use crate::nemo_kernels::Pos;
    use crate::nemo_kernels::products::{halve, tiled_groups};
    use crate::nemo_kernels::testing::{Room, floats, numbers};
    use crate::slabs::tests::{ALL, made};

    #[test]
    fn a_marker_is_read_back() {
        for text in ["64x4", "32x1"] {
            assert_eq!(text.parse::<Cutting>().unwrap().to_string(), text);
        }
        assert!(["60x4", "64x3", "64x4x2", "64"].iter().all(|text| text.parse::<Cutting>().is_err()));
        for (n, w) in ALL.into_iter().filter(|w| takes(*w)).enumerate() {
            let text = kernel(w, 256, 512, "32x4".parse().unwrap(), n % 2 == 1).text;
            assert!(from_marker(text.strip_prefix(MARKER).unwrap()).is_some_and(|words| words[0] == 0x0723_0203), "{text}");
        }
    }

    /// Every packing's product by the card's units, in the cuts that the engine takes and for runs that end inside a group's positions, near the sums of the
    /// rounded inputs.
    #[test]
    fn products_on_the_units() {
        let Some(gpu) = Gpu::of_a_test().filter(crate::mma::rounded::fits) else { return };
        let (rows, cols) = (512, 768);
        for (n, w) in ALL.into_iter().filter(|w| takes(*w)).enumerate() {
            let (laid, table, count) = (lay(w, rows, cols, &made(w, rows, cols, 5)), table(w), [70, 128, 33][n % 3]);
            let pos = || Pos { count: count as u32, ..Default::default() };
            let mut halves = Room::new(pos(), [floats(&numbers(6, count * cols, 1.0)), vec![0; count.next_multiple_of(16) * cols / 2]]);
            halves.twin(&halve(cols, false), tiled_groups(cols, count));
            let table = if table.is_empty() { vec![0; 4] } else { table };
            for (e, of) in [4096, 6656].into_iter().enumerate() {
                let (cut, short) = (cutting(w, of, cols), (n + e) % 2 == 1);
                let room = Room::new(pos(), [laid.clone(), halves.0[2].clone(), vec![0; count * rows / (1 + short as usize)], table.clone()]);
                let (kernel, groups) = (kernel(w, rows, cols, cut, short), cut.groups(rows, count));
                let (mut twin, mut card) = (room.clone(), room.clone());
                twin.twin(&kernel, groups);
                card.card(&gpu, &kernel, groups);
                let sums = |room: &Room| if short { room.0[3].iter().flat_map(|w| [whole(*w as u16), whole((*w >> 16) as u16)]).collect() } else { room.f32s(3) };
                let (want, got): (Vec<f32>, Vec<f32>) = (sums(&twin), sums(&card));
                let size = (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
                let far = got.iter().zip(&want).map(|(a, b)| (*a as f64 - *b as f64).abs()).fold(0.0, f64::max);
                assert!(size > 0.0 && far < 6e-3 * size, "{w} by {cut}: {far} off, of sums of {size}");
            }
        }
    }
}
