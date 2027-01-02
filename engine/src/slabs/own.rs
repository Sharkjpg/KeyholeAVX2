//! The products of a written run on AMD's matrix units: up to 16 positions, or two tiles of 16, whose inputs are the 16-bit floats nearest to them
//! (`products::halve`), and weights that are whole.
//!
//! **A thread has rows of its own**, as in `few`, and makes 16 weights of a row at a time in its registers. The units multiply 16 x 16 x 16 numbers in a
//! step. The left factor is the inputs of 16 positions, a position a thread. The right one is the weights: a column of it is a row of the matrix, and lies in
//! the thread that made it. A subgroup of 32 threads takes both factors twice, threads 0 to 15 and again 16 to 31, and each half makes half of the sums:
//! thread l those of its column at positions 2 j + l / 16. So the two halves are given different rows, 32 in all, and a second step with
//! neighbouring positions changed for each other makes the other half of the sums. No weight is made twice, and none passes through memory.
//!
//! **The numbers.** A weight is a whole number, of its code and its group's scale, times a half float that 128 weights share. The whole number has at most 11
//! bits in nearly every packing, and is a 16-bit float as it is; the half float is multiplied with the sum of 128 products, in f32. In the packings with
//! a least weight, and in those whose half float is of fewer than 128, the weight is rounded to the nearest 16-bit float.
//!
//! **A group** has a few rows whole: its subgroups each go along a part of them, and at the end the parts' sums are added up in workgroup memory, one after another.
//! So a product writes a number a row and position (three of a row of 19,968 weights), where the parts' own sums took a tenth of its time to write.
//!
//! A position's sums do not depend on the others of its run.

use super::units::scaling;
use super::*;
use crate::mma::rounded::half_bits;
use crate::mma::{Spv, lay, op};

mod split;

/// What a product's text begins with: the kernel's words are made from it (`from_marker`).
pub const MARKER: &str = "mma own ";

/// Threads of a subgroup (`lay::threads`), and those of a card that splits a matrix's numbers (`split`).
const LANES: u32 = 32;
const SPLIT_LANES: u32 = 64;
/// Words of workgroup memory, which the packing's table and then the parts' sums take: so that four groups fit on a compute unit.
const ROOM: u32 = 4096;

/// How a product is cut: a group takes so many tiles of 16 positions; `parts` subgroups go along 32 rows together, and `across` such teams stand side by side.
/// Groups of their own take each of the `stretches` of a row, and leave a sum for each.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Cutting {
    pub tiles: u32,
    pub parts: u32,
    pub across: u32,
    pub stretches: u32,
}

/// "1x4x2x3".
impl std::str::FromStr for Cutting {
    type Err = String;
    fn from_str(text: &str) -> Result<Cutting, String> {
        let n: Vec<u32> = text.split('x').filter_map(|n| n.parse().ok()).collect();
        match n[..] {
            [tiles, parts, across, stretches] if n.iter().all(|n| (1..=32).contains(n)) => Ok(Cutting { tiles, parts, across, stretches }),
            _ => Err(format!("{text}: TILESxPARTSxTEAMSxSTRETCHES, as 1x4x2x3")),
        }
    }
}

impl std::fmt::Display for Cutting {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}x{}x{}x{}", self.tiles, self.parts, self.across, self.stretches)
    }
}

impl Cutting {
    /// The rows of a group.
    fn rows(&self) -> u32 {
        self.across * if lay::split() { 16 } else { LANES }
    }

    /// The workgroups for a run of so many positions.
    pub fn groups(&self, rows: usize, count: usize) -> [u32; 3] {
        [rows.div_ceil(self.rows() as usize) as u32, count.div_ceil(16 * self.tiles as usize) as u32, self.stretches]
    }

    /// The sums of a row that the product leaves.
    pub fn sums(&self) -> Sums {
        Sums { parts: self.stretches as usize, quarters: 1 }
    }
}

/// The sums of a row that the product of such a matrix leaves.
pub fn sums(rows: usize, cols: usize) -> Sums {
    cutting(rows, cols, 1).sums()
}

/// How the product of such a matrix is cut for a run of so many rows: a small one in short parts, for else the card would have too few threads at work. Where
/// a subgroup has 64 threads for 16 rows, the same threads at work are fewer parts, and groups of fewer rows.
pub fn cutting(rows: usize, cols: usize, count: usize) -> Cutting {
    let stretches = if rows * cols < 1 << 25 { 1 } else { cols.div_ceil(STRETCH) as u32 };
    let (parts, across) = match lay::split() {
        true => (if rows < 1024 { 8 } else { 4 }, 1),
        false => if rows < 1024 { (16, 1) } else if stretches == 1 && rows * cols < 1 << 25 { (8, 1) } else { (4, 2) },
    };
    Cutting { tiles: count.div_ceil(16) as u32, parts, across, stretches }
}

/// Whether a row of such a matrix has a half-block for each of its parts.
pub fn cuts(rows: usize, cols: usize) -> bool {
    let cut = cutting(rows, cols, 1);
    cols / HALF >= (cut.stretches * cut.parts) as usize
}

/// Whether this card's units make these products, of every packing that `units::takes`.
pub fn fits(gpu: &crate::gpu::Gpu) -> bool {
    crate::mma::rounded::fits(gpu) && (lay::split() || lay::halves_apart(gpu))
}

/// Whether a weight is a whole number times the half float of its 128.
fn whole_numbers(form: &Form) -> bool {
    form.low.is_none() && form.scale.is_some() && form.d.1 == HALF
}

/// The words of a kernel, given what stands behind MARKER in its text.
pub fn from_marker(rest: &str) -> Option<Vec<u32>> {
    let v: Vec<&str> = rest.split(' ').collect();
    let n = |i: usize| v.get(i).and_then(|t| t.parse::<u32>().ok());
    Some(product(named(v[0])?, n(1)?, n(2)?, v.get(3)?.parse().ok()?))
}

/// y = W x for a run of any length.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `count` positions | uniform |
/// | 1 | the matrix (`lay`) | read |
/// | 2 | the inputs (`products::halve`, not for tables) | read |
/// | 3 | y, [position][sum][rows] (`sums`) | write |
/// | 4 | the packing's `table` | read |
///
/// Dispatch `Cutting::groups`.
pub fn kernel(weights: Weights, rows: usize, cols: usize, cut: Cutting) -> Kernel {
    use Access::*;
    assert!(units::takes(weights), "{weights} has no product on the units");
    Kernel {
        name: format!("slabs {weights} {rows}x{cols}, own rows on the units by {cut}"),
        text: format!("{MARKER}{weights} {rows} {cols} {cut}"),
        constants: vec![],
        access: vec![Uniform, Read, Read, Write, Read],
        twin: Arc::new(move |b, _| {
            // Near what the card makes, not its bits: the first sum has all of a row's.
            let (count, leaves) = (b.pos().count as usize, cut.stretches as usize);
            let x: Vec<Vec<f32>> = (0..count).map(|t| crate::nemo_kernels::products::tiled_row(b.u32s(2), cols, t, false)).collect();
            crate::cpu::run(rows, &|r| {
                fast(|| {
                    let mut own = vec![0f32; cols];
                    row(weights, cols, b.u32s(1), r, &mut own);
                    for (t, x) in x.iter().enumerate() {
                        for leaf in 0..leaves {
                            let at = (t * leaves + leaf) * rows + r;
                            let sum = if leaf == 0 { own.iter().zip(x).fold(0.0, |sum, (w, x)| w.mul_add(*x, sum)) } else { 0.0 };
                            // Safety: a number of this row alone.
                            let to = unsafe { b.f32s_mut(3, at..at + 1) };
                            to[0] = sum;
                        }
                    }
                })
            });
        }),
    }
}

/// What a thread has of its row's half-block, and how it makes the weights of it.
struct Maker {
    form: Form,
    /// The half-block's words, then its block's: single words, or the vec4 and the place in it.
    own: Vec<(u32, Option<u32>)>,
    shared: Vec<u32>,
    /// Whether it is the upper half of its block.
    upper: u32,
    /// In place of all these where a thread makes a quarter of the weights (`split`): what it has of them, which stands where the first quarter's would.
    quarter: Vec<Bits>,
    grid: u32,
    f: u32,
    h: u32,
    h2: u32,
    u: u32,
    u2: u32,
    u4: u32,
}

/// Bits that lie behind one another: of a half-block's own words or of its block's, so many from bit `at` of these on. Bit `off` of `words` is the first.
struct Bits {
    half: bool,
    at: usize,
    bits: usize,
    off: usize,
    words: Vec<(u32, Option<u32>)>,
}

/// The scale of a group: a, twice, and what is added behind it.
#[derive(Clone, Copy)]
struct Scale {
    a: u32,
    /// Minus (1,024 + 128) a, for bytes that are 128 too great.
    from_flipped: u32,
    less: Option<u32>,
}

impl Maker {
    fn one(&self, s: &mut Spv, (var, part): (u32, Option<u32>)) -> u32 {
        match part {
            Some(part) => { let v = s.load(self.u4, var); s.op(op::COMPOSITE_EXTRACT, self.u, &[v, part]) }
            None => s.load(self.u, var),
        }
    }

    /// The thread's bits that hold these, and where in their words they begin.
    fn of_quarter(&self, half: bool, bit: usize, width: usize) -> (&Bits, usize) {
        let there = self.quarter.iter().find(|b| b.half == half && b.at <= bit && bit + width <= b.at + b.bits);
        let there = there.unwrap_or_else(|| panic!("no quarter has bits {bit} to {} ({half})", bit + width));
        (there, bit - there.at + there.off)
    }

    fn word(&self, s: &mut Spv, n: usize) -> u32 {
        if self.quarter.is_empty() {
            return self.one(s, self.own[n]);
        }
        let (own, at) = self.of_quarter(true, 32 * n, 32);
        assert_eq!(at % 32, 0, "a word of two");
        self.one(s, own.words[at / 32])
    }

    fn left(&self, s: &mut Spv, a: u32, by: u32) -> u32 {
        if by == 0 { return a; }
        let by = s.cu(by);
        s.op(op::SHIFT_LEFT_LOGICAL, self.u, &[a, by])
    }

    fn right(&self, s: &mut Spv, a: u32, by: u32) -> u32 {
        if by == 0 { return a; }
        let by = s.cu(by);
        s.op(op::SHIFT_RIGHT_LOGICAL, self.u, &[a, by])
    }

    fn and(&self, s: &mut Spv, a: u32, mask: u32) -> u32 {
        let mask = s.cu(mask);
        s.op(op::BITWISE_AND, self.u, &[a, mask])
    }

    fn or(&self, s: &mut Spv, a: u32, b: u32) -> u32 {
        s.op(op::BITWISE_OR, self.u, &[a, b])
    }

    fn bits_of(&self, s: &mut Spv, word: &dyn Fn(&mut Spv, usize) -> u32, bit: usize, width: usize) -> u32 {
        let (low, off) = (word(s, bit / 32), bit % 32);
        if off + width <= 32 {
            let (off, width) = (s.cu(off as u32), s.cu(width as u32));
            return s.op(op::BIT_FIELD_U_EXTRACT, self.u, &[low, off, width]);
        }
        let high = word(s, bit / 32 + 1);
        let (low, high) = (self.right(s, low, off as u32), self.left(s, high, 32 - off as u32));
        let both = self.or(s, low, high);
        self.and(s, both, (1 << width) - 1)
    }

    fn bits(&self, s: &mut Spv, bit: usize, width: usize) -> u32 {
        if self.quarter.is_empty() {
            return self.bits_of(s, &|s, n| self.word(s, n), bit, width);
        }
        let (own, at) = self.of_quarter(true, bit, width);
        self.bits_of(s, &|s, n| self.one(s, own.words[n]), at, width)
    }

    fn shared_bits(&self, s: &mut Spv, bit: usize, width: usize) -> u32 {
        self.bits_of(s, &|s, n| { let var = self.shared[n]; s.load(self.u, var) }, bit, width)
    }

    /// Field `n` of those at `at`, so many bits from one to the next.
    fn field(&self, s: &mut Spv, at: At, n: usize, stride: usize, width: usize) -> u32 {
        match at {
            Half(bit) => self.bits(s, bit + n * stride, width),
            Shared(bit) => self.shared_bits(s, bit + n * stride, width),
            Own(bit, _) if !self.quarter.is_empty() => {
                let (own, at) = self.of_quarter(false, bit + n * stride, width);
                self.bits_of(s, &|s, n| self.one(s, own.words[n]), at, width)
            }
            Own(bit, far) => {
                let (low, high) = (self.shared_bits(s, bit + n * stride, width), self.shared_bits(s, bit + far + n * stride, width));
                s.select(self.u, self.upper, high, low)
            }
            Split(a, b) => {
                let (low, high) = (self.shared_bits(s, a, 8), self.shared_bits(s, b, 8));
                let high = self.left(s, high, 8);
                self.or(s, low, high)
            }
        }
    }

    fn float(&self, s: &mut Spv, half: u32) -> u32 {
        let two = s.bitcast(self.h2, half);
        let one = s.op(op::COMPOSITE_EXTRACT, self.h, &[two, 0]);
        s.op(op::F_CONVERT, self.f, &[one])
    }

    fn twice(&self, s: &mut Spv, v: u32) -> u32 {
        let v = s.op(op::F_CONVERT, self.h, &[v]);
        s.op(op::COMPOSITE_CONSTRUCT, self.h2, &[v, v])
    }

    /// The half float that the half-block's 128 weights share.
    fn d(&self, s: &mut Spv) -> u32 {
        let d = self.field(s, self.form.d.0, 0, 16, 16);
        self.float(s, d)
    }

    /// The scale of group `n`: a whole number of quarters or so where `whole_numbers`, else all that its codes are multiplied by, and 256.
    fn scale(&self, s: &mut Spv, weights: Weights, n: usize) -> Scale {
        let i = s.i32t();
        let (plus, by, signed) = scaling(weights);
        let whole = whole_numbers(&self.form);
        let d = if whole { None } else {
            let d = self.field(s, self.form.d.0, self.form.half_of(n), 16, 16);
            Some(self.float(s, d))
        };
        let (mut a, mut less) = (None, None);
        if let (None, Some(at)) = (self.form.low, self.form.dmin) {
            // The number beside the half float is added as it is.
            let (more, by) = (self.field(s, at, self.form.half_of(n), 16, 16), s.cf(256.0));
            let more = self.float(s, more);
            let more = s.fmul(more, by);
            less = Some(self.twice(s, more));
        }
        if let Some((at, width, stride)) = self.form.scale {
            let scale = self.field(s, at, n, stride, width);
            let scale = if signed {
                let (scale, c0, width) = (s.bitcast(i, scale), s.cu(0), s.cu(width as u32));
                let scale = s.op(op::BIT_FIELD_S_EXTRACT, i, &[scale, c0, width]);
                s.op(op::CONVERT_S_TO_F, self.f, &[scale])
            } else {
                s.op(op::CONVERT_U_TO_F, self.f, &[scale])
            };
            let plus = s.cf(plus);
            a = Some(s.fadd(scale, plus));
            less = self.form.low.zip(self.form.dmin).map(|(low, dmin)| {
                let (low, least) = (self.field(s, low, n, stride, width), self.field(s, dmin, 0, 0, 16));
                let (low, least) = (s.op(op::CONVERT_U_TO_F, self.f, &[low]), self.float(s, least));
                let by = s.cf(-256.0);
                let least = s.fmul(least, by);
                let less = s.fmul(least, low);
                self.twice(s, less)
            });
        }
        let by = s.cf(if whole { by } else { by * 256.0 });
        let a = match a { Some(a) => s.fmul(a, by), None => by };
        let a = match d { Some(d) => s.fmul(a, d), None => a };
        let back = s.cf(-1152.0);
        let back = s.fmul(a, back);
        Scale { a: self.twice(s, a), from_flipped: self.twice(s, back), less }
    }

    /// Four numbers of 0 to 255, a byte each, as they stand behind 1,024: the even and the odd ones as pairs of 16-bit floats, whose steps there are 1.
    fn above(&self, s: &mut Spv, bytes: u32) -> [u32; 2] {
        [0, 8].map(|by| {
            let two = self.right(s, bytes, by);
            let two = self.and(s, two, 0x00ff_00ff);
            let big = s.cu(0x6400_6400);
            let two = self.or(s, two, big);
            s.bitcast(self.h2, two)
        })
    }

    fn pair(&self, s: &mut Spv, v: f32) -> u32 {
        let v = s.konst(op::CONSTANT, self.h, &[half_bits(v)]);
        s.konst(op::CONSTANT_COMPOSITE, self.h2, &[v, v])
    }

    fn fma2(&self, s: &mut Spv, a: u32, b: u32, c: u32) -> u32 {
        s.glsl(op::GLSL_FMA, self.h2, &[a, b, c])
    }

    /// Bytes that are `over` too great, times the scale.
    fn scaled(&self, s: &mut Spv, bytes: u32, over: i32, scale: &Scale) -> [u32; 2] {
        self.above(s, bytes).map(|two| {
            if over == 128 && scale.less.is_none() && whole_numbers(&self.form) {
                return self.fma2(s, two, scale.a, scale.from_flipped); // exact: 1,152 a has as few bits as a and 9
            }
            let back = self.pair(s, -1024.0 - over as f32);
            let two = s.op(op::F_ADD, self.h2, &[two, back]);
            self.times(s, two, scale)
        })
    }

    fn times(&self, s: &mut Spv, two: u32, scale: &Scale) -> u32 {
        match scale.less {
            Some(less) => self.fma2(s, two, scale.a, less),
            None => s.op(op::F_MUL, self.h2, &[two, scale.a]),
        }
    }

    /// Entry `at` of the table, as pairs of 16-bit floats.
    fn entry(&self, s: &mut Spv, at: u32) -> [u32; 2] {
        let p = s.at(op::WORKGROUP, self.u2, self.grid, at);
        let two = s.load(self.u2, p);
        [0, 1].map(|e| { let v = s.op(op::COMPOSITE_EXTRACT, self.u, &[two, e]); s.bitcast(self.h2, v) })
    }

    fn entry_bytes(&self, s: &mut Spv, at: u32) -> u32 {
        let p = s.at(op::WORKGROUP, self.u, self.grid, at);
        s.load(self.u, p)
    }

    /// The four weights of quad `q` of the half-block, scaled: the even and the odd ones.
    fn quad(&self, s: &mut Spv, q: usize, scale: &Scale) -> [u32; 2] {
        let code = |s: &mut Spv, width: usize, per: usize| {
            let code = self.bits(s, q * 4 / per * width, width);
            if per == 8 { let two = self.left(s, code, 1); let odd = s.cu(q as u32 % 2); self.or(s, two, odd) } else { code }
        };
        match self.form.quads {
            Quads::Signed => {
                let at = self.bits(s, 12 * q, 12);
                let four = self.entry_bytes(s, at);
                self.scaled(s, four, 128, scale)
            }
            Quads::Coded { width, per, signs } => {
                let at = code(s, width, per);
                let two = self.entry(s, at);
                let signs = self.word(s, signs + q / 8);
                [0, 1].map(|e| {
                    // Weight k's sign stands at bit q % 8 + 8 k.
                    let v = self.times(s, two[e], scale);
                    let v = s.bitcast(self.u, v);
                    let sign = self.left(s, signs, [15, 7][e] - q as u32 % 8);
                    let sign = self.and(s, sign, 0x8000_8000);
                    let v = self.or(s, v, sign);
                    s.bitcast(self.h2, v)
                })
            }
            Quads::Moved { width, per, shift, each } => {
                let at = code(s, width, per);
                let four = self.entry_bytes(s, at);
                let moved = self.bits(s, shift + 4 * q / each, 1);
                let c1 = s.cu(1);
                let moved = s.ieq(moved, c1);
                let [up, down] = [0, 2].map(|by| self.pair(s, (-1024 - MOVED - by) as f32));
                let back = s.select(self.h2, moved, down, up);
                self.above(s, four).map(|two| { let two = s.op(op::F_ADD, self.h2, &[two, back]); self.times(s, two, scale) })
            }
            Quads::Pairs => {
                let two = [0, 8].map(|o| { let at = self.bits(s, 16 * q + o, 8); self.entry(s, at) });
                [0, 1].map(|e| {
                    let [low, high] = [0, 1].map(|i| s.bitcast(self.u, two[i][e]));
                    let high = self.left(s, high, 16);
                    let low = self.or(s, low, high);
                    let v = s.bitcast(self.h2, low);
                    self.times(s, v, scale)
                })
            }
            Quads::Planes { bits: planes, up } => {
                let (mut at, mut below, mut all) = (0, up, None);
                for &b in planes {
                    let (plane, from) = (self.word(s, at + q / (8 / b)), b * (q % (8 / b)));
                    let there = if from >= below { self.right(s, plane, (from - below) as u32) } else { self.left(s, plane, (below - from) as u32) };
                    let there = if b == 8 { there } else { self.and(s, there, (((1u32 << b) - 1) << below) * 0x0101_0101) };
                    all = Some(all.map_or(there, |all| self.or(s, all, there)));
                    at += 4 * b;
                    below += b;
                }
                // Numbers that reach a byte's upper end have a sign there.
                if below < 8 {
                    return self.scaled(s, all.unwrap(), 0, scale);
                }
                let flip = s.cu(0x8080_8080);
                let bytes = s.op(op::BITWISE_XOR, self.u, &[all.unwrap(), flip]);
                self.scaled(s, bytes, 128, scale)
            }
            Quads::Bf16 => unreachable!("floats"),
        }
    }
}

/// The kernel's words.
pub fn product(weights: Weights, rows: u32, cols: u32, by: Cutting) -> Vec<u32> {
    let (s, on) = ground(weights, rows, cols, by);
    if lay::split() { split::walk(s, weights, &on) } else { walk(s, weights, &on) }
}

/// What both walks have of a kernel: the ids of its types, of what is bound to it, of the packing's table, and where the thread stands.
struct Ground {
    form: Form,
    by: Cutting,
    rows: u32,
    cols: u32,
    threads: u32,
    u: u32,
    f: u32,
    h: u32,
    h2: u32,
    u2: u32,
    u4: u32,
    f4: u32,
    /// The units' two factors, their sums, and these at nothing.
    ma: u32,
    mb: u32,
    mc: u32,
    zero: u32,
    zc: u32,
    /// The matrix by vec4 and by words, the inputs, what the product leaves, and the packing's table as it is bound.
    w: u32,
    single: u32,
    x: u32,
    y: u32,
    asked: u32,
    tid: u32,
    lane: u32,
    gx: u32,
    gy: u32,
    gz: u32,
    count: u32,
    /// The thread's part of its row; the row in the group; and where that stands: its slab's first vec4, and its place in the slab.
    part: u32,
    row: u32,
    slab: u32,
    place: u32,
    /// The workgroup's memory. Four weights an entry of the table as bytes, with every one of the 16 signs where a code has them behind it (`signed`); else as 16-bit
    /// floats if there is room (`halves`).
    grid: u32,
    entries: u32,
    signed: bool,
    halves: bool,
}

fn ground(weights: Weights, rows: u32, cols: u32, by: Cutting) -> (Spv, Ground) {
    let form = Form::of(weights);
    let Cutting { parts, across, stretches, .. } = by;
    let (threads, team) = (if lay::split() { SPLIT_LANES } else { LANES } * parts * across, by.rows());
    assert!(cols % 256 == 0 && rows % 4 == 0 && cols / HALF as u32 >= stretches * parts, "{weights} {rows} x {cols} by {by}");
    let block_words = form.block() as u32;
    let mut s = Spv::new([threads, 1, 1], &[op::FLOAT16, op::GROUP_NON_UNIFORM, op::GROUP_NON_UNIFORM_BALLOT, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, f, h) = (s.u32t(), s.f32t(), s.f16t());
    let h2 = s.ty(op::TYPE_VECTOR, &[h, 2]);
    let [u2, u3, u4] = [2, 3, 4].map(|n| s.ty(op::TYPE_VECTOR, &[u, n]));
    let f4 = s.ty(op::TYPE_VECTOR, &[f, 4]);
    let pp = s.uniform4(0);
    let (w, single) = (s.storage(1, u4, 16), s.storage(1, u, 4)); // the matrix by vec4 and by words
    let x = s.storage(2, u4, 16);
    let y = s.storage(3, f4, 16);
    let asked = s.storage(4, u, 4);
    for read in [w, single, x, asked] {
        s.decorate(read, &[op::NON_WRITABLE]);
    }
    let group = s.builtin(u3, op::WORKGROUP_ID);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let wave = s.builtin(u, op::SUBGROUP_ID);
    let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
    let (count, each) = entries(weights);
    let entries = (count * each) as u32;
    let signed = form.quads == Quads::Signed;
    let halves = entries > 0 && !signed && !matches!(form.quads, Quads::Moved { .. });
    let table = if halves { 2 * entries } else if signed { 16 * entries } else { entries };
    assert!(table <= ROOM);
    let grid = if halves { s.shared(u2, ROOM / 2) } else { s.shared(u, ROOM) };
    let (ma, mb, mc) = (s.mat(h, op::USE_A), s.mat(h, op::USE_B), s.mat(f, op::USE_ACC));
    let zero = s.cf(0.0);
    let zc = s.fill(mc, zero);
    let [gx, gy, gz] = [0, 1, 2].map(|n| s.op(op::COMPOSITE_EXTRACT, u, &[group, n]));
    let count_ = s.field(pp, 1);
    let wave = one_of(&mut s, u, wave);
    let (part, beside) = { let n = s.cu(across); (s.udiv(wave, n), s.umod(wave, n)) };
    let row = { let n = s.cu(by.rows() / across); let from = s.imul(beside, n); let own = if lay::split() { let c16 = s.cu(16); s.umod(lane, c16) } else { lane }; s.iadd(from, own) };
    let (slab, place) = {
        let n = s.cu(team);
        let first = s.imul(gx, n);
        let row = s.iadd(first, row);
        let n = s.cu(ROWS as u32);
        let (slab, place) = (s.udiv(row, n), s.umod(row, n));
        let size = s.cu(cols / 256 * 16 * block_words);
        (s.imul(slab, size), place)
    };
    let on = Ground { form, by, rows, cols, threads, u, f, h, h2, u2, u4, f4, ma, mb, mc, zero, zc, w, single, x, y, asked, tid, lane, gx, gy, gz, count: count_, part, row, slab, place, grid, entries, signed, halves };
    (s, on)
}

/// What the first thread of a subgroup has of it.
fn one_of(s: &mut Spv, u: u32, v: u32) -> u32 {
    let subgroup = s.cu(3);
    s.op(op::GROUP_NON_UNIFORM_BROADCAST_FIRST, u, &[subgroup, v])
}

impl Ground {
    /// True, which the compiler cannot know: what stands behind such a question it leaves where it is.
    fn open(&self, s: &mut Spv) -> u32 {
        let c24 = s.cu(24);
        let high = s.op(op::SHIFT_RIGHT_LOGICAL, self.u, &[self.count, c24]);
        let c0 = s.cu(0);
        s.ieq(high, c0)
    }

    /// Word `n` of the workgroup's memory, whatever its table is made of.
    fn cell(&self, s: &mut Spv, n: u32) -> u32 {
        if !self.halves {
            return s.at(op::WORKGROUP, self.u, self.grid, n);
        }
        let c2 = s.cu(2);
        let (pair, one) = (s.udiv(n, c2), s.umod(n, c2));
        let p = s.ptr(op::WORKGROUP, self.u);
        s.op(op::ACCESS_CHAIN, p, &[self.grid, pair, one])
    }

    /// The table into the workgroup's memory.
    fn fill(&self, s: &mut Spv, maker: &Maker) {
        let Ground { form, threads, u, h2, u2, asked, tid, grid, entries, signed, halves, .. } = *self;
        if entries > 0 {
            let flip = s.cu(0x8080_8080);
            for turn in 0..entries.div_ceil(threads) {
                let from = s.cu(turn * threads);
                let at = s.iadd(tid, from);
                let p = s.at(op::STORAGE_BUFFER, u, asked, at);
                let four = s.load(u, p);
                if signed {
                    // An entry a thread from memory, and with each of the sixteen signs from there; each byte 128 too great.
                    for signs in 0..16u32 {
                        let ones: u32 = (0..4).map(|k| (signs >> k & 1) << (8 * k)).sum();
                        let (turned, one) = (s.cu(ones * 255), s.cu(ones));
                        let v = s.op(op::BITWISE_XOR, u, &[four, turned]);
                        let v = s.iadd(v, one);
                        let v = s.op(op::BITWISE_XOR, u, &[v, flip]);
                        let o = s.cu(signs * entries);
                        let at = s.iadd(at, o);
                        let p = s.at(op::WORKGROUP, u, grid, at);
                        s.store(p, v);
                    }
                    continue;
                }
                if !halves {
                    let p = s.at(op::WORKGROUP, u, grid, at);
                    s.store(p, four);
                    continue;
                }
                // Signed bytes in a table of pairs, numbers without a sign in the others.
                let over = if form.quads == Quads::Pairs { 128 } else { 0 };
                let four = if over > 0 { s.op(op::BITWISE_XOR, u, &[four, flip]) } else { four };
                let back = maker.pair(s, -1024.0 - over as f32);
                let two = maker.above(s, four).map(|two| { let two = s.op(op::F_ADD, h2, &[two, back]); s.bitcast(u, two) });
                // Of two weights an entry the upper halves are nothing.
                let two = if over > 0 { two.map(|v| maker.and(s, v, 0xffff)) } else { two };
                let two = s.op(op::COMPOSITE_CONSTRUCT, u2, &two);
                let p = s.at(op::WORKGROUP, u2, grid, at);
                s.store(p, two);
            }
            s.barrier();
        }
    }

    /// The first half-block of the thread's part, and the one behind its last.
    fn own_part(&self, s: &mut Spv) -> (u32, u32) {
        let Ground { by: Cutting { parts, stretches, .. }, cols, u, gz, part, .. } = *self;
        let (halves_of, c1) = (cols / HALF as u32, s.cu(1));
        let n = s.cu(parts);
        let first = s.imul(gz, n);
        let part = s.iadd(first, part);
        let behind = s.iadd(part, c1);
        let (all, n) = (s.cu(halves_of), s.cu(stretches * parts));
        let [a, b] = [part, behind].map(|i| { let v = s.imul(i, all); let v = s.udiv(v, n); one_of(s, u, v) });
        (a, b)
    }

    /// What the parts have of tile `q`'s positions from `from` on, `some` of them, [part][position][row] in the workgroup's memory, added up and left.
    fn add_up(&self, s: &mut Spv, q: u32, from: u32, some: u32) {
        let Ground { by: Cutting { tiles, parts, stretches, .. }, rows, threads, u, f, f4, tid, gx, gy, gz, count: count_, y, .. } = *self;
        let (team, c4) = (self.by.rows(), s.cu(4));
        let fours = team / 4;
        s.barrier();
        for k in 0..(some * fours).div_ceil(threads) {
            let v = { let o = s.cu(k * threads); s.iadd(tid, o) };
            let (position, four) = { let n = s.cu(fours); (s.udiv(v, n), s.umod(v, n)) };
            let place = { let n = s.cu(16 * tiles); let at = s.imul(gy, n); let o = s.cu(16 * q + from); let at = s.iadd(at, o); s.iadd(at, position) };
            let row4 = { let n = s.cu(fours); let at = s.imul(gx, n); s.iadd(at, four) };
            let there = { let (all, rows4) = (s.cu(some * fours), s.cu(rows / 4)); let (a, b, c) = (s.ult(v, all), s.ult(place, count_), s.ult(row4, rows4)); let a = s.and(a, b); s.and(a, c) };
            s.when(there, |s| {
                let of: Vec<u32> = (0..4)
                    .map(|c| {
                        let mut sum = 0;
                        for p in 0..parts {
                            let at = { let o = s.cu(p * some); let at = s.iadd(position, o); let n = s.cu(team); let at = s.imul(at, n); let row = s.imul(four, c4); let at = s.iadd(at, row); let c = s.cu(c); s.iadd(at, c) };
                            let p_ = self.cell(s, at);
                            let v = s.load(u, p_);
                            let v = s.bitcast(f, v);
                            sum = if p == 0 { v } else { s.fadd(sum, v) };
                        }
                        sum
                    })
                    .collect();
                let v = s.op(op::COMPOSITE_CONSTRUCT, f4, &of);
                let at = { let n = s.cu(stretches); let at = s.imul(place, n); let at = s.iadd(at, gz); let n = s.cu(rows / 4); let at = s.imul(at, n); s.iadd(at, row4) };
                let p = s.at(op::STORAGE_BUFFER, f4, y, at);
                s.store(p, v);
            });
        }
        s.barrier();
    }
}

/// The walk on a card whose threads have both factors twice (`lay::Lay::Whole`), in subgroups of 32.
fn walk(mut s: Spv, weights: Weights, on: &Ground) -> Vec<u32> {
    let Ground { form, by, cols, u, f, h, h2, u2, u4, ma, mb, mc, zero, zc, w, single, x, lane, gy, part, row, slab, place, grid, .. } = *on;
    let Cutting { tiles, parts, .. } = by;
    let team = by.rows();
    let (half_words, block_words) = (form.half() as u32, form.block() as u32);
    let [c1, c2, c4, c16] = [1, 2, 4, 16].map(|v| s.cu(v));
    let open = on.open(&mut s);
    // The words of a half-block, vec4s, single ones and its block's; and what makes weights of them.
    let vecs: Vec<u32> = (0..form.vecs).map(|_| s.local(u4)).collect();
    let words: Vec<u32> = (0..form.words).map(|_| s.local(u)).collect();
    let shared: Vec<u32> = (0..form.shared).map(|_| s.local(u)).collect();
    let own = vecs.iter().flat_map(|&v| (0..4).map(move |part| (v, Some(part)))).chain(words.iter().map(|&v| (v, None))).collect();
    let mut maker = Maker { form, own, shared: shared.clone(), upper: 0, quarter: vec![], grid, f, h, h2, u, u2, u4 };
    on.fill(&mut s, &maker);
    let (begins, ends) = on.own_part(&mut s);
    let (g, column) = (s.udiv(lane, c16), s.umod(lane, c16));
    let other = s.op(op::BITWISE_XOR, u, &[column, c1]);
    // Where the inputs of the thread's position of each tile begin, and those of its neighbour.
    let xs: Vec<[u32; 2]> = (0..tiles)
        .map(|q| {
            let n = s.cu(tiles);
            let tile = s.imul(gy, n);
            let q = s.cu(q);
            let tile = s.iadd(tile, q);
            let size = s.cu(cols / 8 * 16);
            let at = s.imul(tile, size);
            [s.iadd(at, column), s.iadd(at, other)]
        })
        .collect();
    // Of each tile, for the thread's position and its neighbour's: the inputs of a line of 16 weights, the sums of a half-block, and those of all before it.
    let taken: Vec<[[u32; 2]; 2]> = (0..tiles).map(|_| [0; 2].map(|_| [0; 2].map(|_| s.local(u4)))).collect();
    let made: Vec<[u32; 2]> = (0..tiles).map(|_| [0; 2].map(|_| { let v = s.local(mc); s.store(v, zc); v })).collect();
    let all: Vec<[[u32; 8]; 2]> = (0..tiles).map(|_| [0; 2].map(|_| [0; 8].map(|_| { let v = s.local(f); s.store(v, zero); v }))).collect();
    // The words of half-block `b`, asked for.
    let ask = |s: &mut Spv, b: u32| {
        let (block, half) = (s.udiv(b, c2), s.umod(b, c2));
        let size = s.cu(16 * block_words);
        let block = s.imul(block, size);
        let size = s.cu(16 * half_words);
        let half = s.imul(half, size);
        let block = s.iadd(slab, block);
        let near = s.iadd(block, half);
        let near_ = s.iadd(near, place);
        for (k, &var) in vecs.iter().enumerate() {
            let o = s.cu(ROWS as u32 * k as u32);
            let at = s.iadd(near_, o);
            let p = s.at(op::STORAGE_BUFFER, u4, w, at);
            let v = s.load(u4, p);
            s.store(var, v);
        }
        let single_at = |s: &mut Spv, from: u32, word: u32| {
            let of = s.imul(from, c4);
            let of = s.iadd(of, place);
            let o = s.cu(ROWS as u32 * word);
            let at = s.iadd(of, o);
            let p = s.at(op::STORAGE_BUFFER, u, single, at);
            s.load(u, p)
        };
        for (k, &var) in words.iter().enumerate() {
            let v = single_at(s, near, (4 * form.vecs + k) as u32);
            s.store(var, v);
        }
        for (k, &var) in shared.iter().enumerate() {
            let v = single_at(s, block, 2 * half_words + k as u32);
            s.store(var, v);
        }
    };
    // Each half of the subgroup makes the sums of the rows 2 j + g of the left factor alone, and the units read each from the half's own threads: the others need
    // not have theirs.
    let needed = { let odd = s.umod(column, c2); s.ieq(odd, g) };
    // Where the inputs of half-block `b` begin; and those of a line of it, asked for.
    let bases = |s: &mut Spv, b: u32| -> Vec<[u32; 2]> {
        let size = s.cu(256);
        let of = s.imul(b, size);
        xs.iter().map(|at| at.map(|at| s.iadd(at, of))).collect()
    };
    let fetch = |s: &mut Spv, bases: &[[u32; 2]], line: u32| {
        s.when(needed, |s| {
            for (at, vars) in bases.iter().zip(&taken) {
                for (at, vars) in at.iter().zip(vars) {
                    for (e, &var) in vars.iter().enumerate() {
                        let o = s.cu(32 * line + 16 * e as u32);
                        let at = s.iadd(*at, o);
                        let p = s.at(op::STORAGE_BUFFER, u4, x, at);
                        let v = s.load(u4, p);
                        s.store(var, v);
                    }
                }
            }
        });
    };
    let scale = [0; 3].map(|_| s.local(h2));
    ask(&mut s, begins);
    let first = bases(&mut s, begins);
    fetch(&mut s, &first, 0);
    s.range(begins, ends, c1, |s, b| {
        let upper = s.umod(b, c2);
        maker.upper = s.ieq(upper, c1);
        let (own, behind) = (bases(s, b), s.iadd(b, c1));
        let more = s.ult(behind, ends);
        let d = if whole_numbers(&form) { maker.d(s) } else { s.cf(1.0 / 256.0) };
        for line in 0..8usize {
            s.when(open, |s| {
                // The scale of a group of 32 serves two lines.
                if 16 * line % form.group == 0 {
                    let new = maker.scale(s, weights, 16 * line / form.group);
                    for (&var, v) in scale.iter().zip([Some(new.a), Some(new.from_flipped), new.less]) {
                        if let Some(v) = v {
                            s.store(var, v);
                        }
                    }
                }
                let [a, from_flipped, less] = scale.map(|var| s.load(h2, var));
                let now = Scale { a, from_flipped, less: form.dmin.map(|_| less) };
                let mut numbers = vec![];
                for k in 0..4 {
                    for two in maker.quad(s, 4 * line + k, &now) {
                        numbers.extend([0, 1].map(|c| s.op(op::COMPOSITE_EXTRACT, h, &[two, c])));
                    }
                }
                let right = lay::factor(s, mb, g, &numbers);
                for (vars, &sum) in taken.iter().flatten().zip(made.iter().flatten()) {
                    let mut numbers = vec![];
                    for &var in vars {
                        let v = s.load(u4, var);
                        for e in 0..4 {
                            let word = s.op(op::COMPOSITE_EXTRACT, u, &[v, e]);
                            let two = s.bitcast(h2, word);
                            numbers.extend([0, 1].map(|c| s.op(op::COMPOSITE_EXTRACT, h, &[two, c])));
                        }
                    }
                    let left = lay::factor(s, ma, g, &numbers);
                    let before = s.load(mc, sum);
                    let v = s.mma(mc, left, right, before, 0);
                    s.store(sum, v);
                }
                if line < 7 {
                    fetch(s, &own, line as u32 + 1);
                }
            });
        }
        s.when(more, |s| {
            ask(s, behind);
            let next = bases(s, behind);
            fetch(s, &next, 0);
        });
        for (&sum, all) in made.iter().flatten().zip(all.iter().flatten()) {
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
    // The parts' sums through workgroup memory, whose table is done with: so many positions at a time as it has room for.
    let some = (1..=16u32).rev().find(|n| 16 % n == 0 && n % 2 == 0 && parts * team * n <= ROOM).expect("room for two positions");
    s.barrier();
    for (q, from) in (0..tiles).flat_map(|q| (0..16 / some).map(move |k| (q, k * some))) {
        for (e, all) in all[q as usize].iter().enumerate() {
            for j in from / 2..(from + some) / 2 {
                // Position 2 j + g of the tile, or its neighbour's.
                let position = { let twice = s.cu(2 * (j - from / 2)); let p = s.iadd(twice, g); if e == 1 { s.op(op::BITWISE_XOR, u, &[p, c1]) } else { p } };
                let at = { let n = s.cu(some); let at = s.imul(part, n); s.iadd(at, position) };
                let at = { let n = s.cu(team); let at = s.imul(at, n); s.iadd(at, row) };
                let v = s.load(f, all[j as usize]);
                let v = s.bitcast(u, v);
                let p = on.cell(&mut s, at);
                s.store(p, v);
            }
        }
        on.add_up(&mut s, q, from, some);
    }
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

    /// Every packing's product near the sums of the rounded inputs, and a position's bits the same in runs of any length.
    #[test]
    fn own_rows_on_the_units() {
        let Some(gpu) = Gpu::of_a_test().filter(fits) else { return };
        let (rows, cols) = (512, 768);
        for w in ALL.into_iter().filter(|w| units::takes(*w)) {
            let (laid, table) = (lay(w, rows, cols, &made(w, rows, cols, 5)), table(w));
            let table = if table.is_empty() { vec![0; 4] } else { table };
            let mut whole: Vec<([u32; 2], Vec<u32>)> = vec![];
            for (count, cut) in [(13usize, "1x2x2x1"), (16, "1x2x2x1"), (16, "1x4x1x1"), (16, "1x2x1x3"), (30, "2x2x2x1")] {
                let cut: Cutting = cut.parse().unwrap();
                let leaves = cut.stretches as usize;
                let pos = || Pos { count: count as u32, ..Default::default() };
                let mut halves = Room::new(pos(), [floats(&numbers(6, 32 * cols, 1.0)[..count * cols]), vec![0; count.next_multiple_of(16) * cols / 2]]);
                halves.twin(&halve(cols, false), tiled_groups(cols, count));
                let room = Room::new(pos(), [laid.clone(), halves.0[2].clone(), vec![0; count * leaves * rows], table.clone()]);
                let (kernel, groups) = (kernel(w, rows, cols, cut), cut.groups(rows, count));
                let (mut twin, mut card) = (room.clone(), room.clone());
                twin.twin(&kernel, groups);
                card.card(&gpu, &kernel, groups);
                let sums = |room: &Room| -> Vec<f32> { let y = room.f32s(3); (0..count * rows).map(|i| (0..leaves).map(|l| y[(i / rows * leaves + l) * rows + i % rows]).sum()).collect() };
                let (want, got) = (sums(&twin), sums(&card));
                let size = (want.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
                let far = got.iter().zip(&want).map(|(a, b)| (*a as f64 - *b as f64).abs()).fold(0.0, f64::max);
                assert!(size > 0.0 && far < 6e-3 * size, "{w} by {cut}, {count} positions: {far} off, of sums of {size}");
                eprintln!("{w} by {cut}, {count} positions: {:.2e} off at most", far / size);
                whole.push(([cut.parts, cut.stretches], card.0[3].clone()));
            }
            // A position's bits are the same in runs of any length, if the rows are cut the same way.
            let same = 13 * rows;
            assert!(whole.iter().all(|(cut, y)| whole.iter().all(|(other, z)| cut != other || cut[1] > 1 || y[..same] == z[..same])), "{w}: another length, other bits");
        }
    }
}
