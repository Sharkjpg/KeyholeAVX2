//! A long piece's products with both factors rounded to 16 bits, on AMD's matrix units (KEYHOLE_READ16=1; off unless set).
//!
//! **The arithmetic is not the engine's.** Every other product keeps 32 bits: a weight as the file has it, an input as the layer before made
//! it. Here a weight becomes the 16-bit float nearest to it (11 bits of it are kept) and so does an input; the units then add their products into
//! an f32. So what a prompt leaves behind, its keys, values and states, is a little off, and a reply written from it can differ. A written token's
//! own passes are as they were.
//!
//! The units multiply matrices of 16 x 16 16-bit floats, and a weight is decoded once for all of a workgroup's positions. A step of the kernel takes
//! one or two units of 32 weights: its codes become 16-bit floats in workgroup memory beside the positions' numbers, and each subgroup multiplies
//! its tiles of rows and positions. Sums stay in the units' own form until a row's end.
//!
//! Weights are held 256 times too large, so that a small one is no subnormal number, and the sums are divided at the end.

use super::{lay, op, Codes, Rows, Spv, LEVELS};

/// How a product is cut: a workgroup takes `rt` rows and `pt` positions, each of its subgroups `tr` x `tp` tiles of 16 x 16.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Form {
    pub rt: u32,
    pub pt: u32,
    pub tr: u32,
    pub tp: u32,
    /// Units of 32 weights a step: 1 or 2.
    pub units: u32,
    pub ahead: Ahead,
    /// The weights made in f32 and rounded once, where otherwise their scale is rounded first.
    pub fine: bool,
    /// x holds 16-bit floats, as `HALVE` lays them for these codes.
    pub halved: bool,
    /// Nearly exact: the codes whole, each number of x as two 16-bit floats, some 22 of its 24 bits, and the scales in f32 (`product_to`).
    pub twice: bool,
    /// The operands in workgroup memory [half of a line][row or position], as a subgroup's threads read them side by side, not a line's halves side by side.
    pub apart: bool,
}

/// How a step's numbers come while the one before is multiplied.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ahead {
    /// Read into registers; workgroup memory for one step, so two barriers a step.
    Held,
    /// Read into registers, workgroup memory for two steps.
    HeldTwo,
    /// Workgroup memory for two steps, the next one written there before this one is multiplied.
    Two,
}

/// "128x128x4x4/1b": the shape, the units a step, a letter for `Ahead` (a, b, c), an f for `fine` and an h for `halved`.
impl std::str::FromStr for Form {
    type Err = String;
    fn from_str(text: &str) -> Result<Form, String> {
        let bad = || format!("{text}: ROWSxPOSITIONSxTILESxTILES/UNITS and a, b or c, as 128x128x4x4/1b");
        let (shape, rest) = text.split_once('/').ok_or_else(bad)?;
        let n: Vec<u32> = shape.split('x').map(|n| n.parse().map_err(|_| bad())).collect::<Result<_, _>>()?;
        let [rt, pt, tr, tp] = n[..] else { return Err(bad()) };
        let mut rest = rest.chars();
        let units = rest.next().and_then(|c| c.to_digit(10)).filter(|n| [1, 2].contains(n)).ok_or_else(bad)?;
        let ahead = match rest.next() {
            Some('a') => Ahead::Held,
            Some('b') => Ahead::HeldTwo,
            Some('c') => Ahead::Two,
            _ => return Err(bad()),
        };
        let rest: String = rest.collect();
        let form = Form { rt, pt, tr, tp, units, ahead, fine: rest.contains('f'), halved: rest.contains('h'), twice: rest.contains('t'), apart: rest.contains('n') };
        if [rt, pt, tr, tp].contains(&0) || rt % (16 * tr) != 0 || pt % (16 * tp) != 0 || form.threads() > 1024 {
            return Err(format!("{text}: whole tiles of 16 and at most 1,024 threads"));
        }
        Ok(form)
    }
}

impl std::fmt::Display for Form {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let letter = match self.ahead {
            Ahead::Held => 'a',
            Ahead::HeldTwo => 'b',
            Ahead::Two => 'c',
        };
        write!(f, "{}x{}x{}x{}/{}{letter}{}{}{}{}", self.rt, self.pt, self.tr, self.tp, self.units, if self.fine { "f" } else { "" }, if self.halved { "h" } else { "" }, if self.twice { "t" } else { "" }, if self.apart { "n" } else { "" })
    }
}

impl Form {
    /// The threads of a workgroup.
    pub fn threads(&self) -> u32 {
        super::WAVE * (self.rt / (16 * self.tr)) * (self.pt / (16 * self.tp))
    }

    /// Its workgroup memory in bytes.
    pub fn memory(&self) -> u32 {
        let stages = if self.ahead == Ahead::Held { 1 } else { 2 };
        let more = if self.twice { stages * self.units * (72 * self.pt + 8 * self.rt) } else { 0 };
        stages * self.units * 64 * (self.rt + self.pt) + 1024 + more
    }

    /// Workgroups for `rows` rows as the engine dispatches a product: the positions one takes, then y and z.
    pub fn grid(&self, rows: usize) -> [u32; 3] {
        let tiles = rows.div_ceil(self.rt as usize);
        [self.pt, tiles.min(256) as u32, tiles.div_ceil(256) as u32]
    }
}

/// Whether KEYHOLE_READ16=1 asks for these kernels.
pub fn asked() -> bool {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| std::env::var("KEYHOLE_READ16").is_ok_and(|v| v == "1"))
}

/// Whether this process's card can take these kernels, `delta16`'s and `index16`'s: AMD's units, whose threads hold a matrix in one of the two orders that they are
/// written for (`lay`: the RX 7000 cards and the Radeon 780M to 890M in one, the RX 9000 cards in the other; results/cards.md, "Where a card's threads hold a matrix").
pub fn fits(gpu: &crate::gpu::Gpu) -> bool {
    gpu.mma && super::way().units == super::AMD && lay::lay().is_some()
}

/// Whether a long piece's products are rounded: asked for, on a card that can take the kernels (`fits`).
pub fn wanted() -> bool {
    asked() && super::way().units == super::AMD && lay::lay().is_some()
}

/// Whether they are asked for and left out because AMD's units here hold their matrices in an order that `lay` does not know.
pub fn refused() -> bool {
    asked() && super::way().units == super::AMD && lay::lay().is_none()
}

/// What a load says of KEYHOLE_READ16=1: that long prompts are read in 16 bits (`taken`), or why they are not. The app's page (app/host/status.mjs) and its
/// measurement (app/bench.mjs) read it.
pub fn said(taken: bool) -> &'static str {
    match (taken, refused()) {
        (true, _) => "  long prompts are read in 16 bits, faster (KEYHOLE_READ16=1)",
        (_, true) => "  KEYHOLE_READ16=1 is not taken, and prompts are read in 32 bits: this card's matrix units hold their numbers in an order that its kernels are not written for",
        _ => "  KEYHOLE_READ16=1 is not taken, and prompts are read in 32 bits: it is for Qwen4-35B-A3B and NemoChonk-Nano on the matrix units of AMD's RX 7000 and RX 9000 cards and of the Radeon 780M, 880M and 890M",
    }
}

fn named(variable: &str, usual: &str) -> Form {
    std::env::var(variable).unwrap_or(usual.into()).parse().unwrap_or_else(|e| panic!("{variable}: {e}"))
}

/// The form of a long piece's product of `rows` rows of `cols` weights in `codes`, where it is rounded: the fastest on an RX 7900 GRE.
pub fn form_for(codes: Codes, rows: usize, cols: usize) -> Option<Form> {
    (wanted() && codes != Codes::Iq4 && cols >= 256 && !left(codes, rows, cols)).then(|| named("KEYHOLE_READ16_FORM", usual_form(codes, rows, cols)))
}

/// `form_for`'s, unless KEYHOLE_READ16_FORM names another.
pub(super) fn usual_form(codes: Codes, rows: usize, cols: usize) -> &'static str {
    match (codes, cols) {
        (Codes::Q8, 8192..) if rows < 512 => "64x32x2x2/1a",
        (Codes::Q8, 2048..) => "128x128x4x4/2a",
        (Codes::Q8, _) => "128x128x8x4/1c",
        _ => "128x64x4x4/1a",
    }
}

/// The first layer that is rounded, KEYHOLE_READ16_FROM=N: those before it keep 32 bits. An error made in an early layer has every layer behind it to grow in: it
/// turns a token's experts where two are nearly tied, and with them what the tokens behind it find. From layer 14 on the exact engine's own values differ from one
/// division of the work to another by more than the rounding makes (some 5e-4 a layer), so more exact layers bring a read no nearer
/// (results/reading.md, "Prompts read in 16 bits").
pub fn first_layer() -> usize {
    std::env::var("KEYHOLE_READ16_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(14)
}

/// A long piece's kernel of a product in 16 bits, as mma::long_in gives the exact one, where it has one (`form_for`).
pub fn long(codes: Codes, rows: usize, cols: usize, row: usize, at: usize, turned: bool) -> Option<super::floats::Kernel> {
    let form = form_for(codes, rows, cols)?;
    Some(((lying(marker(codes, rows, cols, row, at, form), turned), vec![]), form.grid(rows)))
}

/// The kernel of a product in the first layers, those that a 16-bit read keeps as good as exact, where the exact one is slow: each number of its input as two
/// 16-bit floats and its codes whole (`Form::twice`), as near to the true sums as f32 is (1.5e-8 of the sum of the sizes for 1.0e-8), not
/// its bits. The other products are as fast in f32. KEYHOLE_READ16_NEAR=0: the exact kernels.
pub fn near(codes: Codes, rows: usize, cols: usize, row: usize, at: usize, turned: bool) -> Option<super::floats::Kernel> {
    let form = match (codes, rows, cols) {
        (Codes::Q8, 512.., 4096) => "128x128x4x4/1atn",
        (Codes::Q8, ..512, 8192) => "64x64x2x4/1atn",
        (Codes::Q6k, 512.., 256) => "64x64x4x2/1atn",
        _ => return None,
    };
    if !wanted() || std::env::var("KEYHOLE_READ16_NEAR").is_ok_and(|v| v == "0") {
        return None;
    }
    let form: Form = form.parse().expect("a form");
    Some(((lying(marker(codes, rows, cols, row, at, form), turned), vec![]), form.grid(rows)))
}

/// Whether a product stays in 32 bits: KEYHOLE_READ16_EXACT names packings ("Q5k") or products ("Q8:2048x4096") that do, to find where a read's drift comes from.
fn left(codes: Codes, rows: usize, cols: usize) -> bool {
    let list = std::env::var("KEYHOLE_READ16_EXACT").unwrap_or_default();
    list.split(',').any(|w| w == format!("{codes:?}") || w == format!("{codes:?}:{rows}x{cols}"))
}

/// The form of the same product where its input is there as 16-bit floats by tiles (`HALVE` with TILED = 1); KEYHOLE_READ16_HALVED=0: none.
/// None of IQ4_XS: a layer's inputs are laid once for all its products, in the order of the other codes, and its tables want another.
/// us for 1,280 positions on an RX 7900 GRE (`kbench nemo sixteen`), of the forms before, whose inputs lay a position behind the other, and of this one:
///
/// | | Q5_K, 12,288 x 2,048 | Q8_0, 2,048 x 4,096 | 9,216 x 2,048 | 1,024 x 2,048 |
/// |---|---|---|---|---|
/// | 128x128, workgroup memory | 1,055 | 394 | 867 | 113 |
/// | 64x32, by lines | 1,311 | 414 | 938 | 121 |
/// | 64x64, by tiles | 941 | 328 | 757 | 88 |
fn halved_form(codes: Codes, rows: usize, cols: usize) -> Option<&'static str> {
    // The mixers' products, of few rows or few columns, have a way of their own (`mixer`).
    let none = matches!(codes, Codes::Iq4 | Codes::Iq4xs) || rows < 512 || cols < 2048 || std::env::var("KEYHOLE_READ16_HALVED").is_ok_and(|v| v == "0");
    (!none).then_some(match (lay::threads(), codes) {
        (32, _) => "d64x64x4x2/1l4ht",
        // By what AMD's compiler makes of them for an RX 9070: 256 registers and more in memory for a subgroup with all 64 positions in Q8_0 and Q6_K, 230 and 247 for these two.
        (_, Codes::Q4k | Codes::Q5k) => "d64x64x4x4/1l4ht",
        _ => "d64x32x4x2/1l4ht",
    })
}

/// Workgroups of a form for `rows` rows as a job has them: the positions one takes, then y and z.
fn grid_of(form: &str, rows: usize) -> [u32; 3] {
    let of = match form.strip_prefix('d') {
        Some(form) => form.parse::<Lines>().map(|l| (l.rt, l.pt)),
        None => form.parse::<Form>().map(|f| (f.rt, f.pt)),
    };
    let (rt, pt) = of.unwrap_or_else(|e| panic!("{e}"));
    let tiles = rows.div_ceil(rt as usize);
    [pt, tiles.min(256) as u32, tiles.div_ceil(256) as u32]
}

/// Of a `marker` whose kernel takes f32 inputs, the one of the same product that takes them as 16-bit floats, and its grid.
pub fn halved_marker(source: &str) -> Option<(String, [u32; 3])> {
    let v: Vec<&str> = source.strip_prefix(MARKER)?.split(' ').collect();
    let (codes, rows, blocks) = (super::codes_named(v[0])?, v.get(1)?.parse().ok()?, v.get(2)?.parse::<usize>().ok()?);
    if v.get(5)?.contains(['h', 't']) {
        return None;
    }
    let form = halved_form(codes, rows, 32 * blocks)?;
    let grid = grid_of(form, rows);
    let words: Vec<&str> = v[..5].iter().copied().chain([form]).chain(v[6..].iter().copied()).collect();
    Some((format!("{MARKER}{}", words.join(" ")), grid))
}

/// A long piece's mixer with 16-bit floats between its kernels: the down product (Q8_0's alone) in `PARTS` parts of its columns, then the up product in
/// `codes` with the output, each as a marker with its grid. KEYHOLE_READ16_MIXER=0: none; =DOWNFORM,UPFORM: others.
pub fn mixer(codes: Codes, d: usize, low: usize, inject: usize) -> Option<[(String, [u32; 3]); 2]> {
    let forms = std::env::var("KEYHOLE_READ16_MIXER").unwrap_or("64x64x2x4/1ahn,128x64x4x4/1ah".into());
    if !wanted() || forms == "0" || codes == Codes::Iq4 || !d.is_multiple_of(256) {
        return None;
    }
    let (down, up) = forms.split_once(',').expect("KEYHOLE_READ16_MIXER=DOWNFORM,UPFORM");
    let rows = low + inject;
    if left(Codes::Q8, rows, 4 * d) || left(codes, 4 * d, low) {
        return None;
    }
    let [mut one, two] = [grid_of(down, rows), grid_of(up, 4 * d)];
    one[2] = PARTS;
    Some([(format!("{MARKER}{:?} {rows} {} {rows} 0 {down} parts{PARTS}", Codes::Q8, 4 * d / 32), one), (format!("{MARKER}{codes:?} {} {} {} 0 {up} {MIXED}", 4 * d, low / 32, 4 * d), two)])
}

/// The parts of the mixers' down product (`Out::Parts`).
pub const PARTS: u32 = 2;

/// Whether the experts by expert are rounded too: KEYHOLE_READ16_EXPERTS=0 leaves them as they are.
pub fn experts() -> bool {
    wanted() && std::env::var("KEYHOLE_READ16_EXPERTS").map_or(true, |v| v != "0")
}

/// Whether the CPU's experts of a layer that is rounded are too (kquants/whole.rs): KEYHOLE_READ16_CPU=0 leaves them in 32 bits.
pub fn on_cpu() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("KEYHOLE_READ16_CPU").map_or(true, |v| v != "0"))
}

/// The forms of the experts by expert: gate's and up's, which take h′ a position behind the other, and down's, whose inputs gate and up leave by tiles.
pub fn many() -> [Lines; 2] {
    let of = |variable: &str, usual: &str| std::env::var(variable).unwrap_or(usual.into()).parse().unwrap_or_else(|e| panic!("{variable}: {e}"));
    // One subgroup of 64 threads has too few registers for 64 pairs in Q8_0.
    [of("KEYHOLE_READ16_GATE", "64x48x4x3/1l8h"), of("KEYHOLE_READ16_DOWN", if lay::threads() == 32 { "64x64x4x2/1l8ht" } else { "64x32x4x2/1l8ht" })]
}

/// The columns of the experts by expert, `many`'s, four words each: where the expert begins in the weights, the first of the column's inputs, its pairs, `column` at
/// most, and the first of its outputs. `experts`: where each begins, and its pairs. Pairs and their outputs follow each other, an expert's activations lie from a
/// whole tile of 16 places on: gate and up go from the pairs to those places, `down` from there to the pairs.
pub fn columns(experts: &[(u32, usize)], column: usize, down: bool) -> Vec<u32> {
    let (mut columns, mut first, mut held) = (vec![], 0, 0);
    for &(at, pairs) in experts {
        for start in (0..pairs).step_by(column) {
            let (pair, place) = ((first + start) as u32, (held + start) as u32);
            let (from, to) = if down { (place, pair) } else { (pair, place) };
            columns.extend([at, from, (pairs - start).min(column) as u32, to]);
        }
        first += pairs;
        held += pairs.next_multiple_of(16);
    }
    columns
}

/// What a layer in 16 bits costs each side, in ms, for the balance of its experts (`Qwen4::scratch_choice`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Costs {
    pub cpu_expert: f64, // the CPU's whole 16-bit numbers: an expert of UD-IQ4_XS's bytes
    pub cpu_pair: f64,   // and each of its pairs
    pub gpu_pair: f64,   // a pair of the experts by expert on the GPU
    pub up: [f64; 2],    // the other piece's layer up to its picks, a position: a linear attention's layer, a sparse attention's
    pub laid: f64,       // an expert the scratch takes, besides its pairs
    pub beside: f64,     // what the CPU does besides its experts, a position
}

/// The reference PC's; KEYHOLE_READ16_COSTS=CPU_EXPERT,CPU_PAIR,GPU_PAIR,UP,UP_SPARSE,LAID,BESIDE: others.
pub fn costs() -> Costs {
    let n: Vec<f64> = std::env::var("KEYHOLE_READ16_COSTS").ok().map_or(vec![], |v| v.split(',').filter_map(|n| n.trim().parse().ok()).collect());
    match n[..] {
        [cpu_expert, cpu_pair, gpu_pair, up, sparse, laid, beside] => Costs { cpu_expert, cpu_pair, gpu_pair, up: [up, sparse], laid, beside },
        _ => Costs { cpu_expert: 0.0335, cpu_pair: 0.005, gpu_pair: 0.0002, up: [0.0027, 0.0045], laid: 0.01, beside: 0.001 },
    }
}

/// What the kernel maker takes for `product` of a run (`from_marker`).
pub const MARKER: &str = "mma half ";

pub fn marker(codes: Codes, rows: usize, cols: usize, row: usize, at: usize, form: Form) -> String {
    format!("{MARKER}{codes:?} {rows} {} {row} {at} {form}", cols / 32)
}

/// A `marker` for a matrix that lies turned, or not.
pub fn lying(marker: String, turned: bool) -> String {
    if turned { marker + " turned" } else { marker }
}

/// Whether a `marker`'s kernel takes its inputs by tiles, in subgroups of `lay::threads`, given what stands behind MARKER.
pub fn by_tiles(rest: &str) -> bool {
    rest.split(' ').any(|w| w.trim_start_matches('d').parse::<Lines>().is_ok_and(|form| form.tiled))
}

/// A `marker`'s kernel, in the subgroups that the layout of its inputs asks for (`by_tiles`).
pub fn kernel(gpu: &crate::gpu::Gpu, source: &str) -> Option<wgpu::ComputePipeline> {
    let rest = source.strip_prefix(MARKER)?;
    let words = from_marker(rest)?;
    let threads = if by_tiles(rest) && lay::threads() == 32 { 32 } else { 0 };
    Some(crate::reel::in_subgroups_of(threads, || gpu.spirv_kernel(&words, super::uniforms(source))))
}

/// The words of a `marker`'s kernel, given what stands behind MARKER.
pub fn from_marker(rest: &str) -> Option<Vec<u32>> {
    let v: Vec<&str> = rest.split(' ').collect();
    let n = |i: usize| v.get(i).and_then(|t| t.parse::<u32>().ok());
    if v[0] == "pairs" {
        let by = Rows::Pairs { at: n(4)?, x: v.contains(&"x"), y: v.contains(&"y") };
        let out = if v.contains(&"hidden") { Out::Hidden { tables: v.contains(&"tables") } } else { Out::Floats };
        return Some(direct_to(n(2)?, n(3)?, v.get(5)?.parse().ok()?, Packing::named(v[1])?, by, false, out));
    }
    if v[0] == "bf16" {
        return Some(bf16(n(1)?, n(2)?, n(3)?, 1, v.get(4) == Some(&"wide")));
    }
    let packing = Packing::named(v[0])?;
    let (rows, blocks, row, at) = (n(1)?, n(2)?, n(3)?, n(4)?);
    let (form, more) = (v.get(5)?, &v[6..]);
    let out = match more.iter().find_map(|w| w.strip_prefix("parts")) {
        Some(parts) => Out::Parts(parts.parse().ok()?),
        None if more.contains(&MIXED) => Out::Mixed,
        None => Out::Floats,
    };
    let (by, turned) = (Rows::Run { row, at }, more.contains(&"turned"));
    Some(match form.strip_prefix('d') {
        Some(form) => direct_to(rows, blocks, form.parse().ok()?, packing, by, turned, out),
        None => product_to(rows, blocks, form.parse().ok()?, Codes::of_packing(packing)?, by, turned, out),
    })
}

/// A long piece's product of `rows` rows of `cols` bf16 weights, or f32 ones with `wide` (`bf16`), as the kernel maker takes it, and its grid.
pub fn bf16_marker(rows: usize, cols: usize, wide: bool) -> (String, [u32; 3]) {
    let tiles = 4; // of 16 positions: of 2 to 4, and of the columns whole or in parts, the fastest on an RX 7900 GRE
    (format!("{MARKER}bf16 {rows} {cols} {tiles}{}", if wide { " wide" } else { "" }), [16 * tiles, rows.div_ceil(64) as u32, 1])
}

/// What stands behind a `marker` of a mixer's up product with its output (`Out::Mixed`).
pub const MIXED: &str = "mixed";

/// How `direct_to`'s weights are stored: the units' `Codes`, and the packings of 2 and 3 bits that the experts alone have, as kquant_kernels::pack lays them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Packing {
    Q8,
    Iq4,
    Iq4xs,
    Q4k,
    Q5k,
    Q6k,
    /// Every block of 256's third bits of its codes (32 bytes) and their low two (64 bytes), then 16 bytes a block, its sixteen 6-bit scales and its d; a weight is
    /// d (sc - 32) (q - 4), q of 0 to 7.
    Q3k,
    /// Every block's sixteen 4-bit scales and minimums (16 bytes) and its codes (64 bytes), then the blocks' d and dmin, a word a block; a weight is d sc q - dmin m.
    Q2k,
    /// These five: codes that name entries of a grid of magnitudes (kquant_grids.rs), signs, and a scale for every 32 or 16 weights.
    Iq3s,
    Iq3xxs,
    Iq2xxs,
    Iq2xs,
    Iq2s,
    /// Every block's codes (128 bytes), IQ4_NL's way, then the units' exponent bytes, 8 a block: NemoChonk-Nano's experts as their makers released them
    /// (`nemo_kernels::products`). A code is one of sixteen levels (`MXFP4_LEVELS`), a unit's scale a power of two, so a weight is a 16-bit float as it is.
    Mxfp4,
}

/// The levels of MXFP4's codes, twice.
const MXFP4_LEVELS: [i32; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

impl Packing {
    /// Every packing by its name in a marker.
    fn named(name: &str) -> Option<Packing> {
        use Packing::*;
        [Q8, Iq4, Iq4xs, Q4k, Q5k, Q6k, Q3k, Q2k, Iq3s, Iq3xxs, Iq2xxs, Iq2xs, Iq2s, Mxfp4].into_iter().find(|p| format!("{p:?}") == name)
    }
}

/// The marker of a half of an expert by expert (`Rows::Pairs`), for columns of 64 pairs, the matrix `at` vec4 into the expert: from the pairs' own rows by
/// tiles of 16, the first matrix to `Out::Hidden`, for tables or not; the last (`tables` None) to the output rows that the pairs name.
pub fn pairs_marker(packing: Packing, rows: usize, cols: usize, at: usize, first: Option<bool>) -> String {
    let how = match first {
        Some(tables) => ["hidden", "hidden tables"][tables as usize],
        None => "y",
    };
    let form = if lay::threads() == 32 { "64x64x4x2/1l8hct" } else { "64x64x4x4/1l8hct" };
    format!("{MARKER}pairs {packing:?} {rows} {} {at} {form} {how}", cols / 32)
}

/// The marker of a dense product in `direct_to`'s form for so many positions a workgroup (32 or 64), its inputs laid by `halve`. us for 1,024 positions on an RX
/// 7900 GRE (`kbench nemo sixteen`), the tiles of rows side by side (c) and not, for 9,216 x 3,072 and for 3,072 x 4,096:
///
/// | | 64x32, 4 ahead | 64x64, 4 ahead | c | c, 8 ahead |
/// |---|---|---|---|---|
/// | Q8_0 | 1,031, 501 | 1,189, 676 | 1,238, 842 | 1,755, 1,322 |
/// | IQ4_XS | 1,136, 533 | 1,044, 661 | 876, 592 | 898, 559 |
/// | IQ3_XXS | 1,241, 600 | 1,090, 595 | 976, 604 | 965, 458 |
pub fn direct_marker(packing: Packing, rows: usize, cols: usize, row: usize, at: usize, positions: usize) -> String {
    // `products::groups` counts by `across` where a workgroup has 64 positions, and only there.
    let form = match (positions, packing, lay::threads()) {
        (32, _, 32) => "64x32x4x1/1l4ht",
        (32, _, _) => "64x32x4x2/1l4ht",
        (_, _, 32) => "64x64x4x2/1l8hct",
        (_, Packing::Iq4xs, _) => "64x64x4x4/1l4hct",
        _ => "64x64x4x4/1l8hct",
    };
    format!("{MARKER}{packing:?} {rows} {} {row} {at} d{form}", cols / 32)
}

impl From<Codes> for Packing {
    fn from(codes: Codes) -> Packing {
        match codes {
            Codes::Q8 => Packing::Q8,
            Codes::Iq4 => Packing::Iq4,
            Codes::Iq4xs => Packing::Iq4xs,
            Codes::Q4k => Packing::Q4k,
            Codes::Q5k => Packing::Q5k,
            Codes::Q6k => Packing::Q6k,
        }
    }
}

/// Vec4 of a block of 256 weights as VRAM holds it, without what lies behind all the blocks.
fn block_vec4s(codes: impl Into<Packing>) -> u32 {
    match codes.into() {
        Packing::Q4k => 9,
        Packing::Q5k => 11,
        Packing::Q6k => 13,
        Packing::Q3k | Packing::Iq3s | Packing::Iq3xxs => 6,
        Packing::Q2k => 5,
        Packing::Iq2xxs | Packing::Iq2xs | Packing::Iq2s => 4,
        _ => 0,
    }
}

/// The magnitudes that a packing's codes name, four a word, in the order of its codes: an entry of IQ3_S's or IQ3_XXS's is one word, of the others' two.
fn grid(codes: Packing) -> Option<Vec<u32>> {
    use crate::kquant_grids as g;
    use Packing as Codes;
    let halves = |grid: &[u64]| grid.iter().flat_map(|&e| [e as u32, (e >> 32) as u32]).collect();
    Some(match codes {
        Codes::Iq3s => g::IQ3S_GRID.to_vec(),
        Codes::Iq3xxs => g::IQ3XXS_GRID.to_vec(),
        Codes::Iq2xxs => halves(&g::IQ2XXS_GRID),
        Codes::Iq2xs => halves(&g::IQ2XS_GRID),
        Codes::Iq2s => halves(&g::IQ2S_GRID),
        _ => return None,
    })
}

/// The codes of an expert's matrix that `direct_to` has a kernel for, by its packing: the units' own and those of the experts of 2 and 3 bits.
pub fn expert(kind: crate::kquants::Kq) -> Option<Packing> {
    use crate::kquants::Kq;
    match kind {
        Kq::Q3k => Some(Packing::Q3k),
        Kq::Q2k => Some(Packing::Q2k),
        Kq::Iq3s => Some(Packing::Iq3s),
        Kq::Iq3xxs => Some(Packing::Iq3xxs),
        Kq::Iq2xxs => Some(Packing::Iq2xxs),
        Kq::Iq2xs => Some(Packing::Iq2xs),
        Kq::Iq2s => Some(Packing::Iq2s),
        _ => Codes::has(kind).then(|| Codes::of(kind).into()),
    }
}

/// What a thread reads of one chunk, 16 bytes of a row's codes, and holds until it decodes them.
#[derive(Clone, Copy)]
struct Chunk {
    low: u32,
    high: u32,
    head: u32,
    more: u32,
}

/// The product y = W x for `rows` rows of `blocks` units of 32 weights in `codes`, x and y in f32, on the bindings of the products' batch kernel
/// or of the experts by expert (`by`, as `super::product`'s). `turned`: the matrix lies as kquant_kernels::turn puts it.
pub fn product(rows: u32, blocks: u32, form: Form, codes: Codes, by: Rows, turned: bool) -> Vec<u32> {
    product_to(rows, blocks, form, codes, by, turned, Out::Floats)
}

/// `product` that writes `out`: floats, one of the columns' parts, or a mixer's output.
pub fn product_to(rows: u32, blocks: u32, form: Form, codes: Codes, by: Rows, turned: bool, out: Out) -> Vec<u32> {
    let Form { rt, pt, tr, tp, units, ahead, fine, halved, twice, apart } = form;
    assert!(!twice || !fine && !halved && matches!(out, Out::Floats | Out::Parts(_)), "{form}");
    let mixed = out == Out::Mixed;
    let parts = if let Out::Parts(n) = out { n } else { 1 };
    assert!(matches!(out, Out::Floats | Out::Parts(_) | Out::Mixed) && (!mixed || tr == 4) && blocks.is_multiple_of(8 * parts), "{form} with {out:?}");
    let wr = rt / (16 * tr);
    // `twice`: the lines of the positions' numbers a step, the scales of a row a step (Q6_K has one for 16 weights), and whether its codes begin from an offset.
    let has_min = twice && matches!(codes, Codes::Q4k | Codes::Q5k);
    let threads = form.threads();
    let k = 2 * units; // products of 16 weights a step
    let stages = if ahead == Ahead::Held { 1 } else { 2 };
    let tables = matches!(codes, Codes::Iq4 | Codes::Iq4xs);
    let cut = super::CUT.load(std::sync::atomic::Ordering::Relaxed); // timing only (`super::cut`)
    assert!(codes != Codes::Iq4, "IQ4_NL has no kernel in 16 bits");
    assert!(blocks.is_multiple_of(units) && (codes == Codes::Q8 || blocks.is_multiple_of(8)), "{blocks} units of 32 weights in {codes:?}");
    assert!(!turned || codes == Codes::Q5k, "a packing whose matrices do not turn");
    // Chunks of 16 bytes that a step takes of a row's codes, and a thread's share of them and of the positions' lines of 16 numbers.
    let chunks = match codes {
        Codes::Q8 => k,
        Codes::Iq4xs => units,
        _ => 2,
    };
    let (na, nb) = ((rt * chunks).div_ceil(threads), (pt * k).div_ceil(threads));
    let mut s = Spv::new([threads, 1, 1], &[op::FLOAT16, op::GROUP_NON_UNIFORM, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, i, f, h) = (s.u32t(), s.i32t(), s.f32t(), s.f16t());
    let h2 = s.ty(op::TYPE_VECTOR, &[h, 2]);
    let u3 = s.ty(op::TYPE_VECTOR, &[u, 3]);
    let u4 = s.ty(op::TYPE_VECTOR, &[u, 4]);
    let v4 = s.ty(op::TYPE_VECTOR, &[f, 4]);
    let (pp, columns) = match by {
        Rows::Run { .. } => (s.uniform4(0), 0),
        Rows::Expert { .. } | Rows::Pairs { .. } => (0, s.storage(0, u4, 16)),
    };
    let w = s.storage(1, u4, 16);
    let x = s.storage(2, if halved { u4 } else { v4 }, 16);
    let y = if mixed { s.storage(3, u4, 16) } else { s.storage(3, f, 4) };
    let xrow = match by {
        Rows::Run { .. } => 0,
        Rows::Expert { .. } | Rows::Pairs { .. } => s.storage(4, u, 4),
    };
    let mix = mixed.then(|| [4, 5].map(|binding| s.storage(binding, u4, 16)));
    let group = s.builtin(u3, op::WORKGROUP_ID);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let wave = s.builtin(u, op::SUBGROUP_ID);
    let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
    // Workgroup memory: [stage][16 weights of a step][row, or position][two vec4 of 16-bit floats, two a word].
    let lines_b = if twice { 2 * k } else { k };
    let folds = if codes == Codes::Q6k { k } else { units };
    // The ending's sums go into the larger of the two.
    let (size_a, size_b) = (stages * k * rt * 2, stages * lines_b * pt * 2);
    let aq = s.shared(u4, if size_a >= size_b { size_a.max(ends(rt, pt, tp)) } else { size_a });
    let bq = s.shared(u4, if size_a >= size_b { size_b } else { size_b.max(ends(rt, pt, tp)) });
    let lds = if size_a >= size_b { aq } else { bq };
    // `twice`: [stage][scale of a row][rows 4 j + g of a tile at vec4 g, number j]: the scales, and the offsets; [stage][line][position]: a line's sum.
    let sq = if twice { s.shared(u4, stages * folds * rt / 4) } else { 0 };
    let (mq, xq) = if has_min { (s.shared(u4, stages * units * rt / 4), s.shared(f, stages * k * pt)) } else { (0, 0) };
    let (level, pairs) = if tables { (s.shared(u, 16), s.shared(u, 256)) } else { (0, 0) };
    let (ma, mb, mc) = (s.mat(h, op::USE_A), s.mat(h, op::USE_B), s.mat(f, op::USE_ACC));
    let zero = s.cf(0.0);
    let zc = s.fill(mc, zero);
    let [c0, c1, c2, c4, c6, c8, c16, c24, c32] = [0, 1, 2, 4, 6, 8, 16, 24, 32].map(|v| s.cu(v));
    let gx = s.op(op::COMPOSITE_EXTRACT, u, &[group, 0]);
    let gy = s.op(op::COMPOSITE_EXTRACT, u, &[group, 1]);
    let gz = s.op(op::COMPOSITE_EXTRACT, u, &[group, 2]);
    let c256 = s.cu(256);
    let over = s.imul(gz, c256);
    let tile = if parts > 1 { gy } else { s.iadd(gy, over) };
    let tiles = s.cu(rows.div_ceil(rt));
    let live = s.ult(tile, tiles);
    let held: Vec<Vec<u32>> = (0..tr).map(|_| (0..tp).map(|_| s.local(mc)).collect()).collect();
    let totals: Vec<Vec<[u32; 4]>> = (0..if twice { tr } else { 0 }).map(|_| (0..tp).map(|_| [0; 4].map(|_| s.local(f))).collect()).collect();
    let next_a: Vec<Chunk> = (0..na).map(|_| Chunk { low: s.local(u4), high: s.local(u4), head: s.local(u4), more: s.local(u) }).collect();
    let bt = if halved { u4 } else { v4 };
    let next_b: Vec<Vec<u32>> = (0..nb).map(|_| (0..if halved { 2 } else { 4 }).map(|_| s.local(bt)).collect()).collect();
    s.when(live, |s| {
        let pt_c = s.cu(pt);
        // A mixer's rows: each subgroup has the same 16 rows of the four streams.
        let each = s.cu(if mixed { rt / 4 } else { rt });
        let rbase = s.imul(tile, each);
        // The workgroup's positions: their first output row and how many, and the vec4 where the weights start.
        let (first, count, base) = match by {
            Rows::Run { .. } => (s.imul(gx, pt_c), s.field(pp, 1), c0),
            Rows::Expert { .. } | Rows::Pairs { .. } => {
                let (at, vec4) = match by {
                    Rows::Expert { at, vec4 } => (at, vec4),
                    Rows::Pairs { at, .. } => (at, true),
                    Rows::Run { .. } => unreachable!("a run has no columns"),
                };
                let p = s.at(op::STORAGE_BUFFER, u4, columns, gx);
                let column = s.load(u4, p);
                let [start, first, count] = [0, 1, 2].map(|e| s.op(op::COMPOSITE_EXTRACT, u, &[column, e]));
                let off = s.cu(at);
                let base = s.iadd(start, off);
                (first, count, if vec4 { base } else { s.udiv(base, c4) })
            }
        };
        let last_pos = s.op(op::I_SUB, u, &[count, c1]);
        let last_row = s.cu(rows - 1);
        let nb_c = s.cu(blocks / 8);
        let blocks_c = s.cu(blocks);
        // The workgroup's part of the columns: its first block of 256 weights and its first unit of 32 (0 where there are none).
        let part_at = if parts > 1 { let n = s.cu(blocks / 8 / parts); s.imul(gz, n) } else { c0 };
        let part_unit = s.imul(part_at, c8);
        let base_words = s.imul(base, c4);
        // k, which the compiler cannot know.
        let high_bits = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[count, c24]);
        let k_c = s.cu(k);
        let k_open = s.iadd(k_c, high_bits);
        if tables {
            let few = s.ult(tid, c16);
            s.when(few, |s| {
                let half_of = |s: &mut Spv, v: i32| s.cu(half_bits(v as f32));
                let mut value = half_of(s, LEVELS[15]);
                for (at, &v) in LEVELS.iter().enumerate().take(15) {
                    let c = s.cu(at as u32);
                    let is = s.ieq(tid, c);
                    let v = half_of(s, v);
                    value = s.select(u, is, v, value);
                }
                let p = s.at(op::WORKGROUP, u, level, tid);
                s.store(p, value);
            });
            s.barrier();
            for own in 0..256u32.div_ceil(threads) {
                let o = s.cu(own * threads);
                let at = s.iadd(tid, o);
                let inside = s.ult(at, c256);
                s.when(inside, |s| {
                    let low = s.op(op::BIT_FIELD_U_EXTRACT, u, &[at, c0, c4]);
                    let high = s.op(op::BIT_FIELD_U_EXTRACT, u, &[at, c4, c4]);
                    let (pl, ph) = (s.at(op::WORKGROUP, u, level, low), s.at(op::WORKGROUP, u, level, high));
                    let (vl, vh) = (s.load(u, pl), s.load(u, ph));
                    let vh = s.op(op::SHIFT_LEFT_LOGICAL, u, &[vh, c16]);
                    let both = s.op(op::BITWISE_OR, u, &[vl, vh]);
                    let p = s.at(op::WORKGROUP, u, pairs, at);
                    s.store(p, both);
                });
            }
        }
        for &v in held.iter().flatten() {
            s.store(v, zc);
        }
        for &v in totals.iter().flatten().flatten() {
            s.store(v, zero);
        }
        // Word `at` of the weights' buffer.
        let word = |s: &mut Spv, at: u32| -> u32 {
            let p = s.ptr(op::STORAGE_BUFFER, u);
            let (v, c) = (s.udiv(at, c4), s.umod(at, c4));
            let at = s.op(op::ACCESS_CHAIN, p, &[w, c0, v, c]);
            s.load(u, at)
        };
        let vec4_at = |s: &mut Spv, at: u32| -> u32 {
            let at = s.iadd(base, at);
            let p = s.at(op::STORAGE_BUFFER, u4, w, at);
            s.load(u4, p)
        };
        // `work` for the thread's n-th of `all` places, where there is one.
        let mine = |s: &mut Spv, n: u32, all: u32, work: &mut dyn FnMut(&mut Spv, u32)| {
            let o = s.cu(threads * n);
            let at = s.iadd(tid, o);
            if threads * (n + 1) <= all {
                return work(s, at);
            }
            let all = s.cu(all);
            let inside = s.ult(at, all);
            s.when(inside, |s| work(s, at));
        };
        // The number of unit `e` (0 or 1) of step `n` in its row. Q6_K's two share their bytes: units j and j + 2 of a block.
        let unit = |s: &mut Spv, n: u32, e: u32| -> u32 {
            if units == 1 {
                return if parts > 1 { s.iadd(n, part_unit) } else { n };
            }
            assert!(parts == 1 || codes == Codes::Q8, "parts of a step of two units");
            let n = if parts > 1 { let half = s.imul(part_at, c4); s.iadd(n, half) } else { n };
            if codes != Codes::Q6k {
                let two = s.imul(n, c2);
                let e = s.cu(e);
                return s.iadd(two, e);
            }
            // Step n: block n / 4, half n % 4 / 2, odd n % 2.
            let quarter = s.udiv(n, c2);
            let four = s.imul(quarter, c4);
            let odd = s.umod(n, c2);
            let e = s.cu(2 * e);
            let at = s.iadd(four, odd);
            s.iadd(at, e)
        };
        let row_of = |s: &mut Spv, row: u32| -> u32 {
            let row = if mixed {
                let c64 = s.cu(64);
                let (wave, within) = (s.udiv(row, c64), s.umod(row, c64));
                let (stream, within) = (s.udiv(within, c16), s.umod(within, c16));
                let size = s.cu(rows / 4);
                let stream = s.imul(stream, size);
                let over = s.imul(wave, c16);
                let at = s.iadd(stream, over);
                s.iadd(at, within)
            } else {
                row
            };
            let r = s.iadd(rbase, row);
            s.umin(r, last_row)
        };
        // Vec4 `e` of block `b8` of row `r` (a K-quant's).
        let cell = |s: &mut Spv, r: u32, b8: u32, e: u32| -> u32 {
            if turned {
                let c64 = s.cu(64);
                let of = s.udiv(r, c64);
                let within = s.umod(r, c64);
                let at = s.imul(of, nb_c);
                let at = s.iadd(at, b8);
                let size = s.cu(64 * block_vec4s(codes));
                let at = s.imul(at, size);
                let at = s.iadd(at, within);
                let e = s.imul(e, c64);
                return s.iadd(at, e);
            }
            let at = s.imul(r, nb_c);
            let at = s.iadd(at, b8);
            let size = s.cu(block_vec4s(codes));
            let at = s.imul(at, size);
            s.iadd(at, e)
        };
        // The words of step `n` that this thread decodes, asked of the memory.
        let fetch = |s: &mut Spv, n: u32| {
            for (own, into) in next_a.iter().enumerate().filter(|_| cut & super::CUT_WEIGHTS == 0) {
                mine(s, own as u32, rt * chunks, &mut |s, at| {
                    let chunks_c = s.cu(chunks);
                    let (row, c) = (s.udiv(at, chunks_c), s.umod(at, chunks_c));
                    let r = row_of(s, row);
                    match codes {
                        Codes::Q8 => {
                            // Chunk c: 16 weights, half c % 2 of unit c / 2 of the step.
                            let b = unit(s, n, 0);
                            let of = s.udiv(c, c2);
                            let b = s.iadd(b, of);
                            let place = s.imul(r, blocks_c);
                            let place = s.iadd(place, b);
                            let at = s.imul(place, c2);
                            let half = s.umod(c, c2);
                            let at = s.iadd(at, half);
                            let low = vec4_at(s, at);
                            s.store(into.low, low);
                            let scales = s.cu(rows * blocks * 8);
                            let two = s.udiv(place, c2);
                            let at = s.iadd(scales, two);
                            let at = s.iadd(at, base_words);
                            let scale = word(s, at);
                            s.store(into.more, scale);
                        }
                        Codes::Iq4 | Codes::Iq4xs => {
                            // Chunk c: unit c of the step whole.
                            let units_c = s.cu(units);
                            let b = s.imul(n, units_c);
                            let b = s.iadd(b, c);
                            let at = s.imul(r, blocks_c);
                            let at = s.iadd(at, b);
                            let low = vec4_at(s, at);
                            s.store(into.low, low);
                            let blk = s.imul(r, nb_c);
                            let b8 = s.udiv(b, c8);
                            let blk = s.iadd(blk, b8);
                            let tails = s.cu(rows * blocks);
                            let half = s.udiv(blk, c2);
                            let at = s.iadd(tails, half);
                            let head = vec4_at(s, at);
                            s.store(into.head, head);
                        }
                        Codes::Q4k | Codes::Q5k => {
                            // Chunk c: half c of the 32 bytes that units 2 g and 2 g + 1 of a block share.
                            let b = unit(s, n, 0);
                            let b8 = s.udiv(b, c8);
                            let j = s.umod(b, c8);
                            let g = s.udiv(j, c2);
                            let at = cell(s, r, b8, c0);
                            let head = vec4_at(s, at);
                            s.store(into.head, head);
                            if codes == Codes::Q5k {
                                let e = s.iadd(c1, c);
                                let at = cell(s, r, b8, e);
                                let high = vec4_at(s, at);
                                s.store(into.high, high);
                            }
                            let from = s.cu(if codes == Codes::Q5k { 3 } else { 1 });
                            let e = s.imul(g, c2);
                            let e = s.iadd(e, from);
                            let e = s.iadd(e, c);
                            let at = cell(s, r, b8, e);
                            let low = vec4_at(s, at);
                            s.store(into.low, low);
                        }
                        Codes::Q6k => {
                            let b = unit(s, n, 0);
                            let b8 = s.udiv(b, c8);
                            let j = s.umod(b, c8);
                            let half = s.udiv(j, c4);
                            let odd = s.umod(j, c2);
                            let e = s.imul(half, c4);
                            let o2 = s.imul(odd, c2);
                            let e = s.iadd(e, o2);
                            let e = s.iadd(e, c);
                            let at = cell(s, r, b8, e);
                            let low = vec4_at(s, at);
                            s.store(into.low, low);
                            let e = s.imul(half, c2);
                            let e = s.iadd(e, c8);
                            let e = s.iadd(e, c);
                            let at = cell(s, r, b8, e);
                            let high = vec4_at(s, at);
                            s.store(into.high, high);
                            let e = s.cu(12);
                            let at = cell(s, r, b8, e);
                            let head = vec4_at(s, at);
                            s.store(into.head, head);
                            // The block's d: a half of a word behind all the blocks; the half it is in the word's low bits.
                            let blk = s.imul(r, nb_c);
                            let blk = s.iadd(blk, b8);
                            let tails = s.cu(rows * (blocks / 8) * 52);
                            let two = s.udiv(blk, c2);
                            let at = s.iadd(tails, two);
                            let at = s.iadd(at, base_words);
                            let d = word(s, at);
                            s.store(into.more, d);
                        }
                    }
                });
            }
            for (own, into) in next_b.iter().enumerate().filter(|_| cut & super::CUT_LIMBS == 0) {
                mine(s, own as u32, pt * k, &mut |s, at| {
                    let (p, line) = (s.udiv(at, k_c), s.umod(at, k_c));
                    let p = s.umin(p, last_pos);
                    let p = match by {
                        Rows::Run { .. } => {
                            let p = s.iadd(first, p);
                            s.umin(p, last_pos)
                        }
                        Rows::Pairs { .. } => unreachable!("rows of `direct_to` alone"),
                        Rows::Expert { .. } => {
                            let at = s.iadd(first, p);
                            let at = s.at(op::STORAGE_BUFFER, u, xrow, at);
                            s.load(u, at)
                        }
                    };
                    let (u0, u1) = (unit(s, n, 0), unit(s, n, units - 1));
                    let second = s.ult(line, c2);
                    let b = s.select(u, second, u0, u1);
                    if halved {
                        // Two vec4 of eight numbers a line, as workgroup memory holds them.
                        let row2 = s.cu(blocks * 4);
                        let at = s.imul(p, row2);
                        let b = s.imul(b, c4);
                        let at = s.iadd(at, b);
                        let odd = s.umod(line, c2);
                        let odd = s.imul(odd, c2);
                        let at = s.iadd(at, odd);
                        for (e, &var) in into.iter().enumerate() {
                            let o = s.cu(e as u32);
                            let at = s.iadd(at, o);
                            let p = s.at(op::STORAGE_BUFFER, u4, x, at);
                            let v = s.load(u4, p);
                            s.store(var, v);
                        }
                        return;
                    }
                    let row4 = s.cu(blocks * 8);
                    let at = s.imul(p, row4);
                    let b = s.imul(b, c8);
                    let at = s.iadd(at, b);
                    let odd = s.umod(line, c2);
                    // The four vec4 of the line: a unit's first or last 16 numbers, or for the tables' codes numbers j and 16 + j.
                    let (stride, places) = if tables { (c2, [0, 1, 4, 5]) } else { (c4, [0, 1, 2, 3]) };
                    let over = s.imul(odd, stride);
                    let at = s.iadd(at, over);
                    for (&var, place) in into.iter().zip(places) {
                        let o = s.cu(place);
                        let at = s.iadd(at, o);
                        let p = s.at(op::STORAGE_BUFFER, v4, x, at);
                        let v = s.load(v4, p);
                        s.store(var, v);
                    }
                });
            }
        };
        // Eight words, 16 numbers, into line `line` of place `at` (a row, a position) of `to`, whose stage has `size` places a line.
        let put = |s: &mut Spv, (to, lines): (u32, u32), st: u32, line: u32, size: u32, at: u32, words: &[u32]| {
            let lines = s.cu(lines);
            let from = s.imul(st, lines);
            let from = s.iadd(from, line);
            let two = s.cu(size * 2);
            let from = s.imul(from, two);
            let at = if apart { at } else { s.imul(at, c2) };
            let from = s.iadd(from, at);
            for (e, four) in words.chunks(4).enumerate() {
                let v = s.op(op::COMPOSITE_CONSTRUCT, u4, four);
                let o = s.cu(e as u32 * if apart { size } else { 1 });
                let at = s.iadd(from, o);
                let p = s.at(op::WORKGROUP, u4, to, at);
                s.store(p, v);
            }
        };
        let packed = |s: &mut Spv, a: u32, b: u32| -> u32 {
            nearest(s, a, b)
        };
        // A scale and an offset (or none) as the weights' arithmetic takes them, 256 times as large.
        let factor = |s: &mut Spv, v: u32| -> u32 {
            let by = s.cf(256.0);
            let v = s.fmul(v, by);
            if fine {
                return v;
            }
            let v = s.op(op::F_CONVERT, h, &[v]);
            s.op(op::COMPOSITE_CONSTRUCT, h2, &[v, v])
        };
        // Two weights, codes `two` (a number of 0 to 255 in each half of a word) less `less`, as two 16-bit floats in a word.
        let weigh = |s: &mut Spv, two: u32, less: u32, a: u32, b: Option<u32>| -> u32 {
            if fine {
                let made = [0, 16].map(|o| {
                    let o = s.cu(o);
                    let q = s.op(op::BIT_FIELD_U_EXTRACT, u, &[two, o, c8]);
                    let q = s.op(op::CONVERT_U_TO_F, f, &[q]);
                    let q = if less == 0 { q } else { let l = s.cf(-(less as f32)); s.fadd(q, l) };
                    match b {
                        Some(b) => s.fma(q, a, b),
                        None => s.fmul(q, a),
                    }
                });
                return packed(s, made[0], made[1]);
            }
            // A number c below 1,024 in the low bits of 1,024's 16-bit float is 1,024 + c.
            let big = s.cu(0x6400_6400);
            let two = s.op(op::BITWISE_OR, u, &[two, big]);
            let two = s.bitcast(h2, two);
            let l = s.konst(op::CONSTANT, h, &[half_bits(-1024.0 - less as f32)]);
            let l = s.konst(op::CONSTANT_COMPOSITE, h2, &[l, l]);
            let q = s.op(op::F_ADD, h2, &[two, l]);
            if twice {
                return s.bitcast(u, q);
            }
            let v = match b {
                Some(b) => s.glsl(op::GLSL_FMA, h2, &[q, a, b]),
                None => s.op(op::F_MUL, h2, &[q, a]),
            };
            s.bitcast(u, v)
        };
        let halves = |s: &mut Spv, word: u32| -> [u32; 2] {
            let pair = s.bitcast(h2, word);
            [0, 1].map(|e| {
                let v = s.op(op::COMPOSITE_EXTRACT, h, &[pair, e]);
                s.op(op::F_CONVERT, f, &[v])
            })
        };
        // `twice`: number `v` of row `row`, the row's `fold`-th of the step, into `to` of stage `st`, 256 times as large (`ending` divides).
        let keep = |s: &mut Spv, to: u32, of: u32, st: u32, fold: u32, row: u32, v: u32| {
            let by = s.cf(256.0);
            let v = s.fmul(v, by);
            let v = s.bitcast(u, v);
            let of = s.cu(of);
            let at = s.imul(st, of);
            let at = s.iadd(at, fold);
            let size = s.cu(rt / 4);
            let at = s.imul(at, size);
            let (tile, within) = (s.udiv(row, c16), s.umod(row, c16));
            let (j, g) = (s.udiv(within, c4), s.umod(within, c4));
            let (j, g) = if lay::split() { (g, j) } else { (j, g) }; // four numbers a thread holds side by side
            let tile = s.imul(tile, c4);
            let at = s.iadd(at, tile);
            let at = s.iadd(at, g);
            let p = s.ptr(op::WORKGROUP, u);
            let p = s.op(op::ACCESS_CHAIN, p, &[to, at, j]);
            s.store(p, v);
        };
        // Step `n`'s numbers, read before, into stage `st` of workgroup memory.
        let stage = |s: &mut Spv, n: u32, st: u32| {
            for (own, from) in next_a.iter().enumerate().filter(|_| cut & super::CUT_WEIGHTS == 0) {
                mine(s, own as u32, rt * chunks, &mut |s, at| {
                    let chunks_c = s.cu(chunks);
                    let (row, c) = (s.udiv(at, chunks_c), s.umod(at, chunks_c));
                    let low = s.load(u4, from.low);
                    let lows: Vec<u32> = (0..4).map(|m| s.op(op::COMPOSITE_EXTRACT, u, &[low, m])).collect();
                    if tables {
                        let units_c = s.cu(units);
                        let b = s.imul(n, units_c);
                        let b = s.iadd(b, c);
                        let j = s.umod(b, c8);
                        let r = row_of(s, row);
                        let blk = s.imul(r, nb_c);
                        let b8 = s.udiv(b, c8);
                        let blk = s.iadd(blk, b8);
                        let odd = s.umod(blk, c2);
                        let odd = s.ieq(odd, c1);
                        let head = s.load(u4, from.head);
                        let of: Vec<u32> = (0..4).map(|m| s.op(op::COMPOSITE_EXTRACT, u, &[head, m])).collect();
                        let (one, two) = (s.select(u, odd, of[2], of[0]), s.select(u, odd, of[3], of[1]));
                        let [d, _] = halves(s, one);
                        let at = s.imul(j, c4);
                        let low = s.op(op::BIT_FIELD_U_EXTRACT, u, &[two, at, c4]);
                        let at = s.imul(j, c2);
                        let at = s.iadd(at, c16);
                        let top = s.op(op::BIT_FIELD_U_EXTRACT, u, &[one, at, c2]);
                        let top = s.op(op::SHIFT_LEFT_LOGICAL, u, &[top, c4]);
                        let ls = s.op(op::BITWISE_OR, u, &[low, top]);
                        let ls = s.op(op::CONVERT_U_TO_F, f, &[ls]);
                        let less = s.cf(-32.0);
                        let ls = s.fadd(ls, less);
                        let a = s.fmul(d, ls);
                        if twice {
                            keep(s, sq, folds, st, c, row, a);
                        }
                        let a = factor(s, a);
                        for half in 0..2u32 {
                            let words: Vec<u32> = (0..8)
                                .map(|e| {
                                    let byte = s.byte(lows[(half * 2 + e / 4) as usize], 8 * (e % 4));
                                    let p = s.at(op::WORKGROUP, u, pairs, byte);
                                    let pair = s.load(u, p);
                                    if twice {
                                        return pair;
                                    }
                                    if fine {
                                        let two = halves(s, pair).map(|v| s.fmul(v, a));
                                        return packed(s, two[0], two[1]);
                                    }
                                    let pair = s.bitcast(h2, pair);
                                    let v = s.op(op::F_MUL, h2, &[pair, a]);
                                    s.bitcast(u, v)
                                })
                                .collect();
                            let line = s.imul(c, c2);
                            let half = s.cu(half);
                            let line = s.iadd(line, half);
                            put(s, (aq, k), st, line, rt, row, &words);
                        }
                        return;
                    }
                    let even_mask = s.cu(0x00ff_00ff);
                    let split = |s: &mut Spv, word: u32| -> [u32; 2] {
                        let even = s.op(op::BITWISE_AND, u, &[word, even_mask]);
                        let odd = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[word, c8]);
                        [even, s.op(op::BITWISE_AND, u, &[odd, even_mask])]
                    };
                    if codes == Codes::Q8 {
                        let scale = s.load(u, from.more);
                        let [lo, hi] = halves(s, scale);
                        let b = unit(s, n, 0);
                        let of = s.udiv(c, c2);
                        let b = s.iadd(b, of);
                        let r = row_of(s, row);
                        let place = s.imul(r, blocks_c);
                        let place = s.iadd(place, b);
                        let odd = s.umod(place, c2);
                        let odd = s.ieq(odd, c1);
                        let d = s.select(f, odd, hi, lo);
                        if twice {
                            let half = s.umod(c, c2);
                            let first = s.ieq(half, c0);
                            let of = s.udiv(c, c2);
                            s.when(first, |s| keep(s, sq, folds, st, of, row, d));
                        }
                        let a = factor(s, d);
                        let flip = s.cu(0x8080_8080);
                        let words: Vec<u32> = lows
                            .iter()
                            .flat_map(|&word| {
                                let t = s.op(op::BITWISE_XOR, u, &[word, flip]);
                                split(s, t).map(|two| weigh(s, two, 128, a, None))
                            })
                            .collect();
                        put(s, (aq, k), st, c, rt, row, &words);
                        return;
                    }
                    let head = s.load(u4, from.head);
                    let heads: Vec<u32> = (0..4).map(|m| s.op(op::COMPOSITE_EXTRACT, u, &[head, m])).collect();
                    let highs: Vec<u32> = match codes {
                        Codes::Q4k => vec![],
                        _ => {
                            let high = s.load(u4, from.high);
                            (0..4).map(|m| s.op(op::COMPOSITE_EXTRACT, u, &[high, m])).collect()
                        }
                    };
                    for e in 0..units {
                        let b = unit(s, n, e);
                        let j = s.umod(b, c8);
                        // The unit's scale (and what its codes begin from), and its codes, a byte each.
                        let (a, b0, shift, top_shift, mask, less) = if codes == Codes::Q6k {
                            let word_d = s.load(u, from.more);
                            let [lo, hi] = halves(s, word_d);
                            let r = row_of(s, row);
                            let blk = s.imul(r, nb_c);
                            let b8 = s.udiv(b, c8);
                            let blk = s.iadd(blk, b8);
                            let odd = s.umod(blk, c2);
                            let odd = s.ieq(odd, c1);
                            let d = s.select(f, odd, hi, lo);
                            // Scale 2 j + c of the block's 16.
                            let at = s.imul(j, c2);
                            let at = s.iadd(at, c);
                            let of = s.udiv(at, c4);
                            let (is0, is1, is2) = (s.ieq(of, c0), s.ieq(of, c1), s.ieq(of, c2));
                            let pick = s.select(u, is2, heads[2], heads[3]);
                            let pick = s.select(u, is1, heads[1], pick);
                            let pick = s.select(u, is0, heads[0], pick);
                            let at = s.umod(at, c4);
                            let at = s.imul(at, c8);
                            let pick = s.bitcast(i, pick);
                            let sc = s.op(op::BIT_FIELD_S_EXTRACT, i, &[pick, at, c8]);
                            let sc = s.op(op::CONVERT_S_TO_F, f, &[sc]);
                            let a = s.fmul(d, sc);
                            if twice {
                                let line = s.cu(2 * e);
                                let line = s.iadd(line, c);
                                keep(s, sq, folds, st, line, row, a);
                            }
                            let a = factor(s, a);
                            let m = s.umod(j, c4);
                            let hi = s.udiv(m, c2);
                            (a, None, s.imul(hi, c4), s.imul(m, c2), 0x0303_0303u32, 32)
                        } else {
                            let [d, dmin] = halves(s, heads[0]);
                            // ggml's get_scale_min_k4 for unit j.
                            let byte = |s: &mut Spv, at: u32| {
                                let of = s.udiv(at, c4);
                                let (is0, is1) = (s.ieq(of, c0), s.ieq(of, c1));
                                let pick = s.select(u, is1, heads[2], heads[3]);
                                let pick = s.select(u, is0, heads[1], pick);
                                let at = s.umod(at, c4);
                                let at = s.imul(at, c8);
                                s.op(op::BIT_FIELD_U_EXTRACT, u, &[pick, at, c8])
                            };
                            let j4 = s.iadd(j, c4);
                            let jl = s.umod(j, c4);
                            let (one, two, three) = (byte(s, j), byte(s, j4), byte(s, jl));
                            let low = s.ult(j, c4);
                            let part = |s: &mut Spv, v: u32, from: u32, n: u32| s.op(op::BIT_FIELD_U_EXTRACT, u, &[v, from, n]);
                            let (sc_low, m_low) = (part(s, one, c0, c6), part(s, two, c0, c6));
                            let (b15, b_top) = (part(s, two, c0, c4), part(s, two, c4, c4));
                            let (c_hi, a_hi) = (part(s, three, c6, c2), part(s, one, c6, c2));
                            let (c_hi, a_hi) = (s.op(op::SHIFT_LEFT_LOGICAL, u, &[c_hi, c4]), s.op(op::SHIFT_LEFT_LOGICAL, u, &[a_hi, c4]));
                            let (sc_high, m_high) = (s.op(op::BITWISE_OR, u, &[b15, c_hi]), s.op(op::BITWISE_OR, u, &[b_top, a_hi]));
                            let (sc, m) = (s.select(u, low, sc_low, sc_high), s.select(u, low, m_low, m_high));
                            let (sc, m) = (s.op(op::CONVERT_U_TO_F, f, &[sc]), s.op(op::CONVERT_U_TO_F, f, &[m]));
                            let a = s.fmul(d, sc);
                            let less = s.fmul(dmin, m);
                            let less = s.fneg(less);
                            if twice {
                                let (first, fold) = (s.ieq(c, c0), s.cu(e));
                                s.when(first, |s| {
                                    keep(s, sq, folds, st, fold, row, a);
                                    keep(s, mq, units, st, fold, row, less);
                                });
                            }
                            let (a, less) = (factor(s, a), factor(s, less));
                            let odd = s.umod(j, c2);
                            (a, Some(less), s.imul(odd, c4), j, 0x0101_0101, 0)
                        };
                        let low_mask = s.cu(0x0f0f_0f0f);
                        let mask = s.cu(mask);
                        let words: Vec<u32> = (0..4usize)
                            .flat_map(|m| {
                                let q = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[lows[m], shift]);
                                let mut q = s.op(op::BITWISE_AND, u, &[q, low_mask]);
                                if codes != Codes::Q4k {
                                    let top = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[highs[m], top_shift]);
                                    let top = s.op(op::BITWISE_AND, u, &[top, mask]);
                                    let top = s.op(op::SHIFT_LEFT_LOGICAL, u, &[top, c4]);
                                    q = s.op(op::BITWISE_OR, u, &[q, top]);
                                }
                                split(s, q).map(|two| weigh(s, two, less, a, b0))
                            })
                            .collect();
                        let line = s.cu(2 * e);
                        let line = s.iadd(line, c);
                        put(s, (aq, k), st, line, rt, row, &words);
                    }
                });
            }
            for (own, from) in next_b.iter().enumerate().filter(|_| cut & super::CUT_LIMBS == 0) {
                mine(s, own as u32, pt * k, &mut |s, at| {
                    let (p, line) = (s.udiv(at, k_c), s.umod(at, k_c));
                    if halved {
                        let words: Vec<u32> = from
                            .iter()
                            .flat_map(|&var| {
                                let v = s.load(u4, var);
                                (0..4).map(|e| s.op(op::COMPOSITE_EXTRACT, u, &[v, e])).collect::<Vec<_>>()
                            })
                            .collect();
                        put(s, (bq, k), st, line, pt, p, &words);
                        return;
                    }
                    let v: Vec<Vec<u32>> = from
                        .iter()
                        .map(|&var| {
                            let v = s.load(v4, var);
                            (0..4).map(|e| s.op(op::COMPOSITE_EXTRACT, f, &[v, e])).collect()
                        })
                        .collect();
                    if twice {
                        // x as the 16-bit float nearest to it and the one nearest to what is left (to 2^-25 at the least).
                        let two: Vec<(u32, u32)> = if tables { (0..8).map(|e| (v[e / 4][e % 4], v[2 + e / 4][e % 4])).collect() } else { v.iter().flat_map(|v| [(v[0], v[2]), (v[1], v[3])]).collect() };
                        let (add, mask) = (s.cu(0x1000), s.cu(0xffff_e000));
                        let near = |s: &mut Spv, v: u32| -> (u32, u32) {
                            let bits = s.bitcast(u, v);
                            let bits = s.iadd(bits, add);
                            let bits = s.op(op::BITWISE_AND, u, &[bits, mask]);
                            let high = s.bitcast(f, bits);
                            (high, s.fsub(v, high))
                        };
                        let both: Vec<[u32; 2]> = two
                            .into_iter()
                            .map(|(a, b)| {
                                let ((ah, al), (bh, bl)) = (near(s, a), near(s, b));
                                [packed(s, ah, bh), packed(s, al, bl)]
                            })
                            .collect();
                        let more = s.iadd(line, k_c);
                        put(s, (bq, lines_b), st, line, pt, p, &both.iter().map(|w| w[0]).collect::<Vec<u32>>());
                        put(s, (bq, lines_b), st, more, pt, p, &both.iter().map(|w| w[1]).collect::<Vec<u32>>());
                        if has_min {
                            let all: Vec<u32> = v.into_iter().flatten().collect();
                            let sum = all[1..].iter().fold(all[0], |sum, &v| s.fadd(sum, v));
                            let at = s.imul(st, k_c);
                            let at = s.iadd(at, line);
                            let size = s.cu(pt);
                            let at = s.imul(at, size);
                            let at = s.iadd(at, p);
                            let to = s.at(op::WORKGROUP, f, xq, at);
                            s.store(to, sum);
                        }
                        return;
                    }
                    let words: Vec<u32> = if tables {
                        (0..8).map(|e| packed(s, v[e / 4][e % 4], v[2 + e / 4][e % 4])).collect()
                    } else {
                        v.iter().flat_map(|v| [packed(s, v[0], v[2]), packed(s, v[1], v[3])]).collect()
                    };
                    put(s, (bq, k), st, line, pt, p, &words);
                });
            }
        };
        let (wr_c, tr_c, tp_c) = (s.cu(wr), s.cu(tr), s.cu(tp));
        let (wrow, wpos) = (s.umod(wave, wr_c), s.udiv(wave, wr_c));
        let (row_tile, pos_tile) = (s.imul(wrow, tr_c), s.imul(wpos, tp_c));
        // Where tile `t` of line `line` of stage `st` begins, of `size` places a line.
        let start = |s: &mut Spv, st: u32, lines: u32, line: u32, size: u32, t: u32| {
            let lines = s.cu(lines);
            let from = s.imul(st, lines);
            let from = s.iadd(from, line);
            let two = s.cu(size * 2);
            let from = s.imul(from, two);
            let t = s.imul(t, if apart { c16 } else { c32 });
            s.iadd(from, t)
        };
        let (g, column) = (s.udiv(lane, c16), s.umod(lane, c16));
        // The operand of type `mat` (`usage`) whose tile begins at vec4 `at` of `from`, of `size` places a line.
        let operand = |s: &mut Spv, mat: u32, layout: u32, from: u32, at: u32, size: u32| -> u32 {
            if !apart {
                let p = s.at(op::WORKGROUP, u4, from, at);
                return s.mload(mat, p, layout, c2);
            }
            // Thread l reads the 16 numbers of row or column l % 16 and keeps those it holds (`lay::factor`); their order is the same on both sides.
            let mut numbers = vec![];
            let at = s.iadd(at, column);
            for half in 0..2u32 {
                let o = s.cu(half * size);
                let at = s.iadd(at, o);
                let p = s.at(op::WORKGROUP, u4, from, at);
                let four = s.load(u4, p);
                for w in 0..4u32 {
                    let word = s.op(op::COMPOSITE_EXTRACT, u, &[four, w]);
                    let two = s.bitcast(h2, word);
                    for c in 0..2u32 {
                        numbers.push(s.op(op::COMPOSITE_EXTRACT, h, &[two, c]));
                    }
                }
            }
            lay::factor(s, mat, g, &numbers)
        };
        // `twice`: each unit's sums over 32 weights, exact but for the units' own cuts, times the row's scale into the totals.
        let products_twice = |s: &mut Spv, st: u32| {
            for unit in 0..units {
                let a: Vec<[u32; 2]> = (0..tr)
                    .map(|t| {
                        let t = s.cu(t);
                        let t = s.iadd(row_tile, t);
                        [0, 1].map(|l| {
                            let line = s.cu(2 * unit + l);
                            let at = start(s, st, k, line, rt, t);
                            operand(s, ma, op::ROW_MAJOR, aq, at, rt)
                        })
                    })
                    .collect();
                // The thread's rows' numbers of `from`: [tile][j].
                let of_rows = |s: &mut Spv, from: u32, of: u32, fold: u32| -> Vec<[u32; 4]> {
                    (0..tr)
                        .map(|t| {
                            let of = s.cu(of);
                            let at = s.imul(st, of);
                            let fold = s.cu(fold);
                            let at = s.iadd(at, fold);
                            let size = s.cu(rt / 4);
                            let at = s.imul(at, size);
                            let t = s.cu(t);
                            let t = s.iadd(row_tile, t);
                            let t = s.imul(t, c4);
                            let at = s.iadd(at, t);
                            let (a, b) = lay::row(s, g, 0);
                            let at = s.iadd(at, if lay::split() { a } else { b });
                            let p = s.at(op::WORKGROUP, u4, from, at);
                            let v = s.load(u4, p);
                            [0, 1, 2, 3].map(|j| {
                                let v = s.op(op::COMPOSITE_EXTRACT, u, &[v, j]);
                                s.bitcast(f, v)
                            })
                        })
                        .collect()
                };
                let by_line = codes == Codes::Q6k;
                let scales: Vec<Vec<[u32; 4]>> = if by_line { [0, 1].iter().map(|l| of_rows(s, sq, folds, 2 * unit + l)).collect() } else { vec![of_rows(s, sq, folds, unit)] };
                let less = has_min.then(|| of_rows(s, mq, units, unit));
                for q in 0..tp {
                    let qc = s.cu(q);
                    let at_q = s.iadd(pos_tile, qc);
                    let b = [0, 1].map(|l| {
                        [0, k].map(|half| {
                            let line = s.cu(2 * unit + l + half);
                            let at = start(s, st, lines_b, line, pt, at_q);
                            operand(s, mb, op::COLUMN_MAJOR, bq, at, pt)
                        })
                    });
                    let sum = has_min.then(|| {
                        let two = [0, 1].map(|l| {
                            let at = s.imul(st, k_c);
                            let line = s.cu(2 * unit + l);
                            let at = s.iadd(at, line);
                            let size = s.cu(pt);
                            let at = s.imul(at, size);
                            let of = s.imul(at_q, c16);
                            let at = s.iadd(at, of);
                            let at = s.iadd(at, column);
                            let p = s.at(op::WORKGROUP, f, xq, at);
                            s.load(f, p)
                        });
                        s.fadd(two[0], two[1])
                    });
                    for (t, a) in a.iter().enumerate() {
                        let into = &totals[t][q as usize];
                        if cut & 32 != 0 {
                            let mut sum = s.load(mc, held[t][q as usize]);
                            for l in 0..2 {
                                for half in 0..2 {
                                    sum = s.mma(mc, a[l], b[l][half], sum, 0);
                                }
                            }
                            s.store(held[t][q as usize], sum);
                            continue;
                        }
                        let mut sum16 = zc;
                        for l in 0..2 {
                            for half in 0..2 {
                                sum16 = s.mma(mc, a[l], b[l][half], sum16, 0);
                            }
                            if by_line || l == 1 {
                                let scale = &scales[if by_line { l } else { 0 }][t];
                                for j in 0..4 {
                                    let v = s.op(op::COMPOSITE_EXTRACT, f, &[sum16, j as u32]);
                                    let before = s.load(f, into[j]);
                                    let mut after = s.fma(v, scale[j], before);
                                    if let (Some(less), Some(sum)) = (&less, sum) {
                                        after = s.fma(less[t][j], sum, after);
                                    }
                                    s.store(into[j], after);
                                }
                                sum16 = zc;
                            }
                        }
                    }
                }
            }
        };
        let products = |s: &mut Spv, st: u32| {
            if twice {
                return products_twice(s, st);
            }
            s.range(c0, k_open, c1, |s, line| {
                let a: Vec<u32> = (0..tr)
                    .map(|t| {
                        let t = s.cu(t);
                        let t = s.iadd(row_tile, t);
                        let at = start(s, st, k, line, rt, t);
                        operand(s, ma, op::ROW_MAJOR, aq, at, rt)
                    })
                    .collect();
                for q in 0..tp {
                    let qc = s.cu(q);
                    let t = s.iadd(pos_tile, qc);
                    let at = start(s, st, k, line, pt, t);
                    let b = operand(s, mb, op::COLUMN_MAJOR, bq, at, pt);
                    for (a, held) in a.iter().zip(&held) {
                        let before = s.load(mc, held[q as usize]);
                        let after = s.mma(mc, *a, b, before, 0);
                        s.store(held[q as usize], after);
                    }
                }
            });
        };
        let steps = s.cu(blocks / units / parts);
        match ahead {
            Ahead::Held | Ahead::HeldTwo => {
                fetch(s, c0);
                if tables {
                    s.barrier(); // the pairs' table whole before the first codes are looked up in it
                }
                s.range(c0, steps, c1, |s, n| {
                    let st = if ahead == Ahead::HeldTwo { s.umod(n, c2) } else { c0 };
                    stage(s, n, st);
                    let next = s.iadd(n, c1);
                    let more = s.ult(next, steps);
                    s.when(more, |s| fetch(s, next));
                    s.barrier();
                    products(s, st);
                    if ahead == Ahead::Held {
                        s.barrier();
                    }
                });
            }
            Ahead::Two => {
                if tables {
                    s.barrier();
                }
                fetch(s, c0);
                stage(s, c0, c0);
                s.barrier();
                s.range(c0, steps, c1, |s, n| {
                    let next = s.iadd(n, c1);
                    let more = s.ult(next, steps);
                    s.when(more, |s| {
                        fetch(s, next);
                        let st = s.umod(next, c2);
                        stage(s, next, st);
                    });
                    let st = s.umod(n, c2);
                    products(s, st);
                    s.barrier();
                });
            }
        }
        let (row_size, row_at) = match by {
            _ if parts > 1 => (parts * rows, 0),
            Rows::Run { row, at } => (row, at),
            Rows::Expert { .. } | Rows::Pairs { .. } => (rows, 0),
        };
        let more = (parts > 1).then(|| {
            let size = s.cu(rows);
            s.imul(gz, size)
        });
        for (held, totals) in held.iter().flatten().zip(totals.iter().flatten()).filter(|_| cut & 32 == 0) {
            let mut sum = zc;
            for (j, &v) in totals.iter().enumerate() {
                let v = s.load(f, v);
                sum = s.op(COMPOSITE_INSERT, mc, &[v, sum, j as u32]);
            }
            s.store(*held, sum);
        }
        // A mixer's: each subgroup's own 16 rows of a stream.
        let rbase = if mixed { let own = s.imul(wrow, c16); s.iadd(rbase, own) } else { rbase };
        let end = End { held: &held, tr, tp, mc, lanes: super::WAVE, lane, row_tile, pos_tile, first, to: first, count, rbase, rows, row_size, row_at, more, y, lds, by, pairs: xrow, out, tiled: false };
        match mix {
            Some([n, halves]) => mixed_end(s, &end, n, halves),
            None => ending(s, &end),
        }
    });
    s.finish()
}

/// How `direct` cuts a product: the shape as `Form`'s, the units of 32 weights a step (1 or 2), and how many units ahead a row's codes are asked for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lines {
    pub rt: u32,
    pub pt: u32,
    pub tr: u32,
    pub tp: u32,
    pub units: u32,
    pub ahead: u32,
    /// x holds 16-bit floats, as `halve` lays them for these codes.
    pub halved: bool,
    /// A dispatch counts the tiles of rows first and the positions, or columns, behind them: the workgroups that read the same inputs stand side by side,
    /// not those that read the same weights.
    pub across: bool,
    /// x lies by tiles of 16 positions (`halve`), whose numbers a subgroup's threads load side by side; and subgroups of `lay::threads` make the product, two of
    /// 32 threads a workgroup's rows together. (`slabs::units` says what both bring.)
    pub tiled: bool,
}

/// "64x32x4x2/1l8": the shape, the units a step, l and how many units ahead; an h behind it for `halved`, a c for `across`, and a t for `tiled`.
impl std::str::FromStr for Lines {
    type Err = String;
    fn from_str(text: &str) -> Result<Lines, String> {
        let bad = || format!("{text}: ROWSxPOSITIONSxTILESxTILES/UNITSlAHEAD, as 64x32x4x2/1l8");
        let (shape, rest) = text.split_once('/').ok_or_else(bad)?;
        let n: Vec<u32> = shape.split('x').map(|n| n.parse().map_err(|_| bad())).collect::<Result<_, _>>()?;
        let [rt, pt, tr, tp] = n[..] else { return Err(bad()) };
        let (units, ahead) = rest.split_once('l').ok_or_else(bad)?;
        let (ahead, tiled) = ahead.strip_suffix('t').map_or((ahead, false), |a| (a, true));
        let (ahead, across) = ahead.strip_suffix('c').map_or((ahead, false), |a| (a, true));
        let (ahead, halved) = ahead.strip_suffix('h').map_or((ahead, false), |a| (a, true));
        let form = Lines { rt, pt, tr, tp, units: units.parse().map_err(|_| bad())?, ahead: ahead.parse().map_err(|_| bad())?, halved, across, tiled };
        if [rt, pt, tr, tp].contains(&0) || rt % (16 * tr) != 0 || pt % (16 * tp) != 0 || ![1, 2].contains(&form.units) || ![2, 4, 8].contains(&form.ahead) || !form.threads().is_multiple_of(rt) || ![1, 2].contains(&(form.threads() / rt)) {
            return Err(format!("{text}: whole tiles of 16, one or two threads a row, 2, 4 or 8 units ahead"));
        }
        Ok(form)
    }
}

impl std::fmt::Display for Lines {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}x{}x{}x{}/{}l{}{}{}{}", self.rt, self.pt, self.tr, self.tp, self.units, self.ahead, if self.halved { "h" } else { "" }, if self.across { "c" } else { "" }, if self.tiled { "t" } else { "" })
    }
}

impl Lines {
    /// The threads of a subgroup.
    pub fn lanes(&self) -> u32 {
        if self.tiled { lay::threads() } else { super::WAVE }
    }

    pub fn threads(&self) -> u32 {
        self.lanes() * (self.rt / (16 * self.tr)) * (self.pt / (16 * self.tp))
    }
}

/// `product` in another order of work, for few positions. A thread keeps to one row and asks for its codes a cache line at a time, `form.ahead` units before they
/// are multiplied; eight units of 32 weights are written out one after another, so that the compiler knows where a unit's codes and scale lie in its block. The
/// inputs go straight from the buffer (`HALVE`'s) into the units' registers: a thread of a subgroup holds a whole column of 16 numbers of the
/// inputs' matrix, one position's (thread l column l % 16), and reads them itself. Workgroup memory holds the weights alone, those of two steps, so that a
/// step's are there when it begins. One subgroup a workgroup, so none waits for another.
pub fn direct(rows: u32, blocks: u32, form: Lines, codes: impl Into<Packing>, by: Rows, turned: bool) -> Vec<u32> {
    direct_to(rows, blocks, form, codes, by, turned, Out::Floats)
}

/// What `direct_to` writes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Out {
    /// Its outputs in f32.
    Floats,
    /// Its outputs as 16-bit floats, two a word in their order.
    Halves,
    /// The experts' activation: the subgroup's first 32 rows are gate's and its last 32 up's, `up` vec4 behind gate's, of the same numbers of the hidden
    /// layer; silu(gate) up as 16-bit floats in the order `HALVE` gives them with TABLES = `tables` and TILED = 1.
    Activation { up: u32, tables: bool },
    /// Its outputs in f32 of one of so many equal parts of the columns, the workgroup's z: y [position][part][rows]. A matrix of few rows and many columns
    /// gives a card's units one workgroup each otherwise, whose waits nothing hides.
    Parts(u32),
    /// NemoChonk-Nano's hidden values: (max(0, 16 tanh(v / 16)))^2 of each output as 16-bit floats in the order `HALVE` gives them with TABLES = `tables`.
    Hidden { tables: bool },
    /// A mixer's output, h = 1/4 of the sum over the four streams of sigmoid(g_s) n_s, g the product, whose rows are the streams' one after another: n
    /// [position][4 streams] as 16-bit floats at binding 4 (`HALVE`'s order), h in f32 at 3 and as 16-bit floats by tiles at 5.
    Mixed,
}

pub fn direct_to(rows: u32, blocks: u32, form: Lines, codes: impl Into<Packing>, by: Rows, turned: bool, out: Out) -> Vec<u32> {
    use Packing as Codes;
    let codes: Packing = codes.into();
    let both = matches!(out, Out::Activation { .. });
    let own_rows = if both { form.rt / 2 } else { form.rt }; // rows of the matrix a workgroup makes
    let mixed = out == Out::Mixed;
    let parts = if let Out::Parts(n) = out { n } else { 1 };
    assert!((!mixed || form.tr == 4 && rows.is_multiple_of(4 * 64)) && blocks.is_multiple_of(8 * parts), "{form} for {rows} rows of {blocks} units");
    let Lines { rt, pt, tr, tp, units, ahead, halved, across, tiled } = form;
    let (lanes, threads) = (form.lanes(), form.threads());
    assert!(halved && threads == 64 && rt == 64, "{form}: 64 threads for 64 rows, the inputs as 16-bit floats");
    assert!(!tiled || parts == 1 && !mixed && !both, "{form}: inputs by tiles for a whole product alone");
    assert!(!both || pt.is_multiple_of(16), "{form}: activations by tiles");
    let share = threads / rt; // threads a row: the first makes the first 16 weights of a unit, the second the last 16
    let wr = rt / (16 * tr);
    let k = 2 * units; // lines of 16 weights a step
    let tables = matches!(codes, Codes::Iq4 | Codes::Iq4xs | Codes::Mxfp4);
    let cut = super::CUT.load(std::sync::atomic::Ordering::Relaxed);
    assert!(blocks.is_multiple_of(8), "{blocks} units of 32 weights in {codes:?}");
    assert!(!turned || codes == Codes::Q5k, "a packing whose matrices do not turn");
    let mut s = Spv::new([threads, 1, 1], &[op::FLOAT16, op::GROUP_NON_UNIFORM, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, i, f, h) = (s.u32t(), s.i32t(), s.f32t(), s.f16t());
    let h2 = s.ty(op::TYPE_VECTOR, &[h, 2]);
    let u3 = s.ty(op::TYPE_VECTOR, &[u, 3]);
    let u4 = s.ty(op::TYPE_VECTOR, &[u, 4]);
    let v4 = s.ty(op::TYPE_VECTOR, &[f, 4]);
    let (pp, columns) = match by {
        Rows::Run { .. } => (s.uniform4(0), 0),
        Rows::Expert { .. } | Rows::Pairs { .. } => (0, s.storage(0, u4, 16)),
    };
    let w = s.storage(1, u4, 16);
    let xt = if halved { u4 } else { v4 };
    let x = s.storage(2, xt, 16);
    let y = if matches!(out, Out::Floats | Out::Parts(_)) { s.storage(3, f, 4) } else { s.storage(3, u4, 16) };
    let xrow = match by {
        Rows::Run { .. } => 0,
        Rows::Expert { .. } | Rows::Pairs { .. } => s.storage(4, u, 4),
    };
    let mix = mixed.then(|| [4, 5].map(|binding| s.storage(binding, u4, 16)));
    // What is only read says so: a run whose commands go past wgpu puts no barrier between two kernels that read one place (crate::reel).
    for read in [columns, w, x, xrow].into_iter().filter(|&v| v != 0) {
        s.decorate(read, &[op::NON_WRITABLE]);
    }
    let group = s.builtin(u3, op::WORKGROUP_ID);
    let tid = s.builtin(u, op::LOCAL_INVOCATION_INDEX);
    let wave = s.builtin(u, op::SUBGROUP_ID);
    let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
    let aq = s.shared(u4, 2 * k * rt * 2); // [step's parity][line][row][2]
    let (level, pairs) = if tables { (s.shared(u, 16), s.shared(u, 256)) } else { (0, 0) };
    // The packing's grid of magnitudes in workgroup memory, and as the module holds it.
    let grid = grid(codes).map(|grid| (s.shared(u, grid.len() as u32), s.list(&grid), grid.len() as u32));
    let (ma, mb, mc) = (s.mat(h, op::USE_A), s.mat(h, op::USE_B), s.mat(f, op::USE_ACC));
    let zero = s.cf(0.0);
    let zc = s.fill(mc, zero);
    let [c0, c1, c2, c4, c8, c16, c24, c32] = [0, 1, 2, 4, 8, 16, 24, 32].map(|v| s.cu(v));
    let gx = s.op(op::COMPOSITE_EXTRACT, u, &[group, 0]);
    let gy = s.op(op::COMPOSITE_EXTRACT, u, &[group, 1]);
    let gz = s.op(op::COMPOSITE_EXTRACT, u, &[group, 2]);
    let (gx, gy) = if across { (gy, gx) } else { (gx, gy) };
    let c256 = s.cu(256);
    let over = s.imul(gz, c256);
    let tile = if parts > 1 { gy } else { s.iadd(gy, over) };
    let tiles = s.cu(rows.div_ceil(own_rows));
    let live = s.ult(tile, tiles);
    let live = if matches!(by, Rows::Pairs { .. }) {
        let p = s.at(op::STORAGE_BUFFER, u4, columns, gx);
        let column = s.load(u4, p);
        let count = s.op(op::COMPOSITE_EXTRACT, u, &[column, 2]);
        let some = s.ult(c0, count);
        s.and(live, some)
    } else {
        live
    };
    let held: Vec<Vec<u32>> = (0..tr).map(|_| (0..tp).map(|_| s.local(mc)).collect()).collect();
    // The vec4 of a block that a thread reads: where each lies (from the block's first, or behind all blocks), and the first unit that needs it.
    #[derive(Clone, Copy, PartialEq)]
    enum Of {
        Cell(u32),     // vec4 of the block, the same for every thread
        Half(u32),     // vec4 of the block, and the next one for a row's second thread
        Tail,          // the vec4 behind all blocks that holds the block's scales
        Behind,        // the one behind those that holds its d, where that lies apart
    }
    let cells: Vec<(Of, u32)> = {
        let mut v = vec![];
        let mut line = |at: u32, first: u32| {
            // Both of a unit's 16 bytes, or a row's threads one each.
            if share == 1 {
                v.push((Of::Cell(at), first));
                v.push((Of::Cell(at + 1), first));
            } else {
                v.push((Of::Half(at), first));
            }
        };
        match codes {
            Codes::Q8 => (0..8).for_each(|j| line(2 * j, j)),
            Codes::Iq4 | Codes::Iq4xs | Codes::Mxfp4 => {}
            Codes::Q4k => (0..4).for_each(|g| line(1 + 2 * g, 2 * g)),
            Codes::Q5k => {
                line(1, 0);
                (0..4).for_each(|g| line(3 + 2 * g, 2 * g));
            }
            Codes::Q3k => {
                line(0, 0);
                (0..2).for_each(|half| line(2 + 2 * half, 4 * half));
            }
            Codes::Q2k => (0..2).for_each(|half| line(1 + 2 * half, 4 * half)),
            Codes::Iq3s | Codes::Iq3xxs | Codes::Iq2xxs | Codes::Iq2xs | Codes::Iq2s => {}
            Codes::Q6k => {
                for half in 0..2 {
                    line(8 + 2 * half, 4 * half);
                    line(4 * half, 4 * half);
                    line(4 * half + 2, 4 * half + 1);
                }
            }
        }
        match codes {
            Codes::Iq4 | Codes::Iq4xs | Codes::Mxfp4 => {
                (0..8).for_each(|j| v.push((Of::Cell(j), j)));
                v.push((Of::Tail, 0));
            }
            Codes::Q8 => v.push((Of::Tail, 0)),
            Codes::Q4k | Codes::Q5k => v.push((Of::Cell(0), 0)),
            Codes::Q3k => v.push((Of::Tail, 0)),
            // Two units' codes a vec4, or four's; then four units' signs one.
            Codes::Iq3s | Codes::Iq3xxs => v.extend([(Of::Cell(0), 0), (Of::Cell(1), 2), (Of::Cell(2), 4), (Of::Cell(3), 6), (Of::Cell(4), 0), (Of::Cell(5), 4), (Of::Tail, 0)]),
            Codes::Iq2xxs => v.extend([(Of::Cell(0), 0), (Of::Cell(1), 2), (Of::Cell(2), 4), (Of::Cell(3), 6), (Of::Tail, 0)]),
            Codes::Iq2xs => v.extend([(Of::Cell(0), 0), (Of::Cell(1), 2), (Of::Cell(2), 4), (Of::Cell(3), 6), (Of::Tail, 0), (Of::Behind, 0)]),
            Codes::Iq2s => v.extend([(Of::Cell(0), 0), (Of::Cell(1), 4), (Of::Cell(2), 0), (Of::Cell(3), 4), (Of::Tail, 0), (Of::Behind, 0)]),
            Codes::Q2k => {
                v.push((Of::Cell(0), 0));
                v.push((Of::Tail, 0));
            }
            Codes::Q6k => {
                v.push((Of::Cell(12), 0));
                v.push((Of::Tail, 0));
            }
        }
        v
    };
    let find = |of: Of| cells.iter().position(|c| c.0 == of).expect("a cell");
    let now: Vec<u32> = cells.iter().map(|_| s.local(u4)).collect();
    let next: Vec<u32> = cells.iter().map(|_| s.local(u4)).collect();
    // The inputs of a step: [line][tile of positions][vec4].
    let bs: Vec<Vec<[u32; 2]>> = (0..k).map(|_| (0..tp).map(|_| [0; 2].map(|_| s.local(u4))).collect()).collect();
    let xs: Vec<u32> = (0..tp).map(|_| s.local(u)).collect(); // where the thread's position of each tile begins in x
    s.when(live, |s| {
        let (rt_c, pt_c) = (s.cu(rt), s.cu(pt));
        let own_c = s.cu(own_rows);
        let each = s.cu(if mixed { own_rows / 4 } else { own_rows }); // rows of a stream, or all
        let rbase = s.imul(tile, each);
        // The first of its positions or pairs, how many there are, where its weights begin, and the first place of its outputs: an expert's column says it, since its
        // activations lie from a whole tile of 16 on, where its pairs and their outputs follow each other.
        let (first, count, base, to) = match by {
            Rows::Run { .. } => {
                let first = s.imul(gx, pt_c);
                (first, s.field(pp, 1), c0, first)
            }
            Rows::Expert { .. } | Rows::Pairs { .. } => {
                let (at, vec4) = match by {
                    Rows::Expert { at, vec4 } => (at, vec4),
                    Rows::Pairs { at, .. } => (at, true),
                    Rows::Run { .. } => unreachable!("a run has no columns"),
                };
                let p = s.at(op::STORAGE_BUFFER, u4, columns, gx);
                let column = s.load(u4, p);
                let [start, first, count, to] = [0, 1, 2, 3].map(|e| s.op(op::COMPOSITE_EXTRACT, u, &[column, e]));
                let off = s.cu(at);
                let base = s.iadd(start, off);
                (first, count, if vec4 { base } else { s.udiv(base, c4) }, if matches!(by, Rows::Expert { .. }) { to } else { first })
            }
        };
        let last_pos = s.op(op::I_SUB, u, &[count, c1]);
        let last_row = s.cu(rows - 1);
        let high_bits = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[count, c24]);
        let open = s.ieq(high_bits, c0); // true, which the compiler cannot know
        // A barrier of the threads that share workgroup memory: a subgroup alone runs its threads together.
        let meet = |s: &mut Spv| {
            if threads > lanes {
                s.barrier();
            } else {
                let (sub, sem) = (s.cu(3), s.cu(0x108));
                s.act(op::CONTROL_BARRIER, &[sub, sub, sem]);
            }
        };
        if tables {
            let few = s.ult(tid, c16);
            s.when(few, |s| {
                let levels: [f32; 16] = std::array::from_fn(|at| if codes == Codes::Mxfp4 { MXFP4_LEVELS[at] as f32 } else { LEVELS[at] as f32 });
                let mut value = s.cu(half_bits(levels[15]));
                for (at, &v) in levels.iter().enumerate().take(15) {
                    let c = s.cu(at as u32);
                    let is = s.ieq(tid, c);
                    let v = s.cu(half_bits(v));
                    value = s.select(u, is, v, value);
                }
                let p = s.at(op::WORKGROUP, u, level, tid);
                s.store(p, value);
            });
            meet(s);
            for own in 0..256u32.div_ceil(threads) {
                let o = s.cu(own * threads);
                let at = s.iadd(tid, o);
                let inside = s.ult(at, c256);
                s.when(inside, |s| {
                    let low = s.op(op::BIT_FIELD_U_EXTRACT, u, &[at, c0, c4]);
                    let high = s.op(op::BIT_FIELD_U_EXTRACT, u, &[at, c4, c4]);
                    let (pl, ph) = (s.at(op::WORKGROUP, u, level, low), s.at(op::WORKGROUP, u, level, high));
                    let (vl, vh) = (s.load(u, pl), s.load(u, ph));
                    let vh = s.op(op::SHIFT_LEFT_LOGICAL, u, &[vh, c16]);
                    let both = s.op(op::BITWISE_OR, u, &[vl, vh]);
                    let p = s.at(op::WORKGROUP, u, pairs, at);
                    s.store(p, both);
                });
            }
            meet(s);
        }
        if let Some((to, from, count)) = grid {
            for own in 0..count.div_ceil(threads) {
                let o = s.cu(own * threads);
                let at = s.iadd(tid, o);
                let p = s.ptr(op::FUNCTION_CLASS, u);
                let p = s.op(op::ACCESS_CHAIN, p, &[from, at]);
                let v = s.load(u, p);
                let p = s.at(op::WORKGROUP, u, to, at);
                s.store(p, v);
            }
            meet(s);
        }
        for &v in held.iter().flatten() {
            s.store(v, zc);
        }
        // This thread's row and which of its threads it is.
        let own = s.umod(tid, rt_c);
        let which = s.udiv(tid, rt_c);
        let r = if both {
            s.umod(own, own_c)
        } else if mixed {
            let (of, within) = (s.udiv(own, each), s.umod(own, each));
            let stream = s.cu(rows / 4);
            let of = s.imul(of, stream);
            s.iadd(of, within)
        } else {
            own
        };
        let r = s.iadd(rbase, r);
        let r = s.umin(r, last_row);
        let base = match out {
            Out::Activation { up, .. } => {
                let up = s.cu(up);
                let of = s.udiv(own, own_c);
                let over = s.imul(of, up);
                s.iadd(base, over)
            }
            _ => base,
        };
        let nb_c = s.cu(blocks / 8);
        let r_blocks = s.imul(r, nb_c);
        let part_blocks = s.cu(blocks / 8 / parts);
        let part_at = s.imul(gz, part_blocks); // the part's first block of a row
        let r_blocks = if parts > 1 { s.iadd(r_blocks, part_at) } else { r_blocks };
        // Vec4 `of` of block `b8` of the thread's row.
        let ask = |s: &mut Spv, b8: u32, of: Of| -> u32 {
            let size = match codes {
                Codes::Q8 => 16,
                Codes::Iq4 | Codes::Iq4xs | Codes::Mxfp4 => 8,
                _ => block_vec4s(codes),
            };
            let blk = s.iadd(r_blocks, b8);
            let at = match of {
                Of::Tail => {
                    let (tails, two) = match codes {
                        Codes::Q8 => (rows * blocks * 2, 1),                // a vec4 of scales a block
                        Codes::Iq4 => (rows * blocks, 1),                   // a vec4 of scales a block of eight units, as Q8_0's
                        Codes::Iq4xs | Codes::Mxfp4 => (rows * blocks, 2),  // two blocks' d and scales, or exponents
                        Codes::Q3k => (rows * (blocks / 8) * 6, 1),         // a block's scales and d
                        Codes::Q2k => (rows * (blocks / 8) * 5, 4),         // four blocks' d and dmin
                        Codes::Iq3s => (rows * (blocks / 8) * 6, 1),        // a block's ninth bits, scales and d
                        Codes::Iq3xxs => (rows * (blocks / 8) * 6, 8),      // eight blocks' d
                        Codes::Iq2xxs => (rows * (blocks / 8) * 4, 8),      // the same
                        Codes::Iq2xs => (rows * (blocks / 8) * 4, 2),       // two blocks' scales
                        Codes::Iq2s => (rows * (blocks / 8) * 4, 1),        // a block's codes' bits 8 and 9 and its scales
                        _ => (rows * (blocks / 8) * 13, 8),                 // eight blocks' d
                    };
                    let tails = s.cu(tails);
                    let two = s.cu(two);
                    let half = s.udiv(blk, two);
                    s.iadd(tails, half)
                }
                Of::Behind => {
                    let n = rows * (blocks / 8);
                    let from = s.cu(if codes == Codes::Iq2xs { n * 4 + n.div_ceil(2) } else { n * 5 });
                    let eight = s.udiv(blk, c8);
                    s.iadd(from, eight)
                }
                Of::Cell(e) | Of::Half(e) => {
                    let e = s.cu(e);
                    let e = if matches!(of, Of::Half(_)) { s.iadd(e, which) } else { e };
                    if turned {
                        let c64 = s.cu(64);
                        let of = s.udiv(r, c64);
                        let within = s.umod(r, c64);
                        let at = s.imul(of, nb_c);
                        let at = s.iadd(at, b8);
                        let size = s.cu(64 * size);
                        let at = s.imul(at, size);
                        let at = s.iadd(at, within);
                        let e = s.imul(e, c64);
                        s.iadd(at, e)
                    } else {
                        let size = s.cu(size);
                        let at = s.imul(blk, size);
                        s.iadd(at, e)
                    }
                }
            };
            if cut & 32 != 0 {
                let two = s.iadd(at, r);
                return s.op(op::COMPOSITE_CONSTRUCT, u4, &[at, two, at, two]);
            }
            let at = if cut & 16 != 0 { let few = s.cu(4096); s.umod(at, few) } else { s.iadd(base, at) };
            let p = s.at(op::STORAGE_BUFFER, u4, w, at);
            s.load(u4, p)
        };
        // The step's units: Q6_K's are two that share their bytes.
        let units_of = |step: u32| -> Vec<u32> {
            match (units, codes) {
                (1, _) => vec![step],
                (_, Codes::Q6k) => vec![step / 2 * 4 + step % 2, step / 2 * 4 + step % 2 + 2],
                _ => vec![2 * step, 2 * step + 1],
            }
        };
        let steps = 8 / units;
        let (wr_c, tr_c, tp_c) = (s.cu(wr), s.cu(tr), s.cu(tp));
        let (wrow, wpos) = (s.umod(wave, wr_c), s.udiv(wave, wr_c));
        let (row_tile, pos_tile) = (s.imul(wrow, tr_c), s.imul(wpos, tp_c));
        let alone = pt == 16 * tp; // one subgroup has all of the workgroup's positions
        // Whether a tile of positions after the first holds any: an expert's last column seldom fills all of them. (A run's do but for its last workgroup: there
        // the question cost more than it saved.)
        let filled: Vec<Option<u32>> = (0..tp)
            .map(|q| {
                let from = s.cu(16 * q);
                ((q > 0 || !alone) && cut & 64 == 0 && !matches!(by, Rows::Run { .. })).then(|| {
                    let from = if alone { from } else { let own = s.imul(pos_tile, c16); s.iadd(own, from) };
                    s.ult(from, count)
                })
            })
            .collect();
        // Whether a tile of rows after the first does, where the matrix ends within a workgroup's rows.
        let rowed: Vec<Option<u32>> = (0..tr)
            .map(|q| {
                let from = s.cu(16 * q);
                let from = s.iadd(rbase, from);
                let all = s.cu(rows);
                (q > 0 && !both && !mixed && !rows.is_multiple_of(rt)).then(|| s.ult(from, all))
            })
            .collect();
        // Each tile's position of this thread.
        let (g, column) = (s.udiv(lane, c16), s.umod(lane, c16));
        for (q, &to) in xs.iter().enumerate().filter(|_| tiled) {
            // The tile of inputs: pairs lie by tiles too, a column's from a whole one on.
            let tile = s.udiv(first, c16);
            let tile = s.iadd(tile, pos_tile);
            let o = s.cu(q as u32);
            let tile = s.iadd(tile, o);
            let size = s.cu(blocks * 4 * 16);
            let at = s.imul(tile, size);
            let at = s.iadd(at, column);
            s.store(to, at);
        }
        for (q, &to) in xs.iter().enumerate().filter(|_| !tiled) {
            let p = s.cu(16 * q as u32);
            let p = s.iadd(p, column);
            let p = s.umin(p, last_pos);
            let p = match by {
                Rows::Run { .. } => {
                    let p = s.iadd(first, p);
                    s.umin(p, last_pos)
                }
                Rows::Expert { .. } | Rows::Pairs { x: true, .. } => {
                    let at = s.iadd(first, p);
                    let at = if matches!(by, Rows::Pairs { .. }) { s.imul(at, c2) } else { at };
                    let at = s.at(op::STORAGE_BUFFER, u, xrow, at);
                    s.load(u, at)
                }
                Rows::Pairs { x: false, .. } => s.iadd(first, p),
            };
            let row = s.cu(blocks * 4);
            let at = s.imul(p, row);
            let at = if parts > 1 {
                let over = s.imul(part_at, c32);
                s.iadd(at, over)
            } else {
                at
            };
            s.store(to, at);
        }
        // The inputs of the units `of` (values) of a step, or those of one of its lines.
        let fetch_x = |s: &mut Spv, of: &[u32], one: Option<usize>| {
            for (line, tiles) in bs.iter().enumerate().filter(|(line, _)| cut & super::CUT_LIMBS == 0 && one.is_none_or(|one| one == *line)) {
                let b = s.imul(of[line / 2], c4);
                let e = s.cu(2 * (line as u32 % 2));
                let b = s.iadd(b, e);
                let b = if tiled { s.imul(b, c16) } else { b };
                for ((into, &from), &live) in tiles.iter().zip(&xs).zip(&filled) {
                    let work = |s: &mut Spv| {
                        let at = s.load(u, from);
                        let at = s.iadd(at, b);
                        for (e, &var) in into.iter().enumerate() {
                            let o = s.cu(e as u32 * if tiled { 16 } else { 1 });
                            let at = s.iadd(at, o);
                            let p = s.at(op::STORAGE_BUFFER, u4, x, at);
                            let v = s.load(u4, p);
                            s.store(var, v);
                        }
                    };
                    match live {
                        Some(live) => s.when(live, work),
                        None => work(s),
                    }
                }
            }
        };
        let put = |s: &mut Spv, to: u32, line: u32, size: u32, at: u32, words: &[u32]| {
            let two = s.cu(size * 2);
            let from = s.imul(line, two);
            let at = s.imul(at, c2);
            let from = s.iadd(from, at);
            for (e, four) in words.chunks(4).enumerate() {
                let v = s.op(op::COMPOSITE_CONSTRUCT, u4, four);
                let o = s.cu(e as u32);
                let at = s.iadd(from, o);
                let p = s.at(op::WORKGROUP, u4, to, at);
                s.store(p, v);
            }
        };
        let halves = |s: &mut Spv, word: u32| -> [u32; 2] {
            let pair = s.bitcast(h2, word);
            [0, 1].map(|e| {
                let v = s.op(op::COMPOSITE_EXTRACT, h, &[pair, e]);
                s.op(op::F_CONVERT, f, &[v])
            })
        };
        let factor = |s: &mut Spv, v: u32| -> u32 {
            let by = s.cf(256.0);
            let v = s.fmul(v, by);
            let v = s.op(op::F_CONVERT, h, &[v]);
            s.op(op::COMPOSITE_CONSTRUCT, h2, &[v, v])
        };
        let part = |s: &mut Spv, v: u32, from: u32, n: u32| {
            let (from, n) = (s.cu(from), s.cu(n));
            s.op(op::BIT_FIELD_U_EXTRACT, u, &[v, from, n])
        };
        let four_of = |s: &mut Spv, var: u32| -> Vec<u32> {
            let v = s.load(u4, var);
            (0..4).map(|m| s.op(op::COMPOSITE_EXTRACT, u, &[v, m])).collect()
        };
        // Two weights: codes `two` (0 to 255 in each half of a word) less `less`, times a, and b.
        let weigh = |s: &mut Spv, two: u32, less: u32, a: u32, b: Option<u32>| -> u32 {
            let big = s.cu(0x6400_6400);
            let two = s.op(op::BITWISE_OR, u, &[two, big]);
            let two = s.bitcast(h2, two);
            let l = s.konst(op::CONSTANT, h, &[half_bits(-1024.0 - less as f32)]);
            let l = s.konst(op::CONSTANT_COMPOSITE, h2, &[l, l]);
            let q = s.op(op::F_ADD, h2, &[two, l]);
            let v = match b {
                Some(b) => s.glsl(op::GLSL_FMA, h2, &[q, a, b]),
                None => s.op(op::F_MUL, h2, &[q, a]),
            };
            s.bitcast(u, v)
        };
        // The lines of unit `j` of the block that the thread makes, as lines 2 e and on of the step.
        let decode = |s: &mut Spv, b8: u32, j: u32, e: u32, parity: u32| {
            let even_mask = s.cu(0x00ff_00ff);
            let split = |s: &mut Spv, word: u32| -> [u32; 2] {
                let even = s.op(op::BITWISE_AND, u, &[word, even_mask]);
                let odd = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[word, c8]);
                [even, s.op(op::BITWISE_AND, u, &[odd, even_mask])]
            };
            // The line a thread's `c`-th is: with one thread a row both, else its own.
            let line_of = |s: &mut Spv, c: u32| {
                let l = s.cu(parity * k + 2 * e + c);
                if share == 1 { l } else { s.iadd(l, which) }
            };
            if tables {
                let lows = four_of(s, now[find(Of::Cell(j))]);
                let tail = four_of(s, now[find(Of::Tail)]);
                let a = if codes == Codes::Iq4 {
                    halves(s, tail[j as usize / 2])[j as usize % 2]
                } else if codes == Codes::Mxfp4 {
                    // 2^(exponent - 128): the exponent is 2 at the least (nemo/shape.rs).
                    let blk = s.iadd(r_blocks, b8);
                    let odd = s.umod(blk, c2);
                    let odd = s.ieq(odd, c1);
                    let word = s.select(u, odd, tail[2 + j as usize / 4], tail[j as usize / 4]);
                    let e = s.byte(word, 8 * (j % 4));
                    let (e, c23) = (s.op(op::I_SUB, u, &[e, c1]), s.cu(23));
                    let bits = s.op(op::SHIFT_LEFT_LOGICAL, u, &[e, c23]);
                    s.bitcast(f, bits)
                } else {
                    let blk = s.iadd(r_blocks, b8);
                    let odd = s.umod(blk, c2);
                    let odd = s.ieq(odd, c1);
                    let (one, two) = (s.select(u, odd, tail[2], tail[0]), s.select(u, odd, tail[3], tail[1]));
                    let [d, _] = halves(s, one);
                    let low = part(s, two, 4 * j, 4);
                    let top = part(s, one, 16 + 2 * j, 2);
                    let top = s.op(op::SHIFT_LEFT_LOGICAL, u, &[top, c4]);
                    let ls = s.op(op::BITWISE_OR, u, &[low, top]);
                    let ls = s.op(op::CONVERT_U_TO_F, f, &[ls]);
                    let less = s.cf(-32.0);
                    let ls = s.fadd(ls, less);
                    s.fmul(d, ls)
                };
                let a = factor(s, a);
                for c in 0..2 / share {
                    // The two words of the line's bytes.
                    let words: [u32; 2] = if share == 1 { [lows[2 * c as usize], lows[2 * c as usize + 1]] } else {
                        let is = s.ieq(which, c1);
                        [s.select(u, is, lows[2], lows[0]), s.select(u, is, lows[3], lows[1])]
                    };
                    let made: Vec<u32> = (0..8)
                        .map(|e| {
                            let byte = s.byte(words[e / 4], 8 * (e as u32 % 4));
                            let p = s.at(op::WORKGROUP, u, pairs, byte);
                            let pair = s.load(u, p);
                            let pair = s.bitcast(h2, pair);
                            let v = s.op(op::F_MUL, h2, &[pair, a]);
                            s.bitcast(u, v)
                        })
                        .collect();
                    let line = line_of(s, c);
                    put(s, aq, line, rt, own, &made);
                }
                return;
            }
            if let Some((entries, ..)) = grid {
                assert!(share == 1, "a thread a row");
                let blk = s.iadd(r_blocks, b8);
                let odd = s.umod(blk, c2);
                let odd = s.ieq(odd, c1);
                let cell = |s: &mut Spv, at: u32| four_of(s, now[find(Of::Cell(at))]);
                // The block's d: half blk % 8 of a vec4.
                let d_of = |s: &mut Spv, of: Of| -> u32 {
                    let v = four_of(s, now[find(of)]);
                    let two = s.udiv(blk, c2);
                    let two = s.umod(two, c4);
                    let (is0, is1, is2) = (s.ieq(two, c0), s.ieq(two, c1), s.ieq(two, c2));
                    let word = s.select(u, is2, v[2], v[3]);
                    let word = s.select(u, is1, v[1], word);
                    let word = s.select(u, is0, v[0], word);
                    let [lo, hi] = halves(s, word);
                    s.select(f, odd, hi, lo)
                };
                // d (plus + scale) times `by`.
                let scaled = |s: &mut Spv, d: u32, plus: f32, scale: u32, by: f32| -> u32 {
                    let v = s.op(op::CONVERT_U_TO_F, f, &[scale]);
                    let (plus, by) = (s.cf(plus), s.cf(by));
                    let v = s.fadd(v, plus);
                    let v = s.fmul(v, by);
                    s.fmul(d, v)
                };
                // Four 7-bit indices of eight signs, each with the bit that makes their count even, as 32 signs.
                let with_eighths = |s: &mut Spv, sevens: [u32; 4]| -> u32 {
                    let mut all = c0;
                    for (l, seven) in sevens.into_iter().enumerate() {
                        const BIT_COUNT: u32 = 205;
                        let n = s.op(BIT_COUNT, u, &[seven]);
                        let n = s.op(op::BITWISE_AND, u, &[n, c1]);
                        let c7 = s.cu(7);
                        let eighth = s.op(op::SHIFT_LEFT_LOGICAL, u, &[n, c7]);
                        let eight = s.op(op::BITWISE_OR, u, &[seven, eighth]);
                        let to = s.cu(8 * l as u32);
                        let eight = s.op(op::SHIFT_LEFT_LOGICAL, u, &[eight, to]);
                        all = s.op(op::BITWISE_OR, u, &[all, eight]);
                    }
                    all
                };
                let over = |s: &mut Spv, low: u32, high: u32, to: u32| {
                    let to = s.cu(to);
                    let high = s.op(op::SHIFT_LEFT_LOGICAL, u, &[high, to]);
                    s.op(op::BITWISE_OR, u, &[low, high])
                };
                let second = |s: &mut Spv, code: u32, i: u32| { let code = s.imul(code, c2); let i = s.cu(i % 2); s.iadd(code, i) };
                // Its eight words of four magnitudes by their places in the grid, its 32 signs, and what the first and the last 16 weights are multiplied by.
                let (places, signs, by): (Vec<u32>, u32, [u32; 2]) = match codes {
                    Codes::Iq3s => {
                        let (q, signs, t) = (cell(s, j / 2), cell(s, 4 + j / 4), four_of(s, now[find(Of::Tail)]));
                        let ninths = part(s, t[j as usize / 4], 8 * (j % 4), 8);
                        let places = (0..8).map(|i| { let (low, high) = (part(s, q[(j % 2 * 2 + i / 4) as usize], 8 * (i % 4), 8), part(s, ninths, i, 1)); over(s, low, high, 8) }).collect();
                        let ([d, _], scale) = (halves(s, t[3]), part(s, t[2], 4 * j, 4));
                        let a = scaled(s, d, 0.5, scale, 2.0);
                        (places, signs[j as usize % 4], [a; 2])
                    }
                    Codes::Iq3xxs => {
                        let (q, aux) = (cell(s, j / 2), cell(s, 4 + j / 4)[j as usize % 4]);
                        let places = (0..8).map(|i| part(s, q[(j % 2 * 2 + i / 4) as usize], 8 * (i % 4), 8)).collect();
                        let (d, scale) = (d_of(s, Of::Tail), part(s, aux, 28, 4));
                        let (a, sevens) = (scaled(s, d, 0.5, scale, 0.5), [0, 1, 2, 3].map(|l| part(s, aux, 7 * l, 7)));
                        (places, with_eighths(s, sevens), [a; 2])
                    }
                    Codes::Iq2xxs => {
                        let both = cell(s, j / 2);
                        let (q, aux) = (both[j as usize % 2 * 2], both[j as usize % 2 * 2 + 1]);
                        let places = (0..8).map(|i| { let code = part(s, q, 8 * (i / 2), 8); second(s, code, i) }).collect();
                        let (d, scale) = (d_of(s, Of::Tail), part(s, aux, 28, 4));
                        let (a, sevens) = (scaled(s, d, 0.5, scale, 0.25), [0, 1, 2, 3].map(|l| part(s, aux, 7 * l, 7)));
                        (places, with_eighths(s, sevens), [a; 2])
                    }
                    Codes::Iq2xs => {
                        let (both, t) = (cell(s, j / 2), four_of(s, now[find(Of::Tail)]));
                        let q = [both[j as usize % 2 * 2], both[j as usize % 2 * 2 + 1]];
                        let places = (0..8).map(|i| { let code = part(s, q[i as usize / 4], 16 * (i / 2 % 2), 9); second(s, code, i) }).collect();
                        let sevens = [0, 1, 2, 3].map(|l| part(s, q[l as usize / 2], 16 * (l % 2) + 9, 7));
                        let scales = s.select(u, odd, t[2 + j as usize / 4], t[j as usize / 4]);
                        let d = d_of(s, Of::Behind);
                        let by = [0, 4].map(|at| { let scale = part(s, scales, 8 * (j % 4) + at, 4); scaled(s, d, 0.5, scale, 0.25) });
                        (places, with_eighths(s, sevens), by)
                    }
                    _ => {
                        let (q, signs, t) = (cell(s, j / 4)[j as usize % 4], cell(s, 2 + j / 4)[j as usize % 4], four_of(s, now[find(Of::Tail)]));
                        let tops = part(s, t[j as usize / 4], 8 * (j % 4), 8);
                        let places = (0..8).map(|i| { let (low, high) = (part(s, q, 8 * (i / 2), 8), part(s, tops, 2 * (i / 2), 2)); let code = over(s, low, high, 8); second(s, code, i) }).collect();
                        let d = d_of(s, Of::Behind);
                        let by = [0, 4].map(|at| { let scale = part(s, t[2 + j as usize / 4], 8 * (j % 4) + at, 4); scaled(s, d, 0.5, scale, 0.25) });
                        (places, signs, by)
                    }
                };
                for c in 0..2u32 {
                    let a = factor(s, by[c as usize]);
                    let words: Vec<u32> = (4 * c..4 * c + 4)
                        .flat_map(|i| {
                            let p = s.at(op::WORKGROUP, u, entries, places[i as usize]);
                            let four = s.load(u, p);
                            // Weights 0 and 2 of the four, then 1 and 3, each word's signs at its halves' top bits.
                            let two = split(s, four);
                            [0u32, 1].map(|e| {
                                let v = weigh(s, two[e as usize], 0, a, None);
                                let (first, last) = (part(s, signs, 4 * i + e, 1), part(s, signs, 4 * i + e + 2, 1));
                                let c15 = s.cu(15);
                                let first = s.op(op::SHIFT_LEFT_LOGICAL, u, &[first, c15]);
                                let minus = over(s, first, last, 31);
                                s.op(op::BITWISE_XOR, u, &[v, minus])
                            })
                        })
                        .collect();
                    let line = line_of(s, c);
                    put(s, aq, line, rt, own, &words);
                }
                return;
            }
            // The cell of the first of a unit's two vec4, and of the thread's `c`-th.
            let cell = |at: u32, c: u32| if share == 1 { now[find(Of::Cell(at + c))] } else { now[find(Of::Half(at))] };
            if codes == Codes::Q8 {
                let tail = four_of(s, now[find(Of::Tail)]);
                let d = halves(s, tail[j as usize / 2])[j as usize % 2];
                let a = factor(s, d);
                let flip = s.cu(0x8080_8080);
                for c in 0..2 / share {
                    let words: Vec<u32> = four_of(s, cell(2 * j, c))
                        .into_iter()
                        .flat_map(|word| {
                            let t = s.op(op::BITWISE_XOR, u, &[word, flip]);
                            split(s, t).map(|two| weigh(s, two, 128, a, None))
                        })
                        .collect();
                    let line = line_of(s, c);
                    put(s, aq, line, rt, own, &words);
                }
                return;
            }
            let (low_at, high_at, shift, top_shift, mask, less) = match codes {
                Codes::Q4k => (1 + j / 2 * 2, None, 4 * (j % 2), 0, 0, 0),
                Codes::Q5k => (3 + j / 2 * 2, Some(1), 4 * (j % 2), j, 0x0101_0101, 0),
                Codes::Q3k => (2 + j / 4 * 2, Some(0), 2 * (j % 4), j, 0x0101_0101, 4),
                Codes::Q2k => (1 + j / 4 * 2, None, 2 * (j % 4), 0, 0, 0),
                _ => (j / 4 * 4 + j % 2 * 2, Some(8 + j / 4 * 2), j % 4 / 2 * 4, j % 4 * 2, 0x0303_0303, 32),
            };
            // A code's low bits in its byte, and where its high ones go: four and two, or two and one.
            let (low_bits, high_to) = if matches!(codes, Codes::Q3k | Codes::Q2k) { (0x0303_0303, 2) } else { (0x0f0f_0f0f, 4) };
            assert!(share == 1 || !matches!(codes, Codes::Q3k | Codes::Q2k), "a thread a row");
            let heads = four_of(s, now[find(match codes {
                Codes::Q6k => Of::Cell(12),
                Codes::Q3k => Of::Tail,
                _ => Of::Cell(0),
            })]);
            for c in 0..2 / share {
                let (a, b0) = if codes == Codes::Q6k {
                    // d: half blk % 2 of word blk / 2 % 4 of the vec4 behind the blocks; the scale: byte 2 j + c of 16.
                    let tail = four_of(s, now[find(Of::Tail)]);
                    let blk = s.iadd(r_blocks, b8);
                    let half = s.umod(blk, c2);
                    let half = s.ieq(half, c1);
                    let of = s.udiv(blk, c2);
                    let of = s.umod(of, c4);
                    let (is0, is1, is2) = (s.ieq(of, c0), s.ieq(of, c1), s.ieq(of, c2));
                    let word = s.select(u, is2, tail[2], tail[3]);
                    let word = s.select(u, is1, tail[1], word);
                    let word = s.select(u, is0, tail[0], word);
                    let [lo, hi] = halves(s, word);
                    let d = s.select(f, half, hi, lo);
                    let place = 2 * j + c;
                    let word = s.bitcast(i, heads[place as usize / 4]);
                    let at = s.cu(8 * (place % 4));
                    let at = if share == 1 { at } else {
                        let more = s.imul(which, c8);
                        s.iadd(at, more)
                    };
                    let sc = s.op(op::BIT_FIELD_S_EXTRACT, i, &[word, at, c8]);
                    let sc = s.op(op::CONVERT_S_TO_F, f, &[sc]);
                    let a = s.fmul(d, sc);
                    (factor(s, a), None)
                } else if codes == Codes::Q3k {
                    // Scale g = 2 j + c of 16, as kquant_kernels' `scale3` takes it from the 12 bytes; d behind them.
                    let g = 2 * j + c;
                    let low = part(s, heads[(g % 8 / 4) as usize], 8 * (g % 4) + 4 * (g / 8), 4);
                    let top = part(s, heads[2], 8 * (g % 4) + 2 * (g / 4), 2);
                    let top = s.op(op::SHIFT_LEFT_LOGICAL, u, &[top, c4]);
                    let sc = s.op(op::BITWISE_OR, u, &[low, top]);
                    let sc = s.op(op::CONVERT_U_TO_F, f, &[sc]);
                    let middle = s.cf(-32.0);
                    let sc = s.fadd(sc, middle);
                    let [d, _] = halves(s, heads[3]);
                    let a = s.fmul(d, sc);
                    (factor(s, a), None)
                } else if codes == Codes::Q2k {
                    // Byte 2 j + c of the 16: its scale and its minimum; d and dmin: word blk % 4 of the vec4 behind the blocks.
                    let tail = four_of(s, now[find(Of::Tail)]);
                    let blk = s.iadd(r_blocks, b8);
                    let of = s.umod(blk, c4);
                    let (is0, is1, is2) = (s.ieq(of, c0), s.ieq(of, c1), s.ieq(of, c2));
                    let word = s.select(u, is2, tail[2], tail[3]);
                    let word = s.select(u, is1, tail[1], word);
                    let word = s.select(u, is0, tail[0], word);
                    let [d, dmin] = halves(s, word);
                    let at = 16 * (j % 2) + 8 * c;
                    let (sc, m) = (part(s, heads[j as usize / 2], at, 4), part(s, heads[j as usize / 2], at + 4, 4));
                    let (sc, m) = (s.op(op::CONVERT_U_TO_F, f, &[sc]), s.op(op::CONVERT_U_TO_F, f, &[m]));
                    let a = s.fmul(d, sc);
                    let least = s.fmul(dmin, m);
                    let least = s.fneg(least);
                    (factor(s, a), Some(factor(s, least)))
                } else {
                    let [d, dmin] = halves(s, heads[0]);
                    let (sc, m) = if j < 4 {
                        (part(s, heads[1], 8 * j, 6), part(s, heads[2], 8 * j, 6))
                    } else {
                        let at = 8 * (j - 4);
                        let (b15, b_top) = (part(s, heads[3], at, 4), part(s, heads[3], at + 4, 4));
                        let (c_hi, a_hi) = (part(s, heads[1], at + 6, 2), part(s, heads[2], at + 6, 2));
                        let (c_hi, a_hi) = (s.op(op::SHIFT_LEFT_LOGICAL, u, &[c_hi, c4]), s.op(op::SHIFT_LEFT_LOGICAL, u, &[a_hi, c4]));
                        (s.op(op::BITWISE_OR, u, &[b15, c_hi]), s.op(op::BITWISE_OR, u, &[b_top, a_hi]))
                    };
                    let (sc, m) = (s.op(op::CONVERT_U_TO_F, f, &[sc]), s.op(op::CONVERT_U_TO_F, f, &[m]));
                    let a = s.fmul(d, sc);
                    let least = s.fmul(dmin, m);
                    let least = s.fneg(least);
                    (factor(s, a), Some(factor(s, least)))
                };
                let lows = four_of(s, cell(low_at, c));
                let highs = high_at.map(|at| four_of(s, cell(at, c)));
                let (low_mask, mask, shift, top_shift) = (s.cu(low_bits), s.cu(mask), s.cu(shift), s.cu(top_shift));
                let high_to = s.cu(high_to);
                let words: Vec<u32> = (0..4usize)
                    .flat_map(|m| {
                        let q = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[lows[m], shift]);
                        let mut q = s.op(op::BITWISE_AND, u, &[q, low_mask]);
                        if let Some(highs) = &highs {
                            let top = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[highs[m], top_shift]);
                            let top = s.op(op::BITWISE_AND, u, &[top, mask]);
                            let top = s.op(op::SHIFT_LEFT_LOGICAL, u, &[top, high_to]);
                            q = s.op(op::BITWISE_OR, u, &[q, top]);
                        }
                        split(s, q).map(|two| weigh(s, two, less, a, b0))
                    })
                    .collect();
                let line = line_of(s, c);
                put(s, aq, line, rt, own, &words);
            }
        };
        let start = |s: &mut Spv, line: u32, size: u32, t: u32| {
            let two = s.cu(size * 2);
            let from = s.imul(line, two);
            let t = s.imul(t, c32);
            s.iadd(from, t)
        };
        // `after`: what follows a line's products, whose inputs' registers are free then.
        let products = |s: &mut Spv, parity: u32, after: &dyn Fn(&mut Spv, usize)| {
            for line in 0..k {
                let l = s.cu(parity * k + line);
                let a: Vec<u32> = (0..tr)
                    .map(|t| {
                        let t = s.cu(t);
                        let t = s.iadd(row_tile, t);
                        let at = start(s, l, rt, t);
                        let p = s.at(op::WORKGROUP, u4, aq, at);
                        s.mload(ma, p, op::ROW_MAJOR, c2)
                    })
                    .collect();
                for q in 0..tp as usize {
                    let work = |s: &mut Spv| {
                        let mut numbers = vec![];
                        for &var in &bs[line as usize][q] {
                            for word in four_of(s, var) {
                                let two = s.bitcast(h2, word);
                                for c in 0..2u32 {
                                    numbers.push(s.op(op::COMPOSITE_EXTRACT, h, &[two, c]));
                                }
                            }
                        }
                        let b = lay::factor(s, mb, g, &numbers);
                        for ((a, held), &live) in a.iter().zip(&held).zip(&rowed) {
                            let add = |s: &mut Spv| {
                                let before = s.load(mc, held[q]);
                                let after = s.mma(mc, *a, b, before, 0);
                                s.store(held[q], after);
                            };
                            match live {
                                Some(live) => s.when(live, add),
                                None => add(s),
                            }
                        }
                    };
                    match filled[q] {
                        Some(live) => s.when(live, work),
                        None => work(s),
                    }
                }
                after(s, line as usize);
            }
        };
        let get = |s: &mut Spv, b8: u32, n: usize| {
            if cut & super::CUT_WEIGHTS == 0 {
                let v = ask(s, b8, cells[n].0);
                s.store(next[n], v);
            }
        };
        // Block 0's cells that are asked for before the block begins, then its first step whole.
        let take = |s: &mut Spv, js: &[u32]| {
            for (n, &(_, first)) in cells.iter().enumerate() {
                if js.iter().any(|&j| j % ahead == 0 && first / ahead == j / ahead) {
                    let v = s.load(u4, next[n]);
                    s.store(now[n], v);
                }
            }
        };
        let all = part_blocks;
        // What the step's units need `ahead` units on, of this block (a value) or the next, where there is one.
        let ask_ahead = |s: &mut Spv, b8: u32, js: &[u32]| {
            let due = |first: u32| js.iter().any(|&j| j % ahead == 0 && (j / ahead + 1) % (8 / ahead) == first / ahead); // a group of `ahead` units together, as the one before it begins
            (0..cells.len()).filter(|&n| due(cells[n].1) && cells[n].1 >= ahead).for_each(|n| get(s, b8, n));
            let after: Vec<usize> = (0..cells.len()).filter(|&n| due(cells[n].1) && cells[n].1 < ahead).collect();
            if !after.is_empty() {
                let next_block = s.iadd(b8, c1);
                let more = s.ult(next_block, all);
                s.when(more, |s| after.iter().for_each(|&n| get(s, next_block, n)));
            }
        };
        (0..cells.len()).filter(|&n| cells[n].1 < ahead).for_each(|n| get(s, c0, n));
        let of: Vec<u32> = units_of(0).iter().map(|&j| s.cu(j)).collect();
        fetch_x(s, &of, None);
        take(s, &units_of(0));
        units_of(0).iter().enumerate().for_each(|(e, &j)| decode(s, c0, j, e as u32, 0));
        ask_ahead(s, c0, &units_of(0));
        meet(s);
        s.range(c0, all, c1, |s, b8| {
            let b_units = s.imul(b8, c8);
            for step in 0..steps {
                let last = step + 1 == steps;
                let js = units_of((step + 1) % steps);
                // The next step's codes into the other half of workgroup memory, its inputs asked for behind this one's products.
                let make = |s: &mut Spv, b8: u32| {
                    take(s, &js);
                    js.iter().enumerate().for_each(|(e, &j)| decode(s, b8, j, e as u32, (step + 1) % 2));
                    ask_ahead(s, b8, &js);
                };
                let more = if last {
                    let next_block = s.iadd(b8, c1);
                    let more = s.ult(next_block, all);
                    s.when(more, |s| make(s, next_block));
                    more
                } else {
                    s.when(open, |s| make(s, b8));
                    open
                };
                let of: Vec<u32> = js
                    .iter()
                    .map(|&j| {
                        let j = s.cu(j + if last { 8 } else { 0 });
                        s.iadd(b_units, j)
                    })
                    .collect();
                // A run's of a line are asked for as soon as the line's products are done, its registers free: a sixth less time for Q8_0's; the experts'
                // gain nothing by it.
                if !matches!(by, Rows::Run { .. }) != (cut & 128 != 0) {
                    products(s, step % 2, &|_, _| {});
                    s.when(more, |s| fetch_x(s, &of, None));
                } else {
                    products(s, step % 2, &|s, line| s.when(more, |s| fetch_x(s, &of, Some(line))));
                }
                meet(s);
            }
        });
        let (row_size, row_at) = match by {
            _ if parts > 1 => (parts * rows, 0),
            Rows::Run { row, at } => (row, at),
            Rows::Expert { .. } | Rows::Pairs { .. } => (rows, 0),
        };
        let more = (parts > 1).then(|| {
            let size = s.cu(rows);
            s.imul(gz, size)
        });
        let end = End { held: &held, tr, tp, mc, lanes, lane, row_tile, pos_tile, first, to, count, rbase, rows, row_size, row_at, more, y, lds: aq, by, pairs: xrow, out, tiled: tiled || both };
        match mix {
            Some([n, halves]) => mixed_end(s, &end, n, halves),
            None => ending(s, &end),
        }
    });
    s.finish()
}

/// The product of a matrix whose weights are bf16, two a word in their order, or f32 with `wide` (the routers'), with inputs as 16-bit floats (`HALVE`'s
/// order without tables): on the bindings of a run's product, y [position][part][rows] (`Out::Parts`). A bf16 weight times 256 is a 16-bit float as it is, an
/// f32 one is rounded to the nearest. One subgroup a
/// workgroup, 64 rows and 16 `tp` positions: each thread reads its row of a tile and its position straight into the units' registers, a line of 16 ahead.
/// Dispatch (positions over 16 `tp`, rows over 64, `parts`).
pub fn bf16(rows: u32, cols: u32, tp: u32, parts: u32, wide: bool) -> Vec<u32> {
    let (tr, wave) = (4, super::WAVE);
    assert!(cols.is_multiple_of(16 * parts));
    let mut s = Spv::new([wave, 1, 1], &[op::FLOAT16, op::GROUP_NON_UNIFORM, op::COOPERATIVE_MATRIX], &["SPV_KHR_cooperative_matrix"]);
    let (u, f, h) = (s.u32t(), s.f32t(), s.f16t());
    let h2 = s.ty(op::TYPE_VECTOR, &[h, 2]);
    let u3 = s.ty(op::TYPE_VECTOR, &[u, 3]);
    let u4 = s.ty(op::TYPE_VECTOR, &[u, 4]);
    let pp = s.uniform4(0);
    let (w, x, y) = (s.storage(1, u4, 16), s.storage(2, u4, 16), s.storage(3, f, 4));
    let group = s.builtin(u3, op::WORKGROUP_ID);
    let lane = s.builtin(u, op::SUBGROUP_LOCAL_INVOCATION_ID);
    let lds = s.shared(u4, 16 * 64 / 4);
    let (ma, mb, mc) = (s.mat(h, op::USE_A), s.mat(h, op::USE_B), s.mat(f, op::USE_ACC));
    let zero = s.cf(0.0);
    let zc = s.fill(mc, zero);
    let [c0, c1, c16] = [0, 1, 16].map(|v| s.cu(v));
    let [gx, gy, gz] = [0, 1, 2].map(|e| s.op(op::COMPOSITE_EXTRACT, u, &[group, e]));
    let held: Vec<Vec<u32>> = (0..tr).map(|_| (0..tp).map(|_| s.local(mc)).collect()).collect();
    // The vec4 of a line of 16 weights, and of 16 inputs.
    let (na, nb) = (if wide { 4 } else { 2 }, 2);
    let next_a: Vec<Vec<u32>> = (0..tr).map(|_| (0..na).map(|_| s.local(u4)).collect()).collect();
    let next_b: Vec<Vec<u32>> = (0..tp).map(|_| (0..nb).map(|_| s.local(u4)).collect()).collect();
    for &v in held.iter().flatten() {
        s.store(v, zc);
    }
    let count = s.field(pp, 1);
    let last_row = s.cu(rows - 1);
    let (g, within) = (s.udiv(lane, c16), s.umod(lane, c16));
    let size = s.cu(16 * tp);
    let first = s.imul(gx, size);
    let c64 = s.cu(64);
    let rbase = s.imul(gy, c64);
    let lines = cols / 16 / parts;
    // Where this thread's row of each tile and its position of each begin in their buffers, whose lines take `each` vec4.
    let place = |s: &mut Spv, base: u32, tile: u32, last: u32, each: u32| {
        let row_size = s.cu(cols / 16 * each);
        let over = s.cu(each * lines);
        let part = s.imul(gz, over); // the part's first vec4 of a row
        let o = s.cu(16 * tile);
        let at = s.iadd(base, o);
        let at = s.iadd(at, within);
        let at = s.umin(at, last);
        let at = s.imul(at, row_size);
        s.iadd(at, part)
    };
    let rows_at: Vec<u32> = (0..tr).map(|t| place(&mut s, rbase, t, last_row, na)).collect();
    // The inputs lie by tiles of 16 positions (`HALVE` with TILED = 1).
    let xs_at: Vec<u32> = (0..tp)
        .map(|q| {
            let (tiles, q) = (s.cu(tp), s.cu(q));
            let tile = s.imul(gx, tiles);
            let tile = s.iadd(tile, q);
            let row_size = s.cu(cols / 16 * nb);
            let at = s.imul(tile, row_size);
            let over = s.cu(nb * lines);
            let part = s.imul(gz, over);
            let at = s.iadd(at, part);
            let at = s.imul(at, c16);
            s.iadd(at, within)
        })
        .collect();
    let live: Vec<Option<u32>> = (0..tr)
        .map(|t| {
            let o = s.cu(16 * t);
            let from = s.iadd(rbase, o);
            let all = s.cu(rows);
            (t > 0 && !rows.is_multiple_of(64)).then(|| s.ult(from, all))
        })
        .collect();
    let ask = |s: &mut Spv, line: u32| {
        for (from, places, into, each, apart) in [(w, &rows_at, &next_a, na, 1), (x, &xs_at, &next_b, nb, 16)] {
            let each = s.cu(each * apart);
            let at = s.imul(line, each);
            for (&place, vars) in places.iter().zip(into) {
                let at = s.iadd(place, at);
                for (e, &var) in vars.iter().enumerate() {
                    let o = s.cu(e as u32 * apart);
                    let at = s.iadd(at, o);
                    let p = s.at(op::STORAGE_BUFFER, u4, from, at);
                    let v = s.load(u4, p);
                    s.store(var, v);
                }
            }
        }
    };
    ask(&mut s, c0);
    let all = s.cu(lines);
    s.range(c0, all, c1, |s, line| {
        let words = |s: &mut Spv, vars: &[u32]| -> Vec<u32> {
            vars.iter()
                .flat_map(|&var| {
                    let v = s.load(u4, var);
                    (0..4).map(|m| s.op(op::COMPOSITE_EXTRACT, u, &[v, m])).collect::<Vec<_>>()
                })
                .collect()
        };
        let a_words: Vec<Vec<u32>> = next_a.iter().map(|vars| words(s, vars)).collect();
        let b_words: Vec<Vec<u32>> = next_b.iter().map(|vars| words(s, vars)).collect();
        let next = s.iadd(line, c1);
        let more = s.ult(next, all);
        s.when(more, |s| ask(s, next));
        let b: Vec<u32> = b_words
            .iter()
            .map(|words| {
                let mut numbers = vec![];
                for &word in words {
                    let two = s.bitcast(h2, word);
                    for c in 0..2u32 {
                        numbers.push(s.op(op::COMPOSITE_EXTRACT, h, &[two, c]));
                    }
                }
                lay::factor(s, mb, g, &numbers)
            })
            .collect();
        for ((words, held), &live) in a_words.iter().zip(&held).zip(&live) {
            let work = |s: &mut Spv| {
                // The weights in the inputs' order: numbers 0 and 2, 1 and 3 of each four.
                let mut numbers = [0; 16];
                let upper = s.cu(0xffff_0000);
                let by = s.cf(256.0);
                let all: Vec<u32> = match wide {
                    true => words.clone(),
                    false => words.iter().flat_map(|&word| [s.op(op::SHIFT_LEFT_LOGICAL, u, &[word, c16]), s.op(op::BITWISE_AND, u, &[word, upper])]).collect(),
                };
                for (number, bits) in all.into_iter().enumerate() {
                    let v = s.bitcast(f, bits);
                    let v = s.fmul(v, by);
                    let v = s.op(op::F_CONVERT, h, &[v]);
                    let to = number / 4 * 4 + [0, 2, 1, 3][number % 4];
                    numbers[to] = v;
                }
                let a = lay::factor(s, ma, g, &numbers);
                for (&b, &held) in b.iter().zip(held) {
                    let before = s.load(mc, held);
                    let after = s.mma(mc, a, b, before, 0);
                    s.store(held, after);
                }
            };
            match live {
                Some(live) => s.when(live, work),
                None => work(s),
            }
        }
    });
    let size = s.cu(rows);
    let more = (parts > 1).then(|| s.imul(gz, size));
    ending(&mut s, &End { held: &held, tr, tp, mc, lanes: super::WAVE, lane, row_tile: c0, pos_tile: c0, first, to: first, count, rbase, rows, row_size: parts * rows, row_at: 0, more, y, lds, by: Rows::Run { row: rows, at: 0 }, pairs: 0, out: Out::Parts(parts), tiled: false });
    s.finish()
}

/// The sums of `bf16`'s parts into a product's y. Dispatch (ceil(ROWS / 64), count).
pub const PARTS_SUM: &str = "
struct Pos { pos: u32, count: u32, copy: u32, to: u32 }
override ROWS: u32;
override PARTS: u32;
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> c: array<f32>;                // [position][PARTS][ROWS]
@group(0) @binding(2) var<storage, read_write> y: array<f32>;          // [position][ROWS]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= ROWS || id.y >= pp.count) {
        return;
    }
    var v = 0.0;
    for (var part = 0u; part < PARTS; part++) {
        v += c[(id.y * PARTS + part) * ROWS + id.x];
    }
    y[id.y * ROWS + id.x] = v;
}
";

/// Two f32 as the 16-bit floats nearest to them, in a word. (PackHalf2x16 cuts their last bits off on AMD's driver, v_cvt_pk_rtz_f16_f32: twice the error,
/// and always toward zero.)
fn nearest(s: &mut Spv, a: u32, b: u32) -> u32 {
    let (u, h) = (s.u32t(), s.f16t());
    let h2 = s.ty(op::TYPE_VECTOR, &[h, 2]);
    let two = [a, b].map(|v| s.op(op::F_CONVERT, h, &[v]));
    let two = s.op(op::COMPOSITE_CONSTRUCT, h2, &two);
    s.bitcast(u, two)
}

/// `nearest` in WGSL, for the kernels that write 16-bit floats: the value is rounded by hand, so that whichever way the driver packs it nothing is left to cut.
pub(crate) const NEAREST: &str = "
fn nearest(v: vec2<f32>) -> u32 {
    return pack2x16float(bitcast<vec2<f32>>((bitcast<vec2<u32>>(v) + vec2<u32>(0x1000u)) & vec2<u32>(0xffffe000u)));
}
";

/// SPIR-V's OpCompositeInsert.
const COMPOSITE_INSERT: u32 = 82;

/// The kernel that makes `direct`'s inputs: x [position][ROW vec4 of f32] as 16-bit floats, two a word, in the order in which the codes' weights lie
/// in workgroup memory: numbers 0 and 2, 1 and 3 of each four, or with TABLES = 1 (IQ4_XS) numbers j and 16 + j of a unit. With TILED = 1 not a position behind
/// the other but by tiles of 16 positions, halves [tile][ROW / 2][position], as `Lines::tiled` takes them.
pub fn halve() -> String {
    [NEAREST, HALVE].concat()
}

const HALVE: &str = "
struct Pos { pos: u32, count: u32, copy: u32, to: u32 }
@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> halves: array<vec4<u32>>;
override ROW: u32;
override TABLES: u32;
override TILED: u32;

fn place(t: u32, o: u32) -> u32 {
    if (TILED == 1u) {
        return (t / 16u * (ROW / 2u) + o) * 16u + t % 16u;
    }
    return t * (ROW / 2u) + o;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let t = group.x + group.y; // one of them 0: a job may count its positions in either
    if (t >= pp.count) {
        return;
    }
    let start = t * ROW;
    for (var o = lane; o < ROW / 2u; o += 256u) {
        var a: vec4<f32>;
        var b: vec4<f32>;
        if (TABLES == 1u) {
            a = x[start + o / 4u * 8u + o % 4u];
            b = x[start + o / 4u * 8u + 4u + o % 4u];
            halves[place(t, o)] = vec4<u32>(nearest(vec2<f32>(a.x, b.x)), nearest(vec2<f32>(a.y, b.y)), nearest(vec2<f32>(a.z, b.z)), nearest(vec2<f32>(a.w, b.w)));
        } else {
            a = x[start + 2u * o];
            b = x[start + 2u * o + 1u];
            halves[place(t, o)] = vec4<u32>(nearest(a.xz), nearest(a.yw), nearest(b.xz), nearest(b.yw));
        }
    }
}
";

/// qwen4_kernels::many_sum of outputs in 16-bit floats, two a word in their order. Dispatch (D / 512, count).
pub const SUM: &str = "
override D: u32;
override USED: u32;
const NONE = 0xffffffffu;

@group(0) @binding(0) var<storage, read> take: array<u32>;             // [position][USED]
@group(0) @binding(1) var<storage, read> picked: array<u32>;           // [position][3 USED]
@group(0) @binding(2) var<storage, read> out: array<vec4<u32>>;        // [pair][D / 8]
@group(0) @binding(3) var<storage, read_write> mix: array<vec4<f32>>;  // [position][D / 4]

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let t = id.y;
    let at = t * (D / 4u) + 2u * id.x;
    var a = mix[at];
    var b = mix[at + 1u];
    for (var j = 0u; j < USED; j++) {
        let pair = take[t * USED + j];
        if (pair != NONE) {
            let v = out[pair * (D / 8u) + id.x];
            let w = vec4<f32>(bitcast<f32>(picked[(3u * t + 1u) * USED + j]));
            a = fma(w, vec4<f32>(unpack2x16float(v.x), unpack2x16float(v.y)), a);
            b = fma(w, vec4<f32>(unpack2x16float(v.z), unpack2x16float(v.w)), b);
        }
    }
    mix[at] = a;
    mix[at + 1u] = b;
}
";

/// GLSL.std.450's Tanh and FMax.
const GLSL_TANH: u32 = 21;
const GLSL_F_MAX: u32 = 40;

/// Vec4 of workgroup memory that `ending` takes: 16 positions of each subgroup's rows.
fn ends(rt: u32, pt: u32, tp: u32) -> u32 {
    rt * pt / (4 * tp)
}

/// What the end of a kernel takes (`ending`).
pub(crate) struct End<'a> {
    pub held: &'a [Vec<u32>],
    pub tr: u32,
    pub tp: u32,
    pub mc: u32,
    /// The threads of a subgroup, and which of them the thread is.
    pub lanes: u32,
    pub lane: u32,
    pub row_tile: u32,
    pub pos_tile: u32,
    pub first: u32,
    /// The first place of its outputs: `first`, or an expert's column's own.
    pub to: u32,
    pub count: u32,
    pub rbase: u32,
    pub rows: u32,
    pub row_size: u32,
    pub row_at: u32,
    /// A value to add to `row_at`.
    pub more: Option<u32>,
    pub y: u32,
    /// Workgroup memory of vec4 of u32, of at least 16 KB a subgroup's 64 x 64 sums, or 4 KB a tile of positions of 64 rows: each subgroup takes its own part.
    pub lds: u32,
    pub by: Rows,
    /// `Rows::Pairs`' two words a pair.
    pub pairs: u32,
    pub out: Out,
    /// Hidden values and activations by tiles of 16 pairs, as a kernel whose inputs lie so takes them.
    pub tiled: bool,
}

/// The sums of a subgroup's tiles into y, 1 / 256 of each: a tile of positions at a time goes through workgroup memory, [position][row], and each thread writes
/// four neighbouring rows, so that a subgroup writes whole cache lines. (A thread holds rows 4 j + t / 16 of a tile: written from there each store
/// touched sixteen lines, and the experts' last products took three times as long.)
pub(crate) fn ending(s: &mut Spv, e: &End) {
    let (u, f) = (s.u32t(), s.f32t());
    let u4 = s.ty(op::TYPE_VECTOR, &[u, 4]);
    let [c0, c1, c2, c4, c16] = [0, 1, 2, 4, 16].map(|v| s.cu(v));
    let wave = s.builtin(u, op::SUBGROUP_ID);
    let own_rows = 16 * e.tr; // rows of the subgroup
    // The subgroup's part: 16 positions of its rows, in vec4.
    let part = s.cu(16 * own_rows / 4);
    let base = s.imul(wave, part);
    let (g, n) = (s.udiv(e.lane, c16), s.umod(e.lane, c16));
    let down = s.cf(1.0 / 256.0);
    let meet = |s: &mut Spv| {
        let (sub, sem) = (s.cu(3), s.cu(0x108));
        s.act(op::CONTROL_BARRIER, &[sub, sub, sem]);
    };
    let (rows_c, last_row, row_size, row_at) = (s.cu(e.rows), s.cu(e.rows - 1), s.cu(e.row_size), s.cu(e.row_at));
    let word = |s: &mut Spv, at: u32, comp: u32| {
        let p = s.ptr(op::WORKGROUP, u);
        s.op(op::ACCESS_CHAIN, p, &[e.lds, at, comp])
    };
    for q in 0..e.tp {
        // In: row 16 t + 4 a + b (`lay::row`) of position n at vec4 (n rows + row) / 4, component b.
        for t in 0..e.tr {
            let sum = s.load(e.mc, e.held[t as usize][q as usize]);
            for j in 0..256 / e.lanes {
                let v = s.op(op::COMPOSITE_EXTRACT, f, &[sum, j]);
                let v = s.fmul(v, down);
                let v = s.bitcast(u, v);
                let quarter = s.cu(own_rows / 4);
                let at = s.imul(n, quarter);
                let (a, b) = if e.lanes == 32 { let row = lay::row_in(s, 32, g, j); (s.udiv(row, c4), s.umod(row, c4)) } else { lay::row(s, g, j) };
                let tile = s.cu(4 * t);
                let place = s.iadd(tile, a);
                let at = s.iadd(at, place);
                let at = s.iadd(base, at);
                let p = word(s, at, b);
                s.store(p, v);
            }
        }
        meet(s);
        // Out: thread l takes vec4 l, l + 64, ... of the 16 positions' rows.
        let tile = s.cu(q);
        let tile = s.iadd(e.pos_tile, tile);
        let p16 = s.imul(tile, c16);
        if !matches!(e.out, Out::Floats | Out::Parts(_)) {
            halved_end(s, e, base, p16);
            meet(s);
            continue;
        }
        for k in 0..(16 * own_rows / 4).div_ceil(e.lanes) {
            let o = s.cu(k * e.lanes);
            let l = s.iadd(e.lane, o);
            let quarter = s.cu(own_rows / 4);
            let (pos, four) = (s.udiv(l, quarter), s.umod(l, quarter));
            let p = s.iadd(p16, pos);
            let to = s.iadd(e.to, p);
            let inside = match e.by {
                Rows::Run { .. } => s.ult(to, e.count),
                Rows::Expert { .. } | Rows::Pairs { .. } => s.ult(p, e.count),
            };
            let at = s.iadd(base, l);
            let from = s.at(op::WORKGROUP, u4, e.lds, at);
            let v = s.load(u4, from);
            let own = s.imul(e.row_tile, c16);
            let r = s.imul(four, c4);
            let r = s.iadd(own, r);
            let r = s.iadd(e.rbase, r);
            let to = if matches!(e.by, Rows::Pairs { y: true, .. }) {
                let last = s.op(op::I_SUB, u, &[e.count, c1]);
                let own = s.umin(p, last); // past the column its last pair's, which is not written
                let own = s.iadd(e.first, own);
                let own = s.imul(own, c2);
                let own = s.iadd(own, c1);
                let own = s.at(op::STORAGE_BUFFER, u, e.pairs, own);
                s.load(u, own)
            } else {
                to
            };
            let to = s.imul(to, row_size);
            let to = s.iadd(to, row_at);
            let to = if let Some(more) = e.more { s.iadd(to, more) } else { to };
            s.when(inside, |s| {
                for (c, cc) in [c0, c1, c2].into_iter().chain([0]).enumerate() {
                    let cc = if c == 3 { s.cu(3) } else { cc };
                    let r = s.iadd(r, cc);
                    let one = s.op(op::COMPOSITE_EXTRACT, u, &[v, c as u32]);
                    let one = s.bitcast(f, one);
                    let store = |s: &mut Spv, r: u32| {
                        let at = s.iadd(to, r);
                        let p = s.at(op::STORAGE_BUFFER, f, e.y, at);
                        s.store(p, one);
                    };
                    // Where the rows are whole tiles no row lies past the last.
                    if e.rows.is_multiple_of(16 * e.tr) {
                        store(s, r);
                    } else {
                        let live = s.ult(r, rows_c);
                        s.when(live, |s| store(s, r));
                    }
                }
            });
        }
        meet(s);
    }
    let _ = last_row;
}

/// `ending`'s writes where they are 16-bit floats: from vec4 `base` of workgroup memory, [position][row], the 16 positions from the workgroup's `p16`-th on, a
/// vec4 of eight numbers at a time.
fn halved_end(s: &mut Spv, e: &End, base: u32, p16: u32) {
    let (u, f) = (s.u32t(), s.f32t());
    let u4 = s.ty(op::TYPE_VECTOR, &[u, 4]);
    let [c2, c4, c8, c16] = [2, 4, 8, 16].map(|v| s.cu(v));
    let held_rows = 16 * e.tr;
    let own_rows = if matches!(e.out, Out::Halves | Out::Hidden { .. }) { held_rows } else { held_rows / 2 };
    let eights = own_rows / 8; // vec4 written a position
    assert!(e.rows.is_multiple_of(own_rows), "{} rows in tiles of {own_rows}", e.rows);
    for k in 0..(16 * eights).div_ceil(e.lanes) {
        let o = s.cu(k * e.lanes);
        let l = s.iadd(e.lane, o);
        let eights_c = s.cu(eights);
        let (pos, o) = (s.udiv(l, eights_c), s.umod(l, eights_c));
        let p = s.iadd(p16, pos);
        let to = s.iadd(e.to, p);
        let inside = match e.by {
            Rows::Run { .. } => s.ult(to, e.count),
            Rows::Expert { .. } | Rows::Pairs { .. } => s.ult(p, e.count),
        };
        let all = s.cu(16 * eights);
        let some = s.ult(l, all);
        let inside = s.and(inside, some);
        s.when(inside, |s| {
            let quarter = s.cu(held_rows / 4);
            let line = s.imul(pos, quarter);
            let line = s.iadd(base, line);
            // Vec4 `at` of the position's rows, in f32.
            let four = |s: &mut Spv, at: u32| -> Vec<u32> {
                let at = s.iadd(line, at);
                let p = s.at(op::WORKGROUP, u4, e.lds, at);
                let v = s.load(u4, p);
                (0..4)
                    .map(|c| {
                        let one = s.op(op::COMPOSITE_EXTRACT, u, &[v, c]);
                        s.bitcast(f, one)
                    })
                    .collect()
            };
            let packed = |s: &mut Spv, a: u32, b: u32| -> u32 {
                nearest(s, a, b)
            };
            let words: Vec<u32> = match e.out {
                Out::Hidden { tables } => {
                    let phi = |s: &mut Spv, at: u32| -> Vec<u32> {
                        four(s, at).into_iter().map(|v| {
                            let (none, down, up) = (s.cf(0.0), s.cf(1.0 / 16.0), s.cf(16.0));
                            let v = s.glsl(GLSL_F_MAX, f, &[v, none]);
                            let v = s.fmul(v, down);
                            let v = s.glsl(GLSL_TANH, f, &[v]);
                            let v = s.fmul(v, up);
                            s.fmul(v, v)
                        }).collect()
                    };
                    if tables {
                        let of = s.udiv(o, c4);
                        let of = s.imul(of, c8);
                        let within = s.umod(o, c4);
                        let at = s.iadd(of, within);
                        let a = phi(s, at);
                        let at = s.iadd(at, c4);
                        let b = phi(s, at);
                        (0..4).map(|c| packed(s, a[c], b[c])).collect()
                    } else {
                        let at = s.imul(o, c2);
                        let a = phi(s, at);
                        let one = s.cu(1);
                        let at = s.iadd(at, one);
                        let b = phi(s, at);
                        vec![packed(s, a[0], a[2]), packed(s, a[1], a[3]), packed(s, b[0], b[2]), packed(s, b[1], b[3])]
                    }
                }
                Out::Activation { tables, .. } => {
                    // silu(gate) up of four neighbours, up's rows behind gate's.
                    let act = |s: &mut Spv, at: u32| -> Vec<u32> {
                        let g = four(s, at);
                        let over = s.cu(own_rows / 4);
                        let at = s.iadd(at, over);
                        let up = four(s, at);
                        g.into_iter()
                            .zip(up)
                            .map(|(g, up)| {
                                let minus = s.fneg(g);
                                let power = s.exp(minus);
                                let one = s.cf(1.0);
                                let under = s.fadd(one, power);
                                let v = s.fdiv(g, under);
                                s.fmul(v, up)
                            })
                            .collect()
                    };
                    if tables {
                        // Numbers j and 16 + j of each 32.
                        let of = s.udiv(o, c4);
                        let of = s.imul(of, c8);
                        let within = s.umod(o, c4);
                        let at = s.iadd(of, within);
                        let a = act(s, at);
                        let at = s.iadd(at, c4);
                        let b = act(s, at);
                        (0..4).map(|c| packed(s, a[c], b[c])).collect()
                    } else {
                        let at = s.imul(o, c2);
                        let a = act(s, at);
                        let one = s.cu(1);
                        let at = s.iadd(at, one);
                        let b = act(s, at);
                        vec![packed(s, a[0], a[2]), packed(s, a[1], a[3]), packed(s, b[0], b[2]), packed(s, b[1], b[3])]
                    }
                }
                _ => {
                    let at = s.imul(o, c2);
                    let a = four(s, at);
                    let one = s.cu(1);
                    let at = s.iadd(at, one);
                    let b = four(s, at);
                    vec![packed(s, a[0], a[1]), packed(s, a[2], a[3]), packed(s, b[0], b[1]), packed(s, b[2], b[3])]
                }
            };
            let v = s.op(op::COMPOSITE_CONSTRUCT, u4, &words);
            let row = s.cu(e.rows / 8);
            let tiled = e.tiled && !matches!(e.out, Out::Halves); // a product's own outputs lie a pair behind the other
            let at = if tiled { let tile = s.udiv(to, c16); s.imul(tile, row) } else { s.imul(to, row) };
            // The workgroup's first row: whole tiles of `own_rows`.
            let first = s.udiv(e.rbase, c8);
            let at = s.iadd(at, first);
            let at = s.iadd(at, o);
            let at = if tiled { let (at, within) = (s.imul(at, c16), s.umod(to, c16)); s.iadd(at, within) } else { at };
            let p = s.at(op::STORAGE_BUFFER, u4, e.y, at);
            s.store(p, v);
        });
    }
    let _ = c16;
}

/// GLSL.std.450's PackHalf2x16: two f32 as two 16-bit floats in a word.

/// The bits of a whole number (below 2,048 in size) or a power of two as a 16-bit float.
pub(crate) fn half_bits(v: f32) -> u32 {
    if v == 0.0 {
        return 0;
    }
    let bits = v.to_bits();
    let (sign, e, m) = (bits >> 31, (bits >> 23 & 0xff) as i32 - 127, bits & 0x7f_ffff);
    assert!((-14..=15).contains(&e) && m & 0x1fff == 0, "{v} is no 16-bit float");
    sign << 15 | ((e + 15) as u32) << 10 | m >> 13
}

/// `Out::Mixed`'s writes: a subgroup's four tiles of rows are the same 16 rows of each stream. n and h as 16-bit floats lie eight a vec4, two a word: numbers 0
/// and 2, 1 and 3 of each four.
fn mixed_end(s: &mut Spv, e: &End, n: u32, halves: u32) {
    let (u, f, h) = (s.u32t(), s.f32t(), s.f16t());
    let u4 = s.ty(op::TYPE_VECTOR, &[u, 4]);
    let h2 = s.ty(op::TYPE_VECTOR, &[h, 2]);
    let [c0, c1, c2, c4, c8, c16, c32] = [0, 1, 2, 4, 8, 16, 32].map(|v| s.cu(v));
    let stream = e.rows / 4;
    let wave = s.builtin(u, op::SUBGROUP_ID);
    let size = s.cu(64);
    let base = s.imul(wave, size); // the subgroup's part of workgroup memory: 16 positions of 16 numbers
    let (g, column) = (s.udiv(e.lane, c16), s.umod(e.lane, c16));
    let meet = |s: &mut Spv| {
        let (sub, sem) = (s.cu(3), s.cu(0x108));
        s.act(op::CONTROL_BARRIER, &[sub, sub, sem]);
    };
    // The row 4 a + b of each of the thread's components (`lay::row`), and where it lies among a stream's 16-bit floats: vec4 a / 2, word 2 (a % 2) + b % 2, half b / 2.
    let places = [0, 1, 2, 3].map(|j| {
        let (a, b) = lay::row(s, g, j);
        let (eight, four) = (s.udiv(a, c2), s.umod(a, c2));
        let (odd, upper) = (s.umod(b, c2), s.udiv(b, c2));
        let word = s.imul(four, c2);
        (a, b, eight, s.iadd(word, odd), s.imul(upper, c16))
    });
    // Every tile's numbers of n at once, so that their way from the card's memory is waited for once: [tile of positions][stream][j], each in half of a word.
    let normed: Vec<Vec<Vec<u32>>> = (0..e.tp)
        .map(|q| {
            let tile = s.cu(q);
            let tile = s.iadd(e.pos_tile, tile);
            let p16 = s.imul(tile, c16);
            let p16 = s.iadd(e.first, p16);
            // This thread's numbers: 4 j + g of the 16 rows, of position `column`.
            let p = s.iadd(p16, column);
            let last = s.op(op::I_SUB, u, &[e.count, c1]);
            let p = s.umin(p, last);
            let row = s.cu(e.rows / 8);
            let from = s.imul(p, row);
            let over = s.udiv(e.rbase, c8);
            let from = s.iadd(from, over);
            (0..4u32)
                .map(|of| {
                    (0..4u32)
                        .map(|j| {
                            let (_, _, eight, comp, _) = places[j as usize];
                            let at = s.cu(of * stream / 8);
                            let at = s.iadd(at, eight);
                            let at = s.iadd(from, at);
                            let to = s.ptr(op::STORAGE_BUFFER, u);
                            let at = s.op(op::ACCESS_CHAIN, to, &[n, c0, at, comp]);
                            s.load(u, at)
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    for q in 0..e.tp {
        let tile = s.cu(q);
        let tile = s.iadd(e.pos_tile, tile);
        let p16 = s.imul(tile, c16);
        let p16 = s.iadd(e.first, p16);
        let sums: Vec<Vec<u32>> = e.held.iter().map(|tiles| {
            let sum = s.load(e.mc, tiles[q as usize]);
            (0..4).map(|j| s.op(op::COMPOSITE_EXTRACT, f, &[sum, j])).collect()
        }).collect();
        for j in 0..4u32 {
            let mut all = s.cf(0.0);
            for (of, sums) in sums.iter().enumerate() {
                let word = normed[q as usize][of][j as usize];
                let word = s.op(op::SHIFT_RIGHT_LOGICAL, u, &[word, places[j as usize].4]);
                let pair = s.bitcast(h2, word);
                let normed = s.op(op::COMPOSITE_EXTRACT, h, &[pair, 0]);
                let normed = s.op(op::F_CONVERT, f, &[normed]);
                let down = s.cf(-1.0 / 256.0);
                let minus = s.fmul(sums[j as usize], down);
                let power = s.exp(minus);
                let one = s.cf(1.0);
                let under = s.fadd(one, power);
                let gate = s.fdiv(one, under);
                all = s.fma(gate, normed, all);
            }
            let quarter = s.cf(0.25);
            let all = s.fmul(all, quarter);
            let all = s.bitcast(u, all);
            // In: vec4 [position][4], row 4 a + b.
            let (a, b, ..) = places[j as usize];
            let at = s.imul(column, c4);
            let at = s.iadd(at, a);
            let at = s.iadd(base, at);
            let p = s.ptr(op::WORKGROUP, u);
            let p = s.op(op::ACCESS_CHAIN, p, &[e.lds, at, b]);
            s.store(p, all);
        }
        meet(s);
        // Out: thread l writes vec4 l % 4 of position l / 4, and the first 32 the 16-bit floats, vec4 l % 2 of position l / 2.
        let (pos, four) = (s.udiv(e.lane, c4), s.umod(e.lane, c4));
        let to = s.iadd(p16, pos);
        let inside = s.ult(to, e.count);
        s.when(inside, |s| {
            let from = s.iadd(base, e.lane);
            let from = s.at(op::WORKGROUP, u4, e.lds, from);
            let v = s.load(u4, from);
            let row = s.cu(stream / 4);
            let to = s.imul(to, row);
            let over = s.udiv(e.rbase, c4);
            let to = s.iadd(to, over);
            let to = s.iadd(to, four);
            let p = s.at(op::STORAGE_BUFFER, u4, e.y, to);
            s.store(p, v);
        });
        let (pos, eight) = (s.udiv(e.lane, c2), s.umod(e.lane, c2));
        let to = s.iadd(p16, pos);
        let some = s.ult(e.lane, c32);
        let inside = s.ult(to, e.count);
        let inside = s.and(inside, some);
        s.when(inside, |s| {
            let at = s.imul(e.lane, c2);
            let at = s.iadd(base, at);
            let words: Vec<u32> = (0..2)
                .flat_map(|o| {
                    let o = s.cu(o);
                    let at = s.iadd(at, o);
                    let from = s.at(op::WORKGROUP, u4, e.lds, at);
                    let v = s.load(u4, from);
                    let v: Vec<u32> = (0..4)
                        .map(|c| {
                            let one = s.op(op::COMPOSITE_EXTRACT, u, &[v, c]);
                            s.bitcast(f, one)
                        })
                        .collect();
                    [(v[0], v[2]), (v[1], v[3])].map(|(a, b)| {
                        nearest(s, a, b)
                    })
                })
                .collect();
            let v = s.op(op::COMPOSITE_CONSTRUCT, u4, &words);
            // By tiles of 16 positions, as `HALVE` lays them with TILED = 1.
            let (tile, within) = (s.udiv(to, c16), s.umod(to, c16));
            let row = s.cu(stream / 8);
            let to = s.imul(tile, row);
            let over = s.udiv(e.rbase, c8);
            let to = s.iadd(to, over);
            let to = s.iadd(to, eight);
            let to = s.imul(to, c16);
            let to = s.iadd(to, within);
            let p = s.at(op::STORAGE_BUFFER, u4, halves, to);
            s.store(p, v);
        });
        meet(s);
    }
}

/// A write-back's kernel (qwen4_kernels' `after_moe_four`, `after_mixer_four`) that leaves the normed streams as 16-bit floats, in `HALVE`'s order.
pub fn back_halved(kernel: &str) -> String {
    let swap = |text: String, from: &str, to: &str| {
        assert_eq!(text.matches(from).count(), 1, "a write-back without {from}");
        text.replace(from, to)
    };
    let text = swap(kernel.to_string(), "var<storage, read_write> n: array<vec4<f32>>;", "var<storage, read_write> n: array<vec2<u32>>;");
    text.lines()
        .map(|line| match line.trim_start().strip_prefix("n[") {
            Some(rest) => {
                let (at, value) = rest.split_once("] = ").expect("a store");
                format!("    {{ let v = {} n[{at}] = vec2<u32>(nearest(v.xz), nearest(v.yw)); }}\n", value)
            }
            None => format!("{line}\n"),
        })
        .chain([NEAREST.to_string()])
        .collect()
}

/// qwen4_kernels::lowrank from the down product in PARTS (`Out::Parts`), a as 16-bit floats in `HALVE`'s order. One workgroup a position. Dispatch (1, count).
pub fn lowrank() -> String {
    [NEAREST, LOWRANK].concat()
}

const LOWRANK: &str = "
struct Pos { pos: u32, count: u32, copy: u32, to: u32 }
override LOW: u32;
override INJECT: u32;
override PARTS: u32;

@group(0) @binding(0) var<uniform> pp: Pos;
@group(0) @binding(1) var<storage, read> c: array<f32>;                // [position][PARTS][LOW + INJECT]
@group(0) @binding(2) var<storage, read_write> a: array<vec2<u32>>;    // [position][LOW / 4]
@group(0) @binding(3) var<storage, read_write> w: array<f32>;          // [position][INJECT]

fn sum(at: u32, i: u32) -> f32 {
    var v = 0.0;
    for (var part = 0u; part < PARTS; part++) {
        v += c[at + part * (LOW + INJECT) + i];
    }
    return v / 4.0;
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let t = group.x + group.y;
    if (t >= pp.count) {
        return;
    }
    let at = t * PARTS * (LOW + INJECT);
    for (var o = lane; o < LOW / 4u; o += 64u) {
        let v = vec4<f32>(sum(at, 4u * o), sum(at, 4u * o + 1u), sum(at, 4u * o + 2u), sum(at, 4u * o + 3u));
        let s = v / (1.0 + exp(-v));
        a[t * (LOW / 4u) + o] = vec2<u32>(nearest(s.xz), nearest(s.yw));
    }
    if (lane < INJECT) {
        w[t * INJECT + lane] = 2.0 * (1.0 / (1.0 + exp(-sum(at, LOW + lane))));
    }
}
";
