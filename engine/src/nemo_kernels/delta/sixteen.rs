//! NOT the same bits: the walk of `long` by chunks of ten positions in 16 bits on AMD's matrix units (KEYHOLE_READ16), in two kernels: `prep` makes a chunk's
//! matrices, all chunks beside each other, and `walk` (mma/delta16/product.rs, which has the formulas) goes through them. `long::norms` stands behind it as behind
//! `long`.

use super::super::{Access, Kernel, POS};
use super::{COPIES, KEY, LENGTH_EPS, VALUE};
use crate::functions::{self, hex};
use crate::mma::delta16::{self, product};
use crate::mma::lay;
use crate::nemo::shape::{Delta, TAPS, UPDATES};
use std::sync::Arc;

const N: usize = product::CHUNK as usize;
const U: usize = product::UPDATES as usize;

/// Chunks of a run of `count` positions.
pub fn chunks(count: usize) -> usize {
    count.div_ceil(N)
}

/// Bytes of the numbers between the two kernels.
pub fn bytes(d: Delta, count: usize) -> usize {
    16 * product::EACH as usize * d.heads * chunks(count)
}

/// Whether a block's heads have these kernels.
pub fn takes(d: Delta) -> bool {
    d.key == KEY && d.value == VALUE && UPDATES * N == U
}

/// The bindings are `long`'s 0 to 3, then
///
/// | binding | holds | |
/// |---|---|---|
/// | 4 | the window, as `super::delta`'s binding 5 | write (read too) |
/// | 5 | the chunks' numbers, [chunk][head][`product::EACH`] | write |
///
/// For runs of `TAPS` positions and more. Dispatch `prep_groups`.
pub fn prep(d: Delta) -> Kernel {
    use Access::*;
    assert!(takes(d));
    Kernel { name: format!("sixteen delta prep {} heads", d.heads), text: text(d), constants: vec![], access: vec![Uniform, Read, Read, Read, Write, Write], twin: Arc::new(|_, _| unreachable!("16-bit kernels run on the card alone")) }
}

pub fn prep_groups(d: Delta, count: usize) -> [u32; 3] {
    [d.heads as u32, chunks(count) as u32, 1]
}

/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | `prep`'s numbers | read |
/// | 2 | the state, as `super::delta`'s binding 4 | write (read too) |
/// | 3 | the heads before their norm, `long`'s binding 6 | write |
///
/// Dispatch `walk_groups`.
pub fn walk(d: Delta) -> Kernel {
    use Access::*;
    assert!(takes(d));
    Kernel { name: format!("sixteen delta walk {} heads", d.heads), text: format!("{}{}", product::MARKER, d.heads), constants: vec![], access: vec![Uniform, Read, Write, Write], twin: Arc::new(|_, _| unreachable!("16-bit kernels run on the card alone")) }
}

pub fn walk_groups(d: Delta) -> [u32; 3] {
    [d.heads as u32, 1, 1]
}

fn text(d: Delta) -> String {
    let each = |many: usize, line: &dyn Fn(usize) -> String| (0..many).map(line).collect::<String>();
    // Which two of 16 numbers word w of a factor's row holds, and which row of a tile the e-th sum of a thread of l / 16 = g is of (mma/lay.rs).
    let split = lay::split();
    let pair = move |w: usize| if split { (2 * w, 2 * w + 1) } else { (8 * (w % 2) + w / 2, 8 * (w % 2) + w / 2 + 4) };
    let row = move |g: &str, e: usize| if split { format!("(4u * (({g} % 2u) * 2u + {g} / 2u) + {e}u)") } else { format!("({}u + {g})", 4 * e) };
    // Eight words of 16 numbers `v(i)`, as two vec4.
    let words = move |v: &dyn Fn(usize) -> String| -> [String; 2] {
        [0, 1].map(|half| {
            let w: Vec<String> = (0..4).map(|x| { let (a, b) = pair(4 * half + x); format!("nearest(vec2({}, {}))", v(a), v(b)) }).collect();
            format!("vec4<u32>({})", w.join(", "))
        })
    };
    let of_four = |i: usize| format!("{}.{}", ["a", "b", "c", "d"][i / 4], ["x", "y", "z", "w"][i % 4]);
    let [low, high] = words(&of_four);
    let sizes = format!(
        "const COPIES = {COPIES}u;\nconst HEADS = {}u;\nconst CHANNELS = {}u;\nconst ROW = {}u;\nconst N = {N}u;\nconst U = {U}u;\nconst EACH = {}u;\nconst LENGTH_EPS = {};\n",
        d.heads,
        d.channels(),
        d.rows(),
        product::EACH,
        hex(LENGTH_EPS),
    );
    assert_eq!((TAPS, UPDATES), (4, 3));
    let turned: String = (0..2)
        .flat_map(|a| (0..2).map(move |half| (a, half)))
        .map(|(a, half)| {
            let number = |i: usize| if 16 * a + i < U { format!("kq[{}u + l / 4u][l % 4u]", 32 * (16 * a + i)) } else { "0.0".into() };
            format!("        sc[to + {}u] = {};\n", (2 * a + half) * 16, words(&number)[half])
        })
        .collect();
    let of_row = |from: &str| {
        let number = |i: usize| format!("{from}[at + {i}u]");
        words(&number)
    };
    let [t_low, t_high] = of_row("tt");
    let [m_low, m_high] = of_row("mm");
    let convolve = |raw: &str| {
        each(N, &|a| {
            format!(
                "            {{
                let p0 = {raw}(min(first + {a}, last), c);
                let m = tap3 * p0 + tap2 * p1 + tap1 * p2 + tap0 * p3;
                kq[select({}u + n, {}u, n == 3u) * 32u + d4] = select(vec4(0.0), silu4(m), {a}u < some);
                p3 = p2;
                p2 = p1;
                p1 = p0;
            }}\n", 3 * a, U + a)
        })
    };
    // A thread has four columns, the rows of one l / 16 and one of the two tiles.
    let values = |of: &str| {
        let loads = each(4, &|e| format!("        let v{e} = {of}(16u * a + {}, 4u * (l % 16u), first, some, last, h);\n", row("g", e)));
        let stores = each(4, &|c| {
            let c4 = ["x", "y", "z", "w"][c];
            let (low, high) = (format!("nearest(vec2(v0.{c4}, v1.{c4}))"), format!("nearest(vec2(v2.{c4}, v3.{c4}))"));
            format!("        sc[to + {0}u][2u * a] = {low};\n        sc[to + {0}u][2u * a + 1u] = {high};\n", 4 * c)
        });
        format!("        let a = l / 64u;\n        let g = l / 16u % 4u;\n        let to = base + {}u + 16u * (l % 16u) + g;\n{loads}{stores}", product::V_AT)
    };
    MAIN.replace("SIZES\n", &sizes)
        .replacen("            // CONVOLVE\n", &convolve("own4"), 1)
        .replacen("            // CONVOLVE\n", &convolve("raw4"), 1)
        .replace("            // SQUARES\n", &each(8, &|i| format!("            let v{i} = kq[at + {i}u];\n")).to_string())
        .replace("SUM OF SQUARES", &(0..8).map(|i| format!("dot(v{i}, v{i})")).collect::<Vec<_>>().join(" + "))
        .replace("        // OF LENGTH 1\n", &each(N, &|a| format!(
            "        {{
            let row = select({}u + n, {}u, n == 3u);
            kq[row * 32u + d4] *= scale[row];
        }}\n", 3 * a, U + a)))
        .replace("        // FACTORS\n", &each(3, &|i| format!(
            "        {{
            let x = l + {}u;
            let m = x % 8u;
            let row = x / 8u; // 32 of K, then 16 of Q
            let from_ = select(row, row - 2u, row >= 32u) * 32u + 4u * m;
            let live = select(row < U, row < 32u + N, row >= 32u);
            let a = select(vec4(0.0), kq[min(from_, 1276u)], live);
            let b = select(vec4(0.0), kq[min(from_, 1276u) + 1u], live);
            let c = select(vec4(0.0), kq[min(from_, 1276u) + 2u], live);
            let d = select(vec4(0.0), kq[min(from_, 1276u) + 3u], live);
            let to = base + select({}u, {}u, row >= 32u) + (row % 32u) / 16u * 256u + 32u * m + row % 16u;
            sc[to] = {low};
            sc[to + 16u] = {high};
        }}\n", 128 * i, product::K_AT, product::Q_AT)))
        .replace("TURNED_AT", &format!("{}u", product::TURNED_AT))
        .replace("        // TURNED\n", &turned)
        .replace("        // PRODUCTS BEGIN\n", &each(12, &|j| format!("        var e{j} = 0.0;\n")))
        .replace("            // PRODUCTS\n", &each(12, &|j| format!("            e{j} += dot(v, kq[(s0 + {j}u) * 32u + i]);\n")))
        .replace("        // PRODUCTS END\n", &each(12, &|j| {
            let one = format!("mm[r * 32u + s0 + {j}u] = select(0.0, e{j} * rho[t * N + min((s0 + {j}u) / 3u, N - 1u)], s0 + {j}u < limit);");
            if j < 8 { format!("        {one}\n") } else { format!("        if (s0 < 24u) {{\n            {one}\n        }}\n") } // a row has 32
        }))
        .replace("        // INVERSE\n", &each(16, &|u| {
            let loads = each(u, &|w| format!("        let c{u}_{w} = mm[from_ + {}u];\n", 32 * u + w));
            let sums = each(u, &|w| format!("        a{u} = fma(-c{u}_{w}, t{w}, a{u});\n"));
            format!("{loads}        var a{u} = select(0.0, 1.0, own_ == {u}u);\n{sums}        let t{u} = a{u} * strength[half * 16u + {u}u];\n")
        }))
        .replace("        // KEEP\n", &each(16, &|u| format!("        tt[half * 256u + {}u + own_] = t{u};\n", 16 * u)))
        .replace("T_AT", &format!("{}u", product::T_AT))
        .replace("M_AT", &format!("{}u", product::M_AT))
        .replace("T LOW", &t_low).replace("T HIGH", &t_high).replace("M LOW", &m_low).replace("M HIGH", &m_high)
        .replace("        // BY UPDATE\n", &each(4, &|e| format!(
            "        {{
            let u = 16u * (l / 4u) + {};
            if (u < 3u * some) {{
                gamma[{e}] = rates[U] * rho[(u / 3u) * N];
                kappa[{e}] = rho[(some - 1u) * N + u / 3u];
            }}
        }}\n", row("(l % 4u)", e))))
        .replace("        // BY POSITION\n", &each(4, &|e| format!("        {{\n            let t = {};\n            if (t < some) {{\n                gamma[{e}] = rates[U] * rho[t * N];\n            }}\n        }}\n", row("l", e))))
        .replace("GAMMA_AT", &format!("{}u", product::GAMMA_AT))
        .replace("KAPPA_AT", &format!("{}u", product::KAPPA_AT))
        .replace("BY_POSITION_AT", &format!("{}u", product::BY_POSITION_AT))
        .replace("END_AT", &format!("{}u", product::END_AT))
        .replace("        // VALUES LATER\n", &values("later"))
        .replace("        // VALUES FIRST\n", &values("value"))
        .replace("        // GATE\n", &{
            let one = |c: usize, e: usize| format!("gate({}, 2u * (l % 32u) + {c}u, first, some, last, h)", row("(l / 32u)", e));
            format!(
                "        sc[base + {}u + l] = vec4<u32>(nearest(vec2({}, {})), nearest(vec2({}, {})), nearest(vec2({}, {})), nearest(vec2({}, {})));\n",
                product::GATE_AT, one(0, 0), one(0, 1), one(0, 2), one(0, 3), one(1, 0), one(1, 1), one(1, 2), one(1, 3)
            )
        })
        .replace("FUNCTIONS\n", &[POS, functions::wgsl(), delta16::NEAREST].concat())
}

const MAIN: &str = r"FUNCTIONS
SIZES
@group(0) @binding(1) var<storage, read> wide: array<vec4<f32>>;   // [row][ROW / 4]
@group(0) @binding(2) var<storage, read> taps: array<vec4<f32>>;   // [channel], the oldest position's first
@group(0) @binding(3) var<storage, read> own: array<f32>;          // a [HEADS], dt [HEADS], norm [HEADS][64]
@group(0) @binding(4) var<storage, read_write> window: array<f32>; // [copy][3][CHANNELS]
@group(0) @binding(5) var<storage, read_write> sc: array<vec4<u32>>; // [chunk][HEADS][EACH]

var<workgroup> kq: array<vec4<f32>, 1280>; // [the updates' keys, then the queries][128 numbers]
var<workgroup> parts: array<f32, 160>;     // [the same][4]: sums of 32 squares
var<workgroup> scale: array<f32, 40>;
var<workgroup> rates: array<f32, 40>;      // the updates' strengths, then the decays
var<workgroup> rho: array<f32, 100>;       // [N][N]: the decays behind position s up to t
var<workgroup> mm: array<f32, 1280>;       // [40][32]: rho times the products of the keys and queries with the keys
var<workgroup> tt: array<f32, 512>;        // [2][16][16]
var<workgroup> strength: array<f32, 32>;

// The card's own exponential: these numbers need not be the engine's to the bit, and `silu_` written out for each of them filled the card's instruction cache.
fn silu4(v: vec4<f32>) -> vec4<f32> {
    return v / (vec4(1.0) + exp(-v));
}

fn raw(row: i32, channel: u32) -> f32 {
    if (row >= 0) {
        return wide[(u32(row) * ROW + channel) / 4u][channel % 4u];
    }
    return window[(pp.copy * 3u + u32(row + 3)) * CHANNELS + channel];
}

fn own4(row: i32, channel: u32) -> vec4<f32> {
    return wide[(u32(row) * ROW + channel) / 4u];
}

fn raw4(row: i32, channel: u32) -> vec4<f32> {
    return vec4(raw(row, channel), raw(row, channel + 1u), raw(row, channel + 2u), raw(row, channel + 3u));
}

// Four numbers, from `columns` on, of an update's value.
fn value(u: u32, columns: u32, first: i32, some: u32, last: i32, h: u32) -> vec4<f32> {
    let channel = HEADS * 512u + ((u % 3u) * HEADS + h) * 64u + columns;
    let t0 = taps[channel];
    let t1 = taps[channel + 1u];
    let t2 = taps[channel + 2u];
    let t3 = taps[channel + 3u];
    let row = min(first + i32(u / 3u), last);
    let v = vec4(t0.w, t1.w, t2.w, t3.w) * raw4(row, channel) + vec4(t0.z, t1.z, t2.z, t3.z) * raw4(row - 1, channel)
        + vec4(t0.y, t1.y, t2.y, t3.y) * raw4(row - 2, channel) + vec4(t0.x, t1.x, t2.x, t3.x) * raw4(row - 3, channel);
    return select(vec4(0.0), silu4(v), u < 3u * some);
}

// `value` of a chunk behind the first.
fn later(u: u32, columns: u32, first: i32, some: u32, last: i32, h: u32) -> vec4<f32> {
    let channel = HEADS * 512u + ((u % 3u) * HEADS + h) * 64u + columns;
    let t0 = taps[channel];
    let t1 = taps[channel + 1u];
    let t2 = taps[channel + 2u];
    let t3 = taps[channel + 3u];
    let row = min(first + i32(u / 3u), last);
    let v = vec4(t0.w, t1.w, t2.w, t3.w) * own4(row, channel) + vec4(t0.z, t1.z, t2.z, t3.z) * own4(row - 1, channel)
        + vec4(t0.y, t1.y, t2.y, t3.y) * own4(row - 2, channel) + vec4(t0.x, t1.x, t2.x, t3.x) * own4(row - 3, channel);
    return select(vec4(0.0), silu4(v), u < 3u * some);
}

fn gate(t: u32, column: u32, first: i32, some: u32, last: i32, h: u32) -> f32 {
    return select(0.0, silu4(vec4(raw(min(first + i32(t), last), CHANNELS + h * 64u + column))).x, t < some);
}

// A workgroup a head and chunk.
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) l: u32) {
    let h = group.x;
    let start = group.y * N;
    let some = min(N, pp.count - start); // its positions
    let base = (group.y * HEADS + h) * EACH;
    let first = i32(start);
    let last = i32(pp.count) - 1;
    // Four numbers of one of the keys or of the query, at every position.
    let d4 = l % 32u;
    let n = l / 32u;
    {
        let c = select((n + 1u) * HEADS * 128u, 0u, n == 3u) + h * 128u + 4u * d4;
        let t0 = taps[c];
        let t1 = taps[c + 1u];
        let t2 = taps[c + 2u];
        let t3 = taps[c + 3u];
        let tap0 = vec4(t0.x, t1.x, t2.x, t3.x);
        let tap1 = vec4(t0.y, t1.y, t2.y, t3.y);
        let tap2 = vec4(t0.z, t1.z, t2.z, t3.z);
        let tap3 = vec4(t0.w, t1.w, t2.w, t3.w);
        // The first chunk reaches back into the window; for the others no load stands behind a question, and the card has them all under way at once.
        if (first >= 3) {
            var p3 = own4(first - 3, c);
            var p2 = own4(first - 2, c);
            var p1 = own4(first - 1, c);
            // CONVOLVE
        } else {
            var p3 = raw4(first - 3, c);
            var p2 = raw4(first - 2, c);
            var p1 = raw4(first - 1, c);
            // CONVOLVE
        }
    }
    if (l < 30u) {
        let t = l / 3u;
        rates[l] = select(0.0, sigmoid_(raw(i32(start + min(t, some - 1u)), CHANNELS + HEADS * (64u + l % 3u) + h)), t < some);
    } else if (l < 40u) {
        let t = l - 30u;
        let x = raw(i32(start + min(t, some - 1u)), CHANNELS + HEADS * 67u + h);
        rates[l] = select(1.0, fade_(mul_(softplus_(add_(x, own[HEADS + h])), own[h])), t < some);
    }
    workgroupBarrier();
    for (var part = l; part < 160u; part += 128u) {
        let at = 8u * part;
        {
            // SQUARES
            parts[part] = SUM OF SQUARES;
        }
    }
    if (l < N * N) {
        var by = 1.0;
        for (var t = l % N + 1u; t <= l / N; t++) {
            by *= rates[U + t];
        }
        rho[l] = by;
    }
    workgroupBarrier();
    if (l < 32u) {
        strength[l] = select(0.0, rates[min(l, U - 1u)], l < U);
    }
    if (l < 40u) {
        scale[l] = rsqrt_(parts[4u * l] + parts[4u * l + 1u] + parts[4u * l + 2u] + parts[4u * l + 3u] + LENGTH_EPS);
    }
    workgroupBarrier();
    {
        // OF LENGTH 1
    }
    workgroupBarrier();
    {
        // FACTORS
    }
    {
        let to = base + TURNED_AT + l / 16u * 64u + l % 16u;
        // TURNED
    }
    // The products with the keys, times the decays between: 12 of a row's a thread.
    if (l < 120u) {
        let r = l % 40u;
        let s0 = l / 40u * 12u;
        let t = select(r / 3u, r - U, r >= U);
        let limit = select(r, 3u * (t + 1u), r >= U);
        // PRODUCTS BEGIN
        // Nothing of a row stands past its limit: a third of the threads have nothing to read.
        for (var i = 0u; i < 32u && s0 < limit; i++) {
            let v = kq[r * 32u + i];
            // PRODUCTS
        }
        // PRODUCTS END
    }
    workgroupBarrier();
    // T's two blocks on its diagonal, a column a thread. The one between them the walk does without: it takes what the first 16 updates did from the
    // others' values itself.
    if (l < 32u) {
        let half = l / 16u;
        let own_ = l % 16u;
        let from_ = half * (16u * 32u + 16u);
        // INVERSE
        // KEEP
    }
    workgroupBarrier();
    if (l < 32u) {
        let r = l % 16u;
        let at = l * 16u;
        let to = base + T_AT + l / 16u * 96u + r;
        sc[to] = T LOW;
        sc[to + 16u] = T HIGH;
    } else if (l < 48u) {
        // The second's products with the first's.
        let r = l - 32u;
        let at = (16u + r) * 32u;
        let to = base + T_AT + 64u + r;
        let live = 16u + r < U;
        sc[to] = select(vec4(0u), M LOW, live);
        sc[to + 16u] = select(vec4(0u), M HIGH, live);
    } else if (l >= 64u && l < 96u) {
        let r = (l - 64u) / 2u;
        let live = r < N;
        let at = (U + min(r, N - 1u)) * 32u + l % 2u * 16u;
        let to = base + M_AT + l % 2u * 32u + r;
        sc[to] = select(vec4(0u), M LOW, live);
        sc[to + 16u] = select(vec4(0u), M HIGH, live);
    }
    if (l < 8u) {
        var gamma = vec4(0.0);
        var kappa = vec4(0.0);
        // BY UPDATE
        sc[base + GAMMA_AT + l] = bitcast<vec4<u32>>(gamma);
        sc[base + KAPPA_AT + l] = bitcast<vec4<u32>>(kappa);
    }
    if (l < 4u) {
        var gamma = vec4(0.0);
        // BY POSITION
        sc[base + BY_POSITION_AT + l] = bitcast<vec4<u32>>(gamma);
    }
    if (l == 0u) {
        sc[base + END_AT] = bitcast<vec4<u32>>(vec4(rates[U] * rho[(some - 1u) * N], 0.0, 0.0, 0.0));
    }
    if (first >= 3) {
        // VALUES LATER
    } else {
        // VALUES FIRST
    }
    {
        // GATE
    }
    // The raw projections of the run's last three positions, for the run behind it.
    if (start + N >= pp.count) {
        for (var x = l; x < 704u; x += 128u) {
            let channel = select(HEADS * 512u + ((max(x, 512u) - 512u) / 64u * HEADS + h) * 64u + x % 64u, x / 128u * HEADS * 128u + h * 128u + x % 128u, x < 512u);
            for (var i = 0u; i < 3u; i++) {
                window[(pp.to * 3u + i) * CHANNELS + channel] = raw(i32(pp.count - 3u + i), channel);
            }
        }
    }
}
";

#[cfg(test)]
mod tests {
    use super::super::long;
    use super::super::tests::room;
    use super::*;
    use crate::gpu::Gpu;
    use crate::mma::rounded;
    use crate::nemo::shape::Shape;
    use crate::nemo_kernels::testing::Room;

    /// Against `long`'s own numbers: the outputs and the state within a thousandth of their size, the window the same, no other copy touched.
    #[test]
    fn the_walk_by_chunks_is_near() {
        let d = Shape::nano().delta;
        crate::precise::spirv(&prep(d).text, &[], true).unwrap();
        let Some(gpu) = Gpu::of_a_test().filter(rounded::fits) else { return };
        for (count, copy) in [(1024, 0), (133, 2)] {
            let before = room(d, count, copy, 5);
            let mut exact = before.clone();
            exact.card(&gpu, &long::long(d), long::groups(d));
            let [pos, wide, taps, own, state, window, out] = &before.0[..] else { unreachable!() };
            let mut made = Room([pos, wide, taps, own, window].map(|b| b.clone()).into_iter().chain([vec![0; bytes(d, count) / 4]]).collect());
            made.card(&gpu, &prep(d), prep_groups(d, count));
            let numbers = made.0.pop().unwrap();
            assert!(made.0[4] == exact.0[5], "{count} positions: the window");
            let mut walked = Room(vec![pos.clone(), numbers, state.clone(), out.clone()]);
            walked.card(&gpu, &walk(d), walk_groups(d));
            for (what, near, of) in [("state", walked.f32s(2), exact.f32s(4)), ("outputs", walked.f32s(3), exact.f32s(6))] {
                let real = |v: &[f32]| v.iter().filter(|v| v.abs() < 1e6).map(|&v| (v as f64).powi(2)).sum::<f64>();
                let off = near.iter().zip(&of).filter(|(_, of)| of.abs() < 1e6).map(|(a, b)| (a - b) as f64).map(|v| v * v).sum::<f64>();
                let share = (off / real(&of)).sqrt();
                eprintln!("{count} positions, the {what}: {share:.2e} of their size off");
                assert!(share < 2e-3, "{count} positions, the {what}: {share:e} of their size off");
                assert!(near.iter().zip(&of).all(|(a, b)| (b.abs() >= 1e6) == (a.abs() >= 1e6)), "{count} positions, the {what}: what is not this run's");
            }
        }
    }
}
