//! The GPU kernels of Muse Glimmer beside its products (`crate::slabs`), each with its twin: the same statements in Rust, with the same bits.
//! What `nemo_kernels` says of kernels, twins, rows and functions holds here.
//!
//! A block of the model is
//!
//! ```text
//! a = rms(x) * attn_norm          q, k, v, gate = products of a
//! q, k by heads of 128: rms * their norms, turned by their position in a block with a window          (`attention`)
//! o = product of (sums of the values by exp(q k / sqrt(128))) * sigmoid(gate)          x += rms(o) * post_attention_norm
//! f = rms(x) * ffn_norm          x += rms(product of (silu(gate f) * up f)) * post_ffw_norm
//! ```
//!
//! and so each half of a block ends with what the next one begins with, one kernel for both (`after`).
//!
//! **Orders of sums**, the same for any number of rows and on both processors, beside those of the products (`slabs`, order T):
//!
//! - **W**, the squares of a row of the model's width: 512 sums, sum p over the elements p, p + 512, ... by a fused multiply-add from +0, then
//!   halves: 256, 128, ..., 1.
//! - **R** (`nemo_kernels::sum_r`), the squares of a head's 128 numbers.
//! - The attention's: `attention`.
//!
//! Everything between them lies as [row][column].

use crate::functions::{self, exp, hex, recip, rsqrt, silu};
use crate::mma::rounded::NEAREST;
use crate::nemo_kernels::products::tile_row;
use crate::nemo_kernels::{Access, Bound, Kernel, POS, fast, halve};
use crate::slabs::Sums;
use std::sync::Arc;

pub mod attention;
pub mod draft;

/// The squares of a row in order W.
pub fn squares(row: &[f32]) -> f32 {
    let mut sums = [0f32; 512];
    for some in row.chunks(512) {
        sums.iter_mut().zip(some).for_each(|(s, v)| *s = v.mul_add(*v, *s));
    }
    halve(&mut sums)
}

/// What every kernel here has in its text, and order W for one of 256 threads: thread l has sums 2 l and 2 l + 1 of a row in a vec2, the sums
/// over the row's elements 2 l + c + 512 m. `whole_w` halves them through workgroup memory and gives the total to every thread; a kernel that
/// needs two totals gives each a room of its own.
const SHARED: &str = "
fn add2_(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return a + b; }
fn mul2_(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return a * b; }
";

const WHOLE_W: &str = "
var<workgroup> w_sums: array<vec2<f32>, 512>;

fn w_halved(i: u32, far: u32) -> vec2<f32> {
    let a = w_sums[i];
    let b = w_sums[i + far];
    let c = w_sums[i + 2u * far];
    let d = w_sums[i + 3u * far];
    let e = w_sums[i + 4u * far];
    let f = w_sums[i + 5u * far];
    let g = w_sums[i + 6u * far];
    let h = w_sums[i + 7u * far];
    return add2_(add2_(add2_(a, e), add2_(c, g)), add2_(add2_(b, f), add2_(d, h)));
}

fn whole_w(lane: u32, room: u32, own: vec2<f32>) -> f32 {
    w_sums[room + lane] = own;
    workgroupBarrier();
    if (lane < 32u) {
        w_sums[room + lane] = w_halved(room + lane, 32u);
    }
    workgroupBarrier();
    if (lane < 4u) {
        w_sums[room + lane] = w_halved(room + lane, 4u);
    }
    workgroupBarrier();
    let s = add2_(add2_(w_sums[room], w_sums[room + 2u]), add2_(w_sums[room + 1u], w_sums[room + 3u]));
    return add_(s.x, s.y);
}
";

/// Number `c` of row `t` of what `slabs::few` left, [row][sum][width].
fn whole(y: &[f32], parts: Sums, width: usize, t: usize, c: usize) -> f32 {
    let at = t * parts.count() * width + c;
    parts.whole(|i| y[at + i * width])
}

/// The end of a half of a block and the beginning of the next: r = the product's row, x += rms(r) * post, a = rms(x) * norm, where rms(r) is
/// r / sqrt(mean of r's squares + eps), eps[0] for the first and eps[1] for the second.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `count` rows | uniform |
/// | 1 | the product, [row][part][width] | read |
/// | 2 | post, `width` numbers | read |
/// | 3 | norm, `width` numbers | read |
/// | 4 | x, [row][width] | write (read too) |
/// | 5 | a, [row][width]; with `halves` as `products::halve` leaves it | write |
///
/// Dispatch [rows, 1, 1].
pub fn after(width: usize, parts: Sums, eps: [f32; 2], halves: bool) -> Kernel {
    use Access::*;
    assert!(width % 512 == 0, "rows of {width}: order W takes a multiple of 512");
    let each = |line: &dyn Fn(usize) -> String| (0..width / 512).map(line).collect::<String>();
    let half = width / 2;
    let mut b = [POS, functions::wgsl(), SHARED, WHOLE_W, &if halves { paired() } else { String::new() }].concat();
    b += &format!(
        "
@group(0) @binding(1) var<storage, read> y: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> post: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> norm: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> x: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> a: array<{}>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let row = group.x;
    if (row >= pp.count) {{
        return;
    }}
    let from_here = row * {}u + lane;
    let at = row * {half}u + lane;
    var s = vec2<f32>();
    var t = vec2<f32>();
",
        if halves { "u32" } else { "vec2<f32>" },
        parts.count() * half,
    );
    b += &each(&|m| format!("    let r{m} = {};\n    let old{m} = x[at + {}u];\n", parts.text("add2_", |p| format!("y[from_here + {}u]", p * half + 256 * m)), 256 * m));
    b += &each(&|m| format!("    s = fma(r{m}, r{m}, s);\n"));
    b += &format!("    let f = vec2<f32>(rsqrt_(fma(whole_w(lane, 0u, s), {}, {})));\n", hex(1.0 / width as f32), hex(eps[0]));
    b += &each(&|m| format!("    let x{m} = fma(mul2_(r{m}, f), post[lane + {}u], old{m});\n    t = fma(x{m}, x{m}, t);\n", 256 * m));
    b += &format!("    let g = vec2<f32>(rsqrt_(fma(whole_w(lane, 256u, t), {}, {})));\n", hex(1.0 / width as f32), hex(eps[1]));
    b += &each(&|m| {
        let value = format!("mul2_(mul2_(x{m}, g), norm[lane + {}u])", 256 * m);
        let place = if halves { paired_place(width, &format!("lane + {}u", 256 * m)) } else { format!("at + {}u", 256 * m) };
        let value = if halves { format!("paired({value}, lane)") } else { value };
        format!("    x[at + {}u] = x{m};\n    a[{place}] = {value};\n", 256 * m)
    });
    b += "}\n";
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        crate::cpu::run(b.pos().count as usize, &|t| {
            fast(|| {
                let (y, post) = (b.f32s(1), &b.f32s(2)[..width]);
                let r: Vec<f32> = (0..width).map(|c| whole(y, parts, width, t, c)).collect();
                let f = rsqrt(squares(&r).mul_add(1.0 / width as f32, eps[0]));
                // Safety: a row of its own for each task.
                let x = unsafe { b.f32s_mut(4, t * width..(t + 1) * width) };
                (0..width).for_each(|c| x[c] = (r[c] * f).mul_add(post[c], x[c]));
                if halves {
                    let mut a = vec![0f32; width];
                    begin(x, &b.f32s(3)[..width], eps[1], &mut a);
                    // Safety: words of this row alone.
                    tile_row(&a, t, false, |at, word| unsafe { b.u32s_mut(5, at..at + 1) }[0] = word);
                } else {
                    // Safety: numbers of this row alone.
                    begin(x, &b.f32s(3)[..width], eps[1], unsafe { b.f32s_mut(5, t * width..(t + 1) * width) });
                }
            })
        })
    });
    Kernel { name: format!("after {width} of {parts} parts{}", if halves { " in 16 bits" } else { "" }), text: b, constants: vec![], access: vec![Uniform, Read, Read, Read, Write, Write], twin }
}

/// The parts of a product's sums added up: a kernel that goes along a row with few threads then has one number to ask for, not `parts`.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `count` rows | uniform |
/// | 1 | the product, [row][part][width] | read |
/// | 2 | [row][width] | write |
///
/// Dispatch [width / 256, rows, 1].
pub fn whole_sums(width: usize, parts: Sums) -> Kernel {
    use Access::*;
    assert!(width % 256 == 0);
    let four = width / 4;
    let mut b = [POS, functions::wgsl()].concat();
    b += &format!(
        "
@group(0) @binding(1) var<storage, read> y: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> sum: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    if (group.y < pp.count) {{
        let c = group.x * 64u + lane;
        let at = group.y * {}u + c;
        sum[group.y * {four}u + c] = {};
    }}
}}
",
        parts.count() * four,
        parts.text("add4_", |p| format!("y[at + {}u]", p * four)),
    );
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        for t in 0..b.pos().count as usize {
            // Safety: this call alone writes.
            let to = unsafe { b.f32s_mut(2, t * width..(t + 1) * width) };
            to.iter_mut().enumerate().for_each(|(c, to)| *to = whole(b.f32s(1), parts, width, t, c));
        }
    });
    Kernel { name: format!("whole sums {width} of {parts} parts"), text: b, constants: vec![], access: vec![Uniform, Read, Write], twin }
}

/// rms(x) * norm: what a block takes, for the row that the processor hands over.
pub fn begin(x: &[f32], norm: &[f32], eps: f32, a: &mut [f32]) {
    let g = rsqrt(squares(x).mul_add(1.0 / x.len() as f32, eps));
    a.iter_mut().zip(x.iter().zip(norm)).for_each(|(a, (x, n))| *a = x * g * n);
}

/// For a kernel whose thread `lane` has numbers 2 c and 2 c + 1 of a row and leaves them as `products::halve` does, two numbers of 16 bits a word, 4 q + j and
/// 4 q + j + 2: neighbouring threads have two such words between them, and give each other a number. Theirs are neighbours of a subgroup, as AMD's
/// drivers place threads; word c of the row is the thread's then, at `paired_place`.
pub(crate) fn paired() -> String {
    [
        NEAREST,
        "
fn paired(own: vec2<f32>, lane: u32) -> u32 {
    let odd = lane % 2u == 1u;
    let other = subgroupShuffleXor(select(own.y, own.x, odd), 1u);
    return nearest(select(vec2<f32>(own.x, other), vec2<f32>(other, own.y), odd));
}
",
    ]
    .concat()
}

/// Where word `c` of row `row` lies in rows of `cols` numbers (`products::tiled_word`).
pub(crate) fn paired_place(cols: usize, c: &str) -> String {
    format!("((row / 16u * {}u + ({c}) / 4u) * 16u + row % 16u) * 4u + ({c}) % 4u", cols / 8)
}

/// silu(gate) * up, what the feed-forward part's last product takes.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `count` rows | uniform |
/// | 1 | gate, [row][part][hidden] | read |
/// | 2 | up, the same | read |
/// | 3 | the product, as `to` says | write |
///
/// Dispatch [hidden / 256, rows, 1].
pub fn swiglu(hidden: usize, parts: Sums) -> Kernel {
    use Access::*;
    assert!(hidden % 256 == 0);
    let four = hidden / 4;
    let mut b = [POS, functions::wgsl()].concat();
    b += &format!(
        "
@group(0) @binding(1) var<storage, read> gate: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> up: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> hidden: array<{}>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let row = group.y;
    if (row >= pp.count) {{
        return;
    }}
    let c = group.x * 64u + lane;
    let at = row * {}u + c;
    let g = {};
    let u = {};
    let h = mul4_(vec4<f32>(silu_(g.x), silu_(g.y), silu_(g.z), silu_(g.w)), u);
",
        "vec4<f32>",
        parts.count() * four,
        parts.text("add4_", |p| format!("gate[at + {}u]", p * four)),
        parts.text("add4_", |p| format!("up[at + {}u]", p * four)),
    );
    b += &format!("    hidden[row * {four}u + c] = h;\n");
    b += "}\n";
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        crate::cpu::run(b.pos().count as usize, &|t| {
            fast(|| {
                for c in 0..hidden {
                    let at = t * hidden + c;
                    // Safety: numbers of this row alone.
                    let to = unsafe { b.f32s_mut(3, at..at + 1) };
                    to[0] = silu(whole(b.f32s(1), parts, hidden, t, c)) * whole(b.f32s(2), parts, hidden, t, c);
                }
            })
        })
    });
    Kernel { name: format!("swiglu {hidden} of {parts} parts"), text: b, constants: vec![], access: vec![Uniform, Read, Read, Write], twin }
}

/// The hyperbolic tangent, by the operations of `functions::phi`; 1 from 20 on.
pub fn tanh(u: f32) -> f32 {
    let v = u.abs().min(20.0);
    let t = if v < 0.625 {
        let z = v * v;
        let p = functions::TANH[1..].iter().fold(functions::TANH[0], |p, k| p.mul_add(z, *k));
        (p * z).mul_add(v, v)
    } else {
        (-2.0f32).mul_add(recip(exp(v + v) + 1.0), 1.0)
    };
    if u < 0.0 { -t } else { t }
}

fn tanh_text() -> String {
    let steps: String = functions::TANH[1..].iter().map(|k| format!("        p = fma(p, z, {});\n", hex(*k))).collect();
    format!(
        "
fn tanh_(u: f32) -> f32 {{
    let v = min(abs(u), 20.0);
    var t: f32;
    if (v < 0.625) {{
        let z = mul_(v, v);
        var p = {};
{steps}        t = fma(mul_(p, z), v, v);
    }} else {{
        t = fma(-2.0, recip_(add_(exp_(add_(v, v)), 1.0)), 1.0);
    }}
    return select(t, -t, u < 0.0);
}}
",
        hex(functions::TANH[0])
    )
}

/// The logits of a row from the output matrix's sums: cap * tanh(sum * scale / cap).
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `count` rows | uniform |
/// | 1 | the product, [row][part][vocab] | read |
/// | 2 | [row][vocab] | write |
///
/// Dispatch [vocab / 256 rounded up, rows, 1].
pub fn logits(vocab: usize, parts: Sums, scale: f32, cap: f32) -> Kernel {
    use Access::*;
    assert!(vocab % 4 == 0);
    let (four, within) = (vocab / 4, scale / cap);
    let mut b = [POS, functions::wgsl(), &tanh_text()].concat();
    b += &format!(
        "
@group(0) @binding(1) var<storage, read> y: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> out: array<vec4<f32>>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {{
    let row = group.y;
    let c = group.x * 64u + lane;
    if (row >= pp.count || c >= {four}u) {{
        return;
    }}
    let at = row * {}u + c;
    let u = mul4_({}, vec4<f32>({}));
    out[row * {four}u + c] = mul4_(vec4<f32>(tanh_(u.x), tanh_(u.y), tanh_(u.z), tanh_(u.w)), vec4<f32>({}));
}}
",
        parts.count() * four,
        parts.text("add4_", |p| format!("y[at + {}u]", p * four)),
        hex(within),
        hex(cap),
    );
    let twin = Arc::new(move |b: &Bound, _: [u32; 3]| {
        crate::cpu::run(b.pos().count as usize, &|t| {
            fast(|| {
                // Safety: a row of its own for each task.
                let out = unsafe { b.f32s_mut(2, t * vocab..(t + 1) * vocab) };
                out.iter_mut().enumerate().for_each(|(c, o)| *o = tanh(whole(b.f32s(1), parts, vocab, t, c) * within) * cap);
            })
        })
    });
    Kernel { name: format!("logits {vocab} of {parts} parts"), text: b, constants: vec![], access: vec![Uniform, Read, Write], twin }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemo_kernels::Pos;
    use crate::nemo_kernels::testing::{Room, floats, numbers, same_but_near_nothing, same_on_the_card, text_is_sound};

    #[test]
    fn a_tangent() {
        for v in numbers(3, 4000, 3.0).into_iter().chain([0.0, 0.62, 0.63, 19.0, 21.0, 1e9]) {
            let want = (v as f64).tanh();
            assert!((tanh(v) as f64 - want).abs() <= 4e-7 * want.abs(), "{v}: {} for {want}", tanh(v));
            assert_eq!(tanh(-v), -tanh(v));
        }
    }

    #[test]
    fn after_a_product() {
        let (width, eps) = (1024, [1e-8, 1e-5]);
        for (parts, rows) in [(Sums { parts: 4, quarters: 1 }, 1), (Sums { parts: 12, quarters: 1 }, 5), (Sums::WHOLE, 40), (Sums { parts: 4, quarters: 4 }, 3)] {
            let kernel = after(width, parts, eps, false);
            text_is_sound(&kernel);
            let of = |seed, count, size| floats(&numbers(seed, count, size));
            let room = Room::new(
                Pos { count: rows as u32, ..Default::default() },
                [of(1, rows * parts.count() * width, 0.3), of(2, width, 1.0), of(3, width, 1.0), of(4, rows * width, 2.0), vec![0; width * rows]],
            );
            same_on_the_card(&kernel, &room, [rows as u32, 1, 1]);
            // The same with what comes behind the norm in 16 bits, as the products on the matrix units take it.
            let (short, mut halves) = (after(width, parts, eps, true), room.clone());
            text_is_sound(&short);
            halves.0[5] = vec![0; rows.next_multiple_of(16) * width / 2];
            same_but_near_nothing(&short, &halves, [rows as u32, 1, 1], 5);
            // The twin against the formula in 64 bits.
            let mut done = room.clone();
            done.twin(&kernel, [rows as u32, 1, 1]);
            let f = |room: &Room, i: usize| room.f32s(i).iter().map(|v| *v as f64).collect::<Vec<_>>();
            let (y, post, norm, old, x, a) = (f(&room, 1), f(&room, 2), f(&room, 3), f(&room, 4), f(&done, 4), f(&done, 5));
            for t in 0..rows {
                let r: Vec<f64> = (0..width).map(|c| (0..parts.count()).map(|p| y[(t * parts.count() + p) * width + c]).sum()).collect();
                let rms = |v: &[f64], eps: f32| (v.iter().map(|v| v * v).sum::<f64>() / width as f64 + eps as f64).sqrt();
                let by = rms(&r, eps[0]);
                let new: Vec<f64> = (0..width).map(|c| old[t * width + c] + r[c] / by * post[c]).collect();
                let by = rms(&new, eps[1]);
                for c in 0..width {
                    assert!((x[t * width + c] - new[c]).abs() < 2e-6 * new[c].abs().max(1.0));
                    assert!((a[t * width + c] - new[c] / by * norm[c]).abs() < 2e-6);
                }
            }
        }
    }

    #[test]
    fn elementwise_kernels() {
        for (parts, rows) in [(Sums { parts: 4, quarters: 4 }, 3), (Sums::WHOLE, 40)] {
            let (kernel, hidden) = (swiglu(1536, parts), 1536);
            text_is_sound(&kernel);
            let room = Room::new(
                Pos { count: rows as u32, ..Default::default() },
                [floats(&numbers(5, rows * parts.count() * hidden, 3.0)), floats(&numbers(6, rows * parts.count() * hidden, 3.0)), vec![0; hidden * rows]],
            );
            same_on_the_card(&kernel, &room, [hidden as u32 / 256, rows as u32, 1]);
        }
        for (of_halves, rows) in [(false, 3), (true, 40)] {
            let (kernel, hidden) = (crate::slabs::units::swiglu(1536, of_halves), 1536);
            text_is_sound(&kernel);
            let given = |seed| {
                let v = numbers(seed, rows * hidden, 3.0);
                if of_halves { v.chunks_exact(2).map(|v| attention::half(v[0]) as u32 | (attention::half(v[1]) as u32) << 16).collect() } else { floats(&v) }
            };
            let room = Room::new(Pos { count: rows as u32, ..Default::default() }, [given(5), given(6), vec![0; rows.next_multiple_of(16) * hidden / 2]]);
            same_but_near_nothing(&kernel, &room, crate::nemo_kernels::products::tiled_groups(hidden, rows), 3);
        }
        let kernel = whole_sums(1024, Sums { parts: 12, quarters: 1 });
        text_is_sound(&kernel);
        same_on_the_card(&kernel, &Room::new(Pos { count: 3, ..Default::default() }, [floats(&numbers(8, 3 * 12 * 1024, 1.0)), vec![0; 3 * 1024]]), [4, 3, 1]);
        let (kernel, vocab) = (logits(1000, Sums { parts: 4, quarters: 1 }, 0.196_116_13, 20.0), 1000);
        text_is_sound(&kernel);
        let room = Room::new(Pos { count: 3, ..Default::default() }, [floats(&numbers(7, 3 * 4 * vocab, 30.0)), vec![0; 3 * vocab]]);
        same_on_the_card(&kernel, &room, [4, 3, 1]);
    }
}
