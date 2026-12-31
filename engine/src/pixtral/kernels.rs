//! The picture encoders' own GPU kernels, each beside its twin, as `crate::nemo_kernels` has the text model's. Their matrix products
//! are that module's as they are (`products::product`).
//!
//! ```text
//! NORM(x, w)   f = rsqrt(fma(V(x, x), 1/width, eps))        out = mul(mul(x, f), w)
//! CENTRED(x, w, b)   d = add(x, -mul(V(x, 1), 1/width))     f = rsqrt(fma(V(d, d), 1/width, eps))     out = fma(mul(d, f), w, b)
//! TURN         for a pair (a, b) of neighbours, c and s from the table:   a' = fma(a, c, mul(-b, s))   b' = fma(a, s, mul(b, c))
//! ATTENTION    z_j = mul(C(q_h, k_jh), 1/sqrt(head))        e_j = exp(sub(z_j, the greatest z))        t = recip(V(e, 1))
//!              c_m = the sum over j = m, m + 4, m + 8, ... of e_j v_jh by a fused multiply-add from +0, m = 0 .. 3
//!              a_h = mul(add(add(c_0, c_2), add(c_1, c_3)), t)
//! GATED        mul(silu(gate), up)
//! ADDED        add(x, u)
//! GATHERED     m[token][4 c + 2 i + j] = y[patch (2 row + i, 2 column + j)][c]
//! GELU(v)      z = mul(|v|, 1/sqrt 2)    t = recip(fma(0.3275911, z, 1))    p = 1.061405429, then p = fma(p, t, k) for the four of `ERF`
//!              h = mul(mul(mul(p, t), exp(-mul(z, z))), 0.5)                 out = fma(-|v|, h, max(v, 0))
//! ```
//!
//! Every patch of a picture, or of a window of one, reads every patch of it, and each head has keys and values of its own. Its patches are a
//! multiple of 4, and `Pos` says of it: `pos` the patch (of `gathered` the token) of row 0, `count` the rows served, `copy`
//! the picture's patches, `to` its patches across.
//!
//! **Biases.** Where an encoder's matrices have them, the kernel that takes a product's numbers next adds them first (`turn`, `bent`, `added`),
//! and the values' goes to their sum (`values`): the shares of a softmax are 1 together.
//!
//! **What a thread is.** In `scores` a thread has four keys, in `values` two of a head's numbers, for some rows at a time whose queries or
//! e stand at places that do not depend on the thread: the driver reads those once for all threads of a subgroup. What a thread reads for
//! itself, a number of its keys or its two of a value, stands beside what its neighbours read, so that a subgroup's load is whole
//! cache lines: the keys are laid for it (`turn`). And it asks for the next ones all at once, for these kernels wait for the memory more
//! than for their sums. The other way round, a thread a row, `values` read the whole table of e once for every 16 of a head's
//! numbers. A full HD picture of 6,032 patches, ms in all of its blocks (RX 7900 GRE, `KEYHOLE_VISION_PROFILE=1 engine vision`):
//!
//! | | a thread a row, rounds of 64 | as it is, rounds of 80 |
//! |---|---|---|
//! | scores | 709 | 335 |
//! | softmax | 174 | 151 |
//! | sums of values | 1,343 | 448 |

use crate::functions::{exp, hex, recip, rsqrt, silu, wgsl};
use crate::nemo_kernels::{Access, Bound, Kernel, POS, WHOLE_V, fast, sum_v};
use std::sync::Arc;

/// Keys that lie side by side, number by number, and that a workgroup of `scores` takes; the rows it takes; and the numbers of a
/// head that it asks for at once.
const KEYS: usize = 256;
const ROWS: usize = 16;
const AHEAD: usize = 8;
/// The classes of a value's sum; the rows that a workgroup of `values` takes, and the fours of patches that it asks for at once.
const CLASSES: usize = 4;
const PAIR: usize = 2;
const FOURS: usize = 8;

/// A kernel's text: `Pos`, the functions, its sizes as constants, then `body`.
fn text(sizes: &[(&str, usize)], numbers: &[(&str, f32)], body: &[&str]) -> String {
    let sizes: String = sizes.iter().map(|(name, v)| format!("const {name} = {v}u;\n")).collect();
    let numbers: String = numbers.iter().map(|(name, v)| format!("const {name} = {};\n", hex(*v))).collect();
    [POS, wgsl(), "\n", &sizes, &numbers, &body.concat()].concat()
}

/// The 32-bit number nearest to 1/sqrt(head).
fn root(head: usize) -> f32 {
    (1.0 / (head as f64).sqrt()) as f32
}

fn quarter(n: usize) -> usize {
    assert!(n % 4 == 0 && n > 0, "whole vec4s");
    n / 4
}

fn lines(n: usize, line: impl Fn(usize) -> String) -> String {
    (0..n).map(line).collect()
}

/// Where the first number of key `p` lies among `n` laid keys of `width` numbers, `h` being its head of `head` numbers, and how far on
/// the next one is. `KEYS` keys, and the last ones that are fewer, lie as [head][number][key].
fn laid(p: usize, n: usize, width: usize, h: usize, head: usize) -> (usize, usize) {
    let block = p / KEYS * KEYS;
    let keys = KEYS.min(n - block);
    (block * width + h * head * keys + p - block, keys)
}

/// NORM of each row.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | x, [row][width] | read |
/// | 2 | w, [width] | read |
/// | 3 | y, [row][width] | write |
///
/// Dispatch (rows, 1, 1).
pub fn norm(width: usize, eps: f32) -> Kernel {
    use Access::*;
    assert!(width.is_power_of_two(), "1/width is exact");
    let part = 1.0 / width as f32;
    let twin = move |b: &Bound, groups: [u32; 3]| {
        crate::cpu::run(groups[0] as usize, &|row| {
            let x = &b.f32s(1)[row * width..][..width];
            // Safety: each task writes its own row.
            let y = unsafe { b.f32s_mut(3, row * width..(row + 1) * width) };
            fast(|| {
                let f = rsqrt(sum_v(x.iter().map(|&x| (x, x))).mul_add(part, eps));
                for ((y, x), w) in y.iter_mut().zip(x).zip(&b.f32s(2)[..width]) {
                    *y = x * f * w;
                }
            });
        });
    };
    Kernel {
        name: format!("picture norm {width}"),
        text: text(&[("ROW", quarter(width))], &[("PART", part), ("EPS", eps)], &[WHOLE_V, NORM]),
        constants: vec![],
        access: vec![Uniform, Read, Read, Write],
        twin: Arc::new(twin),
    }
}

const NORM: &str = "
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.x * ROW;
    var s = vec4<f32>();
    for (var i = lane; i < ROW; i += 256u) {
        let v = x[at + i];
        s = fma(v, v, s);
    }
    let f = rsqrt_(fma(whole_v(lane, s), PART, EPS));
    for (var i = lane; i < ROW; i += 256u) {
        y[at + i] = mul4_(mul4_(x[at + i], vec4<f32>(f)), w[i]);
    }
}
";

/// CENTRED of each row: the norm about its mean.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | x, [row][width] | read |
/// | 2 | w, [width] | read |
/// | 3 | b, [width] | read |
/// | 4 | y, [row][width] | write |
///
/// Dispatch (rows, 1, 1).
pub fn centred(width: usize, eps: f32) -> Kernel {
    use Access::*;
    let part = 1.0 / width as f32;
    let twin = move |b: &Bound, groups: [u32; 3]| {
        crate::cpu::run(groups[0] as usize, &|row| {
            let x = &b.f32s(1)[row * width..][..width];
            // Safety: each task writes its own row.
            let y = unsafe { b.f32s_mut(4, row * width..(row + 1) * width) };
            fast(|| {
                let less = -(sum_v(x.iter().map(|&x| (x, 1.0))) * part);
                let f = rsqrt(sum_v(x.iter().map(|&x| (x + less, x + less))).mul_add(part, eps));
                for (((y, x), w), b) in y.iter_mut().zip(x).zip(&b.f32s(2)[..width]).zip(&b.f32s(3)[..width]) {
                    *y = ((x + less) * f).mul_add(*w, *b);
                }
            });
        });
    };
    Kernel {
        name: format!("picture centred {width}"),
        text: text(&[("ROW", quarter(width))], &[("PART", part), ("EPS", eps)], &[WHOLE_V, CENTRED]),
        constants: vec![],
        access: vec![Uniform, Read, Read, Read, Write],
        twin: Arc::new(twin),
    }
}

const CENTRED: &str = "
@group(0) @binding(1) var<storage, read> x: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> w: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> y: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let at = group.x * ROW;
    var s = vec4<f32>();
    for (var i = lane; i < ROW; i += 256u) {
        s = fma(x[at + i], vec4<f32>(1.0), s);
    }
    let less = vec4<f32>(-mul_(whole_v(lane, s), PART));
    workgroupBarrier(); // the sums' memory is written again
    s = vec4<f32>();
    for (var i = lane; i < ROW; i += 256u) {
        let d = add4_(x[at + i], less);
        s = fma(d, d, s);
    }
    let f = rsqrt_(fma(whole_v(lane, s), PART, EPS));
    for (var i = lane; i < ROW; i += 256u) {
        y[at + i] = fma(mul4_(add4_(x[at + i], less), vec4<f32>(f)), w[i], b[i]);
    }
}
";

/// Where `turn` finds what turns a patch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Places {
    /// The table has a row for each place in a line or a column (`size::turns`): the first half of a head turns by the patch's row, the second by its
    /// column, and the patches of a picture stand line by line.
    Grid,
    /// The table has a row for each patch, and both matrices have a bias, which is added first.
    Listed,
}

/// TURN of the queries and keys of some of a picture's patches, whole fours of them: the queries in place, the keys laid as `scores`
/// reads them.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | the table, [place][head] | read |
/// | 2 | q, [row][heads][head] | write (read too) |
/// | 3 | k, [row][heads][head] | read |
/// | 4 | all keys of the picture, laid: [`KEYS` of them][heads][head][key] | write |
/// | 5, 6 | `Listed`: the biases of q and of k, [heads][head] | read |
///
/// Dispatch `turn_groups`.
pub fn turn(heads: usize, head: usize, places: Places) -> Kernel {
    use Access::*;
    assert!(head % 8 == 0, "whole vec4s for the row's half of a head and for the column's");
    let (width, listed) = (heads * head, places == Places::Listed);
    let twin = move |b: &Bound, _: [u32; 3]| {
        let pos = b.pos();
        assert!(pos.pos % 4 == 0 && pos.count % 4 == 0, "whole fours of patches");
        crate::cpu::run(pos.count as usize / 4 * heads, &|task| {
            let (first, h) = (4 * (task / heads), task % heads);
            let mut keys = vec![[0f32; 4]; head];
            for i in 0..4 {
                let p = pos.pos as usize + first + i;
                let of = |place: usize| &b.f32s(1)[place * head..][..head];
                let (down, across) = if listed { (of(p), of(p)) } else { (of(p / pos.to as usize), of(p % pos.to as usize)) };
                let turned = |v: &[f32], e: usize| {
                    let (t, of) = (if e < head / 2 { down } else { across }, e / 2 * 2);
                    if e % 2 == 0 { v[of].mul_add(t[of], -v[of + 1] * t[of + 1]) } else { v[of].mul_add(t[of + 1], v[of + 1] * t[of]) }
                };
                let at = (first + i) * width + h * head;
                // Safety: this row's head is this task's alone.
                let q = unsafe { b.f32s_mut(2, at..at + head) };
                let from = |v: &[f32], bias: usize| match listed {
                    true => v.iter().zip(&b.f32s(bias)[h * head..]).map(|(v, b)| v + b).collect(),
                    false => v.to_vec(),
                };
                let (was, k) = (from(q, 5), from(&b.f32s(3)[at..][..head], 6));
                fast(|| (0..head).for_each(|e| (q[e], keys[e][i]) = (turned(&was, e), turned(&k, e))));
            }
            let (at, next) = laid(pos.pos as usize + first, pos.copy as usize, width, h, head);
            // Safety: these four keys' numbers are this task's alone.
            keys.iter().enumerate().for_each(|(e, four)| unsafe { b.f32s_mut(4, at + e * next..at + e * next + 4) }.copy_from_slice(four));
        });
    };
    let body = TURN
        .replace("BIASES\n", if listed { "@group(0) @binding(5) var<storage, read> bq: array<vec4<f32>>;\n@group(0) @binding(6) var<storage, read> bk: array<vec4<f32>>;\n" } else { "" })
        .replace("PLACE", if listed { "p" } else { "select(p % pp.to, p / pp.to, e < EACH / 2u)" })
        .replace("QUERY", if listed { "add4_(q[at], bq[group.x * EACH + i % EACH])" } else { "q[at]" })
        .replace("TURNED\n", &lines(4, |i| {
            let own = format!("k[(first + {i}u) * ROW + group.x * EACH + e]");
            format!("        let k{i} = turned({}, p + {i}u, e);\n", if listed { format!("add4_({own}, bk[group.x * EACH + e])") } else { own })
        }))
        .replace("WRITES\n", &lines(4, |i| {
            let e = ["x", "y", "z", "w"][i];
            format!("        keys[to + (4u * e + {i}u) * fours] = vec4<f32>(k0.{e}, k1.{e}, k2.{e}, k3.{e});\n")
        }));
    Kernel {
        name: format!("picture turn {heads}x{head} {places:?}"),
        text: text(&[("ROW", quarter(width)), ("EACH", quarter(head)), ("KEYS", KEYS), ("THREADS", KEYS / 4)], &[], &[&body]),
        constants: vec![],
        access: [&[Uniform, Read, Write, Read, Write][..], if listed { &[Read, Read] } else { &[] }].concat(),
        twin: Arc::new(twin),
    }
}

/// (heads, groups of `KEYS` rows, 1).
pub fn turn_groups(heads: usize, rows: usize) -> [u32; 3] {
    [heads as u32, rows.div_ceil(KEYS) as u32, 1]
}

/// A workgroup has a head of `KEYS` rows. For the queries its threads stand side by side in the rows, for the keys each has four rows of its
/// own. A vec4 of the table is the cosine and sine of one pair and those of the next, as a vec4 of a head is the one pair and the next.
const TURN: &str = "
@group(0) @binding(1) var<storage, read> table: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> q: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> k: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> keys: array<vec4<f32>>;
BIASES

// Vec4 e of patch p's head.
fn turned(v: vec4<f32>, p: u32, e: u32) -> vec4<f32> {
    let t = table[PLACE * EACH + e];
    return vec4<f32>(
        fma(v.x, t.x, mul_(-v.y, t.y)),
        fma(v.x, t.y, mul_(v.y, t.x)),
        fma(v.z, t.z, mul_(-v.w, t.w)),
        fma(v.z, t.w, mul_(v.w, t.z)),
    );
}

@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    for (var i = lane; i < KEYS * EACH; i += THREADS) {
        let row = group.y * KEYS + i / EACH;
        if (row < pp.count) {
            let at = row * ROW + group.x * EACH + i % EACH;
            q[at] = turned(QUERY, pp.pos + row, i % EACH);
        }
    }
    let first = group.y * KEYS + 4u * lane;
    if (first >= pp.count) {
        return;
    }
    let p = pp.pos + first;
    let block = p / KEYS * KEYS;
    let fours = min(KEYS, pp.copy - block) / 4u;
    let to = block * ROW + group.x * (4u * EACH) * fours + (p - block) / 4u;
    for (var e = 0u; e < EACH; e++) {
TURNED
WRITES
    }
}
";

/// The scores z.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | q, [row][heads][head] | read |
/// | 2 | the picture's keys as `turn` lays them | read |
/// | 3 | z, [row][heads][the picture's patches] | write |
///
/// Dispatch `scores_groups`.
pub fn scores(heads: usize, head: usize) -> Kernel {
    use Access::*;
    assert!(head % AHEAD == 0);
    let (width, by) = (heads * head, root(head));
    let first = lines(ROWS, |r| format!("    let row{r} = min(first + {r}u, pp.count - 1u);\n    let q{r} = row{r} * ROW + group.z * EACH;\n    var s{r} = vec4<f32>();\n"));
    let mut next = lines(AHEAD, |i| format!("        let k{i} = k[key + (d + {i}u) * fours];\n"));
    for v in 0..AHEAD / 4 {
        next += &lines(ROWS, |r| format!("        let q{r}_{v} = q[q{r} + d / 4u + {v}u];\n"));
        next += &lines(4, |e| lines(ROWS, |r| format!("        s{r} = fma(vec4<f32>(q{r}_{v}.{}), k{}, s{r});\n", ["x", "y", "z", "w"][e], 4 * v + e)));
    }
    let writes = lines(ROWS, |r| format!("    if (first + {r}u < pp.count) {{\n        z[(row{r} * HEADS + group.z) * (pp.copy / 4u) + block / 4u + lane] = mul4_(s{r}, vec4<f32>(ROOT));\n    }}\n"));
    let twin = move |b: &Bound, _: [u32; 3]| {
        let n = b.pos().copy as usize;
        crate::cpu::run(b.pos().count as usize * heads, &|task| {
            let (row, h) = (task / heads, task % heads);
            let q = &b.f32s(1)[row * width + h * head..][..head];
            // Safety: this row's head is this task's alone.
            let z = unsafe { b.f32s_mut(3, task * n..(task + 1) * n) };
            z.fill(0.0);
            fast(|| {
                for (i, z) in z.chunks_mut(KEYS).enumerate() {
                    let (at, keys) = laid(i * KEYS, n, width, h, head);
                    for (q, k) in q.iter().zip(b.f32s(2)[at..].chunks_exact(keys)) {
                        z.iter_mut().zip(k).for_each(|(z, k)| *z = q.mul_add(*k, *z));
                    }
                    z.iter_mut().for_each(|z| *z *= by);
                }
            });
        });
    };
    Kernel {
        name: format!("picture scores {heads}x{head}"),
        text: text(
            &[("HEADS", heads), ("ROW", quarter(width)), ("EACH", quarter(head)), ("ROWS", ROWS), ("KEYS", KEYS), ("THREADS", KEYS / 4), ("AHEAD", AHEAD)],
            &[("ROOT", by)],
            &[&SCORES.replace("FIRST\n", &first).replace("NEXT\n", &next).replace("WRITES\n", &writes)],
        ),
        constants: vec![],
        access: vec![Uniform, Read, Read, Write],
        twin: Arc::new(twin),
    }
}

/// (groups of `ROWS` rows, stretches of `KEYS` keys, heads): those that read the same keys run at the same time.
pub fn scores_groups(heads: usize, rows: usize, patches: usize) -> [u32; 3] {
    [rows.div_ceil(ROWS) as u32, patches.div_ceil(KEYS) as u32, heads as u32]
}

/// A row past the last is the last again, and not written.
const SCORES: &str = "
@group(0) @binding(1) var<storage, read> q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> k: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> z: array<vec4<f32>>;

@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let first = group.x * ROWS;
    let block = group.y * KEYS;
    let fours = min(KEYS, pp.copy - block) / 4u;
    if (lane >= fours) {
        return;
    }
    let key = block * ROW + group.z * (4u * EACH) * fours + lane;
FIRST
    for (var d = 0u; d < 4u * EACH; d += AHEAD) {
NEXT
    }
WRITES
}
";

/// The softmax without its division, in place, and the factor that is left.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | z, then e: [row][heads][the picture's patches] | write (read too) |
/// | 2 | t, [row][heads] | write |
///
/// Dispatch (heads, rows, 1).
pub fn soft(heads: usize) -> Kernel {
    use Access::*;
    let twin = move |b: &Bound, groups: [u32; 3]| {
        let n = b.pos().copy as usize;
        crate::cpu::run((groups[0] * groups[1]) as usize, &|at| {
            // Safety: this row's head is this task's alone.
            let (e, t) = unsafe { (b.f32s_mut(1, at * n..(at + 1) * n), b.f32s_mut(2, at..at + 1)) };
            fast(|| {
                let most = e.iter().fold(f32::MIN, |m, z| m.max(*z));
                e.iter_mut().for_each(|e| *e = exp(*e - most));
                t[0] = recip(sum_v(e.iter().map(|&e| (e, 1.0))));
            });
        });
    };
    Kernel { name: format!("picture soft {heads}"), text: text(&[("HEADS", heads)], &[], &[WHOLE_V, SOFT]), constants: vec![], access: vec![Uniform, Write, Write], twin: Arc::new(twin) }
}

const SOFT: &str = "
@group(0) @binding(1) var<storage, read_write> soft: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> total: array<f32>;
var<workgroup> greatest: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let n = pp.copy / 4u;
    let head = group.y * HEADS + group.x;
    let at = head * n;
    var m4 = vec4<f32>(-0x1.fffffep127f);
    for (var i = lane; i < n; i += 256u) {
        m4 = max(m4, soft[at + i]);
    }
    greatest[lane] = max(max(m4.x, m4.y), max(m4.z, m4.w));
    workgroupBarrier();
    for (var half = 128u; half > 0u; half >>= 1u) {
        if (lane < half) {
            greatest[lane] = max(greatest[lane], greatest[lane + half]);
        }
        workgroupBarrier();
    }
    let less = vec4<f32>(-greatest[0]);
    var s = vec4<f32>();
    for (var i = lane; i < n; i += 256u) {
        let x = add4_(soft[at + i], less);
        let e = vec4<f32>(exp_(x.x), exp_(x.y), exp_(x.z), exp_(x.w));
        soft[at + i] = e;
        s = fma(e, vec4<f32>(1.0), s);
    }
    let sum = whole_v(lane, s);
    if (lane == 0u) {
        total[head] = recip_(sum);
    }
}
";

/// The values' sums in their four classes, joined; `biased`: and the values' bias added.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | e, [row][heads][the picture's patches] | read |
/// | 2 | t, [row][heads] | read |
/// | 3 | v, [the picture's patch][heads][head] | read |
/// | 4 | a, [row][heads][head] | write |
/// | 5 | `biased`: the bias, [heads][head] | read |
///
/// Dispatch `values_groups`.
pub fn values(heads: usize, head: usize, biased: bool) -> Kernel {
    use Access::*;
    let width = heads * head;
    let class = ["x", "y", "z", "w"];
    let first = lines(PAIR, |r| format!("    let row{r} = min(first + {r}u, pp.count - 1u);\n    let e{r} = (row{r} * HEADS + group.x) * fours;\n") + &lines(CLASSES, |m| format!("    var c{r}_{m} = vec2<f32>();\n")));
    let some = |fours: usize| {
        lines(fours, |i| lines(CLASSES, |m| format!("        let v{i}_{m} = v[(4u * j + {}u) * ROW + own];\n", 4 * i + m)))
            + &lines(PAIR, |r| lines(fours, |i| format!("        let e{r}_{i} = e[e{r} + j + {i}u];\n")))
            + &lines(fours, |i| lines(CLASSES, |m| lines(PAIR, |r| format!("        c{r}_{m} = fma(vec2<f32>(e{r}_{i}.{}), v{i}_{m}, c{r}_{m});\n", class[m]))))
    };
    let joined = |r: usize, e: &str| {
        let sum = format!("mul_(add_(add_(c{r}_0.{e}, c{r}_2.{e}), add_(c{r}_1.{e}, c{r}_3.{e})), t)");
        if biased { format!("add_({sum}, b[own].{e})") } else { sum }
    };
    let writes = lines(PAIR, |r| format!("    if (first + {r}u < pp.count) {{\n        let t = total[row{r} * HEADS + group.x];\n        a[row{r} * ROW + own] = vec2<f32>({}, {});\n    }}\n", joined(r, "x"), joined(r, "y")));
    let twin = move |b: &Bound, _: [u32; 3]| {
        let n = b.pos().copy as usize;
        crate::cpu::run(b.pos().count as usize * heads, &|at| {
            let (row, h) = (at / heads, at % heads);
            let mut c = vec![0f32; CLASSES * head];
            // Safety: this row's head is this task's alone.
            let a = unsafe { b.f32s_mut(4, row * width + h * head..row * width + (h + 1) * head) };
            fast(|| {
                for (j, e) in b.f32s(1)[at * n..][..n].iter().enumerate() {
                    let v = &b.f32s(3)[j * width + h * head..][..head];
                    c[j % CLASSES * head..][..head].iter_mut().zip(v).for_each(|(c, v)| *c = e.mul_add(*v, *c));
                }
                for (i, a) in a.iter_mut().enumerate() {
                    let c = |m: usize| c[m * head + i];
                    *a = ((c(0) + c(2)) + (c(1) + c(3))) * b.f32s(2)[at];
                    if biased {
                        *a += b.f32s(5)[h * head + i];
                    }
                }
            });
        });
    };
    Kernel {
        name: format!("picture values {heads}x{head}{}", if biased { " biased" } else { "" }),
        text: text(
            &[("HEADS", heads), ("ROW", width / 2), ("THREADS", head / 2), ("ROWS", PAIR), ("AHEAD", FOURS)],
            &[],
            &[bias_at(5, "vec2", biased).as_str(), &VALUES.replace("FIRST\n", &first).replace("WHOLE\n", &some(FOURS)).replace("REST\n", &some(1)).replace("WRITES\n", &writes)],
        ),
        constants: vec![],
        access: with_bias(&[Uniform, Read, Read, Read, Write], biased),
        twin: Arc::new(twin),
    }
}

/// (heads, groups of `PAIR` rows, 1): the heads by turns, for groups that all read the same values wait for one another: 24 ms a block for 15
/// on a full HD picture.
pub fn values_groups(heads: usize, rows: usize) -> [u32; 3] {
    [heads as u32, rows.div_ceil(PAIR) as u32, 1]
}

/// A row past the last is the last again, and not written.
const VALUES: &str = "
@group(0) @binding(1) var<storage, read> e: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> total: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> a: array<vec2<f32>>;

@compute @workgroup_size(THREADS)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let fours = pp.copy / 4u;
    let first = group.y * ROWS;
    let own = group.x * THREADS + lane; // the thread's two numbers of a row
FIRST
    var j = 0u; // four patches
    for (; j + AHEAD <= fours; j += AHEAD) {
WHOLE
    }
    for (; j < fours; j++) {
REST
    }
WRITES
}
";

/// The declaration of a kernel's bias, `b`, where it has one.
fn bias_at(binding: usize, of: &str, biased: bool) -> String {
    if biased { format!("@group(0) @binding({binding}) var<storage, read> b: array<{of}<f32>>;\n") } else { String::new() }
}

/// A kernel's bindings, with that of its bias behind them where it has one.
fn with_bias(own: &[Access], biased: bool) -> Vec<Access> {
    [own, if biased { &[Access::Read] } else { &[] }].concat()
}

/// The head of the kernels that take the rows number by number: i is a vec4 of a row, `at` its place.
const EACH_NUMBER: &str = "
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = group.x * 256u + lane;
    if (i >= ROW) {
        return;
    }
    let at = group.y * ROW + i;
";

/// For kernels of 256 threads, each a vec4 of a row of `cols` numbers: (groups of a row, rows, 1).
pub fn groups_by_element(cols: usize, rows: usize) -> [u32; 3] {
    [cols.div_ceil(4 * 256) as u32, rows as u32, 1]
}

/// A twin that takes the rows of `cols` numbers of the binding it writes one by one: f(row, the row's numbers).
fn by_row(cols: usize, b: &Bound, written: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    crate::cpu::run(b.pos().count as usize, &|row| {
        // Safety: each task writes its own row.
        let out = unsafe { b.f32s_mut(written, row * cols..(row + 1) * cols) };
        fast(|| f(row, out));
    });
}

/// GATED, in place of the gate.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | up, [row][cols] | read |
/// | 2 | gate, [row][cols] | write (read too) |
///
/// Dispatch `groups_by_element`.
pub fn gated(cols: usize) -> Kernel {
    use Access::*;
    let body = "@group(0) @binding(1) var<storage, read> up: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> gate: array<vec4<f32>>;
";
    let own = "    let g = gate[at];
    gate[at] = mul4_(vec4<f32>(silu_(g.x), silu_(g.y), silu_(g.z), silu_(g.w)), up[at]);
}
";
    let twin = move |b: &Bound, _: [u32; 3]| by_row(cols, b, 2, |row, gate| gate.iter_mut().zip(&b.f32s(1)[row * cols..]).for_each(|(g, up)| *g = silu(*g) * up));
    Kernel { name: format!("picture gated {cols}"), text: text(&[("ROW", quarter(cols))], &[], &[body, EACH_NUMBER, own]), constants: vec![], access: vec![Uniform, Read, Write], twin: Arc::new(twin) }
}

/// ADDED: a part's output, `biased` with its bias added first, to the rows it came from.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | u, [row][cols] | read |
/// | 2 | x, [row][cols] | write (read too) |
/// | 3 | `biased`: the bias, [cols] | read |
///
/// Dispatch `groups_by_element`.
pub fn added(cols: usize, biased: bool) -> Kernel {
    use Access::*;
    let body = "@group(0) @binding(1) var<storage, read> u: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> x: array<vec4<f32>>;
";
    let own = if biased { "    x[at] = add4_(x[at], add4_(u[at], b[i]));\n}\n" } else { "    x[at] = add4_(x[at], u[at]);\n}\n" };
    let twin = move |b: &Bound, _: [u32; 3]| by_row(cols, b, 2, |row, x| {
        let u = &b.f32s(1)[row * cols..];
        match biased {
            true => x.iter_mut().zip(u).zip(b.f32s(3)).for_each(|((x, u), b)| *x += u + b),
            false => x.iter_mut().zip(u).for_each(|(x, u)| *x += u),
        }
    });
    Kernel {
        name: format!("picture added {cols}{}", if biased { " biased" } else { "" }),
        text: text(&[("ROW", quarter(cols))], &[], &[body, &bias_at(3, "vec4", biased), EACH_NUMBER, own]),
        constants: vec![],
        access: with_bias(&[Uniform, Read, Write], biased),
        twin: Arc::new(twin),
    }
}

/// The place of the patch in row r and column c among those of a picture of `across` patches a line and so many lines, which stand window behind
/// window, each a square of `side` patches or what the picture's edge leaves of it, line by line.
pub fn in_windows([r, c]: [usize; 2], [across, down]: [usize; 2], side: usize) -> usize {
    let (top, left) = (r / side * side, c / side * side);
    let (high, wide) = (side.min(down - top), side.min(across - left));
    top * across + left * high + (r - top) * wide + c - left
}

/// GATHERED: a row for a token out of the rows of its four patches, which stand line by line in the picture, or window behind window
/// (`in_windows`) where `window` gives the side of one.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos`: `pos` a token, `count` tokens | uniform |
/// | 1 | y, [the picture's patch][width] | read |
/// | 2 | m, [row][4 width] | write |
///
/// Dispatch `groups_by_element(width, tokens)`.
pub fn gathered(width: usize, window: Option<usize>) -> Kernel {
    use Access::*;
    assert!(window.is_none_or(|side| side % 2 == 0 && side > 0), "a token is of one window");
    let twin = move |b: &Bound, _: [u32; 3]| {
        let pos = b.pos();
        let (first, across, down) = (pos.pos as usize, pos.to as usize, (pos.copy / pos.to) as usize);
        by_row(4 * width, b, 2, |row, m| {
            let (r, c) = (2 * ((first + row) / (across / 2)), 2 * ((first + row) % (across / 2)));
            for (from, [y, x]) in [[0, 0], [0, 1], [1, 0], [1, 1]].into_iter().enumerate() {
                let patch = in_windows([r + y, c + x], [across, down], window.unwrap_or(usize::MAX));
                b.f32s(1)[patch * width..][..width].iter().enumerate().for_each(|(c, y)| m[4 * c + from] = *y);
            }
        })
    };
    let (sizes, body, name) = match window {
        None => (vec![("ROW", quarter(width))], GATHERED.replace("CORNER\n", "    let corner = (2u * (token / across) * pp.to + 2u * (token % across)) * ROW + i;\n    let line = pp.to;\n"), String::new()),
        Some(side) => (vec![("ROW", quarter(width)), ("SIDE", side)], GATHERED.replace("CORNER\n", CORNER_IN_WINDOWS), format!(" in windows of {side}")),
    };
    Kernel { name: format!("picture gathered {width}{name}"), text: text(&sizes, &[], &[&body]), constants: vec![], access: vec![Uniform, Read, Write], twin: Arc::new(twin) }
}

/// `in_windows` of a token's first patch, and how far on the patch below it is: a window's width.
const CORNER_IN_WINDOWS: &str = "    let r = 2u * (token / across);
    let c = 2u * (token % across);
    let top = r / SIDE * SIDE;
    let left = c / SIDE * SIDE;
    let line = min(SIDE, pp.to - left);
    let corner = (top * pp.to + left * min(SIDE, pp.copy / pp.to - top) + (r - top) * line + c - left) * ROW + i;
";

const GATHERED: &str = "
@group(0) @binding(1) var<storage, read> y: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> m: array<vec4<f32>>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = group.x * 256u + lane; // four channels
    if (i >= ROW) {
        return;
    }
    let token = pp.pos + group.y;
    let across = pp.to / 2u;
CORNER
    let y0 = y[corner];
    let y1 = y[corner + ROW];
    let y2 = y[corner + line * ROW];
    let y3 = y[corner + (line + 1u) * ROW];
    let at = (group.y * ROW + i) * 4u;
    m[at] = vec4<f32>(y0.x, y1.x, y2.x, y3.x);
    m[at + 1u] = vec4<f32>(y0.y, y1.y, y2.y, y3.y);
    m[at + 2u] = vec4<f32>(y0.z, y1.z, y2.z, y3.z);
    m[at + 3u] = vec4<f32>(y0.w, y1.w, y2.w, y3.w);
}
";

/// erfc(z) for z >= 0 as a polynomial in t = 1 / (1 + 0.3275911 z) times t exp(-z z), within 1.5e-7 (Abramowitz and Stegun, 7.1.26):
/// its factors from t^4 down.
const ERF: [f32; 5] = [1.061405429, -1.453152027, 1.421413741, -0.284496736, 0.254829592];
const ERF_T: f32 = 0.3275911;

/// GELU, the exact one and not the tanh form: off by 3.3e-7 at most.
pub fn gelu(v: f32) -> f32 {
    let z = v.abs() * std::f32::consts::FRAC_1_SQRT_2;
    let t = recip(ERF_T.mul_add(z, 1.0));
    let mut p = ERF[0];
    for k in &ERF[1..] {
        p = p.mul_add(t, *k);
    }
    let h = p * t * exp(-(z * z)) * 0.5;
    (-v.abs()).mul_add(h, v.max(0.0))
}

/// GELU of every number, in place, `biased` with its bias added first.
///
/// | binding | holds | |
/// |---|---|---|
/// | 0 | `Pos` | uniform |
/// | 1 | e, [row][cols] | write (read too) |
/// | 2 | `biased`: the bias, [cols] | read |
///
/// Dispatch `groups_by_element`.
pub fn bent(cols: usize, biased: bool) -> Kernel {
    use Access::*;
    let steps: String = ERF[1..].iter().map(|k| format!("    p = fma(p, t, {});\n", hex(*k))).collect();
    let function = format!(
        "@group(0) @binding(1) var<storage, read_write> e: array<vec4<f32>>;

fn gelu_(v: f32) -> f32 {{
    let z = mul_(abs(v), {});
    let t = recip_(fma({}, z, 1.0));
    var p = {};
{steps}    let h = mul_(mul_(mul_(p, t), exp_(-mul_(z, z))), 0.5);
    return fma(-abs(v), h, max(v, 0.0));
}}
",
        hex(std::f32::consts::FRAC_1_SQRT_2),
        hex(ERF_T),
        hex(ERF[0]),
    );
    let own = "    e[at] = vec4<f32>(gelu_(v.x), gelu_(v.y), gelu_(v.z), gelu_(v.w));
}
";
    let from = if biased { "    let v = add4_(e[at], b[i]);\n" } else { "    let v = e[at];\n" };
    let twin = move |b: &Bound, _: [u32; 3]| by_row(cols, b, 1, |_, e| match biased {
        true => e.iter_mut().zip(b.f32s(2)).for_each(|(e, b)| *e = gelu(*e + b)),
        false => e.iter_mut().for_each(|e| *e = gelu(*e)),
    });
    Kernel {
        name: format!("picture gelu {cols}{}", if biased { " biased" } else { "" }),
        text: text(&[("ROW", quarter(cols))], &[], &[&function, &bias_at(2, "vec4", biased), EACH_NUMBER, &[from, own].concat()]),
        constants: vec![],
        access: with_bias(&[Uniform, Write], biased),
        twin: Arc::new(twin),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functions;
    use crate::gpu::Gpu;
    use crate::nemo_kernels::testing::{Room, floats, numbers, text_is_sound};
    use crate::nemo_kernels::{Pos, halve};
    use super::super::size::turns;

    /// A kernel, its buffers, its dispatch, and the binding that is held against numbers written a second way.
    struct Case {
        kernel: Kernel,
        room: Room,
        groups: [u32; 3],
        want: Vec<(usize, Vec<f32>)>,
    }

    /// The twin gives the definition's bits, the text is a kernel, and the card gives the twin's bits.
    fn holds(cases: Vec<Case>) {
        for c in &cases {
            text_is_sound(&c.kernel);
            let mut twin = c.room.clone();
            twin.twin(&c.kernel, c.groups);
            for (binding, want) in &c.want {
                let got = twin.f32s(*binding);
                let parted = got.iter().zip(want).position(|(g, w)| g.to_bits() != w.to_bits());
                assert_eq!((got.len(), parted), (want.len(), None), "{} {:?}, binding {binding}", c.kernel.name, c.room.0[0]);
            }
        }
        let Some(gpu) = Gpu::of_a_test() else { return };
        for c in &cases {
            let (mut twin, mut card) = (c.room.clone(), c.room.clone());
            twin.twin(&c.kernel, c.groups);
            card.card(&gpu, &c.kernel, c.groups);
            for (i, (t, w)) in twin.0.iter().zip(&card.0).enumerate() {
                if let Some(at) = (0..t.len()).find(|&at| t[at] != w[at]) {
                    panic!("{} {:?}: word {at} of binding {i}: the twin {:08x}, the card {:08x}", c.kernel.name, c.room.0[0], t[at], w[at]);
                }
            }
        }
    }

    fn pos(pos: usize, count: usize, patches: usize, across: usize) -> Pos {
        Pos { pos: pos as u32, count: count as u32, copy: patches as u32, to: across as u32 }
    }

    fn blank(count: usize) -> Vec<u32> {
        vec![7; count]
    }

    /// A plain sum over the 1,024 of order V, by its definition.
    fn total(e: &[f32]) -> f32 {
        let mut sums: Vec<f32> = (0..1024).map(|p| e.iter().skip(p).step_by(1024).fold(0.0, |s, e| s + e)).collect();
        halve(&mut sums)
    }

    #[test]
    fn norms() {
        let case = |width: usize, size: f32| {
            let (rows, eps) = (3, 1e-5f32);
            let mut x = numbers(1, rows * width, size);
            x[..width].fill(0.0); // a row of nothing: the epsilon alone
            x[width] = 211_159.0;
            let w = numbers(2, width, 1.0);
            let want = x.chunks(width).flat_map(|x| {
                let mut sums: Vec<f32> = (0..1024).map(|p| x.iter().skip(p).step_by(1024).fold(0.0, |s: f32, x| x.mul_add(*x, s))).collect();
                let f = functions::rsqrt(halve(&mut sums).mul_add((width as f32).recip(), eps));
                x.iter().zip(&w).map(move |(x, w)| (x * f) * w).collect::<Vec<_>>()
            }).collect();
            Case { kernel: norm(width, eps), room: Room::new(pos(0, rows, 0, 0), [floats(&x), floats(&w), blank(rows * width)]), groups: [rows as u32, 1, 1], want: vec![(3, want)] }
        };
        holds(vec![case(64, 1.0), case(256, 1e-4), case(2048, 3.0), case(2048, 5e4), case(4096, 1.0)]);
    }

    /// The norm about the mean, of rows whose mean is far from 0 or is all that they have.
    #[test]
    fn norms_about_the_mean() {
        let case = |width: usize, size: f32, about: f32| {
            let (rows, eps) = (3, 1e-5f32);
            let mut x: Vec<f32> = numbers(1, rows * width, size).iter().map(|x| x + about).collect();
            x[..width].fill(about); // a row of one number: the epsilon alone
            x[width] = 190_500.0;
            let (w, b) = (numbers(2, width, 1.0), numbers(3, width, 0.5));
            let whole = |v: &[f32], f: &dyn Fn(f32, f32) -> f32| halve(&mut (0..1024).map(|p| v.iter().skip(p).step_by(1024).fold(0.0, |s: f32, x| f(*x, s))).collect::<Vec<f32>>());
            let part = (width as f32).recip();
            let want = x.chunks(width).flat_map(|x| {
                let mean = whole(x, &|x, s| s + x) * part;
                let d: Vec<f32> = x.iter().map(|x| x - mean).collect();
                let f = functions::rsqrt(whole(&d, &|d, s| d.mul_add(d, s)).mul_add(part, eps));
                d.iter().zip(&w).zip(&b).map(|((d, w), b)| (d * f).mul_add(*w, *b)).collect::<Vec<_>>()
            }).collect();
            Case { kernel: centred(width, eps), room: Room::new(pos(0, rows, 0, 0), [floats(&x), floats(&w), floats(&b), blank(rows * width)]), groups: [rows as u32, 1, 1], want: vec![(4, want)] }
        };
        holds(vec![case(64, 1.0, 0.0), case(256, 1e-3, 40.0), case(1536, 3.0, -7.0), case(1536, 2e4, 0.0), case(1600, 1.0, 1.0)]);
    }

    /// Where number `i` of key `p`'s row stands among `n` laid keys: whole stretches of 256 keys before it, then the numbers of its own.
    fn laid_at(p: usize, i: usize, n: usize, width: usize) -> usize {
        let first = p - p % 256;
        first * width + i * (n - first).min(256) + p - first
    }

    #[test]
    fn turned_by_row_and_column() {
        let case = |places: Places, heads: usize, head: usize, across: usize, n: usize, first: usize, rows: usize| {
            let listed = places == Places::Listed;
            let (width, table) = (heads * head, if listed { numbers(20, n * head, 1.0) } else { turns(110, head, 10000.0) });
            let (q, k, biases) = (numbers(3, rows * width, 5.0), numbers(4, rows * width, 5.0), [21, 22].map(|seed| numbers(seed, width, 3.0)));
            let turned = |v: &[f32], bias: &[f32]| (0..v.len()).map(|i| {
                let v = |i: usize| if listed { v[i] + bias[i % width] } else { v[i] };
                let (p, e) = (first + i / width, i % head);
                let place = if listed { p } else if e < head / 2 { p / across } else { p % across };
                let (c, s) = (table[place * head + e / 2 * 2], table[place * head + e / 2 * 2 + 1]);
                if e % 2 == 0 { v(i).mul_add(c, -v(i + 1) * s) } else { v(i - 1).mul_add(s, v(i) * c) }
            }).collect::<Vec<f32>>();
            // The keys of these rows in their places, and the places of the others as they were.
            let mut keys = vec![f32::from_bits(7); n * width];
            turned(&k, &biases[1]).iter().enumerate().for_each(|(i, v)| keys[laid_at(first + i / width, i % width, n, width)] = *v);
            let want = vec![(2, turned(&q, &biases[0])), (4, keys)];
            let more = if listed { biases.iter().map(|b| floats(b)).collect() } else { vec![] };
            Case { kernel: turn(heads, head, places), room: Room::new(pos(first, rows, n, across), [floats(&table), floats(&q), floats(&k), blank(n * width)].into_iter().chain(more)), groups: turn_groups(heads, rows), want }
        };
        use Places::{Grid, Listed};
        holds(vec![
            case(Grid, 4, 16, 6, 24, 0, 24), case(Grid, 8, 8, 2, 16, 4, 8), case(Grid, 16, 128, 110, 220, 108, 8), case(Grid, 4, 16, 20, 300, 60, 240), case(Grid, 16, 128, 32, 1024, 0, 1024),
            case(Listed, 4, 16, 6, 24, 0, 24), case(Listed, 16, 96, 20, 300, 60, 240), case(Listed, 16, 96, 32, 1024, 512, 512),
        ]);
    }

    /// Scores, their softmax and the values' sums on the same made-up patches, as many as stand at an edge of a workgroup, of the laid
    /// keys or of order V.
    #[test]
    fn attention_over_all_patches() {
        let mut cases = vec![];
        for (heads, head, n, rows) in [(4, 16, 4, 4), (2, 8, 60, 16), (4, 16, 64, 64), (16, 128, 68, 16), (4, 16, 256, 5), (4, 16, 1020, 68), (16, 128, 1028, 81), (2, 32, 4100, 3), (16, 96, 1024, 80)] {
            let width = heads * head;
            let own = |v: &[f32], p: usize, h: usize| v[p * width + h * head..][..head].to_vec();
            let (mut q, k, v) = (numbers(5, rows * width, 2.0), numbers(6, n * width, 2.0), numbers(7, n * width, 300.0));
            q[..head].iter_mut().zip(&k).for_each(|(q, k)| *q = 100.0 * k); // scores hundreds apart
            q[head..2 * head].fill(0.0); // and all the same
            let each: Vec<(usize, usize)> = (0..rows).flat_map(|r| (0..heads).map(move |h| (r, h))).collect();
            let by = (1.0 / (head as f64).sqrt()) as f32;
            let z: Vec<f32> = each.iter().flat_map(|&(r, h)| (0..n).map(|j| own(&q, r, h).iter().zip(own(&k, j, h)).fold(0f32, |s, (q, k)| q.mul_add(k, s)) * by).collect::<Vec<_>>()).collect();
            assert!(z[..n].iter().fold(f32::MIN, |m, z| m.max(*z)) - z[..n].iter().fold(f32::MAX, |m, z| m.min(*z)) > 200.0);
            let e: Vec<f32> = z.chunks(n).flat_map(|z| {
                let most = z.iter().copied().fold(f32::MIN, f32::max);
                z.iter().map(move |z| functions::exp(z - most)).collect::<Vec<_>>()
            }).collect();
            let t: Vec<f32> = e.chunks(n).map(|e| functions::recip(total(e))).collect();
            let a: Vec<f32> = each.iter().enumerate().flat_map(|(at, &(_, h))| {
                let c: Vec<f32> = (0..4 * head).map(|i| (i / head..n).step_by(4).fold(0f32, |s, j| e[at * n + j].mul_add(own(&v, j, h)[i % head], s))).collect();
                (0..head).map(|i| ((c[i] + c[2 * head + i]) + (c[head + i] + c[3 * head + i])) * t[at]).collect::<Vec<_>>()
            }).collect();
            let mut keys = vec![0f32; n * width];
            k.iter().enumerate().for_each(|(i, v)| keys[laid_at(i / width, i % width, n, width)] = *v);
            let pos = pos(9, rows, n, 2);
            cases.push(Case { kernel: scores(heads, head), room: Room::new(pos, [floats(&q), floats(&keys), blank(each.len() * n)]), groups: scores_groups(heads, rows, n), want: vec![(3, z.clone())] });
            cases.push(Case { kernel: soft(heads), room: Room::new(pos, [floats(&z), blank(each.len())]), groups: [heads as u32, rows as u32, 1], want: vec![(1, e.clone()), (2, t.clone())] });
            let bias = numbers(23, width, 200.0);
            let more = a.iter().enumerate().map(|(i, a)| a + bias[i % width]).collect();
            cases.push(Case { kernel: values(heads, head, false), room: Room::new(pos, [floats(&e), floats(&t), floats(&v), blank(rows * width)]), groups: values_groups(heads, rows), want: vec![(4, a)] });
            cases.push(Case { kernel: values(heads, head, true), room: Room::new(pos, [floats(&e), floats(&t), floats(&v), blank(rows * width), floats(&bias)]), groups: values_groups(heads, rows), want: vec![(4, more)] });
        }
        holds(cases);
    }

    #[test]
    fn numbers_one_by_one() {
        let mut cases = vec![];
        for (cols, rows) in [(64, 3), (2048, 5), (6144, 2), (8960, 3)] {
            let (a, mut b) = (numbers(8, rows * cols, 40.0), numbers(9, rows * cols, 60.0));
            b[..12].copy_from_slice(&[-272.0, 343.0, -88.0, -87.0, -80.0, 0.0, -0.0, 1e-30, -1e-30, 39_050.0, -14.0, 14.0]);
            let of = |f: &dyn Fn(f32, f32) -> f32| a.iter().zip(&b).map(|(a, b)| f(*a, *b)).collect::<Vec<f32>>();
            let case = |kernel: Kernel, want: Vec<f32>| Case { kernel, room: Room::new(pos(0, rows, 0, 0), [floats(&a), floats(&b)]), groups: groups_by_element(cols, rows), want: vec![(2, want)] };
            cases.push(case(gated(cols), of(&|up, g| functions::div(g, 1.0 + functions::exp(-g)) * up)));
            cases.push(case(added(cols, false), of(&|u, x| x + u)));
            let want = b.iter().map(|&v| gelu(v)).collect();
            cases.push(Case { kernel: bent(cols, false), room: Room::new(pos(0, rows, 0, 0), [floats(&b)]), groups: groups_by_element(cols, rows), want: vec![(1, want)] });
            let bias = numbers(24, cols, 2.0);
            let want = a.iter().zip(&b).enumerate().map(|(i, (u, x))| x + (u + bias[i % cols])).collect();
            cases.push(Case { kernel: added(cols, true), room: Room::new(pos(0, rows, 0, 0), [floats(&a), floats(&b), floats(&bias)]), groups: groups_by_element(cols, rows), want: vec![(2, want)] });
            let want = b.iter().enumerate().map(|(i, v)| gelu(v + bias[i % cols])).collect();
            cases.push(Case { kernel: bent(cols, true), room: Room::new(pos(0, rows, 0, 0), [floats(&b), floats(&bias)]), groups: groups_by_element(cols, rows), want: vec![(1, want)] });
        }
        holds(cases);
    }

    /// Every number of four patches is told by its place, so an order of the four that is another shows.
    #[test]
    fn four_patches_to_a_row() {
        let case = |window: Option<usize>, width: usize, across: usize, down: usize, first: usize| {
            let (n, tokens) = (across * down, across * down / 4 - first);
            let y: Vec<f32> = (0..n * width).map(|i| i as f32).collect();
            // Where each patch of the picture stands: counted window by window, line by line.
            let mut stands = vec![0; n];
            let side = window.unwrap_or(1000);
            let all = (0..down.div_ceil(side)).flat_map(|t| (0..across.div_ceil(side)).map(move |l| [t, l]));
            let order = all.flat_map(|[t, l]| (0..n).filter(move |p| [p / across / side, p % across / side] == [t, l]));
            order.enumerate().for_each(|(at, p)| stands[p] = at);
            let mut want = vec![0f32; tokens * 4 * width];
            for (at, want) in want.iter_mut().enumerate() {
                let (t, c, i, j) = (first + at / (4 * width), at % (4 * width) / 4, at % 4 / 2, at % 2);
                let (row, column) = (2 * (t / (across / 2)) + i, 2 * (t % (across / 2)) + j);
                *want = y[stands[row * across + column] * width + c];
            }
            Case { kernel: gathered(width, window), room: Room::new(pos(first, tokens, n, across), [floats(&y), blank(tokens * 4 * width)]), groups: groups_by_element(width, tokens), want: vec![(2, want)] }
        };
        holds(vec![
            case(None, 64, 6, 4, 0), case(None, 64, 2, 8, 1), case(None, 2048, 8, 2, 0), case(None, 2048, 2, 2, 0),
            case(Some(4), 64, 10, 6, 0), case(Some(4), 64, 4, 4, 1), case(Some(4), 1536, 2, 14, 0), case(Some(32), 64, 46, 34, 0),
        ]);
    }

    /// Against the function by a series and a continued fraction in 64 bits.
    #[test]
    fn gelu_is_the_exact_one() {
        fn erfc(z: f64) -> f64 {
            if z < 2.5 {
                let (mut term, mut sum) = (z, z);
                for n in 1..80 {
                    term *= -z * z / n as f64;
                    sum += term / (2 * n + 1) as f64;
                }
                return 1.0 - sum * std::f64::consts::FRAC_2_SQRT_PI;
            }
            let below = (1..60).rev().fold(z, |f, k| z + k as f64 / 2.0 / f);
            (-z * z).exp() / below * std::f64::consts::FRAC_2_SQRT_PI / 2.0
        }
        assert!((erfc(1.0) - 0.15729920705028513).abs() < 1e-14 && (erfc(3.0) - 2.209049699858544e-5).abs() < 1e-15);
        let mut worst = 0f64;
        for i in -140_000..=140_000 {
            let v = (i as f64 / 1e4) as f32;
            let exact = v.max(0.0) as f64 - v.abs() as f64 * 0.5 * erfc(v.abs() as f64 * std::f64::consts::FRAC_1_SQRT_2);
            worst = worst.max((gelu(v) as f64 - exact).abs());
        }
        assert!(worst < 3.5e-7, "{worst:e}");
    }
}
